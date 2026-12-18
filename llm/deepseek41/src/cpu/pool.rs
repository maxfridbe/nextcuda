//! (From the Ergo engine, llm/ergo/src/cpu/pool.rs: engines do not link each other.)
//! Workers that take the parts of a job; the caller works too, and `run` returns when all parts are done. Between two
//! runs a worker spins a short while before it sleeps: a layer's experts are several runs of a few hundred microseconds.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

type Task = *const (dyn Fn(usize) + Sync);

#[derive(Clone, Copy)]
struct Run {
    f: Task,
    parts: usize,
    gen: u64,
    /// how long (us) the workers spin after this run before they sleep
    spin: u64,
}
// SAFETY: the function is only called for a part claimed under its generation, and `run` outlasts every part.
unsafe impl Send for Run {}

struct Shared {
    run: Mutex<(Option<Run>, bool)>,
    work: Condvar,
    /// the latest run's generation (u64::MAX: stop)
    gen: AtomicU64,
    /// generation << 32 | the next part
    next: AtomicU64,
    left: AtomicUsize,
    failed: AtomicUsize,
}

pub struct Pool {
    sh: Arc<Shared>,
    threads: Vec<std::thread::JoinHandle<()>>,
    /// one `run` at a time
    one: Mutex<()>,
    /// what `start` has the workers do
    aside: Mutex<Option<Box<dyn Fn(usize) + Sync + Send>>>,
}

impl Pool {
    /// `threads` in all, the caller one of them
    pub fn new(threads: usize) -> Pool {
        let sh = Arc::new(Shared {
            run: Mutex::new((None, false)),
            work: Condvar::new(),
            gen: 0.into(),
            next: 0.into(),
            left: 0.into(),
            failed: 0.into(),
        });
        let threads = (1..threads.max(1))
            .map(|i| {
                let sh = sh.clone();
                std::thread::Builder::new().name(format!("glm-cpu{i}")).spawn(move || worker(&sh)).expect("a thread")
            })
            .collect();
        Pool { sh, threads, one: Mutex::new(()), aside: Mutex::new(None) }
    }

    pub fn threads(&self) -> usize {
        self.threads.len() + 1
    }

    fn publish(&self, f: Task, parts: usize) -> Run {
        self.publish_spin(f, parts, spin_us())
    }

    fn publish_spin(&self, f: Task, parts: usize, spin: u64) -> Run {
        let sh = &*self.sh;
        let run = {
            let mut g = sh.run.lock().unwrap();
            let run = Run { f, parts, gen: (sh.gen.load(Relaxed) + 1) & 0xffff_ffff, spin };
            sh.left.store(parts, Relaxed);
            sh.next.store(run.gen << 32, Release);
            g.0 = Some(run);
            sh.gen.store(run.gen, Release);
            run
        };
        sh.work.notify_all();
        run
    }

    /// Has the workers do f(0..parts) while the caller goes on, until the next `run` or `start`: what they have not begun by
    /// then is left undone
    pub fn start(&self, parts: usize, f: Box<dyn Fn(usize) + Sync + Send>) {
        let _one = self.one.lock().unwrap_or_else(|e| e.into_inner());
        self.stop();
        if parts == 0 || self.threads.is_empty() {
            return;
        }
        let mut aside = self.aside.lock().unwrap_or_else(|e| e.into_inner());
        let f: &(dyn Fn(usize) + Sync) = &**aside.insert(f);
        // SAFETY: only the lifetime is erased: `stop` waits for the last call before the function goes (and the drop joins the
        // workers before the fields do).
        let f: Task = unsafe { std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), Task>(f) };
        self.publish(f, parts);
    }

    /// Takes back the parts of `start` that nobody has begun, and waits for the others
    fn stop(&self) {
        let mut aside = self.aside.lock().unwrap_or_else(|e| e.into_inner());
        if aside.is_none() {
            return;
        }
        let sh = &*self.sh;
        let parts = sh.run.lock().unwrap().0.map_or(0, |r| r.parts);
        loop {
            let cur = sh.next.load(Acquire);
            let i = (cur & 0xffff_ffff) as usize;
            if i >= parts {
                break;
            }
            if sh.next.compare_exchange(cur, (cur >> 32 << 32) | parts as u64, AcqRel, Acquire).is_ok() {
                sh.left.fetch_sub(parts - i, AcqRel);
                break;
            }
        }
        while sh.left.load(Acquire) > 0 {
            std::hint::spin_loop();
        }
        sh.failed.store(0, Relaxed);
        *aside = None;
    }

    /// Wakes the sleeping workers with a run of no parts, so that they spin (ready for the next `run`) while the caller does
    /// something short first; returns at once
    pub fn wake(&self) {
        fn none(_: usize) {}
        static NONE: fn(usize) = none;
        let _one = self.one.lock().unwrap_or_else(|e| e.into_inner());
        self.stop();
        if !self.threads.is_empty() {
            let f: &(dyn Fn(usize) + Sync) = &NONE;
            self.publish(f, 0);
        }
    }

    /// f(0..parts) over the workers and this thread. Panics when a part did.
    pub fn run(&self, parts: usize, f: &(dyn Fn(usize) + Sync)) {
        self.run_spin(parts, f, spin_us());
    }

    /// `run`, after which the workers spin `spin` us (not NS_DS41_POOL_SPIN) before they sleep: for a run that is the last
    /// of its kind for a while (a layer's last host products, the next host call a readback away)
    pub fn run_spin(&self, parts: usize, f: &(dyn Fn(usize) + Sync), spin: u64) {
        if parts == 0 {
            return;
        }
        let _one = self.one.lock().unwrap_or_else(|e| e.into_inner());
        self.stop();
        let sh = &*self.sh;
        // SAFETY: only the lifetime is erased: this function returns after the last call of f has.
        let f: Task = unsafe { std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), Task>(f) };
        let run = self.publish_spin(f, parts, spin);
        work(sh, run);
        while sh.left.load(Acquire) > 0 {
            std::hint::spin_loop();
        }
        if sh.failed.swap(0, Relaxed) > 0 {
            panic!("a part of the experts' products panicked");
        }
    }
}

fn work(sh: &Shared, run: Run) {
    loop {
        let cur = sh.next.load(Acquire);
        let i = (cur & 0xffff_ffff) as usize;
        if cur >> 32 != run.gen || i >= run.parts {
            return;
        }
        if sh.next.compare_exchange_weak(cur, cur + 1, AcqRel, Acquire).is_err() {
            continue;
        }
        // SAFETY: part i of this generation is this thread's, so `run` is still waiting for it.
        let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*run.f)(i) })).is_ok();
        if !ok {
            sh.failed.fetch_add(1, Relaxed);
        }
        sh.left.fetch_sub(1, AcqRel);
    }
}

/// NS_DS41_POOL_SPIN=US: how long a worker spins after a run before it sleeps (default 200, at most 5000): a decode
/// layer's host call comes a router readback (~0.5 ms) after the last one, and a worker asleep by then costs the call
/// its wake-up. Bounded: between requests the workers sleep after this long
pub(crate) fn spin_us() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_DS41_POOL_SPIN").ok().and_then(|v| v.parse().ok()).unwrap_or(200).min(5000))
}

fn worker(sh: &Shared) {
    let mut seen = 0;
    let mut spin = Duration::from_micros(spin_us());
    loop {
        let t = Instant::now();
        while sh.gen.load(Acquire) == seen && t.elapsed() < spin {
            for _ in 0..32 {
                std::hint::spin_loop();
            }
        }
        let run = {
            let mut g = sh.run.lock().unwrap();
            loop {
                if g.1 {
                    return;
                }
                match g.0 {
                    Some(r) if r.gen != seen => break r,
                    _ => g = sh.work.wait(g).unwrap(),
                }
            }
        };
        seen = run.gen;
        spin = Duration::from_micros(run.spin);
        work(sh, run);
    }
}

/// A thread that does one job at a time while the caller goes on (the card's launches, say): a job starts within a
/// microsecond or so when the one before was not long ago
pub struct Lead {
    sh: Arc<LeadShared>,
    thread: Option<std::thread::JoinHandle<()>>,
}

type Once = Box<dyn FnOnce() + Send>;

struct LeadShared {
    job: Mutex<(Option<Once>, bool)>,
    work: Condvar,
    /// jobs given, jobs done; whether the last one panicked
    given: AtomicU64,
    done: AtomicU64,
    failed: AtomicUsize,
}

/// A job under way: dropping it waits for its end, so what it borrows outlives it
pub struct Doing<'a> {
    lead: &'a Lead,
    over: bool,
}

impl Lead {
    pub fn new() -> Lead {
        let sh = Arc::new(LeadShared { job: Mutex::new((None, false)), work: Condvar::new(), given: 0.into(), done: 0.into(), failed: 0.into() });
        let s = sh.clone();
        let thread = std::thread::Builder::new().name("glm-lead".into()).spawn(move || s.serve()).expect("a thread");
        Lead { sh, thread: Some(thread) }
    }

    /// Starts `f`; one job at a time (the one before must have been waited for)
    ///
    /// # Safety
    /// The result is dropped or waited for, not forgotten, before anything `f` borrows goes.
    pub unsafe fn start<'a>(&'a self, f: Box<dyn FnOnce() + Send + 'a>) -> Doing<'a> {
        let sh = &*self.sh;
        assert_eq!(sh.given.load(Relaxed), sh.done.load(Acquire), "one job at a time");
        // SAFETY: only the lifetime is erased: `Doing` ends after the job does (the caller's word).
        let f: Once = unsafe { std::mem::transmute::<Box<dyn FnOnce() + Send + 'a>, Once>(f) };
        sh.job.lock().unwrap_or_else(|x| x.into_inner()).0 = Some(f);
        sh.given.fetch_add(1, Release);
        sh.work.notify_one();
        Doing { lead: self, over: false }
    }
}

impl Default for Lead {
    fn default() -> Lead {
        Lead::new()
    }
}

impl Doing<'_> {
    fn end(&mut self) -> bool {
        let sh = &*self.lead.sh;
        while !self.over && sh.done.load(Acquire) != sh.given.load(Relaxed) {
            std::hint::spin_loop();
        }
        !std::mem::replace(&mut self.over, true) && sh.failed.swap(0, Relaxed) > 0
    }
    /// Waits for the job's end. Panics when it did
    pub fn wait(mut self) {
        if self.end() {
            panic!("the experts' products panicked");
        }
    }
}

impl Drop for Doing<'_> {
    fn drop(&mut self) {
        self.end();
    }
}

impl LeadShared {
    fn serve(&self) {
        loop {
            let t = Instant::now();
            while self.given.load(Acquire) == self.done.load(Relaxed) && t.elapsed() < Duration::from_micros(500) {
                for _ in 0..32 {
                    std::hint::spin_loop();
                }
            }
            let f = {
                let mut g = self.job.lock().unwrap_or_else(|x| x.into_inner());
                loop {
                    if let Some(f) = g.0.take() {
                        break f;
                    }
                    if g.1 {
                        return;
                    }
                    g = self.work.wait(g).unwrap_or_else(|x| x.into_inner());
                }
            };
            if std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err() {
                self.failed.fetch_add(1, Relaxed);
            }
            self.done.fetch_add(1, Release);
        }
    }
}

impl Drop for Lead {
    fn drop(&mut self) {
        self.sh.job.lock().unwrap_or_else(|x| x.into_inner()).1 = true;
        self.sh.work.notify_all();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.sh.run.lock().unwrap().1 = true;
        self.sh.work.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}
