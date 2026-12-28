//! (From the Ergo engine by way of deepseek41, llm/deepseek41/src/cpu/pool.rs: engines do not link each other.)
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
                std::thread::Builder::new().name(format!("ling-cpu{i}")).spawn(move || worker(&sh)).expect("a thread")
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

    /// `run`, after which the workers spin `spin` us (not NS_LING3_POOL_SPIN) before they sleep: for a run that is the last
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

/// NS_LING3_POOL_SPIN=US: how long a worker spins after a run before it sleeps (default 200, at most 5000): a decode
/// layer's host call comes a router readback (~0.5 ms) after the last one, and a worker asleep by then costs the call
/// its wake-up. Bounded: between requests the workers sleep after this long
pub(crate) fn spin_us() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("NS_LING3_POOL_SPIN").ok().and_then(|v| v.parse().ok()).unwrap_or(200).min(5000))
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

impl Drop for Pool {
    fn drop(&mut self) {
        self.sh.run.lock().unwrap().1 = true;
        self.sh.work.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}
