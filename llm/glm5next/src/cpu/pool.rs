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
        Pool { sh, threads, one: Mutex::new(()) }
    }

    pub fn threads(&self) -> usize {
        self.threads.len() + 1
    }

    /// f(0..parts) over the workers and this thread. Panics when a part did.
    pub fn run(&self, parts: usize, f: &(dyn Fn(usize) + Sync)) {
        if parts == 0 {
            return;
        }
        let _one = self.one.lock().unwrap_or_else(|e| e.into_inner());
        let sh = &*self.sh;
        // SAFETY: only the lifetime is erased: this function returns after the last call of f has.
        let f: Task = unsafe { std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), Task>(f) };
        let run = {
            let mut g = sh.run.lock().unwrap();
            let run = Run { f, parts, gen: (sh.gen.load(Relaxed) + 1) & 0xffff_ffff };
            sh.left.store(parts, Relaxed);
            sh.next.store(run.gen << 32, Release);
            g.0 = Some(run);
            sh.gen.store(run.gen, Release);
            run
        };
        sh.work.notify_all();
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

fn worker(sh: &Shared) {
    let mut seen = 0;
    loop {
        let t = Instant::now();
        while sh.gen.load(Acquire) == seen && t.elapsed() < Duration::from_micros(200) {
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
