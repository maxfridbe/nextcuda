//! The store's reader threads. A matrix is read past the page cache (O_DIRECT) in pieces, many in flight: the drive
//! reaches its speed only from 8 to 16 reads at once, and one layer misses a few experts at a time. What a pass
//! waits for goes before what is read early.

use super::Mat;
use nextcuda_core::DevBuf;
use nextcuda_gguf::Gguf;
use std::collections::VecDeque;
use std::fs::File;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex};

pub const PAGE: usize = 4096;
/// Readers that may be at early reads at once: enough for most of the drive's speed, few enough that a read a pass
/// waits for does not queue behind them in the drive
const GUESSING: usize = 6;
const O_DIRECT: i32 = 0o40000;

/// The pieces of one expert still to come
#[derive(Default)]
pub struct Pending {
    /// the expert (the store's index)
    of: usize,
    pieces: usize,
    s: Mutex<(usize, Option<String>)>,
    cv: Condvar,
}

impl Pending {
    pub fn ready(&self) -> bool {
        self.s.lock().unwrap().0 == 0
    }
    /// Finished, and not well
    pub fn failed(&self) -> bool {
        let s = self.s.lock().unwrap();
        s.0 == 0 && s.1.is_some()
    }
    pub fn wait(&self) -> Result<(), String> {
        let mut s = self.s.lock().unwrap();
        while s.0 > 0 {
            s = self.cv.wait(s).unwrap();
        }
        s.1.clone().map_or(Ok(()), Err)
    }
}

/// Where a matrix goes. Host memory stays the read's alone until it is waited for (the caller's).
pub enum To {
    /// the slot's page-aligned start: the matrix lands at the file's offset modulo a page, with whole pages around it
    Pages(usize),
    Device(DevBuf),
}

struct Job {
    shard: usize,
    /// the piece: file offset and length
    at: u64,
    len: usize,
    what: What,
    done: Arc<Pending>,
}

enum What {
    Pages { to: usize, need: usize },
    Device(DevBuf),
}

/// Which reads go first
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rank {
    /// a pass waits for it
    Now,
    /// a guess about a pass to come
    Early,
    /// the RAM's first filling
    Fill,
}

#[derive(Default)]
struct Queue {
    /// by rank
    q: [VecDeque<Job>; 3],
    /// readers waiting for work, and readers at a read nobody waits for yet
    idle: usize,
    guessing: usize,
    /// a pass has asked for something: the filling goes on beside it, with as few readers as the guesses
    passes: bool,
    /// no more of the filling is started
    hold: bool,
    stop: bool,
}

struct Shared {
    q: Mutex<Queue>,
    work: Condvar,
    /// experts finished so far, for `wait_more`
    finished: Mutex<u64>,
    more: Condvar,
    /// None: the filesystem has no O_DIRECT
    direct: Vec<Option<File>>,
    plain: Vec<File>,
    upload: Mutex<()>,
    /// pieces that could not be read past the page cache
    cached: AtomicU64,
}

pub struct Io {
    s: Arc<Shared>,
    piece: usize,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl Drop for Io {
    fn drop(&mut self) {
        {
            let mut q = self.s.q.lock().unwrap();
            q.stop = true;
            for j in std::mem::take(&mut q.q).into_iter().flatten() {
                self.s.finish(&j.done, Err("the store is closing".into()));
            }
        }
        self.s.work.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

impl Shared {
    fn finish(&self, p: &Pending, r: Result<(), String>) {
        let last = {
            let mut s = p.s.lock().unwrap();
            if let Err(x) = r {
                s.1.get_or_insert(x);
            }
            s.0 -= 1;
            s.0 == 0
        };
        if last {
            p.cv.notify_all();
            *self.finished.lock().unwrap() += 1;
            self.more.notify_all();
        }
    }
}

impl Io {
    pub fn new(f: &Gguf, threads: usize, piece: usize) -> Result<Io, String> {
        let direct = f.paths.iter().map(|p| std::fs::OpenOptions::new().read(true).custom_flags(O_DIRECT).open(p).ok()).collect();
        let plain = f.paths.iter().map(|p| File::open(p).map_err(|x| format!("{}: {x}", p.display()))).collect::<Result<_, _>>()?;
        let s = Arc::new(Shared { q: Default::default(), work: Condvar::new(), finished: Mutex::new(0), more: Condvar::new(), direct, plain, upload: Mutex::new(()), cached: AtomicU64::new(0) });
        let threads = (0..threads.max(1))
            .map(|_| {
                let s = s.clone();
                std::thread::spawn(move || reader(&s))
            })
            .collect();
        Ok(Io { s, piece: piece.next_multiple_of(PAGE).max(PAGE), threads })
    }

    /// The reads of expert `of`, to wait for together: each (matrix, expert in it, where to)
    pub fn read(&self, of: usize, what: Vec<(&Mat, usize, To)>, rank: Rank) -> Arc<Pending> {
        let mut jobs = Vec::new();
        for (m, x, to) in what {
            let at = m.offset + (x * m.stride) as u64;
            let job = |at, len, what| (m.shard, at, len, what);
            match to {
                To::Pages(p) => {
                    let skew = (at % PAGE as u64) as usize;
                    let (from, need) = (at - skew as u64, skew + m.stride);
                    let all = need.next_multiple_of(PAGE);
                    for o in (0..all).step_by(self.piece) {
                        let n = self.piece.min(all - o);
                        jobs.push(job(from + o as u64, n, What::Pages { to: p + o, need: n.min(need - o) }));
                    }
                }
                To::Device(d) => jobs.push(job(at, m.stride, What::Device(d))),
            }
        }
        let done = Arc::new(Pending { of, pieces: jobs.len(), s: Mutex::new((jobs.len(), None)), cv: Condvar::new() });
        let n = jobs.len();
        let mut q = self.s.q.lock().unwrap();
        q.q[rank as usize].extend(jobs.into_iter().map(|(shard, at, len, what)| Job { shard, at, len, what, done: done.clone() }));
        q.passes |= rank == Rank::Now;
        let wake = n.min(q.idle);
        drop(q);
        (0..wake).for_each(|_| self.s.work.notify_one());
        done
    }

    /// A pass now waits for these reads
    pub fn hurry(&self, p: &Arc<Pending>) {
        let mut q = self.s.q.lock().unwrap();
        q.passes = true;
        for r in [Rank::Early as usize, Rank::Fill as usize] {
            let (go, stay) = std::mem::take(&mut q.q[r]).into_iter().partition::<VecDeque<_>, _>(|j| Arc::ptr_eq(&j.done, p));
            q.q[r] = stay;
            q.q[0].extend(go);
        }
        drop(q);
        self.s.work.notify_all();
    }

    /// Take back a read if none of its pieces has started; whether it was (its memory is then free, `p` failed)
    pub fn cancel(&self, p: &Arc<Pending>) -> bool {
        let left = p.s.lock().unwrap().0;
        let mut q = self.s.q.lock().unwrap();
        // the last queued are the least wanted, so from the back
        for r in (0..3).rev() {
            let Some(end) = q.q[r].iter().rposition(|j| Arc::ptr_eq(&j.done, p)) else { continue };
            let n = q.q[r].iter().take(end + 1).rev().take_while(|j| Arc::ptr_eq(&j.done, p)).count();
            if n < p.pieces || n < left {
                return false;
            }
            let gone: Vec<Job> = q.q[r].drain(end + 1 - n..end + 1).collect();
            drop(q);
            for j in gone {
                self.s.finish(&j.done, Err(DROPPED.into()));
            }
            return true;
        }
        false
    }

    /// The early reads of the experts `which` says, of which no piece has started, are dropped (their `Pending`s
    /// fail); one under way is finished. How many were.
    pub fn forget_early(&self, which: impl Fn(usize) -> bool) -> usize {
        let mut q = self.s.q.lock().unwrap();
        if q.q[Rank::Early as usize].is_empty() {
            return 0;
        }
        let mut gone = VecDeque::new();
        let mut early = std::mem::take(&mut q.q[Rank::Early as usize]);
        while let Some(p) = early.front().map(|j| j.done.clone()) {
            // a read's pieces are queued side by side
            let n = early.iter().take_while(|j| Arc::ptr_eq(&j.done, &p)).count();
            let to = if n == p.pieces && which(p.of) { &mut gone } else { &mut q.q[Rank::Early as usize] };
            to.extend(early.drain(..n));
        }
        drop(q);
        let n = gone.len();
        for j in gone {
            self.s.finish(&j.done, Err(DROPPED.into()));
        }
        n
    }

    /// Hold the filling, or let it go on (reads a pass asks for are never held)
    pub fn hold_fill(&self, on: bool) {
        self.s.q.lock().unwrap().hold = on;
        self.s.work.notify_all();
    }

    /// Pieces that went through the page cache after all
    pub fn cached(&self) -> u64 {
        self.s.cached.load(Relaxed)
    }

    /// How many experts have finished; `wait_more` returns when there are more than that
    pub fn finished(&self) -> u64 {
        *self.s.finished.lock().unwrap()
    }
    pub fn wait_more(&self, than: u64) {
        let mut n = self.s.finished.lock().unwrap();
        while *n <= than {
            n = self.s.more.wait(n).unwrap();
        }
    }
}

pub const DROPPED: &str = "an early read was dropped";

/// A reader's page-aligned buffer
#[derive(Default)]
struct Scratch {
    v: Vec<u8>,
}

impl Scratch {
    fn get(&mut self, n: usize) -> &mut [u8] {
        if self.v.len() < n + PAGE {
            self.v = vec![0; n + PAGE];
        }
        let k = self.v.as_ptr().align_offset(PAGE);
        &mut self.v[k..k + n]
    }
}

fn reader(s: &Shared) {
    let mut b = Scratch::default();
    loop {
        let (j, guess) = {
            let mut q = s.q.lock().unwrap();
            loop {
                if let Some(j) = q.q[Rank::Now as usize].pop_front() {
                    break (j, false);
                }
                if !q.passes || q.guessing < GUESSING {
                    if let Some(j) = q.q[Rank::Early as usize].pop_front().or_else(|| if q.hold { None } else { q.q[Rank::Fill as usize].pop_front() }) {
                        q.guessing += 1;
                        break (j, true);
                    }
                }
                if q.stop {
                    return;
                }
                q.idle += 1;
                q = s.work.wait(q).unwrap();
                q.idle -= 1;
            }
        };
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(s, &mut b, &j))).unwrap_or_else(|_| Err("a reader panicked".into()));
        s.finish(&j.done, r);
        if guess {
            s.q.lock().unwrap().guessing -= 1;
        }
    }
}

fn run(s: &Shared, b: &mut Scratch, j: &Job) -> Result<(), String> {
    match &j.what {
        What::Pages { to, need } => {
            // SAFETY: a piece of a slot that is this read's alone until it is waited for.
            let dst = unsafe { std::slice::from_raw_parts_mut(*to as *mut u8, j.len) };
            pages(s, j.shard, j.at, dst, *need)
        }
        What::Device(d) => {
            let head = (j.at % PAGE as u64) as usize;
            let w = b.get((head + j.len).next_multiple_of(PAGE));
            pages(s, j.shard, j.at - head as u64, w, head + j.len)?;
            let _one = s.upload.lock().unwrap_or_else(|x| x.into_inner());
            d.write(0, &w[head..head + j.len]).map_err(|x| x.0)
        }
    }
}

/// Aligned pages from an aligned offset; at least `need` bytes (the file may end inside the last page)
fn pages(s: &Shared, shard: usize, at: u64, dst: &mut [u8], need: usize) -> Result<(), String> {
    let mut f = s.direct[shard].as_ref().unwrap_or(&s.plain[shard]);
    let mut got = 0;
    if s.direct[shard].is_none() {
        s.cached.fetch_add(1, Relaxed);
    }
    while got < need {
        match f.read_at(&mut dst[got..], at + got as u64) {
            Ok(0) => return Err(format!("the file ends at {}, {} bytes early", at + got as u64, need - got)),
            Ok(k) => got += k,
            Err(x) if x.kind() == std::io::ErrorKind::Interrupted => {}
            // EINVAL / EFAULT: not possible as a direct read (a short read left it unaligned; memory the drive cannot reach)
            Err(x) if matches!(x.raw_os_error(), Some(22 | 14)) && !std::ptr::eq(f, &s.plain[shard]) => {
                f = &s.plain[shard];
                s.cached.fetch_add(1, Relaxed);
            }
            Err(x) => return Err(x.to_string()),
        }
    }
    Ok(())
}
