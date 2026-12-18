//! The server's prompt cache: checkpoints of the conversation state (`Glm::save`) at token prefixes, in host memory,
//! least recently used out first once they pass the budget. A request mounts the longest cached prefix of its
//! tokens and reads only the rest.
//!
//! With a disk tier (`--cache-dir`), a checkpoint pushed out of memory is written there instead of dropped (a 256K
//! prompt's checkpoint is ~3.5 GiB: the memory budget holds one) and mounted from the file when it is the best
//! prefix - ~1-3 s for 3.5 GiB from the NVMe against minutes to read the prompt again. The files outlive the server
//! (a stop writes the ones still in memory too): they sit in a subdirectory per fingerprint - the model file, the
//! cache's form, the draft block - so a checkpoint is only mounted by a server whose sessions it fits (the context
//! sizes may differ: one only needs to be as long). A file unused for the TTL (24 h) is removed, at start and at
//! each write; past the size budget the least recently used go first.
//!
//! The files are written by a thread of the cache's own, so a reply never waits on the drive: a checkpoint pushed out
//! of memory is an entry of the disk tier at once, mounted from memory until its file is written (2.6 GB took ~1 s
//! a checkpoint on the engine's thread, before the first token). At most one more waits behind the one being written;
//! a third waits for room (the memory they hold is bounded).

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};

use nextcuda_llm::Checkpoint;

struct Entry {
    tokens: Vec<u32>,
    ck: Checkpoint,
    used: u64,
}

struct DiskEntry {
    tokens: Vec<u32>,
    path: PathBuf,
    bytes: usize,
    used: u64,
    /// when it was last written or mounted (the file's modification time)
    touched: std::time::SystemTime,
    /// its file still being written (the writer's thread): the checkpoint in memory until then
    pending: Option<Arc<Pending>>,
}

impl DiskEntry {
    /// Whether it can be mounted: its file is written, or its checkpoint is still in memory (a write that failed is not)
    fn usable(&self) -> bool {
        self.pending.as_ref().is_none_or(|p| p.status.load(Ordering::SeqCst) != FAILED)
    }

    /// Out of the tier: its file removed, and a write still to come skipped (or its file removed once written)
    fn drop_file(&self) {
        if let Some(p) = &self.pending {
            p.dropped.store(true, Ordering::SeqCst);
        }
        remove(&self.path);
    }

    /// Its checkpoint's bytes not on the drive yet
    fn queued(&self) -> usize {
        match &self.pending {
            Some(p) if p.status.load(Ordering::SeqCst) == QUEUED => self.bytes,
            _ => 0,
        }
    }
}

/// A pending file's status: to be written, written, failed (Pending::status)
const QUEUED: u8 = 0;
const WRITTEN: u8 = 1;
const FAILED: u8 = 2;

/// A checkpoint handed to the writer's thread. The status is read without the lock (the writer holds it while it
/// writes, and the engine's thread only asks whether the entry can be mounted)
struct Pending {
    /// the checkpoint until its file is written (mounted from here meanwhile)
    ck: Mutex<Option<Checkpoint>>,
    status: AtomicU8,
    done: Condvar,
    /// taken out of the tier before or while it was written: no file is left of it
    dropped: AtomicBool,
}

impl Pending {
    /// Until its file is written (or failed)
    fn wait(&self) {
        let mut g = self.ck.lock().unwrap();
        while self.status.load(Ordering::SeqCst) == QUEUED {
            g = self.done.wait(g).unwrap();
        }
    }
}

/// A file for the writer's thread to write: the checkpoint (in `pending`), where, the tokens it is the state after
struct Job {
    pending: Arc<Pending>,
    path: PathBuf,
    tokens: Vec<u32>,
}

/// The writer's thread: each job's file, then its tokens' file (the checkpoint's memory let go once written)
fn writer(jobs: mpsc::Receiver<Job>) {
    for job in jobs {
        let p = &job.pending;
        let mut g = p.ck.lock().unwrap();
        let Some(ck) = g.as_ref() else { continue };
        let written = if p.dropped.load(Ordering::SeqCst) { Err(std::io::Error::other("dropped")) } else { write_file(&job.path, &job.tokens, ck) };
        *g = None;
        match written {
            Ok(()) => p.status.store(WRITTEN, Ordering::SeqCst),
            Err(err) => {
                if !p.dropped.load(Ordering::SeqCst) {
                    eprintln!("[prompt cache: writing {} failed: {err}]", job.path.display());
                }
                remove(&job.path);
                p.status.store(FAILED, Ordering::SeqCst);
            }
        }
        drop(g);
        // dropped while it was written: its files out (the tier removed what was there when it dropped it)
        if p.dropped.load(Ordering::SeqCst) {
            remove(&job.path);
        }
        p.done.notify_all();
    }
}

/// A checkpoint's file, then its tokens' file (a checkpoint without it is a half-written one)
fn write_file(path: &std::path::Path, tokens: &[u32], ck: &Checkpoint) -> std::io::Result<()> {
    std::fs::File::create(path).and_then(|f| {
        let mut w = std::io::BufWriter::with_capacity(8 << 20, f);
        ck.write_to(&mut w)?;
        std::io::Write::flush(&mut w)
    }).and_then(|_| write_tokens(path, tokens))
}

struct Disk {
    dir: PathBuf,
    budget: usize,
    ttl: std::time::Duration,
    entries: Vec<DiskEntry>,
    next: u64,
    /// the writer's thread's queue (one job waits in it beside the one being written; a third waits for room)
    jobs: mpsc::SyncSender<Job>,
}

/// 64-bit FNV-1a of a string, in hex (the fingerprint's directory name)
fn fnv(s: &str) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.bytes() {
        h = (h ^ b as u64).wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

fn sidecar(path: &std::path::Path) -> PathBuf {
    path.with_extension("tok")
}

/// The tokens a checkpoint file is the state after ([count u64][u32 ...]), beside it
fn write_tokens(path: &std::path::Path, tokens: &[u32]) -> std::io::Result<()> {
    let mut b = Vec::with_capacity(8 + tokens.len() * 4);
    b.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
    for t in tokens {
        b.extend_from_slice(&t.to_le_bytes());
    }
    std::fs::write(sidecar(path), b)
}

fn read_tokens(path: &std::path::Path) -> Option<Vec<u32>> {
    let b = std::fs::read(sidecar(path)).ok()?;
    let n = u64::from_le_bytes(b.get(..8)?.try_into().ok()?) as usize;
    let body = b.get(8..8 + n * 4)?;
    Some(body.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn remove(path: &std::path::Path) {
    let _ = std::fs::remove_file(path);
    let _ = std::fs::remove_file(sidecar(path));
}

/// Where a cached prefix is
#[derive(Clone, Copy)]
pub enum Hit {
    Ram(usize),
    Disk(usize),
}

pub struct PromptCache {
    entries: Vec<Entry>,
    budget: usize,
    clock: u64,
    pub evictions: u64,
    disk: Option<Disk>,
}

impl PromptCache {
    pub fn new(budget: usize) -> PromptCache {
        PromptCache { entries: Vec::new(), budget, clock: 0, evictions: 0, disk: None }
    }

    /// A disk tier of `budget` bytes under `root`, in the subdirectory of `fingerprint` (what a checkpoint must
    /// match to fit this server's sessions): the files there from earlier runs taken back, those unused for `ttl`
    /// (in every subdirectory) removed
    pub fn with_disk(mut self, root: PathBuf, budget: usize, fingerprint: &str, ttl: std::time::Duration) -> Result<PromptCache, String> {
        let now = std::time::SystemTime::now();
        let stale = |p: &std::path::Path| p.metadata().and_then(|m| m.modified()).map_or(true, |t| now.duration_since(t).unwrap_or_default() > ttl);
        std::fs::create_dir_all(&root).map_err(|e| format!("{}: {e}", root.display()))?;
        // a subdirectory of the same model file (its path and size: a fingerprint's first two words) under another
        // fingerprint can never be read again (an engine's checkpoint form or cache type changed): out whole - each of
        // a long prompt's checkpoints is ~1 GB, and a day of such changes filled this disk (2026-10-18: 28 GB)
        let model_of = |fp: &str| fp.split_whitespace().take(2).collect::<Vec<_>>().join(" ");
        let mine = model_of(fingerprint);
        for d in std::fs::read_dir(&root).map_err(|e| e.to_string())?.flatten().filter(|d| d.path().is_dir()) {
            let fp = std::fs::read_to_string(d.path().join("fingerprint.txt")).unwrap_or_default();
            if !fp.trim().is_empty() && fp.trim() != fingerprint && model_of(fp.trim()) == mine {
                eprintln!("[prompt cache: {} held another form of this model's checkpoints ({}); removed]", d.path().display(), fp.trim());
                let _ = std::fs::remove_dir_all(d.path());
            }
        }
        // every fingerprint's stale files out (a model or a cache form no longer served leaves its files to this)
        for d in std::fs::read_dir(&root).map_err(|e| e.to_string())?.flatten().filter(|d| d.path().is_dir()) {
            for f in std::fs::read_dir(d.path()).into_iter().flatten().flatten() {
                let p = f.path();
                if p.extension().is_some_and(|x| x == "nsck") && stale(&p) {
                    remove(&p);
                }
            }
            let _ = std::fs::remove_dir(d.path()); // only when empty
        }
        let dir = root.join(fnv(fingerprint));
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let _ = std::fs::write(dir.join("fingerprint.txt"), format!("{fingerprint}\n"));
        // the checkpoints of earlier runs with this fingerprint, oldest first (their use order)
        let mut found: Vec<(std::time::SystemTime, DiskEntry, u64)> = Vec::new();
        for f in std::fs::read_dir(&dir).map_err(|e| e.to_string())?.flatten() {
            let p = f.path();
            if p.extension().is_none_or(|x| x != "nsck") {
                continue;
            }
            let (Some(tokens), Ok(meta)) = (read_tokens(&p), p.metadata()) else {
                remove(&p); // half written
                continue;
            };
            let n = p.file_stem().and_then(|s| s.to_str()).and_then(|s| s.parse().ok()).unwrap_or(0);
            let t = meta.modified().unwrap_or(now);
            found.push((t, DiskEntry { tokens, path: p, bytes: meta.len() as usize, used: 0, touched: t, pending: None }, n));
        }
        found.sort_by_key(|f| f.0);
        let next = found.iter().map(|f| f.2).max().unwrap_or(0);
        let entries: Vec<DiskEntry> = found.into_iter().map(|(_, mut e, _)| {
            self.clock += 1;
            e.used = self.clock;
            e
        }).collect();
        let (jobs, rx) = mpsc::sync_channel(1);
        std::thread::Builder::new().name("prompt-cache-writer".into()).spawn(move || writer(rx)).map_err(|e| e.to_string())?;
        self.disk = Some(Disk { dir, budget, ttl, entries, next, jobs });
        if let Some(d) = &mut self.disk {
            d.prune(0);
        }
        Ok(self)
    }

    pub fn enabled(&self) -> bool {
        self.budget > 0
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn bytes(&self) -> usize {
        self.entries.iter().map(|e| e.ck.bytes()).sum()
    }

    /// (checkpoints, bytes, budget) on disk
    pub fn disk(&self) -> Option<(usize, usize, usize)> {
        self.disk.as_ref().map(|d| (d.entries.len(), d.entries.iter().map(|e| e.bytes).sum(), d.budget))
    }

    /// (tokens, bytes, last use - higher is more recent, on disk) per entry, the most recently used first
    pub fn list(&self) -> Vec<(usize, usize, u64, bool)> {
        let mut v: Vec<_> = self.entries.iter().map(|e| (e.tokens.len(), e.ck.bytes(), e.used, false)).collect();
        if let Some(d) = &self.disk {
            v.extend(d.entries.iter().map(|e| (e.tokens.len(), e.bytes, e.used, true)));
        }
        v.sort_by_key(|e| std::cmp::Reverse(e.2));
        v
    }

    pub fn clear(&mut self) -> usize {
        let mut n = self.entries.len();
        self.entries.clear();
        if let Some(d) = &mut self.disk {
            n += d.entries.len();
            for e in d.entries.drain(..) {
                e.drop_file();
            }
        }
        n
    }

    pub fn budget(&self) -> usize {
        self.budget
    }

    /// The longest entry, in memory or on disk, that is a proper prefix of `ids` (some token is left to read): where
    /// it is and its length. Memory wins a tie.
    pub fn best(&self, ids: &[u32]) -> Option<(Hit, usize)> {
        let fits = |t: &[u32]| t.len() < ids.len() && ids.starts_with(t);
        let ram = self.entries.iter().enumerate().filter(|(_, e)| fits(&e.tokens)).max_by_key(|(_, e)| e.tokens.len())
            .map(|(i, e)| (Hit::Ram(i), e.tokens.len()));
        let disk = self.disk.as_ref().and_then(|d| {
            d.entries.iter().enumerate().filter(|(_, e)| fits(&e.tokens) && e.usable()).max_by_key(|(_, e)| e.tokens.len())
                .map(|(i, e)| (Hit::Disk(i), e.tokens.len()))
        });
        match (ram, disk) {
            (Some(r), Some(d)) => Some(if d.1 > r.1 { d } else { r }),
            (r, d) => r.or(d),
        }
    }

    /// `f` on the checkpoint at `hit` (from `best`, marked as used): in memory, or read from its file
    /// (`read`: the engine's reader of its checkpoint files)
    pub fn with<R>(&mut self, hit: Hit, read: &dyn Fn(&mut dyn std::io::Read) -> std::io::Result<Checkpoint>, f: impl FnOnce(&Checkpoint) -> R) -> Result<R, String> {
        self.clock += 1;
        match hit {
            Hit::Ram(i) => {
                self.entries[i].used = self.clock;
                Ok(f(&self.entries[i].ck))
            }
            Hit::Disk(i) => {
                let d = self.disk.as_mut().ok_or("no disk tier")?;
                d.entries[i].used = self.clock;
                d.entries[i].touched = std::time::SystemTime::now();
                // its file not written yet: the checkpoint is still in memory
                if let Some(p) = &d.entries[i].pending {
                    if let Some(ck) = &*p.ck.lock().unwrap() {
                        return Ok(f(ck));
                    }
                }
                if let Ok(f) = std::fs::File::options().write(true).open(&d.entries[i].path) {
                    let _ = f.set_modified(d.entries[i].touched);
                }
                let file = std::fs::File::open(&d.entries[i].path).map_err(|e| format!("{}: {e}", d.entries[i].path.display()))?;
                let ck = read(&mut std::io::BufReader::with_capacity(8 << 20, file)).map_err(|e| e.to_string())?;
                Ok(f(&ck))
            }
        }
    }

    /// Whether `tokens` are cached already, in memory or on disk (then marked as used).
    pub fn touch(&mut self, tokens: &[u32]) -> bool {
        self.clock += 1;
        let c = self.clock;
        if let Some(e) = self.entries.iter_mut().find(|e| e.tokens == tokens) {
            e.used = c;
            return true;
        }
        if let Some(e) = self.disk.as_mut().and_then(|d| d.entries.iter_mut().find(|e| e.tokens == tokens && e.usable())) {
            e.used = c;
            return true;
        }
        false
    }

    /// Keeps `ck` for `tokens`, making room by moving the least recently used to disk (or dropping them without a
    /// disk tier). A checkpoint larger than the whole memory budget goes straight to disk (or is dropped).
    pub fn put(&mut self, tokens: Vec<u32>, ck: Checkpoint) -> bool {
        self.entries.retain(|e| e.tokens != tokens);
        if ck.bytes() > self.budget {
            let c = self.clock + 1;
            self.clock = c;
            return self.spill(Entry { tokens, ck, used: c });
        }
        while self.bytes() + ck.bytes() > self.budget {
            let Some((i, _)) = self.entries.iter().enumerate().min_by_key(|(_, e)| e.used) else { break };
            let e = self.entries.swap_remove(i);
            self.evictions += 1;
            self.spill(e);
        }
        self.clock += 1;
        self.entries.push(Entry { tokens, ck, used: self.clock });
        true
    }

    /// Every checkpoint still in memory onto the disk tier (a stop: the next server takes them back), their files
    /// written before it returns; how many
    pub fn persist_all(&mut self) -> usize {
        let v = std::mem::take(&mut self.entries);
        let n = v.into_iter().map(|e| self.spill(e)).filter(|w| *w).count();
        self.flush();
        n
    }

    /// Until every file handed to the writer's thread is written
    pub fn flush(&self) {
        for p in self.disk.iter().flat_map(|d| d.entries.iter().filter_map(|e| e.pending.as_ref())) {
            p.wait();
        }
    }

    /// An entry out of memory onto the disk tier (stale files and then the least recently used removed to make room):
    /// an entry of it at once, its file written by the writer's thread (this waits only while two are ahead of it)
    fn spill(&mut self, e: Entry) -> bool {
        let Some(d) = &mut self.disk else { return false };
        if e.ck.bytes() > d.budget || d.entries.iter().any(|x| x.tokens == e.tokens && x.usable()) {
            return false;
        }
        d.prune(e.ck.bytes());
        // the drive kept DISK_KEEP free whatever the budget (the files still to be written counted as written): the
        // oldest more go first, else this one is not written
        if let Some(avail) = avail_bytes(&d.dir) {
            let mut avail = avail as i64 - d.entries.iter().map(DiskEntry::queued).sum::<usize>() as i64;
            while avail - (e.ck.bytes() as i64) < DISK_KEEP as i64 {
                let Some((i, _)) = d.entries.iter().enumerate().min_by_key(|(_, x)| x.used) else { break };
                let x = d.entries.swap_remove(i);
                x.drop_file();
                avail += x.bytes as i64;
            }
            if avail - (e.ck.bytes() as i64) < DISK_KEEP as i64 {
                return false;
            }
        }
        d.next += 1;
        let path = d.dir.join(format!("{}.nsck", d.next));
        let bytes = e.ck.bytes();
        let pending = Arc::new(Pending { ck: Mutex::new(Some(e.ck)), status: AtomicU8::new(QUEUED), done: Condvar::new(), dropped: AtomicBool::new(false) });
        if d.jobs.send(Job { pending: pending.clone(), path: path.clone(), tokens: e.tokens.clone() }).is_err() {
            eprintln!("[prompt cache: the writer's thread is gone; {} not written]", path.display());
            return false;
        }
        d.entries.push(DiskEntry { tokens: e.tokens, path, bytes, used: e.used, touched: std::time::SystemTime::now(), pending: Some(pending) });
        true
    }
}

/// What the disk tier leaves free on its drive, whatever its budget
const DISK_KEEP: u64 = 8 << 30;

/// Bytes free to an unprivileged writer on the drive of `p` (statvfs; None when it cannot tell)
fn avail_bytes(p: &std::path::Path) -> Option<u64> {
    #[cfg(feature = "front-door")]
    return crate::drives::space(p).map(|(_, avail)| avail);
    #[cfg(not(feature = "front-door"))]
    {
        let _ = p;
        None
    }
}

impl Disk {
    /// Files unused for the TTL out, then the least recently used until `room` more bytes fit the budget
    fn prune(&mut self, room: usize) {
        let now = std::time::SystemTime::now();
        let ttl = self.ttl;
        // (and those whose write failed)
        self.entries.retain(|e| {
            let keep = now.duration_since(e.touched).unwrap_or_default() <= ttl && e.usable();
            if !keep {
                e.drop_file();
            }
            keep
        });
        while self.entries.iter().map(|x| x.bytes).sum::<usize>() + room > self.budget {
            let Some((i, _)) = self.entries.iter().enumerate().min_by_key(|(_, x)| x.used) else { break };
            let x = self.entries.swap_remove(i);
            x.drop_file();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A checkpoint of so many bytes, all `fill`
    struct Ck(Vec<u8>);

    impl nextcuda_llm::CheckpointState for Ck {
        fn pos(&self) -> usize {
            0
        }
        fn bytes(&self) -> usize {
            self.0.len()
        }
        fn write_to(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
            w.write_all(&self.0)
        }
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    fn ck(n: usize, fill: u8) -> Checkpoint {
        Checkpoint::new(Ck(vec![fill; n]))
    }

    fn read(r: &mut dyn std::io::Read) -> std::io::Result<Checkpoint> {
        let mut v = Vec::new();
        r.read_to_end(&mut v)?;
        Ok(Checkpoint::new(Ck(v)))
    }

    /// What a checkpoint holds: its first byte and its length
    fn held(c: &Checkpoint) -> (u8, usize) {
        let v = &c.get::<Ck>().unwrap().0;
        (v[0], v.len())
    }

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("nextcuda-cache-test-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    fn files(d: &std::path::Path, ext: &str) -> usize {
        std::fs::read_dir(d).unwrap().flatten().flat_map(|sub| std::fs::read_dir(sub.path()).into_iter().flatten().flatten())
            .filter(|f| f.path().extension().is_some_and(|x| x == ext)).count()
    }

    #[test]
    fn a_checkpoint_pushed_to_disk_is_mounted_before_and_after_its_file_is_written() {
        let root = dir("mount");
        let ttl = std::time::Duration::from_secs(3600);
        let mut c = PromptCache::new(100).with_disk(root.clone(), 10_000, "model 1 form", ttl).unwrap();
        c.put(vec![1, 2, 3], ck(80, 7));
        c.put(vec![4, 5, 6], ck(80, 9)); // [1, 2, 3] onto the disk tier
        let (hit, len) = c.best(&[1, 2, 3, 4]).unwrap();
        assert!(matches!(hit, Hit::Disk(_)) && len == 3);
        // at once: from memory or from its file, whichever the writer has reached
        assert_eq!(c.with(hit, &read, held).unwrap(), (7, 80));
        c.flush();
        assert_eq!((files(&root, "nsck"), files(&root, "tok")), (1, 1));
        let (hit, _) = c.best(&[1, 2, 3, 4]).unwrap();
        assert_eq!(c.with(hit, &read, held).unwrap(), (7, 80));
        // a stop writes the one in memory too, and the next server takes both back
        assert_eq!(c.persist_all(), 1);
        drop(c);
        let mut c = PromptCache::new(100).with_disk(root.clone(), 10_000, "model 1 form", ttl).unwrap();
        assert_eq!(c.disk().unwrap().0, 2);
        let (hit, len) = c.best(&[4, 5, 6, 7]).unwrap();
        assert_eq!(len, 3);
        assert_eq!(c.with(hit, &read, held).unwrap(), (9, 80));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn checkpoints_pushed_out_of_the_disk_tier_leave_no_file() {
        let root = dir("evict");
        let mut c = PromptCache::new(100).with_disk(root.clone(), 200, "model 1 form", std::time::Duration::from_secs(3600)).unwrap();
        // each put pushes the one before onto the disk tier, which holds two: the oldest go, written or not
        for i in 0..8u32 {
            c.put(vec![i; 4], ck(80, i as u8));
        }
        c.flush();
        assert_eq!(c.disk().unwrap().0, 2);
        assert_eq!((files(&root, "nsck"), files(&root, "tok")), (2, 2));
        assert_eq!(c.clear(), 3);
        c.flush();
        assert_eq!(files(&root, "nsck"), 0);
        let _ = std::fs::remove_dir_all(&root);
    }
}
