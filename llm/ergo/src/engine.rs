//! The engine behind the runtime's `Engine` contract (`nextcuda-llm`): sessions, the decode step, and checkpoints of a
//! conversation's key / value rows (a sliding layer's: the ones its window can still reach). `kind()` is its registry entry.

use std::any::Any;
use std::sync::{Arc, Mutex};

use nextcuda_core::{At, DevBuf, EngineOption, Gpu, Result};
use nextcuda_gguf::Gguf;
use nextcuda_llm::{Checkpoint, CheckpointState, Decoder, DecoderState, Engine, EngineKind, GpuInfo, LoadOptions, Sampler, Session, SessionState, Tap};

use crate::{e, Ergo, Options, BACK};

pub const ARCH: &str = "ergo";

pub const OPTIONS: &[EngineOption] = &[
    EngineOption { name: "reserve-mib", env: "NS_ERGO_RESERVE_MIB", value: "MIB", help: "VRAM kept free beside the weights and caches (default 400)", at: At::Load },
    EngineOption { name: "dense", env: "NS_ERGO_DENSE", value: "SPEC", help: "the dense matrices' types on the card: file (as stored), q4k, q5k, or a list such as q4k,attn_output=q5k,output=file; the routed experts stay as they are", at: At::Load },
    EngineOption { name: "imatrix", env: "NS_ERGO_IMATRIX", value: "FILE", help: "the importance matrix the smaller dense matrices' errors are weighted by (default: ergo-imatrix.gguf beside the model)", at: At::Load },
    EngineOption { name: "ram-gib", env: "NS_ERGO_RAM_GIB", value: "GIB", help: "RAM for experts (default: what is available but 10)", at: At::Load },
    EngineOption { name: "pinned", env: "NS_ERGO_PINNED", value: "0|1", help: "0: the experts' RAM is ordinary memory, not page-locked (the default): the CPU multiplies all of it then, where the card otherwise takes a part over PCIe", at: At::Load },
    EngineOption { name: "threads", env: "NS_ERGO_THREADS", value: "N", help: "CPU threads for the experts in RAM (default: the physical cores)", at: At::Load },
    EngineOption { name: "experts", env: "NS_ERGO_EXPERTS", value: "store|file", help: "file: every expert copied to the GPU from the mapped file, the slow path the others are checked against", at: At::Load },
    EngineOption { name: "profile", env: "NS_ERGO_PROFILE", value: "FILE", help: "the routing counts of earlier runs, read at the start and written at the end: which experts are held from the start", at: At::Load },
    EngineOption { name: "group", env: "NS_ERGO_GROUP", value: "ROWS", help: "rows of a prompt each layer goes over before the next: an expert is brought once for all of them (default 2048)", at: At::Load },
    EngineOption { name: "ahead", env: "NS_ERGO_AHEAD", value: "0..3", help: "layers ahead whose routers guess which experts to read from the file early (default 0)", at: At::Load },
];

pub fn kind() -> EngineKind {
    EngineKind { archs: &[ARCH], name: "Amazon Ergo (sliding / global attention, squared-ReLU mixture of experts), one card, experts in host memory", load, info, kernels: None,
                 chat: nextcuda_tok::ergo_chat, options: OPTIONS, prepare: None }
}

fn info(f: &Gguf) -> std::result::Result<String, String> {
    let g = crate::Geometry::read(f)?;
    let moe = g.experts.iter().filter(|n| **n > 0).count();
    let (lo, hi) = (g.experts.iter().filter(|n| **n > 0).min().unwrap_or(&0), g.experts.iter().max().unwrap_or(&0));
    let per = if lo == hi { format!("{lo}") } else { format!("{lo} to {hi}") };
    Ok(format!("{ARCH}: {} layers of {} ({} dense of {}, {moe} MoE: {} of {per} experts of {}, a shared expert of {}), {} / {} heads of {}, {} layers sliding over {} tokens, vocabulary {}\n",
               g.layers, g.n_embd, g.dense_layers, g.n_ff, g.used, g.n_ff_exp, g.n_ff_shared, g.heads, g.heads_kv, g.head, g.sliding.iter().filter(|s| **s).count(), g.window, g.vocab))
}

/// The loaded model as the server drives it: one pass at a time
pub struct Served {
    m: Ergo,
    work: Mutex<()>,
}

impl Options {
    /// The options of the environment (`--opt-NAME`) for a context of `ctx`
    pub fn of_env(gpu: usize, ctx: usize, sessions: usize) -> Options {
        let reserve_mib = std::env::var("NS_ERGO_RESERVE_MIB").ok().and_then(|v| v.parse().ok()).unwrap_or(400);
        let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
        Options {
            gpu,
            ctx,
            sessions,
            reserve_mib,
            dense: var("NS_ERGO_DENSE").unwrap_or_else(|| "file".into()),
            imatrix: var("NS_ERGO_IMATRIX").map(Into::into),
            store: var("NS_ERGO_EXPERTS").is_none_or(|v| v != "file"),
            ram_gib: var("NS_ERGO_RAM_GIB").and_then(|v| v.parse().ok()),
            pinned: var("NS_ERGO_PINNED").is_none_or(|v| v != "0"),
            trace: var("NS_ERGO_TRACE").map(Into::into),
            threads: var("NS_ERGO_THREADS").and_then(|v| v.parse().ok()).unwrap_or(0),
            profile: var("NS_ERGO_PROFILE").map(Into::into),
            group: var("NS_ERGO_GROUP").and_then(|v| v.parse().ok()).unwrap_or(2048),
            ahead: var("NS_ERGO_AHEAD").and_then(|v| v.parse().ok()).unwrap_or(0),
            serial: var("NS_ERGO_SERIAL").is_some_and(|v| v == "1"),
        }
    }
}

fn load<'g>(f: &'g Gguf, gpus: &[Arc<Gpu>], o: &LoadOptions, log: &mut dyn FnMut(String)) -> Result<Box<dyn Engine + 'g>> {
    let path = f.paths.first().ok_or_else(|| e("a model without files"))?;
    // (no plan for "as much as fits": a context of 8K then)
    let ctx = if o.kv.0 == usize::MAX { 8192 } else { o.kv.0.max(256) };
    let m = Ergo::load(path, &Options::of_env(gpus.first().map_or(0, |g| g.index), ctx, o.kv.1), log)?;
    Ok(Box::new(Served { m, work: Mutex::new(()) }))
}

impl SessionState for crate::Session {
    fn pos(&self) -> usize {
        self.pos
    }
    fn max_ctx(&self) -> usize {
        self.max_ctx
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Generation from a fed prompt: the logits to draw the next token from, or the committed token not fed yet
pub struct ErgoDecoder {
    logits: Option<Vec<f32>>,
    next: Option<u32>,
}

impl DecoderState for ErgoDecoder {
    fn drafts(&self) -> (u64, u64) {
        (0, 0)
    }
    fn pending(&mut self) -> Option<u32> {
        self.next.take()
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// A conversation's state in host memory: each layer's key, then value rows of the positions kept, per key head
pub struct ErgoCheckpoint {
    pos: usize,
    bufs: Vec<Vec<u8>>,
    bytes: usize,
}

const MAGIC: &[u8; 5] = b"NSERG";

impl CheckpointState for ErgoCheckpoint {
    fn pos(&self) -> usize {
        self.pos
    }
    fn bytes(&self) -> usize {
        self.bytes
    }
    fn write_to(&self, w: &mut dyn std::io::Write) -> std::io::Result<()> {
        w.write_all(MAGIC)?;
        for x in [self.pos, self.bufs.len()] {
            w.write_all(&(x as u64).to_le_bytes())?;
        }
        for b in &self.bufs {
            w.write_all(&(b.len() as u64).to_le_bytes())?;
            w.write_all(b)?;
        }
        Ok(())
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

fn read_checkpoint(r: &mut dyn std::io::Read) -> std::io::Result<ErgoCheckpoint> {
    let u = |r: &mut dyn std::io::Read| -> std::io::Result<usize> {
        let mut b = [0u8; 8];
        r.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b) as usize)
    };
    let mut magic = [0u8; 5];
    r.read_exact(&mut magic)?;
    if &magic != MAGIC {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "not an ergo checkpoint"));
    }
    let (pos, n) = (u(r)?, u(r)?);
    let mut bufs = Vec::with_capacity(n.min(1024));
    for _ in 0..n {
        let mut v = vec![0u8; u(r)?];
        r.read_exact(&mut v)?;
        bufs.push(v);
    }
    let bytes = bufs.iter().map(|b| b.len()).sum();
    Ok(ErgoCheckpoint { pos, bufs, bytes })
}

/// Positions [lo, hi) in a ring of `cap` rows: (row, rows after lo, count) of each unbroken stretch
fn stretches(lo: usize, hi: usize, cap: usize) -> Vec<(usize, usize, usize)> {
    let mut v = Vec::new();
    let mut p = lo;
    while p < hi {
        let n = (cap - p % cap).min(hi - p);
        v.push((p % cap, p - lo, n));
        p += n;
    }
    v
}

fn sess(s: &Session) -> Result<&crate::Session> {
    s.get().ok_or_else(|| e("a session of another engine"))
}

fn sess_mut(s: &mut Session) -> Result<&mut crate::Session> {
    s.get_mut().ok_or_else(|| e("a session of another engine"))
}

impl Ergo {
    /// The first position a checkpoint at `pos` keeps of layer l
    fn kept_from(&self, l: usize, pos: usize) -> usize {
        if self.g.sliding[l] { pos.saturating_sub(self.g.window - 1 + BACK) } else { 0 }
    }

    pub fn save(&self, s: &crate::Session) -> Result<ErgoCheckpoint> {
        let (hk, row) = (self.g.heads_kv, self.g.head * 2);
        self.gpu.sync()?;
        let mut bufs = Vec::with_capacity(s.kv.len() * 2);
        for (l, kv) in s.kv.iter().enumerate() {
            // (after a rollback the oldest of these rows may have been written over: never one the window reaches)
            let lo = self.kept_from(l, s.pos);
            let n = s.pos - lo;
            for c in [&kv.k, &kv.v] {
                let mut b = vec![0u8; hk * n * row];
                for h in 0..hk {
                    for (slot, off, m) in stretches(lo, s.pos, kv.cap) {
                        let at = (h * n + off) * row;
                        c.read((h * kv.cap + slot) * row, &mut b[at..at + m * row])?;
                    }
                }
                bufs.push(b);
            }
        }
        let bytes = bufs.iter().map(|b| b.len()).sum();
        Ok(ErgoCheckpoint { pos: s.pos, bufs, bytes })
    }

    pub fn restore(&self, s: &mut crate::Session, ck: &ErgoCheckpoint) -> Result<()> {
        let (hk, row) = (self.g.heads_kv, self.g.head * 2);
        if ck.pos > s.max_ctx || ck.bufs.len() != s.kv.len() * 2 {
            return Err(e(format!("a checkpoint of {} tokens and {} buffers into a session of {}", ck.pos, ck.bufs.len(), s.max_ctx)));
        }
        for (l, (kv, bs)) in s.kv.iter().zip(ck.bufs.chunks_exact(2)).enumerate() {
            let lo = self.kept_from(l, ck.pos);
            let n = ck.pos - lo;
            for (c, b) in [&kv.k, &kv.v].into_iter().zip(bs) {
                if b.len() != hk * n * row {
                    return Err(e("a checkpoint of another shape"));
                }
                for h in 0..hk {
                    for (slot, off, m) in stretches(lo, ck.pos, kv.cap) {
                        let at = (h * n + off) * row;
                        c.write((h * kv.cap + slot) * row, &b[at..at + m * row])?;
                    }
                }
            }
        }
        s.pos = ck.pos;
        s.high = ck.pos;
        Ok(())
    }

    pub fn copy_session(&self, dst: &mut crate::Session, src: &crate::Session) -> Result<()> {
        let (hk, row) = (self.g.heads_kv, self.g.head * 2);
        if src.pos > dst.max_ctx {
            return Err(e(format!("a session of {} tokens into one of {}", src.pos, dst.max_ctx)));
        }
        // rings of other sizes (a short context's): through the checkpoint form
        if dst.kv.iter().zip(&src.kv).zip(&self.g.sliding).any(|((d, s), sl)| *sl && d.cap != s.cap) {
            return self.restore(dst, &self.save(src)?);
        }
        let copy = |d: &DevBuf, s: &DevBuf, dc: usize, sc: usize, n: usize| d.copy_2d(0, dc * row, s, 0, sc * row, n * row, hk);
        for ((d, s), sl) in dst.kv.iter().zip(&src.kv).zip(&self.g.sliding) {
            let n = if *sl { s.cap.min(src.high) } else { src.pos };
            if n > 0 {
                copy(&d.k, &s.k, d.cap, s.cap, n)?;
                copy(&d.v, &s.v, d.cap, s.cap, n)?;
            }
        }
        dst.pos = src.pos;
        dst.high = src.high;
        Ok(())
    }
}

impl Engine for Served {
    fn arch(&self) -> &'static str {
        ARCH
    }
    fn load_seconds(&self) -> f64 {
        self.m.load_s
    }
    fn has_draft(&self) -> bool {
        false
    }
    fn prefill_chunk(&self) -> usize {
        self.m.group
    }
    fn max_verify(&self) -> usize {
        BACK
    }
    fn cache_fingerprint(&self) -> String {
        "ergo f16-kv nserg-1".into()
    }
    fn session(&self, max_ctx: usize) -> Result<Session> {
        Ok(Session::new(self.m.session(max_ctx)?))
    }
    fn reset_session(&self, s: &mut Session) -> Result<()> {
        let s = sess_mut(s)?;
        s.pos = 0;
        s.high = 0;
        Ok(())
    }
    fn copy_session(&self, dst: &mut Session, src: &Session) -> Result<()> {
        let _w = self.work.lock().unwrap();
        self.m.copy_session(sess_mut(dst)?, sess(src)?)
    }
    fn feed(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        Ok(self.feed_until(s, tokens, &|_| false, tap)?.1)
    }
    fn feed_until(&self, s: &mut Session, tokens: &[u32], stop: &(dyn Fn(usize) -> bool + Sync), _tap: Tap) -> Result<(usize, Vec<f32>)> {
        let _w = self.work.lock().unwrap();
        let (done, mut out) = self.m.feed(sess_mut(s)?, tokens, 1, &|n| stop(n))?;
        Ok((done, out.pop().unwrap_or_default()))
    }
    fn forward(&self, s: &mut Session, tokens: &[u32], tap: Tap) -> Result<Vec<f32>> {
        Ok(self.forward_rows(s, tokens, 1, tap)?.pop().unwrap_or_default())
    }
    fn forward_rows(&self, s: &mut Session, tokens: &[u32], n_out: usize, tap: Tap) -> Result<Vec<Vec<f32>>> {
        let _w = self.work.lock().unwrap();
        self.m.pass(sess_mut(s)?, tokens, n_out, Some(tap))
    }
    fn rollback(&self, s: &mut Session, keep: usize) -> Result<()> {
        let s = sess_mut(s)?;
        let back = s.last.checked_sub(keep).ok_or_else(|| e(format!("keeping {keep} rows of a pass of {}", s.last)))?;
        s.last = keep;
        self.m.rollback_to(s, s.pos - back)
    }
    fn forward_batch(&self, sessions: &mut [&mut Session], tokens: &[u32], _tap: Tap) -> Result<Vec<Vec<f32>>> {
        let _w = self.work.lock().unwrap();
        let mut out = Vec::with_capacity(tokens.len());
        for (s, t) in sessions.iter_mut().zip(tokens) {
            out.push(self.m.pass(sess_mut(s)?, &[*t], 1, None)?.pop().unwrap_or_default());
        }
        Ok(out)
    }
    fn batches(&self) -> bool {
        false
    }
    fn decoder(&self, logits: Vec<f32>, _draft: bool) -> Decoder {
        Decoder::new(ErgoDecoder { logits: Some(logits), next: None })
    }
    fn decoder_after(&self, next: u32, _draft: bool) -> Decoder {
        Decoder::new(ErgoDecoder { logits: None, next: Some(next) })
    }
    fn step(&self, s: &mut Session, d: &mut Decoder, smp: &mut dyn Sampler, _tap: Tap) -> Result<Vec<u32>> {
        let d = d.get_mut::<ErgoDecoder>().ok_or_else(|| e("a decoder of another engine"))?;
        let y = match (d.logits.take(), d.next.take()) {
            (Some(l), _) => smp.sample(&l),
            (None, Some(x)) => {
                let _w = self.work.lock().unwrap();
                smp.sample(&self.m.pass(sess_mut(s)?, &[x], 1, None)?.pop().unwrap_or_default())
            }
            (None, None) => return Err(e("a decoder with nothing to draw from")),
        };
        d.next = Some(y);
        Ok(vec![y])
    }
    fn save(&self, s: &Session) -> Result<Checkpoint> {
        let _w = self.work.lock().unwrap();
        Ok(Checkpoint::new(self.m.save(sess(s)?)?))
    }
    fn restore(&self, s: &mut Session, ck: &Checkpoint) -> Result<()> {
        let _w = self.work.lock().unwrap();
        self.m.restore(sess_mut(s)?, ck.get::<ErgoCheckpoint>().ok_or_else(|| e("a checkpoint of another engine"))?)
    }
    fn read_checkpoint(&self, r: &mut dyn std::io::Read) -> std::io::Result<Checkpoint> {
        Ok(Checkpoint::new(read_checkpoint(r)?))
    }
    fn gpu_info(&self) -> Vec<GpuInfo> {
        let g = self.m.gpu();
        let (total, free) = g.memory().unwrap_or((0, None));
        vec![GpuInfo { index: g.index, name: g.name.clone(), pci: g.pci.clone(), total, free, layers: (0, self.m.g.layers as u64), expert_slots: 0, host_slots: 0 }]
    }
    fn report(&self, tokens: usize) -> Vec<String> {
        vec![format!("ergo: {tokens} tokens; {:?}", self.m.times.lock().unwrap())]
    }
}

#[cfg(test)]
mod tests {
    use super::stretches;

    #[test]
    fn a_rings_stretches_cover_the_positions_once() {
        assert_eq!(stretches(0, 5, 8), vec![(0, 0, 5)]);
        assert_eq!(stretches(6, 14, 8), vec![(6, 0, 2), (0, 2, 6)]);
        assert_eq!(stretches(8, 16, 8), vec![(0, 0, 8)]);
        assert!(stretches(3, 3, 8).is_empty());
    }
}
