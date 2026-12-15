//! The memory plan: what goes on the card, in page-locked RAM and on the drive, from what the device and the machine
//! report (docs/ports/deepseek41.md, sections 2 and 3). The routed experts (132 GB in the 1214 IQ2_XXS file) do not fit
//! RAM: the card keeps a cache of them, page-locked RAM the next tier, the file the rest (read with O_DIRECT, as ergo's
//! store does). The Engram table stays in the file (24 rows of 110 bytes a token).

use nextcuda_gguf::Gguf;

use crate::model::{class, expert_bytes, Class, Drafter, Hp, Layer};

const GIB: f64 = (1u64 << 30) as f64;

/// What the plan is made for
#[derive(Clone, Debug)]
pub struct Want {
    /// tokens of context (all sessions together) and sessions
    pub ctx: usize,
    pub sessions: usize,
    /// rows a prompt pass takes at most
    pub chunk: usize,
    /// VRAM kept free beside everything, bytes
    pub reserve: u64,
    /// RAM kept free for the machine and the page cache, bytes
    pub keep_free: u64,
    /// page-locked RAM for experts at most (None: what the machine can give)
    pub pin_cap: Option<u64>,
    /// VRAM for experts at most (None: what is left)
    pub expert_cap: Option<u64>,
}

/// What the device and the machine report
#[derive(Clone, Debug)]
pub struct Machine {
    /// the card's free memory (or its total when it is not opened), bytes
    pub vram: Option<u64>,
    /// MemAvailable and MemTotal
    pub ram_available: u64,
    pub ram_total: u64,
}

impl Machine {
    pub fn host() -> (u64, u64) {
        let s = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
        let get = |k: &str| s.lines().find(|l| l.starts_with(k)).and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok()).map_or(0, |kb| kb << 10);
        (get("MemAvailable:"), get("MemTotal:"))
    }
}

/// The plan's numbers, bytes
#[derive(Clone, Debug, Default)]
pub struct Plan {
    pub dense: u64,
    pub embed: u64,
    pub engram: u64,
    pub experts: u64,
    pub n_experts: u64,
    /// the mean bytes of an expert (gate + up + down) and the largest
    pub expert_mean: u64,
    pub expert_max: u64,
    /// per token of context: the compressed rows of the 4 source layers (f32)
    pub cache_per_token: u64,
    pub cache: u64,
    /// the raw windows, the compressor states, the Engram's history
    pub fixed: u64,
    /// a prompt pass's buffers
    pub work: u64,
    pub vram: Option<u64>,
    /// VRAM, page-locked RAM and the file's share of the experts, bytes
    pub vram_experts: u64,
    pub pinned_experts: u64,
    pub file_experts: u64,
    /// RAM left to the machine (its page cache) after the pinned tier
    pub ram_left: u64,
    /// a token's routed experts, mean bytes, and the share expected from the file if routing were uniform
    pub token_bytes: u64,
    pub notes: Vec<String>,
}

/// Bytes of VRAM a prompt pass of `t` rows takes beside the weights and the caches (f32 activations; the indexer's scores
/// a row of the whole context, the candidate blocks' an eighth of it)
pub fn work_bytes(hp: &Hp, t: usize, ctx: usize) -> u64 {
    let (c, h, d, ff, k) = (hp.n_embd, hp.n_head, hp.head_dim, hp.ffn_expert, hp.n_used);
    let row = 2 * hp.hc * c            // the streams, in and out
        + 4 * c                        // the half's input, its norm, the output and the FFN's
        + 2 * h * d                    // q and the attention's output
        + hp.q_lora + 4 * d            // q_a, kv, the compressor's two products
        + hp.o_groups * hp.o_lora      // o_a's
        + hp.idx_heads * (hp.idx_dim + 1)
        + ctx + ctx.div_ceil(hp.cand_block) + hp.idx_top_k + hp.cand_blocks
        + k * (3 * ff + c) + 3 * ff + c // the routed experts' gate, up, middle and down; the shared expert's
        + 64; // the mixes
    (row * t * 4) as u64 + (hp.n_vocab * 4) as u64
}

pub fn plan(f: &Gguf, hp: &Hp, layers: &[Layer], drafter: Option<&Drafter>, w: &Want, m: &Machine) -> Plan {
    let mut p = Plan { vram: m.vram, ..Plan::default() };
    for t in &f.tensors {
        match class(t) {
            Class::Dense => p.dense += t.bytes,
            Class::Embed => p.embed += t.bytes,
            Class::Engram => p.engram += t.bytes,
            Class::Experts => p.experts += t.bytes,
        }
    }
    let per: Vec<u64> = layers.iter().map(|l| expert_bytes(hp, l)).collect();
    p.n_experts = (hp.n_expert * layers.len()) as u64;
    p.expert_mean = p.experts / p.n_experts.max(1);
    p.expert_max = per.iter().copied().max().unwrap_or(0);
    p.token_bytes = hp.n_used as u64 * per.iter().sum::<u64>();
    // the compressed rows: 640 floats (512 latent | 128 index key) a row; a ratio-r source layer writes ctx / r rows
    let srcs: Vec<&Layer> = layers.iter().filter(|l| l.compressor).collect();
    let row = ((hp.head_dim + hp.idx_dim) * 4) as u64;
    p.cache_per_token = srcs.iter().map(|l| row / l.ratio.max(1) as u64).sum();
    p.cache = p.cache_per_token * w.ctx as u64;
    // the windows hold the last `window` rows and a prompt pass's
    let ring = (hp.window + w.chunk) as u64;
    p.fixed = w.sessions as u64 * (layers.len() as u64 * ring * hp.head_dim as u64 * 4 + srcs.len() as u64 * 2 * 2 * hp.head_dim as u64 * 4);
    p.work = work_bytes(hp, w.chunk, w.ctx);
    // the drafter: its experts page-locked on the host, the rest on the card
    let (d_host, d_card) = drafter.map_or((0, 0), |d| (d.expert_bytes, d.other_bytes));
    let on_card = p.dense + p.cache + p.fixed + p.work + w.reserve + d_card;
    p.vram_experts = match m.vram {
        Some(v) => v.saturating_sub(on_card),
        None => 0,
    };
    if let Some(cap) = w.expert_cap {
        p.vram_experts = p.vram_experts.min(cap);
    }
    p.vram_experts = p.vram_experts.min(p.experts);
    // page-locked RAM: what the machine can give less what it keeps, the token table beside it
    let can = m.ram_available.saturating_sub(w.keep_free + p.embed + d_host);
    p.pinned_experts = can.min(w.pin_cap.unwrap_or(u64::MAX)).min(p.experts - p.vram_experts);
    p.file_experts = p.experts - p.vram_experts - p.pinned_experts;
    p.ram_left = m.ram_available.saturating_sub(p.pinned_experts + p.embed + d_host);
    if m.vram.is_some_and(|v| v < on_card) {
        p.notes.push(format!("the card has {:.2} GiB, less than the {:.2} GiB the dense weights, caches and work buffers take", m.vram.unwrap_or(0) as f64 / GIB, on_card as f64 / GIB));
    }
    if p.file_experts > 0 {
        p.notes.push(format!("{:.1} GiB of experts stay in the file: read on demand with O_DIRECT (a missing expert ~{:.1} MB)", p.file_experts as f64 / GIB,
                             p.expert_mean as f64 / 1e6));
    }
    if let Some(d) = drafter {
        p.notes.push(format!("drafter {} ({} blocks of {} rows, {} experts of {} used, {}: {:.2} GiB of experts + {:.2} GiB else; target layers {:?}): with the target's dense \
                              weights on one card it leaves little VRAM for target experts - its experts page-locked on the host, multiplied there",
                             d.path.file_name().and_then(|n| n.to_str()).unwrap_or("?"), d.blocks, d.block_size, d.n_expert, d.n_used, d.expert_ty.name(),
                             d.expert_bytes as f64 / GIB, d.other_bytes as f64 / GIB, d.target_layers));
    }
    p
}

impl std::fmt::Display for Plan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let g = |b: u64| b as f64 / GIB;
        let share = |b: u64| if self.experts == 0 { 0.0 } else { 100.0 * b as f64 / self.experts as f64 };
        writeln!(f, "memory plan (GiB):")?;
        writeln!(f, "  card   dense weights {:.2}, compressed rows {:.2} ({} B a token), windows and states {:.2}, a prompt pass {:.2}", g(self.dense), g(self.cache),
                 self.cache_per_token, g(self.fixed), g(self.work))?;
        match self.vram {
            Some(v) => writeln!(f, "         of {:.2}: experts {:.2} ({:.1}% of them, ~{} experts)", g(v), g(self.vram_experts), share(self.vram_experts),
                                self.vram_experts / self.expert_mean.max(1))?,
            None => writeln!(f, "         (no card reported: no VRAM experts planned)")?,
        }
        writeln!(f, "  RAM    token table {:.2}; experts page-locked {:.2} ({:.1}%, ~{} experts); left to the machine {:.2}", g(self.embed), g(self.pinned_experts),
                 share(self.pinned_experts), self.pinned_experts / self.expert_mean.max(1), g(self.ram_left))?;
        writeln!(f, "  file   experts {:.2} ({:.1}%), the Engram table {:.2}", g(self.file_experts), share(self.file_experts), g(self.engram))?;
        writeln!(f, "  experts {:.2} GiB in all ({} of {:.2} MB mean, {:.2} MB the largest); a token routes {:.2} GB, of it ~{:.2} GB from the file were routing uniform",
                 g(self.experts), self.n_experts, self.expert_mean as f64 / 1e6, self.expert_max as f64 / 1e6, self.token_bytes as f64 / 1e9,
                 self.token_bytes as f64 * share(self.file_experts) / 100.0 / 1e9)?;
        for n in &self.notes {
            writeln!(f, "  - {n}")?;
        }
        Ok(())
    }
}
