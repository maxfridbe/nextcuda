//! The routing counts kept across runs: how often each expert was used, which chooses the VRAM's at the next load.

use super::{experts, Moe};
use nextcuda_gguf::Gguf;
use std::path::Path;

/// Earlier runs weigh at most this many tokens: a session of as many halves their say, so new work shows soon
const CAP: f64 = 10_000.0;
const HEAD: &str = "nextcuda ergo routing 1";

pub struct Profile {
    pub tokens: f64,
    /// uses by expert, over all layers
    pub counts: Vec<f64>,
}

/// What must match for counts to be about the same experts: each MoE layer's count and bytes
fn shape(layers: &[Option<Moe>]) -> String {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for (l, m) in layers.iter().enumerate() {
        let Some(m) = m else { continue };
        for v in [l, m.experts, m.up.stride, m.down.stride, m.up.offset as usize] {
            for b in (v as u64).to_le_bytes() {
                h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
            }
        }
    }
    format!("{h:016x}")
}

impl Profile {
    pub fn new(layers: &[Option<Moe>]) -> Profile {
        Profile { tokens: 0.0, counts: vec![0.0; layers.iter().flatten().map(|m| m.experts).sum()] }
    }

    /// Uses a token, by expert (all 0 without counts)
    pub fn rates(&self) -> Vec<f64> {
        let k = if self.tokens > 0.0 { 1.0 / self.tokens } else { 0.0 };
        self.counts.iter().map(|c| c * k).collect()
    }

    /// A model file's profile, for the tools
    pub fn read(p: &Path, f: &Gguf) -> Result<Profile, String> {
        Profile::load(p, &experts(f).map_err(|x| x.0)?.0)
    }

    /// Counts from elsewhere (uses by expert, over all layers) as a model file's profile
    pub fn write(p: &Path, f: &Gguf, tokens: f64, counts: Vec<f64>) -> Result<(), String> {
        let layers = experts(f).map_err(|x| x.0)?.0;
        if counts.len() != Profile::new(&layers).counts.len() {
            return Err(format!("{} counts", counts.len()));
        }
        Profile { tokens, counts }.save(p, &layers)
    }

    /// One token's experts in a layer (`first`: the layer's first over all). Tokens are the first layer's rows.
    pub fn token(&mut self, first: usize, ids: &[usize]) {
        if first == 0 {
            self.tokens += 1.0;
        }
        for &x in ids {
            self.counts[first + x] += 1.0;
        }
    }

    pub fn load(p: &Path, layers: &[Option<Moe>]) -> Result<Profile, String> {
        let s = std::fs::read_to_string(p).map_err(|x| format!("{}: {x}", p.display()))?;
        let mut it = s.lines();
        let bad = |w: &str| format!("{}: {w}", p.display());
        if it.next() != Some(HEAD) {
            return Err(bad("not a routing profile"));
        }
        if it.next() != Some(shape(layers).as_str()) {
            return Err(bad("made with another model file"));
        }
        let tokens: f64 = it.next().and_then(|v| v.parse().ok()).ok_or_else(|| bad("no token count"))?;
        let counts: Vec<f64> = it.flat_map(|l| l.split(' ')).map(|v| v.parse::<f64>()).collect::<Result<_, _>>().map_err(|_| bad("a count that is no number"))?;
        let mut r = Profile::new(layers);
        if counts.len() != r.counts.len() || !tokens.is_finite() || tokens < 0.0 || counts.iter().any(|c| !c.is_finite() || *c < 0.0) {
            return Err(bad("damaged"));
        }
        let k = (CAP / tokens.max(1.0)).min(1.0);
        r.tokens = tokens * k;
        r.counts = counts.into_iter().map(|c| c * k).collect();
        Ok(r)
    }

    /// Written beside `p` and renamed, so a crash leaves the old one
    pub fn save(&self, p: &Path, layers: &[Option<Moe>]) -> Result<(), String> {
        let mut s = format!("{HEAD}\n{}\n{:.1}\n", shape(layers), self.tokens);
        for m in layers.iter().flatten() {
            let row: Vec<String> = self.counts[m.first..m.first + m.experts].iter().map(|c| format!("{c:.1}")).collect();
            s += &row.join(" ");
            s.push('\n');
        }
        let tmp = p.with_extension(format!("tmp{}", std::process::id()));
        std::fs::write(&tmp, s).and_then(|_| std::fs::rename(&tmp, p)).map_err(|x| format!("{}: {x}", p.display()))
    }
}
