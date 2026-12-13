//! How wanted each expert is, in uses a token: its recent uses, older tokens weighing less, over a short and a long
//! memory, plus its rate in earlier runs. The cache evicts the least wanted; the simulator (bin/ergo-store.rs) runs the
//! same code on recorded routing.

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Policy {
    /// tokens after which a use weighs half
    pub half_life: f64,
    /// the same for the long memory, and its share of the score (0: the short one alone)
    pub long: f64,
    pub mix: f64,
    /// the earlier runs' rates (uses a token) weigh as this many tokens
    pub prior: f64,
}

impl Default for Policy {
    fn default() -> Policy {
        // chosen by `ergo-store sim` on recorded routing: docs/ports/ergo-store.md
        Policy { half_life: 32.0, long: 256.0, mix: 0.0, prior: 4.0 }
    }
}

/// Uses that fade with one half-life. What a use adds grows token by token, so the older ones weigh less untouched.
struct Memory {
    grow: f64,
    /// 1 / the tokens the fading uses stand for
    per: f64,
    raw: Vec<f64>,
    /// by layer: what a use adds now, and 1 / that times `per`
    step: Vec<f64>,
    inv: Vec<f64>,
}

impl Memory {
    fn new(half_life: f64, experts: usize, layers: usize, prior: f64) -> Memory {
        let grow = (std::f64::consts::LN_2 / half_life.max(1e-3)).exp();
        // uses that halve every `half_life` tokens add up to those of grow / (grow - 1) tokens
        let per = 1.0 / (grow / (grow - 1.0) + prior);
        Memory { grow, per, raw: vec![0.0; experts], step: vec![1.0; layers], inv: vec![per; layers] }
    }

    fn token(&mut self, layer: usize, all: std::ops::Range<usize>, experts: impl Iterator<Item = usize>) {
        let s = &mut self.step[layer];
        *s *= self.grow;
        if *s > 1e200 {
            let k = 1.0 / *s;
            self.raw[all].iter_mut().for_each(|r| *r *= k);
            *s = 1.0;
        }
        self.inv[layer] = self.per / *s;
        for x in experts {
            self.raw[x] += *s;
        }
    }
}

pub struct Heat {
    short: Memory,
    long: Option<Memory>,
    mix: f64,
    /// the earlier rates' part of the score
    prior: Vec<f64>,
    layer_of: Vec<u32>,
}

impl Heat {
    /// `rates`: uses a token in earlier runs, by expert; `layer_of`: an expert's layer
    pub fn new(p: Policy, layer_of: Vec<u32>, rates: &[f64]) -> Heat {
        let layers = layer_of.iter().max().map_or(0, |l| *l as usize + 1);
        let of = |h| Memory::new(h, layer_of.len(), layers, p.prior);
        let (short, long) = (of(p.half_life), (p.mix > 0.0).then(|| of(p.long)));
        let per = short.per * (1.0 - p.mix) + long.as_ref().map_or(0.0, |l| l.per * p.mix);
        Heat { short, long, mix: p.mix, prior: rates.iter().map(|r| r * p.prior * per).collect(), layer_of }
    }

    /// One token's experts in one layer (indices over all layers; `first`: the layer's first, `n` its experts)
    pub fn token(&mut self, layer: usize, first: usize, n: usize, experts: impl Iterator<Item = usize> + Clone) {
        if let Some(l) = &mut self.long {
            l.token(layer, first..first + n, experts.clone());
        }
        self.short.token(layer, first..first + n, experts);
    }

    /// Expected uses a token (at most 1)
    pub fn of(&self, x: usize) -> f64 {
        let l = self.layer_of[x] as usize;
        let s = self.short.raw[x] * self.short.inv[l];
        let s = match &self.long {
            Some(m) => s * (1.0 - self.mix) + m.raw[x] * m.inv[l] * self.mix,
            None => s,
        };
        s + self.prior[x]
    }
}
