//! How wanted each expert is: its recent uses, older tokens weighing less, plus its rate in earlier runs. The cache
//! evicts the least wanted; the simulator (bin/ergo-store.rs) runs the same code on recorded routing.

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Policy {
    /// tokens after which a use weighs half
    pub half_life: f64,
    /// the earlier runs' rates (uses a token) weigh as this many tokens
    pub prior: f64,
}

impl Default for Policy {
    fn default() -> Policy {
        // chosen by `ergo-store sim`; see docs/ports/ergo-store.md
        Policy { half_life: 64.0, prior: 16.0 }
    }
}

pub struct Heat {
    p: Policy,
    grow: f64,
    /// 1 / the tokens that the recent uses and the prior stand for
    per: f64,
    raw: Vec<f64>,
    prior: Vec<f64>,
    layer_of: Vec<u32>,
    /// what one use of a layer's expert adds now; grows token by token, so older uses weigh less without being touched
    step: Vec<f64>,
    inv: Vec<f64>,
}

impl Heat {
    /// `rates`: uses a token in earlier runs, by expert; `layer_of`: an expert's layer
    pub fn new(p: Policy, layer_of: Vec<u32>, rates: &[f64]) -> Heat {
        let grow = (std::f64::consts::LN_2 / p.half_life.max(1e-3)).exp();
        // uses that halve every `half_life` tokens add up to those of this many
        let per = 1.0 / (grow / (grow - 1.0) + p.prior);
        let layers = layer_of.iter().max().map_or(0, |l| *l as usize + 1);
        Heat { p, grow, per, raw: vec![0.0; layer_of.len()], prior: rates.iter().map(|r| r * p.prior).collect(), layer_of, step: vec![1.0; layers], inv: vec![1.0; layers] }
    }

    /// One token's experts in one layer (indices over all layers; `first`: the layer's first, `n` its experts)
    pub fn token(&mut self, layer: usize, first: usize, n: usize, experts: impl Iterator<Item = usize>) {
        self.step[layer] *= self.grow;
        if self.step[layer] > 1e200 {
            let k = 1.0 / self.step[layer];
            self.raw[first..first + n].iter_mut().for_each(|r| *r *= k);
            self.step[layer] = 1.0;
        }
        self.inv[layer] = 1.0 / self.step[layer];
        for x in experts {
            self.raw[x] += self.step[layer];
        }
    }

    /// Expected uses a token (at most 1)
    pub fn of(&self, x: usize) -> f64 {
        (self.raw[x] * self.inv[self.layer_of[x] as usize] + self.prior[x]) * self.per
    }

    pub fn policy(&self) -> Policy {
        self.p
    }
}
