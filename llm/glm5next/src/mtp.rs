//! The MTP block as a drafter: an MLA layer with its own experts that reads each trunk row together with the token after it
//! and guesses the one after that; a chain goes on from its own output. After nextsycl's mtp_run and mtp_chain (the trunk
//! rows as ds4 takes them: the mean of the streams, before the output norm).

use std::time::Instant;

use nextcuda_core::{DevBuf, Result};

use crate::card::{run, SMALL};
use crate::{e, Glm, Latent, Role, Session, CHUNK};

/// The draft block's state in a conversation
pub struct Pending {
    pub(crate) cache: Latent,
    /// the trunk's rows it has not read: [rows][n_embd], their first position, the tokens after each but the last
    pub(crate) hid: DevBuf,
    pub(crate) rows: usize,
    pub(crate) slot: usize,
    pub(crate) next: Vec<u32>,
    /// its last output and the position after it
    chain: DevBuf,
    chain_pos: Option<usize>,
}

impl Pending {
    pub(crate) fn new(m: &Glm, ctx: usize) -> Result<Pending> {
        let d = m.g.n_embd as usize;
        Ok(Pending { cache: m.latent(ctx)?, hid: DevBuf::f32(m.gpu(), m.opt.group * d)?, rows: 0, slot: 0, next: Vec::new(), chain: DevBuf::f32(m.gpu(), d)?, chain_pos: None })
    }
    pub(crate) fn clear(&mut self) {
        (self.rows, self.chain_pos) = (0, None);
    }
    pub(crate) fn waiting(&self) -> bool {
        self.rows > 0
    }
    /// A pass's rows, for later
    pub(crate) fn leave(&mut self, mean: &DevBuf, pos: usize, tokens: &[u32]) -> Result<()> {
        self.hid.copy_within(0, mean, 0, mean.len)?;
        (self.rows, self.slot, self.next) = (tokens.len(), pos, tokens[1..].to_vec());
        Ok(())
    }
    pub(crate) fn keep(&mut self, n: usize) {
        self.rows = n;
        self.next.truncate(n.saturating_sub(1));
    }
}

/// The drafts of a step, with their chances by the block's own distribution
pub type Drafts = Vec<(u32, f32)>;

impl Glm<'_> {
    /// The block's input and attention for rows `hid` [n][d] and the tokens after them: the stream after its first half
    fn mtp_half(&self, st: &Latent, hid: &DevBuf, tokens: &[u32], pos: usize) -> Result<DevBuf> {
        let (g, c, l) = (&self.g, &self.card, self.g.n_layer as usize);
        let (b, n, d, eps) = (&self.blocks[l], tokens.len(), g.n_embd as usize, g.rms_eps as f32);
        let emb = self.embed(tokens)?;
        let en = c.rms(&emb, b.vec(Role::MtpENorm)?, n, d, eps)?;
        let hn = c.rms(hid, b.vec(Role::MtpHNorm)?, n, d, eps)?;
        let both = c.arena.f32(n * 2 * d)?;
        both.copy_2d(0, d * 8, &en, 0, d * 4, d * 4, n)?;
        both.copy_2d(d * 4, d * 8, &hn, 0, d * 4, d * 4, n)?;
        let cur = c.mm(b.mat(Role::MtpEhProj)?, &both, n)?;
        let an = c.rms(&cur, b.vec(Role::AttnNorm)?, n, d, eps)?;
        let att = self.mla(l, &an, n, st, pos, &mut |_, _| Ok(()))?;
        run!(c, add(cur.fp(), att.fp(), (n * d) as i64))?;
        Ok(cur)
    }

    /// The second half and the head for one row: the logits
    fn mtp_out(&self, cur: &DevBuf, chain: &DevBuf) -> Result<Vec<f32>> {
        let (g, c, l) = (&self.g, &self.card, self.g.n_layer as usize);
        let (b, d, eps) = (&self.blocks[l], g.n_embd as usize, g.rms_eps as f32);
        let x = c.arena.f32(d + g.n_expert as usize)?;
        c.rms_to(cur, b.vec(Role::FfnNorm)?, &x, 1, d, eps)?;
        let y = c.arena.f32(d)?;
        self.moe(l, &x, 1, &y, None, &mut |_, _| Ok(()))?;
        run!(c, add(y.fp(), cur.fp(), d as i64))?;
        chain.copy_within(0, &y, 0, d * 4)?;
        let h = c.rms(&y, b.vec(Role::MtpHeadNorm)?, 1, d, eps)?;
        c.mm(&self.output, &h, 1)?.to_f32()
    }

    /// Reads the waiting rows, `next` the token after the last; the stream of the last row when `last`
    fn mtp_read(&self, m: &mut Pending, next: u32, last: bool) -> Result<Option<DevBuf>> {
        let d = self.g.n_embd as usize;
        let mut toks = std::mem::take(&mut m.next);
        toks.push(next);
        let n = std::mem::take(&mut m.rows);
        if n == 0 || toks.len() != n {
            return Err(e("the draft block has no rows to read"));
        }
        // (the last rows apart, in a short part: what is drafted from them goes through the decode products)
        let mut r = 0;
        self.begin(n)?;
        while r < n {
            self.card.arena.reset();
            let k = if n - r <= SMALL { n - r } else { CHUNK.min(n - r - 1) };
            let cur = self.mtp_half(&m.cache, &m.hid.view(r * d * 4, k * d * 4)?, &toks[r..r + k], m.slot + r)?;
            r += k;
            if r == n && last {
                return Ok(Some(cur.view((k - 1) * d * 4, d * 4)?));
            }
        }
        Ok(None)
    }

    pub(crate) fn mtp_catch_up(&self, s: &mut Session, next: u32) -> Result<()> {
        if let Some(m) = &mut s.mtp {
            self.mtp_read(m, next, false)?;
        }
        Ok(())
    }

    /// Up to `max` drafts after `next`, the token drawn from the session's last row: while each one's chance is at least
    /// `floor` and that of all of them being right at least `all`
    pub fn draft(&self, s: &mut Session, next: u32, max: usize, floor: f32, all: f32) -> Result<Drafts> {
        let max = max.min(s.max_ctx.saturating_sub(s.pos + 1));
        let Some(m) = s.mtp.as_mut().filter(|m| m.waiting() && max > 0) else { return Ok(Vec::new()) };
        let t0 = Instant::now();
        let (mut out, mut prod) = (Drafts::new(), 1f32);
        let end = m.slot + m.rows;
        let cur = self.mtp_read(m, next, true)?.ok_or_else(|| e("no row to draft from"))?;
        let mut l = self.mtp_out(&cur, &m.chain)?;
        m.chain_pos = Some(end);
        loop {
            let (x, p) = top(&l);
            prod *= 0.25 + 0.75 * p;
            if p < floor || prod < all {
                break;
            }
            out.push((x, p));
            if out.len() == max {
                break;
            }
            // its cache at this position is written over when the verified row comes
            let pos = m.chain_pos.take().ok_or_else(|| e("no chain"))?;
            self.card.arena.reset();
            let cur = self.mtp_half(&m.cache, &m.chain, &[x], pos)?;
            l = self.mtp_out(&cur, &m.chain)?;
            m.chain_pos = Some(pos + 1);
        }
        self.card.section("draft block")?;
        self.times.lock().unwrap_or_else(|x| x.into_inner()).draft += t0.elapsed().as_secs_f64();
        Ok(out)
    }
}

/// The likeliest token and its probability
pub fn top(l: &[f32]) -> (u32, f32) {
    let (mut k, mut m) = (0, f32::NEG_INFINITY);
    for (i, v) in l.iter().enumerate() {
        if *v > m {
            (k, m) = (i, *v);
        }
    }
    (k as u32, 1.0 / crate::cpu::sum_exp(l, m))
}
