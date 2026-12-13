//! Which of a layer's experts in host memory cross PCIe to the card while the cores multiply the others. Both sides run at
//! once, so the layer takes the longer of the two: a small cost model says how long each would be, and the split with the
//! smallest maximum is taken. An expert costs the link the same for one row or eight and the cores more with each
//! row, so the experts with the most rows cross first. The model starts from a timing at load and is corrected by what
//! layers really took. (After llamAmpere's miss split, `llama-moe-cache-policy.h`: a fitted CPU and GPU branch, minimax, a
//! timing at boot as the prior; the form with rows and the correction are this engine's.) Where an expert is computed
//! changes nothing but the rounding of its activations: no expert is left out.

use super::MAX_ROWS;

/// ms the cores lose for an expert of 16 MB copied beside them from PINNED memory (examples/split_bench.rs, a Xeon W-11955M, 7
/// threads). From pageable memory, which the driver stages, they lose 0.63: set `Cost::contend` so, and expect little of the split
pub const CONTEND: f64 = 0.13;

/// Milliseconds
#[derive(Clone, Debug, PartialEq)]
pub struct Cost {
    /// an expert on the cores at 1 to 8 rows (index rows - 1)
    pub cpu: [f64; MAX_ROWS],
    /// what a layer costs the cores however few experts it has
    pub cpu_base: f64,
    /// how much longer the cores take for each expert copied beside them (the copy reads the same memory)
    pub contend: f64,
    /// an expert over the link, and its product on the card at 1 to 8 rows
    pub copy: f64,
    pub gpu: [f64; MAX_ROWS],
    /// from the first copy's start to the results, beyond the copies and products
    pub gpu_base: f64,
    /// what layers took over what this said, smoothed
    pub cpu_over: f64,
    pub gpu_over: f64,
}

/// A split and what it should take
#[derive(Clone, Debug, PartialEq)]
pub struct Split {
    /// the experts (indices into the rows given) that go to the card, those with the most rows first
    pub card: Vec<usize>,
    pub cpu_ms: f64,
    pub gpu_ms: f64,
}

/// `f` at 1 to 8 rows from timings at some counts: straight lines between them, the last one's slope after it
pub fn by_rows(at: &[(usize, f64)]) -> [f64; MAX_ROWS] {
    assert!(!at.is_empty() && at.windows(2).all(|w| w[0].0 < w[1].0));
    std::array::from_fn(|i| {
        let r = i + 1;
        let hi = at.iter().position(|a| a.0 >= r).unwrap_or(at.len() - 1).max(1).min(at.len() - 1);
        if at.len() == 1 {
            return at[0].1;
        }
        let ((r0, t0), (r1, t1)) = (at[hi - 1], at[hi]);
        (t0 + (t1 - t0) * (r as f64 - r0 as f64) / (r1 - r0) as f64).max(0.0)
    })
}

impl Cost {
    /// Timings of this machine: the cores' at some row counts (ms an expert, a layer's worth at a time), the link's copy of an
    /// expert, the card's product of one at some row counts
    pub fn new(cpu: &[(usize, f64)], copy: f64, gpu: &[(usize, f64)]) -> Cost {
        Cost { cpu: by_rows(cpu), cpu_base: 0.05, contend: 0.0, copy, gpu: by_rows(gpu), gpu_base: 0.1, cpu_over: 1.0, gpu_over: 1.0 }
    }

    /// The timing at load. Either closure does `n` experts for `rows` rows of made-up activations and waits for the results:
    /// `cores` by `cpu::experts`, `card` by the copies and products a layer would make. Their experts must be others at each
    /// call (or lie far apart), or the cores read their caches instead of the memory. The best of three, after one to warm up
    pub fn timed(n: usize, mut cores: impl FnMut(usize), mut card: impl FnMut(usize)) -> Cost {
        fn best(n: usize, rows: usize, f: &mut dyn FnMut(usize)) -> (usize, f64) {
            let one = |f: &mut dyn FnMut(usize)| {
                let t = std::time::Instant::now();
                f(rows);
                t.elapsed().as_secs_f64() * 1e3 / n as f64
            };
            (rows, (0..3).map(|_| one(f)).fold(f64::MAX, f64::min))
        }
        cores(1);
        card(1);
        let c: Vec<_> = [1, 2, 4, 8].iter().map(|&r| best(n, r, &mut cores)).collect();
        let g: Vec<_> = [1, 8].iter().map(|&r| best(n, r, &mut card)).collect();
        // the card's timing has the copy in it; CONTEND is measured with both at work, which a load need not repeat
        Cost { contend: CONTEND, gpu_base: 0.0, cpu_base: 0.0, ..Cost::new(&c, 0.0, &g) }
    }

    fn of(t: &[f64; MAX_ROWS], rows: usize) -> f64 {
        // more rows than one read serves: read again
        (rows / MAX_ROWS) as f64 * t[MAX_ROWS - 1] + if rows % MAX_ROWS > 0 { t[rows % MAX_ROWS - 1] } else { 0.0 }
    }

    /// What the cores and the card take for experts of these rows
    pub fn cpu_ms(&self, rows: impl Iterator<Item = usize>, copied: usize) -> f64 {
        let t: f64 = rows.map(|r| Self::of(&self.cpu, r)).sum();
        if t == 0.0 { 0.0 } else { (self.cpu_base + t + self.contend * copied as f64) * self.cpu_over }
    }

    pub fn gpu_ms(&self, rows: impl Iterator<Item = usize>) -> f64 {
        let t: f64 = rows.map(|r| self.copy + Self::of(&self.gpu, r)).sum();
        if t == 0.0 { 0.0 } else { (self.gpu_base + t) * self.gpu_over }
    }

    /// The best split of experts with `rows` rows each. `cpu_first`, `gpu_first`: ms either side is already busy for (other experts
    /// given to it); `most`: how many the card has staging room for
    pub fn split(&self, rows: &[usize], cpu_first: f64, gpu_first: f64, most: usize) -> Split {
        let mut order: Vec<usize> = (0..rows.len()).filter(|&i| rows[i] > 0).collect();
        order.sort_by_key(|&i| (std::cmp::Reverse(rows[i]), i));
        let mut best: Option<(f64, usize, f64, f64)> = None;
        for k in 0..=order.len().min(most) {
            let c = cpu_first + self.cpu_ms(order[k..].iter().map(|&i| rows[i]), k);
            let g = gpu_first + self.gpu_ms(order[..k].iter().map(|&i| rows[i]));
            // one more on the card only for a gain worth its traffic
            if best.is_none_or(|b| c.max(g) < b.0 * 0.98) {
                best = Some((c.max(g), k, c, g));
            }
        }
        let (_, k, cpu_ms, gpu_ms) = best.expect("the split with none on the card");
        order.truncate(k);
        Split { card: order, cpu_ms, gpu_ms }
    }

    /// What a layer took beside what its split said (ms; a side that had nothing to do: None)
    pub fn took(&mut self, s: &Split, cpu: Option<f64>, gpu: Option<f64>) {
        let fix = |over: &mut f64, said: f64, took: Option<f64>| {
            if let Some(t) = took.filter(|_| said > 0.0) {
                // one stalled layer moves it little
                *over = (*over * (1.0 + 0.02 * ((t / said).clamp(0.5, 2.0) - 1.0))).clamp(0.3, 4.0);
            }
        };
        fix(&mut self.cpu_over, s.cpu_ms, cpu);
        fix(&mut self.gpu_over, s.gpu_ms, gpu);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cost() -> Cost {
        Cost::new(&[(1, 0.6), (4, 0.9), (8, 1.4)], 1.28, &[(1, 0.08), (8, 0.4)])
    }

    #[test]
    fn rows_between_timings() {
        let t = by_rows(&[(1, 1.0), (4, 4.0), (8, 6.0)]);
        assert_eq!(t, [1.0, 2.0, 3.0, 4.0, 4.5, 5.0, 5.5, 6.0]);
        assert_eq!(by_rows(&[(2, 3.0)]), [3.0; MAX_ROWS]);
        assert_eq!(by_rows(&[(1, 1.0), (2, 2.0)])[7], 8.0);
        assert_eq!(Cost::of(&t, 9), 7.0);
    }

    #[test]
    fn the_split_is_the_best_there_is() {
        let c = Cost { contend: 0.2, ..cost() };
        for rows in [vec![1; 8], vec![1, 3, 8, 2, 2, 1, 5], vec![4], vec![], vec![8; 20]] {
            let s = c.split(&rows, 0.0, 0.0, 99);
            let best = (0u32..1 << rows.len().min(12))
                .map(|m| {
                    let on = |i: usize| i < 12 && m >> i & 1 == 1;
                    let card: Vec<usize> = (0..rows.len()).filter(|&i| on(i)).collect();
                    c.cpu_ms((0..rows.len()).filter(|&i| !on(i)).map(|i| rows[i]), card.len()).max(c.gpu_ms(card.iter().map(|&i| rows[i])))
                })
                .fold(f64::MAX, f64::min);
            assert!(s.cpu_ms.max(s.gpu_ms) <= best * 1.05 + 1e-9, "{rows:?}: {s:?} against {best}");
        }
        // the most rows cross; a full card takes none; no room takes none
        assert!(c.split(&[1, 1, 8, 1, 1, 1], 0.0, 0.0, 9).card.starts_with(&[2]));
        assert!(c.split(&[1; 8], 0.0, 50.0, 9).card.is_empty());
        assert!(c.split(&[1; 8], 0.0, 0.0, 0).card.is_empty());
    }

    #[test]
    fn a_timing_is_per_expert() {
        let wait = |ms: f64| std::thread::sleep(std::time::Duration::from_secs_f64(ms / 1e3));
        let c = Cost::timed(4, |r| wait(2.0 * r as f64), |_| wait(8.0));
        assert!(c.cpu[0] >= 0.5 && c.cpu[0] < 1.5 && c.cpu[7] >= 4.0 && c.copy + c.gpu[0] >= 2.0, "{c:?}");
    }

    #[test]
    fn a_slow_link_is_learned() {
        let mut c = cost();
        let first = c.split(&[1; 8], 0.0, 0.0, 9).card.len();
        assert!(first >= 2);
        for _ in 0..500 {
            let s = c.split(&[1; 8], 0.0, 0.0, 9);
            // the link takes three times what the timing said
            let g = (!s.card.is_empty()).then(|| (c.gpu_base + s.card.len() as f64 * (c.copy + c.gpu[0])) * 3.0);
            c.took(&s, Some(s.cpu_ms / c.cpu_over), g);
        }
        assert!(c.split(&[1; 8], 0.0, 0.0, 9).card.len() < first);
    }
}
