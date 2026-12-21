//! The sampler: diffusers' UniPCMultistepScheduler as the pipeline sets it up - flow sigmas, predict x0, the bh2
//! solver of order 2 with lower orders at the end, final sigma 0 - over the pipeline's native flow schedule:
//! sigmas linspace(1 - 1/1000, 0, N + 1)[:-1] shifted by `flow_shift` (s' = k s / (1 + (k - 1) s)), the timesteps
//! s' * 1000 truncated to integers (the transformer sees those). The arithmetic is float64 here on float32 latents.

pub struct Schedule {
    /// N + 1 sigmas, the last 0
    pub sigmas: Vec<f32>,
    /// N integer timesteps
    pub timesteps: Vec<i64>,
}

pub fn schedule(steps: usize, shift: f32) -> Schedule {
    let n = steps.max(1);
    let k = shift as f64;
    let mut sigmas: Vec<f32> = (0..n)
        .map(|i| {
            // np.linspace(0.999, 0.0, n + 1)[i], float64
            let s = 0.999 + (0.0 - 0.999) * (i as f64) / (n as f64);
            let s = if i == n { 0.0 } else { s };
            k * s / (1.0 + (k - 1.0) * s)
        })
        .map(|s| {
            // np.fabs(sigmas[0] - 1) < 1e-6 -> sigmas[0] -= 1e-6 (never with these sigmas; kept for the shape)
            s as f32
        })
        .collect();
    if (sigmas[0] as f64 - 1.0).abs() < 1e-6 {
        sigmas[0] -= 1e-6;
    }
    // timesteps from the float64 sigmas before the float32 cast: (sigmas * 1000).astype(int64)
    let timesteps = (0..n)
        .map(|i| {
            let s = 0.999 + (0.0 - 0.999) * (i as f64) / (n as f64);
            let s = k * s / (1.0 + (k - 1.0) * s);
            (s * 1000.0) as i64
        })
        .collect();
    sigmas.push(0.0);
    Schedule { sigmas, timesteps }
}

/// UniPC's state across the steps
pub struct UniPc {
    sigmas: Vec<f64>,
    outputs: [Option<Vec<f32>>; 2],
    last_sample: Option<Vec<f32>>,
    lower_order_nums: usize,
    this_order: usize,
    step: usize,
}

fn lambda(s: f64) -> f64 {
    // alpha = 1 - sigma, lambda = log(alpha) - log(sigma)
    (1.0 - s).ln() - s.ln()
}

impl UniPc {
    pub fn new(s: &Schedule) -> UniPc {
        // the scheduler holds its sigmas as float32
        UniPc { sigmas: s.sigmas.iter().map(|&x| x as f64).collect(), outputs: [None, None], last_sample: None, lower_order_nums: 0, this_order: 1,
                step: 0 }
    }

    /// One step: `v` the guided velocity at the current sigma, `x` the latents; returns the next latents
    pub fn step(&mut self, v: &[f32], x: &[f32]) -> Vec<f32> {
        let i = self.step;
        let n = self.sigmas.len() - 1;
        let sig = self.sigmas[i] as f32;
        // convert_model_output (flow_prediction): x0 = sample - sigma * v
        let m: Vec<f32> = x.iter().zip(v).map(|(a, b)| a - sig * b).collect();
        let mut sample = x.to_vec();
        if i > 0 {
            if let Some(last) = self.last_sample.take() {
                sample = self.corrector(&m, &last, &sample, self.this_order);
            }
        }
        self.outputs[0] = self.outputs[1].take();
        self.outputs[1] = Some(m);
        let order = 2.min(n - i).min(self.lower_order_nums + 1);
        self.this_order = order;
        self.last_sample = Some(sample.clone());
        let next = self.predictor(&sample, order);
        if self.lower_order_nums < 2 {
            self.lower_order_nums += 1;
        }
        self.step += 1;
        next
    }

    fn coeffs(h: f64, order: usize) -> (f64, f64, Vec<f64>) {
        let hh = -h;
        let h_phi_1 = hh.exp_m1();
        let mut h_phi_k = h_phi_1 / hh - 1.0;
        let mut fact = 1.0;
        let b_h = hh.exp_m1();
        let mut b = Vec::new();
        for i in 1..=order {
            b.push(h_phi_k * fact / b_h);
            fact *= (i + 1) as f64;
            h_phi_k = h_phi_k / hh - 1.0 / fact;
        }
        (h_phi_1, b_h, b)
    }

    fn predictor(&self, x: &[f32], order: usize) -> Vec<f32> {
        let i = self.step;
        let (st, s0) = (self.sigmas[i + 1], self.sigmas[i]);
        let (at, a0) = (1.0 - st, 1.0 - s0);
        let _ = a0;
        let h = lambda(st) - lambda(s0);
        let m0 = self.outputs[1].as_ref().unwrap();
        let (h_phi_1, b_h, _) = Self::coeffs(h, order);
        let c_x = (st / s0) as f32;
        let c_m = (-at * h_phi_1) as f32;
        if order == 2 {
            let m1 = self.outputs[0].as_ref().unwrap();
            let rk = (lambda(self.sigmas[i - 1]) - lambda(s0)) / h;
            // D1 = (m1 - m0) / rk; pred_res = 0.5 D1; x_t = x_t_ - alpha_t B_h pred_res
            let c_d = (-at * b_h * 0.5 / rk) as f32;
            x.iter().zip(m0).zip(m1).map(|((xv, a), b)| c_x * xv + c_m * a + c_d * (b - a)).collect()
        } else if st == 0.0 {
            // sigma_t 0: lambda_t is infinite and the step lands on x0
            m0.clone()
        } else {
            x.iter().zip(m0).map(|(xv, a)| c_x * xv + c_m * a).collect()
        }
    }

    fn corrector(&self, model_t: &[f32], last: &[f32], this: &[f32], order: usize) -> Vec<f32> {
        let i = self.step;
        let (st, s0) = (self.sigmas[i], self.sigmas[i - 1]);
        let at = 1.0 - st;
        let h = lambda(st) - lambda(s0);
        // m0: the previous step's x0 (outputs not yet shifted)
        let m0 = self.outputs[1].as_ref().unwrap();
        let (h_phi_1, b_h, b) = Self::coeffs(h, order);
        let c_x = (st / s0) as f32;
        let c_m = (-at * h_phi_1) as f32;
        let _ = this;
        if order == 1 {
            let c_t = (-at * b_h * 0.5) as f32;
            last.iter().zip(m0).zip(model_t).map(|((xv, a), t)| c_x * xv + c_m * a + c_t * (t - a)).collect()
        } else {
            let m1 = self.outputs[0].as_ref().unwrap();
            let rk = (lambda(self.sigmas[i - 2]) - lambda(s0)) / h;
            // R = [[1, 1], [rk, 1]], solve R rho = b
            let det = 1.0 - rk;
            let rho0 = (b[0] - b[1]) / det;
            let rho1 = (b[1] - rk * b[0]) / det;
            let c_d = (-at * b_h * rho0 / rk) as f32;
            let c_t = (-at * b_h * rho1) as f32;
            last.iter()
                .zip(m0)
                .zip(m1)
                .zip(model_t)
                .map(|(((xv, a), m), t)| c_x * xv + c_m * a + c_d * (m - a) + c_t * (t - a))
                .collect()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedule_as_the_reference() {
        // the pipeline's 4 steps at shift 12 (reference/cosmos3: request.json)
        let s = schedule(4, 12.0);
        assert_eq!(s.sigmas.len(), 5);
        assert_eq!(*s.sigmas.last().unwrap(), 0.0);
        assert!((s.sigmas[0] - 0.999_916_6).abs() < 1e-6, "{}", s.sigmas[0]);
        assert_eq!(s.timesteps[0], 999);
    }

    #[test]
    fn a_constant_velocity_lands_on_x0() {
        // x = x0 + sigma v exactly: every x0 prediction is x0, so the end is x0
        let s = schedule(6, 5.0);
        let x0 = vec![0.25f32, -1.0, 2.0];
        let v = vec![1.0f32, 0.5, -0.75];
        let mut x: Vec<f32> = x0.iter().zip(&v).map(|(a, b)| a + s.sigmas[0] * b).collect();
        let mut u = UniPc::new(&s);
        for _ in 0..6 {
            x = u.step(&v, &x);
        }
        for (a, b) in x.iter().zip(&x0) {
            assert!((a - b).abs() < 1e-4, "{a} {b}");
        }
    }
}
