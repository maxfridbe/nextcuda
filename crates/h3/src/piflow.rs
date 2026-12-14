//! pi-H3 (Lakonik/pi-H3, after nextsycl's port): MiniMax H3 in 2 or 4 steps, distilled with pi-Flow v2, as an adapter over
//! the int8 FL2VA denoiser. An adapter file (ComfyUI's `*_dwd_adapter_int8_convrot.safetensors`) holds:
//!
//! - rank-64 LoRAs on `attn.out_proj`, `mlp.fc1` and `mlp.fc2` of blocks 0-45, run beside the int8 matrices as any LoRA;
//! - every block's AdaLN projection on the timestep curve, in place of the base's;
//! - blocks 46-49's out_proj, fc1, fc2 and AdaLN bias whole, in place of the base's (q, k, v stay the base's);
//! - the final layer whole;
//! - the DWD head (dwd.rs), which makes the frames from the last step's hidden states: no video decoder runs.
//!
//! What replaces the base's tensors is laid over its checkpoint before anything is read (`Checkpoint::overlay`), so the
//! blocks load, stream and split as they do for the base. Sampling is LakonLab's FlowEulerODEScheduler (`schedule`): Euler,
//! no CFG, from the noise itself, on raw times `linspace(max_raw_t, max_raw_t * s / (n - 1 + s), n)` through the video
//! shift 12 - the audio through 3, as H3's sampler derives it.

use std::path::{Path, PathBuf};

use crate::dit::Config;
use crate::dwd::DwdHead;
use crate::safetensors::Checkpoint;
use crate::{Error, Result};

/// The raw-time start of the 2- and 4-step adapters (LakonLab's examples, ComfyUI-piFlow's adapter node)
fn max_raw_t(steps: usize) -> Option<f32> {
    match steps {
        2 => Some(0.93),
        4 => Some(0.96),
        _ => None,
    }
}

/// The last step's size against the others
const FINAL_STEP_SIZE_SCALE: f32 = 0.6;

/// FlowEulerODEScheduler's sigmas for `steps` steps through `shift` (float32 as it computes them: numpy's linspace in
/// float64 rounded to float32, the shift in float32), then 0
fn schedule(steps: usize, max_raw_t: f32, final_step_size_scale: f32, shift: f32) -> Vec<f32> {
    let (a, s) = (max_raw_t as f64, final_step_size_scale as f64);
    let end = a * s / (steps as f64 - 1.0 + s);
    let mut out: Vec<f32> = (0..steps)
        .map(|i| if steps == 1 { a } else { a + (end - a) * i as f64 / (steps - 1) as f64 })
        .map(|t| crate::denoiser::shifted(t as f32, shift))
        .collect();
    out.push(0.0);
    out
}

/// The steps to run with an adapter distilled for `distilled`: those, or (asked for by name, `tried`) 6 with the 4-step
/// adapter - this engine's own experiment, not something LakonLab made or tested
fn steps_to_run(distilled: usize, tried: Option<usize>) -> Result<usize> {
    if max_raw_t(distilled).is_none() {
        return Err(Error(format!("pi-H3 adapters run 2 or 4 steps, not {distilled}")));
    }
    match tried {
        None => Ok(distilled),
        Some(6) if distilled == 4 => Ok(6),
        Some(n) => Err(Error(format!("pi-try-steps {n} with the adapter distilled for {distilled}: the one experiment is 6 steps with the 4-step adapter"))),
    }
}

/// The step count an adapter was distilled for, from its file name (`pi_h3_2step_...`, `pi_h3_4step_...`)
fn steps_in_name(p: &Path) -> Option<usize> {
    let n = p.file_name()?.to_string_lossy();
    [2, 4].into_iter().find(|s| n.contains(&format!("{s}step")))
}

/// An adapter laid over the denoiser's checkpoint: what a clip still needs of it
pub struct Adapter {
    pub path: PathBuf,
    /// the steps it runs
    pub steps: usize,
    /// the steps it was distilled for, whose raw-time start the schedule keeps
    distilled: usize,
    pub dwd: DwdHead,
    /// the bytes of its LoRAs, which ride on the card beside the blocks
    pub lora_bytes: u64,
    replaced: usize,
}

impl Adapter {
    /// Lays the adapter at `path` over `base` (the int8 FL2VA denoiser's checkpoint). `steps`: the count it was distilled
    /// for (None: from the file's name). `tried`: other steps to run it with (`steps_to_run`).
    pub fn over(base: &mut Checkpoint, path: &Path, steps: Option<usize>, tried: Option<usize>) -> Result<Adapter> {
        let ck = Checkpoint::open(path)?;
        let name = path.display();
        let distilled = steps.or_else(|| steps_in_name(path)).ok_or_else(|| Error(format!("{name}: how many steps? (pi-steps 2 or 4)")))?;
        let steps = steps_to_run(distilled, tried)?;
        if !DwdHead::in_file(&ck) {
            return Err(Error(format!("{name}: no DWD head in it (ComfyUI's *_dwd_adapter_int8_convrot.safetensors files are the ones that run here)")));
        }
        if base.kquant_of("blocks.0.mlp.fc1.weight").is_some() || base.quant("blocks.0.mlp.fc1")?.is_none() {
            return Err(Error(format!("{name}: a pi-H3 adapter goes over the int8 FL2VA denoiser, not {}", base.path.display())));
        }
        let cfg = Config::from_checkpoint(base)?;
        if let Some(i) = (0..cfg.blocks).find(|i| !ck.entries.contains_key(&format!("blocks.{i}.adaln_proj.linear.weight"))) {
            return Err(Error(format!("{name}: no AdaLN projection for block {i}")));
        }
        let lora = |n: &str| n.contains(".lora_A.") || n.contains(".lora_B.");
        let replaced = base.overlay(&ck, |n| (n.starts_with("blocks.") || n.starts_with("final_layer.")) && !lora(n))?;
        let dwd = DwdHead::load(&ck)?;
        if dwd.hidden != cfg.hidden || dwd.t_dim != cfg.t_dim {
            return Err(Error(format!("{name}: a DWD head for a {}-wide model on a {}-point curve, this one is {} on {}", dwd.hidden, dwd.t_dim, cfg.hidden, cfg.t_dim)));
        }
        let lora_bytes = ck.entries.values().filter(|e| lora(&e.name)).map(|e| e.shape.iter().product::<usize>() as u64 * 2).sum();
        Ok(Adapter { path: path.to_path_buf(), steps, distilled, dwd, lora_bytes, replaced })
    }

    /// The video's noise levels
    pub fn sigmas(&self) -> Vec<f32> {
        schedule(self.steps, max_raw_t(self.distilled).unwrap_or(0.93), FINAL_STEP_SIZE_SCALE, crate::denoiser::Schedule::default().shift_video)
    }

    /// One line for the log
    pub fn describe(&self) -> String {
        let steps = if self.steps == self.distilled { format!("{} steps", self.steps) } else { format!("{} steps with the adapter distilled for {}", self.steps, self.distilled) };
        format!("{} ({steps}, {} of the model's tensors replaced, LoRAs {:.2} GiB, a DWD head of {} layers)", self.path.file_name().unwrap_or_default().to_string_lossy(),
                self.replaced, self.lora_bytes as f64 / 1073741824.0, self.dwd.layers)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The values LakonLab's FlowEulerODEScheduler(num_train_timesteps=1, shift, max_raw_t, final_step_size_scale=0.6)
    /// gives for 2 and 4 steps (nextsycl's record of its run)
    #[test]
    fn the_schedule_is_lakonlabs() {
        let two = schedule(2, 0.93, 0.6, 12.0);
        let want2 = [0.993_766_665_458_679_2_f64, 0.865_339_875_221_252_4, 0.0];
        let four = schedule(4, 0.96, 0.6, 12.0);
        let want4 = [0.996_539_771_556_854_2_f64, 0.964_451_253_414_154, 0.899_297_356_605_529_8, 0.695_652_186_870_575, 0.0];
        for (g, w) in two.iter().zip(want2).chain(four.iter().zip(want4)) {
            assert!((*g as f64 - w).abs() < 1e-7, "{two:?} {four:?}");
        }
        assert_eq!((two.len(), four.len()), (3, 5));
        // the audio's (shift 3) is what H3's sampler derives from the video's: the same raw times
        let audio = schedule(2, 0.93, 0.6, 3.0);
        for (v, a) in two.iter().zip(&audio).take(2) {
            let derived = crate::layout::time_shift_sigma(*v as f64, 12.0, 3.0) as f32;
            assert!((derived - a).abs() < 1e-6, "{derived} {a}");
        }
        assert!((audio[0] as f64 - 0.975_524_425_506_591_8).abs() < 1e-7 && (audio[1] as f64 - 0.616_347_551_345_825_2).abs() < 1e-7, "{audio:?}");
        // and it starts from the noise itself in both streams
        let sc = crate::denoiser::Schedule::default();
        let (v, a) = crate::denoiser::start_scales(true, sc, two[0]);
        assert!(v == 1.0 && (a * audio[0] / two[0] - 1.0).abs() < 1e-6, "{v} {a}");
        assert_eq!(crate::denoiser::start_scales(false, sc, two[0]), (two[0], two[0]));
    }

    /// The experiment: the 4-step adapter on 6 steps of the same formula
    #[test]
    fn six_steps_only_when_asked_and_only_on_the_four_step_adapter() {
        let (four, six) = (schedule(4, 0.96, 0.6, 12.0), schedule(6, 0.96, 0.6, 12.0));
        assert_eq!((six.len(), six[0], six[6]), (7, four[0], 0.0));
        assert!(six.windows(2).all(|w| w[0] > w[1]), "{six:?}");
        // the last step is 0.6 of the others in raw time, as in the 4-step schedule
        let raw = |s: f32| s as f64 / (12.0 - 11.0 * s as f64);
        assert!((raw(six[5]) / (raw(six[0]) - raw(six[1])) - 0.6).abs() < 1e-4, "{six:?}");
        assert_eq!((steps_to_run(2, None).unwrap(), steps_to_run(4, None).unwrap(), steps_to_run(4, Some(6)).unwrap()), (2, 4, 6));
        for (d, t) in [(2, Some(6)), (2, Some(4)), (4, Some(2)), (4, Some(4)), (4, Some(5)), (4, Some(8)), (6, None), (3, None)] {
            assert!(steps_to_run(d, t).is_err(), "{d} {t:?}");
        }
    }

    #[test]
    fn steps_come_from_the_file_name() {
        assert_eq!(steps_in_name(Path::new("/m/pi_h3_2step_dwd_adapter_int8_convrot.safetensors")), Some(2));
        assert_eq!(steps_in_name(Path::new("/2step/pi_h3_4step_dwd_adapter_int8_convrot.safetensors")), Some(4));
        assert_eq!(steps_in_name(Path::new("/m/other.safetensors")), None);
    }
}
