//! The action modes (the pipeline's `CosmosActionCondition`): a robot's or a vehicle's actions as tokens beside the
//! video's, each a 64-wide vector (the embodiment's own width, zero-padded) through that embodiment's input and output
//! heads (`DomainAwareLinear`), placed after the video tokens with the action modality's embedding.
//!
//! ```text
//!   forward_dynamics   a first frame + chunk_size actions        -> the chunk_size + 1 frame video they make
//!   inverse_dynamics   a chunk_size + 1 frame video              -> the chunk_size actions between its frames
//!   policy             a first frame                             -> the video and the actions together
//! ```
//!
//! The canvas is the resolution tier's bin nearest the input's aspect (downscaled, never up, and padded right and
//! bottom), the latents cropped back to the content after the encoder. The prompt is the structured JSON caption the
//! action model was trained on. The actions get their own UniPC state over the same sigmas.

use nextcuda_core::{Error, Result};
use nextcuda_diffusion::Picture;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    ForwardDynamics,
    InverseDynamics,
    Policy,
}

impl Mode {
    pub fn parse(s: &str) -> Result<Mode> {
        Ok(match s {
            "forward_dynamics" | "forward" | "fd" => Mode::ForwardDynamics,
            "inverse_dynamics" | "inverse" | "id" => Mode::InverseDynamics,
            "policy" => Mode::Policy,
            _ => return Err(Error(format!("action mode {s:?}: forward_dynamics, inverse_dynamics or policy"))),
        })
    }
    pub fn name(self) -> &'static str {
        match self {
            Mode::ForwardDynamics => "forward_dynamics",
            Mode::InverseDynamics => "inverse_dynamics",
            Mode::Policy => "policy",
        }
    }
}

/// An action request
#[derive(Clone, Debug)]
pub struct Action {
    pub mode: Mode,
    /// action steps in the chunk; the video spans chunk + 1 frames
    pub chunk: usize,
    pub domain: String,
    /// 256, 480, 704 or 720
    pub tier: u32,
    /// forward dynamics: the actions [n, width] (shorter: the last repeated; longer: cut)
    pub actions: Vec<Vec<f32>>,
    pub view_point: String,
}

/// The embodiment domains and their head index (the pipeline's _EMBODIMENT_TO_DOMAIN_ID)
pub const DOMAINS: &[(&str, usize)] = &[
    ("no_action", 0),
    ("av", 1),
    ("camera_pose", 2),
    ("hand_pose", 3),
    ("pusht", 4),
    ("libero", 5),
    ("umi", 6),
    ("bridge_orig_lerobot", 7),
    ("droid_lerobot", 8),
    ("robomind-franka", 8),
    ("galbot", 9),
    ("robomind-franka-dual", 12),
    ("robomind-ur", 13),
    ("agibotworld", 15),
    ("agibot_gear_gripper", 15),
    ("agibot_gear_gripper_ext", 15),
    ("fractal", 20),
];

/// Each embodiment's action width (_EMBODIMENT_TO_RAW_ACTION_DIM)
pub const WIDTHS: &[(&str, usize)] = &[
    ("av", 9),
    ("camera_pose", 9),
    ("pusht", 2),
    ("umi", 10),
    ("bridge_orig_lerobot", 10),
    ("droid_lerobot", 10),
    ("robomind-franka", 10),
    ("robomind-franka-dual", 20),
    ("robomind-ur", 10),
    ("galbot", 30),
    ("agibotworld", 29),
    ("agibot_gear_gripper", 29),
    ("agibot_gear_gripper_ext", 29),
    ("fractal", 10),
    ("hand_pose", 57),
];

const VIEWS: &[(&str, &str)] = &[
    ("ego_view", "This video is captured from a first-person perspective looking at the scene."),
    ("third_person_view", "This video is captured from a third-person perspective looking towards the agent from the front."),
    ("wrist_view", "This video is captured from a wrist-mounted camera."),
    ("concat_view", "This video contains concatenated views from multiple camera perspectives."),
];

/// The tiers' canvases by aspect h / w: (ratio, (h, w))
fn bins(tier: u32) -> Result<&'static [(f64, (usize, usize))]> {
    Ok(match tier {
        256 => &[(1.0, (256, 256)), (0.8, (256, 320)), (1.25, (320, 256)), (0.6, (192, 320)), (1.6666666666666667, (320, 192))],
        480 => &[(1.0, (640, 640)), (0.7391304347826086, (544, 736)), (1.3529411764705883, (736, 544)), (0.5769230769230769, (480, 832)), (1.7333333333333334, (832, 480))],
        704 => &[(1.0, (960, 960)), (0.7647058823529411, (832, 1088)), (1.3076923076923077, (1088, 832)), (0.55, (704, 1280)), (1.8181818181818181, (1280, 704))],
        720 => &[(1.0, (960, 960)), (0.7536231884057971, (832, 1104)), (1.3269230769230769, (1104, 832)), (0.5625, (720, 1280)), (1.7777777777777777, (1280, 720))],
        t => return Err(Error(format!("action resolution tier {t}: 256, 480, 704 or 720"))),
    })
}

pub fn domain_id(d: &str) -> Result<usize> {
    DOMAINS.iter().find(|(n, _)| *n == d).map(|(_, i)| *i).ok_or_else(|| Error(format!("embodiment {d:?}: one of {}", DOMAINS.iter().map(|x| x.0).collect::<Vec<_>>().join(", "))))
}

pub fn width(d: &str) -> Result<usize> {
    WIDTHS.iter().find(|(n, _)| *n == d).map(|(_, i)| *i).ok_or_else(|| Error(format!("embodiment {d:?} has no fixed action width (supported: {})", WIDTHS.iter().map(|x| x.0).collect::<Vec<_>>().join(", "))))
}

/// The canvas (h, w) for a source of h x w (VideoProcessor.classify_height_width_bin: the nearest ratio)
pub fn canvas(tier: u32, h: usize, w: usize) -> Result<(usize, usize)> {
    let ar = h as f64 / w as f64;
    let b = bins(tier)?;
    Ok(b.iter().min_by(|a, c| (a.0 - ar).abs().total_cmp(&(c.0 - ar).abs())).unwrap().1)
}

/// The conditioning clip on the canvas: `n` frames (the last repeated), each downscaled to fit (bicubic, never up)
/// and padded right and bottom (reflected, or the edge repeated when the pad is as wide as the content); [-1, 1]
/// float32 [n, H, W, 3], and the content's size
pub fn prepare(clip: &[Picture], n: usize, ch: usize, cw: usize) -> (Vec<f32>, usize, usize) {
    let src = &clip[0];
    // the pipeline's preprocess_video rounds the source down to multiples of 16 (a resize when it is not)
    let (fw, fh) = ((src.width as usize / 16 * 16).max(16), (src.height as usize / 16 * 16).max(16));
    let scale = (cw as f64 / fw as f64).min(ch as f64 / fh as f64).min(1.0);
    let (kh, kw) = (((scale * fh as f64 + 0.5) as usize).max(1), ((scale * fw as f64 + 0.5) as usize).max(1));
    let (pr, pb) = (cw - kw, ch - kh);
    let replicate = pr >= kw || pb >= kh;
    let mut out = Vec::with_capacity(n * ch * cw * 3);
    for i in 0..n {
        let p = clip[i.min(clip.len() - 1)].rgb();
        let p = if (p.width as usize, p.height as usize) != (fw, fh) { p.resize_bilinear(fw as u32, fh as u32) } else { p };
        let p = if (kw, kh) != (fw, fh) { p.resize_bicubic(kw as u32, kh as u32) } else { p };
        for y in 0..ch {
            let sy = if y < kh {
                y
            } else if replicate {
                kh - 1
            } else {
                2 * (kh - 1) - y
            };
            for x in 0..cw {
                let sx = if x < kw {
                    x
                } else if replicate {
                    kw - 1
                } else {
                    2 * (kw - 1) - x
                };
                for c in 0..3 {
                    out.push(p.data[(sy * kw + sx) * 3 + c] as f32 / 127.5 - 1.0);
                }
            }
        }
    }
    (out, kh, kw)
}

/// Python's round() (half to even) of a float
fn round_half_even(x: f64) -> i64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && (r as i64) % 2 != 0 {
        (r - x.signum()) as i64
    } else {
        r as i64
    }
}

/// The structured caption (_build_action_json_prompt), as json.dumps writes it
pub fn caption(description: &str, view_point: &str, frames: usize, fps: f32, h: usize, w: usize) -> String {
    let secs = if fps > 0.0 { frames as f64 / fps as f64 } else { 0.0 };
    let duration = secs as i64;
    let end = round_half_even(secs);
    let (min, sec) = (end / 60, end % 60);
    let mut desc = description.trim().to_string();
    if !desc.is_empty() && !desc.ends_with(['.', '!', '?']) {
        desc.push('.');
    }
    let ratio = w as f64 / h as f64;
    let aspect = ["1,1", "4,3", "3,4", "16,9", "9,16"]
        .iter()
        .min_by(|a, b| {
            let f = |r: &str| {
                let (x, y) = r.split_once(',').unwrap();
                (x.parse::<f64>().unwrap() / y.parse::<f64>().unwrap() - ratio).abs()
            };
            f(a).total_cmp(&f(b))
        })
        .unwrap();
    let q = |s: &str| serde_json::to_string(s).unwrap();
    let mut parts = Vec::new();
    if let Some((_, framing)) = VIEWS.iter().find(|(n, _)| *n == view_point) {
        parts.push(format!("\"cinematography\": {{\"framing\": {}}}", q(framing)));
    }
    parts.push(format!("\"actions\": [{{\"time\": {}, \"description\": {}}}]", q(&format!("0:00-{min}:{sec:02}")), q(&desc)));
    parts.push(format!("\"duration\": {}", q(&format!("{duration}s"))));
    parts.push(format!("\"fps\": {:?}", fps as f64));
    parts.push(format!("\"resolution\": {{\"H\": {h}, \"W\": {w}}}"));
    parts.push(format!("\"aspect_ratio\": {}", q(aspect)));
    format!("{{{}}}", parts.join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn caption_as_the_pipeline_writes_it() {
        assert_eq!(
            caption("mouse arrangement", "ego_view", 17, 20.0, 256, 256),
            r#"{"cinematography": {"framing": "This video is captured from a first-person perspective looking at the scene."}, "actions": [{"time": "0:00-0:01", "description": "mouse arrangement."}], "duration": "0s", "fps": 20.0, "resolution": {"H": 256, "W": 256}, "aspect_ratio": "1,1"}"#
        );
    }

    #[test]
    fn bins_by_aspect() {
        assert_eq!(canvas(480, 480, 832).unwrap(), (480, 832));
        assert_eq!(canvas(256, 256, 256).unwrap(), (256, 256));
        assert_eq!(canvas(256, 720, 1280).unwrap(), (192, 320));
    }
}
