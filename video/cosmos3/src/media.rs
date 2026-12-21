//! A clip in and out through ffmpeg: frames to an .mp4 (H.264 yuv420p, as the other video engines write them), and a
//! clip's or a picture's frames read back.

use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use nextcuda_core::{Error, Result};
use nextcuda_diffusion::Picture;

/// An encoder taking frames as they come: [h, w, 3] in [0, 1]
pub struct Mp4 {
    child: std::process::Child,
    w: usize,
    h: usize,
    pub frames: usize,
}

impl Mp4 {
    pub fn start(path: &Path, w: usize, h: usize, fps: f32) -> Result<Mp4> {
        let child = Command::new("ffmpeg")
            .args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", &format!("{w}x{h}"), "-r", &format!("{fps}"), "-i", "-"])
            .args(["-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p"])
            .arg(path)
            .stdin(Stdio::piped())
            .spawn()
            .map_err(|e| Error(format!("starting ffmpeg: {e}")))?;
        Ok(Mp4 { child, w, h, frames: 0 })
    }

    /// `px` frames [n, h, w, 3] in [0, 1]
    pub fn push(&mut self, px: &[f32]) -> Result<()> {
        let fl = self.w * self.h * 3;
        let stdin = self.child.stdin.as_mut().ok_or("ffmpeg has no stdin")?;
        for f in px.chunks_exact(fl) {
            let b: Vec<u8> = f.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8).collect();
            stdin.write_all(&b).map_err(|e| Error(format!("writing frames to ffmpeg: {e}")))?;
            self.frames += 1;
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<usize> {
        drop(self.child.stdin.take());
        let st = self.child.wait().map_err(|e| Error(format!("ffmpeg: {e}")))?;
        if !st.success() {
            return Err(Error(format!("ffmpeg failed ({st})")));
        }
        Ok(self.frames)
    }
}

/// Every frame of a clip, as pictures, and its frame rate
pub fn read_clip(path: &Path) -> Result<(Vec<Picture>, f32)> {
    let probe = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate", "-of", "csv=p=0:s=x"])
        .arg(path)
        .output()
        .map_err(|e| Error(format!("starting ffprobe: {e}")))?;
    let s = String::from_utf8_lossy(&probe.stdout).to_string();
    let f: Vec<&str> = s.trim().lines().next().unwrap_or("").split('x').collect();
    if f.len() < 3 {
        return Err(Error(format!("{}: ffprobe found no video ({})", path.display(), s.trim())));
    }
    let (w, h): (usize, usize) = (f[0].parse().unwrap_or(0), f[1].parse().unwrap_or(0));
    let fps = f[2].split_once('/').map_or(24.0, |(a, b)| a.parse::<f32>().unwrap_or(24.0) / b.parse::<f32>().unwrap_or(1.0).max(1.0));
    let out = Command::new("ffmpeg")
        .args(["-loglevel", "error", "-i"])
        .arg(path)
        .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
        .output()
        .map_err(|e| Error(format!("starting ffmpeg: {e}")))?;
    let fl = w * h * 3;
    if fl == 0 || out.stdout.len() < fl {
        return Err(Error(format!("{}: ffmpeg could not read frames", path.display())));
    }
    Ok((out.stdout.chunks_exact(fl).map(|c| Picture { width: w as u32, height: h as u32, channels: 3, data: c.to_vec() }).collect(), fps))
}

/// A picture file (PNG, JPEG, WebP)
pub fn read_picture(path: &Path) -> Result<Picture> {
    let b = std::fs::read(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    Picture::decode(&b).map_err(|e| Error(format!("{}: {e}", path.display())))
}
