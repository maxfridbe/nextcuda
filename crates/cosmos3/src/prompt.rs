//! The prompt: the pipeline's metadata sentences appended (`tokenize_prompt`), the chat template's text, its tokens,
//! then the end-of-turn and start-of-generation tokens the generator reads after it. The template is
//! chat_template.jinja's output for one user turn, no system prompt (`default_use_system_prompt` false: an empty
//! system turn is still written) and the generation prompt with thinking on (its default):
//!
//! ```text
//!   \n<|im_start|>system\n<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n
//! ```
//!
//! then <|im_end|> <|vision_start|>. Special tokens split the text, so each stretch between them is encoded alone.

use nextcuda_tok::Tokenizer;

pub const IM_START: u32 = 10;
pub const IM_END: u32 = 11;
pub const THINK: u32 = 12;
pub const VISION_START: u32 = 20;

pub const SYSTEM_IMAGE: &str = "You are a helpful assistant who will generate images from a give prompt.";
pub const SYSTEM_VIDEO: &str = "You are a helpful assistant who will generate videos from a give prompt.";

/// What the metadata sentences say
#[derive(Clone, Copy, Debug)]
pub struct Meta {
    pub frames: usize,
    pub width: usize,
    pub height: usize,
    pub fps: f32,
    pub resolution: bool,
    pub duration: bool,
}

/// Python's "{:.1f}" / "{:.0f}" of a float (round half to even on the binary value, as Rust's formatting does)
fn f1(x: f64) -> String {
    format!("{x:.1}")
}

fn append(base: &str, add: &str) -> String {
    let b = base.trim_end_matches('.');
    if b.is_empty() {
        add.to_string()
    } else {
        format!("{b}. {add}")
    }
}

/// The text after the templates: the positive prompt's (negative: the inverse sentences)
pub fn with_templates(text: &str, m: &Meta, negative: bool) -> String {
    let image = m.frames == 1;
    let mut t = text.to_string();
    if !image && m.duration {
        let d = m.frames as f64 / m.fps as f64;
        let s = if negative {
            format!("The video is not {} seconds long and is not of {:.0} FPS.", f1(d), m.fps)
        } else {
            format!("The video is {} seconds long and is of {:.0} FPS.", f1(d), m.fps)
        };
        t = append(&t, &s);
    }
    if m.resolution {
        let what = if image { "image" } else { "video" };
        let s = if negative {
            format!("This {what} is not of {}x{} resolution.", m.height, m.width)
        } else {
            format!("This {what} is of {}x{} resolution.", m.height, m.width)
        };
        t = append(&t, &s);
    }
    t
}

/// The token ids of one user turn for the generator (see the header). `system`: the mode's system prompt, when asked.
pub fn tokens(tok: &Tokenizer, text: &str, system: Option<&str>) -> Vec<u32> {
    // (the template's text starts with a newline: its macro block's)
    let mut ids = tok.encode_ordinary("\n");
    ids.push(IM_START);
    ids.extend(tok.encode_ordinary(&format!("system\n{}", system.unwrap_or(""))));
    ids.push(IM_END);
    ids.extend(tok.encode_ordinary("\n"));
    ids.push(IM_START);
    ids.extend(tok.encode_ordinary(&format!("user\n{text}")));
    ids.push(IM_END);
    ids.extend(tok.encode_ordinary("\n"));
    ids.push(IM_START);
    ids.extend(tok.encode_ordinary("assistant\n"));
    ids.push(THINK);
    ids.extend(tok.encode_ordinary("\n"));
    ids.push(IM_END);
    ids.push(VISION_START);
    ids
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn templates_as_the_pipeline_writes_them() {
        let m = Meta { frames: 121, width: 832, height: 480, fps: 24.0, resolution: true, duration: true };
        assert_eq!(with_templates("A fox.", &m, false), "A fox. The video is 5.0 seconds long and is of 24 FPS. This video is of 480x832 resolution.");
        assert_eq!(with_templates("", &m, true), "The video is not 5.0 seconds long and is not of 24 FPS. This video is not of 480x832 resolution.");
        let i = Meta { frames: 1, ..m };
        assert_eq!(with_templates("A fox", &i, false), "A fox. This image is of 480x832 resolution.");
    }
}
