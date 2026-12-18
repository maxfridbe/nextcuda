//! nextcuda-qwen3vl: Qwen3-VL's language model as a text encoder - what Qwen-Image 2.1 conditions on. Read from a
//! llama.cpp GGUF (`gguf`), its matrices in their stored types on the card, made half a slice at a time.
//!
//! nextsycl's version of this crate read ComfyUI's int8 ConvRot file; this one reads the llama.cpp GGUFs (the text
//! tower, and the vision tower from the projector file `vision`: what an edit's reference pictures go through). `chat`
//! is the same language model writing (its weights kept on the card, a key/value cache, the head): image.describe's
//! native describer.

pub mod chat;
pub mod gguf;
pub mod reader;
pub mod vision;

pub use chat::{Chat, Sampler, Written};
pub use gguf::GgufTextEncoder;
pub use reader::Reader;
pub use vision::{Seen, Vision};

/// The normalized regular Hadamard matrix of size g: H4 (x) H4 (x) ... / sqrt(g) (comfy-kitchen's ConvRot; AuK's int8)
pub fn hadamard(g: usize) -> Vec<f32> {
    const H4: [[i32; 4]; 4] = [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]];
    let norm = 1.0 / (g as f32).sqrt();
    let mut h = vec![0f32; g * g];
    for i in 0..g {
        for j in 0..g {
            let (mut a, mut b, mut s, mut sign) = (i, j, 1, 1);
            while s < g {
                sign *= H4[a % 4][b % 4];
                a /= 4;
                b /= 4;
                s *= 4;
            }
            h[i * g + j] = sign as f32 * norm;
        }
    }
    h
}
