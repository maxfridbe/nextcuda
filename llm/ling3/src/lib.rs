//! Ling-3.3-flash (`bailingmoe3`) on one card, the host and the drive (docs/ports/ling33.md): 72 layers of Kimi Delta Attention and, on every
//! eighth, compressed sparse attention; 512 routed experts a layer in VRAM, page-locked RAM (the host multiplies them there) and the
//! file; the dense weights on the card, in fewer bits than the file's when they do not fit as they are.

pub mod card;
pub mod cpu;
pub mod dense;
pub mod draft;
pub mod echo;
pub mod engine;
mod ffi;
mod selftest;
pub mod forward;
pub mod model;
pub mod moe;
pub mod store;

pub use engine::kind;
pub use nextcuda_core::Error;
pub type ModelResult<T> = std::result::Result<T, Error>;

fn e(s: impl Into<String>) -> Error {
    Error(s.into())
}
