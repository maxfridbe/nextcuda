//! DeepSeek-V4.1-Flash (`deepseek41`) on one card, the host and the drive (docs/ports/deepseek41.md): 40 layers of
//! sparse attention over a raw window and compressed rows, hyper-connections, 384 routed experts a layer and an Engram
//! table. Phase 1 of the port: the file read and checked, the memory plan (`nextcuda info`), and the kernels
//! (kernels/llm/deepseek41) bit-exact against ggml's decoders (`nextcuda kernels`, and kernels/llm/deepseek41/test).
//! The forward pass on them is phase 2: `load` says so.

pub mod engine;
pub mod engram;
mod ffi;
pub mod model;
pub mod plan;

pub use engine::kind;
pub use nextcuda_core::Error;
pub type ModelResult<T> = std::result::Result<T, Error>;

fn e(s: impl Into<String>) -> Error {
    Error(s.into())
}
