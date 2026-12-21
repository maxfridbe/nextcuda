//! Cosmos3 (NVIDIA's omni world model; Cosmos3-Edge, 4B): its two-pathway transformer (`dit`), Wan 2.2's video VAE
//! (`vae`), diffusers' UniPC sampler as the pipeline sets it (`sched`), the prompt and its templates (`prompt`), the 3-D
//! RoPE (`rope`), and a generation from a request (`gen`). It sits in the foundation because three engines run it: the
//! video one (video/cosmos3: text, image and video to video, the action modes), the image one (image/cosmos3: text to
//! image) and the reasoner. Its kernels are the shared diffusion ones and its own (kernels/diffusion/cosmos3.h).
//!
//! The reference is NVIDIA's Diffusers pipeline (`Cosmos3OmniPipeline`, diffusers 0a0bdb3) run by
//! reference/cosmos3/ref.py; how the port matches it: docs/ports/cosmos3.md.

pub mod action;
pub mod dit;
pub mod ffi;
pub mod gen;
pub mod pool;
pub mod prompt;
pub mod reason;
pub mod rope;
pub mod sched;
pub mod vae;
pub mod weights;

pub use gen::{Model, Output, Request};
