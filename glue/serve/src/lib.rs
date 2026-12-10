//! nextcuda-serve: what turns an engine into a service - an OpenAI-compatible HTTP API (and a control socket) over a
//! kind's engine contract, the prompt cache, the GPUs' telemetry. It knows engines only through their kind's trait
//! (`nextcuda_llm::Engine`, `nextcuda_image::ImageEngine` in `image`, `nextcuda_audio::AudioEngine` in `audio`), never one
//! engine.
//!
//! Feature `front-door` (default): the platform's front door and its studio apps, the drives, https, the video daemon.
//! Without it (the single-model programs, cli/solo; the one way it builds on Windows) a language model's server alone.

#[cfg(feature = "front-door")]
pub mod audio;
pub mod cache;
#[cfg(feature = "front-door")]
pub mod cancel;
#[cfg(feature = "front-door")]
pub mod carry;
#[cfg(feature = "front-door")]
pub mod drives;
#[cfg(feature = "front-door")]
pub mod files;
#[cfg(feature = "front-door")]
pub mod gpulock;
#[cfg(feature = "front-door")]
pub mod gpustat;
#[cfg(feature = "front-door")]
pub mod home;
#[cfg(feature = "front-door")]
pub mod idle;
#[cfg(feature = "front-door")]
pub mod maintenance;
#[cfg(feature = "front-door")]
pub mod model3d;
pub mod page;
#[cfg(feature = "front-door")]
pub mod realtime;
pub mod http;
#[cfg(feature = "front-door")]
pub mod image;
pub mod serve;
#[cfg(feature = "front-door")]
pub mod svgrender;
#[cfg(feature = "front-door")]
pub mod switch;
pub mod telemetry;
#[cfg(feature = "front-door")]
pub mod tls;
#[cfg(feature = "front-door")]
pub mod video;
#[cfg(feature = "front-door")]
pub mod voices;
#[cfg(feature = "front-door")]
pub mod wfe;

pub use serve::Server;

/// The release (yy.mmdd.###, from version.sh), reported by the API
pub const VERSION: &str = match option_env!("NS_VERSION") {
    Some(v) => v,
    None => "dev",
};
