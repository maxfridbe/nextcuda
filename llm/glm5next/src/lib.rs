//! GLM-5.3-Flash (`glm5-next`) on one card and the host (docs/ports/glm5next.md).
pub mod cpu;
pub mod model;

pub use nextcuda_core::Error;
pub type ModelResult<T> = std::result::Result<T, Error>;
