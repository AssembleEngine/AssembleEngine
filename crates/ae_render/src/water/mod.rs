//! The water's content the engine makes on the CPU for the scene module:
//! the caustic web (`caustics`), the detail textures (`detail`), and the
//! map's water look as the module's settings take it (`params`).

pub mod caustics;
pub(crate) mod detail;
pub mod params;

pub use params::WaterParams;
