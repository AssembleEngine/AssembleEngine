//! Navigation services lifted from the `pathsim` prototype: terrain grids,
//! the sector/portal hierarchy, destination contexts, flow fields, crowd
//! costs, ORCA avoidance and collision. Everything outside [`reference`] is a
//! pure function over arrays or an immutable structure behind `Arc`.
//! [`reference`] is pathsim's own simulation, kept to check the engine's
//! columnar navigation service against.

pub mod avoidance;
pub mod collision;
/// The crater code lives in `ae_ground`; [`terrain::Terrain`]'s ground
/// is a [`ae_ground::version::GroundVersion`], whose corners they dig.
pub use ae_ground::crater;
mod grid;
pub mod math;
pub mod nav;
pub mod obstacles;
pub mod par;
pub mod reference;
pub mod rng;
pub mod scenario;
pub mod service;
pub mod terrain;
pub use ae_threads::load as thread_load;
pub mod workers;
