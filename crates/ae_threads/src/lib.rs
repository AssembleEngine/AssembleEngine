//! The engine's threads: which cores each kind runs on ([`place`]) and the
//! pools the crates share ([`shared`], [`loading`]).
//!
//! Nothing here reaches a result of the sim: how many threads run and where
//! they run changes only how long a tick takes.

pub mod load;
mod place;
mod pools;
mod sim_pool;
mod topology;
#[cfg(windows)]
mod windows;

pub use place::{Role, configure, place};
pub use pools::{job_threads, loading, shared, sim_threads};
pub use sim_pool::{Lead, SimPool};
pub use topology::{Class, Cpu, Topology, topology};
