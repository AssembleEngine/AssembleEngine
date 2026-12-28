//! Sim core.
//!
//! * [`work`]: cut query results into fixed-size row ranges. The cut
//!   depends only on table contents, never on the worker count.
//! * [`command`]: structural changes (spawn, despawn, add, remove) are
//!   deferred into per-worker buffers under a [`command::CommandKey`], merged
//!   by key and applied serially, so entity ids and table layout come out the
//!   same at any worker count.
//! * [`imports`]: the host functions sim modules call to emit commands.
//! * [`input`]: player commands, one [`input::TickBundle`] per tick, the
//!   only way anything outside the sim changes it.

pub use ae_sim_types::input;

pub mod build;
pub mod command;
pub mod crew;
pub mod digest;
pub mod events;
pub mod gather;
pub mod host;
pub mod imports;
pub mod runtime;
pub mod schedule;
pub mod schema;
pub mod stream;
pub mod watch;
pub mod work;
