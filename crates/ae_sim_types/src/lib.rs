//! What the sim's peers exchange, for programs that run no sim (`ae-relay`)
//! as well as for those that do. It depends on no WASM runtime and must not:
//! `ae_wasm` and `ae_sim` are built on it and re-export its types.
//!
//! * [`input`]: player commands, one [`input::TickBundle`] per tick.
//! * [`runtime`]: a runtime's settings, and a world's digest.
//! * [`snapshot`]: a save's header, and saves as files.
//! * [`section`]: a module's custom sections.

pub mod input;
pub mod runtime;
pub mod section;
pub mod snapshot;
