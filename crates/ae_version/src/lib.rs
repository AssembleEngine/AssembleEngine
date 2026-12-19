//! Which build of the engine this is. A crate of its own, which only the
//! programs depend on: the stamp changes with every commit and edit, and
//! nothing but them is built again for it.

/// The version and the source's commit, `0.1.0+47e96aff1234`; with
/// uncommitted changes, `0.1.0+47e96aff1234.dirty.0123456789abcdef`, whose
/// last part is a hash of the changed files, so two machines with the same
/// edits still match. `0.1.0+unknown`: built without git and without
/// `AE_ENGINE_COMMIT`, the variable that names the source instead.
///
/// The worlds of two builds may differ with the same game and content (nav
/// and the other host systems are the engine's), so what a world is
/// described with has it: a network game's hello, a replay and a save
/// (`ae_replay::Header`). It names the source and not the binary: an x86-64
/// and an arm64 build of one commit play together. A package keeps to the
/// version alone (`ae_vfs::ENGINE_VERSION`).
pub const ENGINE: &str = env!("AE_ENGINE");
