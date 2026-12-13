//! The ground of the map's cell grid and the edits that change it.
//!
//! - [`page`]: a field of cells on copy-on-write pages of 64 by 64.
//! - [`version`]: [`version::GroundVersion`], the whole ground (bed,
//!   blocked, material, the water level) at one commit, and
//!   [`version::GroundStore`], which commits edits into new versions and
//!   keeps the ground's digest by pages.
//! - [`edit`]: the cell edits and how they change the ground
//!   ([`edit::apply_ground`]).
//! - [`out`]: [`out::GroundOut`], the committed versions handed to
//!   readers outside the sim (one-way, the sim never waits).
//! - [`crater`]: impact craters, on any grid through
//!   [`crater::GroundCells`]; a ground version is one (`ae_nav`'s
//!   terrain holds one).
//! - [`sample`]: the ground under a point (height and normal) as the
//!   renderer draws it, under the sim's float rules.
//! - [`ray`]: where a segment first meets that ground, or enters the
//!   water, under the same rules.

pub mod crater;
pub mod edit;
pub mod out;
pub mod page;
pub mod ray;
pub mod sample;
pub mod version;
