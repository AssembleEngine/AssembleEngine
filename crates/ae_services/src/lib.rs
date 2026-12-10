//! Native engine services wired into the sim schedule as host systems
//! (`ae_sim::host`). A module uses them by listing them in its `schedule!`
//! (`host(nav_spawn)`, `host(nav)`, `host(spatial)`) and by declaring the
//! engine components they read and write (`ae_sdk::nav`, feature `nav`).
//!
//! * [`nav::NavPlugin`]: `nav_spawn` spawns a map's units once; `nav` runs
//!   the navigation service over every entity with a `Body` and a
//!   `NavAgent`, taking `MoveOrder` events as group commands; `ground`
//!   ([`ground`]), before `nav`, commits the terrain edits to the world's
//!   ground store and carries its digest.
//! * [`spatial::SpatialPlugin`]: `spatial` rebuilds the spatial index from
//!   every `Body`, for module systems' `ae_sdk::spatial_radius` queries.
//! * [`catalog::CatalogPlugin`]: `catalog_spawn` spawns catalogue defs
//!   from `SpawnRequest` events, with their allyteam and position, and
//!   it answers `content:read` with the content's data files.
//! * [`model::ModelPlugin`]: no systems; publishes the content models'
//!   clip and bone names for lookups and answers the model queries
//!   (`ae_abi::query::MODEL_*`) `ae_sdk::anim` builds on.
//! * [`sensors::SensorsPlugin`]: `sensors`, a stream host system, stamps
//!   every allyteam's sensor coverage once a tick when the frame is first
//!   streamed, for stream systems' `ae_sdk::nav::cover` queries.

pub mod catalog;
pub mod ground;
pub mod model;
pub mod nav;
pub mod sensors;
pub mod spatial;
