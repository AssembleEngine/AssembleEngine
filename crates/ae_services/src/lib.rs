//! Native engine services wired into the sim schedule as host systems
//! (`ae_sim::host`). A module uses them by listing them in its `schedule!`
//! (`host(nav_spawn)`, `host(nav)`, `host(spatial)`) and by declaring the
//! engine components they read and write (`ae_sdk::nav`, feature `nav`).
//!
//! * [`nav::NavPlugin`]: `nav_spawn` spawns a map's units once; `nav` runs
//!   the navigation service over every entity with a `Body` and a
//!   `NavAgent`, taking `MoveOrder` events as group commands.
//! * [`spatial::SpatialPlugin`]: `spatial` rebuilds the spatial index from
//!   every `Body`, for module systems' `ae_sdk::spatial_radius` queries.
//! * [`catalog::CatalogPlugin`]: `catalog_spawn` spawns catalogue defs
//!   from `SpawnRequest` events, with their allyteam and position.
//! * [`anim::AnimPlugin`]: `anim` advances every unit's animation channels
//!   (`ae_sdk::anim::Anim`) with its model, and publishes the models' clip,
//!   bone and mask names for lookups.
//! * [`sensors::SensorsPlugin`]: `sensors`, a stream host system, stamps
//!   every allyteam's sensor coverage once a tick when the frame is first
//!   streamed, for stream systems' `ae_sdk::nav::cover` queries.

pub mod anim;
pub mod catalog;
pub mod fx;
pub mod nav;
pub mod sensors;
pub mod spatial;
