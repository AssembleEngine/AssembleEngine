//! Native engine services wired into the sim schedule as host systems
//! (`ae_sim::host`). A module uses them by listing them in its `schedule!`
//! (`host(nav_spawn)`, `host(nav)`, `host(spatial)`) and by declaring the
//! engine components they read and write (`ae_sdk::nav`, feature `nav`).
//!
//! * [`nav::NavPlugin`]: `nav_spawn` spawns a map's units once; `nav` runs
//!   the navigation service over every entity with a `Body` and a
//!   `NavAgent`, taking `MoveOrder` events as group commands; `ground`
//!   ([`ground`]), before `nav`, commits the terrain edits to the world's
//!   ground store and carries its digest; `nav_obstacles` ([`obstacles`])
//!   hands it what stands in the units' way.
//! * [`spatial::SpatialPlugin`]: `spatial` rebuilds the spatial index from
//!   every `Body`, for module systems' `ae_sdk::spatial_radius` queries,
//!   and with it the answers to `spatial:rays` (`ae_sdk::spatial::rays`):
//!   segments against the bodies' volumes, the ground and the water.
//!   With it come `cover` ([`cover`]), what stands on the map and stops
//!   shots, and `shots` ([`shots`]), which flies the module's shots
//!   (`ae_sdk::shots`) through the same build.
//! * [`catalog::CatalogPlugin`]: `catalog_spawn` spawns catalogue defs
//!   from `SpawnRequest` events, with their allyteam and position, and
//!   it answers `content:read` with the content's data files.
//! * [`model::ModelPlugin`]: no systems; publishes the content models'
//!   clip and bone names for lookups and answers the model queries
//!   (`ae_abi::query::MODEL_*`) `ae_sdk::anim` builds on.
//! * [`sensors::SensorsPlugin`]: `sensors` keeps what every allyteam sees
//!   and has seen in the module's `Visibility` singleton
//!   (`ae_sdk::vision`), at the end of each tick.

pub mod catalog;
pub mod cover;
pub mod ground;
pub mod model;
pub mod nav;
pub mod obstacles;
pub mod sensors;
pub mod shots;
pub mod spatial;
