//! Adaptive terrain: a concurrent binary tree (CBT) of longest-edge
//! bisection (LEB) triangles refined on the GPU against a screen-space
//! error target, lifted from `~/map-rendering`.
//!
//! - `leb`: CPU reference of the CBT and LEB (mirrored by
//!   `shaders/terrain_common.glsl`), unit-tested;
//! - `heightmap`: corner heightmaps, PGM files, the test-terrain generator,
//!   and the error pyramid behind the LOD metric;
//! - `cells`: the ground as cells (the trait a client's ground
//!   implements), the corners derived from them, the tiled height range;
//! - `camera`: the RTS orbit camera (reverse-Z infinite projection);
//! - `edit`: terrain edits after load (texture regions, incremental pyramid);
//! - `sun`: the sun's direction and angular size;
//! - `tileset`: material tilesets (reusable surface layers, procedural for now);
//! - `info`: the map as the renderer sees it, the LOD's view, the vision
//!   grid, the edits as texels;
//! - `view`: the shared map, the main thread's view, the edits and the fog
//!   of war's feed;
//! - `renderer`: GPU resources, the LOD compute sequence and the draw;
//! - `app`: the terrain as a frame graph [`RenderApp`](crate::thread::RenderApp).

pub mod camera;
pub mod cells;
pub mod edit;
pub mod heightmap;
pub mod info;
pub mod sun;
pub mod tileset;
pub mod view;
