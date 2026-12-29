//! Vulkan side of the renderer, lifted from the ecs_sim prototype
//! (`~/ecs_sim/src/render/`) with its GPU tests.
//!
//! - `window`: SDL3 window and event pump on the main thread, `SurfaceSource`;
//! - `display`: the window's HDR state and the surface's colour spaces (the
//!   `--probe-display` report);
//! - `device`: instance and device, validation counters;
//! - `driver_shenanigans`: workarounds for particular drivers, by maker and version;
//! - `swapchain`, `memory`, `pipeline`: Vulkan plumbing;
//! - `executor`: realizes a baked [`ae_framegraph`] graph, records and submits;
//! - `thread`: the GPU render thread and the `RenderApp` interface;
//! - `profile`: GPU profiling's frames, its window of the last 2 s and its table;
//! - `module`, `scene`: the scene's render module (WASM) on the host, its engine
//!   inputs and the engine's tail (UI, encode, present or readback);
//! - `upload`: one-shot uploads of static buffers and images;
//! - `terrain`: the map's heights, height range, tilesets and
//!   edits (the CPU side; the module draws the terrain).
//!
//! Shaders in `shaders/` are compiled to SPIR-V by `build.rs` with `glslc`.

pub mod bindless;
pub mod colorspace;
pub mod decals;
mod decals_relief;
pub mod device;
pub mod display;
pub mod driver_shenanigans;
pub mod encode;
pub mod executor;
pub mod fullscreen;
pub mod lighting;
pub mod memory;
pub mod models;
pub mod module;
pub mod pipeline;
pub mod profile;
pub mod scaling;
pub mod scene;
pub mod startup;
pub mod swapchain;
pub mod terrain;
pub mod text;
pub mod thread;
mod ui;
pub mod units;
pub mod upload;
pub mod water;
pub mod window;
