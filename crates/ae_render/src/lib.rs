//! Vulkan side of the renderer, lifted from the ecs_sim prototype
//! (`~/ecs_sim/src/render/`) with its GPU tests.
//!
//! - `window`: SDL3 window and event pump on the main thread, `SurfaceSource`;
//! - `display`: the window's HDR state and the surface's colour spaces (the
//!   `--probe-display` report);
//! - `device`: instance and device, validation counters;
//! - `swapchain`, `memory`, `pipeline`: Vulkan plumbing;
//! - `executor`: realizes a baked [`ae_framegraph`] graph, records and submits;
//! - `thread`: the GPU render thread and the `RenderApp` interface;
//! - `demo`: the prototype's demo graph and recorder (a test fixture);
//! - `module`, `graph_file`: render modules (WASM) and frame graphs from data files;
//! - `upload`: one-shot uploads of static buffers and images;
//! - `terrain`: CBT/LEB adaptive terrain from map-rendering.
//!
//! Shaders in `shaders/` are compiled to SPIR-V by `build.rs` with `glslc`.

pub mod bindless;
pub mod bloom;
pub mod colorspace;
pub mod decals;
mod decals_relief;
pub mod demo;
pub mod device;
pub mod display;
pub mod encode;
pub mod executor;
pub mod exposure;
pub mod fullscreen;
pub mod graph_file;
pub mod library;
pub mod lighting;
pub mod lights;
pub mod memory;
pub mod models;
pub mod module;
pub mod particles;
pub mod pipeline;
pub mod scene;
pub mod shadow;
pub mod swapchain;
pub mod terrain;
pub mod text;
pub mod thread;
pub mod tonemap;
mod ui;
pub mod units;
pub mod upload;
pub mod water;
pub mod window;
