//! Rust SDK for client modules (built for `wasm32-wasip1-threads` over a
//! shared memory the engine creates): a game's scene renderer under the
//! render contract ([`ae_render_abi::module`]).
//!
//! The crate installs the module's heap ([`ae_heap::PageHeap`]: dlmalloc
//! over pages of the engine's page pool, which the render world's columns
//! share), so a module never grows its memory itself.
//!
//! A module declares its frame as function calls over a [`scene::Graph`]
//! and names its type in [`scene_module!`], which writes the exports the
//! host calls. Each pass's callback records its commands every frame; the
//! engine appends the UI, the output's encoding and the present or readback
//! after the module's `display` image. See [`scene`].
//!
//! Sounds go through [`audio`]: the module names its files and sends one
//! batch of commands a frame; the engine mixes and plays them.
//!
//! Shaders are compiled by the module's build script ([`build::Shaders`])
//! and included with [`spirv!`]; they use the engine's bindless form
//! (`sdk/ae-render-sdk/shaders/bindless.glsl`).

pub use ae_render_abi as abi;

#[cfg(all(target_family = "wasm", target_os = "wasi"))]
#[global_allocator]
static HEAP: ae_heap::PageHeap = ae_heap::PageHeap;
pub use ae_render_abi::module::{
    BLOOM_FORMAT, DISPLAY_FORMAT, DISPLAY_NAME, DeclareInput, EXPOSURE_BINS, EXPOSURE_FORMAT, GLOW_FORMAT, Gamut,
    OutputEncoding, SCENE_FORMAT, WorkingSpace, bloom_size, display_spec,
};
pub use ae_render_abi::{Class, GraphBuilder, ImageSpec, LoadOp, PassKind, PassWriter, ResourceRef, Role, ShaderStage};

/// Raw Vulkan values a module needs to describe images.
pub mod vk {
    pub const FORMAT_R8G8_UNORM: u32 = 16;
    pub const FORMAT_R8G8B8A8_UNORM: u32 = 37;
    pub const FORMAT_R8G8B8A8_SRGB: u32 = 43;
    pub const FORMAT_B8G8R8A8_SRGB: u32 = 50;
    pub const FORMAT_R16G16B16A16_SFLOAT: u32 = 97;
    pub const FORMAT_A2B10G10R10_UNORM_PACK32: u32 = 48;
    pub const FORMAT_D32_SFLOAT: u32 = 126;
    pub const USAGE_TRANSFER_SRC: u32 = 0x1;
    pub const USAGE_TRANSFER_DST: u32 = 0x2;
    pub const USAGE_SAMPLED: u32 = 0x4;
    pub const USAGE_STORAGE: u32 = 0x8;
    pub const USAGE_COLOR_ATTACHMENT: u32 = 0x10;
    pub const USAGE_DEPTH_STENCIL_ATTACHMENT: u32 = 0x20;
    pub const FORMAT_R32_UINT: u32 = 98;
    pub const FORMAT_R32_SFLOAT: u32 = 100;
    pub const FORMAT_R32G32_UINT: u32 = 101;
    pub const FORMAT_R32G32_SFLOAT: u32 = 103;
    pub const FORMAT_R16_SFLOAT: u32 = 76;
    pub const FORMAT_R16G16_SFLOAT: u32 = 83;
    pub const FORMAT_R32G32B32A32_SFLOAT: u32 = 109;
    pub const FORMAT_B10G11R11_UFLOAT_PACK32: u32 = 122;
    pub const FORMAT_D32_SFLOAT_S8_UINT: u32 = 130;
    pub const BUFFER_TRANSFER_SRC: u32 = 0x1;
    pub const BUFFER_TRANSFER_DST: u32 = 0x2;
    pub const BUFFER_UNIFORM: u32 = 0x10;
    pub const BUFFER_STORAGE: u32 = 0x20;
    pub const BUFFER_INDEX: u32 = 0x40;
    pub const BUFFER_VERTEX: u32 = 0x80;
    pub const BUFFER_INDIRECT: u32 = 0x100;
}

pub mod audio;
pub mod channel;
pub mod content;
pub mod model;
pub mod scene;
pub mod settings;
pub mod world;

#[cfg(not(target_arch = "wasm32"))]
pub mod build;

/// A shader the module's build script compiled ([`build::Shaders`]), as
/// bytes: `spirv!("terrain.vert")`.
#[macro_export]
macro_rules! spirv {
    ($name:expr) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"))
    };
}
