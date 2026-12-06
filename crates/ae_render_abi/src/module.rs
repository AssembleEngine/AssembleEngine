//! The render contract (version 8): what a game's render module (a WASM
//! module with its own memory; among its imports are the render world's rows
//! and hierarchy, `ae_world`, and the loaded models, `ae_model`) exports and
//! what the host and the module hand each other.
//!
//! A module declares its whole scene: a frame graph that ends by writing
//! `display` ([`display_spec`], RGBA16F, linear light in units of paper
//! white, in the working space), the module table beside it
//! ([`crate::table`]: pipelines, samplers, assets, clears), and an index
//! table the host fills with the global bindless indices after each bake.
//! Each frame the host writes [`FrameData`] and calls `frame`, which
//! returns the frame's commands and uploads ([`crate::commands`]). The
//! engine appends its tail to the graph (the UI, the output's encoding,
//! present or readback); a graph that declares a `Backbuffer` or names a
//! tail resource is refused.
//!
//! | Export | Signature | Called |
//! |---|---|---|
//! | `memory` | memory | |
//! | [`EXPORT_VERSION`] | `() -> u32` ([`CONTRACT_VERSION`]) | at load |
//! | [`EXPORT_DECLARE_INPUT`] | `() -> u32` | at load: where the host writes [`DeclareInput`] and the settings |
//! | [`EXPORT_DECLARE`] | `() -> u32` | at load, on reload, resize or a display change: the address of [`DeclareOutput`], 0 to decline |
//! | [`EXPORT_INPUT`] | `() -> u32` | at load: where the host writes [`FrameData`] |
//! | [`EXPORT_FRAME`] | `() -> u32` | once per frame: the address of [`FrameOutput`] |
//!
//! The declare input area is [`DECLARE_AREA_BYTES`]: [`DeclareInput`] at 0
//! (the target's size and colour format, the [`DECLARE_UNITS`]... flags,
//! the output's display spec), then at [`SETTINGS_OFFSET`] a `u32` length
//! and that many bytes of UTF-8 settings (`key=value` lines; their meaning
//! is the module's: the client's render options).

pub const EXPORT_VERSION: &str = "ae_render_version";
pub const EXPORT_DECLARE_INPUT: &str = "ae_render_declare_input";
pub const EXPORT_DECLARE: &str = "ae_render_declare";
pub const EXPORT_INPUT: &str = "ae_render_input";
pub const EXPORT_FRAME: &str = "ae_render_frame";
/// `declare` flag: the scene has units (the engine's `engine.units.*` and
/// `engine.models.*` inputs exist).
pub const DECLARE_UNITS: u32 = 1 << 0;
/// `declare` flag: the frame is read back instead of presented (the tail's
/// choice; a module may draw differently for captures).
pub const DECLARE_READBACK: u32 = 1 << 1;
/// `declare` flag: the scene draws water (on a map with water).
pub const DECLARE_WATER: u32 = 1 << 2;
/// `declare` flag: the units cast shadows (set only with
/// [`DECLARE_UNITS`]).
pub const DECLARE_SHADOWS: u32 = 1 << 3;
/// `declare` flag: the scene draws particles.
pub const DECLARE_PARTICLES: u32 = 1 << 4;
/// Request planar reflection on a scene with [`DECLARE_WATER`].
pub const DECLARE_WATER_REFLECT: u32 = 1 << 5;
/// Request depth-aware refraction on a scene with [`DECLARE_WATER`].
pub const DECLARE_WATER_REFRACT: u32 = 1 << 6;
/// Request displaced water and wakes on a scene with [`DECLARE_WATER`].
pub const DECLARE_WATER_WAVES: u32 = 1 << 7;
/// Request underwater volume on a scene with [`DECLARE_WATER_REFRACT`].
pub const DECLARE_WATER_VOLUME: u32 = 1 << 8;
/// `declare` flag: the device pins 32-lane, full compute subgroups, so a
/// pipeline with `table::PIPELINE_SUBGROUP_32` builds (without it, such a
/// pipeline fails the declare).
pub const DECLARE_SUBGROUP_32: u32 = 1 << 9;

/// How the output image encodes the display's light ([`DeclareInput::encoding`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum OutputEncoding {
    /// An sRGB 8-bit target: no display intermediate, no `post.encode`.
    Sdr = 0,
    /// HDR10: ST.2084 (PQ) in BT.2020, at `v * paper_white` nits.
    Hdr10Pq = 1,
    /// scRGB: BT.709-relative linear light, `v * paper_white / 80`.
    ScRgb = 2,
}

impl OutputEncoding {
    pub fn from_wire(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::Sdr),
            1 => Some(Self::Hdr10Pq),
            2 => Some(Self::ScRgb),
            _ => None,
        }
    }

    /// Whether the graph keeps a display intermediate and ends in
    /// `post.encode` (the display rule).
    pub fn uses_display(self) -> bool {
        !matches!(self, Self::Sdr)
    }
}

/// The space the scene is lit in and the display intermediate stores
/// ([`DeclareInput::working_space`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum WorkingSpace {
    /// BT.709 / sRGB primaries: the default.
    Bt709 = 0,
    /// BT.2020 primaries, D65 white.
    Bt2020 = 1,
}

impl WorkingSpace {
    pub fn from_wire(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::Bt709),
            1 => Some(Self::Bt2020),
            _ => None,
        }
    }
}

/// The primaries the display intermediate is mapped to before encoding
/// ([`DeclareInput::output_gamut`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Gamut {
    Bt709 = 0,
    P3 = 1,
    Bt2020 = 2,
}

impl Gamut {
    pub fn from_wire(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::Bt709),
            1 => Some(Self::P3),
            2 => Some(Self::Bt2020),
            _ => None,
        }
    }

    /// The R, G and B primaries' chromaticities (`x`, `y`), D65 white.
    pub fn primaries(self) -> [[f32; 2]; 3] {
        match self {
            Self::Bt709 => [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]],
            Self::P3 => [[0.680, 0.320], [0.265, 0.690], [0.150, 0.060]],
            Self::Bt2020 => [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]],
        }
    }
}

/// What the host writes before calling `declare` (`#[repr(C)]`, 60 bytes):
/// the target and the output's display spec. Fixed size, so an ABI
/// extension appends reserved words rather than moving fields.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DeclareInput {
    pub width: u32,
    pub height: u32,
    /// `VkFormat` of the target (the swapchain's, or the readback image's).
    pub color_format: u32,
    /// [`DECLARE_UNITS`], [`DECLARE_READBACK`], [`DECLARE_WATER`],
    /// [`DECLARE_SHADOWS`], [`DECLARE_PARTICLES`], [`DECLARE_WATER_REFLECT`],
    /// [`DECLARE_WATER_REFRACT`], [`DECLARE_WATER_WAVES`], [`DECLARE_WATER_VOLUME`].
    pub flags: u32,
    /// [`OutputEncoding`] as a wire value.
    pub encoding: u32,
    /// [`WorkingSpace`] as a wire value.
    pub working_space: u32,
    /// [`Gamut`] as a wire value.
    pub output_gamut: u32,
    /// Paper white in nits: signal nits, relative to the output's reference
    /// (the display's 1.0, and the display intermediate's unit).
    pub paper_white: f32,
    /// The display's peak in the same signal nits (paper white × headroom).
    pub peak: f32,
    /// `[0]`: the frames in flight (a scene module's `Upload` buffers are
    /// one per frame: a change is written that many frames running); the
    /// rest zero.
    pub reserved: [u32; 6],
}

pub const DECLARE_INPUT_BYTES: usize = 60;
const _: () = assert!(size_of::<DeclareInput>() == DECLARE_INPUT_BYTES);

impl DeclareInput {
    pub fn to_bytes(&self) -> [u8; DECLARE_INPUT_BYTES] {
        // Safety: repr(C), only u32 and f32 fields, no padding.
        unsafe { core::mem::transmute_copy(self) }
    }

    pub fn from_bytes(bytes: &[u8; DECLARE_INPUT_BYTES]) -> Self {
        // Safety: as above; every bit pattern is valid.
        unsafe { core::mem::transmute_copy(bytes) }
    }

    /// The encoding, as the module should read it (`None` for a value this
    /// ABI does not know).
    pub fn output_encoding(&self) -> Option<OutputEncoding> {
        OutputEncoding::from_wire(self.encoding)
    }

    pub fn working(&self) -> Option<WorkingSpace> {
        WorkingSpace::from_wire(self.working_space)
    }

    pub fn gamut(&self) -> Option<Gamut> {
        Gamut::from_wire(self.output_gamut)
    }
}

/// The formats and sizes Skirmish's module and the engine's tail agree on.
///
/// The scene's colour image (HDR, linear light, may exceed 1).
pub const SCENE_FORMAT: u32 = 97; // VK_FORMAT_R16G16B16A16_SFLOAT
/// The display intermediate (`DISPLAY_NAME`): the working space's linear
/// light in units of paper white. The graph ends by writing it; the
/// engine's tail encodes it for the output.
pub const DISPLAY_FORMAT: u32 = 97; // VK_FORMAT_R16G16B16A16_SFLOAT
pub const DISPLAY_NAME: &str = "display";
pub fn display_spec(width: u32, height: u32) -> crate::ImageSpec {
    // Usage: sampled (0x4) | colour attachment (0x10).
    crate::ImageSpec::color_2d(DISPLAY_FORMAT, width, height, 0x4 | 0x10)
}
/// The scene's glow image (light sources only; no alpha, so its attachment
/// write mask is RGB).
pub const GLOW_FORMAT: u32 = 122; // VK_FORMAT_B10G11R11_UFLOAT_PACK32
/// The bloom's buffers (the glow at a quarter of the target's size).
pub const BLOOM_FORMAT: u32 = 97; // VK_FORMAT_R16G16B16A16_SFLOAT
/// The bloom images' size for a target `width` × `height` (a quarter, at
/// least 1).
pub fn bloom_size(width: u32, height: u32) -> (u32, u32) {
    (
        ((width as f32 * 0.25).round() as u32).max(1),
        ((height as f32 * 0.25).round() as u32).max(1),
    )
}
/// The exposure image (1×1 `RGBA32F`: the applied EV100, the metered mean
/// log2 luminance, the target EV100, whether it metered) and its
/// histogram's bins.
pub const EXPOSURE_FORMAT: u32 = 109; // VK_FORMAT_R32G32B32A32_SFLOAT
pub const EXPOSURE_BINS: u32 = 128;
/// The unit shadow cascades whose copies of the model commands the units'
/// indirect template carries (the engine builds it: `engine.models.template`).
pub const SHADOW_CASCADES: u32 = 3;

/// The render contract a game's scene module is built for.
pub const CONTRACT_VERSION: u32 = 8;
pub const DECLARE_AREA_BYTES: usize = 4096;
pub const SETTINGS_OFFSET: usize = 64;
pub const MAX_SETTINGS_BYTES: usize = DECLARE_AREA_BYTES - SETTINGS_OFFSET - 4;

/// What `declare` returns the address of (version 6).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeclareOutput {
    pub graph: u32,
    pub graph_len: u32,
    pub table: u32,
    pub table_len: u32,
    /// Where the host writes the indices ([`crate::table::IndexTable`]),
    /// and its length in words.
    pub indices: u32,
    pub index_words: u32,
    pub reserved: [u32; 2],
}

/// What `frame` returns the address of (version 6): the command words and
/// the upload records ([`crate::commands::UPLOAD_WORDS`] words each).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrameOutput {
    pub commands: u32,
    pub command_words: u32,
    pub uploads: u32,
    pub upload_count: u32,
}

/// [`FrameData::flags`]: some of the module's `State` or `Upload`
/// resources were created (or recreated) for this frame: a `State` one
/// holds zeros, an `Upload` one nothing written yet.
pub const FRAME_STATE_FRESH: u32 = 1 << 0;
/// [`FrameData::flags`]: the ground changed since the last frame (a terrain
/// edit reached the heightmap): bakes over it rerun, over
/// [`FrameData::ground_edits`].
pub const FRAME_GROUND_CHANGED: u32 = 1 << 1;
/// The most corner rectangles [`FrameData::ground_edits`] holds; the host
/// sends more as the one around them all.
pub const MAX_GROUND_EDITS: usize = 8;
/// The bits from here up are the client's debug switches (keys), passed
/// through; their meaning is the module's.
/// The effects may follow the sim's clock: set by a window showing live
/// sim frames (not a readback, not a fixed time). The module then takes
/// `lod[1]` from the render world's frame (`tick - 1 + alpha` ticks)
/// rather than `time`.
pub const FRAME_SIM_CLOCK: u32 = 1 << 2;
pub const FRAME_DEBUG_SHIFT: u32 = 16;

/// What the host writes before each `frame` (`#[repr(C)]`, 656 bytes;
/// version 8 added the ground's edits and height range). The camera is the engine's (the client moves it); everything a
/// pass derives from it is the module's.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameData {
    pub width: u32,
    pub height: u32,
    pub frame: u64,
    /// [`FRAME_STATE_FRESH`], [`FRAME_GROUND_CHANGED`], debug switches.
    pub flags: u32,
    /// Unused since the module reads the render world (its own rows,
    /// tick and interpolation): zero.
    pub units: u32,
    pub tick: u32,
    pub alpha: f32,
    /// Seconds since the module was loaded, and since the last frame.
    pub time: f32,
    pub dt: f32,
    /// The ground: heightmap texels, metres per texel, its height scale.
    pub ground_width: u32,
    pub ground_height: u32,
    pub ground_spacing: f32,
    /// Bumped by every ground change.
    pub ground_revision: u32,
    /// The copies an `Upload` buffer has (one per frame in flight; 0 from
    /// a host that does not say). A frame's writes reach one copy, its
    /// own: a module that writes only what changed writes it this many
    /// frames running (and again after [`FRAME_STATE_FRESH`]).
    pub upload_copies: u32,
    pub pad: u32,
    /// Column-major, Vulkan clip space, reverse-Z.
    pub view: [f32; 16],
    pub proj: [f32; 16],
    pub view_proj: [f32; 16],
    pub inv_view_proj: [f32; 16],
    /// The eye (xyz) and the vertical field of view in radians (w).
    pub eye: [f32; 4],
    /// The point the camera orbits (xyz), its distance (w).
    pub focus: [f32; 4],
    /// Near plane, far plane (0: infinite), aspect, pad.
    pub clip: [f32; 4],
    /// The camera the terrain's LOD is computed for: the render camera,
    /// or the one frozen by [`debug::LOD_FROZEN`].
    pub lod_view_proj: [f32; 16],
    /// Its eye (xyz) and pixels per world unit at distance 1 (w).
    pub lod_eye: [f32; 4],
    /// x: the target screen-space error (px); y: the effects' time (s:
    /// `time`; with [`FRAME_SIM_CLOCK`] the module may take the sim's).
    pub lod: [f32; 4],
    /// Explosions the client sets off this frame (the X key,
    /// `--exercise`), up to three: each x and z (world), its scale (bits
    /// of `f32`; 0: none) and a seed whose [`SHELL_WATER`] bit says the
    /// point is over water (the host's heights). What they draw is the
    /// module's.
    pub shells: [[u32; 4]; 3],
    /// With [`FRAME_GROUND_CHANGED`]: the heightmap corners the edits
    /// since the last frame changed, `ground_edit_count` inclusive
    /// rectangles `[x0, y0, x1, y1]`.
    pub ground_edits: [[u32; 4]; MAX_GROUND_EDITS],
    /// The map's lowest and highest world height now (every frame).
    pub ground_range: [f32; 2],
    pub ground_edit_count: u32,
    pub ground_pad: u32,
}

/// [`FrameData::shells`]' seed bit: over water.
pub const SHELL_WATER: u32 = 1 << 31;

/// The client's view switches in [`FrameData::flags`] (from
/// [`FRAME_DEBUG_SHIFT`] up). They are the client's keys; what each draws is
/// the module's.
pub mod debug {
    pub const WIREFRAME: u32 = 1 << 16;
    pub const LOD_COLORS: u32 = 1 << 17;
    pub const FOG: u32 = 1 << 18;
    pub const TILESET: u32 = 1 << 19;
    pub const WEIGHTS: u32 = 1 << 20;
    pub const VISION: u32 = 1 << 21;
    pub const WATER: u32 = 1 << 22;
    pub const SHADOWS: u32 = 1 << 23;
    pub const PAUSED: u32 = 1 << 24;
    pub const BLOOM: u32 = 1 << 25;
    /// The LOD is frozen at [`super::FrameData::lod_view_proj`].
    pub const LOD_FROZEN: u32 = 1 << 26;
    /// The camera keeps out of the waves' band (it may dive).
    pub const UNDERWATER_CAMERA: u32 = 1 << 27;
}

pub const FRAME_DATA_BYTES: usize = 656;
const _: () = assert!(size_of::<FrameData>() == FRAME_DATA_BYTES);

impl Default for FrameData {
    fn default() -> Self {
        // Safety: repr(C), only integers and floats; zero is valid for all.
        unsafe { core::mem::zeroed() }
    }
}

impl FrameData {
    pub fn to_bytes(&self) -> [u8; FRAME_DATA_BYTES] {
        // Safety: repr(C), u32/u64/f32 fields laid out without padding
        // (the u64 sits at offset 8).
        unsafe { core::mem::transmute_copy(self) }
    }

    pub fn from_bytes(bytes: &[u8; FRAME_DATA_BYTES]) -> Self {
        // Safety: as above; every bit pattern is valid.
        unsafe { core::mem::transmute_copy(bytes) }
    }
}

#[cfg(test)]
mod v5_tests {
    use super::*;

    #[test]
    fn frame_data_round_trips_and_keeps_its_offsets() {
        let mut d = FrameData {
            width: 3,
            frame: 1 << 40,
            alpha: 0.25,
            ..FrameData::default()
        };
        d.view_proj[5] = -2.0;
        d.eye = [1.0, 2.0, 3.0, 0.8];
        assert_eq!(FrameData::from_bytes(&d.to_bytes()), d);
        assert_eq!(core::mem::offset_of!(FrameData, view), 64);
        assert_eq!(core::mem::offset_of!(FrameData, eye), 320);
        assert_eq!(core::mem::offset_of!(FrameData, lod_view_proj), 368);
        assert_eq!(core::mem::offset_of!(FrameData, lod), 448);
        assert_eq!(core::mem::offset_of!(FrameData, ground_edits), 512);
        assert_eq!(core::mem::offset_of!(FrameData, ground_range), 640);
        assert_eq!(size_of::<DeclareOutput>(), 32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn declare_input_round_trips_the_display_spec() {
        let input = DeclareInput {
            width: 3840,
            height: 1600,
            color_format: 48,
            flags: DECLARE_UNITS | DECLARE_READBACK,
            encoding: OutputEncoding::Hdr10Pq as u32,
            working_space: WorkingSpace::Bt2020 as u32,
            output_gamut: Gamut::P3 as u32,
            paper_white: 203.0,
            peak: 361.0,
            reserved: [0; 6],
        };
        let back = DeclareInput::from_bytes(&input.to_bytes());
        assert_eq!(back, input);
        assert_eq!(back.output_encoding(), Some(OutputEncoding::Hdr10Pq));
        assert_eq!(back.working(), Some(WorkingSpace::Bt2020));
        assert_eq!(back.gamut(), Some(Gamut::P3));
        assert_eq!(Gamut::P3.primaries(), [[0.680, 0.320], [0.265, 0.690], [0.150, 0.060]]);
        // The display rule: only SDR has no display intermediate.
        assert!(
            !OutputEncoding::Sdr.uses_display()
                && OutputEncoding::Hdr10Pq.uses_display()
                && OutputEncoding::ScRgb.uses_display()
        );
        // Unknown wire values are refusable rather than guessed.
        assert_eq!(OutputEncoding::from_wire(9), None);
        assert_eq!(WorkingSpace::from_wire(2), None);
        assert_eq!(Gamut::from_wire(3), None);
    }
}

/// The model imports (`ae_model`, docs/animation.md §4): the models of the
/// render link (`ae_render::units::RenderLink::with_models`), the same
/// answers as a sim guest's `MODEL_*` queries (`ae_model::api`).
///
/// | Import | What it does |
/// |---|---|
/// | `query(op, input, len, out, cap) -> u32` | answer query `op` ([`model::INFO`] ..) for the input at `input` (`len` bytes: the model id as a `u64`, then the query's words) into `out` (up to `cap` bytes); the bytes written, or [`model::MISSING`] for no such model |
pub mod model {
    pub const IMPORT_MODULE: &str = "ae_model";
    /// Bones, clips, footprint, rest bounds.
    pub const INFO: u32 = 0;
    /// A clip's duration and track count.
    pub const CLIP: u32 = 1;
    /// A bone's chain of rest locals to the root.
    pub const CHAIN: u32 = 2;
    /// A bone's parent and rest TRS.
    pub const BONE: u32 = 3;
    /// A clip's track of a bone: presence, key count, keys.
    pub const TRACK: u32 = 4;
    pub const MISSING: u32 = u32::MAX;
}

/// The channel and content imports: the module's side of the sim's
/// channels (`ae_abi::channel`; the bytes are the game's) and the game's
/// content files.
///
/// | Import | What it does |
/// |---|---|
/// | `ae_channel::begin(channel: u64) -> u32` | take the render side's turn (waits while the sim's stream pass holds the channel): the shared buffer's length, or [`channel::MISSING`] for a channel the process lacks |
/// | `ae_channel::read(out)` | the shared buffer, at `out` |
/// | `ae_channel::commit(ptr, len)` | the new shared buffer; ends the turn |
/// | `ae_channel::release()` | ends the turn, the buffer unchanged |
/// | `ae_content::read(path, len, out, cap) -> u32` | the size of content file `path` (UTF-8, `len` bytes), or [`channel::MISSING`]; its bytes at `out` when they fit in `cap` |
///
/// A turn not committed when the call returns (or traps) ends with the
/// buffer unchanged.
pub mod channel {
    pub const CHANNEL_MODULE: &str = "ae_channel";
    pub const CONTENT_MODULE: &str = "ae_content";
    pub const MISSING: u32 = u32::MAX;
}
