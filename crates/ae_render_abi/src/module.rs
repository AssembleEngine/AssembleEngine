//! The render contract (version 12): what a game's render module (a WASM
//! module with its own memory; among its imports are the render world's rows
//! and hierarchy, `ae_world`, the loaded models, `ae_model`, and its sounds,
//! `ae_audio`) exports and what the host and the module hand each other.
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
//! | [`EXPORT_DECLARE_INPUT`] | `(bytes: u32) -> u32` | before each `declare`: where the host writes that many bytes, [`DeclareInput`] and the settings |
//! | [`EXPORT_DECLARE`] | `() -> u32` | at load, on reload, resize or a display change: the address of [`DeclareOutput`], 0 to decline |
//! | [`EXPORT_INPUT`] | `() -> u32` | at load: where the host writes [`FrameData`] |
//! | [`EXPORT_FRAME`] | `() -> u32` | once per frame: the address of [`FrameOutput`] |
//!
//! The declare input area is as long as the settings need (their length goes
//! with the units' models, which a game has as many of as it likes):
//! [`DeclareInput`] at 0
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
/// Fragment shaders may write storage buffers and issue atomics.
pub const DECLARE_FRAGMENT_STORES: u32 = 1 << 10;
/// A shader may bind a storage buffer of [`LARGE_BUFFER`] bytes (every device
/// binds a quarter as much).
pub const DECLARE_LARGE_BUFFERS: u32 = 1 << 11;
pub const LARGE_BUFFER: u64 = 512 << 20;
/// Fragment shaders may use quad subgroup operations on full quads
/// (`GL_KHR_shader_subgroup_quad`, `GL_EXT_shader_quad_control` and
/// `GL_EXT_maximal_reconvergence`).
pub const DECLARE_FRAGMENT_QUADS: u32 = 1 << 12;
/// Colour and depth targets may have 8 samples a pixel (every device has 4).
pub const DECLARE_SAMPLES_8: u32 = 1 << 13;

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
pub const SHADOW_CASCADES: u32 = 4;

/// The render contract a game's scene module is built for.
/// Version 9 added the sound imports ([`audio`]), version 10 `ae_world`'s
/// `single` (the render world's singletons), version 11 doubled the declare
/// input area, version 12 added music ([`audio::Playlist`],
/// [`audio::Music`]) and the user's volumes ([`audio::MASTER`]), version 13
/// the fourth of [`SHADOW_CASCADES`] (the template's layout), version 14 a
/// declare input area of the length the host asks for.
pub const CONTRACT_VERSION: u32 = 14;
pub const SETTINGS_OFFSET: usize = 64;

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
/// With FRAME_GROUND_CHANGED, no uploaded corner crossed the map water
/// level. Older hosts omit this hint and clients conservatively rebake.
pub const FRAME_WATER_MASK_UNCHANGED: u32 = 1 << 3;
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

    /// The id a named still class's model is asked about by, from its name in
    /// `units.still.named`: the name's id (`ae_abi::name_id`) continued with
    /// `#still`, apart from a model of that name. The engine answers about
    /// the wrecks of units (`models/wrecks/<name>.aemodel`) that have a clip.
    pub const fn still(name: u64) -> u64 {
        let bytes = b"#still";
        let mut h = name;
        let mut i = 0;
        while i < bytes.len() {
            h ^= bytes[i] as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
            i += 1;
        }
        h
    }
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
/// | `ae_content::list(dir, len, out, cap) -> u32` | the paths of the content files under directory `dir`, at any depth, sorted, joined by `\n` (UTF-8): their length and themselves as `read` gives a file; 0 for a directory that is not there, [`channel::MISSING`] without content |
///
/// A turn not committed when the call returns (or traps) ends with the
/// buffer unchanged.
pub mod channel {
    pub const CHANNEL_MODULE: &str = "ae_channel";
    pub const CONTENT_MODULE: &str = "ae_content";
    pub const MISSING: u32 = u32::MAX;
}

/// The sound imports (`ae_audio`): the module names its sounds and sends
/// one batch of commands a frame; the engine decodes, mixes and plays them
/// (`ae_audio`). Which sound plays when is the module's.
///
/// | Import | Signature | What it does |
/// |---|---|---|
/// | `sound` | `(path, len) -> u32` | the id of sound file `path` in the content (`audio/...`, UTF-8, `len` bytes); the first call queues its decoding, and the id is valid at once; [`audio::MISSING`] without sound or for a path outside `audio/` |
/// | `ready` | `(id) -> u32` | 1 once decoded, 0 while loading, [`audio::MISSING`] if absent or undecodable |
/// | `length` | `(id) -> f32` | the sound's length in seconds (0 until ready) |
/// | `submit` | `(ptr, len)` | a batch of commands ([`audio::encode`]), copied out at once; a malformed batch traps |
/// | `playlist` | `(ptr, len) -> u32` | the id of the playlist [`audio::Playlist::encode`]d there, for [`audio::Music`]; the same playlist is the same id, and nothing is read or decoded until it plays; [`audio::MISSING`] without sound or for a track outside `audio/`; a malformed one traps |
/// | `track` | `() -> u32` | which track of the playlist chosen last is heard, by its place in it (in a crossfade, the one fading in; up to 0.1 s late); [`audio::MISSING`]: none, not yet, or without sound |
/// | `tags` | `(track, out, cap) -> u32` | the title and the artist in the file's tags (Vorbis comments, WAV's `INFO`) of `track`, the one `track()` gives: `title\nartist` (UTF-8), either empty where the file has none; its length, and itself at `out` when it fits in `cap`; [`audio::MISSING`] once another is heard |
/// | `volume` | `(bus) -> f32` | the user's volume of a bus, or of [`audio::MASTER`], from 0 to 1; 1 without sound |
/// | `set_volume` | `(bus, volume)` | the same, set (clamped; one not finite, or a bus that is not there, is ignored). It is the client's, not the instance's: it outlives a reload, and the `--volume` flags give its start. It comes after the limiter, unlike a [`audio::Bus`]'s gain, so half of it is half as loud however full the mix is |
/// | `ended` | `(out, cap) -> u32` | the voice handles that ended since the last call that took them (played out, stopped, or dropped: the sound not ready, no free voice, the queue full); writes them as `u32`s at `out` and takes them when they fit in `cap`, else only returns the count (`cap` 0 probes) |
///
/// A `Play` whose sound is not ready starts nothing and its handle is in
/// the next `ended`. Without a sound device (captures, tests,
/// `--no-audio`) `sound` answers [`audio::MISSING`] and every `Play`'s
/// handle is in the next `ended`, so a module that tracks its handles
/// runs the same either way.
///
/// Music is not a voice. A module defines its [`audio::Playlist`]s once and
/// says which one plays with [`audio::Music`]: the engine streams the
/// tracks (a file is decoded as it plays, never whole), fades from one
/// track into the next and from one playlist into another, and mixes them
/// on the `MUSIC` bus outside the voice limit, so no sound ever takes the
/// music's place.
pub mod audio {
    pub const AUDIO_MODULE: &str = "ae_audio";
    pub const MISSING: u32 = u32::MAX;
    /// The buses a voice plays on.
    pub const BUS_WORLD: u32 = 0;
    pub const BUS_UI: u32 = 1;
    pub const BUS_MUSIC: u32 = 2;
    pub const BUSES: u32 = 3;
    /// Beside the buses, for the `volume` imports: all that is heard.
    pub const MASTER: u32 = BUSES;
    /// [`Play::flags`]: the sound repeats until stopped.
    pub const LOOP: u32 = 1 << 0;
    /// [`Play::flags`]: no position (UI, music): mixed straight into its
    /// bus, stereo kept.
    pub const FLAT: u32 = 1 << 1;
    /// The most bytes one `submit` hands over.
    pub const MAX_BATCH_BYTES: usize = 1 << 20;

    /// The commands' tags: each command is its tag word, then its fields'
    /// words (little-endian `u32`s and `f32`s).
    pub const OP_LISTENER: u32 = 1;
    pub const OP_PLAY: u32 = 2;
    pub const OP_MOVE: u32 = 3;
    pub const OP_GAIN: u32 = 4;
    pub const OP_PITCH: u32 = 5;
    pub const OP_STOP: u32 = 6;
    pub const OP_BUS: u32 = 7;
    pub const OP_MUSIC: u32 = 8;

    /// The listener, as vectors in world metres (x, height, z): its
    /// position, the way it faces and its up (need not be at a right
    /// angle to `forward`). Its right is `forward × up`, as the camera's
    /// (`look_at_rh`; the view's first row). A `Listener` whose vectors are
    /// not finite, or whose `forward` is zero or along `up`, is ignored.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct Listener {
        pub pos: [f32; 3],
        pub forward: [f32; 3],
        pub up: [f32; 3],
    }

    /// Start `sound` on the module's handle `voice` (not 0). A `Play` on a
    /// handle still playing stops the old voice with a 5 ms fade and
    /// reuses the handle. With the engine's voice limit reached, it steals
    /// the playing voice with the lowest `priority` times audibility (its
    /// gain, its bus's gain and its distance gain), if that is lower than
    /// its own, and is otherwise dropped; either way the loser's handle is
    /// reported ended.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct Play {
        pub voice: u32,
        pub sound: u32,
        pub bus: u32,
        /// [`LOOP`], [`FLAT`].
        pub flags: u32,
        pub pos: [f32; 3],
        pub gain: f32,
        /// The playback rate: 2 plays an octave up in half the time. 0 or
        /// less (the default) is 1; the engine clamps it to 1/16..16.
        pub pitch: f32,
        /// For stealing (above): 0 or more (0 never steals).
        pub priority: f32,
        /// Seconds into the sound (a late start). A voice with one, or a
        /// [`LOOP`], rises over its first 10 ms, so it does not click; a
        /// one-shot from its start is heard whole.
        pub offset: f32,
        /// Metres from the listener (not `FLAT`): full gain within `near`,
        /// silent from `far` on ([`distance_gain`]). A `near` of 0 or
        /// less: [`NEAR`]. A `far` of 0 or less, or not past `near`:
        /// never quite silent.
        pub near: f32,
        pub far: f32,
        /// A low-pass cutoff in Hz on top of the air's (not `FLAT`; such
        /// as a sound muffled under water): whichever of the two cuts lower
        /// filters the voice. 0 or less, not finite, or 20 kHz and above:
        /// none; the engine raises it to 100 Hz at least.
        pub cutoff: f32,
    }

    /// [`Play::near`] when the module gives none.
    pub const NEAR: f32 = 10.0;

    /// The one law of how a sound fades with distance, the engine's and
    /// the modules': its share of its gain at `d` metres from the listener.
    /// 1 within `near`, 0 from `far` on, and between them `near / d` (as
    /// sound falls in the open) times the share of the way left to `far`,
    /// so it reaches 0 there without a step. A `far` that is 0 or less, not
    /// finite or not past `near`: `near / d` at any distance.
    pub fn distance_gain(d: f32, near: f32, far: f32) -> f32 {
        if d <= near {
            1.0
        } else if !(far.is_finite() && far > near && far > 0.0) {
            near / d
        } else {
            near / d * ((far - d) / (far - near)).max(0.0)
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct Move {
        pub voice: u32,
        pub pos: [f32; 3],
    }

    /// Ramp a voice's gain linearly to `gain` over `fade` seconds.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct Gain {
        pub voice: u32,
        pub gain: f32,
        /// Seconds to reach it.
        pub fade: f32,
    }

    /// A voice's playback rate from now on (as [`Play::pitch`]).
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct Pitch {
        pub voice: u32,
        pub pitch: f32,
    }

    /// Stop a voice, fading out over `fade` seconds; its handle then ends.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct Stop {
        pub voice: u32,
        pub fade: f32,
    }

    /// The module's own state of a bus (each module instance has its own):
    /// its gain, ramped over `fade` seconds, and whether it is paused. A
    /// pause or a resume fades over `fade` too (at least 5 ms); a paused
    /// bus's voices stand still and go on from there when it resumes, and
    /// a voice stopped while it stands still ends at once. The user's
    /// volumes and the master gain are the engine's, on top.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct Bus {
        pub bus: u32,
        pub gain: f32,
        pub fade: f32,
        /// Nonzero: paused.
        pub paused: u32,
    }

    /// What the music is from now on: the playlist `playlist`, or
    /// [`MISSING`] for none. What played fades out over `fade_out` seconds
    /// while the new playlist fades in over `fade_in` (together, once its
    /// first track is decoded; 0: at once). The playlist goes on from the
    /// track after the last one it played. The one already playing plays
    /// on, whatever the fades, so a module may send its choice as often as
    /// it likes; with `next` it goes on to its next track instead, with the
    /// same fades (after the last track, to the first).
    ///
    /// Each module instance has its own music. It pauses with the
    /// instance's `MUSIC` bus, and stands still while the instance's
    /// frames are stopped (the window minimized), going on with the next
    /// batch: the module has nothing to restore.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct Music {
        pub playlist: u32,
        pub fade_out: f32,
        pub fade_in: f32,
        /// Nonzero: leave the track that plays, if `playlist` plays already.
        pub next: u32,
    }

    /// [`Playlist::flags`]: after the last track, the first again; without
    /// it the music ends there.
    pub const REPEAT: u32 = 1 << 0;
    /// [`Playlist::flags`]: the tracks in a random order, another each time
    /// through, never one twice in a row.
    pub const SHUFFLE: u32 = 1 << 1;
    /// The longest [`Playlist::crossfade`] (seconds): the engine holds that
    /// much of a track decoded.
    pub const MAX_CROSSFADE: f32 = 15.0;

    /// A track of a playlist.
    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct Track {
        /// A sound file in the content (`audio/...`), mono or stereo.
        pub path: String,
        pub gain: f32,
    }

    /// Tracks that play one after another. A track that is missing or does
    /// not decode is left out.
    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct Playlist {
        pub tracks: Vec<Track>,
        /// The last seconds of a track over which the next one fades in, at
        /// constant power (0: one follows the other with no gap; at most
        /// [`MAX_CROSSFADE`]).
        pub crossfade: f32,
        /// [`REPEAT`], [`SHUFFLE`].
        pub flags: u32,
    }

    impl Playlist {
        /// Its bytes: `flags`, `crossfade` and the count of tracks, then
        /// each track's `gain`, its path's length and its path.
        pub fn encode(&self) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(&self.flags.to_le_bytes());
            out.extend_from_slice(&self.crossfade.to_le_bytes());
            out.extend_from_slice(&(self.tracks.len() as u32).to_le_bytes());
            for t in &self.tracks {
                out.extend_from_slice(&t.gain.to_le_bytes());
                out.extend_from_slice(&(t.path.len() as u32).to_le_bytes());
                out.extend_from_slice(t.path.as_bytes());
            }
            out
        }

        /// A playlist from its bytes; one that is cut, has bytes left over
        /// or a path that is not UTF-8 is an error.
        pub fn decode(bytes: &[u8]) -> Result<Self, &'static str> {
            const CUT: &str = "a cut playlist";
            let mut rest = bytes;
            let mut take = |n: usize| -> Result<&[u8], &'static str> {
                let (head, tail) = rest.split_at_checked(n).ok_or(CUT)?;
                rest = tail;
                Ok(head)
            };
            let word = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            let flags = word(take(4)?);
            let crossfade = f32::from_bits(word(take(4)?));
            let count = word(take(4)?);
            let mut tracks = Vec::new();
            for _ in 0..count {
                let gain = f32::from_bits(word(take(4)?));
                let len = word(take(4)?) as usize;
                let path = std::str::from_utf8(take(len)?).map_err(|_| "a track's path is not UTF-8")?;
                tracks.push(Track {
                    path: path.into(),
                    gain,
                });
            }
            if !rest.is_empty() {
                return Err("bytes after a playlist");
            }
            Ok(Self {
                tracks,
                crossfade,
                flags,
            })
        }
    }

    /// One command of a batch.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub enum Command {
        Listener(Listener),
        Play(Play),
        Move(Move),
        Gain(Gain),
        Pitch(Pitch),
        Stop(Stop),
        Bus(Bus),
        Music(Music),
    }

    /// The words of `T` (`repr(C)`, only `u32`s and `f32`s).
    const fn words<T>() -> usize {
        size_of::<T>() / 4
    }

    fn put<T: Copy>(out: &mut Vec<u8>, op: u32, value: &T) {
        out.extend_from_slice(&op.to_le_bytes());
        // Safety: `T` is one of the `repr(C)` commands above, only `u32`
        // and `f32` fields, no padding.
        let bytes = unsafe { core::slice::from_raw_parts((value as *const T).cast::<u8>(), size_of::<T>()) };
        // The wire is little-endian, as every target the engine runs on.
        out.extend_from_slice(bytes);
    }

    fn take<T: Copy + Default>(words: &[u8]) -> T {
        let mut value = T::default();
        // Safety: as in `put`; every bit pattern is valid.
        unsafe {
            core::ptr::copy_nonoverlapping(words.as_ptr(), (&mut value as *mut T).cast::<u8>(), size_of::<T>());
        }
        value
    }

    impl Command {
        /// Append the command's words to a batch.
        pub fn encode(&self, out: &mut Vec<u8>) {
            match self {
                Self::Listener(c) => put(out, OP_LISTENER, c),
                Self::Play(c) => put(out, OP_PLAY, c),
                Self::Move(c) => put(out, OP_MOVE, c),
                Self::Gain(c) => put(out, OP_GAIN, c),
                Self::Pitch(c) => put(out, OP_PITCH, c),
                Self::Stop(c) => put(out, OP_STOP, c),
                Self::Bus(c) => put(out, OP_BUS, c),
                Self::Music(c) => put(out, OP_MUSIC, c),
            }
        }
    }

    /// A batch's bytes.
    pub fn encode(commands: &[Command]) -> Vec<u8> {
        let mut out = Vec::new();
        for c in commands {
            c.encode(&mut out);
        }
        out
    }

    /// A batch's commands, in order; an unknown tag or a cut command is an
    /// error.
    pub fn decode(bytes: &[u8]) -> Result<Vec<Command>, &'static str> {
        let mut out = Vec::new();
        let mut at = 0;
        while at < bytes.len() {
            let op = bytes.get(at..at + 4).ok_or("a cut audio command")?;
            let op = u32::from_le_bytes([op[0], op[1], op[2], op[3]]);
            let len = 4 * match op {
                OP_LISTENER => words::<Listener>(),
                OP_PLAY => words::<Play>(),
                OP_MOVE => words::<Move>(),
                OP_GAIN => words::<Gain>(),
                OP_PITCH => words::<Pitch>(),
                OP_STOP => words::<Stop>(),
                OP_BUS => words::<Bus>(),
                OP_MUSIC => words::<Music>(),
                _ => return Err("an unknown audio command"),
            };
            let body = bytes.get(at + 4..at + 4 + len).ok_or("a cut audio command")?;
            out.push(match op {
                OP_LISTENER => Command::Listener(take(body)),
                OP_PLAY => Command::Play(take(body)),
                OP_MOVE => Command::Move(take(body)),
                OP_GAIN => Command::Gain(take(body)),
                OP_PITCH => Command::Pitch(take(body)),
                OP_STOP => Command::Stop(take(body)),
                OP_BUS => Command::Bus(take(body)),
                _ => Command::Music(take(body)),
            });
            at += 4 + len;
        }
        Ok(out)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn a_batch_round_trips_and_a_bad_one_is_refused() {
            let batch = [
                Command::Listener(Listener {
                    pos: [1.0, 2.0, 3.0],
                    forward: [0.0, 0.0, -1.0],
                    up: [0.0, 1.0, 0.0],
                }),
                Command::Play(Play {
                    voice: 7,
                    sound: 3,
                    bus: BUS_UI,
                    flags: FLAT | LOOP,
                    gain: 0.5,
                    pitch: 1.0,
                    offset: 0.25,
                    cutoff: 600.0,
                    ..Play::default()
                }),
                Command::Stop(Stop { voice: 7, fade: 0.1 }),
                Command::Bus(Bus {
                    bus: BUS_WORLD,
                    gain: 1.0,
                    fade: 0.0,
                    paused: 1,
                }),
                Command::Music(Music {
                    playlist: 2,
                    fade_out: 1.5,
                    fade_in: 0.5,
                    next: 1,
                }),
            ];
            let bytes = encode(&batch);
            assert_eq!(bytes.len(), 4 * (1 + 9 + 1 + 14 + 1 + 2 + 1 + 4 + 1 + 4));
            assert_eq!(decode(&bytes), Ok(batch.to_vec()));
            assert!(decode(&bytes[..bytes.len() - 4]).is_err(), "cut");
            assert!(decode(&[9, 0, 0, 0]).is_err(), "unknown tag");
            assert_eq!(decode(&[]), Ok(Vec::new()));
        }

        #[test]
        fn a_playlist_round_trips_and_a_bad_one_is_refused() {
            let track = |path: &str, gain| Track {
                path: path.into(),
                gain,
            };
            let list = Playlist {
                tracks: vec![track("audio/music/a.ogg", 0.5), track("audio/ü.ogg", 1.0)],
                crossfade: 4.0,
                flags: REPEAT | SHUFFLE,
            };
            let bytes = list.encode();
            assert_eq!(Playlist::decode(&bytes), Ok(list));
            for n in 0..bytes.len() {
                assert!(Playlist::decode(&bytes[..n]).is_err(), "cut at {n}");
            }
            let mut long = bytes.clone();
            long.push(0);
            assert!(Playlist::decode(&long).is_err(), "bytes left over");
            // More tracks than there are bytes for.
            let mut many = Playlist::default().encode();
            many[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
            assert!(Playlist::decode(&many).is_err());
            assert_eq!(Playlist::decode(&Playlist::default().encode()), Ok(Playlist::default()));
        }

        #[test]
        fn a_sound_is_whole_to_near_and_fades_to_nothing_at_far() {
            assert_eq!(distance_gain(0.0, 50.0, 800.0), 1.0);
            assert_eq!(distance_gain(50.0, 50.0, 800.0), 1.0);
            assert!((distance_gain(425.0, 50.0, 800.0) - 50.0 / 425.0 * 0.5).abs() < 1e-7);
            for d in [800.0, 801.0, 1.0e9, f32::INFINITY] {
                assert_eq!(distance_gain(d, 50.0, 800.0), 0.0, "{d}");
            }
            // Never louder farther off, and no step.
            let mut last = 1.0;
            for k in 0..9000 {
                let g = distance_gain(0.1 * k as f32, 50.0, 800.0);
                assert!(g <= last && last - g < 0.003, "{k}: {last} to {g}");
                last = g;
            }
            // No far: near / d.
            for far in [0.0, -1.0, 50.0, 20.0, f32::INFINITY, f32::NAN] {
                assert_eq!(distance_gain(100.0, 50.0, far), 0.5, "far {far}");
            }
        }
    }
}
