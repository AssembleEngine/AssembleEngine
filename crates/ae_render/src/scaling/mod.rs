//! Render scale and sharpening in the engine's tail: what turns the game's
//! `display` at an internal size into a display at the output's, before the
//! UI and the encode.
//!
//! * **Render scale** ([`Scaling::render_scale`], internal over output size
//!   per axis, 0.5 to 2). The scene module declares its graph for the
//!   internal size; it sees a different target and nothing else.
//!   * Below 1: NVIDIA Image Scaling's NVScaler (SDK v1.0.3, MIT;
//!     `shaders/nis/`) upscales.
//!   * Above 1 (supersampling): `shaders/downscale.comp` averages each output
//!     pixel's footprint by area (a 2×2 box at 2).
//! * **Sharpen** ([`Scaling::sharpen`], 0 to 1; 0 or none: no pass).
//!   Contrast adaptive sharpening after AMD's CAS (`shaders/cas.comp`, our
//!   own GLSL, clamped to each pixel's neighbourhood) at the output's size,
//!   after any upscale or downscale. NVScaler itself runs at its lowest
//!   sharpness: NIS's sharpening multiplies a pixel by its sharpened luma
//!   squared, which pushed small dark units on bright ground to near black
//!   (a battle at sun 3°: 9.4% of the units' pixels, none native; clamped CAS
//!   0.1%; `docs/PLAN.md` § RG12).
//!
//! The UI, the encode and the present always run at the output's size.
//!
//! Every pass runs after the tonemap on the display, linear light in
//! paper-white units in SDR and HDR alike. NVScaler runs in NIS's linear HDR
//! mode (`shaders/nis.comp`): its luma is `sqrt(Y) * 0.2828` and assumes
//! 1.0 = 80 nits, so the factor is scaled by `sqrt(paper white / 80)` in HDR
//! ([`luma_scale`]). CAS takes 1.0 as the display's peak, so it filters the
//! display over the headroom ([`DisplayLevels::headroom`]; 1 in SDR) and
//! scales back. No pass clips below the display's peak.

mod coef;

use crate::bindless::{Bindless, Sampled2D, SamplerHandle};
use crate::device::GpuDevice;
use crate::encode::{DisplayLevels, OutputEncoding};
use crate::executor::{ImageBinding, PassContext};
use crate::fullscreen::BindlessCompute;
use crate::memory::OwnedImage;
use crate::pipeline::spirv;
use anyhow::{Context as _, Result};
use ash::vk;

/// The display at the output's size after an upscale or a downscale (the
/// tail's name in the graph).
pub const SCALED_NAME: &str = "display.scaled";
/// The display after the sharpen pass.
pub const SHARPENED_NAME: &str = "display.sharpened";

/// NVScaler's tile, as `shaders/nis.comp` builds it (the SDK's choice for
/// NVIDIA GPUs: 32×24 output pixels a workgroup of 128).
const SCALER_BLOCK: [u32; 2] = [32, 24];
/// `shaders/downscale.comp`'s and `shaders/cas.comp`'s workgroups.
const DOWNSCALE_GROUP: u32 = 8;
const CAS_GROUP: u32 = 8;

/// NIS's block: 20 floats.
const NIS_UNIFORM_BYTES: u32 = 20 * 4;
/// The downscale's block: `vec2 ratio, uvec2 source, uvec2 target` (std140).
const DOWNSCALE_UNIFORM_BYTES: u32 = 32;
/// CAS's block: `float lobe, float headroom, uvec2 size, vec4 luma, vec2
/// overshoot` (std140, padded to 48).
const CAS_UNIFORM_BYTES: u32 = 48;

/// The render scale and sharpening settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scaling {
    /// The size the scene renders at over the output's, per axis: below 1
    /// upscales (NIS), above 1 supersamples, 1 is native.
    pub render_scale: f32,
    /// CAS's sharpness, 0 to 1. `None` or 0: no sharpen pass.
    pub sharpen: Option<f32>,
}

impl Scaling {
    /// NIS's limit: its input is at least half its output per axis.
    pub const MIN_SCALE: f32 = 0.5;
    /// Supersampling's limit: the downscale reads at most 3×3 texels.
    pub const MAX_SCALE: f32 = 2.0;
    /// NVScaler's sharpness: its lowest (CAS sharpens instead).
    pub const UPSCALE_SHARPNESS: f32 = 0.0;

    /// Checked settings: `render_scale` in `[0.5, 2]`, `sharpen` in `[0, 1]`.
    pub fn new(render_scale: f32, sharpen: Option<f32>) -> Result<Self> {
        anyhow::ensure!(
            (Self::MIN_SCALE..=Self::MAX_SCALE).contains(&render_scale),
            "the render scale is {render_scale}; it is {} to {}",
            Self::MIN_SCALE,
            Self::MAX_SCALE
        );
        if let Some(s) = sharpen {
            anyhow::ensure!((0.0..=1.0).contains(&s), "the sharpness is {s}; it is 0 to 1");
        }
        Ok(Self { render_scale, sharpen })
    }

    /// Whether anything runs: a scale other than 1 or a sharpen pass.
    pub fn active(&self) -> bool {
        self.render_scale != 1.0 || self.sharpens()
    }

    /// The size the scene renders at for an output of `output`: each side
    /// times the scale, rounded, kept within half to twice the output's.
    pub fn internal(&self, output: vk::Extent2D) -> vk::Extent2D {
        let side = |n: u32| {
            let scaled = (n as f32 * self.render_scale).round() as u32;
            scaled.clamp(n.div_ceil(2).max(1), (2 * n).max(1))
        };
        vk::Extent2D {
            width: side(output.width),
            height: side(output.height),
        }
    }

    /// Whether the display goes up to the output's size (NVScaler).
    pub fn upscales(&self) -> bool {
        self.render_scale < 1.0
    }

    /// Whether the display goes down to the output's size (supersampling).
    pub fn downscales(&self) -> bool {
        self.render_scale > 1.0
    }

    /// Whether CAS runs at the output's size: a sharpness above 0.
    pub fn sharpens(&self) -> bool {
        self.sharpen.is_some_and(|s| s > 0.0)
    }
}

/// CAS's weight on the four neighbours at full room for `sharpness`: from
/// -1/8 at 0 to -1/5 at 1 (AMD's mapping).
pub fn cas_lobe(sharpness: f32) -> f32 {
    let s = sharpness.clamp(0.0, 1.0);
    -1.0 / (8.0 + (5.0 - 8.0) * s)
}

/// How far CAS may pass the five pixels' range at sharpness 1, as a share of
/// it: above the brightest (bounded by the room to the peak) and below the
/// darkest (bounded by the darkest itself). Both scale with the sharpness.
/// The clamp alone made sharpness 1 hard to see after a supersample's box
/// downscale; the dark side stays small because dark units on bright ground
/// are where an undershoot turns pixels black. In a battle at sun 3°, render
/// scale 2, CAS 1: edge energy on the army 31.7 with the plain clamp, 39.3
/// with this, and no unit pixel near black (native CAS 1: 0.6%).
const CAS_OVERSHOOT: [f32; 2] = [0.5, 0.15];

/// CAS's block bytes: the lobe, the display's headroom (1 in SDR), the
/// image's size, the working space's luminance row and the overshoot.
fn cas_block(sharpness: f32, headroom: f32, size: vk::Extent2D, luma: [f32; 3]) -> Vec<u8> {
    let s = sharpness.clamp(0.0, 1.0);
    let mut bytes = Vec::with_capacity(CAS_UNIFORM_BYTES as usize);
    for v in [cas_lobe(sharpness), headroom.max(1e-3)] {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    for v in [size.width, size.height] {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let [up, down] = CAS_OVERSHOOT;
    for v in [luma[0], luma[1], luma[2], 0.0, up * s, down * s, 0.0, 0.0] {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

/// The linear mode's luma scale for the display's levels: `sqrt(paper
/// white / 80)` in HDR (the display's 1.0 is paper white), 1 in SDR (its
/// 1.0 is the sRGB white NIS assumes).
pub fn luma_scale(encoding: OutputEncoding, levels: DisplayLevels) -> f32 {
    if encoding.uses_display() {
        (levels.paper_white / 80.0).max(1e-3).sqrt()
    } else {
        1.0
    }
}

/// `NVScalerUpdateConfig` (NIS_Config.h) for the linear HDR mode, no
/// viewports: the block `shaders/nis.comp` reads, then the luma scale.
pub fn config(sharpness: f32, input: vk::Extent2D, output: vk::Extent2D, luma_scale: f32) -> [f32; 20] {
    let sharpness = sharpness.clamp(0.0, 1.0);
    let slider = sharpness - 0.5;
    let max_scale = if slider >= 0.0 { 1.25 } else { 1.75 };
    let min_scale = if slider >= 0.0 { 1.25 } else { 1.0 };
    let limit_scale = if slider >= 0.0 { 1.25 } else { 1.0 };
    let detect_ratio = 2.0 * 1127.0 / 1024.0;
    // The SDK's HDR (linear and PQ) parameters, with the linear mode's
    // luminance band.
    let detect_thres = 32.0 / 1024.0;
    let min_contrast = 1.5_f32;
    let max_contrast = 5.0_f32;
    let strength_min = (0.4 + slider * min_scale * 1.1_f32).max(0.0);
    let strength_max = 2.2 + slider * max_scale * 1.8;
    let limit_min = (0.10 + slider * limit_scale * 0.28_f32).max(0.06);
    let limit_max = 0.6 + slider * limit_scale * 0.6;
    let (start_y, end_y) = (0.3_f32, 0.5_f32);
    let (iw, ih) = (input.width.max(1) as f32, input.height.max(1) as f32);
    let (ow, oh) = (output.width.max(1) as f32, output.height.max(1) as f32);
    [
        detect_ratio,
        detect_thres,
        min_contrast,
        1.0 / (max_contrast - min_contrast),
        1.0, // kContrastBoost
        1.0 / 255.0,
        start_y,
        1.0 / (end_y - start_y),
        strength_min,
        strength_max - strength_min,
        limit_min,
        limit_max - limit_min,
        iw / ow,
        ih / oh,
        1.0 / ow,
        1.0 / oh,
        1.0 / iw,
        1.0 / ih,
        luma_scale,
        0.0,
    ]
}

/// The downscale's block bytes for `input` to `output`.
fn downscale_block(input: vk::Extent2D, output: vk::Extent2D) -> Vec<u8> {
    let ratio = [
        input.width as f32 / output.width.max(1) as f32,
        input.height as f32 / output.height.max(1) as f32,
    ];
    let mut bytes: Vec<u8> = ratio.iter().flat_map(|v| v.to_le_bytes()).collect();
    for v in [input.width, input.height, output.width, output.height] {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes.resize(DOWNSCALE_UNIFORM_BYTES as usize, 0);
    bytes
}

/// A filter table as a 2×64 RGBA32F texture's bytes: a phase per row, its
/// eight taps in two texels.
fn table_bytes(table: &[[f32; coef::TAPS]; coef::PHASES]) -> Vec<u8> {
    table.iter().flatten().flat_map(|v| v.to_le_bytes()).collect()
}

/// NVScaler's program and its filter tables.
struct Upscaler {
    program: BindlessCompute,
    tables: [(OwnedImage, Sampled2D); 2],
}

/// The passes' GPU objects, each made only when the settings use it.
pub struct Scaler {
    settings: Scaling,
    upscaler: Option<Upscaler>,
    downscale: Option<BindlessCompute>,
    sharpen: Option<BindlessCompute>,
    /// A linear clamp: NIS samples through it; the downscale only fetches.
    sampler: SamplerHandle,
}

fn groups(extent: vk::Extent2D, block: [u32; 2]) -> [u32; 3] {
    [extent.width.div_ceil(block[0]), extent.height.div_ceil(block[1]), 1]
}

impl Scaler {
    pub fn new(gpu: &GpuDevice, bindless: &mut Bindless, frames: usize, settings: Scaling) -> Result<Self> {
        let upscaler = if settings.upscales() {
            let program = BindlessCompute::new(
                gpu,
                bindless,
                "upscale",
                spirv!("nis.comp"),
                NIS_UNIFORM_BYTES,
                4,
                frames,
            )?;
            let mut table = |name: &str, t: &[[f32; coef::TAPS]; coef::PHASES]| -> Result<(OwnedImage, Sampled2D)> {
                let bytes = table_bytes(t);
                let image = crate::upload::image(
                    gpu,
                    vk::Format::R32G32B32A32_SFLOAT,
                    (coef::TAPS / 4) as u32,
                    coef::PHASES as u32,
                    &[&bytes],
                    name,
                )
                .with_context(|| format!("{name} upload"))?;
                let handle = bindless.sampled_2d(image.view, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?;
                Ok((image, handle))
            };
            let tables = [
                table("nis coef_scaler", &coef::SCALER)?,
                table("nis coef_usm", &coef::USM)?,
            ];
            Some(Upscaler { program, tables })
        } else {
            None
        };
        let downscale = settings
            .downscales()
            .then(|| {
                BindlessCompute::new(
                    gpu,
                    bindless,
                    "downscale",
                    spirv!("downscale.comp"),
                    DOWNSCALE_UNIFORM_BYTES,
                    2,
                    frames,
                )
            })
            .transpose()?;
        let sharpen = settings
            .sharpens()
            .then(|| {
                BindlessCompute::new(
                    gpu,
                    bindless,
                    "sharpen",
                    spirv!("cas.comp"),
                    CAS_UNIFORM_BYTES,
                    2,
                    frames,
                )
            })
            .transpose()?;
        let sampler = bindless.sampler(
            &vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR)
                .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
        )?;
        Ok(Self {
            settings,
            upscaler,
            downscale,
            sharpen,
            sampler,
        })
    }

    /// The slot's blocks for a display at `internal` and an output of
    /// `output`, encoded as `encoding` at `levels`, lit in a working space
    /// whose luminance row is `luma_row`.
    pub fn write(
        &mut self,
        slot: usize,
        internal: vk::Extent2D,
        output: vk::Extent2D,
        encoding: OutputEncoding,
        levels: DisplayLevels,
        luma_row: [f32; 3],
    ) {
        if let Some(u) = self.upscaler.as_mut() {
            let luma = luma_scale(encoding, levels);
            let words = config(Scaling::UPSCALE_SHARPNESS, internal, output, luma);
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            u.program.write_uniforms(slot, &bytes);
        }
        if let Some(d) = self.downscale.as_mut() {
            d.write_uniforms(slot, &downscale_block(internal, output));
        }
        if let (Some(s), Some(sharpness)) = (self.sharpen.as_mut(), self.settings.sharpen) {
            let headroom = if encoding.uses_display() {
                levels.headroom()
            } else {
                1.0
            };
            s.write_uniforms(slot, &cas_block(sharpness, headroom, output, luma_row));
        }
    }

    /// The display at the internal size to `output` (written whole): NVScaler
    /// or the downscale, as the settings say.
    pub fn record_scale(&self, ctx: &PassContext<'_>, input: ImageBinding, output: ImageBinding) -> Result<()> {
        let sampled = input.sampled.context("the scale's input has no sampled index")?;
        let storage = output.storage.context("the scale's output has no storage index")?;
        if let Some(u) = &self.upscaler {
            let handles = [sampled, u.tables[0].1.0.index, u.tables[1].1.0.index, storage];
            u.program
                .record(ctx, &handles, self.sampler.index, groups(output.extent, SCALER_BLOCK))
        } else {
            let d = self.downscale.as_ref().context("no scale pass made")?;
            let group = [DOWNSCALE_GROUP; 2];
            d.record(
                ctx,
                &[sampled, storage],
                self.sampler.index,
                groups(output.extent, group),
            )
        }
    }

    /// CAS from `input` to `output`, both at the output's size.
    pub fn record_sharpen(&self, ctx: &PassContext<'_>, input: ImageBinding, output: ImageBinding) -> Result<()> {
        let s = self.sharpen.as_ref().context("no sharpen pass made")?;
        let (sampled, storage) = (
            input.sampled.context("the sharpen's input has no sampled index")?,
            output.storage.context("the sharpen's output has no storage index")?,
        );
        s.record(
            ctx,
            &[sampled, storage],
            self.sampler.index,
            groups(output.extent, [CAS_GROUP; 2]),
        )
    }

    pub fn retire(&mut self, bindless: &mut Bindless) {
        if let Some(u) = self.upscaler.as_mut() {
            u.program.retire(bindless);
            for (_, handle) in &u.tables {
                bindless.retire_sampled(handle.0);
            }
        }
        for p in [self.downscale.as_mut(), self.sharpen.as_mut()].into_iter().flatten() {
            p.retire(bindless);
        }
        bindless.retire_sampler(self.sampler);
    }

    pub fn destroy(&mut self, gpu: &GpuDevice) {
        if let Some(mut u) = self.upscaler.take() {
            u.program.destroy(gpu);
            for (image, _) in &mut u.tables {
                image.destroy(gpu);
            }
        }
        for mut p in [self.downscale.take(), self.sharpen.take()].into_iter().flatten() {
            p.destroy(gpu);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn extent(width: u32, height: u32) -> vk::Extent2D {
        vk::Extent2D { width, height }
    }

    #[test]
    fn internal_size_scales_within_half_to_twice() {
        let s = |scale: f32| Scaling::new(scale, None).unwrap();
        assert_eq!(s(2.0 / 3.0).internal(extent(3840, 1600)), extent(2560, 1067));
        assert_eq!(s(0.5).internal(extent(1281, 721)), extent(641, 361));
        assert_eq!(s(1.0).internal(extent(1280, 720)), extent(1280, 720));
        assert_eq!(s(2.0).internal(extent(1280, 720)), extent(2560, 1440));
        assert_eq!(s(1.5).internal(extent(1281, 721)), extent(1922, 1082));
        assert!(Scaling::new(0.4, None).is_err());
        assert!(Scaling::new(2.5, None).is_err());
        assert!(Scaling::new(1.0, Some(1.5)).is_err());
    }

    #[test]
    fn the_settings_pick_the_passes() {
        let up = Scaling::new(0.5, None).unwrap();
        assert!(up.upscales() && !up.downscales() && !up.sharpens());
        let up_sharp = Scaling::new(0.5, Some(0.8)).unwrap();
        assert!(up_sharp.upscales() && up_sharp.sharpens());
        let native = Scaling::new(1.0, None).unwrap();
        assert!(!native.active());
        let sharp = Scaling::new(1.0, Some(0.3)).unwrap();
        assert!(sharp.active() && sharp.sharpens() && !sharp.upscales() && !sharp.downscales());
        let zero = Scaling::new(1.0, Some(0.0)).unwrap();
        assert!(!zero.active() && !zero.sharpens());
        let ss_zero = Scaling::new(2.0, Some(0.0)).unwrap();
        assert!(ss_zero.active() && ss_zero.downscales() && !ss_zero.sharpens());
        let up_zero = Scaling::new(0.5, Some(0.0)).unwrap();
        assert!(up_zero.active() && !up_zero.sharpens());
        let ss = Scaling::new(2.0, Some(0.3)).unwrap();
        assert!(ss.downscales() && ss.sharpens());
    }

    /// Every upscale the settings allow gives sizes NIS's config accepts
    /// (scale in [0.5, 1] per axis).
    #[test]
    fn config_scale_stays_in_nis_range() {
        for output in [extent(1280, 720), extent(3840, 1600), extent(1, 1), extent(3, 2)] {
            for scale in [0.5, 0.6, 2.0 / 3.0, 0.77, 1.0] {
                let input = Scaling::new(scale, None).unwrap().internal(output);
                let c = config(0.5, input, output, 1.0);
                for s in [c[12], c[13]] {
                    assert!((0.5..=1.0).contains(&s), "{output:?} at {scale}: NIS scale {s}");
                }
            }
        }
    }

    /// Every supersample keeps the downscale's footprint within 3 texels.
    #[test]
    fn downscale_ratio_stays_within_two() {
        for output in [extent(1280, 720), extent(1, 1), extent(3, 2)] {
            for scale in [1.0, 1.3, 1.5, 2.0] {
                let input = Scaling::new(scale, None).unwrap().internal(output);
                let b = downscale_block(input, output);
                let ratio = [0, 4].map(|o| f32::from_le_bytes(b[o..o + 4].try_into().unwrap()));
                for r in ratio {
                    assert!((1.0..=2.0).contains(&r), "{output:?} at {scale}: ratio {r}");
                }
            }
        }
    }

    /// The port matches NVScalerUpdateConfig's linear-mode values at the
    /// default sharpness.
    #[test]
    fn config_matches_the_sdk_at_half_sharpness() {
        let c = config(0.5, extent(1920, 1080), extent(3840, 2160), 1.0);
        let expected = [
            2.0 * 1127.0 / 1024.0,
            32.0 / 1024.0,
            1.5,
            1.0 / 3.5,
            1.0,
            1.0 / 255.0,
            0.3,
            5.0,
            0.4,
            1.8,
            0.10,
            0.5,
            0.5,
            0.5,
            1.0 / 3840.0,
            1.0 / 2160.0,
            1.0 / 1920.0,
            1.0 / 1080.0,
            1.0,
            0.0,
        ];
        for (i, (a, b)) in c.iter().zip(expected).enumerate() {
            assert!((a - b).abs() < 1e-6, "word {i}: {a} vs {b}");
        }
    }

    /// AMD's mapping: -1/8 at sharpness 0, -1/5 at 1.
    #[test]
    fn cas_lobe_spans_amds_range() {
        assert_eq!(cas_lobe(0.0), -0.125);
        assert!((cas_lobe(1.0) + 0.2).abs() < 1e-7);
        assert!(cas_lobe(0.5) < cas_lobe(0.0) && cas_lobe(0.5) > cas_lobe(1.0));
        assert_eq!(
            cas_block(0.5, 1.78, extent(4, 2), [0.2126, 0.7152, 0.0722]).len(),
            CAS_UNIFORM_BYTES as usize
        );
    }

    #[test]
    fn luma_scale_follows_paper_white_in_hdr_only() {
        let levels = DisplayLevels {
            paper_white: 203.0,
            peak: 361.0,
        };
        assert_eq!(luma_scale(OutputEncoding::Sdr, levels), 1.0);
        let s = luma_scale(OutputEncoding::Hdr10Pq, levels);
        assert!((s * s - 203.0 / 80.0).abs() < 1e-5);
    }

    #[test]
    fn tables_are_two_texels_by_sixty_four() {
        assert_eq!(table_bytes(&coef::SCALER).len(), 2 * 64 * 16);
        // Phase 0 is the identity tap.
        assert_eq!(coef::SCALER[0][2], 1.0);
    }
}
