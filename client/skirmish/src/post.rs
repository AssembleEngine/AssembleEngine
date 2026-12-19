//! The post chain (master's `exposure.rs`, `bloom.rs`, `tonemap.rs`):
//! automatic exposure (the histogram cleared, the scene metered, the EV
//! eased into a 1×1 image), the bloom (the glow at a quarter of the size,
//! blurred along x and y), and the tonemap, which writes the display:
//! linear light in units of paper white, in the working space. The
//! engine's tail encodes it.

use crate::colorspace;
use crate::frame::mat;
use crate::program::{Program, bytes_of, slice_bytes};
use crate::settings::Config;
use ae_render_sdk::abi::module::{FrameData, debug};
use ae_render_sdk::abi::table::vk as tvk;
use ae_render_sdk::scene::*;
use ae_render_sdk::{spirv, vk};

pub const BLOOM_STRENGTH: f32 = 0.3;
pub const BLOOM_FORMAT: u32 = vk::FORMAT_R16G16B16A16_SFLOAT;
pub const EXPOSURE_FORMAT: u32 = vk::FORMAT_R32G32B32A32_SFLOAT;
pub const EXPOSURE_BINS: u32 = 128;

/// The bloom images' size for a target (a quarter, at least 1).
pub fn bloom_size(width: u32, height: u32) -> (u32, u32) {
    (
        ((width as f32 * 0.25).round() as u32).max(1),
        ((height as f32 * 0.25).round() as u32).max(1),
    )
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Meter {
    params: [f32; 4],
    rates: [f32; 4],
    trim: [f32; 4],
    vision: [f32; 4],
    flags: [f32; 4],
    meter: [f32; 4],
    inv_view_proj: [f32; 16],
    luma: [f32; 4],
}

/// What the post chain reads from the scene.
#[derive(Clone, Copy)]
pub struct Inputs {
    pub stats: Option<crate::lights::LightBuffers>,
    pub scene: ImageId,
    /// The water volume's image (`water.volume.out`), read in place of the
    /// scene on the frames the volume is drawn.
    pub volume: Option<ImageId>,
    pub depth: ImageId,
    pub glow: ImageId,
    /// The fog of war's planes: the meter undoes its dimming.
    pub vision: Option<BufferId>,
    /// And its looks' field (`vision.rs`).
    pub fog: Option<ImageId>,
}

impl Inputs {
    /// The image the meter and the tonemap read this frame.
    fn shown(&self, volume_drawn: bool) -> ImageId {
        match self.volume {
            Some(v) if volume_drawn => v,
            _ => self.scene,
        }
    }

    /// Both images the scene can come from, as the meter and the tonemap
    /// declare them: either may be read on a given frame.
    fn sampled<M>(&self, pass: Pass<M>, stage: ShaderStage) -> Pass<M> {
        let pass = pass.sampled(self.scene, stage);
        match self.volume {
            Some(v) => pass.sampled(v, stage),
            None => pass,
        }
    }
}

pub struct Post {
    exposure: ImageId,
    histogram: BufferId,
    settings: BufferId,
    table: BufferId,
    meter: PipelineId,
    adapt: PipelineId,
    sampler: SamplerId,
    downsample: Program,
    blur_x: Program,
    blur_y: Program,
    tonemap: Program,
    bloom: [ImageId; 2],
    inputs: Inputs,
    extent: (u32, u32),
    bloom_on: bool,
    vision_on: bool,
    /// This frame's: the water volume is drawn (`Water::volume_shows`).
    volume_drawn: bool,
}

/// The eased EV100, kept from frame to frame: what draws before the metering
/// finds the last frame's in it.
pub fn exposure<M>(g: &mut Graph<M>) -> ImageId {
    g.image(
        "exposure",
        ImageSpec::color_2d(EXPOSURE_FORMAT, 1, 1, vk::USAGE_SAMPLED | vk::USAGE_STORAGE),
        Class::State,
    )
}

impl Post {
    pub fn declare<M: 'static>(
        g: &mut Graph<M>,
        c: &Config,
        inputs: Inputs,
        exposure: ImageId,
        display: ImageId,
        get: impl Fn(&mut M) -> &mut Post + Copy + 'static,
    ) -> Self {
        let histogram = g.buffer(
            "exposure.histogram",
            EXPOSURE_BINS as u64 * 4,
            vk::BUFFER_STORAGE | vk::BUFFER_TRANSFER_DST,
            Class::State,
        );
        let settings = g.buffer(
            "exposure.settings",
            size_of::<Meter>() as u64,
            vk::BUFFER_UNIFORM,
            Class::Upload,
        );
        let table = g.buffer(
            "exposure.handles",
            4 * crate::program::TABLE_WORDS as u64,
            vk::BUFFER_UNIFORM,
            Class::Upload,
        );
        let compute = |g: &mut Graph<M>, name: &'static str, code: &'static [u8]| {
            g.pipeline(&Pipeline::Compute {
                name,
                code,
                flags: 0,
                spec: Vec::new(),
            })
        };
        let meter = compute(g, "exposure meter", spirv!("exposure_meter.comp"));
        let adapt = compute(g, "exposure adapt", spirv!("exposure_adapt.comp"));
        let sampler = g.sampler(&Sampler {
            mipmap: tvk::MIPMAP_NEAREST,
            ..Sampler::linear(tvk::ADDRESS_CLAMP_TO_EDGE)
        });
        let (bw, bh) = bloom_size(c.width, c.height);
        let bloom_image = |g: &mut Graph<M>, name: &str| {
            g.image(
                name,
                ImageSpec::color_2d(BLOOM_FORMAT, bw, bh, vk::USAGE_SAMPLED | vk::USAGE_COLOR_ATTACHMENT),
                Class::Transient,
            )
        };
        let bloom = [bloom_image(g, "bloom.0"), bloom_image(g, "bloom.1")];
        let downsample = Program::declare(g, "bloom downsample", spirv!("bloom_downsample.frag"), BLOOM_FORMAT, 16);
        let blur_x = Program::declare(g, "bloom blur x", spirv!("bloom_blur_x.frag"), BLOOM_FORMAT, 0);
        let blur_y = Program::declare(g, "bloom blur y", spirv!("bloom_blur_y.frag"), BLOOM_FORMAT, 0);
        let shader: &[u8] = if inputs.stats.is_some() {
            spirv!("tonemap_lights.frag")
        } else {
            spirv!("tonemap.frag")
        };
        let tonemap = Program::declare(g, "tonemap", shader, DISPLAY_FORMAT, 96);
        let cs = ShaderStage::Compute;
        let fs = ShaderStage::Fragment;
        g.add_pass(
            Pass::transfer("exposure clear")
                .transfer_dst(histogram)
                .executes(move |m: &mut M, r| r.fill(get(m).histogram, 0, WHOLE_SIZE, 0)),
        );
        let mut meter_pass = inputs
            .sampled(Pass::compute("exposure meter"), cs)
            .sampled(inputs.depth, cs)
            .sampled(inputs.glow, cs)
            .read_write(histogram, cs)
            .uniform(settings, cs)
            .uniform(table, cs);
        if let Some(v) = inputs.vision {
            meter_pass = meter_pass.read(v, cs);
        }
        if let Some(fog) = inputs.fog {
            meter_pass = meter_pass.sampled(fog, cs);
        }
        g.add_pass(meter_pass.executes(move |m: &mut M, r| get(m).record_meter(r)));
        g.add_pass(
            Pass::compute("exposure adapt")
                .read(histogram, cs)
                .image_read_write(exposure, cs)
                .uniform(settings, cs)
                .uniform(table, cs)
                .executes(move |m: &mut M, r| {
                    let p = get(m);
                    r.bind(p.adapt);
                    let mut push = Push::default();
                    push.table(r.uniform(p.table));
                    r.push(&push);
                    r.dispatch(1, 1, 1);
                }),
        );
        g.add_pass(
            downsample
                .reads(Pass::raster("bloom downsample"))
                .sampled(inputs.glow, fs)
                .sampled(exposure, fs)
                .color(bloom[0], LoadOp::DontCare)
                .executes(move |m: &mut M, r| {
                    let p = get(m);
                    p.downsample.record(r, r.sampler(p.sampler))
                }),
        );
        g.add_pass(
            blur_x
                .reads(Pass::raster("bloom blur x"))
                .sampled(bloom[0], fs)
                .color(bloom[1], LoadOp::DontCare)
                .executes(move |m: &mut M, r| {
                    let p = get(m);
                    p.blur_x.record(r, r.sampler(p.sampler))
                }),
        );
        g.add_pass(
            blur_y
                .reads(Pass::raster("bloom blur y"))
                .sampled(bloom[1], fs)
                .color(bloom[0], LoadOp::DontCare)
                .executes(move |m: &mut M, r| {
                    let p = get(m);
                    p.blur_y.record(r, r.sampler(p.sampler))
                }),
        );
        let mut pass = tonemap.reads(Pass::raster("tonemap"));
        if let Some(stats) = inputs.stats {
            pass = stats.reads(pass, fs);
        }
        g.add_pass(
            inputs
                .sampled(pass, fs)
                .sampled(bloom[0], fs)
                .sampled(exposure, fs)
                .color(display, LoadOp::DontCare)
                .executes(move |m: &mut M, r| {
                    let p = get(m);
                    p.tonemap.record(r, r.sampler(p.sampler))
                }),
        );
        Self {
            exposure,
            histogram,
            settings,
            table,
            meter,
            adapt,
            sampler,
            downsample,
            blur_x,
            blur_y,
            tonemap,
            bloom,
            inputs,
            extent: (c.width, c.height),
            bloom_on: true,
            vision_on: false,
            volume_drawn: false,
        }
    }

    pub fn update(
        &mut self,
        c: &Config,
        f: &FrameData,
        ix: &Indices<'_>,
        vision: Option<[f32; 4]>,
        volume_drawn: bool,
        up: &mut Uploads,
    ) {
        self.bloom_on = f.flags & debug::BLOOM != 0;
        self.volume_drawn = volume_drawn;
        self.vision_on = vision.is_some() && self.inputs.vision.is_some();
        let bloom = if self.bloom_on { c.bloom } else { 0.0 };
        // The engine steps the clock: 1/60 s a frame in a readback, real
        // time (capped) in a window.
        let dt = f.dt;
        let l = c.working.luminance_row();
        let meter = Meter {
            params: [
                c.ev100,
                dt.clamp(0.0, 0.1),
                crate::lighting::MIN_EV100,
                crate::lighting::MAX_EV100,
            ],
            rates: [
                if c.auto_exposure { 1.0 } else { 0.0 },
                c.exposure_key,
                crate::lighting::TOWARD_BRIGHTER_PER_SECOND,
                crate::lighting::TOWARD_DARKER_PER_SECOND,
            ],
            trim: [
                crate::lighting::METER_LOW_PERCENTILE,
                crate::lighting::METER_HIGH_PERCENTILE,
                EXPOSURE_BINS as f32,
                0.0,
            ],
            vision: vision.unwrap_or([1.0; 4]),
            flags: [
                if vision.is_some() { 1.0 } else { 0.0 },
                crate::vision::choice().0 as u32 as f32,
                0.0,
                0.0,
            ],
            meter: [
                bloom.max(0.0),
                crate::lighting::METER_CENTER_WEIGHT,
                crate::lighting::METER_CENTER_SIGMA,
                0.0,
            ],
            inv_view_proj: mat(&f.view_proj).inverse().to_cols_array(),
            luma: [l[0], l[1], l[2], 0.0],
        };
        up.write(self.settings, 0, bytes_of(&meter));
        let handles = [
            ix.uniform(self.settings),
            ix.storage_buffer(self.histogram),
            ix.storage_image(self.exposure),
        ];
        up.write_pod(self.table, 0, &handles);
        // The bloom's downsample: the scene's EV and the exposure image.
        let words: [f32; 4] = [c.ev100, 1.0, 0.0, 0.0];
        self.downsample.write(
            up,
            slice_bytes(&words),
            &[ix.sampled(self.inputs.glow), ix.sampled(self.exposure)],
        );
        self.blur_x.write(up, &[], &[ix.sampled(self.bloom[0])]);
        self.blur_y.write(up, &[], &[ix.sampled(self.bloom[1])]);
        // The tonemap writes the display in the working space (the
        // identity); the engine's encode maps it to the output.
        let mut tone: Vec<f32> = vec![bloom, 1.0, 1.0, c.ev100];
        let identity = colorspace::matrix(c.working.gamut(), c.working.gamut());
        for col in colorspace::columns(identity) {
            tone.extend_from_slice(&col);
            tone.push(0.0);
        }
        let out = c.working.gamut().luminance_row();
        tone.extend_from_slice(&[out[0], out[1], out[2], 0.0]);
        tone.extend_from_slice(&c.working.from_709([0.065, 0.0, -0.085]));
        tone.push(c.grade);
        let stats = self.inputs.stats.map(|s| s.handles(ix)).unwrap_or_default();
        self.tonemap.write(
            up,
            slice_bytes(&tone),
            &[
                ix.sampled(self.inputs.shown(volume_drawn)),
                ix.sampled(self.bloom[0]),
                ix.sampled(self.exposure),
                stats[0],
                stats[1],
                stats[2],
            ],
        );
    }

    fn record_meter(&self, r: &mut Recorder<'_>) {
        let mut push = Push::default();
        push.table(r.uniform(self.table));
        // Depth and vision: the meter undoes the fog of war's dimming.
        push.words[0] = u32::from(self.vision_on);
        push.words[1] = 1;
        push.words[2] = match (self.vision_on, self.inputs.vision) {
            (true, Some(v)) => r.storage_buffer(v),
            _ => 0,
        };
        push.words[3] = self.inputs.fog.map_or(0, |fog| r.sampled(fog));
        push.image(0, r.sampled(self.inputs.shown(self.volume_drawn)))
            .image(1, r.sampled(self.inputs.depth))
            .image(2, r.sampled(self.inputs.glow))
            .sampler(0, r.sampler(self.sampler));
        r.bind(self.meter);
        r.push(&push);
        let (w, h) = self.extent;
        r.dispatch(w.div_ceil(4).div_ceil(8).max(1), h.div_ceil(4).div_ceil(8).max(1), 1);
    }
}
