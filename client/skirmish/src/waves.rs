//! The water's waves (master's `water/waves.rs`, `mesh.rs`, `shore.rs`): a
//! patch of wave texture around the camera's focus, the conforming mesh
//! that displaces the surface by it, and the shore's travel-time field.
//!
//! * `water splat` and `water churn` draw the wave sources (`wave_sources.rs`:
//!   the wakes of the units under way in the water, from the feed, and the
//!   blasts of explosions on it, from the effects) additively into the raw
//!   and churn images (the churn's fourth channel is the silt they stir up,
//!   which `water underwater` shows), `water blur` writes the filtered waves
//!   (the raw waves and the analytic swell).
//! * `water lod`: a CBT over the wave patch (depth 16) builds the mesh's
//!   leaves and indirect draw.
//! * `shore bake`: a jump flood from the waterline over the ground's
//!   heights into the shore field, on the first frame and when a corner
//!   crosses the water level.

use crate::feed::Feed;
use crate::frame::sun_direction;
use crate::leb::Cbt;
use crate::params::WaterParams;
use crate::program::slice_bytes;
use crate::settings::Config;
use crate::terrain::{GroundInputs, Samplers, Terrain};
use crate::units::Hull;
use crate::wave_sources::{self, Sources};
use ae_render_sdk::abi::commands::Barrier;
use ae_render_sdk::abi::module::{FRAME_GROUND_CHANGED, FRAME_STATE_FRESH, FRAME_WATER_MASK_UNCHANGED, FrameData};
use ae_render_sdk::abi::table::vk as tvk;
use ae_render_sdk::scene::*;
use ae_render_sdk::{spirv, vk};
use glam::{Vec2, Vec3};

pub const SIZE: u32 = 1024;
/// The patch's heights stay within this many metres of the water level
/// (`water_patch.glsl`'s `WAVE_BOUND`: the blur clamps there).
pub const WAVE_BOUND: f32 = 4.0;
pub const FORMAT: u32 = vk::FORMAT_R16G16B16A16_SFLOAT;
/// Vertices of a ring's strip (`water_ring.vert`) and of a wake's stretch.
const RING_VERTICES: u32 = 6 * 40;
const WAKE_VERTICES: u32 = 6;
const BLUR_TILE: u32 = 32;
const PROTOTYPE_TEXEL: f32 = 600.0 / 2048.0;
const MESH_DEPTH: u32 = 16;
const MESH_TREE_DEPTH: u32 = MESH_DEPTH - 5;
const MESH_LEAVES: u64 = 1 << MESH_DEPTH;
/// The side of the far patch (`water_patch.glsl`), metres: silt shows this far.
const FAR_SPAN: f32 = 2400.0;
/// The far patch lies ahead of the camera's target by at most this.
const FAR_AHEAD: f32 = 700.0;
const SHORE_FORMAT: u32 = 76; // R16_SFLOAT
const SEED_FORMAT: u32 = 81; // R16G16_UINT
const SHORE_GROUP: u32 = 8;

/// The wave patch: where the wave texture lies on the map.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Patch {
    pub origin: Vec2,
    pub span: f32,
}

impl Patch {
    pub fn new(target: Vec2, camera: Vec3, distance: f32) -> Self {
        let span = (distance * 1.5).clamp(SIZE as f32 * PROTOTYPE_TEXEL, 1600.0);
        let ahead = target - Vec2::new(camera.x, camera.z);
        let center = target - ahead * 0.2;
        let texel = span / SIZE as f32;
        Self {
            origin: (center / texel).floor() * texel - span * 0.5,
            span,
        }
    }

    /// The silt's past the waves' patch. The more the camera is tilted, the farther
    /// ahead of its target it lies.
    pub fn far(f: &FrameData) -> Self {
        let target = Vec2::new(f.focus[0], f.focus[2]);
        let ahead = target - Vec2::new(f.eye[0], f.eye[2]);
        let texel = FAR_SPAN / SIZE as f32;
        let center = target + ahead.clamp_length_max(FAR_AHEAD);
        Self {
            origin: (center / texel).floor() * texel - FAR_SPAN * 0.5,
            span: FAR_SPAN,
        }
    }

    pub fn of(f: &FrameData) -> Self {
        Self::new(
            Vec2::new(f.focus[0], f.focus[2]),
            Vec3::new(f.eye[0], f.eye[1], f.eye[2]),
            f.focus[3],
        )
    }

    pub fn push(self, push: &mut Push) {
        push.words2[..3].copy_from_slice(&[self.origin.x.to_bits(), self.origin.y.to_bits(), self.span.to_bits()]);
    }

    /// Whether `p` lies on the patch, or within `margin` of its span
    /// outside it.
    pub fn reaches(self, p: Vec2, margin: f32) -> bool {
        let uv = (p - self.origin) / self.span;
        uv.cmpge(Vec2::splat(-margin)).all() && uv.cmple(Vec2::splat(1.0 + margin)).all()
    }
}

/// The analytic swell (master's `waves::Swell`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Swell {
    pub wind: [f32; 2],
    pub scale: f32,
    pub strength: f32,
}

impl Swell {
    pub fn of(p: &WaterParams) -> Self {
        let wind = Vec2::from_array(p.wind).try_normalize().unwrap_or(Vec2::X);
        Self {
            wind: wind.to_array(),
            scale: (core::f32::consts::TAU / 0.060 / p.swell_length.max(1.0)).clamp(0.5, 2.5),
            strength: (p.swell_amplitude / 0.4).clamp(0.0, 4.0),
        }
    }

    pub fn words(&self) -> [u32; 4] {
        [self.wind[0], self.wind[1], self.scale, self.strength].map(f32::to_bits)
    }
}

/// What the surface, the units and the volume read of the waves.
#[derive(Clone, Copy)]
pub struct WaveImages {
    pub waves: ImageId,
    pub churn: ImageId,
    /// The churn again, over the far patch: for its silt.
    pub far: ImageId,
    pub shore: ImageId,
    pub leaves: BufferId,
    pub indirect: BufferId,
    pub still: ImageId,
    pub ripples: ImageId,
    pub foam: ImageId,
}

pub struct Waves {
    pub images: WaveImages,
    raw: ImageId,
    points: BufferId,
    rings: BufferId,
    /// The wakes' stretches, then those being laid.
    segments: BufferId,
    splat: PipelineId,
    ring: PipelineId,
    wake: PipelineId,
    churn: PipelineId,
    silt: PipelineId,
    blur: PipelineId,
    tree: BufferId,
    bits: BufferId,
    snap: BufferId,
    mesh_table: BufferId,
    prepare: PipelineId,
    update: PipelineId,
    reduce: PipelineId,
    seeds: [ImageId; 2],
    shore_params: BufferId,
    shore_table: BufferId,
    shore: PipelineId,
    ground: GroundInputs,
    samplers: Samplers,
    /// This frame's push base (patch, swell and map constants), patch,
    /// swell, time, whether the shore bakes.
    push: Push,
    pub patch: Patch,
    pub far: Patch,
    pub swell: Swell,
    time: f32,
    /// A bake is pending, and this frame's.
    bake: bool,
    bake_now: bool,
    /// The live wave sources.
    pub live: Sources,
    shore_size: (u32, u32),
    norm_level: f32,
    cell: f32,
    init: Option<Cbt>,
}

impl Waves {
    /// The wave passes, the mesh LOD and the shore bake (before the
    /// terrain's LOD, as master declared them).
    pub fn declare<M: 'static>(
        g: &mut Graph<M>,
        c: &Config,
        terrain: &Terrain,
        ground: GroundInputs,
        samplers: Samplers,
        get: impl Fn(&mut M) -> (&Waves, &Terrain) + Copy + 'static,
    ) -> Self {
        let image = |g: &mut Graph<M>, name: &str, write: u32| {
            g.image(
                name,
                ImageSpec::color_2d(FORMAT, SIZE, SIZE, write | vk::USAGE_SAMPLED | vk::USAGE_TRANSFER_SRC),
                Class::Transient,
            )
        };
        let raw = image(g, "water.raw", vk::USAGE_COLOR_ATTACHMENT);
        let churn = image(g, "water.churn", vk::USAGE_COLOR_ATTACHMENT);
        let far = image(g, "water.far", vk::USAGE_COLOR_ATTACHMENT);
        let waves = image(g, "water.waves", vk::USAGE_STORAGE);
        let storage = vk::BUFFER_STORAGE;
        let kept = |g: &mut Graph<M>, name: &str, records: usize, words: usize| {
            let bytes = 4 * (records * words) as u64;
            g.buffer(name, bytes, storage | vk::BUFFER_TRANSFER_DST, Class::State)
        };
        use wave_sources::{MAX_HEADS, MAX_POINTS, MAX_RINGS, MAX_SEGMENTS, POINT_WORDS, RING_WORDS, SEGMENT_WORDS};
        let points = kept(g, "water.points", MAX_POINTS, POINT_WORDS);
        let rings = kept(g, "water.rings", MAX_RINGS, RING_WORDS);
        let segments = kept(g, "water.wakes", MAX_SEGMENTS + MAX_HEADS, SEGMENT_WORDS);
        let leaves = g.buffer("water.mesh.leaves", MESH_LEAVES * 32, storage, Class::Transient);
        let indirect = g.buffer(
            "water.mesh.indirect",
            9 * 4,
            storage | vk::BUFFER_INDIRECT | vk::BUFFER_TRANSFER_SRC,
            Class::Transient,
        );
        let cbt = Cbt::new(MESH_DEPTH);
        let tree = g.buffer(
            "water.mesh.tree",
            4 * cbt.tree.len() as u64,
            storage | vk::BUFFER_TRANSFER_DST,
            Class::State,
        );
        let bits = g.buffer(
            "water.mesh.bits",
            4 * cbt.bits.len() as u64,
            storage | vk::BUFFER_TRANSFER_DST,
            Class::State,
        );
        let snap = g.buffer(
            "water.mesh.snapshot",
            4 * cbt.bits.len() as u64,
            storage | vk::BUFFER_TRANSFER_DST,
            Class::State,
        );
        let table_bytes = 4 * crate::program::TABLE_WORDS as u64;
        let mesh_table = g.buffer("water.mesh.handles", table_bytes, vk::BUFFER_UNIFORM, Class::Upload);
        let (sw, sh) = (c.ground.cells.0 + 1, c.ground.cells.1 + 1);
        let shore_usage = vk::USAGE_STORAGE | vk::USAGE_SAMPLED | vk::USAGE_TRANSFER_SRC;
        let shore = g.image(
            "water.shore",
            ImageSpec::color_2d(SHORE_FORMAT, sw, sh, shore_usage),
            Class::State,
        );
        let seeds = [
            g.image(
                "water.shore.seeds.a",
                ImageSpec::color_2d(SEED_FORMAT, sw, sh, shore_usage),
                Class::State,
            ),
            g.image(
                "water.shore.seeds.b",
                ImageSpec::color_2d(SEED_FORMAT, sw, sh, shore_usage),
                Class::State,
            ),
        ];
        let shore_params = g.buffer("water.shore.params", 16, storage, Class::Upload);
        let shore_table = g.buffer("water.shore.handles", table_bytes, vk::BUFFER_UNIFORM, Class::Upload);
        let compute = |g: &mut Graph<M>, name: &'static str, code: &'static [u8]| {
            g.pipeline(&Pipeline::Compute {
                name,
                code,
                flags: 0,
                spec: Vec::new(),
            })
        };
        let splat_pipeline = |g: &mut Graph<M>, name: &'static str, vertex: &'static [u8], fragment: &'static [u8]| {
            // Where clouds of silt lie over one another it is as thick as the thickest: were
            // they added up, a crowd's would stay a closed sheet until they all end.
            let blend = match name {
                "water churn" | "water silt" => Blend::AdditiveMaxAlpha,
                _ => Blend::Additive,
            };
            g.pipeline(&Pipeline::Graphics {
                name,
                vertex,
                fragment,
                topology: tvk::TOPOLOGY_TRIANGLE_LIST,
                polygon: tvk::POLYGON_FILL,
                cull: tvk::CULL_NONE,
                depth: None,
                colors: vec![ColorTarget::new(FORMAT, blend)],
                flags: 0,
                extra: Extra::default(),
            })
        };
        let vertex = spirv!("water_splat.vert");
        let splat = splat_pipeline(g, "water splat", vertex, spirv!("water_splat.frag"));
        let ring = splat_pipeline(g, "water ring", spirv!("water_ring.vert"), spirv!("water_ring.frag"));
        let wake = splat_pipeline(g, "water wake", spirv!("water_wake.vert"), spirv!("water_wake.frag"));
        let churn_pipeline = splat_pipeline(g, "water churn", vertex, spirv!("water_churn.frag"));
        let silt = splat_pipeline(g, "water silt", spirv!("water_wake.vert"), spirv!("water_silt.frag"));
        let blur = compute(g, "water blur", spirv!("water_blur.comp"));
        let prepare = compute(g, "water cbt prepare", spirv!("cbt_prepare_water.comp"));
        let update = compute(g, "water lod error", spirv!("water_lod_error.comp"));
        let reduce = compute(g, "water cbt reduce", spirv!("cbt_reduce_water.comp"));
        let shore_pipeline = compute(g, "water shore", spirv!("water_shore.comp"));
        let (cs, vs, gs) = (ShaderStage::Compute, ShaderStage::Vertex, ShaderStage::Graphics);
        let still = g.engine_image("engine.water.static");
        let ripples = g.engine_image("engine.water.ripples");
        let foam = g.engine_image("engine.water.foam");
        // The shore field: from the ground's heights, when they are new.
        g.add_pass(
            Pass::compute("shore bake")
                .image_write(shore, cs)
                .image_read_write(seeds[0], cs)
                .image_read_write(seeds[1], cs)
                .read(shore_params, cs)
                .uniform(shore_table, cs)
                .sampled(ground.heights, cs)
                .executes(move |m: &mut M, r| {
                    let (w, _) = get(m);
                    w.record_shore(r)
                }),
        );
        for (name, target, churning, afar) in [
            ("water splat", raw, false, false),
            ("water churn", churn, true, false),
            ("water silt", far, true, true),
        ] {
            g.add_pass(
                Pass::raster(name)
                    .read(points, vs)
                    .read(rings, vs)
                    .read(segments, vs)
                    .color_clear(target, [0.0; 4])
                    .executes(move |m: &mut M, r| {
                        let (w, _) = get(m);
                        w.record_sources(r, if afar { w.far } else { w.patch }, churning)
                    }),
            );
        }
        g.add_pass(
            Pass::compute("water blur")
                .sampled(raw, cs)
                .sampled(churn, cs)
                .sampled(still, cs)
                .sampled(ground.heights, cs)
                .discard(waves, Role::StorageImageWrite(cs))
                .executes(move |m: &mut M, r| {
                    let (w, _) = get(m);
                    let mut push = w.push;
                    push.image(0, r.sampled(raw));
                    push.words[0] = r.storage_image(w.images.waves);
                    r.bind(w.blur);
                    r.push(&push);
                    r.dispatch(SIZE / BLUR_TILE, SIZE / BLUR_TILE, 1);
                }),
        );
        let rw = Role::StorageBufferReadWrite(cs);
        let wr = Role::StorageBufferWrite(cs);
        g.add_pass(
            Pass::compute("water lod")
                .sampled(waves, cs)
                .discard(leaves, wr)
                .discard(indirect, wr)
                .access(tree, rw)
                .access(bits, rw)
                .access(snap, rw)
                .uniform(mesh_table, cs)
                .uniform(terrain.frame, cs)
                .executes(move |m: &mut M, r| {
                    let (w, t) = get(m);
                    w.record_mesh(r, t)
                }),
        );
        let _ = gs;
        let norm_level =
            (c.ground.water_level.unwrap_or(0.0) - c.ground.height_offset) / c.ground.height_scale.max(1e-6);
        Self {
            images: WaveImages {
                waves,
                churn,
                far,
                shore,
                leaves,
                indirect,
                still,
                ripples,
                foam,
            },
            raw,
            points,
            rings,
            segments,
            splat,
            ring,
            wake,
            churn: churn_pipeline,
            silt,
            blur,
            tree,
            bits,
            snap,
            mesh_table,
            prepare,
            update,
            reduce,
            seeds,
            shore_params,
            shore_table,
            shore: shore_pipeline,
            ground,
            samplers,
            push: Push::default(),
            patch: Patch::default(),
            far: Patch::default(),
            swell: Swell::of(&c.water_params),
            time: 0.0,
            bake: true,
            bake_now: false,
            shore_size: (sw, sh),
            norm_level,
            cell: c.ground.cell_size,
            init: Some(cbt),
            live: Sources::default(),
        }
    }

    /// The frame's constants and wave sources: the wakes of `feed`'s
    /// rows (`hulls`, by class) on a new tick, the blasts
    /// already in [`Self::live`], all uploaded.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        c: &Config,
        f: &FrameData,
        ix: &Indices<'_>,
        terrain: &Terrain,
        feed: Option<&Feed>,
        hulls: &[Hull],
        up: &mut Uploads,
    ) {
        if f.flags & FRAME_STATE_FRESH != 0 {
            if let Some(cbt) = &self.init {
                up.write(self.tree, 0, slice_bytes(&cbt.tree));
                up.write(self.bits, 0, slice_bytes(&cbt.bits));
                up.write(self.snap, 0, slice_bytes(&cbt.bits));
            }
            self.bake = true;
        }
        if f.flags & FRAME_GROUND_CHANGED != 0 && f.flags & FRAME_WATER_MASK_UNCHANGED == 0 {
            self.bake = true;
        }
        self.bake_now = std::mem::take(&mut self.bake);
        self.patch = Patch::of(f);
        self.far = Patch::far(f);
        self.swell = Swell::of(&c.water_params);
        self.time = f.lod[1];
        let (patch, far) = (self.patch, self.far);
        let stretch = |p: Vec2| {
            if patch.reaches(p, 0.15) {
                wave_sources::STRETCH_RADII
            } else if far.reaches(p, 0.1) {
                wave_sources::FAR_STRETCH_RADII
            } else {
                0.0
            }
        };
        let still = Feed::default();
        let level = c.ground.water_level.unwrap_or(0.0);
        let dt = (1.0 / crate::TICKS_PER_SECOND) as f32;
        (self.live).update(feed.unwrap_or(&still), hulls, level, stretch, (self.time, f.alpha, dt));
        let whole = f.flags & FRAME_STATE_FRESH != 0;
        let live = &mut self.live;
        let at = |slot: usize, words: usize| 4 * (slot * words) as u64;
        live.points.upload(whole, |k, w| {
            up.write(self.points, at(k, wave_sources::POINT_WORDS), slice_bytes(w))
        });
        live.rings.upload(whole, |k, w| {
            up.write(self.rings, at(k, wave_sources::RING_WORDS), slice_bytes(w))
        });
        live.segments.upload(whole, |k, w| {
            up.write(self.segments, at(k, wave_sources::SEGMENT_WORDS), slice_bytes(w))
        });
        if (whole || live.heads_new) && !live.heads.is_empty() {
            let first = at(wave_sources::MAX_SEGMENTS, wave_sources::SEGMENT_WORDS);
            up.write(self.segments, first, slice_bytes(&live.heads));
        }
        let g = &c.ground;
        let tp = terrain.push_block();
        let mut push = Push::default();
        push.sampler(1, tp.samplers[0][1]).sampler(2, tp.samplers[0][2]);
        push.image(7, ix.sampled(self.images.still));
        push.image(8, ix.sampled(self.ground.heights));
        self.patch.push(&mut push);
        for (at, value) in [
            (2, self.swell.wind[0]),
            (3, self.swell.wind[1]),
            (4, self.swell.scale),
            (5, self.swell.strength),
            (6, f.time),
            (9, g.height_scale),
            (10, g.height_offset),
            (11, g.cell_size),
            (12, 1.0 / (g.cells.0 + 1) as f32),
            (13, 1.0 / (g.cells.1 + 1) as f32),
            (14, g.water_level.unwrap_or(0.0)),
        ] {
            push.image(at, value.to_bits());
        }
        self.push = push;
        let mesh = [
            ix.uniform(terrain.frame),
            ix.storage_buffer(self.tree),
            ix.storage_buffer(self.bits),
            ix.storage_buffer(self.snap),
        ];
        up.write_pod(self.mesh_table, 0, &mesh);
        let shore = [
            ix.storage_image(self.images.shore),
            ix.storage_image(self.seeds[0]),
            ix.storage_image(self.seeds[1]),
            ix.storage_buffer(self.shore_params),
        ];
        up.write_pod(self.shore_table, 0, &shore);
        up.write_pod(self.shore_params, 0, &[self.norm_level, self.cell, 1.0, 0.6]);
        let _ = sun_direction;
    }

    /// The wave sources over `patch` into the raw waves, or (`churning`) into the churn.
    /// Push words: x where in the buffer the first is, y the buffer, z the
    /// water clock, w the slots that wrap round (0: none do).
    fn record_sources(&self, r: &mut Recorder<'_>, patch: Patch, churning: bool) {
        let time = self.time.to_bits();
        let mut draw =
            |pipeline: PipelineId, buffer: BufferId, vertices: u32, [first, count]: [u32; 2], wrap: usize| {
                if count == 0 {
                    return;
                }
                let mut push = self.push;
                push.words = [first, r.storage_buffer(buffer), time, wrap as u32];
                patch.push(&mut push);
                push.words2[3] = u32::from(churning);
                r.bind(pipeline);
                r.push(&push);
                r.draw(vertices, count);
            };
        let live = &self.live;
        let heads = [wave_sources::MAX_SEGMENTS as u32, live.heads.len() as u32];
        let (point, wake) = match churning {
            true => (self.churn, self.silt),
            false => (self.splat, self.wake),
        };
        draw(point, self.points, 6, live.points.drawn(), wave_sources::MAX_POINTS);
        draw(
            wake,
            self.segments,
            WAKE_VERTICES,
            live.segments.drawn(),
            wave_sources::MAX_SEGMENTS,
        );
        draw(wake, self.segments, WAKE_VERTICES, heads, 0);
        if !churning {
            draw(
                self.ring,
                self.rings,
                RING_VERTICES,
                live.rings.drawn(),
                wave_sources::MAX_RINGS,
            );
        }
    }

    /// The units', casters', mirror's and volume's view of the waves: the
    /// patch in the push words and the wave image in slot `at`.
    pub fn ride(&self, push: &mut Push, at: usize, ix: &Indices<'_>) {
        self.patch.push(push);
        push.image(at, ix.sampled(self.images.waves));
    }

    /// The surface's push: the terrain's, with the waves' data in the slots
    /// `water.frag` reads under `WATER_MESH`.
    pub fn surface_push(&self, base: Push, ix: &Indices<'_>) -> Push {
        let mut push = base;
        self.patch.push(&mut push);
        let w = &self.images;
        push.image(14, ix.sampled(w.waves))
            .image(2, ix.sampled(w.shore))
            .image(3, ix.sampled(w.churn))
            .image(4, ix.sampled(w.ripples))
            .image(5, ix.sampled(w.still))
            .image(9, ix.sampled(w.foam))
            .image(15, ix.storage_buffer(w.leaves));
        push.words = self.swell.words();
        push
    }

    fn record_shore(&self, r: &mut Recorder<'_>) {
        if !self.bake_now {
            return;
        }
        let (w, h) = self.shore_size;
        let table = r.uniform(self.shore_table);
        let heights = r.sampled(self.ground.heights);
        let sampler = self.samplers.index(&r.indices(), 1);
        let dispatch = |r: &mut Recorder<'_>, mode: u32, step: u32, source: u32| {
            let mut push = Push {
                words: [mode, step, w, h],
                ..Push::default()
            };
            push.words2[2] = source;
            push.table(table);
            push.image(0, heights).sampler(0, sampler);
            r.push(&push);
            r.dispatch(w.div_ceil(SHORE_GROUP), h.div_ceil(SHORE_GROUP), 1);
            r.barrier(Barrier::compute());
        };
        r.bind(self.shore);
        dispatch(r, 0, 1, 1);
        let mut step = (w.max(h).next_power_of_two() / 2).max(1);
        let mut source = 0u32;
        loop {
            let target = 1 - source;
            dispatch(r, 1, step, source + 1);
            source = target;
            if step == 1 {
                break;
            }
            step /= 2;
        }
        for _ in 0..2 {
            let target = 1 - source;
            dispatch(r, 1, 1, source + 1);
            source = target;
        }
        dispatch(r, 2, 1, source + 1);
    }

    fn record_mesh(&self, r: &mut Recorder<'_>, t: &Terrain) {
        let mut push = t.push_block();
        push.table(r.uniform(self.mesh_table));
        self.patch.push(&mut push);
        push.image(13, r.storage_buffer(self.images.indirect))
            .image(14, r.sampled(self.images.waves))
            .image(15, r.storage_buffer(self.images.leaves));
        let full = Barrier {
            src_stages: 0x10000,
            src_access: 0x8000 | 0x10000,
            dst_stages: 0x10000,
            dst_access: 0x8000 | 0x10000,
        };
        let dispatch = |r: &mut Recorder<'_>, pipeline: PipelineId, words: [u32; 4], groups: u32| {
            let mut block = push;
            block.words = words;
            r.push(&block);
            r.bind(pipeline);
            if groups > 0 {
                r.dispatch(groups, 1, 1);
            } else {
                r.dispatch_indirect(self.images.indirect, 0);
            }
            r.barrier(full);
        };
        r.barrier(full);
        // Only the last update emits leaves. Each reduction sizes the next update.
        dispatch(r, self.prepare, [0, 1, 0, 0], 1);
        for (mode, draw) in [(0, 0), (0, 0), (1, 0), (2, 1)] {
            dispatch(r, self.update, [mode, draw, 0, 0], 0);
            if mode != 2 {
                crate::terrain::reduce_tree(MESH_TREE_DEPTH, |level, groups| {
                    dispatch(r, self.reduce, [1, 0, level, 0], groups);
                });
            }
        }
        dispatch(r, self.prepare, [1, 0, 0, 0], 1);
    }
}
