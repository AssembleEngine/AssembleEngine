//! The visibility mode's shading order (`prepass=2`). After the depth
//! prepass, the visibility buffer's pixels are grouped by kind in one
//! pass (`visibility_classify.comp`). A workgroup takes a 32x32 block in
//! Morton order, counts its kinds and takes the block's run in each with one
//! atomic add on the kind's count. The terrain's runs grow from the list's
//! start and the models' back from its end, so no pass counts them first;
//! `visibility_spans.comp` then writes the kinds' dispatches. A kind's pixels then lie block by block (the blocks in no fixed order:
//! every pixel is shaded once whatever its place), Morton order within.
//! Each kind is shaded by a compute dispatch over its run (the terrain's,
//! the models'), writing the scene and the glow. Sky pixels share the
//! terrain dispatch, so every pixel gets a value without clearing either image.
//!
//! MSAA (`msaa=N`, [`Multisampled`]): the depth prepass draws into a
//! multisampled depth and visibility buffer, and a fullscreen pass copies
//! their sample 0 into the single-sampled pair every later pass reads (the
//! sun mask, the water, the particles, the post). The classify pass lists
//! each pixel's distinct surfaces (a sample per surface, not per pixel:
//! a pixel inside one triangle is shaded once), each shaded at its sample's
//! position; sample 0's result goes to the scene and the glow, another's
//! to a buffer of N - 1 samples a pixel, and the resolve pass averages the
//! samples in after every kind's shading, over the edges the classify pass
//! listed (the pixels whose samples are not all one surface). Only the opaque surfaces are
//! antialiased: the water, the overlay and the particles draw single-sampled
//! over the copied depth.

use ae_render_sdk::abi::table::vk as tvk;
use ae_render_sdk::scene::*;
use ae_render_sdk::{spirv, vk};

/// The kinds (`visibility.glsl`'s `visKind`); 0, the sky, runs with terrain.
pub const KIND_TERRAIN: u64 = 1;
pub const KIND_MODEL: u64 = 2;
/// The kinds, the sky's included.
const KINDS: u64 = 3;
/// A kind's words in the spans (count, first, 0, 0) and in the
/// dispatches (x, 1, 1, 0).
const KIND_BYTES: u64 = 16;

/// What a kind's shading reads and writes.
#[derive(Clone, Copy)]
pub struct Shading {
    pub pixels: BufferId,
    pub spans: BufferId,
    pub dispatch: BufferId,
    pub scene: ImageId,
    pub glow: ImageId,
    /// MSAA: the multisampled buffer, the other samples' results and the edges.
    ms: Option<(ImageId, BufferId, BufferId)>,
}

/// The depth prepass's multisampled targets (MSAA) and the pass that copies
/// their sample 0 into the single-sampled pair.
#[derive(Clone, Copy)]
pub struct Multisampled {
    pub samples: u32,
    pub depth: ImageId,
    pub visibility: ImageId,
}

impl Multisampled {
    /// The multisampled depth and buffer, `samples` a pixel.
    pub fn declare<M>(
        g: &mut Graph<M>,
        samples: u32,
        depth_format: u32,
        visibility_format: u32,
        (w, h): (u32, u32),
    ) -> Self {
        let spec = |s: ImageSpec| ImageSpec { samples, ..s };
        let depth = g.image(
            "depth.ms",
            spec(ImageSpec::depth_2d(
                depth_format,
                w,
                h,
                vk::USAGE_DEPTH_STENCIL_ATTACHMENT | vk::USAGE_SAMPLED,
            )),
            Class::Transient,
        );
        // No storage: a multisampled storage image needs a device feature;
        // the classify pass and the shading fetch its samples.
        let visibility = g.image(
            "visibility.ms",
            spec(ImageSpec::color_2d(
                visibility_format,
                w,
                h,
                vk::USAGE_COLOR_ATTACHMENT | vk::USAGE_SAMPLED,
            )),
            Class::Transient,
        );
        Self {
            samples,
            depth,
            visibility,
        }
    }

    /// Sample 0 of the depth and the buffer into `depth` and `visibility`,
    /// after the depth prepass.
    pub fn declare_copy<M: 'static>(&self, g: &mut Graph<M>, depth: ImageId, visibility: ImageId) {
        let pipeline = g.pipeline(&Pipeline::Graphics {
            name: "visibility msaa copy",
            vertex: spirv!("fullscreen.vert"),
            fragment: spirv!("visibility_msaa_copy.frag"),
            topology: tvk::TOPOLOGY_TRIANGLE_LIST,
            polygon: tvk::POLYGON_FILL,
            cull: tvk::CULL_NONE,
            depth: Some(DepthTarget {
                compare: tvk::COMPARE_ALWAYS,
                ..crate::settings::depth_target()
            }),
            colors: crate::terrain::prepass_targets(),
            flags: 0,
            extra: Extra::default(),
        });
        let (ms_depth, ms_visibility) = (self.depth, self.visibility);
        let fs = ShaderStage::Fragment;
        g.add_pass(
            Pass::raster("visibility msaa copy")
                .color(visibility, LoadOp::DontCare)
                .depth(depth, LoadOp::DontCare)
                .sampled(ms_depth, fs)
                .sampled(ms_visibility, fs)
                .executes(move |_: &mut M, r| {
                    let push = Push {
                        words: [r.sampled(ms_depth), r.sampled(ms_visibility), 0, 0],
                        ..Push::default()
                    };
                    r.bind(pipeline);
                    r.push(&push);
                    r.draw(3, 1);
                }),
        );
    }
}

impl Shading {
    /// The clear and the grouping, after the depth prepass; `ms`: the
    /// multisampled buffer the prepass drew instead of `visibility`.
    pub fn declare<M: 'static>(
        g: &mut Graph<M>,
        visibility: ImageId,
        ms: Option<Multisampled>,
        scene: ImageId,
        glow: ImageId,
        (w, h): (u32, u32),
    ) -> Self {
        let storage = vk::BUFFER_STORAGE;
        let area = u64::from(w) * u64::from(h);
        let samples = ms.map_or(1, |m| u64::from(m.samples));
        if ms.is_some() {
            // x and y take 14 bits each in an entry (visibility_shade.glsl).
            assert!(w <= 1 << 14 && h <= 1 << 14, "{w}x{h}: MSAA lists pixels up to 16384");
        }
        // An entry a pixel's distinct surface: at most one a sample.
        let pixels = g.buffer(
            "visibility.pixels",
            (area * samples * 4).max(16),
            storage,
            Class::Transient,
        );
        let ms = ms.map(|m| {
            let buffer = g.buffer(
                "visibility.samples",
                (area * (samples - 1) * 16).max(16),
                storage,
                Class::Transient,
            );
            let edges = g.buffer("visibility.edges", (area * 4).max(16), storage, Class::Transient);
            (m.visibility, buffer, edges)
        });
        let spans = g.buffer(
            "visibility.spans",
            KINDS * KIND_BYTES,
            storage | vk::BUFFER_TRANSFER_DST,
            Class::Transient,
        );
        let dispatch = g.buffer(
            "visibility.dispatch",
            KINDS * KIND_BYTES,
            storage | vk::BUFFER_INDIRECT,
            Class::Transient,
        );
        let compute = |g: &mut Graph<M>, name: &'static str, code: &'static [u8], spec| {
            g.pipeline(&Pipeline::Compute {
                name,
                code,
                flags: 0,
                spec,
            })
        };
        let code: &'static [u8] = if ms.is_some() {
            spirv!("visibility_classify_ms.comp")
        } else {
            spirv!("visibility_classify.comp")
        };
        // The same sample count created the visibility image. Specialize
        // the duplicate checks so their indices can stay in registers.
        let spec = ms.map_or_else(Vec::new, |_| vec![samples as u32]);
        let scatter = compute(g, "visibility scatter", code, spec);
        let lay_out = compute(g, "visibility spans", spirv!("visibility_spans.comp"), Vec::new());
        let cs = ShaderStage::Compute;
        let rw = Role::StorageBufferReadWrite(cs);
        g.add_pass(
            Pass::transfer("visibility clear")
                .discard(spans, Role::TransferDst)
                .executes(move |_: &mut M, r| {
                    r.fill(spans, 0, WHOLE_SIZE, 0);
                }),
        );
        let blocks = (w.div_ceil(32), h.div_ceil(32));
        let read = ms.map_or(visibility, |m| m.0);
        let read_role = if ms.is_some() {
            Role::Sampled(cs)
        } else {
            Role::StorageImageRead(cs)
        };
        // The list's entries: the models' runs go back from its end.
        let room = (area * samples) as u32;
        // MSAA: the other samples' results are undefined until the shading
        // writes the ones the resolve reads.
        let scatter_pass = Pass::compute("visibility scatter")
            .access(read, read_role)
            .access(spans, rw)
            .discard(pixels, Role::StorageBufferWrite(cs));
        let scatter_pass = match ms {
            Some((_, samples, edges)) => scatter_pass
                .discard(samples, Role::StorageBufferWrite(cs))
                .discard(edges, Role::StorageBufferWrite(cs)),
            None => scatter_pass,
        };
        g.add_pass(scatter_pass.executes(move |_: &mut M, r| {
            let (image, edges) = match ms {
                Some((_, _, edges)) => (r.sampled(read), r.storage_buffer(edges)),
                None => (r.storage_image(read), 0),
            };
            let push = Push {
                words: [image, r.storage_buffer(pixels), r.storage_buffer(spans), edges],
                words2: [w, h, room, 0],
                ..Push::default()
            };
            r.bind(scatter);
            r.push(&push);
            r.dispatch(blocks.0, blocks.1, 1);
        }));
        g.add_pass(
            Pass::compute("visibility spans")
                .access(spans, rw)
                .discard(dispatch, Role::StorageBufferWrite(cs))
                .executes(move |_: &mut M, r| {
                    let push = Push {
                        words: [r.storage_buffer(spans), r.storage_buffer(dispatch), 0, 0],
                        words2: [w, h, room, 0],
                        ..Push::default()
                    };
                    r.bind(lay_out);
                    r.push(&push);
                    r.dispatch(1, 1, 1);
                }),
        );
        Self {
            pixels,
            spans,
            dispatch,
            scene,
            glow,
            ms,
        }
    }

    /// MSAA: the edges' samples averaged into the scene and the glow, after every
    /// kind's shading (`visibility_msaa_resolve.comp`).
    pub fn declare_resolve<M: 'static>(&self, g: &mut Graph<M>, (w, h): (u32, u32)) {
        let Some((visibility, samples, edges)) = self.ms else {
            return;
        };
        let pipeline = g.pipeline(&Pipeline::Compute {
            name: "visibility msaa resolve",
            code: spirv!("visibility_msaa_resolve.comp"),
            flags: 0,
            spec: Vec::new(),
        });
        let cs = ShaderStage::Compute;
        let (scene, glow, spans, dispatch) = (self.scene, self.glow, self.spans, self.dispatch);
        g.add_pass(
            Pass::compute("visibility msaa resolve")
                .sampled(visibility, cs)
                .read(samples, cs)
                .read(edges, cs)
                .read(spans, cs)
                .indirect(dispatch)
                .access(scene, Role::StorageImageReadWrite(cs))
                .access(glow, Role::StorageImageReadWrite(cs))
                .executes(move |_: &mut M, r| {
                    let push = Push {
                        words: [
                            r.sampled(visibility),
                            r.storage_buffer(samples),
                            r.storage_image(scene),
                            r.storage_image(glow),
                        ],
                        words2: [w, h, r.storage_buffer(edges), r.storage_buffer(spans)],
                        ..Push::default()
                    };
                    r.bind(pipeline);
                    r.push(&push);
                    r.dispatch_indirect(dispatch, 0);
                }),
        );
    }

    /// MSAA: the other samples' results' storage buffer index (0 without).
    pub fn samples_index(&self, r: &Recorder<'_>) -> u32 {
        self.ms.map_or(0, |(_, b, _)| r.storage_buffer(b))
    }

    /// A kind's shading pass's reads and writes (the scene and the glow
    /// keep what the other kinds wrote).
    pub fn reads<M>(&self, pass: Pass<M>, kind: u64) -> Pass<M> {
        let cs = ShaderStage::Compute;
        let pass = pass.read(self.pixels, cs).read(self.spans, cs).indirect(self.dispatch);
        // Sample zero is always listed, including for sky. The first
        // dispatch starts both images, the second fills the model pixels.
        let pass = if kind == KIND_TERRAIN {
            pass.discard(self.scene, Role::StorageImageWrite(cs))
                .discard(self.glow, Role::StorageImageWrite(cs))
        } else {
            pass.access(self.scene, Role::StorageImageReadWrite(cs))
                .access(self.glow, Role::StorageImageReadWrite(cs))
        };
        match self.ms {
            Some((_, samples, _)) => pass.access(samples, Role::StorageBufferReadWrite(cs)),
            None => pass,
        }
    }

    /// The pixel list's, the spans', the scene's and the glow's indices.
    pub fn indices(&self, r: &Recorder<'_>) -> [u32; 4] {
        [
            r.storage_buffer(self.pixels),
            r.storage_buffer(self.spans),
            r.storage_image(self.scene),
            r.storage_image(self.glow),
        ]
    }

    /// Shades kind `kind`'s run (bound and pushed already).
    pub fn dispatch(&self, r: &mut Recorder<'_>, kind: u64) {
        r.dispatch_indirect(self.dispatch, kind * KIND_BYTES);
    }
}
