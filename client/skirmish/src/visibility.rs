//! The visibility mode's shading order (`prepass=2`). After the depth
//! prepass, the visibility buffer's pixels are grouped by kind: one pass of
//! a counting sort over the kind (the radix sorter's histogram and scatter
//! with three bins, `visibility_classify.comp`). A workgroup takes a
//! 32x32 block in Morton order and counts its kinds in shared memory; the
//! count pass adds them to each kind's total, `visibility_spans.comp` lays
//! the kinds' runs out and their dispatches, and the scatter pass takes the
//! block's run in each kind with one atomic add on the kind's cursor. A
//! kind's pixels then lie block by block (the blocks in no fixed order:
//! every pixel is shaded once whatever its place), Morton order within.
//! Each kind is shaded by a compute dispatch over its run (the terrain's,
//! the models'), writing the scene and the glow, which are
//! cleared first: the sky keeps the clear colour.

use ae_render_sdk::scene::*;
use ae_render_sdk::{spirv, vk};

/// The kinds (`visibility.glsl`'s `visKind`); 0, the sky, is not shaded.
pub const KIND_TERRAIN: u64 = 1;
pub const KIND_MODEL: u64 = 2;
/// The kinds, the sky's included.
const KINDS: u64 = 3;
/// A kind's words in the spans (count, first, cursor, 0) and in the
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
}

impl Shading {
    /// The clear and the grouping, after the depth prepass.
    pub fn declare<M: 'static>(
        g: &mut Graph<M>,
        visibility: ImageId,
        scene: ImageId,
        glow: ImageId,
        clear: [f32; 4],
        (w, h): (u32, u32),
    ) -> Self {
        let storage = vk::BUFFER_STORAGE;
        let pixels = g.buffer(
            "visibility.pixels",
            (u64::from(w) * u64::from(h) * 4).max(16),
            storage,
            Class::Transient,
        );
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
        let compute = |g: &mut Graph<M>, name: &'static str, code: &'static [u8]| {
            g.pipeline(&Pipeline::Compute {
                name,
                code,
                flags: 0,
                spec: Vec::new(),
            })
        };
        let count = compute(g, "visibility count", spirv!("visibility_count.comp"));
        let scatter = compute(g, "visibility scatter", spirv!("visibility_classify.comp"));
        let lay_out = compute(g, "visibility spans", spirv!("visibility_spans.comp"));
        let cs = ShaderStage::Compute;
        let rw = Role::StorageBufferReadWrite(cs);
        g.add_pass(
            Pass::transfer("visibility clear")
                .discard(scene, Role::TransferDst)
                .discard(glow, Role::TransferDst)
                .discard(spans, Role::TransferDst)
                .executes(move |_: &mut M, r| {
                    r.clear_image(scene, clear);
                    r.clear_image(glow, [0.0, 0.0, 0.0, 1.0]);
                    r.fill(spans, 0, WHOLE_SIZE, 0);
                }),
        );
        let blocks = (w.div_ceil(32), h.div_ceil(32));
        let classify = move |r: &mut Recorder<'_>, pipeline: PipelineId| {
            let push = Push {
                words: [
                    r.storage_image(visibility),
                    r.storage_buffer(pixels),
                    r.storage_buffer(spans),
                    0,
                ],
                words2: [w, h, 0, 0],
                ..Push::default()
            };
            r.bind(pipeline);
            r.push(&push);
            r.dispatch(blocks.0, blocks.1, 1);
        };
        g.add_pass(
            Pass::compute("visibility count")
                .access(visibility, Role::StorageImageRead(cs))
                .access(spans, rw)
                .executes(move |_: &mut M, r| classify(r, count)),
        );
        g.add_pass(
            Pass::compute("visibility spans")
                .access(spans, rw)
                .discard(dispatch, Role::StorageBufferWrite(cs))
                .executes(move |_: &mut M, r| {
                    let push = Push {
                        words: [r.storage_buffer(spans), r.storage_buffer(dispatch), 0, 0],
                        ..Push::default()
                    };
                    r.bind(lay_out);
                    r.push(&push);
                    r.dispatch(1, 1, 1);
                }),
        );
        g.add_pass(
            Pass::compute("visibility scatter")
                .access(visibility, Role::StorageImageRead(cs))
                .access(spans, rw)
                .discard(pixels, Role::StorageBufferWrite(cs))
                .executes(move |_: &mut M, r| classify(r, scatter)),
        );
        Self {
            pixels,
            spans,
            dispatch,
            scene,
            glow,
        }
    }

    /// A kind's shading pass's reads and writes (the scene and the glow
    /// keep what the other kinds wrote).
    pub fn reads<M>(&self, pass: Pass<M>) -> Pass<M> {
        let cs = ShaderStage::Compute;
        pass.read(self.pixels, cs)
            .read(self.spans, cs)
            .indirect(self.dispatch)
            .access(self.scene, Role::StorageImageReadWrite(cs))
            .access(self.glow, Role::StorageImageReadWrite(cs))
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
