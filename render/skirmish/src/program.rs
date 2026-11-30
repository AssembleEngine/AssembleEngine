//! A fullscreen program in `program.glsl`'s form (the bloom's passes and
//! the tonemap, as master's `fullscreen::BindlessProgram`): one fragment
//! shader over a fullscreen triangle, its std140 block and its handle table
//! (the sampled images, in order) in `Upload` uniform buffers, and a push
//! of `[block, sampler, table, 0]`.

use ae_render_sdk::scene::*;
use ae_render_sdk::{spirv, vk};

/// `bindless.glsl`'s `AE_HANDLES`: the table's words.
pub const TABLE_WORDS: usize = 64;

#[derive(Clone, Copy)]
pub struct Program {
    pub pipeline: PipelineId,
    pub uniforms: BufferId,
    pub table: BufferId,
}

impl Program {
    pub fn declare<M>(g: &mut Graph<M>, name: &str, fragment: &'static [u8], format: u32, uniform_bytes: u64) -> Self {
        let pipeline = g.pipeline(&Pipeline::Graphics {
            name,
            vertex: spirv!("fullscreen.vert"),
            fragment,
            topology: ae_render_sdk::abi::table::vk::TOPOLOGY_TRIANGLE_LIST,
            polygon: 0,
            cull: 0,
            depth: None,
            colors: vec![ColorTarget::new(format, Blend::Straight)],
            flags: 0,
            extra: Extra::default(),
        });
        let uniforms = g.buffer(
            &format!("{name}.uniforms"),
            uniform_bytes.max(16),
            vk::BUFFER_UNIFORM,
            Class::Upload,
        );
        let table = g.buffer(
            &format!("{name}.handles"),
            4 * TABLE_WORDS as u64,
            vk::BUFFER_UNIFORM,
            Class::Upload,
        );
        Self {
            pipeline,
            uniforms,
            table,
        }
    }

    /// The pass's reads of the program's own blocks.
    pub fn reads<M>(&self, pass: Pass<M>) -> Pass<M> {
        pass.uniform(self.uniforms, ShaderStage::Fragment)
            .uniform(self.table, ShaderStage::Fragment)
    }

    /// This frame's block and the images' indices.
    pub fn write(&self, uploads: &mut Uploads, uniforms: &[u8], images: &[u32]) {
        if !uniforms.is_empty() {
            uploads.write(self.uniforms, 0, uniforms);
        }
        uploads.write_pod(self.table, 0, images);
    }

    pub fn record(&self, r: &mut Recorder<'_>, sampler: u32) {
        r.bind(self.pipeline);
        let words = [r.uniform(self.uniforms), sampler, r.uniform(self.table), 0];
        r.push_words(0, &words);
        r.draw(3, 1);
    }
}

/// Plain-old-data as bytes.
pub fn bytes_of<T: Copy>(value: &T) -> &[u8] {
    // Safety: plain-old-data (integers and floats) only.
    unsafe { core::slice::from_raw_parts((value as *const T).cast::<u8>(), size_of::<T>()) }
}

pub fn slice_bytes<T: Copy>(values: &[T]) -> &[u8] {
    // Safety: plain-old-data (integers and floats) only.
    unsafe { core::slice::from_raw_parts(values.as_ptr().cast::<u8>(), size_of_val(values)) }
}
