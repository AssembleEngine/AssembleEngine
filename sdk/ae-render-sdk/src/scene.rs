//! A game's scene renderer (render contract version 6).
//!
//! The module declares its frame as function calls over a [`Graph`]: each
//! feature adds its resources and passes and hands back the ids the next
//! one needs. A pass names every resource it touches with a role, and its
//! callback ([`Pass::executes`]) records the pass's commands each frame.
//!
//! ```ignore
//! fn add_terrain(g: &mut Graph<Scene>, scene: ImageId, depth: ImageId) -> Terrain {
//!     let leaves = g.buffer("terrain.leaves", 1 << 20, vk::BUFFER_STORAGE, Class::State);
//!     g.add_pass(Pass::compute("terrain lod").write(leaves, ShaderStage::Compute).executes(|s, r| s.terrain.lod(r)));
//!     g.add_pass(Pass::raster("terrain").color_clear(scene, [0.0; 4]).depth_clear(depth, 0.0)
//!         .read(leaves, ShaderStage::Vertex).executes(|s, r| s.terrain.draw(r)));
//!     Terrain { leaves }
//! }
//! ```
//!
//! The graph ends by writing [`DISPLAY_NAME`] ([`display_spec`]): linear
//! light in units of paper white, in the working space. The engine appends
//! the UI, the output's encoding and the present or readback.
//!
//! Each frame the SDK calls [`SceneModule::update`] (the CPU side: write
//! uploads, decide what runs), then every pass's callback in declaration
//! order. A callback that records nothing leaves its pass out of the frame.
//! The host checks each command against the pass's declared accesses.
//!
//! Shaders use the engine's bindless form (`bindless.glsl`, shipped beside
//! this crate in `sdk/ae-render-sdk/shaders`): the global set and a 128-byte
//! push block ([`Push`]). A callback reads the global index of each of its
//! resources from the [`Recorder`] and pushes them with its own words.

use std::collections::BTreeMap;

use crate::abi;
pub use crate::abi::commands::{Barrier, Command, CommandWriter, WHOLE_SIZE};
pub use crate::abi::module::{
    CONTRACT_VERSION, DISPLAY_FORMAT, DISPLAY_NAME, DeclareInput, FRAME_DEBUG_SHIFT, FRAME_GROUND_CHANGED,
    FRAME_SIM_CLOCK, FRAME_STATE_FRESH, FrameData, Gamut, OutputEncoding, WorkingSpace, display_spec,
};
pub use crate::abi::table::{
    ASSET_OPTIONAL, ASSET_SRGB, Asset, AssetKind, Blend, ColorTarget, DepthTarget, Extra, IndexTable, NO_INDEX,
    PIPELINE_DEPTH_CLAMP, PIPELINE_DYNAMIC_FRONT_FACE, PIPELINE_SUBGROUP_32, Pipeline, Sampler, TableBuilder,
    VertexAttribute, VertexBinding,
};
pub use crate::abi::{Class, GraphBuilder, ImageSpec, LoadOp, PassKind, Role, ShaderStage};
use abi::table::{ASSET_INDEX_WORDS, RESOURCE_INDEX_WORDS};

/// An image of the graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageId(pub u32);
/// A buffer of the graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferId(pub u32);
/// A pipeline of the module table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PipelineId(pub u32);
/// A sampler of the module table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SamplerId(pub u32);
/// A content asset the engine loads for the module.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AssetId(pub u32);

/// Either kind of resource, for the roles that take both.
pub trait Resource: Copy {
    fn index(self) -> u32;
}

impl Resource for ImageId {
    fn index(self) -> u32 {
        self.0
    }
}

impl Resource for BufferId {
    fn index(self) -> u32 {
        self.0
    }
}

/// The 128-byte push block `bindless.glsl` declares: eight of the pass's
/// own words, 16 sampled-image indices and 8 sampler indices.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Push {
    pub words: [u32; 4],
    pub words2: [u32; 4],
    pub images: [[u32; 4]; 4],
    pub samplers: [[u32; 4]; 2],
}

const _: () = assert!(size_of::<Push>() == 128);

impl Push {
    pub fn image(&mut self, at: usize, index: u32) -> &mut Self {
        self.images[at / 4][at % 4] = index;
        self
    }

    pub fn sampler(&mut self, at: usize, index: u32) -> &mut Self {
        self.samplers[at / 4][at % 4] = index;
        self
    }

    /// Word `at` of the eight own words (`words`, then `words2`).
    pub fn word(&mut self, at: usize, value: u32) -> &mut Self {
        if at < 4 {
            self.words[at] = value;
        } else {
            self.words2[at - 4] = value;
        }
        self
    }

    /// The pass's handle table (`AE_TABLE`, own word 7).
    pub fn table(&mut self, index: u32) -> &mut Self {
        self.words2[3] = index;
        self
    }

    pub fn as_words(&self) -> &[u32; 32] {
        // Safety: repr(C), 32 u32s.
        unsafe { &*(self as *const Self as *const [u32; 32]) }
    }
}

/// The client's render options, from `key=value` lines. Read once: a module
/// looks hundreds of keys up (several a unit class), and a game with many
/// models has long settings.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Settings(BTreeMap<String, String>);

impl Settings {
    /// The first line of a key counts; a line with no `=` is skipped.
    pub fn parse(text: &str) -> Self {
        let mut map = BTreeMap::new();
        for (k, v) in text.lines().filter_map(|line| line.split_once('=')) {
            let k = k.trim();
            if !map.contains_key(k) {
                map.insert(k.to_string(), v.trim().to_string());
            }
        }
        Self(map)
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.0.get(key).map(String::as_str)
    }
}

/// What a declaration is for: the target, the scene's flags and the output's
/// display spec, and the client's render settings.
#[derive(Clone, Debug, PartialEq)]
pub struct Env {
    pub width: u32,
    pub height: u32,
    pub flags: u32,
    pub encoding: OutputEncoding,
    pub paper_white: f32,
    pub peak: f32,
    pub working_space: WorkingSpace,
    pub output_gamut: Gamut,
    pub settings: Settings,
    /// Frames in flight: each has its own `Upload` buffers, so a change
    /// kept in one is written this many frames running.
    pub frames: u32,
}

impl Env {
    pub fn has(&self, flag: u32) -> bool {
        self.flags & flag != 0
    }

    /// The value of `key` in the settings, if set.
    pub fn setting(&self, key: &str) -> Option<&str> {
        self.settings.get(key)
    }

    /// The value of a declared setting ([`crate::settings!`]): the player's
    /// choice in this match, else what the match began with.
    pub fn get<D: crate::settings::Declared>(&self, declared: &D) -> D::Value {
        self.given(declared).unwrap_or_else(|| declared.read(None))
    }

    /// The same, where anyone gave it a value.
    pub fn given<D: crate::settings::Declared>(&self, declared: &D) -> Option<D::Value> {
        match crate::settings::chosen(declared.key()) {
            Some(value) => Some(declared.read(Some(&value))),
            None => self.setting(declared.key()).map(|value| declared.read(Some(value))),
        }
    }

    /// One that is not declared: what the engine gives, or a developer's
    /// `--set`.
    pub fn setting_or<T: core::str::FromStr>(&self, key: &str, default: T) -> T {
        self.setting(key).and_then(|v| v.parse().ok()).unwrap_or(default)
    }

    /// How far the peak is above paper white.
    pub fn headroom(&self) -> f32 {
        if self.paper_white > 0.0 {
            self.peak / self.paper_white
        } else {
            1.0
        }
    }
}

type Exec<M> = Box<dyn FnMut(&mut M, &mut Recorder<'_>)>;

/// A pass as the module declares it.
pub struct Pass<M> {
    name: String,
    kind: PassKind,
    intents: Vec<(u32, Role, bool)>,
    clears: Vec<(u32, [f32; 4])>,
    exec: Option<Exec<M>>,
}

impl<M> Pass<M> {
    fn new(name: &str, kind: PassKind) -> Self {
        Self {
            name: name.into(),
            kind,
            intents: Vec::new(),
            clears: Vec::new(),
            exec: None,
        }
    }

    /// A graphics pass: its colour and depth attachments are its render area.
    pub fn raster(name: &str) -> Self {
        Self::new(name, PassKind::Graphics)
    }

    pub fn compute(name: &str) -> Self {
        Self::new(name, PassKind::Compute)
    }

    /// Fills, copies and image clears only.
    pub fn transfer(name: &str) -> Self {
        Self::new(name, PassKind::Transfer)
    }

    /// Any access, keeping the contents unless the role replaces them.
    pub fn access(mut self, r: impl Resource, role: Role) -> Self {
        self.intents.push((r.index(), role, role.implies_discard()));
        self
    }

    /// Any access whose previous contents are not needed.
    pub fn discard(mut self, r: impl Resource, role: Role) -> Self {
        self.intents.push((r.index(), role, true));
        self
    }

    pub fn color(self, image: ImageId, load: LoadOp) -> Self {
        self.access(image, Role::ColorAttachment(load))
    }

    pub fn color_clear(mut self, image: ImageId, value: [f32; 4]) -> Self {
        self.clears.push((image.0, value));
        self.color(image, LoadOp::Clear)
    }

    pub fn depth(self, image: ImageId, load: LoadOp) -> Self {
        self.access(image, Role::DepthAttachment(load))
    }

    /// Clear depth (reverse-Z clears to 0) and stencil 0.
    pub fn depth_clear(mut self, image: ImageId, depth: f32) -> Self {
        self.clears.push((image.0, [depth, 0.0, 0.0, 0.0]));
        self.depth(image, LoadOp::Clear)
    }

    pub fn depth_read(self, image: ImageId) -> Self {
        self.access(image, Role::DepthRead)
    }

    pub fn sampled(self, image: ImageId, stage: ShaderStage) -> Self {
        self.access(image, Role::Sampled(stage))
    }

    pub fn image_read(self, image: ImageId, stage: ShaderStage) -> Self {
        self.access(image, Role::StorageImageRead(stage))
    }

    pub fn image_write(self, image: ImageId, stage: ShaderStage) -> Self {
        self.access(image, Role::StorageImageWrite(stage))
    }

    pub fn image_read_write(self, image: ImageId, stage: ShaderStage) -> Self {
        self.access(image, Role::StorageImageReadWrite(stage))
    }

    pub fn read(self, buffer: BufferId, stage: ShaderStage) -> Self {
        self.access(buffer, Role::StorageBufferRead(stage))
    }

    pub fn write(self, buffer: BufferId, stage: ShaderStage) -> Self {
        self.access(buffer, Role::StorageBufferWrite(stage))
    }

    pub fn read_write(self, buffer: BufferId, stage: ShaderStage) -> Self {
        self.access(buffer, Role::StorageBufferReadWrite(stage))
    }

    pub fn uniform(self, buffer: BufferId, stage: ShaderStage) -> Self {
        self.access(buffer, Role::UniformBuffer(stage))
    }

    pub fn indirect(self, buffer: BufferId) -> Self {
        self.access(buffer, Role::IndirectBuffer)
    }

    pub fn index(self, buffer: BufferId) -> Self {
        self.access(buffer, Role::IndexBuffer)
    }

    pub fn vertex(self, buffer: BufferId) -> Self {
        self.access(buffer, Role::VertexBuffer)
    }

    pub fn transfer_src(self, r: impl Resource) -> Self {
        self.access(r, Role::TransferSrc)
    }

    pub fn transfer_dst(self, r: impl Resource) -> Self {
        self.access(r, Role::TransferDst)
    }

    /// The pass's commands, recorded each frame.
    pub fn executes(mut self, f: impl FnMut(&mut M, &mut Recorder<'_>) + 'static) -> Self {
        self.exec = Some(Box::new(f));
        self
    }
}

/// The frame graph and module table a declaration builds.
pub struct Graph<M> {
    builder: GraphBuilder,
    table: TableBuilder,
    names: Vec<String>,
    resource_count: u32,
    /// Per resource: where its storage handles per mip start in the index
    /// table's mip part ([`NO_INDEX`]: it has none), and their count.
    mip_starts: Vec<u32>,
    mip_words: usize,
    passes: Vec<Exec<M>>,
    pass_names: Vec<String>,
}

impl<M> Default for Graph<M> {
    fn default() -> Self {
        Self {
            builder: GraphBuilder::new(),
            table: TableBuilder::new(),
            names: Vec::new(),
            resource_count: 0,
            mip_starts: Vec::new(),
            mip_words: 0,
            passes: Vec::new(),
            pass_names: Vec::new(),
        }
    }
}

impl<M> Graph<M> {
    fn named(&mut self, name: &str) {
        assert!(
            !self.names.iter().any(|n| n == name),
            "resource `{name}` declared twice"
        );
        self.names.push(name.into());
        self.resource_count += 1;
    }

    /// An image. One with storage usage and more than one mip also gets a
    /// storage handle per mip ([`Indices::storage_image_mip`]), but not a
    /// [`Class::Transient`] one.
    pub fn image(&mut self, name: &str, spec: ImageSpec, class: Class) -> ImageId {
        self.named(name);
        let mips = abi::table::storage_mips(spec.usage, spec.mip_levels);
        self.mip_starts
            .push(if mips > 0 { self.mip_words as u32 } else { NO_INDEX });
        self.mip_words += mips;
        ImageId(self.builder.image(name, spec, class).0)
    }

    pub fn buffer(&mut self, name: &str, size: u64, usage: u32, class: Class) -> BufferId {
        self.named(name);
        self.mip_starts.push(NO_INDEX);
        BufferId(self.builder.buffer(name, size, usage, class).0)
    }

    /// An engine image by name (its description is the engine's).
    pub fn engine_image(&mut self, name: &str) -> ImageId {
        self.image(
            name,
            ImageSpec::color_2d(37, 1, 1, crate::vk::USAGE_SAMPLED),
            Class::Engine,
        )
    }

    /// An engine buffer by name (its description is the engine's).
    pub fn engine_buffer(&mut self, name: &str) -> BufferId {
        self.buffer(name, 4, crate::vk::BUFFER_STORAGE, Class::Engine)
    }

    pub fn pipeline(&mut self, p: &Pipeline<'_>) -> PipelineId {
        PipelineId(self.table.pipeline(p))
    }

    pub fn sampler(&mut self, s: &Sampler) -> SamplerId {
        SamplerId(self.table.sampler(s))
    }

    pub fn asset(&mut self, a: &Asset<'_>) -> AssetId {
        AssetId(self.table.asset(a))
    }

    /// A 2D texture the module made (`texels`: mip 0, tightly packed), its
    /// mips made by the engine with `filter` (`0`: the 2x2 average). Its
    /// indices are `[sampled, width, height, mips]`.
    pub fn texels(&mut self, name: &str, format: u32, width: u32, height: u32, filter: u32, texels: &[u8]) -> AssetId {
        let header = abi::table::TexelsHeader {
            format,
            width,
            height,
            filter,
        };
        let data = [header.bytes().as_slice(), texels].concat();
        self.asset(&Asset {
            kind: AssetKind::Texels,
            path: name,
            flags: 0,
            data: &data,
        })
    }

    /// Add a pass; returns its index in the graph.
    pub fn add_pass(&mut self, pass: Pass<M>) -> u32 {
        let index = self.passes.len() as u32;
        let mut w = self.builder.pass(&pass.name, pass.kind, index);
        for &(resource, role, discard) in &pass.intents {
            let r = abi::ResourceRef(resource);
            w = if discard { w.discard(r, role) } else { w.access(r, role) };
        }
        for &(resource, value) in &pass.clears {
            self.table.clear(&abi::table::Clear {
                pass: index,
                resource,
                value,
            });
        }
        self.passes.push(pass.exec.unwrap_or_else(|| Box::new(|_, _| {})));
        self.pass_names.push(pass.name);
        index
    }

    pub fn pass_name(&self, pass: u32) -> &str {
        &self.pass_names[pass as usize]
    }
}

/// The global bindless indices of a declaration's resources, samplers and
/// assets ([`NO_INDEX`] until the host has baked the graph).
#[derive(Clone, Copy)]
pub struct Indices<'a> {
    indices: &'a [u32],
    layout: IndexTable,
    /// Per resource: where its storage handles per mip start.
    mip_starts: &'a [u32],
}

impl Indices<'_> {
    fn resource_index(&self, r: u32, k: usize) -> u32 {
        self.indices
            .get(self.layout.resource(r as usize) + k)
            .copied()
            .unwrap_or(NO_INDEX)
    }

    /// The global sampled-image index of an image.
    pub fn sampled(&self, image: ImageId) -> u32 {
        self.resource_index(image.0, 0)
    }

    /// The global storage-image index of an image: a view of all its
    /// mips, which a shader writes at mip 0.
    pub fn storage_image(&self, image: ImageId) -> u32 {
        self.resource_index(image.0, 1)
    }

    /// The global storage-image index of a view of mip `mip` alone, for an
    /// image with storage usage and more than one mip ([`NO_INDEX`] for
    /// any other, or a mip past its last).
    pub fn storage_image_mip(&self, image: ImageId, mip: u32) -> u32 {
        let Some(&start) = self.mip_starts.get(image.0 as usize) else {
            return NO_INDEX;
        };
        let next = self.mip_starts[image.0 as usize + 1..]
            .iter()
            .find(|&&s| s != NO_INDEX)
            .map_or(self.layout.mips, |&s| s as usize);
        if start == NO_INDEX || start as usize + mip as usize >= next {
            return NO_INDEX;
        }
        self.indices
            .get(self.layout.mip(start as usize + mip as usize))
            .copied()
            .unwrap_or(NO_INDEX)
    }

    pub fn storage_buffer(&self, buffer: BufferId) -> u32 {
        self.resource_index(buffer.0, 2)
    }

    /// A buffer's global uniform-block index (it needs uniform usage).
    pub fn uniform(&self, buffer: BufferId) -> u32 {
        self.resource_index(buffer.0, 3)
    }

    pub fn sampler(&self, sampler: SamplerId) -> u32 {
        self.indices
            .get(self.layout.sampler(sampler.0 as usize))
            .copied()
            .unwrap_or(NO_INDEX)
    }

    /// An asset's indices ([`AssetKind`] says what they are).
    pub fn asset(&self, asset: AssetId) -> [u32; ASSET_INDEX_WORDS] {
        let at = self.layout.asset(asset.0 as usize);
        core::array::from_fn(|k| self.indices.get(at + k).copied().unwrap_or(NO_INDEX))
    }

    /// Whether the host has written the indices (after the first bake).
    pub fn ready(&self) -> bool {
        self.indices.iter().any(|&i| i != NO_INDEX) || self.indices.is_empty()
    }
}

/// Records one pass's commands; the pass opens at its first command.
pub struct Recorder<'a> {
    writer: &'a mut CommandWriter,
    ix: Indices<'a>,
    pass: u32,
    opened: bool,
    frame: &'a FrameData,
}

impl<'a> core::ops::Deref for Recorder<'a> {
    type Target = Indices<'a>;

    fn deref(&self) -> &Indices<'a> {
        &self.ix
    }
}

impl Recorder<'_> {
    pub fn frame(&self) -> &FrameData {
        self.frame
    }

    pub fn indices(&self) -> Indices<'_> {
        self.ix
    }

    fn command(&mut self, c: Command<'_>) {
        if !self.opened {
            self.writer.push(Command::Pass(self.pass));
            self.opened = true;
        }
        self.writer.push(c);
    }

    pub fn bind(&mut self, p: PipelineId) {
        self.command(Command::Pipeline(p.0));
    }

    /// Push words at a byte offset of the push block.
    pub fn push_words(&mut self, offset: u32, words: &[u32]) {
        self.command(Command::Push { offset, words });
    }

    /// Push the whole 128-byte block.
    pub fn push(&mut self, block: &Push) {
        let words = *block.as_words();
        self.push_words(0, &words);
    }

    pub fn viewport(&mut self, x: f32, y: f32, width: f32, height: f32) {
        self.command(Command::Viewport {
            x,
            y,
            width,
            height,
            min_depth: 0.0,
            max_depth: 1.0,
        });
    }

    pub fn scissor(&mut self, x: i32, y: i32, width: u32, height: u32) {
        self.command(Command::Scissor { x, y, width, height });
    }

    pub fn index_buffer(&mut self, buffer: BufferId, offset: u64, wide: bool) {
        self.command(Command::IndexBuffer {
            buffer: buffer.0,
            offset,
            wide,
        });
    }

    pub fn vertex_buffer(&mut self, binding: u32, buffer: BufferId, offset: u64) {
        self.command(Command::VertexBuffer {
            binding,
            buffer: buffer.0,
            offset,
        });
    }

    pub fn draw(&mut self, vertices: u32, instances: u32) {
        self.command(Command::Draw {
            vertices,
            instances,
            first_vertex: 0,
            first_instance: 0,
        });
    }

    pub fn draw_indexed(&mut self, indices: u32, instances: u32, first_index: u32, vertex_offset: i32) {
        self.command(Command::DrawIndexed {
            indices,
            instances,
            first_index,
            vertex_offset,
            first_instance: 0,
        });
    }

    pub fn draw_indirect(&mut self, buffer: BufferId, offset: u64, count: u32, stride: u32) {
        self.command(Command::DrawIndirect {
            buffer: buffer.0,
            offset,
            count,
            stride,
        });
    }

    pub fn draw_indexed_indirect(&mut self, buffer: BufferId, offset: u64, count: u32, stride: u32) {
        self.command(Command::DrawIndexedIndirect {
            buffer: buffer.0,
            offset,
            count,
            stride,
        });
    }

    pub fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        self.command(Command::Dispatch([x, y, z]));
    }

    pub fn dispatch_indirect(&mut self, buffer: BufferId, offset: u64) {
        self.command(Command::DispatchIndirect {
            buffer: buffer.0,
            offset,
        });
    }

    pub fn fill(&mut self, buffer: BufferId, offset: u64, size: u64, value: u32) {
        self.command(Command::FillBuffer {
            buffer: buffer.0,
            offset,
            size,
            value,
        });
    }

    pub fn copy(&mut self, src: BufferId, src_offset: u64, dst: BufferId, dst_offset: u64, size: u64) {
        self.command(Command::CopyBuffer {
            src: src.0,
            src_offset,
            dst: dst.0,
            dst_offset,
            size,
        });
    }

    pub fn barrier(&mut self, b: Barrier) {
        self.command(Command::Barrier(b));
    }

    pub fn clear_image(&mut self, image: ImageId, value: [f32; 4]) {
        self.command(Command::ClearImage { image: image.0, value });
    }

    pub fn front_face(&mut self, clockwise: bool) {
        self.command(Command::FrontFace { clockwise });
    }
}

/// The CPU side's writes this frame: into `Upload` buffers (every frame),
/// or into `State` buffers (rare: initial contents; the host waits for the
/// GPU to go idle before it writes one).
#[derive(Default)]
pub struct Uploads {
    data: Vec<(u32, u64, Vec<u8>)>,
}

impl Uploads {
    /// Copy `bytes` into the `Upload` resource at `offset` before the
    /// frame's passes record.
    pub fn write(&mut self, r: impl Resource, offset: u64, bytes: &[u8]) {
        self.data.push((r.index(), offset, bytes.to_vec()));
    }

    /// [`Self::write`] for plain-old-data values.
    pub fn write_pod<T: Copy>(&mut self, r: impl Resource, offset: u64, values: &[T]) {
        // Safety: T is Copy plain data; its bytes are read only.
        let bytes = unsafe { core::slice::from_raw_parts(values.as_ptr() as *const u8, size_of_val(values)) };
        self.write(r, offset, bytes);
    }
}

/// A game's scene renderer.
pub trait SceneModule: Sized + 'static {
    /// Build the module's state for a declaration (it may keep CPU state
    /// from `previous`, the state of the last declaration, across a resize).
    fn declare(env: &Env, graph: &mut Graph<Self>, previous: Option<Self>) -> Option<Self>;

    /// The CPU side, before the passes record: write uploads (handle tables
    /// take their indices from `ix`).
    fn update(&mut self, _frame: &FrameData, _ix: &Indices<'_>, _uploads: &mut Uploads) {}
}

/// Export glue; used by [`crate::scene_module!`].
#[doc(hidden)]
pub mod rt {
    use super::*;
    use crate::abi::module::{DECLARE_INPUT_BYTES, FRAME_DATA_BYTES, SETTINGS_OFFSET};

    pub struct Exports<M> {
        module: Option<M>,
        passes: Vec<Exec<M>>,
        declared: (Vec<u8>, Vec<u8>),
        indices: Vec<u32>,
        layout: IndexTable,
        mip_starts: Vec<u32>,
        area: Vec<u8>,
        output: [u32; 8],
        input: [u8; FRAME_DATA_BYTES],
        writer: CommandWriter,
        uploads: Uploads,
        frame_out: [u32; 4],
    }

    impl<M: SceneModule> Default for Exports<M> {
        fn default() -> Self {
            Self {
                module: None,
                passes: Vec::new(),
                declared: (Vec::new(), Vec::new()),
                indices: Vec::new(),
                layout: IndexTable {
                    resources: 0,
                    samplers: 0,
                    assets: 0,
                    mips: 0,
                },
                mip_starts: Vec::new(),
                area: vec![0; SETTINGS_OFFSET + 4],
                output: [0; 8],
                input: [0; FRAME_DATA_BYTES],
                writer: CommandWriter::new(),
                uploads: Uploads::default(),
                frame_out: [0; 4],
            }
        }
    }

    impl<M: SceneModule> Exports<M> {
        pub fn declare_input(&mut self, bytes: u32) -> u32 {
            self.area.clear();
            self.area.resize((bytes as usize).max(SETTINGS_OFFSET + 4), 0);
            self.area.as_mut_ptr() as u32
        }

        pub fn env(&self) -> Env {
            let input = DeclareInput::from_bytes(self.area[..DECLARE_INPUT_BYTES].try_into().unwrap());
            let len = u32::from_le_bytes(self.area[SETTINGS_OFFSET..SETTINGS_OFFSET + 4].try_into().unwrap()) as usize;
            let text = self
                .area
                .get(SETTINGS_OFFSET + 4..SETTINGS_OFFSET + 4 + len)
                .unwrap_or_default();
            Env {
                width: input.width,
                height: input.height,
                flags: input.flags,
                encoding: input.output_encoding().unwrap_or(OutputEncoding::Sdr),
                paper_white: input.paper_white,
                peak: input.peak,
                working_space: input.working().unwrap_or(WorkingSpace::Bt709),
                output_gamut: input.gamut().unwrap_or(Gamut::Bt709),
                settings: Settings::parse(&String::from_utf8_lossy(text)),
                frames: input.reserved[0].max(1),
            }
        }

        pub fn declare(&mut self) -> u32 {
            let env = self.env();
            let mut graph = Graph::<M>::default();
            let previous = self.module.take();
            let Some(module) = M::declare(&env, &mut graph, previous) else {
                self.passes.clear();
                return 0;
            };
            self.module = Some(module);
            self.layout = IndexTable {
                resources: graph.resource_count as usize,
                samplers: graph.table.sampler_count(),
                assets: graph.table.asset_count(),
                mips: graph.mip_words,
            };
            self.mip_starts = std::mem::take(&mut graph.mip_starts);
            self.indices = vec![NO_INDEX; self.layout.words()];
            self.declared = (graph.builder.finish(), graph.table.finish());
            self.passes = graph.passes;
            let (g, t) = &self.declared;
            self.output = [
                g.as_ptr() as u32,
                g.len() as u32,
                t.as_ptr() as u32,
                t.len() as u32,
                self.indices.as_mut_ptr() as u32,
                self.indices.len() as u32,
                0,
                0,
            ];
            self.output.as_ptr() as u32
        }

        pub fn input(&mut self) -> u32 {
            self.input.as_mut_ptr() as u32
        }

        pub fn frame(&mut self) -> u32 {
            let frame = FrameData::from_bytes(&self.input);
            self.writer.clear();
            self.uploads.data.clear();
            if let Some(module) = self.module.as_mut() {
                let ix = Indices {
                    indices: &self.indices,
                    layout: self.layout,
                    mip_starts: &self.mip_starts,
                };
                module.update(&frame, &ix, &mut self.uploads);
                for (pass, exec) in self.passes.iter_mut().enumerate() {
                    let mut r = Recorder {
                        writer: &mut self.writer,
                        ix,
                        pass: pass as u32,
                        opened: false,
                        frame: &frame,
                    };
                    exec(module, &mut r);
                }
            }
            for (resource, offset, bytes) in &self.uploads.data {
                self.writer
                    .upload(*resource, *offset, bytes.as_ptr() as u32, bytes.len() as u32);
            }
            self.frame_out = [
                self.writer.words.as_ptr() as u32,
                self.writer.words.len() as u32,
                self.writer.uploads.as_ptr() as u32,
                self.writer.uploads.len() as u32,
            ];
            self.frame_out.as_ptr() as u32
        }
    }

    const _: () = assert!(RESOURCE_INDEX_WORDS == 4);
}

/// Write the render module exports for `$ty` (a [`SceneModule`]).
#[macro_export]
macro_rules! scene_module {
    ($ty:ty) => {
        thread_local! {
            static AE_SCENE_MODULE: ::std::cell::RefCell<$crate::scene::rt::Exports<$ty>> =
                ::std::cell::RefCell::new(::std::default::Default::default());
        }

        #[unsafe(no_mangle)]
        pub extern "C" fn ae_render_version() -> u32 {
            $crate::scene::CONTRACT_VERSION
        }

        #[unsafe(no_mangle)]
        pub extern "C" fn ae_render_declare_input(bytes: u32) -> u32 {
            AE_SCENE_MODULE.with(|m| m.borrow_mut().declare_input(bytes))
        }

        #[unsafe(no_mangle)]
        pub extern "C" fn ae_render_declare() -> u32 {
            AE_SCENE_MODULE.with(|m| m.borrow_mut().declare())
        }

        #[unsafe(no_mangle)]
        pub extern "C" fn ae_render_input() -> u32 {
            AE_SCENE_MODULE.with(|m| m.borrow_mut().input())
        }

        #[unsafe(no_mangle)]
        pub extern "C" fn ae_render_frame() -> u32 {
            AE_SCENE_MODULE.with(|m| m.borrow_mut().frame())
        }
    };
}

/// Export `$f` (`fn(tick: u64, observer: u32)`) as the module's work on each
/// frame of the render world before the render thread acquires it. The
/// engine runs it on a second instance of the module, on a thread of its
/// own, over the same memory: `$f` reads the frame through [`crate::world`]
/// (it must not acquire), and hands what it made over in a `static` (a
/// thread local is each instance's own), in a place per [`crate::world::store`].
/// The engine may also not run it (a capture, a test): then `update` finds
/// nothing there and does the work itself.
///
/// `$f` must use no thread local with a destructor: wasi-libc's pthread keys
/// are the first instance's.
#[macro_export]
macro_rules! scene_ahead {
    ($f:path) => {
        #[unsafe(no_mangle)]
        pub extern "C" fn ae_render_ahead(tick: u64, _period_us: u64, observer: u32) {
            $f(tick, observer)
        }
    };
}

#[cfg(test)]
mod tests {
    use super::Settings;

    #[test]
    fn the_first_line_of_a_key_counts() {
        let s = Settings::parse("a=1\nno value\n b = x=y \r\na=2\nempty=\n");
        assert_eq!(s.get("a"), Some("1"));
        assert_eq!(s.get("b"), Some("x=y"));
        assert_eq!(s.get("empty"), Some(""));
        assert_eq!(s.get("no value"), None);
    }
}
