//! A game's scene renderer on the host (render contract version 6): the
//! module's graph and table, the resources the host keeps for it, its
//! pipelines, and the replay of its commands.
//!
//! The module's graph is decoded, its engine inputs are given the engine's
//! descriptions, and the engine's tail ([`tail`]) is appended after its
//! `display`. Graph resources (`Transient`) are the executor's. `State`,
//! `Upload` and `Engine` resources are bound as externals: a `State`
//! resource is one allocation kept across frames and declarations (by name
//! and description), zeroed when it is made; an `Upload` buffer is one
//! host-visible copy per frame in flight, filled before the frame records;
//! an engine input is whatever the engine binds under that name.
//!
//! After each bake the host writes every resource's, sampler's and asset's
//! global bindless indices into the module's index table. Each frame it
//! calls `frame`, copies the uploads, splits the commands by pass and
//! replays each pass's when the executor records it ([`replay`]). A pass
//! whose callback recorded nothing is skipped, unless it clears an
//! attachment.

pub mod app;
pub mod decals;
pub mod describe;
pub mod game;
pub mod ground;
pub mod inputs;
pub mod pipelines;
pub mod replay;
pub mod tail;
pub mod units;

use crate::bindless::{Bindless, BufferHandle, ImageHandle, SamplerHandle, StorageImageHandle, UniformBufferHandle};
use crate::device::GpuDevice;
use crate::executor::{Binding, BufferBinding, ImageBinding, PassContext};
use crate::memory::{OwnedBuffer, OwnedImage};
use crate::module::{DeclareTarget, SceneFrame, SceneWasm};
use ae_framegraph::{FrameGraph, ImageDesc, Pass, PassId, PassKind, ResourceDesc, ResourceId, Role};
use ae_render_abi::Class;
use ae_render_abi::module::FrameData;
use ae_render_abi::table::{self as t, Asset, IndexTable, NO_INDEX, Table};
use ae_store::channel::Content;
use anyhow::{Context as _, Result, bail, ensure};
pub use app::{ClientStep, EngineSide, MakeClientStep, ModuleUi, SceneApp};
use ash::vk;
use gpu_allocator::MemoryLocation;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

/// The identities of the modules' host resources (16 apart: an upload's
/// copies add their slot), one counter for every module load. The
/// executor keys an external's last layout by identity: a reloaded
/// module's new state images must not take its predecessor's, or they
/// skip their first transition from `UNDEFINED` (the scene went black
/// after a hot reload).
static NEXT_IDENTITY: AtomicU64 = AtomicU64::new(0xAE5 << 40);
pub use tail::{Output, OutputSpec, Tail, TailPass};

/// A pass of a scene graph: the module's (its index in the module's graph)
/// or the engine's tail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GamePass {
    Module(u32),
    Tail(TailPass),
}

/// The engine's inputs a module may name (`engine.*`).
pub trait EngineInputs {
    /// The input's description, `None` if the engine has no such input.
    fn desc(&self, name: &str) -> Option<ResourceDesc>;
    /// Its binding for a frame slot.
    fn binding(&self, name: &str, slot: usize) -> Option<Binding>;
    /// `[sampled, storage image, storage buffer, uniform]`, [`NO_INDEX`]
    /// for the kinds it has none of.
    fn indices(&self, name: &str) -> [u32; 4];
    /// A description without a GPU: the inputs it does not describe keep
    /// the module's placeholders.
    fn lenient(&self) -> bool {
        false
    }
}

/// No engine inputs (tests, a module that names none).
pub struct NoInputs;

impl EngineInputs for NoInputs {
    fn desc(&self, _: &str) -> Option<ResourceDesc> {
        None
    }
    fn binding(&self, _: &str, _: usize) -> Option<Binding> {
        None
    }
    fn indices(&self, _: &str) -> [u32; 4] {
        [NO_INDEX; 4]
    }
}

impl EngineSide for NoInputs {
    fn prepare(
        &mut self,
        _: &Arc<GpuDevice>,
        _: &mut Bindless,
        _: usize,
        _: vk::Extent2D,
    ) -> Result<ae_render_abi::module::FrameData> {
        anyhow::bail!("no scene, no frame data")
    }
}

/// The inputs a module names, undescribed: each keeps the module's
/// placeholder ([`ModuleScene::describe`] without a GPU).
pub struct Placeholders;

impl EngineInputs for Placeholders {
    fn desc(&self, _: &str) -> Option<ResourceDesc> {
        None
    }
    fn binding(&self, _: &str, _: usize) -> Option<Binding> {
        None
    }
    fn indices(&self, _: &str) -> [u32; 4] {
        [NO_INDEX; 4]
    }
    fn lenient(&self) -> bool {
        true
    }
}

/// Loads the content assets a module's table names.
pub trait AssetLoader {
    /// The asset's indices ([`t::AssetKind`] says what they are), `None` when
    /// it is missing and optional.
    fn load(&mut self, gpu: &Arc<GpuDevice>, bindless: &mut Bindless, asset: &Asset<'_>) -> Result<Option<[u32; 4]>>;

    /// The device goes, and what was loaded with it.
    fn destroy(&mut self, _gpu: &GpuDevice) {}
}

/// Loads nothing: every asset is missing.
pub struct NoAssets;

impl AssetLoader for NoAssets {
    fn load(&mut self, _: &Arc<GpuDevice>, _: &mut Bindless, asset: &Asset<'_>) -> Result<Option<[u32; 4]>> {
        ensure!(
            asset.flags & t::ASSET_OPTIONAL != 0,
            "no asset loader for `{}`",
            asset.path
        );
        Ok(None)
    }
}

/// Loads assets from the content: a directory of KTX2 files, all of one format,
/// size and count of mips, as a texture array ([`t::AssetKind::TextureArray`]).
/// Each is loaded once and kept: a module declares again whenever a setting or
/// the window's size changes.
pub struct ContentAssets {
    content: Content,
    arrays: BTreeMap<String, (OwnedImage, [u32; 4])>,
}

impl ContentAssets {
    pub fn new(content: Content) -> Self {
        Self {
            content,
            arrays: BTreeMap::new(),
        }
    }

    /// The files of the array at `dir`, by name; none: there is no such
    /// directory.
    fn layers(&self, dir: &str) -> Result<Vec<ae_model::ktx::Image>> {
        let files = (self.content.list)(dir);
        let read = |file: &String| {
            let bytes = (self.content.read)(file).with_context(|| format!("{file} is gone"))?;
            ae_model::ktx::read(&bytes).with_context(|| file.clone())
        };
        let layers = files.iter().map(read).collect::<Result<Vec<_>>>()?;
        let shape = |i: &ae_model::ktx::Image| (i.format, i.width, i.height, i.levels.len());
        for (file, layer) in files.iter().zip(&layers) {
            ensure!(
                shape(layer) == shape(&layers[0]),
                "{file} is not of the format, the size and the mips of {}",
                files[0]
            );
        }
        Ok(layers)
    }
}

impl AssetLoader for ContentAssets {
    fn load(&mut self, gpu: &Arc<GpuDevice>, bindless: &mut Bindless, asset: &Asset<'_>) -> Result<Option<[u32; 4]>> {
        ensure!(
            asset.kind == t::AssetKind::TextureArray,
            "only directories of textures are loaded from the content"
        );
        if let Some((_, indices)) = self.arrays.get(asset.path) {
            return Ok(Some(*indices));
        }
        let layers = self.layers(asset.path)?;
        let Some(first) = layers.first() else {
            ensure!(asset.flags & t::ASSET_OPTIONAL != 0, "no files in the content");
            return Ok(None);
        };
        let mips: Vec<Vec<&[u8]>> = (layers.iter())
            .map(|l| l.levels.iter().map(Vec::as_slice).collect())
            .collect();
        let image = crate::upload::image_layers(
            gpu,
            vk::Format::from_raw(first.format.0 as i32),
            first.width,
            first.height,
            &mips,
            vk::ImageViewType::TYPE_2D_ARRAY,
            asset.path,
        )?;
        let handle = bindless
            .sampled_2d_array(image.view, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?
            .0;
        let indices = [handle.index, first.width, first.height, layers.len() as u32];
        self.arrays.insert(asset.path.to_owned(), (image, indices));
        Ok(Some(indices))
    }

    fn destroy(&mut self, gpu: &GpuDevice) {
        for (_, (mut image, _)) in std::mem::take(&mut self.arrays) {
            image.destroy(gpu);
        }
    }
}

/// What a graph resource is to the host.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Kind {
    Graph,
    State(String),
    Upload(String),
    Engine(String),
}

#[derive(Default)]
struct Handles {
    sampled: Option<ImageHandle>,
    storage_image: Option<StorageImageHandle>,
    buffer: Option<BufferHandle>,
    uniform: Option<UniformBufferHandle>,
    /// A storage image with mips: one per mip, of a view of that mip alone
    /// (the index table's mip part).
    mips: Vec<StorageImageHandle>,
}

impl Handles {
    fn indices(&self) -> [u32; 4] {
        [
            self.sampled.map_or(NO_INDEX, |h| h.index),
            self.storage_image.map_or(NO_INDEX, |h| h.index),
            self.buffer.map_or(NO_INDEX, |h| h.index),
            self.uniform.map_or(NO_INDEX, |h| h.index),
        ]
    }

    fn retire(&mut self, bindless: &mut Bindless) {
        if let Some(h) = self.sampled.take() {
            bindless.retire_sampled(h);
        }
        if let Some(h) = self.storage_image.take() {
            bindless.retire_storage_image(h);
        }
        if let Some(h) = self.buffer.take() {
            bindless.retire_buffer(h);
        }
        if let Some(h) = self.uniform.take() {
            bindless.retire_uniform_buffer(h);
        }
        for h in self.mips.drain(..) {
            bindless.retire_storage_image(h);
        }
    }
}

/// The storage handles per mip a resource of the module's declaration has
/// in the index table ([`t::storage_mips`]; none for the engine's inputs,
/// whose description is the engine's).
fn storage_mips(kind: &Kind, desc: &ResourceDesc) -> usize {
    match (kind, desc) {
        (Kind::Engine(_), _) | (_, ResourceDesc::Buffer(_)) => 0,
        (_, ResourceDesc::Image(i)) => t::storage_mips(i.usage.as_raw(), i.mip_levels),
    }
}

/// A resource the host keeps for the module.
struct HostResource {
    desc: ResourceDesc,
    images: Vec<OwnedImage>,
    buffers: Vec<OwnedBuffer>,
    /// The views of single mips behind `handles.mips`.
    mip_views: Vec<vk::ImageView>,
    handles: Handles,
    identity: u64,
    /// Used by the current declaration.
    live: bool,
}

impl HostResource {
    fn destroy(&mut self, gpu: &GpuDevice, bindless: &mut Bindless) {
        self.handles.retire(bindless);
        for v in self.mip_views.drain(..) {
            unsafe { gpu.device.destroy_image_view(v, None) };
        }
        for mut i in self.images.drain(..) {
            i.destroy(gpu);
        }
        for mut b in self.buffers.drain(..) {
            b.destroy(gpu);
        }
    }

    fn binding(&self, slot: usize) -> Binding {
        let idx = self.handles.indices();
        let some = |v: u32| (v != NO_INDEX).then_some(v);
        match self.desc {
            ResourceDesc::Image(desc) => {
                let image = &self.images[slot.min(self.images.len() - 1)];
                Binding::Image(ImageBinding {
                    initial: vk::ImageLayout::GENERAL,
                    image: image.image,
                    view: image.view,
                    format: desc.format,
                    extent: desc.extent(),
                    range: image.range(),
                    identity: self.identity,
                    sampled: some(idx[0]),
                    storage: some(idx[1]),
                })
            }
            ResourceDesc::Buffer(_) => {
                let n = self.buffers.len();
                let b = &self.buffers[slot.min(n - 1)];
                Binding::Buffer(BufferBinding {
                    buffer: b.buffer,
                    offset: 0,
                    size: b.size,
                    // One identity per copy: an upload buffer's copies are
                    // separate resources to the barriers.
                    identity: self.identity + if n > 1 { slot as u64 } else { 0 },
                    storage: some(idx[2]),
                })
            }
        }
    }
}

/// A module's declaration, decoded and checked, with the engine's tail
/// appended ([`ModuleScene::describe`]).
pub struct Declaration {
    pub graph: FrameGraph<GamePass>,
    /// The backbuffer, when presenting.
    pub backbuffer: Option<ResourceId>,
    table: Vec<u8>,
    index_words: u32,
    kinds: Vec<Kind>,
    infos: Vec<replay::PassInfo>,
    clears: BTreeMap<(u32, u32), [f32; 4]>,
    always: Vec<bool>,
}

/// One declaration's decoded table and what was built from it.
struct Declared {
    classes: Vec<Kind>,
    /// Per resource: its storage handles per mip in the index table.
    mips: Vec<usize>,
    names: Vec<String>,
    infos: Vec<replay::PassInfo>,
    clears: BTreeMap<(u32, u32), [f32; 4]>,
    /// Passes that run even with no commands (they clear an attachment).
    always: Vec<bool>,
    layout: IndexTable,
    samplers: Vec<SamplerHandle>,
    assets: Vec<[u32; 4]>,
}

/// A game's scene module on the host.
pub struct ModuleScene {
    wasm: SceneWasm,
    pipelines: Vec<pipelines::Built>,
    /// The table bytes the pipelines were built from (a redeclare with the
    /// same table keeps them).
    built_from: Vec<u8>,
    host: BTreeMap<String, HostResource>,
    declared: Option<Declared>,
    /// The executor's indices of the graph's own resources, by name.
    graph_indices: BTreeMap<String, [Option<u32>; 3]>,
    indices_stale: bool,
    frame: SceneFrame,
    ranges: Vec<Option<std::ops::Range<usize>>>,
    fresh: bool,
    /// The copies each `Upload` buffer has (frames in flight), for
    /// `FrameData::upload_copies`.
    upload_copies: usize,
    limits: Option<replay::Limits>,
    layout: vk::PipelineLayout,
    /// The textures the module made ([`t::AssetKind::Texels`]), by name:
    /// their data, image and handle (a redeclare with the same data keeps
    /// them).
    texels: BTreeMap<String, Texels>,
}

struct Texels {
    data: Vec<u8>,
    image: OwnedImage,
    handle: crate::bindless::ImageHandle,
    indices: [u32; 4],
    live: bool,
}

impl Texels {
    fn make(gpu: &GpuDevice, bindless: &mut Bindless, name: &str, data: &[u8]) -> Result<Self> {
        let (h, texels) = t::TexelsHeader::split(data).with_context(|| format!("texels `{name}`: no header"))?;
        let format = vk::Format::from_raw(h.format as i32);
        let filter = match h.filter {
            0 => crate::upload::MipFilter::Average,
            1 => crate::upload::MipFilter::Coverage,
            2 => crate::upload::MipFilter::Normal,
            3 => crate::upload::MipFilter::NormalSigned,
            f => bail!("texels `{name}`: mip filter {f}"),
        };
        use vk::Format as F;
        let texel: u64 = match format {
            F::R8_UNORM | F::R8_SRGB => 1,
            F::R8G8_UNORM | F::R8G8_SRGB | F::R16_SFLOAT => 2,
            F::R8G8B8A8_UNORM | F::R8G8B8A8_SRGB | F::R32_SFLOAT => 4,
            F::R16G16B16A16_SFLOAT => 8,
            other => bail!("texels `{name}`: format {other:?}"),
        };
        ensure!(
            h.width > 0 && h.height > 0 && texels.len() as u64 == h.width as u64 * h.height as u64 * texel,
            "texels `{name}`: {} bytes for {}x{} of {format:?}",
            texels.len(),
            h.width,
            h.height
        );
        let image = crate::upload::image_mipped(
            gpu,
            format,
            h.width,
            h.height,
            &[texels],
            filter,
            vk::ImageViewType::TYPE_2D,
            name,
        )?;
        let handle = bindless
            .sampled_2d(image.view, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?
            .0;
        let mips = crate::upload::mip_levels(h.width, h.height);
        Ok(Self {
            data: data.to_vec(),
            image,
            handle,
            indices: [handle.index, h.width, h.height, mips],
            live: true,
        })
    }

    fn destroy(mut self, gpu: &GpuDevice, bindless: &mut Bindless) {
        bindless.retire_sampled(self.handle);
        self.image.destroy(gpu);
    }
}

impl ModuleScene {
    pub fn new(wasm: SceneWasm) -> Self {
        Self {
            wasm,
            pipelines: Vec::new(),
            built_from: Vec::new(),
            host: BTreeMap::new(),
            declared: None,
            graph_indices: BTreeMap::new(),
            indices_stale: true,
            frame: SceneFrame::default(),
            ranges: Vec::new(),
            fresh: false,
            upload_copies: 0,
            limits: None,
            layout: vk::PipelineLayout::null(),
            texels: BTreeMap::new(),
        }
    }

    /// The module instance (its UI half is called through it).
    pub fn wasm(&mut self) -> &mut SceneWasm {
        &mut self.wasm
    }

    pub fn wasm_ref(&self) -> &SceneWasm {
        &self.wasm
    }

    pub fn load(engine: &wasmtime::Engine, bytes: &[u8]) -> Result<Self> {
        Ok(Self::new(SceneWasm::load(engine, bytes)?))
    }

    /// Give the module a new render world with `link`'s components, in its
    /// memory, and put the world's writer in `link` (the sim's next frame
    /// goes there).
    pub fn attach_render_world(&mut self, link: &crate::units::RenderLink) -> Result<()> {
        let writer = self
            .wasm
            .attach_render_world(link.components(), link.models().clone())?;
        link.attach(writer);
        Ok(())
    }

    /// Declare the module's graph for a target and append the tail.
    /// Returns the graph and its backbuffer (when presenting).
    #[allow(clippy::too_many_arguments)]
    /// Declare for `target` and check the graph, with the engine's tail
    /// appended: no GPU needed (`ae-tool render-graph` and the golden
    /// test). An `engine` that is [`EngineInputs::lenient`] keeps the
    /// module's placeholders for the inputs it does not describe.
    pub fn describe(
        &mut self,
        target: &DeclareTarget,
        settings: &str,
        frames: u32,
        engine: &dyn EngineInputs,
        tail: &mut Tail,
    ) -> Result<Declaration> {
        // The module renders at the tail's internal size (smaller or larger
        // than the target with a render scale); the tail runs at the
        // target's.
        let output = vk::Extent2D {
            width: target.width,
            height: target.height,
        };
        let internal = tail.internal_extent(output);
        let module_target = DeclareTarget {
            width: internal.width,
            height: internal.height,
            ..*target
        };
        let d = self
            .wasm
            .declare(&module_target, settings, frames)?
            .context("the scene module declined this target")?;
        let decoded = ae_framegraph::descriptor::decode(&d.graph).context("the scene module's graph")?;
        let classes = ae_render_abi::resource_classes(&d.graph).context("the graph's resource classes")?;
        let table = Table::decode(&d.table).map_err(anyhow::Error::msg)?;
        let mut graph = FrameGraph::<GamePass> {
            resources: decoded.resources,
            passes: Vec::new(),
            roots: decoded.roots,
            plan_version: decoded.plan_version,
        };
        let mut kinds = Vec::with_capacity(graph.resources.len());
        for (index, resource) in graph.resources.iter_mut().enumerate() {
            let name = resource.name.clone();
            ensure!(
                !Tail::reserved(&name),
                "the scene graph declares `{name}`, which the engine's tail owns"
            );
            let kind = match classes[index] {
                Some(Class::Transient) => Kind::Graph,
                Some(Class::State) => Kind::State(name.clone()),
                Some(Class::Upload) => Kind::Upload(name.clone()),
                Some(Class::Engine) => {
                    resource.desc = match engine.desc(&name) {
                        Some(desc) => desc,
                        None if engine.lenient() => placeholder(resource.desc),
                        None => bail!("the engine has no input `{name}`"),
                    };
                    Kind::Engine(name.clone())
                }
                other => {
                    bail!("resource `{name}` is {other:?}; a scene module declares Transient, State, Upload or Engine")
                }
            };
            if let (Kind::Upload(_), ResourceDesc::Image(_)) = (&kind, &resource.desc) {
                bail!("`{name}`: an Upload image is not supported yet (upload into a buffer)");
            }
            kinds.push(kind);
        }
        // Clears and which passes always run.
        let mut clears = BTreeMap::new();
        for c in &table.clears {
            clears.insert((c.pass, c.resource), c.value);
        }
        let mut infos = Vec::with_capacity(decoded.passes.len());
        let mut always = Vec::with_capacity(decoded.passes.len());
        for (index, pass) in decoded.passes.into_iter().enumerate() {
            ensure!(
                pass.kind != PassKind::Present,
                "pass {:?}: the engine's tail presents",
                pass.name
            );
            let colors = pass
                .color_attachments()
                .map(|i| image_format(&graph.resources[i.resource.index()].desc))
                .collect();
            let depth = pass
                .depth_attachment()
                .map(|i| image_format(&graph.resources[i.resource.index()].desc));
            let clears_something = pass.intents.iter().any(|i| {
                matches!(
                    i.role,
                    Role::ColorAttachment(ae_framegraph::LoadOp::Clear)
                        | Role::DepthAttachment(ae_framegraph::LoadOp::Clear)
                )
            });
            // A pass that writes a State resource has an effect past the
            // frame: it is a root, so the bake keeps it.
            let writes_state = pass
                .intents
                .iter()
                .any(|i| matches!(kinds[i.resource.index()], Kind::State(_)) && writes(i.role));
            infos.push(replay::PassInfo {
                name: pass.name.clone(),
                kind: Some(pass.kind),
                roles: pass.intents.iter().map(|i| (i.resource.0, i.role)).collect(),
                colors,
                depth,
            });
            always.push(clears_something);
            if writes_state {
                graph.roots.push(PassId(index as u32));
            }
            graph.passes.push(Pass {
                name: pass.name,
                kind: pass.kind,
                scope: pass.scope,
                intents: pass.intents,
                conditional: !clears_something,
                record: GamePass::Module(pass.record),
            });
        }
        let display = tail::check_display(&graph, internal)?;
        let backbuffer = tail.append(&mut graph, display, output, GamePass::Tail)?;
        Ok(Declaration {
            graph,
            backbuffer,
            table: d.table,
            index_words: d.index_words,
            kinds,
            infos,
            clears,
            always,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn declare(
        &mut self,
        gpu: &Arc<GpuDevice>,
        bindless: &mut Bindless,
        target: &DeclareTarget,
        settings: &str,
        engine: &dyn EngineInputs,
        assets: &mut dyn AssetLoader,
        tail: &mut Tail,
    ) -> Result<(FrameGraph<GamePass>, Option<ResourceId>)> {
        self.limits = Some(replay::Limits::of(gpu));
        self.layout = bindless.pipeline_layout();
        let Declaration {
            graph,
            backbuffer,
            table: table_bytes,
            index_words,
            kinds,
            infos,
            clears,
            always,
        } = self.describe(target, settings, bindless_frames(bindless) as u32, engine, tail)?;
        let table = Table::decode(&table_bytes).map_err(anyhow::Error::msg)?;
        // Pipelines: rebuilt only when the table changed.
        if self.built_from != table_bytes {
            unsafe { gpu.device.device_wait_idle() }?;
            self.destroy_pipelines(gpu);
            for p in &table.pipelines {
                let built = pipelines::build(gpu, self.layout, p)?;
                self.pipelines.push(built);
            }
            self.built_from = table_bytes.clone();
        }
        // Samplers and assets.
        if let Some(old) = self.declared.take() {
            for s in old.samplers {
                bindless.retire_sampler(s);
            }
        }
        let mut samplers = Vec::new();
        for s in &table.samplers {
            samplers.push(bindless.sampler(&pipelines::sampler_info(s, gpu.max_sampler_anisotropy))?);
        }
        let mut loaded = Vec::new();
        for r in self.texels.values_mut() {
            r.live = false;
        }
        for a in &table.assets {
            if a.kind == t::AssetKind::Texels {
                let kept = self.texels.get_mut(a.path).filter(|r| r.data == a.data);
                let indices = match kept {
                    Some(r) => {
                        r.live = true;
                        r.indices
                    }
                    None => {
                        if let Some(old) = self.texels.remove(a.path) {
                            unsafe { gpu.device.device_wait_idle() }?;
                            old.destroy(gpu, bindless);
                        }
                        let r = Texels::make(gpu, bindless, a.path, a.data)?;
                        let indices = r.indices;
                        self.texels.insert(a.path.to_string(), r);
                        indices
                    }
                };
                loaded.push(indices);
                continue;
            }
            loaded.push(
                assets
                    .load(gpu, bindless, a)
                    .with_context(|| format!("asset `{}`", a.path))?
                    .unwrap_or([NO_INDEX; 4]),
            );
        }
        let dead: Vec<String> = self
            .texels
            .iter()
            .filter(|(_, r)| !r.live)
            .map(|(n, _)| n.clone())
            .collect();
        if !dead.is_empty() {
            unsafe { gpu.device.device_wait_idle() }?;
            for name in dead {
                if let Some(r) = self.texels.remove(&name) {
                    r.destroy(gpu, bindless);
                }
            }
        }
        // The host's resources: kept by name and description.
        for r in self.host.values_mut() {
            r.live = false;
        }
        let frames = bindless_frames(bindless);
        self.upload_copies = frames;
        for (index, kind) in kinds.iter().enumerate() {
            let desc = graph.resources[index].desc;
            let (name, upload) = match kind {
                Kind::State(n) => (n, false),
                Kind::Upload(n) => (n, true),
                _ => continue,
            };
            if let Some(r) = self.host.get_mut(name)
                && r.desc == desc
                && r.buffers.len().max(r.images.len()) == if upload { frames } else { 1 }
            {
                r.live = true;
                continue;
            }
            if let Some(mut old) = self.host.remove(name) {
                unsafe { gpu.device.device_wait_idle() }?;
                old.destroy(gpu, bindless);
            }
            let identity = NEXT_IDENTITY.fetch_add(16, Ordering::Relaxed);
            let r = make_host_resource(gpu, bindless, name, desc, upload, frames, identity)?;
            self.fresh = true;
            self.host.insert(name.clone(), r);
        }
        let dead: Vec<String> = self
            .host
            .iter()
            .filter(|(_, r)| !r.live)
            .map(|(n, _)| n.clone())
            .collect();
        if !dead.is_empty() {
            unsafe { gpu.device.device_wait_idle() }?;
            for name in dead {
                if let Some(mut r) = self.host.remove(&name) {
                    r.destroy(gpu, bindless);
                }
            }
        }
        let layout = IndexTable {
            resources: kinds.len(),
            samplers: samplers.len(),
            assets: loaded.len(),
            mips: kinds
                .iter()
                .zip(&graph.resources)
                .map(|(k, r)| storage_mips(k, &r.desc))
                .sum(),
        };
        ensure!(
            layout.words() == index_words as usize,
            "the module's index table is {} words; its declaration needs {}",
            index_words,
            layout.words()
        );
        let names = graph.resources[..kinds.len()].iter().map(|r| r.name.clone()).collect();
        let mips = kinds
            .iter()
            .zip(&graph.resources)
            .map(|(k, r)| storage_mips(k, &r.desc))
            .collect();
        self.declared = Some(Declared {
            mips,
            classes: kinds,
            names,
            infos,
            clears,
            always,
            layout,
            samplers,
            assets: loaded,
        });
        self.indices_stale = true;
        self.ranges.clear();
        let _ = engine;
        Ok((graph, backbuffer))
    }

    /// The executor's indices of the graph's own resources after a bake.
    pub fn set_graph_indices(&mut self, indices: BTreeMap<String, [Option<u32>; 3]>) {
        self.graph_indices = indices;
        self.indices_stale = true;
    }

    /// The executor's indices of the graph's resources, for the module
    /// that replaces this one (a reload).
    pub fn take_graph_indices(&mut self) -> BTreeMap<String, [Option<u32>; 3]> {
        std::mem::take(&mut self.graph_indices)
    }

    fn write_indices(&mut self, engine: &dyn EngineInputs) -> Result<()> {
        let d = self.declared.as_ref().context("indices before a declaration")?;
        let mut words = vec![NO_INDEX; d.layout.words()];
        for (index, kind) in d.classes.iter().enumerate() {
            let at = d.layout.resource(index);
            let v = match kind {
                Kind::Graph => {
                    let g = self.graph_indices.get(&d.names[index]).copied().unwrap_or_default();
                    [g[0], g[1], g[2], None].map(|v| v.unwrap_or(NO_INDEX))
                }
                Kind::State(n) | Kind::Upload(n) => self.host.get(n).map_or([NO_INDEX; 4], |r| r.handles.indices()),
                Kind::Engine(n) => engine.indices(n),
            };
            words[at..at + 4].copy_from_slice(&v);
        }
        let mut at = d.layout.mip(0);
        for (kind, &n) in d.classes.iter().zip(&d.mips) {
            let handles = match kind {
                Kind::State(name) | Kind::Upload(name) => self.host.get(name).map(|r| &r.handles.mips),
                _ => None,
            };
            for m in 0..n {
                words[at + m] = handles.and_then(|h| h.get(m)).map_or(NO_INDEX, |h| h.index);
            }
            at += n;
        }
        for (i, s) in d.samplers.iter().enumerate() {
            words[d.layout.sampler(i)] = s.index;
        }
        for (i, a) in d.assets.iter().enumerate() {
            let at = d.layout.asset(i);
            words[at..at + 4].copy_from_slice(a);
        }
        self.wasm.write_indices(&words)
    }

    /// Run the module's `frame` for a slot: write the indices if a bake
    /// changed them, copy the uploads, split the commands.
    pub fn prepare(&mut self, gpu: &GpuDevice, slot: usize, data: FrameData, engine: &dyn EngineInputs) -> Result<()> {
        self.compute(data, engine)?;
        self.commit(gpu, slot)
    }

    /// The first half of [`Self::prepare`], which needs no slot: the
    /// module's `frame`, its commands split. Each is followed by one
    /// [`Self::commit`]: a frame's uploads and commands come once.
    pub fn compute(&mut self, mut data: FrameData, engine: &dyn EngineInputs) -> Result<()> {
        if self.indices_stale {
            self.write_indices(engine)?;
            self.indices_stale = false;
        }
        if self.fresh {
            data.flags |= ae_render_abi::module::FRAME_STATE_FRESH;
            self.fresh = false;
        }
        data.upload_copies = self.upload_copies as u32;
        self.frame = self.wasm.frame(&data)?;
        let d = self.declared.as_ref().context("frame before a declaration")?;
        self.ranges = replay::split(&self.frame.commands, d.infos.len())?;
        Ok(())
    }

    /// The second half of [`Self::prepare`]: the frame's uploads into
    /// `slot`'s buffers, whose last submission has completed.
    pub fn commit(&mut self, gpu: &GpuDevice, slot: usize) -> Result<()> {
        let d = self.declared.as_ref().context("frame before a declaration")?;
        let mut idle = false;
        for (u, bytes) in &self.frame.uploads {
            let kind = d
                .classes
                .get(u.resource as usize)
                .with_context(|| format!("upload into resource #{}", u.resource))?;
            let (name, state) = match kind {
                Kind::Upload(name) => (name, false),
                Kind::State(name) => (name, true),
                _ => bail!(
                    "upload into `{}`, which is neither an Upload nor a State resource",
                    d.names[u.resource as usize]
                ),
            };
            let r = self.host.get(name).context("upload resource")?;
            let b = r
                .buffers
                .get(if state { 0 } else { slot })
                .with_context(|| format!("upload into `{name}`, which is not a buffer"))?;
            ensure!(
                u.offset
                    .checked_add(bytes.len() as u64)
                    .is_some_and(|end| end <= b.size),
                "{} upload bytes at {} into `{name}` ({} bytes)",
                bytes.len(),
                u.offset,
                b.size
            );
            if bytes.is_empty() {
                continue;
            }
            if !state {
                ensure!(b.write_mapped(u.offset, bytes), "`{name}` is not host-visible");
                continue;
            }
            // A State buffer is shared by every frame in flight: write it
            // with the GPU idle, through a staging buffer.
            if !idle {
                unsafe { gpu.device.device_wait_idle() }?;
                idle = true;
            }
            let mut staging = OwnedBuffer::new(
                gpu,
                ae_framegraph::BufferDesc {
                    size: bytes.len() as u64,
                    usage: vk::BufferUsageFlags::TRANSFER_SRC,
                },
                MemoryLocation::CpuToGpu,
                "scene state upload",
            )?;
            ensure!(staging.write_mapped(0, bytes), "staging is not host-visible");
            let (src, dst, offset, size) = (staging.buffer, b.buffer, u.offset, bytes.len() as u64);
            let copied = crate::upload::one_shot(gpu, |cmd| unsafe {
                gpu.device.cmd_copy_buffer(
                    cmd,
                    src,
                    dst,
                    &[vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: offset,
                        size,
                    }],
                )
            });
            staging.destroy(gpu);
            copied?;
        }
        Ok(())
    }

    /// Bind a host-kept or engine resource for a slot.
    pub fn external(&self, resource: ResourceId, slot: usize, engine: &dyn EngineInputs) -> Option<Binding> {
        let d = self.declared.as_ref()?;
        match d.classes.get(resource.index())? {
            Kind::Graph => None,
            Kind::State(n) | Kind::Upload(n) => Some(self.host.get(n)?.binding(slot)),
            Kind::Engine(n) => engine.binding(n, slot),
        }
    }

    /// Whether the module recorded anything for a pass this frame.
    pub fn records(&self, pass: u32) -> bool {
        self.ranges.get(pass as usize).is_some_and(Option::is_some)
    }

    pub fn skip(&self, pass: u32) -> bool {
        let always = self
            .declared
            .as_ref()
            .and_then(|d| d.always.get(pass as usize).copied())
            .unwrap_or(false);
        !always && !self.records(pass)
    }

    pub fn clear_value(&self, pass: u32, resource: ResourceId) -> Option<[f32; 4]> {
        self.declared.as_ref()?.clears.get(&(pass, resource.0)).copied()
    }

    pub fn record(&self, pass: u32, ctx: &PassContext<'_>) -> Result<()> {
        let Some(range) = self.ranges.get(pass as usize).cloned().flatten() else {
            return Ok(());
        };
        let d = self.declared.as_ref().context("record before a declaration")?;
        replay::record(
            ctx,
            self.layout,
            &d.infos[pass as usize],
            &self.pipelines,
            self.limits.as_ref().context("limits")?,
            &self.frame.commands[range],
        )
    }

    fn destroy_pipelines(&mut self, gpu: &GpuDevice) {
        for p in self.pipelines.drain(..) {
            unsafe { gpu.device.destroy_pipeline(p.pipeline, None) };
        }
        self.built_from.clear();
    }

    /// Release the GPU objects (device idle) when the registry goes too:
    /// its handles die with it.
    pub fn destroy_gpu(&mut self, gpu: &GpuDevice) {
        self.destroy_pipelines(gpu);
        for (_, mut r) in std::mem::take(&mut self.host) {
            for v in r.mip_views.drain(..) {
                unsafe { gpu.device.destroy_image_view(v, None) };
            }
            for mut i in r.images.drain(..) {
                i.destroy(gpu);
            }
            for mut b in r.buffers.drain(..) {
                b.destroy(gpu);
            }
        }
        for (_, mut r) in std::mem::take(&mut self.texels) {
            r.image.destroy(gpu);
        }
        self.declared = None;
    }

    /// Release everything (device idle).
    pub fn destroy(&mut self, gpu: &GpuDevice, bindless: &mut Bindless) {
        self.destroy_pipelines(gpu);
        for (_, mut r) in std::mem::take(&mut self.host) {
            r.destroy(gpu, bindless);
        }
        for (_, r) in std::mem::take(&mut self.texels) {
            r.destroy(gpu, bindless);
        }
        if let Some(d) = self.declared.take() {
            for s in d.samplers {
                bindless.retire_sampler(s);
            }
        }
    }
}

fn image_format(desc: &ResourceDesc) -> vk::Format {
    match desc {
        ResourceDesc::Image(i) => i.format,
        ResourceDesc::Buffer(_) => vk::Format::UNDEFINED,
    }
}

fn writes(role: Role) -> bool {
    matches!(
        role,
        Role::ColorAttachment(_)
            | Role::DepthAttachment(_)
            | Role::StorageImageWrite(_)
            | Role::StorageImageReadWrite(_)
            | Role::StorageBufferWrite(_)
            | Role::StorageBufferReadWrite(_)
            | Role::TransferDst
    )
}

/// A module's placeholder for an engine input, with every usage a pass's
/// role may need ([`EngineInputs::lenient`]).
fn placeholder(desc: ResourceDesc) -> ResourceDesc {
    match desc {
        ResourceDesc::Buffer(mut b) => {
            b.usage |= vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::UNIFORM_BUFFER
                | vk::BufferUsageFlags::INDIRECT_BUFFER
                | vk::BufferUsageFlags::VERTEX_BUFFER
                | vk::BufferUsageFlags::INDEX_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST;
            ResourceDesc::Buffer(b)
        }
        ResourceDesc::Image(mut i) => {
            i.usage |= vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST;
            ResourceDesc::Image(i)
        }
    }
}

fn bindless_frames(bindless: &Bindless) -> usize {
    bindless.frames()
}

fn make_host_resource(
    gpu: &Arc<GpuDevice>,
    bindless: &mut Bindless,
    name: &str,
    desc: ResourceDesc,
    upload: bool,
    frames: usize,
    identity: u64,
) -> Result<HostResource> {
    let mut r = HostResource {
        desc,
        images: Vec::new(),
        buffers: Vec::new(),
        mip_views: Vec::new(),
        handles: Handles::default(),
        identity,
        live: true,
    };
    match desc {
        ResourceDesc::Buffer(b) => {
            let usage = b.usage | vk::BufferUsageFlags::TRANSFER_DST;
            let desc = ae_framegraph::BufferDesc { size: b.size, usage };
            let copies = if upload { frames } else { 1 };
            let location = if upload {
                MemoryLocation::CpuToGpu
            } else {
                MemoryLocation::GpuOnly
            };
            for _ in 0..copies {
                r.buffers.push(OwnedBuffer::new(gpu, desc, location, name)?);
            }
            if !upload {
                let buffer = r.buffers[0].buffer;
                crate::upload::one_shot(gpu, |cmd| unsafe {
                    gpu.device.cmd_fill_buffer(cmd, buffer, 0, vk::WHOLE_SIZE, 0)
                })?;
            }
            if b.usage.contains(vk::BufferUsageFlags::STORAGE_BUFFER) {
                r.handles.buffer = Some(if upload {
                    bindless.per_slot_buffer(&r.buffers)?
                } else {
                    bindless.whole_buffer(&r.buffers[0])?
                });
            }
            if b.usage.contains(vk::BufferUsageFlags::UNIFORM_BUFFER) {
                r.handles.uniform = Some(if upload {
                    bindless.per_slot_uniform_buffer(&r.buffers)?
                } else {
                    bindless.whole_uniform_buffer(&r.buffers[0])?
                });
            }
        }
        ResourceDesc::Image(i) => {
            let desc = ImageDesc {
                usage: i.usage | vk::ImageUsageFlags::TRANSFER_DST,
                ..i
            };
            let view = if i.layers > 1 {
                vk::ImageViewType::TYPE_2D_ARRAY
            } else {
                vk::ImageViewType::TYPE_2D
            };
            let image = OwnedImage::with_view(gpu, desc, view, name)?;
            let (handle, range) = (image.image, image.range());
            let depth = range.aspect_mask.contains(vk::ImageAspectFlags::DEPTH);
            crate::upload::one_shot(gpu, |cmd| unsafe {
                let to = |old, new, src, dst| {
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                        .src_access_mask(src)
                        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                        .dst_access_mask(dst)
                        .old_layout(old)
                        .new_layout(new)
                        .image(handle)
                        .subresource_range(range)
                };
                let a = [to(
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::AccessFlags2::NONE,
                    vk::AccessFlags2::TRANSFER_WRITE,
                )];
                gpu.device
                    .cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&a));
                if depth {
                    gpu.device.cmd_clear_depth_stencil_image(
                        cmd,
                        handle,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &vk::ClearDepthStencilValue::default(),
                        &[range],
                    );
                } else {
                    gpu.device.cmd_clear_color_image(
                        cmd,
                        handle,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &vk::ClearColorValue::default(),
                        &[range],
                    );
                }
                let b = [to(
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::GENERAL,
                    vk::AccessFlags2::TRANSFER_WRITE,
                    vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                )];
                gpu.device
                    .cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b));
            })?;
            if i.usage.contains(vk::ImageUsageFlags::SAMPLED) {
                // The graph's sampled access is SHADER_READ_ONLY_OPTIMAL.
                let layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
                r.handles.sampled = Some(if i.layers > 1 {
                    bindless.sampled_2d_array(image.view, layout)?.0
                } else {
                    bindless.sampled_2d(image.view, layout)?.0
                });
            }
            if i.usage.contains(vk::ImageUsageFlags::STORAGE) {
                r.handles.storage_image = Some(bindless.storage_image(image.view, vk::ImageLayout::GENERAL)?);
            }
            // A storage image with mips: a view and a storage handle per
            // mip, so a pass can write each.
            for mip in 0..t::storage_mips(i.usage.as_raw(), i.mip_levels) as u32 {
                let info = vk::ImageViewCreateInfo::default()
                    .image(image.image)
                    .view_type(view)
                    .format(i.format)
                    .subresource_range(vk::ImageSubresourceRange {
                        base_mip_level: mip,
                        level_count: 1,
                        ..range
                    });
                let v = unsafe { gpu.device.create_image_view(&info, None) }?;
                gpu.set_name(v, &format!("{name} mip {mip}"));
                r.mip_views.push(v);
                r.handles
                    .mips
                    .push(bindless.storage_image(v, vk::ImageLayout::GENERAL)?);
            }
            r.images.push(image);
        }
    }
    Ok(r)
}
