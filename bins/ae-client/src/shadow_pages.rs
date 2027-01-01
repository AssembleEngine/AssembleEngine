//! `--bench-shadow-pages`: how many of the shadow map's backed pages the
//! receivers read. The bench's scene app with a copy of the module's
//! `shadows.history` to the host after each frame (the GPU tests' probe,
//! for one buffer), and the counts the module keeps there under
//! `shadows.stats` (`shadow_cache.glsl`'s `pages`): per level the pages
//! backed this frame and the dirty among them (re-rastered), and those the
//! sun mask's lookups read (each lookup's footprint, the soft search's
//! reach included), and those under a visible receiver at the level
//! whatever level it picked. A backed page no lookup reads is the most a request
//! driven by the depth buffer could drop. The water's own lookups
//! (`water.frag`, `water_underwater.frag`) are not counted: on the coast
//! scenes the read pages are a lower bound.

use ae_framegraph::{BufferDesc, FrameGraph, PassKind, ResourceClass, ResourceDesc, ResourceId, Role};
use ae_render::bindless::Bindless;
use ae_render::device::GpuDevice;
use ae_render::executor::{Binding, BufferBinding, ExecutorStats, Recorder};
use ae_render::memory::OwnedBuffer;
use ae_render::scene::tail::TailPass;
use ae_render::scene::{GamePass, SceneApp};
use ae_render::thread::{RenderApp, TargetInfo};
use anyhow::Result;
use ash::vk;
use gpu_allocator::MemoryLocation;
use std::sync::Arc;

/// The probed buffer.
const HISTORY: &str = "shadows.history";
/// `shadow_pages.glsl`'s `SHADOW_STATS_WORD` and `SHADOW_PAGES_WORD`.
const STATS_WORD: usize = 36;
const PAGES_WORD: usize = 44;
const LEVELS: usize = ae_render_abi::module::SHADOW_CASCADES as usize;

/// The scene app, with the history's copy when `probe` is set.
pub struct Probed {
    pub app: SceneApp,
    probe: bool,
    gpu: Option<Arc<GpuDevice>>,
    buffer: Option<OwnedBuffer>,
    id: Option<ResourceId>,
}

impl Probed {
    pub fn new(app: SceneApp, probe: bool) -> Self {
        Self {
            app,
            probe,
            gpu: None,
            buffer: None,
            id: None,
        }
    }

    /// The last finished frame's counts (after `Headless::wait`).
    pub fn frame(&mut self) -> Option<Frame> {
        let bytes = self.buffer.as_mut()?.mapped()?;
        let word = |i: usize| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
        let levels = |k: usize| core::array::from_fn(|l| word(PAGES_WORD + 4 * k + l));
        Some(Frame {
            fallbacks: word(STATS_WORD),
            misses: word(STATS_WORD + 1),
            backed: levels(0),
            backed_dirty: levels(1),
            read: levels(2),
            read_dirty: levels(3),
            covered: levels(4),
            derived: levels(5),
        })
    }
}

/// One frame's counts, per level.
#[derive(Clone, Copy, Debug, Default)]
pub struct Frame {
    pub fallbacks: u32,
    pub misses: u32,
    pub backed: [u32; LEVELS],
    pub backed_dirty: [u32; LEVELS],
    pub read: [u32; LEVELS],
    pub read_dirty: [u32; LEVELS],
    /// Backed pages under a visible receiver's footprint at the level,
    /// whatever level its lookup picked (the read pages among them).
    pub covered: [u32; LEVELS],
    /// Backed pages built from the level below rather than drawn
    /// (`SHADOW_PAGE_DERIVED`; none at level 0).
    pub derived: [u32; LEVELS],
}

/// Prints a scene's frames: per level the mean backed and read pages, the
/// dirty among them and the share of each no lookup read, then the range
/// of the unread shares over the frames.
pub fn print(scene: &str, frames: &[Frame]) {
    if frames.is_empty() {
        println!("shadow pages {scene}: no frames");
        return;
    }
    let n = frames.len() as f64;
    let mean = |f: &dyn Fn(&Frame) -> u32| frames.iter().map(|x| f(x) as f64).sum::<f64>() / n;
    let unread = |backed: f64, read: f64| {
        if backed > 0.0 {
            100.0 * (1.0 - read / backed)
        } else {
            0.0
        }
    };
    println!("shadow pages {scene} ({} frames; means)", frames.len());
    println!("  level   backed     read  unread   dirty  dirty read  dirty unread");
    let mut totals = [0.0f64; 4];
    for l in 0..LEVELS {
        let row = [
            mean(&|f| f.backed[l]),
            mean(&|f| f.read[l]),
            mean(&|f| f.backed_dirty[l]),
            mean(&|f| f.read_dirty[l]),
        ];
        for (t, v) in totals.iter_mut().zip(row) {
            *t += v;
        }
        print_row(&format!("{l}"), row, unread);
    }
    print_row("all", totals, unread);
    // The unread pages split: under a receiver that picked another level
    // (the view-depth bound of the page's level of detail is loose), or
    // under none (hidden, or the request's column bound is loose).
    println!("  level  covered  unread: under a receiver  under none");
    let mut split = [0.0f64; 3];
    for l in 0..LEVELS {
        let (backed, read, covered) = (mean(&|f| f.backed[l]), mean(&|f| f.read[l]), mean(&|f| f.covered[l]));
        let row = [covered, covered - read, backed - covered];
        for (t, v) in split.iter_mut().zip(row) {
            *t += v;
        }
        println!("  {l:<5} {:8.1} {:24.1} {:11.1}", row[0], row[1], row[2]);
    }
    println!("  {:<5} {:8.1} {:24.1} {:11.1}", "all", split[0], split[1], split[2]);
    println!(
        "  derived from the level below: level 1 {:.1}, level 2 {:.1}, level 3 {:.1}",
        mean(&|f| f.derived[1]),
        mean(&|f| f.derived[2]),
        mean(&|f| f.derived[3])
    );
    let range = |share: &dyn Fn(&Frame) -> f64| {
        frames
            .iter()
            .map(share)
            .fold((f64::MAX, f64::MIN), |(lo, hi), v| (lo.min(v), hi.max(v)))
    };
    let sum = |v: [u32; LEVELS]| v.iter().map(|&x| x as f64).sum::<f64>();
    let (lo, hi) = range(&|f| unread(sum(f.backed), sum(f.read)));
    let (dirty_lo, dirty_hi) = range(&|f| unread(sum(f.backed_dirty), sum(f.read_dirty)));
    println!(
        "  unread over the frames {lo:.1}-{hi:.1}%, dirty {dirty_lo:.1}-{dirty_hi:.1}%; fallbacks {:.0}, misses {:.0} a frame",
        mean(&|f| f.fallbacks),
        mean(&|f| f.misses)
    );
}

fn print_row(name: &str, [backed, read, dirty, dirty_read]: [f64; 4], unread: impl Fn(f64, f64) -> f64) {
    println!(
        "  {name:<5} {backed:8.1} {read:8.1} {:6.1}% {dirty:7.1} {dirty_read:11.1} {:12.1}%",
        unread(backed, read),
        unread(dirty, dirty_read)
    );
}

impl RenderApp for Probed {
    type Pass = GamePass;

    fn create(
        &mut self,
        gpu: &Arc<GpuDevice>,
        bindless: &mut Bindless,
        target: TargetInfo,
        frames: usize,
    ) -> Result<()> {
        self.gpu = Some(gpu.clone());
        self.app.create(gpu, bindless, target, frames)
    }

    fn retarget(
        &mut self,
        gpu: &Arc<GpuDevice>,
        bindless: &mut Bindless,
        target: TargetInfo,
        frames: usize,
    ) -> Result<bool> {
        self.app.retarget(gpu, bindless, target, frames)
    }

    fn hdr_metadata(&self) -> Option<(ae_render::encode::DisplayLevels, ae_render::colorspace::Gamut)> {
        self.app.hdr_metadata()
    }

    fn declare(
        &mut self,
        target: TargetInfo,
        bindless: &mut Bindless,
    ) -> Result<(FrameGraph<GamePass>, Option<ResourceId>)> {
        let (mut graph, backbuffer) = self.app.declare(target, bindless)?;
        if !self.probe {
            return Ok((graph, backbuffer));
        }
        let resource = graph
            .resources
            .iter()
            .position(|r| r.name == HISTORY)
            .map(|i| ResourceId(i as u32))
            .ok_or_else(|| anyhow::anyhow!("no buffer {HISTORY} (shadows off?)"))?;
        let ResourceDesc::Buffer(desc) = &mut graph.resources[resource.index()].desc else {
            anyhow::bail!("{HISTORY} is not a buffer");
        };
        desc.usage |= vk::BufferUsageFlags::TRANSFER_SRC;
        let size = desc.size;
        let gpu = self.gpu.clone().expect("created");
        if self.buffer.as_ref().is_none_or(|b| b.size != size) {
            if let Some(mut b) = self.buffer.take() {
                gpu.wait_idle();
                b.destroy(&gpu);
            }
            let desc = BufferDesc {
                size,
                usage: vk::BufferUsageFlags::TRANSFER_DST,
            };
            self.buffer = Some(OwnedBuffer::new(
                &gpu,
                desc,
                MemoryLocation::GpuToCpu,
                "shadow pages probe",
            )?);
        }
        let buffer = graph.buffer(
            format!("probe {HISTORY}"),
            BufferDesc {
                size,
                usage: vk::BufferUsageFlags::TRANSFER_DST,
            },
            ResourceClass::External,
        );
        graph
            .pass(
                format!("probe copy {HISTORY}"),
                PassKind::Transfer,
                GamePass::Tail(TailPass::CopyBuffer {
                    src: resource,
                    dst: buffer,
                }),
            )
            .access(resource, Role::TransferSrc)
            .discard(buffer, Role::TransferDst);
        graph
            .pass(
                format!("probe read {HISTORY}"),
                PassKind::Transfer,
                GamePass::Tail(TailPass::HostRead),
            )
            .access(buffer, Role::HostRead)
            .root();
        self.id = Some(buffer);
        Ok((graph, backbuffer))
    }

    fn on_rebake(&mut self, indices: &std::collections::BTreeMap<String, [Option<u32>; 3]>) -> Result<()> {
        self.app.on_rebake(indices)
    }

    fn frame_stats(&mut self, stats: &ExecutorStats) {
        self.app.frame_stats(stats)
    }

    fn prepare(&mut self, bindless: &mut Bindless, slot: usize) -> Result<()> {
        self.app.prepare(bindless, slot)
    }

    fn external(&self, resource: ResourceId, slot: usize) -> Option<Binding> {
        if self.id == Some(resource) {
            let b = self.buffer.as_ref()?;
            return Some(Binding::Buffer(BufferBinding {
                buffer: b.buffer,
                offset: 0,
                size: b.size,
                identity: 0x5052_4f42,
                storage: None,
            }));
        }
        self.app.external(resource, slot)
    }

    fn recorder(&mut self) -> &mut dyn Recorder<GamePass> {
        self.app.recorder()
    }

    fn frames_stopped(&mut self) {
        self.app.frames_stopped();
    }

    fn status(&self) -> String {
        self.app.status()
    }

    fn destroy(&mut self, gpu: &Arc<GpuDevice>) {
        self.app.destroy(gpu);
        if let Some(mut b) = self.buffer.take() {
            b.destroy(gpu);
        }
    }
}
