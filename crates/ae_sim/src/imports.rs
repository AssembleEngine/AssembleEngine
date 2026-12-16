//! Host functions a sim module imports from `env` to emit structural
//! commands while a system runs:
//!
//! | Import | Effect |
//! |---|---|
//! | `ae_spawn(record: u32, len: u32)` | spawn an entity from a spawn record |
//! | `ae_despawn(entity: u64)` | despawn |
//! | `ae_add(entity: u64, component: u64, data: u32, len: u32)` | add or overwrite a component |
//! | `ae_remove(entity: u64, component: u64)` | remove a component |
//! | `ae_emit(stream: u64, data: u32, len: u32)` | emit one or more events of one stream, packed |
//! | `ae_get(entity: u64, component: u64, out: u32, len: u32) -> u32` | copy a component of another entity (1), or 0 when absent |
//! | `ae_spawn_child(parent: u64, record: u32, len: u32)` | spawn an entity from a spawn record as the last child of `parent` (nothing when `parent` is gone) |
//! | `ae_set_parent(child: u64, parent: u64)` | make `child` the last child of `parent`, or a root for parent 0 (a no-op when an entity is gone or it would close a cycle) |
//! | `ae_parent(entity: u64) -> u64` | its parent, 0 for none (as the layer started: links change only when commands apply) |
//! | `ae_children(entity: u64, out: u32, cap: u32) -> u32` | its children in link order: up to `cap` ids written to `out`, the count returned |
//! | `ae_spatial_radius(x: f32, y: f32, r: f32, out: u32, cap: u32) -> u32` | entities near a point, from the host's spatial index |
//! | `ae_lookup(scope: u64, name: u64) -> u32` | a name host plugins published (`HostPlugin::names`), `u32::MAX` when missing |
//! | `ae_query(op: u64, input: u32, input_len: u32, out: u32, out_len: u32) -> u32` | a pure function a host plugin answers (`HostPlugin::query`), or, for a stream system, a stream host system's answer (`StreamAnswers`): bytes written, `u32::MAX` for an unknown op |
//! | `ae_stream_observer() -> u32` | a stream system's observer |
//! | `ae_stream_submit(record: u32, len: u32)` | a stream system: reserve rows in the render world and copy into them from guest memory (`ae_abi::stream`), at once; the range's archetype table is at `RunDesc::stream_table` |
//! | `ae_stream_row(record: u32, len: u32)` | a stream system: a row it made (`u64` entity, then a spawn record) |
//! | `ae_pages_alloc(bytes: u32) -> u32` | pages of the runtime's pool for the guest heap (`ae-sdk`'s allocator): their address, 0 when there are none |
//! | `ae_pages_free(addr: u32, bytes: u32)` | give pages from `ae_pages_alloc` back (traps on pages the heap does not hold) |
//! | `ae_sbrk(increment: i32) -> u32` | wasi-libc's own malloc's break, in a small fixed region |
//! | `wasi_snapshot_preview1::sched_yield()` | yield the thread (the guest heap's lock waits with it) |
//!
//! A despawn takes the entity's descendants with it.
//!
//! Spawn record (little-endian): `u32 count, u32 reserved`, then `count`
//! entries of `u64 component, u32 len, u32 reserved, len bytes padded to 8`.
//! Every command is recorded under the current work range's key and takes
//! effect when the system's commands are merged.
//!
//! Component and stream ids are the schema's stable ids, which are the ECS's
//! ids too. With [`SchemaTables`] (modules built with the SDK) the host
//! checks each id is declared and each value's size; without them, ids pass
//! through unchecked.

use crate::command::{Command, CommandBuffer};
use crate::host::{HostPlugin, SpatialIndex, StreamAnswers};
use ae_store::backend::World;
use ae_store::{ComponentId, EntityId};
use anyhow::{Context, Result, bail, ensure};
use std::collections::BTreeMap;
use std::sync::Arc;
use wasmtime::{Caller, Linker, SharedMemory};

pub use ae_wasm::guest::{GuestHeap, GuestPages, OUTPUT_BYTES, read_guest, sched_yields};
use ae_wasm::guest::{GuestIo, GuestView};

pub const MAX_SPAWN_COMPONENTS: usize = 32;
pub const MAX_COMPONENT_BYTES: usize = 4096;

/// Host plugins by the query ops they answer (`ae_query`).
#[derive(Clone, Default)]
pub struct Queries(pub BTreeMap<u64, Arc<dyn HostPlugin>>);

impl std::fmt::Debug for Queries {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_set().entries(self.0.keys().map(|k| format!("{k:#x}"))).finish()
    }
}

/// A tick's stream answers by op (stream host systems',
/// `HostCtx::answer_streams`).
#[derive(Clone, Default)]
pub struct StreamQueries(pub BTreeMap<u64, Arc<dyn StreamAnswers>>);

impl std::fmt::Debug for StreamQueries {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_set().entries(self.0.keys().map(|k| format!("{k:#x}"))).finish()
    }
}

/// Query input and output limit, bytes.
pub const MAX_QUERY_BYTES: usize = ae_abi::query::MAX_BYTES;

/// What the host checks a module's calls against: the schema's components
/// and streams with their sizes, each system's emitted streams, the host
/// plugins' names and query ops.
#[derive(Clone, Debug, Default)]
pub struct SchemaTables {
    /// Component id -> value size.
    pub components: BTreeMap<u64, usize>,
    /// Event stream id -> event size.
    pub streams: BTreeMap<u64, usize>,
    /// Streams each system (by schedule position) declared in `emits`.
    pub emits: Vec<Vec<u64>>,
    /// `(scope, name)` -> value, from the host plugins (`ae_lookup`).
    pub names: BTreeMap<(u64, u64), u32>,
    pub queries: Queries,
}

impl SchemaTables {
    /// `id` as a declared component whose values are `len` bytes.
    pub(crate) fn component(&self, id: u64, len: Option<usize>) -> Result<ComponentId> {
        let &size = self
            .components
            .get(&id)
            .with_context(|| format!("unknown component id {id:#x}"))?;
        if let Some(len) = len {
            ensure!(len == size, "component {id:#x} is {size} bytes, got {len}");
        }
        Ok(ComponentId(id))
    }
}

/// A world pointer carried into the workers: read only between the sync
/// points, by workers of one batch (see `WorkerCtx::world`).
#[derive(Clone, Copy, Debug)]
pub struct WorldPtr(pub *const World);

// SAFETY: the pointer is valid for the batch's whole run, and every use is a
// read (`World::get_component`, which takes `&World`) between sync points;
// no worker mutates the world.
unsafe impl Send for WorldPtr {}
unsafe impl Sync for WorldPtr {}

impl WorldPtr {
    /// # Safety
    ///
    /// Only during the batch the pointer was made for.
    pub(crate) unsafe fn get<'w>(self) -> &'w World {
        unsafe { &*self.0 }
    }
}

/// Store data of one sim worker instance.
pub struct WorkerCtx {
    /// The sim's memory, as this worker's host calls check ranges in it.
    pub memory: GuestView,
    pub commands: CommandBuffer,
    pub ids: Option<Arc<SchemaTables>>,
    /// The spatial index of the current batch, if a host system built one.
    pub spatial: Option<Arc<SpatialIndex>>,
    /// The world of the current batch (read-only: structural changes wait
    /// for the layer's sync point), for `ae_get`.
    pub world: Option<WorldPtr>,
    /// The running system's `get` list (stable component ids).
    pub gets: [u64; ae_abi::MAX_GETS],
    pub get_count: u32,
    hits: Vec<u32>,
    /// The region `ae_sbrk` hands out to wasi-libc's malloc (`None`: it
    /// fails).
    pub heap: Option<Arc<GuestHeap>>,
    /// The pool pages the guest heap takes (`None`: `ae_pages_alloc` fails).
    pub pages: Option<Arc<GuestPages>>,
    /// What the guest wrote to stdout and stderr during the current call
    /// (a panic or out-of-memory message), at most [`OUTPUT_BYTES`]; the
    /// crew clears it before each call and adds it to a trap's error.
    pub output: Vec<u8>,
    /// Index of the work range being run (set before each call).
    pub range: u32,
    /// Set while a stream system runs: its observer and requests.
    pub stream: Option<StreamCtx>,
}

/// What a stream system asks the host to copy into the render world, in
/// the order asked.
#[derive(Clone, Debug, PartialEq)]
pub enum StreamRequest {
    /// One row the system made: `entity` with these component values.
    Row {
        entity: u64,
        values: Vec<(ComponentId, Vec<u8>)>,
    },
}

/// The render world frame a stream run fills, for `ae_stream_submit`: valid
/// while `Runtime::stream` waits for the stream system's run (one worker,
/// serially), which is the only time a worker holds it.
#[derive(Clone, Copy, Debug)]
pub struct FramePtr(pub *mut ae_store::render::Frame<'static>);

// SAFETY: see the type: one worker uses it while its owner waits.
unsafe impl Send for FramePtr {}
unsafe impl Sync for FramePtr {}

/// A stream system's run: the observer it streams for and its requests.
#[derive(Debug)]
pub struct StreamCtx {
    pub observer: u32,
    pub requests: Vec<StreamRequest>,
    /// Rows its `ae_stream_submit`s put in the frame.
    pub rows: usize,
    pub frame: FramePtr,
    /// The tick's stream answers (`ae_query`).
    pub answers: Arc<StreamQueries>,
    /// The process's channels (`ae_store::channel`), for `ae_channel_begin`.
    pub channels: ae_store::channel::Channels,
    /// The channel turn the system holds, between `ae_channel_begin` and
    /// `ae_channel_commit` (the worker releases one left open).
    pub turn: Option<ChannelTurn>,
}

/// A stream system's turn on a channel: the bytes `ae_channel_read` hands
/// over (the outbox's length as a `u32`, the outbox, the shared buffer).
#[derive(Debug)]
pub struct ChannelTurn {
    pub channel: Arc<ae_store::channel::Channel>,
    pub staged: Vec<u8>,
}

/// The most bytes one channel send may carry.
pub const MAX_SEND_BYTES: usize = ae_abi::channel::MAX_SEND_BYTES;

impl GuestIo for WorkerCtx {
    fn memory(&self) -> &SharedMemory {
        self.memory.shared()
    }
    fn heap(&self) -> Option<&GuestHeap> {
        self.heap.as_deref()
    }
    fn pages(&self) -> Option<&GuestPages> {
        self.pages.as_deref()
    }
    fn output(&mut self) -> &mut Vec<u8> {
        &mut self.output
    }
}

impl WorkerCtx {
    pub fn new(memory: SharedMemory) -> Self {
        Self {
            memory: GuestView::new(memory),
            commands: CommandBuffer::default(),
            ids: None,
            spatial: None,
            world: None,
            gets: [0; ae_abi::MAX_GETS],
            get_count: 0,
            hits: Vec::new(),
            heap: None,
            pages: None,
            output: Vec::new(),
            range: 0,
            stream: None,
        }
    }

    pub fn with_ids(memory: SharedMemory, ids: Arc<SchemaTables>) -> Self {
        Self {
            ids: Some(ids),
            ..Self::new(memory)
        }
    }

    fn component(&self, id: u64, len: Option<usize>) -> Result<ComponentId> {
        match &self.ids {
            Some(map) => map.component(id, len),
            None => Ok(ComponentId(id)),
        }
    }
}

pub fn parse_spawn(record: &[u8]) -> Result<Vec<(ComponentId, Vec<u8>)>> {
    let word = |at: usize| -> Result<u32> {
        let bytes = record
            .get(at..at + 4)
            .ok_or_else(|| anyhow::anyhow!("spawn record truncated"))?;
        Ok(u32::from_le_bytes(bytes.try_into().unwrap()))
    };
    let count = word(0)? as usize;
    ensure!(
        count > 0 && count <= MAX_SPAWN_COMPONENTS,
        "spawn record has {count} components (1..={MAX_SPAWN_COMPONENTS})"
    );
    let mut at = 8;
    let mut components = Vec::with_capacity(count);
    for _ in 0..count {
        let component = word(at)? as u64 | (word(at + 4)? as u64) << 32;
        let len = word(at + 8)? as usize;
        ensure!(len <= MAX_COMPONENT_BYTES, "spawn component of {len} bytes");
        let data = record
            .get(at + 16..at + 16 + len)
            .ok_or_else(|| anyhow::anyhow!("spawn record truncated"))?;
        components.push((ComponentId(component), data.to_vec()));
        at += 16 + len.next_multiple_of(8);
    }
    ensure!(
        at == record.len(),
        "spawn record has {} trailing bytes",
        record.len().saturating_sub(at)
    );
    components.sort_by_key(|(c, _)| *c);
    if components.windows(2).any(|w| w[0].0 == w[1].0) {
        bail!("spawn record lists a component twice");
    }
    Ok(components)
}

fn trap(error: anyhow::Error) -> wasmtime::Error {
    wasmtime::Error::msg(format!("{error:#}"))
}

/// Define the command imports.
pub fn link(linker: &mut Linker<WorkerCtx>) -> Result<()> {
    linker.func_wrap(
        "env",
        "ae_spawn",
        |mut caller: Caller<'_, WorkerCtx>, ptr: u32, len: u32| -> wasmtime::Result<()> {
            let mut run = || -> Result<()> {
                ensure!(
                    len as usize <= 16 + MAX_SPAWN_COMPONENTS * (16 + MAX_COMPONENT_BYTES),
                    "spawn record too large"
                );
                let record = caller.data().memory.read(ptr, len as usize)?;
                let mut components = parse_spawn(&record)?;
                if caller.data().ids.is_some() {
                    for (component, data) in &mut components {
                        *component = caller.data().component(component.0, Some(data.len()))?;
                    }
                    components.sort_by_key(|(c, _)| *c);
                }
                caller.data_mut().commands.push(Command::Spawn(components))
            };
            run().map_err(trap)
        },
    )?;
    linker.func_wrap(
        "env",
        "ae_spawn_child",
        |mut caller: Caller<'_, WorkerCtx>, parent: u64, ptr: u32, len: u32| -> wasmtime::Result<()> {
            let mut run = || -> Result<()> {
                ensure!(
                    len as usize <= 16 + MAX_SPAWN_COMPONENTS * (16 + MAX_COMPONENT_BYTES),
                    "spawn record too large"
                );
                let record = caller.data().memory.read(ptr, len as usize)?;
                let mut components = parse_spawn(&record)?;
                if caller.data().ids.is_some() {
                    for (component, data) in &mut components {
                        *component = caller.data().component(component.0, Some(data.len()))?;
                    }
                    components.sort_by_key(|(c, _)| *c);
                }
                caller
                    .data_mut()
                    .commands
                    .push(Command::SpawnChild(EntityId(parent), components))
            };
            run().map_err(trap)
        },
    )?;
    linker.func_wrap(
        "env",
        "ae_set_parent",
        |mut caller: Caller<'_, WorkerCtx>, child: u64, parent: u64| -> wasmtime::Result<()> {
            caller
                .data_mut()
                .commands
                .push(Command::SetParent(EntityId(child), EntityId(parent)))
                .map_err(trap)
        },
    )?;
    linker.func_wrap(
        "env",
        "ae_parent",
        |caller: Caller<'_, WorkerCtx>, entity: u64| -> wasmtime::Result<u64> {
            let run = || -> Result<u64> {
                let world = caller.data().world.context("`ae_parent` outside a system call")?;
                // SAFETY: `ctx.world` is set only while its batch runs.
                let world = unsafe { world.get() };
                Ok(world.parent(EntityId(entity)).map_or(0, |p| p.0))
            };
            run().map_err(trap)
        },
    )?;
    linker.func_wrap(
        "env",
        "ae_children",
        |caller: Caller<'_, WorkerCtx>, entity: u64, out: u32, cap: u32| -> wasmtime::Result<u32> {
            let run = || -> Result<u32> {
                let ctx = caller.data();
                let world = ctx.world.context("`ae_children` outside a system call")?;
                // SAFETY: `ctx.world` is set only while its batch runs.
                let world = unsafe { world.get() };
                let mut children = Vec::new();
                world.children(EntityId(entity), &mut children);
                let n = children.len().min(cap as usize);
                let dst = ctx.memory.range(out, 8 * n).context("children output")?;
                // The output buffer is the calling system's own memory.
                for (k, c) in children[..n].iter().enumerate() {
                    unsafe { std::ptr::copy_nonoverlapping(c.0.to_le_bytes().as_ptr(), dst.add(8 * k), 8) };
                }
                Ok(children.len() as u32)
            };
            run().map_err(trap)
        },
    )?;
    linker.func_wrap(
        "env",
        "ae_despawn",
        |mut caller: Caller<'_, WorkerCtx>, entity: u64| -> wasmtime::Result<()> {
            caller
                .data_mut()
                .commands
                .push(Command::Despawn(EntityId(entity)))
                .map_err(trap)
        },
    )?;
    linker.func_wrap(
        "env",
        "ae_add",
        |mut caller: Caller<'_, WorkerCtx>, entity: u64, component: u64, ptr: u32, len: u32| -> wasmtime::Result<()> {
            let mut run = || -> Result<()> {
                ensure!(len as usize <= MAX_COMPONENT_BYTES, "component of {len} bytes");
                let data = caller.data().memory.read(ptr, len as usize)?;
                let component = caller.data().component(component, Some(data.len()))?;
                caller
                    .data_mut()
                    .commands
                    .push(Command::Add(EntityId(entity), component, data))
            };
            run().map_err(trap)
        },
    )?;
    linker.func_wrap(
        "env",
        "ae_remove",
        |mut caller: Caller<'_, WorkerCtx>, entity: u64, component: u64| -> wasmtime::Result<()> {
            let mut run = || -> Result<()> {
                let component = caller.data().component(component, None)?;
                caller
                    .data_mut()
                    .commands
                    .push(Command::Remove(EntityId(entity), component))
            };
            run().map_err(trap)
        },
    )?;
    linker.func_wrap(
        "env",
        "ae_emit",
        |mut caller: Caller<'_, WorkerCtx>, stream: u64, ptr: u32, len: u32| -> wasmtime::Result<()> {
            let mut run = || -> Result<()> {
                let size = caller.data().ids.as_ref().and_then(|m| m.streams.get(&stream).copied());
                let size = size.with_context(|| format!("unknown event stream {stream:#x}"))?;
                ensure!(
                    (len as usize).is_multiple_of(size),
                    "an event of stream {stream:#x} is {size} bytes, got {len}"
                );
                let system = caller
                    .data()
                    .commands
                    .current_system()
                    .context("event emitted outside a system call")?;
                let declared = caller
                    .data()
                    .ids
                    .as_ref()
                    .is_some_and(|m| m.emits.get(system as usize).is_some_and(|e| e.contains(&stream)));
                ensure!(
                    declared,
                    "system at position {system} emits stream {stream:#x} without declaring it in `emits`"
                );
                let ctx = caller.data_mut();
                let src = ctx.memory.range(ptr, len as usize).context("emitted events")?;
                // SAFETY: in bounds, and the calling system's own memory,
                // which nothing else writes during the call.
                let bytes = unsafe { std::slice::from_raw_parts(src, len as usize) };
                ctx.commands.push_events(stream, len / size as u32, bytes)
            };
            run().map_err(trap)
        },
    )?;
    linker.func_wrap(
        "env",
        "ae_spatial_radius",
        |mut caller: Caller<'_, WorkerCtx>, x: f32, y: f32, r: f32, out: u32, cap: u32| -> wasmtime::Result<u32> {
            let mut run = || -> Result<u32> {
                let ctx = caller.data_mut();
                let index = ctx
                    .spatial
                    .clone()
                    .context("no spatial index: schedule `host(spatial)` before querying it")?;
                ensure!(
                    r.is_finite() && r >= 0.0 && x.is_finite() && y.is_finite(),
                    "bad spatial query ({x}, {y}, r {r})"
                );
                index.grid.radius_one(ae_spatial::Circle { x, y, r }, &mut ctx.hits);
                let n = ctx.hits.len().min(cap as usize);
                let dst = ctx.memory.range(out, n * 8).context("spatial query output")?;
                // The output buffer is the calling system's own memory.
                for (k, &item) in ctx.hits[..n].iter().enumerate() {
                    unsafe {
                        dst.add(k * 8)
                            .cast::<u64>()
                            .write_unaligned(index.entities[item as usize])
                    };
                }
                Ok(ctx.hits.len() as u32)
            };
            run().map_err(trap)
        },
    )?;
    linker.func_wrap(
        "env",
        "ae_lookup",
        |caller: Caller<'_, WorkerCtx>, scope: u64, name: u64| -> u32 {
            caller
                .data()
                .ids
                .as_ref()
                .and_then(|m| m.names.get(&(scope, name)).copied())
                .unwrap_or(u32::MAX)
        },
    )?;
    linker.func_wrap(
        "env",
        "ae_get",
        |caller: Caller<'_, WorkerCtx>, entity: u64, component: u64, out: u32, len: u32| -> wasmtime::Result<u32> {
            let run = || -> Result<u32> {
                let ctx = caller.data();
                let id = ctx.component(component, Some(len as usize))?;
                ensure!(
                    ctx.gets[..ctx.get_count as usize].contains(&component),
                    "system gets component {component:#x} without declaring it in `get`"
                );
                let world = ctx.world.context("`ae_get` outside a system call")?;
                // SAFETY: `ctx.world` is set only while its batch runs.
                let world = unsafe { world.get() };
                let Some(src) = world.get_component(EntityId(entity), id) else {
                    return Ok(0);
                };
                let dst = ctx.memory.range(out, len as usize).context("get output")?;
                // The output buffer is the calling system's own memory; the
                // source is its column (guest memory), which nothing writes
                // structurally until the layer's sync point.
                unsafe { std::ptr::copy_nonoverlapping(src, dst, len as usize) };
                Ok(1)
            };
            run().map_err(trap)
        },
    )?;
    linker.func_wrap(
        "env",
        "ae_query",
        |caller: Caller<'_, WorkerCtx>,
         op: u64,
         input: u32,
         input_len: u32,
         out: u32,
         out_len: u32|
         -> wasmtime::Result<u32> {
            let run = || -> Result<u32> {
                let ctx = caller.data();
                // A stream system's answers first: only it may ask them.
                // Then the spatial index's (this batch's build), then the
                // plugins'.
                let answer = ctx.stream.as_ref().and_then(|s| s.answers.0.get(&op)).or_else(|| {
                    ctx.spatial
                        .as_ref()
                        .filter(|index| index.ops.contains(&op))
                        .and_then(|index| index.answers.as_ref())
                });
                let plugin = ctx.ids.as_ref().and_then(|m| m.queries.0.get(&op));
                if answer.is_none() && plugin.is_none() {
                    return Ok(ae_abi::query::MISSING);
                }
                ensure!(
                    input_len as usize <= MAX_QUERY_BYTES && out_len as usize <= MAX_QUERY_BYTES,
                    "query of {input_len} -> {out_len} bytes"
                );
                let data = ctx.memory.read(input, input_len as usize)?;
                let mut result = vec![0u8; out_len as usize];
                let n = match (answer, plugin) {
                    (Some(answer), _) => answer.answer(op, &data, &mut result)?,
                    (None, Some(plugin)) => plugin.query(op, &data, &mut result)?,
                    (None, None) => unreachable!(),
                };
                ensure!(n <= result.len(), "query {op:#x} wrote past its output");
                let dst = ctx.memory.range(out, n).context("query output")?;
                // The output buffer is the calling system's own memory.
                unsafe { std::ptr::copy_nonoverlapping(result.as_ptr(), dst, n) };
                Ok(n as u32)
            };
            run().map_err(trap)
        },
    )?;
    // Stream systems (`Mode::Stream`) only.
    fn streaming<'a>(caller: &'a mut Caller<'_, WorkerCtx>) -> Result<(&'a mut StreamCtx, u32)> {
        let ctx = caller.data_mut();
        let range = ctx.range;
        let stream = ctx.stream.as_mut().context("only a stream system may stream")?;
        Ok((stream, range))
    }
    linker.func_wrap(
        "env",
        "ae_stream_observer",
        |mut caller: Caller<'_, WorkerCtx>| -> wasmtime::Result<u32> {
            streaming(&mut caller).map(|(s, _)| s.observer).map_err(trap)
        },
    )?;
    linker.func_wrap(
        "env",
        "ae_stream_submit",
        |mut caller: Caller<'_, WorkerCtx>, ptr: u32, len: u32| -> wasmtime::Result<()> {
            let record = caller.data().memory.read(ptr, len as usize).map_err(trap)?;
            let memory = caller.data().memory.shared().clone();
            // SAFETY: `ctx.world` is set only while its batch runs.
            let world = caller.data().world.map(|w| unsafe { w.get() });
            let (stream, _) = streaming(&mut caller).map_err(trap)?;
            // SAFETY: `FramePtr`'s promise: the frame is ours for the run.
            let frame = unsafe { &mut *stream.frame.0 };
            // SAFETY: the sim's memory, which nothing writes during a
            // stream run.
            let sim = unsafe { std::slice::from_raw_parts(memory.data().as_ptr() as *const u8, memory.data_size()) };
            // The rows' parents in the sim go with them (only when the sim
            // has any links).
            let world = world.filter(|w| w.has_links());
            let mut ids = world.map(|_| Vec::new());
            stream.rows += submit(frame, sim, &record, ids.as_mut()).map_err(trap)?;
            if let (Some(world), Some(ids)) = (world, ids) {
                let mut links = Vec::new();
                world.parents_of(&ids, &mut links);
                frame.link(&links);
            }
            Ok(())
        },
    )?;
    linker.func_wrap(
        "env",
        "ae_stream_row",
        |mut caller: Caller<'_, WorkerCtx>, ptr: u32, len: u32| -> wasmtime::Result<()> {
            let run = || -> Result<StreamRequest> {
                let record = caller.data().memory.read(ptr, len as usize)?;
                ensure!(record.len() >= 8, "stream row record truncated");
                let entity = u64::from_le_bytes(record[..8].try_into().unwrap());
                Ok(StreamRequest::Row {
                    entity,
                    values: parse_spawn(&record[8..])?,
                })
            };
            let request = run().map_err(trap)?;
            let (stream, _) = streaming(&mut caller).map_err(trap)?;
            stream.requests.push(request);
            Ok(())
        },
    )?;
    link_channels(linker)?;
    ae_wasm::guest::link_io(linker)?;
    Ok(())
}

/// The channel imports (`ae_abi::channel`): `ae_channel_send` from systems
/// in the tick; `ae_channel_begin`, `ae_channel_read`, `ae_channel_commit`
/// and `ae_channel_release` from stream systems.
fn link_channels(linker: &mut Linker<WorkerCtx>) -> Result<()> {
    use ae_store::channel::Side;
    linker.func_wrap(
        "env",
        "ae_channel_send",
        |mut caller: Caller<'_, WorkerCtx>, channel: u64, ptr: u32, len: u32| -> wasmtime::Result<()> {
            let mut run = || -> Result<()> {
                ensure!(
                    caller.data().stream.is_none(),
                    "a stream system sent on a channel; a stream system only reads"
                );
                ensure!(len as usize <= MAX_SEND_BYTES, "a channel send of {len} bytes");
                let data = caller.data().memory.read(ptr, len as usize)?;
                caller.data_mut().commands.push_send(channel, data)
            };
            run().map_err(trap)
        },
    )?;
    linker.func_wrap(
        "env",
        "ae_channel_begin",
        |mut caller: Caller<'_, WorkerCtx>, channel: u64| -> wasmtime::Result<u32> {
            let mut run = || -> Result<u32> {
                let stream = caller
                    .data_mut()
                    .stream
                    .as_mut()
                    .context("only a stream system takes a channel turn")?;
                ensure!(stream.turn.is_none(), "a channel turn is already open");
                let Some(c) = stream.channels.get(channel) else {
                    return Ok(ae_abi::channel::MISSING);
                };
                let turn = c.begin(Side::Sim);
                let mut staged = Vec::with_capacity(4 + turn.sent.len() + turn.shared.len());
                staged.extend_from_slice(&(turn.sent.len() as u32).to_le_bytes());
                staged.extend_from_slice(&turn.sent);
                staged.extend_from_slice(&turn.shared);
                let n = staged.len() as u32;
                stream.turn = Some(ChannelTurn { channel: c, staged });
                Ok(n)
            };
            run().map_err(trap)
        },
    )?;
    linker.func_wrap(
        "env",
        "ae_channel_read",
        |caller: Caller<'_, WorkerCtx>, out: u32| -> wasmtime::Result<()> {
            let run = || -> Result<()> {
                let ctx = caller.data();
                let turn = ctx
                    .stream
                    .as_ref()
                    .and_then(|s| s.turn.as_ref())
                    .context("no channel turn to read")?;
                let dst = ctx
                    .memory
                    .range(out, turn.staged.len())
                    .context("channel read output")?;
                // The output buffer is the calling system's own memory.
                unsafe { std::ptr::copy_nonoverlapping(turn.staged.as_ptr(), dst, turn.staged.len()) };
                Ok(())
            };
            run().map_err(trap)
        },
    )?;
    linker.func_wrap(
        "env",
        "ae_channel_commit",
        |mut caller: Caller<'_, WorkerCtx>, ptr: u32, len: u32| -> wasmtime::Result<()> {
            let mut run = || -> Result<()> {
                let shared = caller.data().memory.read(ptr, len as usize)?;
                let turn = caller
                    .data_mut()
                    .stream
                    .as_mut()
                    .and_then(|s| s.turn.take())
                    .context("no channel turn to commit")?;
                ensure!(turn.channel.commit(Side::Sim, shared), "the channel turn was lost");
                Ok(())
            };
            run().map_err(trap)
        },
    )?;
    linker.func_wrap(
        "env",
        "ae_channel_release",
        |mut caller: Caller<'_, WorkerCtx>| -> wasmtime::Result<()> {
            if let Some(turn) = caller.data_mut().stream.as_mut().and_then(|s| s.turn.take()) {
                turn.channel.release(Side::Sim);
            }
            Ok(())
        },
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sbrk_stays_inside_the_heap_region() {
        let heap = GuestHeap::new(0x11_0000, 0x20_0000);
        assert_eq!(heap.sbrk(0), 0x11_0000, "0 asks for the break");
        assert_eq!(heap.sbrk(0x1_0000), 0x11_0000);
        assert_eq!(heap.sbrk(0), 0x12_0000);
        assert_eq!(heap.sbrk(0xF_0000), u32::MAX, "past the end");
        assert_eq!(heap.sbrk(0xE_0000), 0x12_0000, "up to the end exactly");
        assert_eq!(heap.sbrk(1), u32::MAX);
        assert_eq!(heap.sbrk(-0x20_0000), u32::MAX, "below the start");
        assert_eq!(heap.sbrk(i32::MIN), u32::MAX);
        assert_eq!(heap.sbrk(-0x8_0000), 0x20_0000, "shrinking");
        assert_eq!(heap.brk(), 0x18_0000);
        let top = GuestHeap::new(0xFFFF_0000, u32::MAX);
        assert_eq!(top.sbrk(i32::MAX), u32::MAX, "no wrap past 4 GiB");
    }

    fn record(entries: &[(u64, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        for (component, data) in entries {
            out.extend_from_slice(&component.to_le_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(data);
            out.resize(out.len().next_multiple_of(8), 0);
        }
        out
    }

    #[test]
    fn spawn_records_parse_and_sort() {
        let parsed = parse_spawn(&record(&[(9, &[1, 2, 3]), (4, &[7; 8])])).unwrap();
        assert_eq!(
            parsed,
            vec![(ComponentId(4), vec![7; 8]), (ComponentId(9), vec![1, 2, 3])]
        );
    }

    #[test]
    fn malformed_spawn_records_are_rejected() {
        let good = record(&[(9, &[1, 2, 3])]);
        assert!(parse_spawn(&good[..good.len() - 1]).is_err(), "truncated");
        let mut long = good.clone();
        long.extend_from_slice(&[0; 8]);
        assert!(parse_spawn(&long).is_err(), "trailing bytes");
        assert!(
            parse_spawn(&record(&[(9, &[1]), (9, &[2])])).is_err(),
            "duplicate component"
        );
        assert!(parse_spawn(&record(&[])).is_err(), "no components");
    }
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

/// Carry out one `ae_stream_submit` batch (`ae_abi::stream`) into `frame`:
/// per reservation, reserve its rows, check and run its copies from the
/// sim's memory `sim`, check that they cover every row of every column
/// once, and commit. A bad batch is an error; reservations before the bad
/// one stay. Rows committed; with `ids`, their entity ids appended to it.
pub(crate) fn submit(
    frame: &mut ae_store::render::Frame<'_>,
    sim: &[u8],
    record: &[u8],
    mut ids_out: Option<&mut Vec<u64>>,
) -> Result<usize> {
    use ae_abi::stream::{Copy, ENTITIES, Reservation, SubmitHeader};
    const HEADER: usize = size_of::<SubmitHeader>();
    const RESERVATION: usize = size_of::<Reservation>();
    const COPY: usize = size_of::<Copy>();
    ensure!(record.len() >= HEADER, "stream batch truncated");
    let (reservations, ids, copies) = (
        u32_at(record, 0) as usize,
        u32_at(record, 4) as usize,
        u32_at(record, 8) as usize,
    );
    let ids_at = HEADER + reservations * RESERVATION;
    let copies_at = ids_at + ids * 8;
    ensure!(
        record.len() == copies_at + copies * COPY,
        "stream batch of {} bytes for {reservations} reservations, {ids} ids, {copies} copies",
        record.len()
    );
    let id = |k: usize| {
        ComponentId(u64::from_le_bytes(
            record[ids_at + k * 8..ids_at + k * 8 + 8].try_into().unwrap(),
        ))
    };
    let copy = |k: usize| {
        let at = copies_at + k * COPY;
        Copy {
            reservation: u32_at(record, at),
            column: u32_at(record, at + 4),
            dst_row: u32_at(record, at + 8),
            rows: u32_at(record, at + 12),
            src: u32_at(record, at + 16),
            reserved: 0,
        }
    };
    // Copies by reservation, in the order given.
    let mut by_reservation = vec![Vec::new(); reservations];
    for k in 0..copies {
        let c = copy(k);
        ensure!(
            (c.reservation as usize) < reservations,
            "copy {k}: reservation {} of {reservations}",
            c.reservation
        );
        by_reservation[c.reservation as usize].push(c);
    }
    let (base, size) = (sim.as_ptr(), sim.len());
    let mut rows = 0;
    for (r, copies) in by_reservation.iter_mut().enumerate() {
        let at = HEADER + r * RESERVATION;
        let (first, count, want) = (
            u32_at(record, at) as usize,
            u32_at(record, at + 4) as usize,
            u32_at(record, at + 8) as usize,
        );
        ensure!(
            first.checked_add(count).is_some_and(|end| end <= ids),
            "reservation {r}: ids {first}+{count} of {ids}"
        );
        if want == 0 {
            ensure!(copies.is_empty(), "reservation {r}: copies into no rows");
            continue;
        }
        let components: Vec<ComponentId> = (first..first + count).map(id).collect();
        let mut reserved = frame
            .reserve(&components, want)
            .with_context(|| format!("reservation {r}"))?;
        // Each column (the ids, then `count` components) must be covered
        // once, rows 0..want with no gap or overlap: checked before any
        // copy.
        copies.sort_by_key(|c| (c.column, c.dst_row));
        let mut columns_seen = 0;
        for group in copies.chunk_by(|a, b| a.column == b.column) {
            let column = group[0].column;
            ensure!(
                column == ENTITIES || (column as usize) < count,
                "reservation {r}: column {column} of {count}"
            );
            let mut row = 0u64;
            for c in group {
                ensure!(
                    c.dst_row as u64 == row,
                    "reservation {r}, column {column}: rows from {} where {row} was next (a gap or an overlap)",
                    c.dst_row
                );
                row += c.rows as u64;
            }
            ensure!(
                row == want as u64,
                "reservation {r}, column {column}: {row} rows written of {want}"
            );
            columns_seen += 1;
        }
        ensure!(
            columns_seen == count + 1,
            "reservation {r}: {columns_seen} columns written of {} (the ids and each component)",
            count + 1
        );
        for c in copies.iter() {
            let column = (c.column != ENTITIES).then_some(c.column as usize);
            let bytes = reserved.size(column)? * c.rows as usize;
            ensure!(
                (c.src as usize).checked_add(bytes).is_some_and(|end| end <= size),
                "reservation {r}: source {:#x}+{bytes} outside the sim's memory",
                c.src
            );
        }
        for c in copies.iter() {
            let column = (c.column != ENTITIES).then_some(c.column as usize);
            // SAFETY: the source is inside `sim` (checked), not W.
            unsafe { reserved.write(column, c.dst_row as usize, base.add(c.src as usize), c.rows as usize) }
                .with_context(|| format!("reservation {r}"))?;
        }
        // SAFETY: every row of every column was written once (checked).
        unsafe { reserved.commit() }.with_context(|| format!("reservation {r}"))?;
        if let Some(out) = ids_out.as_deref_mut() {
            for c in copies.iter().filter(|c| c.column == ENTITIES) {
                let at = c.src as usize;
                let bytes = &sim[at..at + 8 * c.rows as usize];
                out.extend(bytes.as_chunks::<8>().0.iter().map(|b| u64::from_le_bytes(*b)));
            }
        }
        rows += want;
    }
    Ok(rows)
}

#[cfg(test)]
mod submit_tests {
    use super::submit;
    use ae_abi::stream::{Copy, ENTITIES, Reservation, SubmitHeader};
    use ae_store::pages::PagePool;
    use ae_store::render::{RenderComponent, RenderWorld};
    use std::sync::Arc;

    fn record(reservations: &[Reservation], ids: &[u64], copies: &[Copy]) -> Vec<u8> {
        fn put<T>(out: &mut Vec<u8>, v: &[T]) {
            out.extend_from_slice(unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), size_of_val(v)) });
        }
        let mut out = Vec::new();
        put(
            &mut out,
            &[SubmitHeader {
                reservations: reservations.len() as u32,
                ids: ids.len() as u32,
                copies: copies.len() as u32,
                reserved: 0,
            }],
        );
        put(&mut out, reservations);
        put(&mut out, ids);
        put(&mut out, copies);
        out
    }

    fn copy(column: u32, dst_row: u32, rows: u32, src: u32) -> Copy {
        Copy {
            reservation: 0,
            column,
            dst_row,
            rows,
            src,
            reserved: 0,
        }
    }

    /// A batch fills its rows exactly; a gap, an overlap, a missing column,
    /// a source outside the sim's memory or a bad id is an error and shows
    /// nothing.
    #[test]
    fn a_batch_copies_exactly_or_not_at_all() {
        const HP: u64 = 0x20;
        let world = Arc::new(
            RenderWorld::new(
                Box::new(Arc::new(PagePool::reserved(16 << 20))),
                &[RenderComponent {
                    name: "Hp".into(),
                    id: HP,
                    size: 4,
                    align: 4,
                }],
            )
            .unwrap(),
        );
        let mut writer = world.writer().unwrap();
        // The "sim memory": ids 1..=4 at 0, hp 10, 20, 30, 40 at 32.
        let mut sim = Vec::new();
        for e in 1..=4u64 {
            sim.extend_from_slice(&e.to_le_bytes());
        }
        for hp in [10u32, 20, 30, 40] {
            sim.extend_from_slice(&hp.to_le_bytes());
        }
        // Zeros at 48.
        sim.extend_from_slice(&[0; 32]);
        let reservation = |rows| Reservation {
            first_id: 0,
            id_count: 1,
            rows,
            reserved: 0,
        };
        let bad = [
            // A gap in the ids.
            vec![copy(ENTITIES, 0, 1, 0), copy(ENTITIES, 2, 2, 16), copy(0, 0, 4, 32)],
            // An overlap.
            vec![copy(ENTITIES, 0, 4, 0), copy(0, 0, 3, 32), copy(0, 2, 2, 40)],
            // No hp column.
            vec![copy(ENTITIES, 0, 4, 0)],
            // A source past the memory.
            vec![copy(ENTITIES, 0, 4, 0), copy(0, 0, 4, 76)],
            // A column the reservation lacks.
            vec![copy(ENTITIES, 0, 4, 0), copy(0, 0, 4, 32), copy(1, 0, 4, 32)],
            // Entity id 0 (the zeros).
            vec![copy(ENTITIES, 0, 1, 0), copy(ENTITIES, 1, 3, 48), copy(0, 0, 4, 32)],
        ];
        for (k, copies) in bad.iter().enumerate() {
            let mut frame = writer.begin();
            let r = record(&[reservation(4)], &[HP], copies);
            assert!(submit(&mut frame, &sim, &r, None).is_err(), "bad batch {k} was taken");
            assert_eq!(frame.rows(), 0, "bad batch {k} left rows");
        }
        // Two copies for the ids (rows 0..2, 2..4), one for the hp.
        let mut frame = writer.begin();
        let good = record(
            &[reservation(4)],
            &[HP],
            &[copy(0, 0, 4, 32), copy(ENTITIES, 2, 2, 16), copy(ENTITIES, 0, 2, 0)],
        );
        assert_eq!(submit(&mut frame, &sim, &good, None).unwrap(), 4);
        frame.publish(1);
        let mut reader = world.reader().unwrap();
        let view = reader.acquire().unwrap();
        let q = world.query(&[ae_store::ComponentId(HP)]).unwrap();
        let mut got = Vec::new();
        for c in view.chunks(q, &[ae_store::ComponentId(HP)]).unwrap() {
            let ids = unsafe { std::slice::from_raw_parts(c.entities, c.rows) };
            let hp = unsafe { std::slice::from_raw_parts(c.columns[0].cast::<u32>(), c.rows) };
            got.extend(ids.iter().copied().zip(hp.iter().copied()));
        }
        got.sort_unstable();
        assert_eq!(got, [(1, 10), (2, 20), (3, 30), (4, 40)]);
    }
}
