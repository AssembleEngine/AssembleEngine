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
//! | `ae_stream_submit(record: u32, len: u32)` | a stream system: rows for the render world, copied from guest memory (`ae_abi::stream`, [`crate::stream`]): the system's own values at once, the sim's columns once every range ran; the range's archetype table is at `RunDesc::stream_table` |
//! | `ae_stream_row(record: u32, len: u32)` | a stream system: a row it made (`u64` entity, then a spawn record) |
//! | `ae_set_single(component: u64, data: u32, len: u32)` | set the world's singleton (a command, as `ae_add`) |
//! | `ae_stream_single(component: u64, data: u32, len: u32)` | a stream system: the frame's value of a singleton |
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
use crate::stream::{self, Part};
use ae_store::backend::{Reading, World};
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
    /// Singleton id -> value size.
    pub singles: BTreeMap<u64, usize>,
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
            .with_context(|| match self.singles.contains_key(&id) {
                true => format!("{id:#x} is a singleton, which no entity has"),
                false => format!("unknown component id {id:#x}"),
            })?;
        if let Some(len) = len {
            ensure!(len == size, "component {id:#x} is {size} bytes, got {len}");
        }
        Ok(ComponentId(id))
    }

    /// `id` as a declared singleton whose value is `len` bytes.
    fn single(&self, id: u64, len: usize) -> Result<ComponentId> {
        let size = self.singles.get(&id).with_context(|| format!("no singleton {id:#x}"))?;
        ensure!(len == *size, "singleton {id:#x} is {size} bytes, got {len}");
        Ok(ComponentId(id))
    }
}

/// A world pointer carried into the workers: read only between the sync
/// points, by workers of one batch (see `WorkerCtx::world`).
#[derive(Clone, Copy, Debug)]
pub struct WorldPtr(pub *const World);

// SAFETY: the pointer is valid for the batch's whole run, and every use is a
// read (through `&World`) between sync points; no worker mutates the world.
unsafe impl Send for WorldPtr {}
unsafe impl Sync for WorldPtr {}

impl WorldPtr {
    /// # Safety
    ///
    /// Only during the batch the pointer was made for.
    pub(crate) unsafe fn get<'w>(self) -> &'w World {
        unsafe { &*self.0 }
    }

    /// The world held for a worker's whole batch: its lookups
    /// (`ae_get`, `ae_parent`) are many, and holding the world for each
    /// made the workers wait on each other.
    ///
    /// # Safety
    ///
    /// As [`Self::get`]; dropped before the batch ends.
    pub(crate) unsafe fn hold(self) -> HeldWorld {
        HeldWorld(unsafe { self.get() }.reading())
    }
}

/// [`WorldPtr::hold`]: a worker's, from the start of its batch to the end.
pub struct HeldWorld(Reading<'static>);

// SAFETY: it only reads the world (as `WorldPtr`), and its count of readers
// is atomic; the worker that holds it is moved between threads only while it
// holds none.
unsafe impl Send for HeldWorld {}

impl std::ops::Deref for HeldWorld {
    type Target = Reading<'static>;

    fn deref(&self) -> &Reading<'static> {
        &self.0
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
    /// for the layer's sync point), for `ae_get`, `ae_parent` and the rest.
    pub world: Option<HeldWorld>,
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
    /// Set while stream systems run: the observer and their requests.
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
    /// The frame's value of a singleton.
    Single { component: ComponentId, value: Vec<u8> },
}

/// A stream system's call, in the order the frame takes them: the system's
/// schedule position, the range.
pub type StreamKey = (u32, u32);

/// A stream run: the observer it streams for and what the calls asked for.
#[derive(Debug)]
pub struct StreamCtx {
    pub observer: u32,
    /// The running call's key.
    pub key: StreamKey,
    /// Whether the running system is serial: only such a one may take a
    /// channel's turn.
    pub serial: bool,
    /// Where the running range's columns lie in the sim's memory, sorted:
    /// they stay as they are until the run's copies are done.
    pub columns: Vec<std::ops::Range<usize>>,
    pub requests: Vec<(StreamKey, StreamRequest)>,
    /// The `ae_stream_submit`s' copies.
    pub parts: Vec<(StreamKey, Part)>,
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
                let world = caller.data().world.as_ref();
                let world = world.context("`ae_parent` outside a system call")?;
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
                let world = ctx.world.as_ref().context("`ae_children` outside a system call")?;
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
    /// A singleton's value as the guest hands it over.
    fn single_at(ctx: &WorkerCtx, id: u64, ptr: u32, len: u32) -> Result<(ComponentId, Vec<u8>)> {
        let ids = ctx
            .ids
            .as_ref()
            .context("a module without a schema has no singletons")?;
        Ok((ids.single(id, len as usize)?, ctx.memory.read(ptr, len as usize)?))
    }
    linker.func_wrap(
        "env",
        ae_abi::imports::SET_SINGLE,
        |mut caller: Caller<'_, WorkerCtx>, component: u64, ptr: u32, len: u32| -> wasmtime::Result<()> {
            let mut run = || -> Result<()> {
                let (component, value) = single_at(caller.data(), component, ptr, len)?;
                let commands = &mut caller.data_mut().commands;
                commands.push(Command::SetSingle(component, value))
            };
            run().map_err(trap)
        },
    )?;
    linker.func_wrap(
        "env",
        ae_abi::imports::STREAM_SINGLE,
        |mut caller: Caller<'_, WorkerCtx>, component: u64, ptr: u32, len: u32| -> wasmtime::Result<()> {
            let mut run = || -> Result<()> {
                let (component, value) = single_at(caller.data(), component, ptr, len)?;
                let stream = caller.data_mut().stream.as_mut();
                let stream = stream.context("only a stream system may stream")?;
                let request = StreamRequest::Single { component, value };
                stream.requests.push((stream.key, request));
                Ok(())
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
                let world = ctx.world.as_ref().context("`ae_get` outside a system call")?;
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
    // Stream systems (`Mode::is_stream`) only.
    fn streaming<'a>(caller: &'a mut Caller<'_, WorkerCtx>) -> Result<&'a mut StreamCtx> {
        let stream = caller.data_mut().stream.as_mut();
        stream.context("only a stream system may stream")
    }
    linker.func_wrap(
        "env",
        "ae_stream_observer",
        |mut caller: Caller<'_, WorkerCtx>| -> wasmtime::Result<u32> {
            streaming(&mut caller).map(|s| s.observer).map_err(trap)
        },
    )?;
    linker.func_wrap(
        "env",
        "ae_stream_submit",
        |mut caller: Caller<'_, WorkerCtx>, ptr: u32, len: u32| -> wasmtime::Result<()> {
            let mut run = || -> Result<()> {
                let record = caller.data().memory.read(ptr, len as usize)?;
                let memory = caller.data().memory.shared().clone();
                let WorkerCtx { world, stream, .. } = caller.data_mut();
                let stream = stream.as_mut().context("only a stream system may stream")?;
                let world = world.as_ref().context("no world to stream")?;
                let sim = std::ptr::slice_from_raw_parts(memory.data().as_ptr().cast::<u8>(), memory.data_size());
                let mut parts = Vec::new();
                // SAFETY: the sim's memory; the batch names the range's
                // columns, which nothing writes during a stream run, and
                // the calling system's own values.
                unsafe { stream::take(sim, &record, &stream.columns, |c| world.component_size(c), &mut parts)? };
                for mut part in parts {
                    // The rows' parents in the sim go with them.
                    if world.has_links() {
                        // SAFETY: as above.
                        world.parents_of(&unsafe { part.ids(sim.cast()) }, &mut part.links);
                    }
                    stream.parts.push((stream.key, part));
                }
                Ok(())
            };
            run().map_err(trap)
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
            let stream = streaming(&mut caller).map_err(trap)?;
            stream.requests.push((stream.key, request));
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
                ensure!(
                    stream.serial,
                    "a stream system that takes a channel's turn must be serial: `#[system(stream, serial, ..)]`"
                );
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
