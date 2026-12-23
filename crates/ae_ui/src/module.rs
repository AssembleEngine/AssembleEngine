//! The UI half of a game's client module on the host: the `ae_ui` imports
//! (the inbox, `project`: ground points to the screen, `ground`: pixels to
//! the ground under them, `camera`: the frame's world-to-clip matrix and
//! drawable size, and `send`: the player's command records for the sim),
//! and the calls
//! to its `ae_ui_init` and `ae_ui_update` exports. It reads the units from
//! the render world, as its scene half does. The module is trusted game code and is one
//! instance with its scene half (`ae_render::module`), which owns the store,
//! its limits and the hang guard; this module only links and calls.

use ae_ui_sdk::{Command, Declaration, Event, MAX_MESSAGE_BYTES, MAX_SEND_BYTES, VERSION};
use anyhow::{Context, Result, ensure};
use serde::{Serialize, de::DeserializeOwned};
use std::sync::Arc;
use wasmtime::{AsContext, AsContextMut, Caller, Instance, Linker, Memory, SharedMemory, TypedFunc};

pub use ae_ui_sdk::MAX_MODULE_BYTES;
const MAX_COMMANDS: usize = 4096;

/// Where a ground point `(x, y)` (world units on the map) stands on the
/// screen through this frame's camera, in drawable pixels; `None` behind
/// the camera. The client makes one per frame.
pub type Projector = Arc<dyn Fn(f32, f32) -> Option<[f32; 2]> + Send + Sync>;

/// The ground point (world `[x, height, y]`) under drawable pixel `(x, y)`
/// through this frame's camera; `None` where its ray meets no ground on the
/// map. The client makes one per frame.
pub type Grounder = Arc<dyn Fn(f32, f32) -> Option<[f32; 3]> + Send + Sync>;

/// This frame's camera as `camera` gives it: world (x, height, y) to clip
/// space, column-major (clip x and y over w map to the drawable's pixels
/// as `project` does: `(c / w + 1) / 2 * size`), and the drawable's size in
/// pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewCamera {
    pub matrix: [f32; 16],
    pub size: [f32; 2],
}

/// The UI's part of the store's data: what the imports read during a call.
#[derive(Default)]
pub struct UiHost {
    projector: Option<Projector>,
    grounder: Option<Grounder>,
    camera: Option<ViewCamera>,
    inbox: Arc<[u8]>,
    /// What `send` took since the last [`UiHost::take_sent`]: (stream,
    /// records), in order.
    sent: Vec<(u64, Vec<u8>)>,
    sent_bytes: usize,
}

impl UiHost {
    /// The projector `project` answers with until replaced (a scene call
    /// reads it too).
    pub fn set_projector(&mut self, projector: Option<Projector>) {
        self.projector = projector;
    }

    /// The grounder `ground` answers with until replaced.
    pub fn set_grounder(&mut self, grounder: Option<Grounder>) {
        self.grounder = grounder;
    }

    /// The camera `camera` answers with until replaced.
    pub fn set_camera(&mut self, camera: Option<ViewCamera>) {
        self.camera = camera;
    }

    /// The command records the module sent since the last call, in order
    /// (stream, bytes): unchecked, the client checks them against the sim's
    /// schema.
    pub fn take_sent(&mut self) -> Vec<(u64, Vec<u8>)> {
        self.sent_bytes = 0;
        std::mem::take(&mut self.sent)
    }
}

/// Store data that carries a [`UiHost`].
pub trait HasUi: 'static {
    fn ui(&self) -> &UiHost;
    fn ui_mut(&mut self) -> &mut UiHost;
    /// The module's memory when the host made it and the module imports it
    /// (a shared memory); `None` when the module exports its own.
    fn shared_memory(&self) -> Option<&SharedMemory> {
        None
    }
}

/// A module's memory: its own (exported) or one the host made (imported,
/// shared).
#[derive(Clone)]
enum ModuleMemory {
    Private(Memory),
    Shared(SharedMemory),
}

impl ModuleMemory {
    fn read(&self, store: impl AsContext, start: usize, len: usize) -> Option<Vec<u8>> {
        let end = start.checked_add(len)?;
        match self {
            Self::Private(memory) => memory.data(&store).get(start..end).map(<[u8]>::to_vec),
            Self::Shared(memory) => {
                let cells = memory.data().get(start..end)?;
                // SAFETY: in bounds; the module wrote its result there before
                // returning and nothing writes it during the copy.
                Some(unsafe { std::slice::from_raw_parts(cells.as_ptr() as *const u8, len) }.to_vec())
            }
        }
    }
}

/// Add the `ae_ui` imports to `linker`.
pub fn link<T: HasUi>(linker: &mut Linker<T>) -> Result<()> {
    linker.func_wrap(
        "ae_ui",
        "project",
        |mut host: Caller<'_, T>, points: u32, n: u32, out: u32| -> u32 {
            let Some(projector) = host.data().ui().projector.clone() else {
                return 0;
            };
            let len = n as usize * 8;
            if n as usize > MAX_PROJECT_POINTS {
                return 0;
            }
            let Some(input) = read_memory(&mut host, points, len) else {
                return 0;
            };
            let mut output = Vec::with_capacity(len);
            for p in input.as_chunks::<8>().0 {
                let x = f32::from_le_bytes(p[..4].try_into().unwrap());
                let y = f32::from_le_bytes(p[4..].try_into().unwrap());
                let at = projector(x, y).unwrap_or([f32::NAN; 2]);
                output.extend_from_slice(&at[0].to_le_bytes());
                output.extend_from_slice(&at[1].to_le_bytes());
            }
            if write_memory(&mut host, out, &output) { n } else { 0 }
        },
    )?;
    linker.func_wrap(
        "ae_ui",
        "ground",
        |mut host: Caller<'_, T>, pixels: u32, n: u32, out: u32| -> u32 {
            let Some(grounder) = host.data().ui().grounder.clone() else {
                return 0;
            };
            if n as usize > MAX_PROJECT_POINTS {
                return 0;
            }
            let Some(input) = read_memory(&mut host, pixels, n as usize * 8) else {
                return 0;
            };
            let mut output = Vec::with_capacity(n as usize * 12);
            for p in input.as_chunks::<8>().0 {
                let x = f32::from_le_bytes(p[..4].try_into().unwrap());
                let y = f32::from_le_bytes(p[4..].try_into().unwrap());
                for v in grounder(x, y).unwrap_or([f32::NAN; 3]) {
                    output.extend_from_slice(&v.to_le_bytes());
                }
            }
            if write_memory(&mut host, out, &output) { n } else { 0 }
        },
    )?;
    linker.func_wrap(
        "ae_ui",
        "send",
        |mut host: Caller<'_, T>, stream: u64, bytes: u32, len: u32| -> u32 {
            let len = len as usize;
            if host.data().ui().sent_bytes + len > MAX_SEND_BYTES {
                return 0;
            }
            let Some(records) = read_memory(&mut host, bytes, len) else {
                return 0;
            };
            let ui = host.data_mut().ui_mut();
            ui.sent_bytes += len;
            ui.sent.push((stream, records));
            1
        },
    )?;
    linker.func_wrap("ae_ui", "camera", |mut host: Caller<'_, T>, out: u32| -> u32 {
        let Some(camera) = host.data().ui().camera else {
            return 0;
        };
        let words: Vec<u8> = camera
            .matrix
            .iter()
            .chain(&camera.size)
            .flat_map(|v| v.to_le_bytes())
            .collect();
        if write_memory(&mut host, out, &words) { 18 } else { 0 }
    })?;
    linker.func_wrap("ae_ui", "inbox_size", |host: Caller<'_, T>| {
        host.data().ui().inbox.len() as u32
    })?;
    linker.func_wrap(
        "ae_ui",
        "inbox_read",
        |mut host: Caller<'_, T>, ptr: u32, capacity: u32| {
            let inbox = host.data().ui().inbox.clone();
            if (capacity as usize) < inbox.len() {
                return 0;
            }
            if write_memory(&mut host, ptr, &inbox) {
                inbox.len() as u32
            } else {
                0
            }
        },
    )?;
    Ok(())
}

/// Most points one `project` call takes.
pub const MAX_PROJECT_POINTS: usize = 1 << 20;

/// `len` bytes of the module's memory (its own or the host's shared one).
fn read_memory<T: HasUi>(host: &mut Caller<'_, T>, at: u32, len: usize) -> Option<Vec<u8>> {
    let start = at as usize;
    let end = start.checked_add(len)?;
    match host.get_export("memory").and_then(|export| export.into_memory()) {
        Some(memory) => memory.data(&host).get(start..end).map(<[u8]>::to_vec),
        None => {
            let memory = host.data().shared_memory()?;
            let cells = memory.data().get(start..end)?;
            // SAFETY: in bounds; the module handed this buffer over for the
            // call.
            Some(unsafe { std::slice::from_raw_parts(cells.as_ptr() as *const u8, len) }.to_vec())
        }
    }
}

/// Write `bytes` into the module's memory at `at`; false out of bounds.
fn write_memory<T: HasUi>(host: &mut Caller<'_, T>, at: u32, bytes: &[u8]) -> bool {
    match host.get_export("memory").and_then(|export| export.into_memory()) {
        Some(memory) => memory.write(&mut *host, at as usize, bytes).is_ok(),
        None => host.data().shared_memory().is_some_and(|memory| {
            let Some(cells) = (at as usize)
                .checked_add(bytes.len())
                .and_then(|end| memory.data().get(at as usize..end))
            else {
                return false;
            };
            // SAFETY: in bounds; the module handed this buffer over for the
            // call.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), cells.as_ptr() as *mut u8, bytes.len()) };
            true
        }),
    }
}

/// A module's UI exports.
pub struct UiExports {
    init: TypedFunc<(), u64>,
    update: TypedFunc<(), u64>,
    memory: ModuleMemory,
}

impl UiExports {
    /// The UI exports of `instance`, if it has a UI (`ae_ui_version`),
    /// checked for the ABI version.
    pub fn find<T: HasUi>(instance: &Instance, mut store: impl AsContextMut<Data = T>) -> Result<Option<Self>> {
        let Ok(version) = instance.get_typed_func::<(), u32>(&mut store, "ae_ui_version") else {
            return Ok(None);
        };
        let version = version
            .call(&mut store, ())
            .map_err(anyhow::Error::from)
            .context("UI module version call")?;
        ensure!(version == VERSION, "UI module ABI {version}, expected {VERSION}");
        let memory = match instance.get_memory(&mut store, "memory") {
            Some(memory) => ModuleMemory::Private(memory),
            None => ModuleMemory::Shared(
                store
                    .as_context()
                    .data()
                    .shared_memory()
                    .cloned()
                    .context("UI module has no memory")?,
            ),
        };
        Ok(Some(Self {
            init: instance.get_typed_func(&mut store, "ae_ui_init")?,
            update: instance.get_typed_func(&mut store, "ae_ui_update")?,
            memory,
        }))
    }

    /// The module's declaration.
    pub fn init<T: HasUi>(&self, store: impl AsContextMut<Data = T>) -> Result<Declaration> {
        self.call(store, &self.init, None, &[] as &[Event])
            .context("UI module declaration")
    }

    /// Deliver a batch of events and return the module's commands in order;
    /// `project` answers with `projector` during the call.
    pub fn update<T: HasUi>(
        &self,
        store: impl AsContextMut<Data = T>,
        projector: Option<Projector>,
        events: &[Event],
    ) -> Result<Vec<Command>> {
        let commands: Vec<Command> = self
            .call(store, &self.update, projector, events)
            .context("UI module update")?;
        ensure!(commands.len() <= MAX_COMMANDS, "too many UI module commands");
        Ok(commands)
    }

    fn call<T: HasUi, R: DeserializeOwned>(
        &self,
        mut store: impl AsContextMut<Data = T>,
        function: &TypedFunc<(), u64>,
        projector: Option<Projector>,
        inbox: &[impl Serialize],
    ) -> Result<R> {
        let inbox = if inbox.is_empty() {
            Vec::new()
        } else {
            serde_json::to_vec(inbox)?
        };
        ensure!(
            inbox.len() <= MAX_MESSAGE_BYTES,
            "UI event batch exceeds its byte limit"
        );
        // The call's projector replaces the standing one
        // ([`UiHost::set_projector`]) for its length.
        let mut ctx = store.as_context_mut();
        let ui = ctx.data_mut().ui_mut();
        ui.inbox = inbox.into();
        let standing = match projector {
            Some(p) => Some(ui.projector.replace(p)),
            None => None,
        };
        let result = function.call(&mut ctx, ());
        let ui = ctx.data_mut().ui_mut();
        if let Some(standing) = standing {
            ui.projector = standing;
        }
        ui.inbox = Arc::default();
        self.decode(&ctx, result?)
    }

    fn decode<R: DeserializeOwned>(&self, store: impl AsContext, result: u64) -> Result<R> {
        let len = (result >> 32) as usize;
        let start = result as u32 as usize;
        ensure!(
            (1..=MAX_MESSAGE_BYTES).contains(&len),
            "invalid UI module result length {len}"
        );
        let end = start.checked_add(len).context("UI module result range overflow")?;
        let bytes = self
            .memory
            .read(&store, start, end - start)
            .context("UI module result outside memory")?;
        serde_json::from_slice(&bytes).context("decode UI module result")
    }
}
