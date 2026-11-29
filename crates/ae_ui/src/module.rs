//! Wasm runtime for the game's UI module. The module is trusted game code:
//! its fuel and memory limits catch bugs such as a runaway loop, so that a
//! broken UI cannot freeze or exhaust the client.

use ae_ui_sdk::{Command, Declaration, Event, MAX_MESSAGE_BYTES, VERSION};
use ae_view::ViewTable;
use anyhow::{Context, Result, ensure};
use serde::{Serialize, de::DeserializeOwned};
use std::sync::Arc;
use wasmtime::{Caller, Config, Engine, Instance, Linker, Memory, Store, StoreLimits, StoreLimitsBuilder, TypedFunc};

pub use ae_ui_sdk::MAX_MODULE_BYTES;
const MAX_MEMORY_BYTES: usize = 256 * 1024 * 1024;
/// About a tenth of a second of work per call.
const FUEL: u64 = 200_000_000;
const MAX_COMMANDS: usize = 4096;
const MISSING: u64 = u64::MAX;

/// Where each view row stands on the screen, in drawable pixels, by row.
pub type Screen = Arc<[Option<[f32; 2]>]>;

struct Host {
    view: Option<Arc<ViewTable>>,
    screen: Option<Screen>,
    inbox: Arc<[u8]>,
    limits: StoreLimits,
}

pub struct Sandbox {
    engine: Engine,
    linker: Linker<Host>,
}

#[derive(Clone)]
pub struct Compiler(Engine);

#[derive(Clone)]
pub struct Compiled(wasmtime::Module);

struct Runtime {
    store: Store<Host>,
    memory: Memory,
}

/// One running UI module with private memory.
pub struct Module {
    runtime: Runtime,
    update: TypedFunc<(), u64>,
}

impl Sandbox {
    pub fn new() -> Result<Self> {
        let mut config = Config::new();
        config
            .consume_fuel(true)
            .max_wasm_stack(1024 * 1024)
            .wasm_threads(false)
            .wasm_memory64(false)
            .wasm_multi_memory(false)
            .wasm_component_model(false)
            .memory_reservation(MAX_MEMORY_BYTES as u64)
            .memory_reservation_for_growth(0);
        let engine = Engine::new(&config)?;
        let mut linker = Linker::new(&engine);
        linker.func_wrap("ae_ui", "view_available", |host: Caller<'_, Host>| {
            u32::from(host.data().view.is_some())
        })?;
        linker.func_wrap("ae_ui", "view_tick", |host: Caller<'_, Host>| {
            host.data().view.as_ref().map_or(0, |view| view.tick)
        })?;
        linker.func_wrap("ae_ui", "view_rows", |host: Caller<'_, Host>| {
            host.data().view.as_ref().map_or(0, |view| view.len() as u32)
        })?;
        linker.func_wrap("ae_ui", "view_row", |host: Caller<'_, Host>, row: u32| {
            read_row(host.data().view.as_deref(), row).unwrap_or(MISSING)
        })?;
        linker.func_wrap("ae_ui", "view_columns", |host: Caller<'_, Host>| {
            host.data().view.as_ref().map_or(0, |view| view.columns.len() as u32)
        })?;
        linker.func_wrap("ae_ui", "view_field", |host: Caller<'_, Host>, column: u32| {
            host.data()
                .view
                .as_ref()
                .and_then(|view| view.fields.get(column as usize))
                .map_or(u32::MAX, |&field| field as u32)
        })?;
        linker.func_wrap("ae_ui", "view_word", |host: Caller<'_, Host>, row: u32, column: u32| {
            read_word(host.data().view.as_deref(), row, column).map_or(MISSING, u64::from)
        })?;
        linker.func_wrap("ae_ui", "view_screen", |host: Caller<'_, Host>, row: u32| {
            let host = host.data();
            host.view
                .as_ref()
                .filter(|view| (row as usize) < view.len())
                .and(host.screen.as_ref())
                .and_then(|screen| *screen.get(row as usize)?)
                .map_or(MISSING, |[x, y]| u64::from(x.to_bits()) << 32 | u64::from(y.to_bits()))
        })?;
        linker.func_wrap("ae_ui", "inbox_size", |host: Caller<'_, Host>| {
            host.data().inbox.len() as u32
        })?;
        linker.func_wrap(
            "ae_ui",
            "inbox_read",
            |mut host: Caller<'_, Host>, ptr: u32, capacity: u32| {
                let inbox = host.data().inbox.clone();
                if (capacity as usize) < inbox.len() {
                    return 0;
                }
                let Some(memory) = host.get_export("memory").and_then(|export| export.into_memory()) else {
                    return 0;
                };
                if memory.write(&mut host, ptr as usize, &inbox).is_ok() {
                    inbox.len() as u32
                } else {
                    0
                }
            },
        )?;
        Ok(Self { engine, linker })
    }

    /// The engine is cheap to clone for compiling reloads off the client thread.
    pub fn compiler(&self) -> Compiler {
        Compiler(self.engine.clone())
    }

    /// Start the module and return its declaration.
    pub fn instantiate(&self, module: &Compiled) -> Result<(Module, Declaration)> {
        let (mut runtime, instance) = self.instantiate_module(module)?;
        let init = instance.get_typed_func::<(), u64>(&mut runtime.store, "ae_ui_init")?;
        let update = instance.get_typed_func::<(), u64>(&mut runtime.store, "ae_ui_update")?;
        let declaration = runtime
            .call(&init, (), None, None, &[] as &[Event])
            .context("UI module declaration")?;
        Ok((Module { runtime, update }, declaration))
    }

    fn instantiate_module(&self, module: &Compiled) -> Result<(Runtime, Instance)> {
        ensure!(
            Engine::same(&self.engine, module.0.engine()),
            "UI module was compiled for a different sandbox"
        );
        let mut store = Store::new(
            &self.engine,
            Host {
                view: None,
                screen: None,
                inbox: Arc::default(),
                limits: StoreLimitsBuilder::new()
                    .memory_size(MAX_MEMORY_BYTES)
                    .table_elements(4096)
                    .instances(1)
                    .memories(1)
                    .tables(1)
                    .build(),
            },
        );
        store.limiter(|host| &mut host.limits);
        store.set_fuel(FUEL)?;
        let instance = self
            .linker
            .instantiate(&mut store, &module.0)
            .map_err(anyhow::Error::from)
            .context("instantiate UI module")?;
        let memory = instance
            .get_memory(&mut store, "memory")
            .context("UI module must export memory")?;
        let version = instance.get_typed_func::<(), u32>(&mut store, "ae_ui_version")?;
        store.set_fuel(FUEL)?;
        let version = version
            .call(&mut store, ())
            .map_err(anyhow::Error::from)
            .context("UI module version call")?;
        ensure!(version == VERSION, "UI module ABI {version}, expected {VERSION}");
        Ok((Runtime { store, memory }, instance))
    }
}

impl Compiler {
    pub fn compile(&self, bytes: &[u8]) -> Result<Compiled> {
        ensure!(
            bytes.len() <= MAX_MODULE_BYTES,
            "UI module exceeds the module size limit"
        );
        let module = wasmtime::Module::from_binary(&self.0, bytes)
            .map_err(anyhow::Error::from)
            .context("compile UI module")?;
        Ok(Compiled(module))
    }
}

impl Module {
    /// Deliver a batch of events and return the module's commands in order.
    /// `screen` holds the screen positions of `view`'s rows.
    pub fn update(
        &mut self,
        view: Option<Arc<ViewTable>>,
        screen: Option<Screen>,
        events: &[Event],
    ) -> Result<Vec<Command>> {
        let commands: Vec<Command> = self
            .runtime
            .call(&self.update, (), view, screen, events)
            .context("UI module update")?;
        ensure!(commands.len() <= MAX_COMMANDS, "too many UI module commands");
        Ok(commands)
    }
}

impl Runtime {
    fn call<P: wasmtime::WasmParams, T: DeserializeOwned>(
        &mut self,
        function: &TypedFunc<P, u64>,
        params: P,
        view: Option<Arc<ViewTable>>,
        screen: Option<Screen>,
        inbox: &[impl Serialize],
    ) -> Result<T> {
        let inbox = if inbox.is_empty() {
            Vec::new()
        } else {
            serde_json::to_vec(inbox)?
        };
        ensure!(
            inbox.len() <= MAX_MESSAGE_BYTES,
            "UI event batch exceeds its byte limit"
        );
        self.store.set_fuel(FUEL)?;
        self.store.data_mut().inbox = inbox.into();
        self.store.data_mut().view = view;
        self.store.data_mut().screen = screen;
        let result = function.call(&mut self.store, params);
        self.store.data_mut().view = None;
        self.store.data_mut().screen = None;
        self.store.data_mut().inbox = Arc::default();
        self.decode(result?)
    }

    fn decode<T: DeserializeOwned>(&self, result: u64) -> Result<T> {
        let len = (result >> 32) as usize;
        let start = result as u32 as usize;
        ensure!(
            (1..=MAX_MESSAGE_BYTES).contains(&len),
            "invalid UI module result length {len}"
        );
        let end = start.checked_add(len).context("UI module result range overflow")?;
        let bytes = self
            .memory
            .data(&self.store)
            .get(start..end)
            .context("UI module result outside memory")?;
        serde_json::from_slice(bytes).context("decode UI module result")
    }
}

fn read_row(view: Option<&ViewTable>, row: u32) -> Option<u64> {
    let view = view?;
    let row = row as usize;
    let id = *view.ids.get(row)?;
    let state = *view.state.get(row)?;
    Some((state as u64) << 32 | u64::from(id))
}

fn read_word(view: Option<&ViewTable>, row: u32, column: u32) -> Option<u32> {
    let view = view?;
    let row = row as usize;
    let bit = 1u32.checked_shl(column)?;
    if view.mask.get(row)? & bit == 0 {
        return None;
    }
    view.columns.get(column as usize)?.get(row).copied()
}
