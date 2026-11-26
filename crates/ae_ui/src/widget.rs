//! Wasm runtime shared by widgets and their game controller. Each instance
//! has its own budget, observer view and host-supplied message inbox.

mod layout;

pub use layout::Layout;

use ae_ui_sdk::{
    Command, Event, MAX_COMMANDS, MAX_EVENTS, MAX_INBOX_BYTES, MAX_MESSAGE_BYTES, Message, Update, VERSION,
};
use ae_view::ViewTable;
use anyhow::{Context, Result, ensure};
use serde::{Serialize, de::DeserializeOwned};
use std::sync::Arc;
use wasmtime::{
    Caller, Config, Engine, Instance, Linker, Memory, Module, Store, StoreLimits, StoreLimitsBuilder, TypedFunc,
};

pub use ae_ui_sdk::MAX_MODULE_BYTES;
const MAX_MEMORY_BYTES: usize = 8 * 1024 * 1024;
const MAX_RESULT_BYTES: usize = 16 * 1024;
const FUEL: u64 = 4_000_000;
const MISSING: u64 = u64::MAX;

struct Host {
    view: Option<Arc<ViewTable>>,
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
pub struct Compiled(Module);

struct Runtime {
    store: Store<Host>,
    memory: Memory,
}

pub struct Guest {
    runtime: Runtime,
    update: TypedFunc<u32, u64>,
}

pub struct Controller {
    runtime: Runtime,
    update: TypedFunc<(), u64>,
}

impl Sandbox {
    pub fn new() -> Result<Self> {
        let mut config = Config::new();
        config
            .consume_fuel(true)
            .max_wasm_stack(128 * 1024)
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

    pub fn instantiate(&self, module: &Compiled) -> Result<(Guest, Layout)> {
        let (mut runtime, instance) = self.instantiate_module(module)?;
        let declare = instance.get_typed_func::<(), u64>(&mut runtime.store, "ae_ui_declare")?;
        let update = instance.get_typed_func::<u32, u64>(&mut runtime.store, "ae_ui_update")?;
        let document = runtime
            .call(&declare, (), None, &[] as &[Message])
            .context("UI widget declaration")?;
        Ok((Guest { runtime, update }, Layout::new(document)?))
    }

    pub fn controller(&self, module: &Compiled) -> Result<Controller> {
        let (mut runtime, instance) = self.instantiate_module(module)?;
        let update = instance.get_typed_func(&mut runtime.store, "ae_ui_control")?;
        Ok(Controller { runtime, update })
    }

    fn instantiate_module(&self, module: &Compiled) -> Result<(Runtime, Instance)> {
        ensure!(
            Engine::same(&self.engine, module.0.engine()),
            "UI widget was compiled for a different sandbox"
        );
        let mut store = Store::new(
            &self.engine,
            Host {
                view: None,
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
            .context("instantiate UI widget")?;
        let memory = instance
            .get_memory(&mut store, "memory")
            .context("widget must export memory")?;
        let version = instance.get_typed_func::<(), u32>(&mut store, "ae_ui_version")?;
        store.set_fuel(FUEL)?;
        let version = version
            .call(&mut store, ())
            .map_err(anyhow::Error::from)
            .context("UI widget version call")?;
        ensure!(version == VERSION, "UI widget ABI {version}, expected {VERSION}");
        Ok((Runtime { store, memory }, instance))
    }
}

impl Compiler {
    pub fn compile(&self, bytes: &[u8]) -> Result<Compiled> {
        ensure!(
            bytes.len() <= MAX_MODULE_BYTES,
            "UI widget exceeds the module size limit"
        );
        let module = Module::from_binary(&self.0, bytes)
            .map_err(anyhow::Error::from)
            .context("compile UI widget")?;
        Ok(Compiled(module))
    }
}

impl Guest {
    pub fn update(&mut self, view: Option<Arc<ViewTable>>, click: Option<u32>, messages: &[Message]) -> Result<Update> {
        let delta: Update = self
            .runtime
            .call(&self.update, click.unwrap_or(0), view, messages)
            .context("UI widget update")?;
        ensure!(delta.events.len() <= MAX_EVENTS, "too many widget events");
        for message in &delta.events {
            validate_message(message)?;
        }
        Ok(delta)
    }
}

impl Controller {
    pub fn update(&mut self, view: Option<Arc<ViewTable>>, events: &[Event]) -> Result<Vec<Command>> {
        let commands: Vec<Command> = self
            .runtime
            .call(&self.update, (), view, events)
            .context("game UI controller")?;
        ensure!(commands.len() <= MAX_COMMANDS, "too many UI controller commands");
        Ok(commands)
    }
}

pub fn validate_message(message: &Message) -> Result<()> {
    ensure!(
        message.data.len() <= MAX_MESSAGE_BYTES,
        "UI message exceeds its byte limit"
    );
    Ok(())
}

impl Runtime {
    fn call<P: wasmtime::WasmParams, T: DeserializeOwned>(
        &mut self,
        function: &TypedFunc<P, u64>,
        params: P,
        view: Option<Arc<ViewTable>>,
        inbox: &[impl Serialize],
    ) -> Result<T> {
        let inbox = if inbox.is_empty() {
            Vec::new()
        } else {
            serde_json::to_vec(inbox)?
        };
        ensure!(inbox.len() <= MAX_INBOX_BYTES, "UI inbox exceeds its byte limit");
        self.store.set_fuel(FUEL)?;
        self.store.data_mut().inbox = inbox.into();
        self.store.data_mut().view = view;
        let result = function.call(&mut self.store, params);
        self.store.data_mut().view = None;
        self.store.data_mut().inbox = Arc::default();
        self.decode(result?)
    }

    fn decode<T: DeserializeOwned>(&self, result: u64) -> Result<T> {
        let len = (result >> 32) as usize;
        let start = result as u32 as usize;
        ensure!(
            (1..=MAX_RESULT_BYTES).contains(&len),
            "invalid UI widget result length {len}"
        );
        let end = start.checked_add(len).context("UI widget result range overflow")?;
        let bytes = self
            .memory
            .data(&self.store)
            .get(start..end)
            .context("UI widget result outside memory")?;
        serde_json::from_slice(bytes).context("decode UI widget result")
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
