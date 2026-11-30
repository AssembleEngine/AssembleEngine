//! The UI half of a game's client module on the host: the `ae_ui` imports
//! it reads the observer's rows through, and the calls to its `ae_ui_init`
//! and `ae_ui_update` exports. The module is trusted game code and is one
//! instance with its scene half (`ae_render::module`), which owns the store,
//! its limits and the hang guard; this module only links and calls.

use ae_ui_sdk::{Command, Declaration, Event, MAX_MESSAGE_BYTES, VERSION};
use anyhow::{Context, Result, ensure};
use serde::{Serialize, de::DeserializeOwned};
use std::sync::Arc;
use wasmtime::{AsContext, AsContextMut, Caller, Instance, Linker, Memory, TypedFunc};

pub use ae_ui_sdk::MAX_MODULE_BYTES;
const MAX_COMMANDS: usize = 4096;
const MISSING: u64 = u64::MAX;

/// Where each row stands on the screen, in drawable pixels, by row.
pub type Screen = Arc<[Option<[f32; 2]>]>;

/// The observer's rows as a UI module reads them. The client implements it
/// over its view table; the UI sees nothing else of the world.
pub trait UiRows: Send + Sync {
    /// The sim tick the rows show.
    fn tick(&self) -> u64;
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Row `row` as `state << 32 | id`.
    fn row(&self, row: usize) -> Option<u64>;
    fn columns(&self) -> usize;
    /// The schema field column `column` holds.
    fn field(&self, column: usize) -> Option<u32>;
    /// The word at `row`, `column`, when the observer sees it.
    fn word(&self, row: usize, column: usize) -> Option<u32>;
}

pub type Rows = Arc<dyn UiRows>;

/// The UI's part of the store's data: what the imports read during a call.
#[derive(Default)]
pub struct UiHost {
    rows: Option<Rows>,
    screen: Option<Screen>,
    inbox: Arc<[u8]>,
}

impl UiHost {
    /// The rows (and their screen positions) the imports read until
    /// cleared. A scene call reads them too.
    pub fn set_rows(&mut self, rows: Option<Rows>, screen: Option<Screen>) {
        self.rows = rows;
        self.screen = screen;
    }
}

/// Store data that carries a [`UiHost`].
pub trait HasUi: 'static {
    fn ui(&self) -> &UiHost;
    fn ui_mut(&mut self) -> &mut UiHost;
}

/// Add the `ae_ui` imports to `linker`.
pub fn link<T: HasUi>(linker: &mut Linker<T>) -> Result<()> {
    fn rows<'a, T: HasUi>(host: &'a Caller<'_, T>) -> Option<&'a dyn UiRows> {
        host.data().ui().rows.as_deref()
    }
    linker.func_wrap("ae_ui", "view_available", |host: Caller<'_, T>| {
        u32::from(rows(&host).is_some())
    })?;
    linker.func_wrap("ae_ui", "view_tick", |host: Caller<'_, T>| {
        rows(&host).map_or(0, |r| r.tick())
    })?;
    linker.func_wrap("ae_ui", "view_rows", |host: Caller<'_, T>| {
        rows(&host).map_or(0, |r| r.len() as u32)
    })?;
    linker.func_wrap("ae_ui", "view_row", |host: Caller<'_, T>, row: u32| {
        rows(&host).and_then(|r| r.row(row as usize)).unwrap_or(MISSING)
    })?;
    linker.func_wrap("ae_ui", "view_columns", |host: Caller<'_, T>| {
        rows(&host).map_or(0, |r| r.columns() as u32)
    })?;
    linker.func_wrap("ae_ui", "view_field", |host: Caller<'_, T>, column: u32| {
        rows(&host).and_then(|r| r.field(column as usize)).unwrap_or(u32::MAX)
    })?;
    linker.func_wrap("ae_ui", "view_word", |host: Caller<'_, T>, row: u32, column: u32| {
        rows(&host)
            .and_then(|r| r.word(row as usize, column as usize))
            .map_or(MISSING, u64::from)
    })?;
    linker.func_wrap("ae_ui", "view_screen", |host: Caller<'_, T>, row: u32| {
        let ui = host.data().ui();
        ui.rows
            .as_ref()
            .filter(|r| (row as usize) < r.len())
            .and(ui.screen.as_ref())
            .and_then(|screen| *screen.get(row as usize)?)
            .map_or(MISSING, |[x, y]| u64::from(x.to_bits()) << 32 | u64::from(y.to_bits()))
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
    Ok(())
}

/// A module's UI exports.
pub struct UiExports {
    init: TypedFunc<(), u64>,
    update: TypedFunc<(), u64>,
    memory: Memory,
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
        let memory = instance
            .get_memory(&mut store, "memory")
            .context("UI module must export memory")?;
        Ok(Some(Self {
            init: instance.get_typed_func(&mut store, "ae_ui_init")?,
            update: instance.get_typed_func(&mut store, "ae_ui_update")?,
            memory,
        }))
    }

    /// The module's declaration.
    pub fn init<T: HasUi>(&self, store: impl AsContextMut<Data = T>) -> Result<Declaration> {
        self.call(store, &self.init, None, None, &[] as &[Event])
            .context("UI module declaration")
    }

    /// Deliver a batch of events and return the module's commands in order.
    /// `screen` holds the screen positions of `rows`.
    pub fn update<T: HasUi>(
        &self,
        store: impl AsContextMut<Data = T>,
        rows: Option<Rows>,
        screen: Option<Screen>,
        events: &[Event],
    ) -> Result<Vec<Command>> {
        let commands: Vec<Command> = self
            .call(store, &self.update, rows, screen, events)
            .context("UI module update")?;
        ensure!(commands.len() <= MAX_COMMANDS, "too many UI module commands");
        Ok(commands)
    }

    fn call<T: HasUi, R: DeserializeOwned>(
        &self,
        mut store: impl AsContextMut<Data = T>,
        function: &TypedFunc<(), u64>,
        rows: Option<Rows>,
        screen: Option<Screen>,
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
        // The call's rows replace the standing ones ([`UiHost::set_rows`])
        // for its length.
        let mut ctx = store.as_context_mut();
        let ui = ctx.data_mut().ui_mut();
        ui.inbox = inbox.into();
        let standing = (
            std::mem::replace(&mut ui.rows, rows),
            std::mem::replace(&mut ui.screen, screen),
        );
        let result = function.call(&mut ctx, ());
        let ui = ctx.data_mut().ui_mut();
        (ui.rows, ui.screen) = standing;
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
            .data(&store)
            .get(start..end)
            .context("UI module result outside memory")?;
        serde_json::from_slice(bytes).context("decode UI module result")
    }
}
