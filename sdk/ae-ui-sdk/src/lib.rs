//! The game UI module ABI. A game ships RML documents and RCSS styles under
//! `ui/` and one module built with this crate. The module declares data
//! models, receives events from the markup and the observer view, and
//! returns commands that open documents and change model values.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub use serde_json::{Value, json};

pub const VERSION: u32 = 2;
pub const MAX_MODULE_BYTES: usize = 16 * 1024 * 1024;
/// The largest event batch or command list, in encoded bytes.
pub const MAX_MESSAGE_BYTES: usize = 1024 * 1024;

/// What the module declares once, before any document is open.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Declaration {
    pub models: Vec<Model>,
}

/// A data model that documents bind with `data-model="name"`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    pub name: String,
    /// Top-level variables, used in markup as `{{field}}`, `data-for` and so on.
    pub fields: BTreeMap<String, Type>,
    /// Callbacks markup can call with `data-event-click="name(args)"`.
    #[serde(default)]
    pub events: Vec<String>,
}

/// The type of a model value. Lists and structs nest.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Type {
    Bool,
    Int,
    Float,
    String,
    List(Box<Type>),
    Struct(BTreeMap<String, Type>),
}

impl Type {
    pub fn list(item: Type) -> Self {
        Self::List(Box::new(item))
    }

    pub fn record<'a>(fields: impl IntoIterator<Item = (&'a str, Type)>) -> Self {
        Self::Struct(fields.into_iter().map(|(name, ty)| (name.into(), ty)).collect())
    }
}

/// Requests from the module, applied in order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "command", rename_all = "snake_case", deny_unknown_fields)]
pub enum Command {
    /// Load and show a document from the package, such as `ui/hud.rml`.
    Open {
        document: String,
    },
    Close {
        document: String,
    },
    Show {
        document: String,
    },
    Hide {
        document: String,
    },
    /// Replace a model value. `field` is a variable name, optionally with a
    /// path into it: `roster`, `roster.2`, `roster.2.status`.
    Set {
        model: String,
        field: String,
        value: Value,
    },
}

impl Command {
    pub fn open(document: &str) -> Self {
        Self::Open {
            document: document.into(),
        }
    }

    pub fn show(document: &str) -> Self {
        Self::Show {
            document: document.into(),
        }
    }

    pub fn hide(document: &str) -> Self {
        Self::Hide {
            document: document.into(),
        }
    }

    pub fn close(document: &str) -> Self {
        Self::Close {
            document: document.into(),
        }
    }

    pub fn set(model: &str, field: &str, value: impl Serialize) -> Self {
        Self::Set {
            model: model.into(),
            field: field.into(),
            value: serde_json::to_value(value).unwrap_or(Value::Null),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Action {
    Open,
    Close,
    Show,
    Hide,
    Set,
}

/// Input to the module, in the order it happened.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case", deny_unknown_fields)]
pub enum Event {
    /// The first event a new module instance receives.
    Started,
    /// The observer view was published for this tick.
    View { tick: u64 },
    /// A `data-event-*` callback ran in `document`.
    Ui {
        document: String,
        model: String,
        name: String,
        args: Vec<Value>,
    },
    /// A two-way binding (`data-value`, `data-checked`) changed a top-level
    /// variable. `value` is the whole variable after the change.
    Changed { model: String, field: String, value: Value },
    /// A command was refused. The host also logs why.
    Failed { action: Action, target: String },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum RowState {
    Own = 0,
    Seen = 1,
    Blip = 2,
    Ghost = 3,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Row {
    /// Observer-local handle. Its lifetime is the row's continuous visibility.
    pub id: u32,
    pub state: RowState,
}

#[cfg(target_arch = "wasm32")]
pub mod guest {
    use super::{MAX_MESSAGE_BYTES, Row, RowState};
    use serde::{Serialize, de::DeserializeOwned};
    use std::cell::RefCell;

    #[link(wasm_import_module = "ae_ui")]
    unsafe extern "C" {
        fn view_available() -> u32;
        fn view_tick() -> u64;
        fn view_rows() -> u32;
        fn view_row(index: u32) -> u64;
        fn view_columns() -> u32;
        fn view_field(column: u32) -> u32;
        fn view_word(row: u32, column: u32) -> u64;
        fn inbox_size() -> u32;
        fn inbox_read(ptr: u32, capacity: u32) -> u32;
    }

    /// The current observer view. With no selected observer, this is absent.
    pub struct View(());

    impl View {
        #[doc(hidden)]
        pub fn current() -> Option<Self> {
            (unsafe { view_available() } != 0).then_some(Self(()))
        }

        pub fn tick(&self) -> u64 {
            unsafe { view_tick() }
        }

        pub fn rows(&self) -> impl Iterator<Item = Row> {
            (0..unsafe { view_rows() }).filter_map(|index| self.row(index))
        }

        pub fn row(&self, index: u32) -> Option<Row> {
            let row = unsafe { view_row(index) };
            let state = match row >> 32 {
                0 => RowState::Own,
                1 => RowState::Seen,
                2 => RowState::Blip,
                3 => RowState::Ghost,
                _ => return None,
            };
            Some(Row { id: row as u32, state })
        }

        pub fn columns(&self) -> u32 {
            unsafe { view_columns() }
        }

        /// Spec field index of this column. Columns omit never-visible fields.
        pub fn field(&self, column: u32) -> Option<u32> {
            let index = unsafe { view_field(column) };
            (index != u32::MAX).then_some(index)
        }

        /// Raw 32-bit field value. Hidden and out-of-range cells are absent.
        pub fn word(&self, row: u32, column: u32) -> Option<u32> {
            u32::try_from(unsafe { view_word(row, column) }).ok()
        }
    }

    #[doc(hidden)]
    pub fn read_inbox<T: DeserializeOwned>() -> Option<T> {
        let len = unsafe { inbox_size() } as usize;
        if len == 0 || len > MAX_MESSAGE_BYTES {
            return None;
        }
        let mut bytes = vec![0; len];
        let read = unsafe { inbox_read(bytes.as_mut_ptr() as u32, len as u32) };
        (read as usize == len)
            .then(|| serde_json::from_slice(&bytes).ok())
            .flatten()
    }

    thread_local! {
        static OUTPUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    }

    #[doc(hidden)]
    pub fn encode(value: impl Serialize) -> u64 {
        OUTPUT.with(|output| {
            let Ok(bytes) = serde_json::to_vec(&value) else {
                return 0;
            };
            let mut output = output.borrow_mut();
            *output = bytes;
            (output.len() as u64) << 32 | output.as_ptr() as u64
        })
    }
}

/// Export the game's UI module. `init()` returns the [`Declaration`].
/// `update(view, events)` returns the [`Command`]s to apply, in order.
#[macro_export]
macro_rules! export {
    ($init:path, $update:path) => {
        #[unsafe(no_mangle)]
        pub extern "C" fn ae_ui_version() -> u32 {
            $crate::VERSION
        }
        #[unsafe(no_mangle)]
        pub extern "C" fn ae_ui_init() -> u64 {
            let declaration: $crate::Declaration = $init();
            $crate::guest::encode(declaration)
        }
        #[unsafe(no_mangle)]
        pub extern "C" fn ae_ui_update() -> u64 {
            let events: Vec<$crate::Event> = $crate::guest::read_inbox().unwrap_or_default();
            let commands: Vec<$crate::Command> = $update($crate::guest::View::current(), events);
            $crate::guest::encode(commands)
        }
    };
}
