//! Widget protocol. The host builds RML from these declarations and exposes
//! a read-only observer view. Labels and button captions are plain text.

use serde::{Deserialize, Serialize};

pub const VERSION: u32 = 1;
pub const MAX_MODULE_BYTES: usize = 2 * 1024 * 1024;
pub const MAX_ITEMS: usize = 32;
pub const MAX_WIDGETS: usize = 4;
pub const MAX_COMMANDS: usize = 12;
pub const MAX_EVENTS: usize = 16;
pub const MAX_MESSAGE_BYTES: usize = 256;
pub const MAX_INBOX_BYTES: usize = 160 * 1024;

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Document {
    pub panels: Vec<Panel>,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Anchor {
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Panel {
    pub anchor: Anchor,
    pub title: String,
    pub items: Vec<Item>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Label,
    Heading,
    Metric,
    /// An integer percentage from 0 through 100. Empty text hides the meter.
    Meter,
    Button,
    /// An inline button for tabs and short actions.
    Tab,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Item {
    pub id: u32,
    pub kind: Kind,
    pub text: String,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Text {
    pub id: u32,
    pub text: String,
}

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Update {
    pub text: Vec<Text>,
    /// Game-defined events delivered to the controller.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub events: Vec<Message>,
}

/// Game-defined, client-local payload. A topic identifies its protocol.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Message {
    pub topic: u32,
    pub data: String,
}

/// Commands from the game UI controller. IDs are chosen by the controller.
#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case", deny_unknown_fields)]
pub enum Command {
    Load { id: u32, path: String },
    Unload { id: u32 },
    Send { id: u32, message: Message },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Action {
    Load,
    Unload,
    Send,
    Update,
}

/// Input delivered to the game controller. Widget IDs are host-assigned
/// from the controller's load commands, never from widget output.
#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case", deny_unknown_fields)]
pub enum Event {
    Loaded { id: u32 },
    Click { id: u32, button: u32 },
    Message { id: u32, message: Message },
    Failed { id: u32, action: Action },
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
    use super::{MAX_INBOX_BYTES, Message, Row, RowState};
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

    /// Messages sent by the game controller for this widget update.
    pub fn messages() -> Vec<Message> {
        read_inbox().unwrap_or_default()
    }

    #[doc(hidden)]
    pub fn read_inbox<T: DeserializeOwned>() -> Option<T> {
        let len = unsafe { inbox_size() } as usize;
        if len == 0 || len > MAX_INBOX_BYTES {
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

/// Export a widget. `declare()` returns a document. `update(view, click)`
/// returns model changes and receives the clicked button ID when present.
#[macro_export]
macro_rules! export {
    ($declare:path, $update:path) => {
        #[unsafe(no_mangle)]
        pub extern "C" fn ae_ui_version() -> u32 {
            $crate::VERSION
        }
        #[unsafe(no_mangle)]
        pub extern "C" fn ae_ui_declare() -> u64 {
            let document: $crate::Document = $declare();
            $crate::guest::encode(document)
        }
        #[unsafe(no_mangle)]
        pub extern "C" fn ae_ui_update(click: u32) -> u64 {
            let update: $crate::Update = $update($crate::guest::View::current(), (click != 0).then_some(click));
            $crate::guest::encode(update)
        }
    };
}

/// Export a game UI controller. `update(view, events)` returns a list of
/// commands to load, unload or message widgets in the owning game package.
#[macro_export]
macro_rules! export_controller {
    ($update:path) => {
        #[unsafe(no_mangle)]
        pub extern "C" fn ae_ui_version() -> u32 {
            $crate::VERSION
        }
        #[unsafe(no_mangle)]
        pub extern "C" fn ae_ui_control() -> u64 {
            let events: Vec<$crate::Event> = $crate::guest::read_inbox().unwrap_or_default();
            let commands: Vec<$crate::Command> = $update($crate::guest::View::current(), events);
            $crate::guest::encode(commands)
        }
    };
}
