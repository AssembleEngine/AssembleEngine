//! The game UI module ABI. A game ships RML documents and RCSS styles under
//! `ui/` and one module built with this crate. The module declares data
//! models, receives events from the markup and the input, and returns
//! commands that open documents and change model values. It reads the
//! units from the render world its client module reads
//! (`ae-render-sdk`'s `world`), asks the engine where ground points
//! stand on the screen ([`guest::project`]) and which ground point is under
//! a pixel ([`guest::ground`]), and gives the player's orders: it sends the
//! game's command records to the sim itself ([`guest::send`]).

#[cfg(all(feature = "heap", target_family = "wasm", target_os = "wasi"))]
#[global_allocator]
static HEAP: ae_heap::PageHeap = ae_heap::PageHeap;

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub use serde_json::{Value, json};

/// Version 3 added the input events (`pointer` through `viewport`); version
/// 4 the `claim` and `select` commands and the view's screen positions;
/// version 6 replaced the view with `project` (the module reads the render
/// world) and made `select`'s ids sim entity ids (`u64`); version 7 added
/// the `players` event; version 8 the `leave` and `rematch` commands and
/// a player's `rematch`; version 9 removed the `target` command (the
/// module sends its orders itself, `guest::send`) and added `ground`; version 10
/// added the `cursor` command, version 11 `zoom`, version 12 `save`; version
/// 13 the menu: the `open_menu`, `set_pause`, `close_menu`, `configure`,
/// `start` and `quit` commands and the `menu`, `paused`, `menu_closed`,
/// `settings` and `configured` events; version 14 the saves and the maps: the
/// `save_match`, `load_match` and `delete_save` commands and the `maps`,
/// `saves` and `saved` events; version 15 the `scale` command and the
/// viewport's `desktop`; version 16 a setting's `idle`. A module of another
/// version is refused.
pub const VERSION: u32 = 16;
pub const MAX_MODULE_BYTES: usize = 16 * 1024 * 1024;
/// The largest event batch or command list, in encoded bytes.
pub const MAX_MESSAGE_BYTES: usize = 1024 * 1024;
/// The most bytes of sim command records ([`guest::send`]) one update may
/// send: room for an order naming every unit of a large army.
pub const MAX_SEND_BYTES: usize = 4 * 1024 * 1024;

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
    /// Take the presses of `buttons` that no element takes, and the wheel
    /// steps no element takes if `wheel`: the world (camera, clicks) no
    /// longer gets them, and the module still receives them as `button` and
    /// `wheel` events. From the next batch; a press stays with whoever had
    /// it until its release. Each claim replaces the last, and a module
    /// starts with none. A restart, which an observer change or a module
    /// edit causes, ends a claimed press without its release.
    Claim {
        buttons: Vec<MouseButton>,
        wheel: bool,
    },
    /// The player's selection, by sim entity id, for the client to show (the
    /// module's orders name their units themselves). Replaces the selection.
    Select {
        ids: Vec<u64>,
    },
    /// Show the pointer over the window as `cursor` (`None`: the system's),
    /// until the next one. A module starts with the system's. An image that
    /// cannot be read or shown leaves the system's, and the host logs why.
    Cursor {
        cursor: Option<Cursor>,
    },
    /// The player leaves the match (a network game goes on without them):
    /// back to the start menu if the client began with it, else the client
    /// closes. From the start menu it closes the client.
    Leave,
    /// The player wants another match. Alone it begins at once; in a network
    /// game when every player has asked ([`Player::rematch`]). The module
    /// starts again with it.
    Rematch,
    /// The camera glides to this distance from what it looks at, metres
    /// (within the wheel's limits); first it looks at `at` (x, z), if that is said.
    Zoom {
        distance: f32,
        #[serde(default)]
        at: Option<[f32; 2]>,
    },
    /// Draw a `dp` of the style sheets as `scale` pixels, until the next
    /// one (0.1 to 10; else [`Event::Failed`]). A module starts with 1. `px`
    /// stays a pixel of the drawable. [`scale_for`] works one out from
    /// [`Event::Viewport`].
    Scale {
        scale: f32,
    },
    /// Write `text` over the content's `file`. Only an editor's host does, and
    /// only a file its content directory has; else [`Event::Failed`].
    Save {
        file: String,
        text: String,
    },
    /// Open the game's menu (its menu module, a WASM of its own) over what is
    /// on the screen. `name` is the game's: the menu module gets it in
    /// [`Event::Menu`] and decides what to show. Until it is closed the menu
    /// alone gets the input. What stands still meanwhile is the game's
    /// decision: `pause` says it each time, and [`Command::SetPause`] changes it.
    /// Of an open menu it changes the name and the pause. [`Event::Failed`]
    /// when the game has no menu.
    OpenMenu {
        name: String,
        pause: Pause,
    },
    /// Change what stands still while the menu is open: a menu may let the
    /// scene go on to show what a setting does. Answered by
    /// [`Event::Paused`]; [`Event::Failed`] when no menu is open over a match.
    SetPause {
        pause: Pause,
    },
    /// Close the menu, and end its pause. Nothing in the start menu, which has
    /// nothing behind it.
    CloseMenu,
    /// Give a setting ([`Setting`]) another value, as its command-line option
    /// would; an empty one gives it its default back. A setting that takes
    /// effect at once does; the others wait for the next [`Command::Start`].
    /// Answered by [`Event::Configured`] or [`Event::Failed`].
    Configure {
        setting: String,
        value: String,
    },
    /// Begin a match with the settings as they are now. During a match it
    /// ends that one first.
    Start,
    /// Save the running match as `save`, in place of an older save of that
    /// name: letters, digits, spaces and `-_.,`, at most 60. A match whose sim
    /// stands still is saved too. Answered by [`Event::Saved`], which may take
    /// a second, or [`Event::Failed`]; a network game has no saves.
    SaveMatch {
        save: String,
    },
    /// Go on with the match saved as `save`, ending the running one. What
    /// the match is made of ([`Save::settings`]) becomes the settings, as if
    /// configured. A save this client cannot go on with is refused
    /// ([`Event::Failed`]) while the running match goes on.
    LoadMatch {
        save: String,
    },
    /// Delete a save for good. Answered by [`Event::Saves`] or
    /// [`Event::Failed`].
    DeleteSave {
        save: String,
    },
    /// Close the client.
    Quit,
}

/// What stands still while a menu is open. The client has no default: the
/// game says both.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pause {
    /// The sim, and with it every animation clock. A network game has no
    /// pause: its sim goes on.
    pub sim: bool,
    /// The scene: its last picture stays behind the UI, and drawing costs next
    /// to nothing. Its sounds fade out, as when the window is minimized.
    pub scene: bool,
}

impl Pause {
    pub const NONE: Self = Self {
        sim: false,
        scene: false,
    };
    pub const SIM: Self = Self {
        sim: true,
        scene: false,
    };
    pub const ALL: Self = Self { sim: true, scene: true };
}

/// A map the game can be played on: a map package beside the ones the client
/// was given, in its `--packages` directories, or in the game's `maps/`.
/// The setting `map` with its name chooses it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Map {
    /// The package's.
    pub name: String,
    /// What the map says of itself.
    pub about: String,
    /// Its sides, metres: west to east and north to south.
    pub size: [f32; 2],
    /// How many start points it has.
    pub starts: u32,
    /// Its picture for a document's `img`, under the package's `ui/` as any
    /// other: the map package's `ui/preview.png`.
    pub picture: Option<String>,
    /// The settings chose it when the list was made.
    pub chosen: bool,
}

/// A saved match of the game.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Save {
    pub name: String,
    /// How long the match had run, seconds of the game.
    pub seconds: f32,
    /// How long ago it was saved, seconds.
    pub age: u64,
    /// The settings that make the match what it is and were not at their
    /// defaults, such as `map` and `units`.
    pub settings: BTreeMap<String, String>,
    /// Why it cannot be loaded, if that is known already: it was saved by
    /// another build of the engine.
    pub refused: Option<String>,
}

/// One setting: the client's, which is every option of its command line that
/// says how to play and none that has it do something else (a capture, a
/// benchmark), or the game's own, which its client module declares
/// (`ae_render_sdk::settings!`). Values are text, as on the command line.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Setting {
    /// Such as `units` or `volume-music`: the option without its dashes; a
    /// switch that is on unless said otherwise has the name of what it turns
    /// off (`shadows` for `--no-shadows`). The game's own have the key of
    /// `--set KEY=VALUE`, such as `icons.size`.
    pub name: String,
    /// What a player reads: `Unit icons`, `Vertical sync`.
    pub label: String,
    /// Where it stands in a menu, each a name to show: the tab (`Sound`,
    /// `Graphics`), the section in it and the subsection. The list has those
    /// of one place together. Either of the last two may be empty.
    pub tab: String,
    pub section: String,
    pub subsection: String,
    /// A line on what it does.
    pub help: String,
    pub kind: SettingKind,
    /// Its value now, and with nothing said. Empty: the client decides.
    pub value: String,
    pub default: String,
    pub applies: Applies,
    /// Why it changes nothing as things are, for a menu to show it greyed out
    /// (`None`: it does change something). It may come and go: the client
    /// lists the settings again.
    pub idle: Option<String>,
}

/// What values a [`Setting`] takes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SettingKind {
    /// `true` or `false`.
    Switch,
    Number {
        whole: bool,
        min: Option<f64>,
        max: Option<f64>,
        /// How far apart a lever's values are; any other is taken too.
        step: Option<f64>,
        /// What it counts, to show after it: `px`, `nits`; may be empty.
        unit: String,
        curve: Curve,
    },
    /// One of these.
    Choice(Vec<Choice>),
    Text,
    /// Any number of values, a line each.
    List,
}

/// A value of a [`SettingKind::Choice`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Choice {
    pub value: String,
    pub label: String,
}

/// How a number goes along its lever.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Curve {
    Even,
    /// A volume: the square of the lever's part, so that the middle sounds
    /// half as loud. Shown as the lever's percent.
    Loudness,
}

/// When a new value of a [`Setting`] takes effect.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Applies {
    /// At once, in a running match too.
    Now,
    /// With the next match.
    NextMatch,
}

impl Command {
    pub fn open_menu(name: &str, pause: Pause) -> Self {
        Self::OpenMenu {
            name: name.into(),
            pause,
        }
    }

    pub fn configure(setting: &str, value: impl ToString) -> Self {
        Self::Configure {
            setting: setting.into(),
            value: value.to_string(),
        }
    }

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

    pub fn claim(buttons: &[MouseButton], wheel: bool) -> Self {
        Self::Claim {
            buttons: buttons.into(),
            wheel,
        }
    }

    pub fn select(ids: impl IntoIterator<Item = u64>) -> Self {
        Self::Select {
            ids: ids.into_iter().collect(),
        }
    }
}

/// A pointer image, still or animated: the system draws it, so it follows
/// the mouse with no lag whatever the frame rate.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cursor {
    /// A PNG under the package's `ui/`: `frames` square frames side by
    /// side. Frames larger than `size` keep it sharp on a scaled desktop.
    pub image: String,
    pub frames: u32,
    /// How long each frame shows, ms.
    pub frame_ms: u32,
    /// Its side on the screen, in window units (pixels on a desktop that is
    /// not scaled).
    pub size: u32,
    /// The point that clicks, from the top-left, in the same units.
    pub hot: [u32; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Action {
    Open,
    Close,
    Show,
    Hide,
    Set,
    Save,
    OpenMenu,
    SetPause,
    Configure,
    Start,
    SaveMatch,
    LoadMatch,
    DeleteSave,
    Scale,
}

/// Who a connection is in a network game.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Seat {
    /// The player of this allyteam.
    Player(u32),
    /// Sees everything and gives no orders.
    Spectator(u32),
}

/// How a player or spectator is connected to the game.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Connection {
    /// Has not joined yet.
    Waiting,
    Connected,
    /// Connected, and its world is on the way to the game's present.
    CatchingUp,
    /// Connected, and nothing has come from it for over a second.
    Silent,
    /// Cut off; may come back.
    Lost,
    Left,
    /// Sent away because its world differs from the players': an error in
    /// its game. It may come back.
    Differs,
}

/// How one player or spectator of a network game does. Other than `you`,
/// it is all as the server of the game sees it, up to a second old.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Player {
    pub seat: Seat,
    /// This client's own seat.
    pub you: bool,
    pub connection: Connection,
    /// Since something last came from it, ms: how long it has been silent
    /// or lost.
    pub quiet_ms: u32,
    /// The round trip to it, ms (0 without a connection).
    pub ping_ms: u32,
    /// How busy its sim thread was over the last second, 0 to 1: its client
    /// says so itself. At 1 it cannot keep the game's pace.
    pub cpu: f32,
    /// How far its world was behind the game's present, ms. Some is usual:
    /// the way to it and back, and what it holds ticks to show them evenly.
    pub behind_ms: u32,
    /// Asked for another match.
    pub rematch: bool,
}

/// Input to the module, in the order it happened.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case", deny_unknown_fields)]
pub enum Event {
    /// The first event a new module instance receives.
    Started,
    /// The sim published the render world's frame of this tick.
    View { tick: u64 },
    /// The observer changed to allyteam `ally` (also sent for the first;
    /// `u32::MAX`: a spectator). What the module sees now is another
    /// observer's: a UI drops what it kept, such as a selection. The module
    /// is not restarted: its scene state stays.
    Observer { ally: u32 },
    /// Everyone in the network game, players first, as they are now: about
    /// once a second, and when someone comes or goes. Empty when the game
    /// is over; never sent in a game without a network.
    Players { players: Vec<Player> },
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
    /// A command was refused. The host also logs why. For
    /// [`Command::Configure`], [`Command::Start`] and the saves' commands
    /// `target` says why, for the player to read; a match that could not
    /// start is told to the start menu that comes back.
    Failed { action: Action, target: String },
    /// To a menu module: the menu is open as `name`. The start menu is
    /// [`START_MENU`], opened by the client before any match; any other name
    /// comes from [`Command::OpenMenu`]. `pause` is what does stand still,
    /// `online` whether the match is a network game (whose sim no client can
    /// hold), and `has_start` whether [`Command::Leave`] goes back to a start
    /// menu.
    Menu {
        name: String,
        pause: Pause,
        in_match: bool,
        online: bool,
        has_start: bool,
    },
    /// To a menu module: what stands still now, after [`Command::SetPause`].
    Paused { pause: Pause },
    /// To a menu module: the menu is closed.
    MenuClosed,
    /// To a menu module, before each [`Event::Menu`]: every setting, as it is.
    Settings { settings: Vec<Setting> },
    /// To a menu module: the maps the game can be played on, once they are
    /// read; before the first [`Event::Menu`] or soon after it.
    Maps { maps: Vec<Map> },
    /// To a menu module: the game's saves, the newest first: before each
    /// [`Event::Menu`], and when they change.
    Saves { saves: Vec<Save> },
    /// To the module that saved it: the match is saved as `save`.
    Saved { save: String },
    /// To the module that configured it: a setting has this value now. Also to
    /// the HUD, of a setting its game declares `at_once` that the menu gave
    /// another value, and again after a restart of the module.
    Configured { setting: String, value: String },
    /// The drawable size in pixels, which input positions are in, and how
    /// many of them the desktop's scale setting makes of one at 100%
    /// (`desktop`): 1.5 for 150%, and 1 where the desktop enlarges the
    /// window's picture itself. Sent after `started` and whenever one of
    /// them changes.
    Viewport { width: u32, height: u32, desktop: f32 },
    /// The pointer moved to `x`, `y` (drawable pixels from the top-left).
    /// Motion is coalesced: only the last position before the next other
    /// event is sent. `over_ui` is true when an element of an open document
    /// is under the pointer, which then takes presses and the wheel.
    Pointer { x: f32, y: f32, over_ui: bool, mods: u8 },
    /// The pointer left the window.
    PointerLeft,
    /// A press no element took, and later its release wherever it happens.
    /// A press an element took, and its release, are never sent. A press of
    /// a claimed button goes to the module only (see [`Command::Claim`]). On a
    /// release, `click` is true when the pointer stayed within a few
    /// pixels of the press.
    Button {
        button: MouseButton,
        down: bool,
        x: f32,
        y: f32,
        mods: u8,
        click: bool,
    },
    /// Wheel steps no element took; `dy` is positive away from the user.
    Wheel { x: f32, y: f32, dx: f32, dy: f32, mods: u8 },
    /// A key while no text field has focus (Enter leaves one of a single
    /// line), numbered as in [`key`]. A
    /// release is sent only for a press that was.
    Key {
        key: u8,
        down: bool,
        repeat: bool,
        mods: u8,
    },
    /// The window lost the keyboard: buttons and keys held are released
    /// without further events.
    FocusLost,
}

/// The name the client opens the start menu with ([`Event::Menu`]).
pub const START_MENU: &str = "start";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MouseButton {
    Left,
    Middle,
    Right,
    X1,
    X2,
}

/// A [`Command::Scale`] for a window of `size` pixels on a desktop of scale
/// `desktop` ([`Event::Viewport`]). A UI laid out for a screen of `design` dp
/// keeps its share of a larger window, and is never smaller than the
/// desktop's scale asks for. `player` multiplies that (the player's own
/// setting; 1). A window that would have less than `least` dp, the least the
/// layout fits, has a smaller UI instead.
pub fn scale_for(size: [u32; 2], desktop: f32, design: [f32; 2], least: [f32; 2], player: f32) -> f32 {
    let over = |of: [f32; 2]| (size[0] as f32 / of[0]).min(size[1] as f32 / of[1]);
    (over(design).max(desktop) * player).min(over(least))
}

/// Modifier bits in input events.
pub mod mods {
    pub const CTRL: u8 = 1 << 0;
    pub const SHIFT: u8 = 1 << 1;
    pub const ALT: u8 = 1 << 2;
    pub const META: u8 = 1 << 3;
    pub const CAPS_LOCK: u8 = 1 << 4;
    pub const NUM_LOCK: u8 = 1 << 5;
}

/// Key numbers in [`Event::Key`]: RmlUi's `KeyIdentifier`, by the key's
/// meaning in the current keyboard layout. Keys without a name here have
/// their RmlUi number, or 0 when RmlUi has none.
pub mod key {
    pub const SPACE: u8 = 1;
    /// `0` to `9`: `DIGIT_0 + n`.
    pub const DIGIT_0: u8 = 2;
    /// `A` to `Z`: `A + n`, or [`letter`].
    pub const A: u8 = 12;
    /// Keypad `0` to `9`: `KEYPAD_0 + n`.
    pub const KEYPAD_0: u8 = 51;
    pub const BACKSPACE: u8 = 69;
    pub const TAB: u8 = 70;
    pub const RETURN: u8 = 72;
    pub const PAUSE: u8 = 73;
    pub const ESCAPE: u8 = 81;
    pub const PAGE_UP: u8 = 86;
    pub const PAGE_DOWN: u8 = 87;
    pub const END: u8 = 88;
    pub const HOME: u8 = 89;
    pub const LEFT: u8 = 90;
    pub const UP: u8 = 91;
    pub const RIGHT: u8 = 92;
    pub const DOWN: u8 = 93;
    pub const INSERT: u8 = 98;
    pub const DELETE: u8 = 99;
    /// `F1` to `F12`: `F1 + n - 1`.
    pub const F1: u8 = 107;
    pub const LEFT_SHIFT: u8 = 138;
    pub const RIGHT_SHIFT: u8 = 139;
    pub const LEFT_CTRL: u8 = 140;
    pub const RIGHT_CTRL: u8 = 141;
    pub const LEFT_ALT: u8 = 142;
    pub const RIGHT_ALT: u8 = 143;

    /// The key for an ASCII letter, either case.
    pub const fn letter(c: char) -> Option<u8> {
        match c {
            'a'..='z' => Some(A + (c as u8 - b'a')),
            'A'..='Z' => Some(A + (c as u8 - b'A')),
            _ => None,
        }
    }
}

#[cfg(target_arch = "wasm32")]
pub mod guest {
    use super::MAX_MESSAGE_BYTES;
    use serde::{Serialize, de::DeserializeOwned};
    use std::cell::RefCell;

    #[link(wasm_import_module = "ae_ui")]
    unsafe extern "C" {
        #[link_name = "project"]
        fn project_points(points: u32, n: u32, out: u32) -> u32;
        #[link_name = "camera"]
        fn camera_words(out: u32) -> u32;
        #[link_name = "ground"]
        fn ground_points(pixels: u32, n: u32, out: u32) -> u32;
        #[link_name = "send"]
        fn send_records(stream: u64, bytes: u32, len: u32) -> u32;
        fn inbox_size() -> u32;
        fn inbox_read(ptr: u32, capacity: u32) -> u32;
    }

    /// Where ground points `(x, y)` (world units on the map) stand on the
    /// screen, in drawable pixels like input positions (they may be
    /// outside the viewport), through this frame's camera at the ground's
    /// height there: one entry per point, `None` behind the camera. Empty
    /// when the client has no camera.
    pub fn project(points: &[[f32; 2]]) -> Vec<Option<[f32; 2]>> {
        let mut out = vec![[0f32; 2]; points.len()];
        let n = unsafe { project_points(points.as_ptr() as u32, points.len() as u32, out.as_mut_ptr() as u32) };
        if n as usize != points.len() {
            return Vec::new();
        }
        out.into_iter().map(|p| (!p[0].is_nan()).then_some(p)).collect()
    }

    /// The ground point under each pixel (drawable pixels, as input
    /// positions): world `[x, height, y]` where this frame's camera ray
    /// through it first meets the ground, `None` where it meets none on the
    /// map. Empty when the client has no camera.
    pub fn ground(pixels: &[[f32; 2]]) -> Vec<Option<[f32; 3]>> {
        let mut out = vec![[0f32; 3]; pixels.len()];
        let n = unsafe { ground_points(pixels.as_ptr() as u32, pixels.len() as u32, out.as_mut_ptr() as u32) };
        if n as usize != pixels.len() {
            return Vec::new();
        }
        out.into_iter().map(|p| (!p[0].is_nan()).then_some(p)).collect()
    }

    /// Send the player's commands to the sim: `bytes` holds whole records
    /// of the game's command stream `stream` (its component id), in order.
    /// They go into the tick bundle as the player's (the sim stamps the
    /// sender field), after what was sent before. The client drops records
    /// of a stream that is not a command stream or not a whole number of
    /// them, and those sent before an observer change. False when the
    /// bytes could not be taken (over [`MAX_SEND_BYTES`](super::MAX_SEND_BYTES)
    /// in one update).
    pub fn send(stream: u64, bytes: &[u8]) -> bool {
        unsafe { send_records(stream, bytes.as_ptr() as u32, bytes.len() as u32) != 0 }
    }

    /// [`send`] one `command`, an event declared `#[component(event,
    /// command)]`. Its sender field may hold anything: the sim writes who
    /// sent it.
    pub fn send_command<C: ae_sdk::Command>(command: &C) -> bool {
        // SAFETY: a `Command` is a `repr(C)`, `Copy` struct of plain data,
        // and the bytes are only read, during the call.
        let bytes = unsafe { core::slice::from_raw_parts((command as *const C).cast::<u8>(), size_of::<C>()) };
        send(C::ID, bytes)
    }

    /// This frame's camera: world (x, height, y) to clip space,
    /// column-major, and the drawable's size in pixels (clip x and y over
    /// w map to pixels as [`project`]'s: `(c / w + 1) / 2 * size`). `None`
    /// when the client has no camera.
    pub fn camera() -> Option<([f32; 16], [f32; 2])> {
        let mut out = [0f32; 18];
        if unsafe { camera_words(out.as_mut_ptr() as u32) } != 18 {
            return None;
        }
        let mut matrix = [0f32; 16];
        matrix.copy_from_slice(&out[..16]);
        Some((matrix, [out[16], out[17]]))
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
/// `update(events)` returns the [`Command`]s to apply, in order.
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
            let commands: Vec<$crate::Command> = $update(events);
            $crate::guest::encode(commands)
        }
    };
}

#[cfg(test)]
mod tests {
    use super::scale_for;

    #[test]
    fn a_ui_grows_with_the_window_and_the_desktop_and_always_fits() {
        let scale = |size, desktop, player| scale_for(size, desktop, [1920.0, 1080.0], [1280.0, 720.0], player);
        for (size, desktop, player, want) in [
            // The design's own size, and a smaller window: as designed.
            ([1920, 1080], 1.0, 1.0, 1.0),
            ([1280, 720], 1.0, 1.0, 1.0),
            // The same share of a larger one; the desktop's scale is not
            // multiplied in again.
            ([2560, 1440], 1.0, 1.0, 4.0 / 3.0),
            ([3840, 2160], 1.0, 1.0, 2.0),
            ([3840, 2160], 2.0, 1.0, 2.0),
            // A wide one by its height.
            ([3840, 1080], 1.0, 1.0, 1.0),
            // A window on a scaled desktop: the desktop's, while that fits.
            ([1920, 1080], 1.25, 1.0, 1.25),
            ([1920, 1080], 2.0, 1.0, 1.5),
            ([640, 360], 1.0, 1.0, 0.5),
            // The player's own.
            ([3840, 2160], 1.0, 0.75, 1.5),
            ([1920, 1080], 1.0, 9.0, 1.5),
        ] {
            let got = scale(size, desktop, player);
            assert!(
                (got - want).abs() < 1e-5,
                "{size:?} at {desktop}, {player}: {got}, not {want}"
            );
        }
    }
}
