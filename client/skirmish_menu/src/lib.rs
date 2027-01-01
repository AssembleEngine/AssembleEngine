//! Skirmish's menu: the start menu (`ae-client --menu`), the menu a match
//! opens with Escape (the HUD's: `client/skirmish/src/ui.rs`), and the pages
//! they lead to: a new game ([`game`]), the saves ([`saves`]), the settings and
//! a word on multiplayer. One document, `ui/menu.rml`, shows the page that is
//! on; this module fills its `menu` data model and gives the client its
//! commands.
//!
//! What stands still is decided here and in the HUD: a match opens the menu
//! with everything still, and the settings let the scene go on under them,
//! so that what changes at once is seen.
//!
//! The settings page knows no setting by name: its tabs, headings, names,
//! levers and choices are what the client lists, its own settings and those
//! of `client/skirmish/src/options.rs` alike. One is this module's too: the
//! panels' size ([`scale`]). What is behind the start menu is [`art`].

#![cfg(target_arch = "wasm32")]

mod art;
mod game;
mod saves;
#[path = "../../skirmish/src/scale.rs"]
#[allow(dead_code)]
mod scale;

use ae_ui_sdk::{
    Action, Applies, Command, Curve, Declaration, Event, Model, Pause, START_MENU, Setting, SettingKind, Type, Value,
    json, key,
};
use std::cell::RefCell;
use std::collections::BTreeMap;

const MODEL: &str = "menu";
const DOCUMENT: &str = "ui/menu.rml";
/// A number of more steps than this (of one, if it says none) is typed, not
/// slid.
const MOST_STEPS: f64 = 200.0;
/// The start menu's panels, in pieces of the field behind them ([`art`]).
const MAIN_COLUMNS: i32 = 3;
const PAGE_COLUMNS: i32 = 7;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Page {
    #[default]
    Main,
    /// A new game: what to play, and where.
    Game,
    Save,
    Load,
    Settings,
    Multiplayer,
}

impl Page {
    /// Its name in the document.
    fn name(self) -> &'static str {
        match self {
            Self::Main => "main",
            Self::Game => "game",
            Self::Save => "save",
            Self::Load => "load",
            Self::Settings => "settings",
            Self::Multiplayer => "multiplayer",
        }
    }
}

#[derive(Default)]
struct State {
    /// The document is open, shown or hidden.
    loaded: bool,
    /// The menu is the start menu.
    start: bool,
    online: bool,
    has_start: bool,
    page: Page,
    /// A match was asked for.
    loading: bool,
    game: game::Game,
    saves: saves::Saves,
    /// What went wrong last, for the player.
    note: String,
    /// The save that was written last, while nothing went wrong since.
    saved: Option<String>,
    settings: Vec<Setting>,
    group: String,
    /// What is typed in a field and not given yet.
    drafts: BTreeMap<String, String>,
    /// The window's size, pixels.
    window: [u32; 2],
    /// What the art behind the start menu was laid out for last.
    art: Option<art::Room>,
    /// The model as the document has it.
    shown: BTreeMap<&'static str, Value>,
}

thread_local! {
    static STATE: RefCell<State> = RefCell::default();
}

fn init() -> Declaration {
    let tab = Type::record([("name", Type::String), ("label", Type::String), ("on", Type::Bool)]);
    let row = Type::record([
        ("name", Type::String),
        ("heading", Type::String),
        ("subheading", Type::String),
        ("label", Type::String),
        ("unit", Type::String),
        ("help", Type::String),
        ("kind", Type::String),
        ("value", Type::String),
        ("on", Type::Bool),
        ("lever", Type::Int),
        ("options", Type::list(tab.clone())),
        ("changed", Type::Bool),
        ("at_once", Type::Bool),
        ("waits", Type::Bool),
        ("idle", Type::Bool),
    ]);
    let fields = [
        ("title", Type::String),
        ("text", Type::String),
        ("start", Type::Bool),
        ("online", Type::Bool),
        ("has_start", Type::Bool),
        ("page", Type::String),
        ("loading", Type::Bool),
        ("note", Type::String),
        ("fine", Type::Bool),
        ("groups", Type::list(tab)),
        ("rows", Type::list(row)),
    ];
    let fields = fields.into_iter().chain(game::fields()).chain(saves::fields());
    let fields = fields.chain(art::fields());
    let events = [
        "go", "begin", "restart", "resume", "leave", "quit", "group", "toggle", "choose", "lever", "typed", "enter",
        "reset", "map", "kind", "side", "units", "save", "pick", "load", "delete",
    ];
    Declaration {
        models: vec![Model {
            name: MODEL.into(),
            fields: fields.map(|(name, ty)| (name.into(), ty)).collect(),
            events: events.map(String::from).into(),
        }],
    }
}

/// A setting's lever.
struct Lever {
    min: f64,
    max: f64,
    step: Option<f64>,
    whole: bool,
    curve: Curve,
}

impl Lever {
    /// `None`: a number of no range, or of too wide a one, is typed.
    fn of(s: &Setting) -> Option<Self> {
        let SettingKind::Number {
            whole,
            min,
            max,
            step,
            curve,
            ..
        } = s.kind
        else {
            return None;
        };
        let (min, max) = (min?, max?);
        ((max - min) / step.unwrap_or(1.0) <= MOST_STEPS).then_some(Self {
            min,
            max,
            step,
            whole,
            curve,
        })
    }

    /// Where it stands at `value`, 0 to 100.
    fn at(&self, value: &str) -> i64 {
        let Ok(value) = value.parse::<f64>() else { return 0 };
        let part = ((value - self.min) / (self.max - self.min)).clamp(0.0, 1.0);
        let part = match self.curve {
            Curve::Even => part,
            Curve::Loudness => part.sqrt(),
        };
        (part * 100.0).round() as i64
    }

    /// The value at `at`.
    fn value(&self, at: i64) -> String {
        let part = at.clamp(0, 100) as f64 / 100.0;
        let part = match self.curve {
            Curve::Even => part,
            Curve::Loudness => part * part,
        };
        let mut up = part * (self.max - self.min);
        if let Some(step) = self.step.or(self.whole.then_some(1.0)) {
            up = (up / step).round() * step;
        }
        short((self.min + up).min(self.max))
    }
}

/// A number without the digits an f32 brings that nobody gave.
fn short(value: f64) -> String {
    ((value * 10_000.0).round() / 10_000.0).to_string()
}

/// A setting's row; `before` is the one above it, whose headings it shares.
fn row(s: &Setting, before: Option<&Setting>, in_match: bool) -> Value {
    let same = before.is_some_and(|b| b.section == s.section);
    let heading = if same { "" } else { &s.section };
    let under = before.is_some_and(|b| same && b.subsection == s.subsection);
    let subheading = if under { "" } else { &s.subsection };
    let options: Vec<Value> = match &s.kind {
        SettingKind::Choice(of) => of
            .iter()
            .map(|c| json!({"name": c.value, "label": c.label, "on": c.value == s.value}))
            .collect(),
        _ => Vec::new(),
    };
    let lever = Lever::of(s);
    let unit = match &s.kind {
        SettingKind::Number { unit, .. } => unit.as_str(),
        _ => "",
    };
    let kind = match s.kind {
        SettingKind::Switch => "switch",
        SettingKind::Choice(_) => "choice",
        SettingKind::Number { .. } if lever.is_some() => "lever",
        SettingKind::Number { .. } | SettingKind::Text => "text",
        SettingKind::List => "list",
    };
    let value = match kind {
        "list" => s.value.replace('\n', "; "),
        "lever" => match (&lever, s.value.parse()) {
            (Some(l), _) if l.curve == Curve::Loudness => format!("{}%", l.at(&s.value)),
            (_, Ok(value)) => format!("{} {unit}", short(value)).trim_end().into(),
            _ => "auto".into(),
        },
        _ => s.value.clone(),
    };
    json!({
        "name": s.name,
        "heading": heading,
        "subheading": subheading,
        "label": s.label,
        "unit": if kind == "text" { unit } else { "" },
        "help": s.idle.as_ref().unwrap_or(&s.help),
        "idle": s.idle.is_some(),
        "kind": kind,
        "value": value,
        "on": s.value == "true",
        "lever": lever.map_or(0, |l| l.at(&s.value)),
        "options": options,
        "changed": s.value != s.default,
        "at_once": in_match && s.applies == Applies::Now && s.idle.is_none(),
        "waits": in_match && s.applies == Applies::NextMatch && s.idle.is_none(),
    })
}

impl State {
    fn setting(&self, name: &str) -> Option<&Setting> {
        self.settings.iter().find(|s| s.name == name)
    }

    /// Give `value` to a setting unless it has it.
    fn configure(&mut self, name: &str, value: String, commands: &mut Vec<Command>) {
        if self.setting(name).is_some_and(|s| s.value != value) {
            commands.push(Command::configure(name, value));
        }
    }

    /// Give what was typed in a field.
    fn enter(&mut self, name: &str, commands: &mut Vec<Command>) {
        let Some(text) = self.drafts.remove(name) else { return };
        let list = self.setting(name).is_some_and(|s| s.kind == SettingKind::List);
        let value = if list {
            let lines: Vec<&str> = text.split(';').map(str::trim).filter(|l| !l.is_empty()).collect();
            lines.join("\n")
        } else {
            text.trim().to_string()
        };
        self.configure(name, value, commands);
    }

    /// Turn to a page. Over a match the scene goes on under the settings, and
    /// stands still again after them; its sim waits all along.
    fn turn(&mut self, page: Page, commands: &mut Vec<Command>) {
        for name in self.drafts.keys().cloned().collect::<Vec<_>>() {
            self.enter(&name, commands);
        }
        let was = std::mem::replace(&mut self.page, page);
        self.note.clear();
        self.saved = None;
        self.saves.doomed.clear();
        match page {
            Page::Save => self.saves.suggest(&game::map_title(&self.game.map)),
            Page::Game => self.game.read(&self.settings),
            _ => {}
        }
        if !self.start && !self.online && (was == Page::Settings) != (page == Page::Settings) {
            commands.push(Command::SetPause {
                pause: if page == Page::Settings { Pause::SIM } else { Pause::ALL },
            });
        }
    }

    /// Begin a match.
    fn begin(&mut self, command: Command, commands: &mut Vec<Command>) {
        self.loading = true;
        self.note.clear();
        commands.push(command);
    }

    fn press(&mut self, name: &str, args: &[Value], commands: &mut Vec<Command>) {
        let text = |n: usize| args.get(n).and_then(Value::as_str).unwrap_or_default().to_string();
        match name {
            "go" => {
                let page = match text(0).as_str() {
                    "game" => Page::Game,
                    "save" => Page::Save,
                    "load" => Page::Load,
                    "settings" => Page::Settings,
                    "multiplayer" => Page::Multiplayer,
                    _ => Page::Main,
                };
                self.turn(page, commands);
            }
            "begin" => {
                commands.extend(self.game.settings());
                self.begin(Command::Start, commands);
            }
            "restart" => self.begin(Command::Start, commands),
            "map" => self.game.take_map(&text(0)),
            "kind" => self.game.take_kind(&text(0)),
            "side" => self.game.side = args.first().and_then(Value::as_i64).unwrap_or_default(),
            "units" => self.game.units = text(0),
            "save" => {
                self.note.clear();
                self.saved = None;
                commands.extend(self.saves.save());
            }
            "pick" => self.saves.name = text(0),
            "load" => self.begin(Command::LoadMatch { save: text(0) }, commands),
            "delete" => commands.extend(self.saves.delete(&text(0))),
            "resume" => commands.push(Command::CloseMenu),
            "leave" => commands.push(Command::Leave),
            "quit" => commands.push(Command::Quit),
            "group" => self.group = text(0),
            "toggle" => {
                if let Some(s) = self.setting(&text(0)) {
                    let value = (s.value != "true").to_string();
                    self.configure(&text(0), value, commands);
                }
            }
            "choose" => self.configure(&text(0), text(1), commands),
            // (A lever put where its value is moves nothing: the value may lie
            // between two of its steps.)
            "lever" => {
                let at = args.get(1).and_then(Value::as_f64).unwrap_or_default().round() as i64;
                if let Some(s) = self.setting(&text(0))
                    && let Some(lever) = Lever::of(s).filter(|l| l.at(&s.value) != at)
                {
                    self.configure(&text(0), lever.value(at), commands);
                }
            }
            "typed" => {
                self.drafts.insert(text(0), text(1));
                if args.get(2).and_then(Value::as_bool) == Some(true) {
                    self.enter(&text(0), commands);
                }
            }
            "enter" => self.enter(&text(0), commands),
            "reset" => {
                self.drafts.remove(&text(0));
                commands.push(Command::configure(&text(0), ""));
            }
            _ => {}
        }
    }

    /// Set what changed in the document's model.
    fn show(&mut self, commands: &mut Vec<Command>) {
        let mut groups: Vec<&str> = Vec::new();
        for s in &self.settings {
            if !groups.contains(&s.tab.as_str()) {
                groups.push(&s.tab);
            }
        }
        if !groups.contains(&self.group.as_str()) {
            self.group = groups.first().map(|g| g.to_string()).unwrap_or_default();
        }
        let tabs: Vec<Value> = groups
            .iter()
            .map(|g| json!({"name": g, "label": g, "on": *g == self.group}))
            .collect();
        let of: Vec<&Setting> = self.settings.iter().filter(|s| s.tab == self.group).collect();
        let rows: Vec<Value> = (of.iter().enumerate())
            .map(|(i, s)| row(s, i.checked_sub(1).map(|b| of[b]), !self.start))
            .collect();
        let (title, text) = match (self.start, self.online) {
            (true, _) => ("Skirmish", ""),
            (false, true) => ("Menu", "The game goes on: no player can stop a network game."),
            (false, false) => ("Paused", ""),
        };
        let note = match &self.saved {
            _ if self.loading => "Loading the match…".into(),
            Some(save) if self.note.is_empty() => format!("Saved as “{save}”."),
            _ => self.note.clone(),
        };
        let now = [
            ("title", json!(title)),
            ("text", json!(text)),
            ("start", json!(self.start)),
            ("online", json!(self.online)),
            ("has_start", json!(self.has_start)),
            ("page", json!(self.page.name())),
            ("loading", json!(self.loading)),
            ("note", json!(note)),
            ("fine", json!(self.loading || self.note.is_empty())),
            ("groups", json!(tabs)),
            ("rows", json!(rows)),
        ];
        let room = self.start.then(|| {
            let (columns, rows) = match self.page {
                Page::Main if self.loading => (MAIN_COLUMNS, Some(2)),
                // (What went wrong may take some lines.)
                Page::Main => (MAIN_COLUMNS, Some(if note.is_empty() { 3 } else { 4 })),
                _ => (PAGE_COLUMNS, None),
            };
            art::Room {
                window: self.window,
                pixels: scale::pixels(),
                columns,
                rows,
            }
        });
        let art = (room != self.art).then(|| art::values(room));
        self.art = room;
        let now = now.into_iter().chain(self.game.values()).chain(self.saves.values());
        for (field, value) in now.chain(art.into_iter().flatten()) {
            if self.shown.get(field) != Some(&value) {
                commands.push(Command::set(MODEL, field, value.clone()));
                self.shown.insert(field, value);
            }
        }
    }
}

fn update(events: Vec<Event>) -> Vec<Command> {
    scale::hear(&events);
    STATE.with_borrow_mut(|state| {
        let mut commands = Vec::new();
        for event in events {
            match event {
                Event::Viewport { width, height, .. } => state.window = [width, height],
                Event::Settings { settings } => {
                    state.settings = settings;
                    // (The game's own may come late: what is being chosen for
                    // a new game stays.)
                    if state.page != Page::Game {
                        state.game.read(&state.settings);
                    }
                }
                Event::Maps { maps } => {
                    state.game.take_maps(maps);
                    state.game.read(&state.settings);
                }
                Event::Saves { saves } => state.saves.take(saves),
                Event::Saved { save } => {
                    state.saves.busy = false;
                    state.note.clear();
                    state.saved = Some(save);
                }
                Event::Menu {
                    name,
                    online,
                    has_start,
                    ..
                } => {
                    state.start = name == START_MENU;
                    state.online = online;
                    state.has_start = has_start;
                    state.page = Page::Main;
                    state.saved = None;
                    state.saves.busy = false;
                    state.saves.doomed.clear();
                    state.loading = false;
                    state.note.clear();
                    commands.push(if state.loaded {
                        Command::show(DOCUMENT)
                    } else {
                        Command::open(DOCUMENT)
                    });
                    state.loaded = true;
                }
                Event::MenuClosed => {
                    state.drafts.clear();
                    commands.push(Command::hide(DOCUMENT));
                }
                Event::Configured { setting, value } => {
                    state.note.clear();
                    if let Some(s) = state.settings.iter_mut().find(|s| s.name == setting) {
                        s.value = value;
                    }
                }
                Event::Failed {
                    action: Action::Configure | Action::DeleteSave,
                    target,
                } => state.note = target,
                Event::Failed {
                    action: Action::SaveMatch,
                    target,
                } => {
                    state.saves.busy = false;
                    state.note = format!("Not saved: {target}");
                }
                Event::Failed {
                    action: Action::LoadMatch,
                    target,
                } => {
                    state.loading = false;
                    state.note = format!("The save could not be loaded: {target}");
                }
                Event::Changed { field, value, .. } if field == saves::NAME => {
                    state.saves.name = value.as_str().unwrap_or_default().into();
                    state.shown.insert(saves::NAME, value);
                }
                Event::Failed {
                    action: Action::Start,
                    target,
                } => {
                    state.loading = false;
                    state.note = format!("The match could not start: {target}");
                }
                Event::Ui { name, args, .. } => state.press(&name, &args, &mut commands),
                Event::Key {
                    key: key::ESCAPE,
                    down: true,
                    repeat: false,
                    ..
                } if !state.loading => {
                    if state.page != Page::Main {
                        state.turn(Page::Main, &mut commands);
                    } else if !state.start {
                        commands.push(Command::CloseMenu);
                    }
                }
                _ => {}
            }
        }
        if let Some(s) = state.setting(scale::KEY) {
            scale::set(&s.value);
        }
        commands.extend(scale::ask());
        state.show(&mut commands);
        commands
    })
}

ae_ui_sdk::export!(init, update);
