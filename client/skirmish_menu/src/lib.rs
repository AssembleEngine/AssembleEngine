//! Skirmish's menu: the start menu (`ae-client --menu`), the menu a match
//! opens with Escape (the HUD's: `client/skirmish/src/ui.rs`), and the
//! settings, which both lead to. One document, `ui/menu.rml`, shows the page
//! that is on; this module fills its `menu` data model and gives the client
//! its commands.
//!
//! What stands still is decided here and in the HUD: a match opens the menu
//! with everything still, and the settings let the scene go on under them,
//! so that what changes at once is seen.
//!
//! The settings page knows no setting by name but the volumes, whose levers
//! are the HUD's: it shows what the client lists, by kind.

#![cfg(target_arch = "wasm32")]

use ae_ui_sdk::{
    Action, Applies, Command, Declaration, Event, Model, Pause, START_MENU, Setting, SettingKind, Type, Value, json,
    key,
};
use std::cell::RefCell;
use std::collections::BTreeMap;

const MODEL: &str = "menu";
const DOCUMENT: &str = "ui/menu.rml";
/// A number with a range wider than this is typed, not slid.
const WIDEST_LEVER: f64 = 100.0;

#[derive(Default)]
struct State {
    /// The document is open, shown or hidden.
    loaded: bool,
    /// The menu is the start menu.
    start: bool,
    online: bool,
    has_start: bool,
    /// The settings' page is on.
    in_settings: bool,
    /// A match was asked for.
    loading: bool,
    /// What went wrong last, for the player.
    note: String,
    settings: Vec<Setting>,
    group: String,
    /// What is typed in a field and not given yet.
    drafts: BTreeMap<String, String>,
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
        ("label", Type::String),
        ("help", Type::String),
        ("kind", Type::String),
        ("value", Type::String),
        ("on", Type::Bool),
        ("lever", Type::Int),
        ("options", Type::list(tab.clone())),
        ("changed", Type::Bool),
        ("later", Type::Bool),
    ]);
    let fields = [
        ("title", Type::String),
        ("text", Type::String),
        ("start", Type::Bool),
        ("online", Type::Bool),
        ("has_start", Type::Bool),
        ("in_settings", Type::Bool),
        ("loading", Type::Bool),
        ("note", Type::String),
        ("groups", Type::list(tab)),
        ("rows", Type::list(row)),
    ];
    let events = [
        "play", "resume", "settings", "back", "leave", "quit", "group", "toggle", "choose", "lever", "typed", "enter",
        "reset",
    ];
    Declaration {
        models: vec![Model {
            name: MODEL.into(),
            fields: fields.into_iter().map(|(name, ty)| (name.into(), ty)).collect(),
            events: events.map(String::from).into(),
        }],
    }
}

/// A setting whose lever is a volume's: the square of the lever's part, as the
/// HUD's (`client/skirmish/src/ui.rs`, `lever_volume`).
fn is_volume(name: &str) -> bool {
    name.starts_with("volume")
}

/// The range a setting's lever covers (`None`: it has no lever).
fn lever_range(s: &Setting) -> Option<(f64, f64)> {
    match s.kind {
        SettingKind::Number {
            min: Some(min),
            max: Some(max),
            ..
        } if max - min <= WIDEST_LEVER => Some((min, max)),
        _ => None,
    }
}

/// Where a setting's lever stands, 0 to 100.
fn lever_of(s: &Setting) -> i64 {
    let (Some((min, max)), Ok(value)) = (lever_range(s), s.value.parse::<f64>()) else {
        return 0;
    };
    let part = ((value - min) / (max - min)).clamp(0.0, 1.0);
    let part = if is_volume(&s.name) { part.sqrt() } else { part };
    (part * 100.0).round() as i64
}

/// The value of a setting's lever at `at`.
fn lever_value(s: &Setting, at: i64) -> Option<String> {
    let (min, max) = lever_range(s)?;
    let part = at.clamp(0, 100) as f64 / 100.0;
    let part = if is_volume(&s.name) { part * part } else { part };
    let value = min + part * (max - min);
    let whole = matches!(s.kind, SettingKind::Number { whole: true, .. });
    Some(if whole { format!("{value:.0}") } else { short(value) })
}

/// A number without the digits an f32 brings that nobody gave.
fn short(value: f64) -> String {
    ((value * 10_000.0).round() / 10_000.0).to_string()
}

/// `volume-music` as "Volume music".
fn label(name: &str) -> String {
    let words: Vec<String> = name
        .split('-')
        .map(|word| match word {
            "ui" | "hdr" | "msaa" | "lod" | "rcsm" | "ev100" => word.to_uppercase(),
            _ => word.into(),
        })
        .collect();
    let words = words.join(" ");
    let mut letters = words.chars();
    letters
        .next()
        .map_or_else(String::new, |first| first.to_uppercase().chain(letters).collect())
}

fn row(s: &Setting, in_match: bool) -> Value {
    let options: Vec<Value> = match &s.kind {
        SettingKind::Choice(of) => of
            .iter()
            .map(|v| {
                let text = if v.is_empty() { "auto" } else { v };
                json!({"name": v, "label": text, "on": *v == s.value})
            })
            .collect(),
        _ => Vec::new(),
    };
    let kind = match s.kind {
        SettingKind::Switch => "switch",
        SettingKind::Choice(_) => "choice",
        SettingKind::Number { .. } if lever_range(s).is_some() => "lever",
        SettingKind::Number { .. } | SettingKind::Text => "text",
        SettingKind::List => "list",
    };
    let value = match kind {
        "list" => s.value.replace('\n', "; "),
        "lever" if is_volume(&s.name) => format!("{}%", lever_of(s)),
        "lever" => s.value.parse().map_or_else(|_| "auto".into(), short),
        _ => s.value.clone(),
    };
    json!({
        "name": s.name,
        "label": label(&s.name),
        "help": s.help,
        "kind": kind,
        "value": value,
        "on": s.value == "true",
        "lever": lever_of(s),
        "options": options,
        "changed": s.value != s.default,
        "later": in_match && s.applies == Applies::NextMatch,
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

    /// Turn to the settings or back. Over a match the scene goes on under the
    /// settings, and stands still again after them; its sim waits all along.
    fn turn(&mut self, in_settings: bool, commands: &mut Vec<Command>) {
        for name in self.drafts.keys().cloned().collect::<Vec<_>>() {
            self.enter(&name, commands);
        }
        self.in_settings = in_settings;
        self.note.clear();
        if !self.start && !self.online {
            commands.push(Command::SetPause {
                pause: if in_settings { Pause::SIM } else { Pause::ALL },
            });
        }
    }

    fn press(&mut self, name: &str, args: &[Value], commands: &mut Vec<Command>) {
        let text = |n: usize| args.get(n).and_then(Value::as_str).unwrap_or_default().to_string();
        match name {
            "play" => {
                self.loading = true;
                self.note.clear();
                commands.push(Command::Start);
            }
            "resume" => commands.push(Command::CloseMenu),
            "settings" => self.turn(true, commands),
            "back" => self.turn(false, commands),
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
                if let Some(s) = self.setting(&text(0)).filter(|s| lever_of(s) != at)
                    && let Some(value) = lever_value(s, at)
                {
                    self.configure(&text(0), value, commands);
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
            if !groups.contains(&s.group.as_str()) {
                groups.push(&s.group);
            }
        }
        if !groups.contains(&self.group.as_str()) {
            self.group = groups.first().map(|g| g.to_string()).unwrap_or_default();
        }
        let tabs: Vec<Value> = groups
            .iter()
            .map(|g| json!({"name": g, "label": label(g), "on": *g == self.group}))
            .collect();
        let rows: Vec<Value> = (self.settings.iter().filter(|s| s.group == self.group))
            .map(|s| row(s, !self.start))
            .collect();
        let (title, text) = match (self.start, self.online) {
            (true, _) => ("Skirmish", ""),
            (false, true) => ("Menu", "The game goes on: no player can stop a network game."),
            (false, false) => ("Paused", ""),
        };
        let now = [
            ("title", json!(title)),
            ("text", json!(text)),
            ("start", json!(self.start)),
            ("online", json!(self.online)),
            ("has_start", json!(self.has_start)),
            ("in_settings", json!(self.in_settings)),
            ("loading", json!(self.loading)),
            ("note", json!(self.note)),
            ("groups", json!(tabs)),
            ("rows", json!(rows)),
        ];
        for (field, value) in now {
            if self.shown.get(field) != Some(&value) {
                commands.push(Command::set(MODEL, field, value.clone()));
                self.shown.insert(field, value);
            }
        }
    }
}

fn update(events: Vec<Event>) -> Vec<Command> {
    STATE.with_borrow_mut(|state| {
        let mut commands = Vec::new();
        for event in events {
            match event {
                Event::Settings { settings } => state.settings = settings,
                Event::Menu {
                    name,
                    online,
                    has_start,
                    ..
                } => {
                    state.start = name == START_MENU;
                    state.online = online;
                    state.has_start = has_start;
                    state.in_settings = false;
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
                    action: Action::Configure,
                    target,
                } => state.note = target,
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
                    if state.in_settings {
                        state.turn(false, &mut commands);
                    } else if !state.start {
                        commands.push(Command::CloseMenu);
                    }
                }
                _ => {}
            }
        }
        state.show(&mut commands);
        commands
    })
}

ae_ui_sdk::export!(init, update);
