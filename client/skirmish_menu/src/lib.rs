//! Skirmish's menu: the start menu (`ae-client --menu`), the pause menu that
//! the HUD opens over a match (Escape, `client/skirmish/src/ui.rs`), and the
//! settings behind both. Its document is `ui/menu.rml`.
//!
//! The settings page has no list of its own: the engine tells every setting
//! the client has ([`Event::Settings`]), and each is shown by its kind.

// (The host's tests call no `init` or `update`.)
#![cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]

use ae_ui_sdk::{
    Action, Applies, Command, Declaration, Event, Model, START_MENU, Setting, SettingKind, Type, json, key,
};
use std::cell::RefCell;

const DOCUMENT: &str = "ui/menu.rml";
const MODEL: &str = "menu";

/// Units a side a new game offers; the empty one leaves it to the client and the map.
const ARMIES: [(&str, &str); 4] = [("", "Default"), ("100", "100"), ("1000", "1000"), ("5000", "5000")];
/// Who plays: the settings `battle` and `battle2`.
const SIDES: [(&str, &str); 3] = [
    ("play", "You"),
    ("battle", "Bots, on open ground"),
    ("battle2", "Bots, across the river"),
];

#[derive(Clone, Copy, Debug, Default, PartialEq)]
enum Page {
    /// The start menu's first page, or the pause menu's.
    #[default]
    Main,
    New,
    Settings,
    /// A match is on its way.
    Loading,
}

#[derive(Default)]
struct State {
    open: bool,
    page: Page,
    in_match: bool,
    online: bool,
    paused: bool,
    settings: Vec<Setting>,
    group: String,
    /// Text typed and not entered yet: the setting's name and the text.
    typed: Option<(String, String)>,
    /// What went wrong, for the player.
    note: String,
    /// A setting that the match on the screen does not have yet was changed.
    waits: bool,
}

impl State {
    fn setting(&self, name: &str) -> Option<&Setting> {
        self.settings.iter().find(|s| s.name == name)
    }

    fn value(&self, name: &str) -> &str {
        self.setting(name).map_or("", |s| &s.value)
    }

    fn sides(&self) -> &'static str {
        match (self.value("battle"), self.value("battle2")) {
            ("true", _) => "battle",
            (_, "true") => "battle2",
            _ => "play",
        }
    }

    fn groups(&self) -> Vec<&str> {
        let mut groups: Vec<&str> = Vec::new();
        for s in &self.settings {
            if !groups.contains(&s.group.as_str()) {
                groups.push(&s.group);
            }
        }
        groups
    }

    /// The value of `name`'s neighbour `step` away among its choices.
    fn turned(&self, name: &str, step: i64) -> Option<String> {
        let s = self.setting(name)?;
        match &s.kind {
            SettingKind::Switch => Some((s.value != "true").to_string()),
            SettingKind::Choice(choices) => {
                let n = choices.len() as i64;
                let at = choices.iter().position(|c| *c == s.value);
                let to = at.map_or(0, |at| (at as i64 + step).rem_euclid(n.max(1)));
                choices.get(to as usize).cloned()
            }
            _ => None,
        }
    }

    fn event(&mut self, event: Event, commands: &mut Vec<Command>) {
        match event {
            Event::Started => commands.push(Command::open(DOCUMENT)),
            Event::Settings { settings } => {
                self.settings = settings;
                if !self.groups().contains(&self.group.as_str()) {
                    self.group = self.groups().first().map_or_else(String::new, |g| (*g).into());
                }
            }
            Event::Menu {
                name,
                pause,
                in_match,
                online,
            } => {
                *self = Self {
                    open: true,
                    page: if name == "settings" { Page::Settings } else { Page::Main },
                    in_match: in_match && name != START_MENU,
                    online,
                    paused: pause.sim,
                    settings: std::mem::take(&mut self.settings),
                    group: std::mem::take(&mut self.group),
                    ..Self::default()
                };
            }
            Event::MenuClosed => self.open = false,
            Event::Configured { setting, value } => {
                self.note.clear();
                if let Some(s) = self.settings.iter_mut().find(|s| s.name == setting) {
                    self.waits |= s.value != value && s.applies == Applies::NextMatch;
                    s.value = value;
                }
            }
            Event::Failed { action, target } => {
                if action == Action::Start && self.page == Page::Loading {
                    self.page = Page::Main;
                }
                if matches!(action, Action::Start | Action::Configure) {
                    self.note = target;
                }
            }
            Event::Key {
                key: key::ESCAPE,
                down: true,
                repeat: false,
                ..
            } => self.back(commands),
            Event::Ui { name, args, .. } => {
                let text = |i: usize| {
                    args.get(i)
                        .map(|v| v.as_str().map_or_else(|| v.to_string(), String::from))
                };
                self.press(
                    &name,
                    &text(0).unwrap_or_default(),
                    &text(1).unwrap_or_default(),
                    commands,
                );
                // A field's Enter comes with its text.
                if name == "typed"
                    && args
                        .get(2)
                        .is_some_and(|v| v.as_bool() == Some(true) || v.as_i64() == Some(1))
                {
                    self.enter(commands);
                }
            }
            _ => {}
        }
    }

    /// One page back, and out of a match's menu.
    fn back(&mut self, commands: &mut Vec<Command>) {
        self.typed = None;
        self.note.clear();
        match self.page {
            Page::Main if self.in_match => commands.push(Command::CloseMenu),
            Page::Main | Page::Loading => {}
            Page::New | Page::Settings => self.page = Page::Main,
        }
    }

    /// The text typed is the setting's.
    fn enter(&mut self, commands: &mut Vec<Command>) {
        if let Some((name, text)) = self.typed.take()
            && text != self.value(&name)
        {
            commands.push(Command::configure(&name, text));
        }
    }

    fn press(&mut self, name: &str, first: &str, second: &str, commands: &mut Vec<Command>) {
        match name {
            "resume" => commands.push(Command::CloseMenu),
            "back" => self.back(commands),
            "new_game" => self.page = Page::New,
            "settings" => self.page = Page::Settings,
            "start" => {
                self.enter(commands);
                self.note.clear();
                self.page = Page::Loading;
                commands.push(Command::Start);
            }
            "leave" => commands.push(Command::Leave),
            "quit" => commands.push(Command::Quit),
            "group" => {
                self.enter(commands);
                self.group = first.into();
            }
            "army" => commands.push(Command::configure("units", first)),
            "side" => {
                // (Off first: a game has one of them at most.)
                for (setting, on) in [("battle", first == "battle"), ("battle2", first == "battle2")] {
                    commands.push(Command::configure(setting, on));
                }
            }
            "turn" => {
                if let Some(value) = self.turned(first, second.parse().unwrap_or(1)) {
                    commands.push(Command::configure(first, value));
                }
            }
            // Moved, or put where its value is: that sets nothing.
            "slide" => {
                if let (Some(s), Ok(to)) = (self.setting(first), second.parse::<f64>())
                    && let Some(range) = Range::of(s)
                    && range.step_of(to) != range.step_of(range.at)
                {
                    commands.push(Command::configure(first, range.text(to)));
                }
            }
            "typed" => {
                if second != self.value(first) || self.typed.is_some() {
                    self.typed = Some((first.into(), second.into()));
                }
            }
            "entered" => self.enter(commands),
            "reset" => {
                self.typed = None;
                commands.push(Command::configure(first, ""));
            }
            _ => {}
        }
    }

    /// The model's values.
    fn show(&self) -> Vec<(&'static str, ae_ui_sdk::Value)> {
        let picks = |of: &[(&str, &str)], on: &str| -> ae_ui_sdk::Value {
            of.iter()
                .map(|(value, label)| json!({"value": value, "label": label, "on": *value == on}))
                .collect()
        };
        // A page's settings only, as many as there may be.
        let rows: ae_ui_sdk::Value = match self.page {
            Page::Settings => (self.settings.iter().filter(|s| s.group == self.group))
                .map(row)
                .collect(),
            _ => json!([]),
        };
        let groups: ae_ui_sdk::Value = (self.groups().iter())
            .map(|g| json!({"value": g, "label": label(g), "on": **g == self.group}))
            .collect();
        let page = match self.page {
            Page::Main if self.in_match => "pause",
            Page::Main => "start",
            Page::New => "new",
            Page::Settings => "settings",
            Page::Loading => "loading",
        };
        let status = match (self.online, self.paused) {
            _ if !self.in_match => "",
            (true, _) => "The others play on",
            (_, true) => "Paused",
            _ => "The game goes on",
        };
        let units = self.setting("units").map_or("", |s| match s.value == s.default {
            true => "",
            false => &s.value,
        });
        vec![
            ("open", json!(self.open)),
            ("page", json!(page)),
            ("in_match", json!(self.in_match)),
            ("online", json!(self.online)),
            ("status", json!(status)),
            ("note", json!(self.note)),
            ("waits", json!(self.waits && self.in_match)),
            ("armies", picks(&ARMIES, units)),
            ("sides", picks(&SIDES, self.sides())),
            ("groups", groups),
            ("rows", rows),
        ]
    }
}

/// A number between two ends, as a lever.
struct Range {
    min: f64,
    max: f64,
    step: f64,
    at: f64,
}

impl Range {
    /// None: a lever would be too coarse for it, or it has no value yet.
    fn of(s: &Setting) -> Option<Self> {
        let SettingKind::Number {
            whole,
            min: Some(min),
            max: Some(max),
        } = s.kind
        else {
            return None;
        };
        let step = if whole { 1.0 } else { (max - min) / 100.0 };
        let fine = step <= 1.0 && max - min <= 100.0;
        Some(Self {
            min,
            max,
            step,
            at: s.value.parse().ok().filter(|_| fine)?,
        })
    }

    fn step_of(&self, value: f64) -> i64 {
        ((value - self.min) / self.step).round() as i64
    }

    fn text(&self, value: f64) -> String {
        let value = (self.min + self.step_of(value) as f64 * self.step).clamp(self.min, self.max);
        // (Past the sum's last bits.)
        ((value * 1e4).round() / 1e4).to_string()
    }
}

/// `volume-music`: "Volume music".
fn label(name: &str) -> String {
    let mut chars = name.chars();
    let first = chars.next().map(|c| c.to_ascii_uppercase());
    first
        .into_iter()
        .chain(chars.map(|c| if c == '-' { ' ' } else { c }))
        .collect()
}

fn row(s: &Setting) -> ae_ui_sdk::Value {
    let range = Range::of(s);
    let (kind, value) = match &s.kind {
        SettingKind::Switch => (
            "turn",
            match s.value.as_str() {
                "true" => "On",
                "false" => "Off",
                _ => "Automatic",
            },
        ),
        SettingKind::Choice(_) if s.value.is_empty() => ("turn", "Automatic"),
        SettingKind::Choice(_) => ("turn", s.value.as_str()),
        // (A list's lines are typed as on the command line, one at a time:
        // the page only shows and clears them.)
        SettingKind::List => ("list", s.value.as_str()),
        _ if range.is_some() => ("slide", s.value.as_str()),
        _ => ("text", s.value.as_str()),
    };
    let (min, max, step, at) = range.map_or((0.0, 1.0, 1.0, 0.0), |r| (r.min, r.max, r.step, r.at));
    json!({
        "name": s.name,
        "label": label(&s.name),
        "help": s.help.replace('`', ""),
        "kind": kind,
        "value": value,
        "min": min,
        "max": max,
        "step": step,
        "at": at,
        "changed": s.value != s.default,
        "later": s.applies == Applies::NextMatch,
    })
}

thread_local! {
    static STATE: RefCell<State> = RefCell::default();
}

fn init() -> Declaration {
    let pick = Type::list(Type::record([
        ("value", Type::String),
        ("label", Type::String),
        ("on", Type::Bool),
    ]));
    let row = Type::record([
        ("name", Type::String),
        ("label", Type::String),
        ("help", Type::String),
        ("kind", Type::String),
        ("value", Type::String),
        ("min", Type::Float),
        ("max", Type::Float),
        ("step", Type::Float),
        ("at", Type::Float),
        ("changed", Type::Bool),
        ("later", Type::Bool),
    ]);
    let fields = [
        ("open", Type::Bool),
        ("page", Type::String),
        ("in_match", Type::Bool),
        ("online", Type::Bool),
        ("status", Type::String),
        ("note", Type::String),
        ("waits", Type::Bool),
        ("armies", pick.clone()),
        ("sides", pick.clone()),
        ("groups", pick),
        ("rows", Type::list(row)),
    ];
    let events = [
        "resume", "back", "new_game", "settings", "start", "leave", "quit", "group", "army", "side", "turn", "slide",
        "typed", "entered", "reset",
    ];
    Declaration {
        models: vec![Model {
            name: MODEL.into(),
            fields: fields.into_iter().map(|(name, ty)| (name.into(), ty)).collect(),
            events: events.map(String::from).into(),
        }],
    }
}

fn update(events: Vec<Event>) -> Vec<Command> {
    STATE.with_borrow_mut(|state| {
        let mut commands = Vec::new();
        for event in events {
            state.event(event, &mut commands);
        }
        commands.extend((state.show().into_iter()).map(|(field, value)| Command::set(MODEL, field, value)));
        commands
    })
}

#[cfg(target_arch = "wasm32")]
ae_ui_sdk::export!(init, update);

#[cfg(test)]
mod tests {
    use super::*;
    use ae_ui_sdk::Pause;

    fn setting(name: &str, kind: SettingKind, value: &str) -> Setting {
        Setting {
            name: name.into(),
            group: "game".into(),
            help: String::new(),
            kind,
            value: value.into(),
            default: value.into(),
            applies: Applies::NextMatch,
        }
    }

    fn opened(name: &str) -> State {
        let number = |min, max| SettingKind::Number { whole: false, min, max };
        let mut state = State::default();
        let events = [
            Event::Settings {
                settings: vec![
                    setting("units", number(Some(0.0), None), "10"),
                    setting("volume", number(Some(0.0), Some(1.0)), "0.7"),
                    setting(
                        "msaa",
                        SettingKind::Choice(["1", "2", "4"].map(String::from).into()),
                        "4",
                    ),
                    setting("shadows", SettingKind::Switch, "true"),
                ],
            },
            Event::Menu {
                name: name.into(),
                pause: Pause::SIM,
                in_match: name != START_MENU,
                online: false,
            },
        ];
        for event in events {
            state.event(event, &mut Vec::new());
        }
        state
    }

    fn pressed(state: &mut State, name: &str, first: &str, second: &str) -> Vec<Command> {
        let mut commands = Vec::new();
        state.press(name, first, second, &mut commands);
        commands
    }

    #[test]
    fn each_kind_of_setting_gives_its_next_value() {
        let mut state = opened("settings");
        assert_eq!(state.page, Page::Settings);
        for (name, step, value) in [("msaa", "1", "1"), ("msaa", "-1", "2"), ("shadows", "1", "false")] {
            assert_eq!(
                pressed(&mut state, "turn", name, step),
                [Command::configure(name, value)]
            );
        }
        assert_eq!(pressed(&mut state, "slide", "volume", "0.7"), [], "put where it is");
        assert_eq!(
            pressed(&mut state, "slide", "volume", "0.35"),
            [Command::configure("volume", "0.35")]
        );
        assert_eq!(pressed(&mut state, "typed", "units", "50"), []);
        assert_eq!(
            pressed(&mut state, "entered", "", ""),
            [Command::configure("units", "50")]
        );
        assert_eq!(pressed(&mut state, "entered", "", ""), [], "once");
    }

    #[test]
    fn escape_goes_back_and_then_out_of_a_match_only() {
        for (name, closes) in [(START_MENU, false), ("pause", true)] {
            let mut state = opened(name);
            pressed(&mut state, "settings", "", "");
            let mut commands = Vec::new();
            state.back(&mut commands);
            assert_eq!((state.page, commands.len()), (Page::Main, 0));
            state.back(&mut commands);
            assert_eq!(commands == [Command::CloseMenu], closes, "{name}");
        }
    }

    #[test]
    fn a_match_that_does_not_start_says_why() {
        let mut state = opened(START_MENU);
        assert_eq!(pressed(&mut state, "start", "", ""), [Command::Start]);
        assert_eq!(state.page, Page::Loading);
        let failed = Event::Failed {
            action: Action::Start,
            target: "no such map".into(),
        };
        state.event(failed, &mut Vec::new());
        assert_eq!((state.page, state.note.as_str()), (Page::Main, "no such map"));
    }
}
