//! Skirmish's client UI: a match HUD and an intelligence panel. The look is
//! in `games/skirmish/content/ui/*.rml` and `skirmish.rcss`; this module
//! owns the state, fills the `hud` data model and handles markup events.

#![cfg(target_arch = "wasm32")]

use ae_ui_sdk::{Command, Declaration, Event, Model, RowState, Type, guest::View, json, key, mods};
use std::cell::RefCell;

const MODEL: &str = "hud";
const HUD: &str = "ui/hud.rml";
const INTEL: &str = "ui/intel.rml";
const TICKS_PER_SECOND: u64 = 30;
const PAGE: usize = 8;

#[derive(Clone, Copy, Default, PartialEq)]
enum Filter {
    #[default]
    All,
    Friendly,
    Opposition,
}

impl Filter {
    fn next(self) -> Self {
        match self {
            Self::All => Self::Friendly,
            Self::Friendly => Self::Opposition,
            Self::Opposition => Self::All,
        }
    }

    fn includes(self, state: RowState) -> bool {
        match self {
            Self::All => true,
            Self::Friendly => state == RowState::Own,
            Self::Opposition => state != RowState::Own,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::Friendly => "Friendly",
            Self::Opposition => "Opposition",
        }
    }
}

#[derive(Default)]
struct State {
    intel_open: bool,
    roster_tab: bool,
    filter: Filter,
    page: usize,
}

thread_local! {
    static STATE: RefCell<State> = RefCell::default();
}

fn init() -> Declaration {
    let contact = Type::record([("id", Type::Int), ("status", Type::String), ("own", Type::Bool)]);
    let fields = [
        ("clock", Type::String),
        ("feed", Type::Bool),
        ("own", Type::Int),
        ("seen", Type::Int),
        ("radar", Type::Int),
        ("ghosts", Type::Int),
        ("confirmed_pct", Type::Int),
        ("radar_pct", Type::Int),
        ("intel_open", Type::Bool),
        ("tab", Type::String),
        ("filter", Type::String),
        ("roster", Type::list(contact)),
        ("matches", Type::Int),
        ("page_label", Type::String),
        ("paged", Type::Bool),
    ];
    Declaration {
        models: vec![Model {
            name: MODEL.into(),
            fields: fields.into_iter().map(|(name, ty)| (name.into(), ty)).collect(),
            events: ["toggle_intel", "close_intel", "show_tab", "cycle_filter", "page"]
                .map(String::from)
                .into(),
        }],
    }
}

fn toggle_intel(state: &mut State, commands: &mut Vec<Command>) {
    state.intel_open = !state.intel_open;
    commands.push(if state.intel_open {
        Command::show(INTEL)
    } else {
        Command::hide(INTEL)
    });
}

fn update(view: Option<View>, events: Vec<Event>) -> Vec<Command> {
    STATE.with_borrow_mut(|state| {
        let mut commands = Vec::new();
        for event in events {
            match event {
                Event::Started => {
                    state.intel_open = true;
                    commands.push(Command::open(HUD));
                    commands.push(Command::open(INTEL));
                }
                // I, outside a text field, does what the button does.
                Event::Key {
                    key: pressed,
                    down: true,
                    repeat: false,
                    mods: held,
                } if Some(pressed) == key::letter('i') && held & (mods::CTRL | mods::ALT | mods::META) == 0 => {
                    toggle_intel(state, &mut commands);
                }
                Event::Ui { name, args, .. } => match name.as_str() {
                    "toggle_intel" => toggle_intel(state, &mut commands),
                    "close_intel" if state.intel_open => {
                        state.intel_open = false;
                        commands.push(Command::hide(INTEL));
                    }
                    "show_tab" => {
                        state.roster_tab = args.first().and_then(|tab| tab.as_str()) == Some("roster");
                    }
                    "cycle_filter" => {
                        state.filter = state.filter.next();
                        state.page = 0;
                    }
                    "page" => {
                        let step = args.first().and_then(|step| step.as_i64()).unwrap_or(0);
                        state.page = state.page.saturating_add_signed(step as isize);
                    }
                    _ => {}
                },
                _ => {}
            }
        }
        commands.extend(values(state, view.as_ref()));
        commands
    })
}

fn values(state: &mut State, view: Option<&View>) -> Vec<Command> {
    let set = |field, value| Command::set(MODEL, field, value);
    let mut commands = vec![
        set("intel_open", json!(state.intel_open)),
        set("tab", json!(if state.roster_tab { "roster" } else { "sensors" })),
        set("filter", json!(state.filter.label())),
        set("feed", json!(view.is_some())),
    ];
    let Some(view) = view else {
        commands.push(set("clock", json!("—")));
        return commands;
    };
    let seconds = view.tick() / TICKS_PER_SECOND;
    let mut counts = [0i64; 4];
    let mut matches = Vec::new();
    for row in view.rows() {
        counts[row.state as usize] += 1;
        if state.filter.includes(row.state) {
            matches.push(row);
        }
    }
    let [own, seen, radar, ghosts] = counts;
    let total = (own + seen + radar + ghosts).max(1);
    let pages = matches.len().div_ceil(PAGE).max(1);
    state.page = state.page.min(pages - 1);
    let first = state.page * PAGE;
    let roster: Vec<_> = matches
        .iter()
        .skip(first)
        .take(PAGE)
        .map(|row| {
            let status = match row.state {
                RowState::Own => "Friendly",
                RowState::Seen => "In sight",
                RowState::Blip => "Radar only",
                RowState::Ghost => "Last known",
            };
            json!({ "id": row.id, "status": status, "own": row.state == RowState::Own })
        })
        .collect();
    let shown = roster.len();
    commands.extend([
        set("clock", json!(format!("{:02}:{:02}", seconds / 60, seconds % 60))),
        set("own", json!(own)),
        set("seen", json!(seen)),
        set("radar", json!(radar)),
        set("ghosts", json!(ghosts)),
        set("confirmed_pct", json!((own + seen) * 100 / total)),
        set("radar_pct", json!(radar * 100 / total)),
        set("roster", json!(roster)),
        set("matches", json!(matches.len())),
        set(
            "page_label",
            json!(if shown == 0 {
                String::new()
            } else {
                format!("{}–{} of {}", first + 1, first + shown, matches.len())
            }),
        ),
        set("paged", json!(pages > 1)),
    ]);
    commands
}

ae_ui_sdk::export!(init, update);
