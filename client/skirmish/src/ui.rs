//! Skirmish's HUD, the UI half of its client module: a match HUD, an intelligence panel and the unit
//! selection. The look is in `games/skirmish/content/ui/*.rml` and
//! `skirmish.rcss`; this module owns the state, fills the `hud` data model,
//! handles markup events and picks units with the left button (a click
//! picks the nearest own unit, a drag those in its box, Shift adds).

#![cfg(target_arch = "wasm32")]

use ae_ui_sdk::{Command, Declaration, Event, Model, MouseButton, RowState, Type, guest::View, json, key, mods};
use std::cell::RefCell;
use std::collections::BTreeSet;

const MODEL: &str = "hud";
const HUD: &str = "ui/hud.rml";
const INTEL: &str = "ui/intel.rml";
const SELECT: &str = "ui/select.rml";
/// A click picks the nearest own unit this close on the screen (pixels).
const PICK_RADIUS: f32 = 24.0;
/// A press that moves this far (pixels, summed over both axes) is a drag.
const DRAG: f32 = 6.0;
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
    /// Where the left button went down, and where the pointer is now.
    press: Option<([f32; 2], [f32; 2])>,
    selected: BTreeSet<u32>,
    /// Bumped whenever `selected` changes.
    version: u64,
    /// The selection as row bits for the last two view ticks it was
    /// computed at (the stream the scene draws may be a tick behind the
    /// view the UI read).
    bits: Vec<Bits>,
}

/// The selection as one bit per row of the view of `tick`, made from
/// selection `version`.
struct Bits {
    tick: u64,
    version: u64,
    words: Vec<u32>,
}

impl State {
    fn dragging(&self) -> Option<[f32; 4]> {
        let ([x0, y0], [x1, y1]) = self.press?;
        ((x1 - x0).abs() + (y1 - y0).abs() >= DRAG).then(|| [x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)])
    }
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
        ("selected", Type::Int),
        ("dragging", Type::Bool),
        ("box_left", Type::Int),
        ("box_top", Type::Int),
        ("box_width", Type::Int),
        ("box_height", Type::Int),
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
        let before = state.selected.clone();
        let mut commands = Vec::new();
        for event in events {
            match event {
                Event::Started => {
                    state.intel_open = true;
                    // The selection box first: it draws below the panels.
                    commands.push(Command::open(SELECT));
                    commands.push(Command::open(HUD));
                    commands.push(Command::open(INTEL));
                    // The left button picks units; the world keeps the right
                    // button (orders, camera) and the wheel.
                    commands.push(Command::claim(&[MouseButton::Left], false));
                }
                Event::Button {
                    button: MouseButton::Left,
                    down,
                    x,
                    y,
                    mods: held,
                    ..
                } => {
                    if down {
                        state.press = Some(([x, y], [x, y]));
                    } else if let Some((start, _)) = state.press.take() {
                        state.press = Some((start, [x, y]));
                        let picked = pick(state, view.as_ref());
                        state.press = None;
                        if held & mods::SHIFT == 0 {
                            state.selected.clear();
                        }
                        state.selected.extend(picked);
                        commands.push(Command::select(state.selected.iter().copied()));
                    }
                }
                Event::Pointer { x, y, .. } => {
                    if let Some((_, at)) = &mut state.press {
                        *at = [x, y];
                    }
                }
                Event::FocusLost => state.press = None,
                // Another observer's rows: its ids are new.
                Event::Observer { .. } => {
                    state.press = None;
                    state.page = 0;
                    if !state.selected.is_empty() {
                        state.selected.clear();
                        commands.push(Command::select([]));
                    }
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
        if state.selected != before {
            state.version += 1;
        }
        commands
    })
}

/// The own units the finished press picks: in the drag box, or the nearest
/// within [`PICK_RADIUS`] of a click.
fn pick(state: &State, view: Option<&View>) -> Vec<u32> {
    let (Some(view), Some((_, [x, y]))) = (view, state.press) else {
        return Vec::new();
    };
    let own = (0..view.rows().count() as u32).filter_map(|index| {
        let row = view.row(index)?;
        (row.state == RowState::Own).then_some((row.id, view.screen(index)?))
    });
    match state.dragging() {
        Some([left, top, right, bottom]) => own
            .filter(|(_, (ux, uy))| (left..=right).contains(ux) && (top..=bottom).contains(uy))
            .map(|(id, _)| id)
            .collect(),
        None => own
            .map(|(id, (ux, uy))| (id, (ux - x).hypot(uy - y)))
            .filter(|&(_, distance)| distance <= PICK_RADIUS)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(id, _)| id)
            .into_iter()
            .collect(),
    }
}

fn values(state: &mut State, view: Option<&View>) -> Vec<Command> {
    let set = |field, value| Command::set(MODEL, field, value);
    let drag = state.dragging();
    let [left, top, right, bottom] = drag.unwrap_or_default().map(|side| side as i64);
    let mut commands = vec![
        set("dragging", json!(drag.is_some())),
        set("box_left", json!(left)),
        set("box_top", json!(top)),
        set("box_width", json!(right - left)),
        set("box_height", json!(bottom - top)),
        set("intel_open", json!(state.intel_open)),
        set("tab", json!(if state.roster_tab { "roster" } else { "sensors" })),
        set("filter", json!(state.filter.label())),
        set("feed", json!(view.is_some())),
    ];
    let Some(view) = view else {
        state.selected.clear();
        commands.push(set("selected", json!(0)));
        commands.push(set("clock", json!("—")));
        return commands;
    };
    let seconds = view.tick() / TICKS_PER_SECOND;
    let mut counts = [0i64; 4];
    let mut matches = Vec::new();
    // Units that died or left the observer leave the selection (the sim
    // drops them from its own).
    let mut alive = BTreeSet::new();
    for row in view.rows() {
        if row.state == RowState::Own && state.selected.contains(&row.id) {
            alive.insert(row.id);
        }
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
    state.selected = alive;
    commands.extend([
        set("selected", json!(state.selected.len())),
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

/// The selection as one bit per row of the observer's rows (the units'
/// instance rows, which the stream writes in the same order) for the
/// stream of `tick`: the scene half tints those units. Made once per view
/// tick and selection, kept for the last two ticks; `None` when neither is
/// the stream's.
pub fn selected_rows(tick: u64) -> Option<Vec<u32>> {
    STATE.with_borrow_mut(|state| {
        if state.selected.is_empty() {
            return Some(Vec::new());
        }
        let version = state.version;
        if let Some(view) = View::current()
            && !state.bits.iter().any(|b| b.tick == view.tick() && b.version == version)
        {
            let mut words = Vec::new();
            let mut index = 0u32;
            while let Some(row) = view.row(index) {
                if index % 32 == 0 {
                    words.push(0);
                }
                if row.state == RowState::Own && state.selected.contains(&row.id) {
                    words[index as usize / 32] |= 1 << (index % 32);
                }
                index += 1;
            }
            state.bits.retain(|b| b.version == version);
            if state.bits.len() >= 2 {
                state.bits.remove(0);
            }
            state.bits.push(Bits {
                tick: view.tick(),
                version,
                words,
            });
        }
        state
            .bits
            .iter()
            .find(|b| b.tick == tick && b.version == version)
            .map(|b| b.words.clone())
    })
}

ae_ui_sdk::export!(init, update);
