//! Skirmish's HUD, the UI half of its client module: a match HUD, an intelligence panel and the unit
//! selection. The look is in `games/skirmish/content/ui/*.rml` and
//! `skirmish.rcss`; this module owns the state, fills the `hud` data model,
//! handles markup events and picks units with the left button (a click
//! picks the own unit whose volume its ray meets first, else the nearest
//! within [`PICK_RADIUS`]; a drag those whose volume's centre is in its
//! box; Shift adds; `crate::pick`).
//!
//! The units are the scene half's: the rows it read from the render world
//! last ([`crate::view`]), each a sim entity and what the observer sees of
//! it; the engine says where they stand on the screen (`project`). The
//! selection is by entity, and the scene tints those rows.

#![cfg(target_arch = "wasm32")]

use crate::feed::Shown as RowState;
use crate::outcome::Outcome;
use crate::{View, ViewRow, icons, vision};
use ae_ui_sdk::{Command, Connection, Declaration, Event, Model, MouseButton, Player, Seat, Type, json, key, mods};
use std::cell::RefCell;
use std::collections::BTreeSet;

const MODEL: &str = "hud";
const HUD: &str = "ui/hud.rml";
const INTEL: &str = "ui/intel.rml";
const SELECT: &str = "ui/select.rml";
/// The fog of war's looks to compare.
const FOG: &str = "ui/fog.rml";
/// The zoomed-out icons' looks to compare; open with `icons=1`.
const ICONS: &str = "ui/icons.rml";
/// How everyone in a network game does; open during one.
const PLAYERS: &str = "ui/players.rml";
/// How the match ended; open once it has.
const END: &str = "ui/end.rml";
/// A click picks the nearest own unit this close on the screen (pixels).
const PICK_RADIUS: f32 = 24.0;
/// A press that moves this far (pixels, summed over both axes) is a drag.
const DRAG: f32 = 6.0;
/// A player this far behind the game, or with a sim this busy, has trouble
/// to keep up.
const LATE_MS: u32 = 1000;
const BUSY: f32 = 0.9;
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
    selected: BTreeSet<u64>,
    /// The icons' panel is open.
    icons_open: bool,
    /// The players panel is open.
    players_open: bool,
    /// The match's end is open.
    end_open: bool,
    /// Everyone in the network game, as last told, and whether this is (or
    /// was: no one is in one that is over) a network game.
    players: Vec<Player>,
    online: bool,
    /// The player pressed the rematch button.
    asked: bool,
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
    crate::sound::start();
    let layer = Type::record([("id", Type::Int), ("name", Type::String), ("on", Type::Bool)]);
    let player = Type::record([
        ("name", Type::String),
        ("light", Type::String),
        ("details", Type::list(Type::String)),
    ]);
    let contact = Type::record([("id", Type::Int), ("status", Type::String), ("own", Type::Bool)]);
    // A contact's id is its entity's index (the low 32 bits).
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
        ("players", Type::list(player)),
        ("matches", Type::Int),
        ("page_label", Type::String),
        ("paged", Type::Bool),
        ("selected", Type::Int),
        ("fog_look", Type::String),
        ("icon_look", Type::String),
        ("icon_size", Type::Int),
        ("icon_counts", Type::Bool),
        ("icon_steps", Type::Bool),
        ("dragging", Type::Bool),
        ("box_left", Type::Int),
        ("box_top", Type::Int),
        ("box_width", Type::Int),
        ("box_height", Type::Int),
        ("beam_mode", Type::String),
        ("beam_steps", Type::Int),
        ("beam_lod", Type::Bool),
        ("beam_look", Type::String),
        ("beam_speed", Type::String),
        ("beam_light", Type::String),
        ("beam_layers", Type::list(layer.clone())),
        ("burst_mode", Type::String),
        ("burst_parts", Type::list(layer)),
        ("end_look", Type::String),
        ("end_title", Type::String),
        ("end_text", Type::String),
        ("end_note", Type::String),
        ("end_rematch", Type::Bool),
        ("end_asked", Type::Bool),
    ];
    Declaration {
        models: vec![Model {
            name: MODEL.into(),
            fields: fields.into_iter().map(|(name, ty)| (name.into(), ty)).collect(),
            events: [
                "toggle_intel",
                "close_intel",
                "show_tab",
                "cycle_filter",
                "page",
                "set_fog_look",
                "set_icon_look",
                "set_icon_size",
                "toggle_icon_counts",
                "set_icon_steps",
                "beams",
                "beam_layer",
                "burst_part",
                "leave",
                "rematch",
            ]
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

fn name(seat: Seat) -> String {
    match seat {
        Seat::Player(n) => format!("Player {}", n + 1),
        Seat::Spectator(n) => format!("Spectator {}", n + 1),
    }
}

/// A player's light in the players panel, and what opens on it: green for
/// one who keeps up, yellow for one who is behind, red for one who is not
/// in the game.
fn player_light(p: &Player) -> (&'static str, Vec<String>) {
    let quiet = p.quiet_ms / 1000;
    let (light, what) = match p.connection {
        Connection::Connected if p.behind_ms >= LATE_MS => ("yellow", "Falling behind".into()),
        Connection::Connected if p.cpu >= BUSY => ("yellow", "CPU at its limit".into()),
        Connection::Connected => ("green", "Connected".into()),
        Connection::CatchingUp => ("yellow", "Catching up".into()),
        Connection::Silent => ("red", format!("Not responding for {quiet} s")),
        Connection::Lost => ("red", format!("Connection lost {quiet} s ago")),
        Connection::Waiting => ("red", "Not here yet".into()),
        Connection::Left => ("red", "Left the game".into()),
        Connection::Differs if p.you => ("red", "Out of sync with the game: joining again".into()),
        Connection::Differs => ("red", "Error: its game differs from the others'".into()),
    };
    let mut lines = vec![what];
    if light != "red" {
        lines.push(format!("Ping {} ms", p.ping_ms));
        lines.push(format!("CPU {:.0}%", p.cpu * 100.0));
        lines.push(format!("{:.1} s behind", p.behind_ms as f32 / 1000.0));
    }
    (light, lines)
}

fn update(events: Vec<Event>) -> Vec<Command> {
    crate::sound::update();
    let view = crate::view();
    STATE.with_borrow_mut(|state| {
        let mut commands = Vec::new();
        for event in events {
            match event {
                Event::Started => {
                    state.intel_open = true;
                    // The selection box first: it draws below the panels.
                    commands.push(Command::open(SELECT));
                    commands.push(Command::open(HUD));
                    commands.push(Command::open(INTEL));
                    commands.push(Command::open(FOG));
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
                        let picked = pick(state, view.as_deref());
                        state.press = None;
                        if held & mods::SHIFT == 0 {
                            state.selected.clear();
                        }
                        if !picked.is_empty() {
                            crate::sound::hud("select");
                        }
                        state.selected.extend(picked);
                        commands.push(Command::select(state.selected.iter().copied()));
                    }
                }
                // A right click on the world orders the selection there, or
                // onto the enemy there (the client's,
                // `bins/ae-client/src/play.rs`).
                Event::Button {
                    button: MouseButton::Right,
                    down: false,
                    x,
                    y,
                    click: true,
                    ..
                } => {
                    if !state.selected.is_empty() {
                        crate::sound::hud("order");
                    }
                    if let Some(id) = view.as_deref().and_then(|view| enemy_at(view, &state.selected, x, y)) {
                        commands.push(Command::Target { id, x, y });
                    }
                }
                Event::Pointer { x, y, .. } => {
                    if let Some((_, at)) = &mut state.press {
                        *at = [x, y];
                    }
                }
                Event::FocusLost => state.press = None,
                // Another observer: what it sees is another world.
                Event::Observer { .. } => {
                    state.press = None;
                    state.page = 0;
                    if !state.selected.is_empty() {
                        state.selected.clear();
                        commands.push(Command::select([]));
                    }
                }
                Event::Players { players } => {
                    let open = !players.is_empty();
                    if open != state.players_open {
                        state.players_open = open;
                        commands.push(match open {
                            true => Command::open(PLAYERS),
                            false => Command::close(PLAYERS),
                        });
                    }
                    let lines: Vec<_> = players
                        .iter()
                        .map(|p| {
                            let name = name(p.seat);
                            let (light, details) = player_light(p);
                            json!({
                                "name": if p.you { name + " (you)" } else { name },
                                "light": light,
                                "details": details,
                            })
                        })
                        .collect();
                    commands.push(Command::set(MODEL, "players", json!(lines)));
                    state.online |= open;
                    state.players = players;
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
                // K goes through the fog of war's looks.
                Event::Key {
                    key: pressed,
                    down: true,
                    repeat: false,
                    mods: held,
                } if Some(pressed) == key::letter('k') && held & (mods::CTRL | mods::ALT | mods::META) == 0 => {
                    vision::choose(vision::choice().next());
                }
                // J goes through the icons' looks.
                Event::Key {
                    key: pressed,
                    down: true,
                    repeat: false,
                    mods: held,
                } if Some(pressed) == key::letter('j') && held & (mods::CTRL | mods::ALT | mods::META) == 0 => {
                    if let Some(choice) = icons::choice() {
                        icons::choose(choice.next());
                    }
                }
                // A HUD button was pressed: every markup event is one.
                Event::Ui { name, args, .. } => {
                    crate::sound::hud("click");
                    match name.as_str() {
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
                        "set_fog_look" => {
                            let look = args.first().and_then(|v| v.as_str()).and_then(vision::Look::parse);
                            if let Some(look) = look {
                                vision::choose(look);
                            }
                        }
                        "set_icon_look" => {
                            if let (Some(c), Some(look)) = (icons::choice(), args.first().and_then(|v| v.as_str())) {
                                icons::choose(c.with_look(look));
                            }
                        }
                        "set_icon_size" => {
                            if let (Some(c), Some(size)) = (icons::choice(), args.first().and_then(|v| v.as_i64())) {
                                icons::choose(icons::Choice { size: size as f32, ..c });
                            }
                        }
                        "set_icon_steps" => {
                            if let (Some(c), Some(steps)) = (icons::choice(), args.first().and_then(|v| v.as_i64())) {
                                icons::choose(icons::Choice { steps: steps != 0, ..c });
                            }
                        }
                        "toggle_icon_counts" => {
                            if let Some(c) = icons::choice() {
                                icons::choose(icons::Choice {
                                    numbers: !c.numbers,
                                    ..c
                                });
                            }
                        }
                        "leave" => commands.push(Command::Leave),
                        "rematch" if !state.asked => {
                            state.asked = true;
                            commands.push(Command::Rematch);
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        // The scene says whether there are icons, once it is declared.
        if let Some(c) = icons::choice() {
            if !state.icons_open {
                state.icons_open = true;
                commands.push(Command::open(ICONS));
            }
            commands.push(Command::set(MODEL, "icon_look", json!(c.look())));
            commands.push(Command::set(MODEL, "icon_size", json!(c.size as i64)));
            commands.push(Command::set(MODEL, "icon_counts", json!(c.numbers)));
            commands.push(Command::set(MODEL, "icon_steps", json!(c.steps)));
        }
        commands.extend(values(state, view.as_deref()));
        commands.extend(end(state, view.as_deref()));
        commands
    })
}

/// The own units the finished press picks: those whose volume's centre
/// (else ground point) is in the drag box; for a click the one whose
/// volume its ray meets first, else the nearest ground point within
/// [`PICK_RADIUS`].
fn pick(state: &State, view: Option<&View>) -> Vec<u64> {
    let (Some(view), Some((_, [x, y]))) = (view, state.press) else {
        return Vec::new();
    };
    let own: Vec<&ViewRow> = view.rows.iter().filter(|r| r.shown == RowState::Own).collect();
    let camera = ae_ui_sdk::guest::camera().map(|(m, size)| crate::pick::Camera::new(m, size));
    // An icon is over the units: a click on it takes its whole group.
    if state.dragging().is_none() {
        let group = icon_at([x, y], true);
        if !group.is_empty() {
            return group;
        }
    }
    if state.dragging().is_none()
        && let Some(c) = &camera
    {
        let placed: Vec<(u64, crate::pick::Placed)> =
            own.iter().filter_map(|r| r.placed.map(|p| (r.entity, p))).collect();
        let units: Vec<crate::pick::Placed> = placed.iter().map(|p| p.1).collect();
        if let Some(k) = c.pick(glam::Vec2::new(x, y), &units) {
            return vec![placed[k].0];
        }
    }
    let points: Vec<[f32; 2]> = own.iter().map(|r| r.pos).collect();
    let screen = ae_ui_sdk::guest::project(&points);
    let own = own.iter().zip(screen).filter_map(|(r, at)| {
        // A drag takes a volume by its centre.
        let centre = state
            .dragging()
            .and(camera.as_ref())
            .zip(r.placed)
            .and_then(|(c, p)| c.project(p.centre()))
            .map(|(px, _)| [px.x, px.y]);
        centre.or(at).map(|[ux, uy]| (r.entity, (ux, uy)))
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

/// The units of the icon at pixel `at` (`icons::units_at`): one's own, or
/// the others'.
fn icon_at(at: [f32; 2], own: bool) -> Vec<u64> {
    let Some((m, size)) = ae_ui_sdk::guest::camera() else {
        return Vec::new();
    };
    let camera = crate::pick::Camera::new(m, size);
    icons::units_at(at, own, size[1], |spots, water| {
        let points: Vec<[f32; 2]> = spots.iter().map(|s| s.at).collect();
        let on_ground = ae_ui_sdk::guest::project(&points);
        spots
            .iter()
            .zip(on_ground)
            .map(|(s, ground)| {
                let over = |y: f32| camera.project(glam::Vec3::new(s.at[0], y, s.at[1])).map(|p| p.0);
                let level = water.unwrap_or(0.0);
                let (low, high) = (over(level)?, over(level + s.radius)?);
                let mut at = glam::Vec2::from(ground?);
                // Over water it floats: the higher is the further up.
                if water.is_some() && low.y < at.y {
                    at = low;
                }
                Some((at + high - low).to_array())
            })
            .collect()
    })
}

/// The live enemy at pixel (`x`, `y`), of an icon's the nearest to the
/// `selected` units; else seen, on radar or remembered: the one whose
/// volume the pixel's ray meets first, else, of those drawn without one
/// (radar's), the nearest ground point within [`PICK_RADIUS`].
fn enemy_at(view: &View, selected: &BTreeSet<u64>, x: f32, y: f32) -> Option<u64> {
    let group: BTreeSet<u64> = icon_at([x, y], false).into_iter().collect();
    if !group.is_empty() {
        let mine = view.rows.iter().filter(|r| selected.contains(&r.entity));
        let (n, sum) = mine.fold((0.0f32, glam::Vec2::ZERO), |(n, sum), r| {
            (n + 1.0, sum + glam::Vec2::from(r.pos))
        });
        let middle = sum / n.max(1.0);
        let far = |r: &ViewRow| glam::Vec2::from(r.pos).distance_squared(middle);
        let of = view.rows.iter().filter(|r| group.contains(&r.entity) && !r.dead);
        if let Some(r) = of.min_by(|a, b| far(a).total_cmp(&far(b))) {
            return Some(r.entity);
        }
    }
    let enemies = || view.rows.iter().filter(|r| r.shown != RowState::Own && !r.dead);
    let (ids, placed): (Vec<u64>, Vec<crate::pick::Placed>) =
        enemies().filter_map(|r| r.placed.map(|p| (r.entity, p))).unzip();
    let camera = ae_ui_sdk::guest::camera().map(|(m, size)| crate::pick::Camera::new(m, size));
    if let Some(k) = camera.and_then(|c| c.pick(glam::Vec2::new(x, y), &placed)) {
        return Some(ids[k]);
    }
    let flat: Vec<&ViewRow> = enemies().filter(|r| r.placed.is_none()).collect();
    let points: Vec<[f32; 2]> = flat.iter().map(|r| r.pos).collect();
    let screen = ae_ui_sdk::guest::project(&points);
    (flat.iter().zip(screen))
        .filter_map(|(r, at)| at.map(|[ux, uy]| (r.entity, (ux - x).hypot(uy - y))))
        .filter(|&(_, distance)| distance <= PICK_RADIUS)
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(id, _)| id)
}

/// The match's end: open for as long as the view has one, which another
/// observer's or a new match's may not.
fn end(state: &mut State, view: Option<&View>) -> Vec<Command> {
    let ended = view.and_then(|view| view.ended);
    let mut commands = Vec::new();
    if let Some((outcome, tick)) = ended {
        let (look, title) = match outcome {
            Outcome::Victory => ("victory", "Victory".into()),
            Outcome::Defeat => ("defeat", "Defeat".into()),
            Outcome::Draw => ("draw", "Draw".into()),
            Outcome::Won(ally) => ("won", format!("Player {} won", ally + 1)),
        };
        commands.push(Command::set(MODEL, "end_look", json!(look)));
        commands.push(Command::set(MODEL, "end_title", json!(title)));
        let (rematch, asked, note) = rematch(state);
        commands.push(Command::set(MODEL, "end_rematch", json!(rematch)));
        commands.push(Command::set(MODEL, "end_asked", json!(asked)));
        commands.push(Command::set(MODEL, "end_note", json!(note)));
        commands.push(Command::set(
            MODEL,
            "end_text",
            json!(format!("Match time {}", clock(tick))),
        ));
    }
    if ended.is_none() {
        state.asked = false;
    }
    if ended.is_some() != state.end_open {
        state.end_open = ended.is_some();
        commands.push(match state.end_open {
            true => Command::open(END),
            false => Command::close(END),
        });
    }
    commands
}

/// Whether the player can ask for a rematch, whether they have, and what is to say of it: a
/// network game's begins when every player has asked.
fn rematch(state: &State) -> (bool, bool, String) {
    if !state.online {
        return (true, state.asked, String::new());
    }
    let Some(me) = state.players.iter().find(|p| p.you) else {
        return (false, false, "The network game is over".into());
    };
    if matches!(me.seat, Seat::Spectator(_)) {
        return (false, false, "The players may begin a rematch".into());
    }
    // The first of the other players who...
    let other = |is: &dyn Fn(&Player) -> bool| {
        let mut others = state.players.iter().filter(|p| !p.you);
        others
            .find(|p| matches!(p.seat, Seat::Player(_)) && is(p))
            .map(|p| name(p.seat))
    };
    if let Some(gone) = other(&|p| matches!(p.connection, Connection::Left | Connection::Differs)) {
        return (false, false, format!("{gone} left the game"));
    }
    let asked = state.asked || me.rematch;
    let note = match (asked, other(&|p| !p.rematch), other(&|p| p.rematch)) {
        (true, Some(waiting), _) => format!("Waiting for {waiting}"),
        (false, _, Some(wants)) => format!("{wants} wants a rematch"),
        _ => String::new(),
    };
    (true, asked, note)
}

/// The time of `tick`, as the HUD writes it.
fn clock(tick: u64) -> String {
    let seconds = tick / TICKS_PER_SECOND;
    format!("{:02}:{:02}", seconds / 60, seconds % 60)
}

fn values(state: &mut State, view: Option<&View>) -> Vec<Command> {
    let set = |field, value| Command::set(MODEL, field, value);
    let drag = state.dragging();
    let [left, top, right, bottom] = drag.unwrap_or_default().map(|side| side as i64);
    let mut commands = vec![
        set("fog_look", json!(vision::choice().key())),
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
    let mut counts = [0i64; 4];
    let mut matches = Vec::new();
    // Units that died or left the observer leave the selection (the sim
    // drops them from its own).
    let mut alive = BTreeSet::new();
    for row in &view.rows {
        if row.shown == RowState::Own && state.selected.contains(&row.entity) {
            alive.insert(row.entity);
        }
        counts[row.shown as usize] += 1;
        if state.filter.includes(row.shown) {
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
            let status = match row.shown {
                RowState::Own => "Friendly",
                RowState::Seen => "In sight",
                RowState::Blip => "Radar only",
                RowState::Ghost => "Last known",
            };
            json!({ "id": row.entity as u32, "status": status, "own": row.shown == RowState::Own })
        })
        .collect();
    let shown = roster.len();
    state.selected = alive;
    commands.extend([
        set("selected", json!(state.selected.len())),
        // It stops with the match; the world goes on.
        set("clock", json!(clock(view.ended.map_or(view.tick, |(_, at)| at)))),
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

/// Whether `entity` is picked.
pub fn is_selected(entity: u64) -> bool {
    STATE.with_borrow(|state| state.selected.contains(&entity))
}

/// The selection as one bit per row (`entities`, what the observer sees
/// of each): the own units picked. The scene half tints those rows.
pub fn selected_bits(entities: &[u64], shown: &[RowState]) -> Vec<u32> {
    STATE.with_borrow(|state| {
        if state.selected.is_empty() {
            return Vec::new();
        }
        let mut words = vec![0u32; entities.len().div_ceil(32)];
        for (r, (e, s)) in entities.iter().zip(shown).enumerate() {
            if *s == RowState::Own && state.selected.contains(e) {
                words[r / 32] |= 1 << (r % 32);
            }
        }
        words
    })
}

ae_ui_sdk::export!(init, update);
