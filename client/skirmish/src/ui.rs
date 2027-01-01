//! Skirmish's HUD, the UI half of its client module: a match HUD, an intelligence panel and the unit
//! selection. The look is in `games/skirmish/content/ui/*.rml` and
//! `skirmish.rcss`; this module owns the state, fills the `hud` data model,
//! handles markup events and picks units with the left button (a click
//! picks the own unit whose volume its ray meets first, else the nearest
//! within [`PICK_RADIUS`]; a drag those whose volume's centre is in its
//! box; Shift adds; `crate::pick`), and gives the player's orders with the
//! right button (`crate::command`: on an enemy an attack on it, on the
//! ground a move there, with Ctrl a fight; Shift queues).
//!
//! The units are the scene half's: the rows it read from the render world
//! last ([`crate::view`]), each a sim entity and what the observer sees of
//! it; the engine says where they stand on the screen (`project`). The
//! selection is by entity, and the scene tints those rows.

#![cfg(target_arch = "wasm32")]

use crate::command::{self, Button, Intent};
use crate::feed::Shown as RowState;
use crate::outcome::Outcome;
use crate::{View, ViewRow, icons};
use ae_render_sdk::audio;
use ae_skirmish_components::command as sc;
use ae_ui_sdk::{
    Command, Connection, Cursor, Declaration, Event, Model, MouseButton, Pause, Player, Seat, Type, json, key, mods,
};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};

const MODEL: &str = "hud";
const HUD: &str = "ui/hud.rml";
const INTEL: &str = "ui/intel.rml";
const SELECT: &str = "ui/select.rml";
/// How everyone in a network game does; open during one.
const PLAYERS: &str = "ui/players.rml";
/// How the match ended; open once it has.
const END: &str = "ui/end.rml";
/// The command card, while units are selected.
const COMMANDS: &str = "ui/commands.rml";
/// A click picks the nearest own unit this close on the screen (dp).
const PICK_RADIUS: f32 = 24.0;
/// A press that moves this far (dp, summed over both axes) is a drag.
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
    /// The HUD's Music dropdown is open.
    music_open: bool,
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
    /// The stance the player last gave each unit: fire state, holding its
    /// position.
    stances: BTreeMap<u64, (u32, bool)>,
    /// A panel is under the pointer.
    over_ui: bool,
    /// The command the pointer shows, as the host last heard.
    cursor: Option<u32>,
    /// Where the pointer last was.
    pointer: Option<[f32; 2]>,
    /// What the enemy under the pointer was last looked for with: where the
    /// pointer rests (`None`: nowhere an order could go) and the view's tick.
    hovered: (Option<[f32; 2]>, u64),
}

impl State {
    fn dragging(&self) -> Option<[f32; 4]> {
        let ([x0, y0], [x1, y1]) = self.press?;
        ((x1 - x0).abs() + (y1 - y0).abs() >= DRAG * crate::scale::pixels())
            .then(|| [x0.min(x1), y0.min(y1), x0.max(x1), y0.max(y1)])
    }
}

thread_local! {
    static STATE: RefCell<State> = RefCell::default();
}

fn init() -> Declaration {
    if crate::stage::is_on() {
        return crate::stage_ui::init();
    }
    crate::sound::start();
    let layer = Type::record([("id", Type::Int), ("name", Type::String), ("on", Type::Bool)]);
    let player = Type::record([
        ("name", Type::String),
        ("light", Type::String),
        ("details", Type::list(Type::String)),
    ]);
    let contact = Type::record([("id", Type::Int), ("status", Type::String), ("own", Type::Bool)]);
    let choice = Type::record([("dir", Type::String), ("name", Type::String)]);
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
        ("armed", Type::String),
        ("fire", Type::String),
        ("holding", Type::Bool),
        ("music", Type::String),
        ("music_open", Type::Bool),
        ("music_name", Type::String),
        ("music_choices", Type::list(choice)),
        ("track", Type::String),
        ("track_by", Type::String),
        ("volume_general", Type::Int),
        ("volume_battle", Type::Int),
        ("volume_music", Type::Int),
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
                "toggle_music",
                "set_music",
                "next_track",
                "volume",
                "beams",
                "beam_layer",
                "burst_part",
                "leave",
                "rematch",
                "arm",
                "stop",
                "set_fire",
                "hold_position",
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

/// The bus a volume lever of the HUD (its name in the markup) sets: all that
/// is heard, or the world's sounds, or the music.
fn volume_bus(lever: &str) -> Option<u32> {
    Some(match lever {
        "general" => audio::MASTER,
        "battle" => audio::BUS_WORLD,
        "music" => audio::BUS_MUSIC,
        _ => return None,
    })
}

/// The volume (a gain) of a lever at `percent`: its square, near how loud it
/// sounds, so the steps are about even to the ear. 50% is 12 dB down.
fn lever_volume(percent: i64) -> f32 {
    let part = percent as f32 / 100.0;
    part * part
}

/// Where a lever stands at `volume`, in percent ([`lever_volume`] back).
fn lever_percent(volume: f32) -> i64 {
    (volume.sqrt() * 100.0).round() as i64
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
    crate::scale::hear(&events);
    for event in &events {
        match event {
            Event::Started => ae_render_sdk::settings::forget(),
            Event::Configured { setting, value } => ae_render_sdk::settings::choose(setting, value),
            _ => {}
        }
    }
    let scale = crate::scale::ask();
    let mut commands = match crate::stage::is_on() {
        true => crate::stage_ui::update(events),
        false => play(events),
    };
    commands.extend(scale);
    commands
}

fn play(events: Vec<Event>) -> Vec<Command> {
    crate::sound::update();
    let view = crate::view();
    STATE.with_borrow_mut(|state| {
        let mut commands = Vec::new();
        for event in events {
            match event {
                Event::Started => {
                    // The host starts with the system's pointer.
                    state.cursor = None;
                    state.intel_open = true;
                    // The selection box first: it draws below the panels.
                    commands.push(Command::open(SELECT));
                    commands.push(Command::open(HUD));
                    commands.push(Command::open(INTEL));
                    commands.push(Command::open(COMMANDS));
                    // The left button picks units, the right gives orders; the
                    // world keeps the middle button (camera) and the wheel.
                    commands.push(Command::claim(&[MouseButton::Left, MouseButton::Right], false));
                }
                // The left button selects, or gives the armed command; the
                // right gives orders (`crate::command::Intent`).
                Event::Button {
                    button: button @ (MouseButton::Left | MouseButton::Right),
                    down,
                    x,
                    y,
                    mods: held,
                    ..
                } => {
                    let b = match button {
                        MouseButton::Left => Button::Left,
                        _ => Button::Right,
                    };
                    let units: Vec<u64> = state.selected.iter().copied().collect();
                    let ask = Asker {
                        view: view.as_deref(),
                        selected: &state.selected,
                    };
                    let intent = command::with(|i| match down {
                        true if i.takes(b) => {
                            i.press(b, [x, y], &ask);
                            Some(None)
                        }
                        false if i.pressing(b) => Some(i.release(b, [x, y], held, &units, &ask)),
                        _ => None,
                    });
                    match intent {
                        Some(Some(records)) => give(&records),
                        Some(None) => {}
                        None if b == Button::Left => select(state, view.as_deref(), down, x, y, held, &mut commands),
                        None => {}
                    }
                }
                Event::Pointer {
                    x,
                    y,
                    over_ui,
                    mods: held,
                } => {
                    state.over_ui = over_ui;
                    state.pointer = Some([x, y]);
                    command::with(|i| {
                        i.shift = held & mods::SHIFT != 0;
                        i.moved(
                            [x, y],
                            &Asker {
                                view: view.as_deref(),
                                selected: &state.selected,
                            },
                        );
                    });
                    if let Some((_, at)) = &mut state.press {
                        *at = [x, y];
                    }
                }
                Event::FocusLost => {
                    state.press = None;
                    command::with(Intent::cancel);
                }
                // Another observer: what it sees is another world.
                Event::Observer { .. } => {
                    state.press = None;
                    command::with(Intent::cancel);
                    state.stances.clear();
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
                // Escape opens the menu (`client/skirmish_menu`). What stands
                // still under it is the game's to say: here all of it, but in
                // a network game, which goes on, so that its scene does too.
                Event::Key {
                    key: key::ESCAPE,
                    down: true,
                    repeat: false,
                    ..
                } => {
                    let pause = if state.online { Pause::NONE } else { Pause::ALL };
                    commands.push(Command::open_menu("pause", pause));
                }
                // The order keys (`crate::command::Intent::key`).
                Event::Key {
                    key: pressed,
                    down,
                    repeat,
                    mods: held,
                } if !repeat || pressed == key::SPACE => {
                    let units: Vec<u64> = state.selected.iter().copied().collect();
                    let given = command::with(|i| i.key(pressed, down, held, &units, &stance(state)));
                    for records in given {
                        remember(state, &records);
                        give(&records);
                    }
                }
                // A volume lever moved, or was put where its volume is: that
                // sets nothing, as the volume may lie between two percents.
                Event::Ui { name, args, .. } if name == "volume" => {
                    let bus = args.first().and_then(|a| a.as_str()).and_then(volume_bus);
                    if let (Some(bus), Some(percent)) = (bus, args.get(1).and_then(|v| v.as_f64())) {
                        let percent = percent.round() as i64;
                        if percent != lever_percent(audio::volume(bus)) {
                            audio::set_volume(bus, lever_volume(percent));
                        }
                    }
                }
                // A HUD button was pressed: every other markup event is one.
                Event::Ui { name, args, .. } => {
                    crate::sound::hud("click");
                    let units: Vec<u64> = state.selected.iter().copied().collect();
                    match name.as_str() {
                        "arm" => {
                            let kind = match args.first().and_then(|a| a.as_str()) {
                                Some("move") => Some(sc::MOVE),
                                Some("fight") => Some(sc::FIGHT),
                                Some("attack") => Some(sc::ATTACK),
                                Some("patrol") => Some(sc::PATROL),
                                Some("guard") => Some(sc::GUARD),
                                _ => None,
                            };
                            command::with(|i| i.armed = kind.filter(|_| !units.is_empty()));
                        }
                        "stop" => {
                            let spec = command::Spec {
                                kind: sc::STOP,
                                ..command::Spec::default()
                            };
                            give(&command::with(|i| i.order(spec, &units, &[])));
                        }
                        "set_fire" | "hold_position" => {
                            let (fire, hold) = match (name.as_str(), args.first().and_then(|a| a.as_str())) {
                                ("hold_position", _) => (None, Some(!holding(state))),
                                (_, Some("return")) => (Some(command::RETURN_FIRE), None),
                                (_, Some("hold")) => (Some(command::HOLD_FIRE), None),
                                _ => (Some(command::AT_WILL), None),
                            };
                            let given = command::with(|i| i.stances(fire, hold, &units, &stance(state)));
                            for records in given {
                                remember(state, &records);
                                give(&records);
                            }
                        }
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
                        "toggle_music" => {
                            state.music_open = !state.music_open;
                            if state.music_open {
                                crate::music::renew();
                            }
                        }
                        "set_music" => {
                            let dir = args.first().and_then(|a| a.as_str()).unwrap_or_default();
                            crate::music::choose(dir);
                            // The next match, and the next run, begin with it.
                            commands.push(Command::configure("music", dir));
                            state.music_open = false;
                        }
                        "next_track" => crate::music::skip(),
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
        commands.extend(values(state, view.as_deref()));
        commands.extend(end(state, view.as_deref()));
        // Last: whatever armed or disarmed a command is done.
        // The enemy under the pointer, for the smart order's attack: looked
        // for again when the pointer moved or the view is a new tick's (it
        // goes over every enemy), and only where an order could go.
        let rests = state.pointer.filter(|_| {
            !state.over_ui
                && state.press.is_none()
                && !state.selected.is_empty()
                && command::with(|i| i.armed.is_none())
        });
        let hovered = (rests, view.as_ref().map_or(0, |v| v.tick));
        if hovered != state.hovered {
            state.hovered = hovered;
            let ask = Asker {
                view: view.as_deref(),
                selected: &state.selected,
            };
            command::with(|i| i.hover(rests, &ask));
        }
        let cursor = command::with(|i| i.cursor(state.over_ui));
        if cursor != state.cursor {
            state.cursor = cursor;
            commands.push(Command::Cursor {
                cursor: cursor.and_then(pointer),
            });
        }
        commands
    })
}

/// The pointer image of command `kind` (drawn by `tools/cursors/draw.py`).
fn pointer(kind: u32) -> Option<Cursor> {
    let name = command_name(kind)?;
    Some(Cursor {
        image: format!("ui/cursors/{name}.png"),
        frames: 12,
        frame_ms: 70,
        size: 48,
        hot: [24, 24],
    })
}

/// The name of a command that can be armed, in the markup and the files.
fn command_name(kind: u32) -> Option<&'static str> {
    Some(match kind {
        sc::MOVE => "move",
        sc::FIGHT => "fight",
        sc::ATTACK => "attack",
        sc::PATROL => "patrol",
        sc::GUARD => "guard",
        _ => return None,
    })
}

/// A press or release of the left button that selects: a press starts the
/// box, a release picks (Shift adds).
fn select(state: &mut State, view: Option<&View>, down: bool, x: f32, y: f32, held: u8, commands: &mut Vec<Command>) {
    if down {
        state.press = Some(([x, y], [x, y]));
    } else if let Some((start, _)) = state.press.take() {
        state.press = Some((start, [x, y]));
        let picked = pick(state, view);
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

/// Send an order's records, with its sound.
fn give(records: &command::Records) {
    if command::send(records) {
        crate::sound::hud("order");
    }
}

/// The stances the player gave, by unit (the sim's `Stance` does not reach
/// the module): from a stance order's records.
fn remember(state: &mut State, records: &command::Records) {
    let Some(o) = records.order.first().filter(|o| o.kind == sc::STANCE) else {
        return;
    };
    let units = o.units.iter().chain(records.units.iter().flat_map(|p| p.units.iter()));
    let stance = (o.options & 0xFF, (o.options >> 8) & command::HOLD_POSITION != 0);
    for u in units.take(o.count as usize) {
        state.stances.insert(u.0, stance);
    }
}

/// A unit's stance as the player last gave it (the sim's default before).
fn stance(state: &State) -> impl Fn(u64) -> (u32, bool) + '_ {
    |u| state.stances.get(&u).copied().unwrap_or((command::AT_WILL, false))
}

/// Whether every selected unit holds its position (as the player told it).
fn holding(state: &State) -> bool {
    !state.selected.is_empty() && state.selected.iter().all(|u| state.stances.get(u).is_some_and(|s| s.1))
}

/// The world under the pointer for the order input: the enemy there (as
/// [`enemy_at`] finds it), else the own unit there, else the ground.
struct Asker<'a> {
    view: Option<&'a View>,
    selected: &'a BTreeSet<u64>,
}

impl command::Ask for Asker<'_> {
    fn under(&self, [x, y]: [f32; 2]) -> command::Under {
        let Some(view) = self.view else {
            return command::Under::Nothing;
        };
        if let Some(id) = enemy_at(view, self.selected, x, y) {
            return command::Under::Enemy(id);
        }
        if let Some(id) = own_at(view, x, y) {
            return command::Under::Own(id);
        }
        self.ground([x, y])
            .map_or(command::Under::Nothing, command::Under::Ground)
    }

    fn ground(&self, px: [f32; 2]) -> Option<[f32; 2]> {
        let [x, _, y] = ae_ui_sdk::guest::ground(&[px]).first().copied().flatten()?;
        Some([x, y])
    }

    fn enemy(&self, [x, y]: [f32; 2]) -> bool {
        self.view
            .is_some_and(|view| enemy_at(view, self.selected, x, y).is_some())
    }
}

/// The own unit at pixel (`x`, `y`): the one whose volume its ray meets
/// first, else the nearest ground point within [`PICK_RADIUS`].
fn own_at(view: &View, x: f32, y: f32) -> Option<u64> {
    let own: Vec<&ViewRow> = view
        .rows
        .iter()
        .filter(|r| r.shown == RowState::Own && !r.dead)
        .collect();
    let camera = ae_ui_sdk::guest::camera().map(|(m, size)| crate::pick::Camera::new(m, size));
    if let Some(c) = &camera {
        let placed: Vec<(u64, crate::pick::Placed)> =
            own.iter().filter_map(|r| r.placed.map(|p| (r.entity, p))).collect();
        let units: Vec<crate::pick::Placed> = placed.iter().map(|p| p.1).collect();
        if let Some(k) = c.pick(glam::Vec2::new(x, y), &units) {
            return Some(placed[k].0);
        }
    }
    let points: Vec<[f32; 2]> = own.iter().map(|r| r.pos).collect();
    let screen = ae_ui_sdk::guest::project(&points);
    (own.iter().zip(screen))
        .filter_map(|(r, at)| at.map(|[ux, uy]| (r.entity, (ux - x).hypot(uy - y))))
        .filter(|&(_, d)| d <= PICK_RADIUS * crate::scale::pixels())
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(id, _)| id)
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
            .filter(|&(_, distance)| distance <= PICK_RADIUS * crate::scale::pixels())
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
        .filter(|&(_, distance)| distance <= PICK_RADIUS * crate::scale::pixels())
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
    let [music, music_name] = crate::music::set();
    let choices: Vec<_> = (crate::music::choices().into_iter())
        .map(|[dir, name]| json!({"dir": dir, "name": name}))
        .collect();
    let [title, by] = crate::music::track().unwrap_or_default();
    let percent = |bus| json!(lever_percent(audio::volume(bus)));
    let mut commands = vec![
        set("music", json!(music)),
        set("music_name", json!(music_name)),
        set("music_open", json!(state.music_open)),
        set("music_choices", json!(choices)),
        set("track", json!(title)),
        set("track_by", json!(by)),
        set("volume_general", percent(audio::MASTER)),
        set("volume_battle", percent(audio::BUS_WORLD)),
        set("volume_music", percent(audio::BUS_MUSIC)),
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
        command::with(|i| i.armed = None);
        commands.push(set("selected", json!(0)));
        commands.push(set("armed", json!("")));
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
    if state.selected.is_empty() {
        command::with(|i| i.armed = None);
    }
    let armed = command::with(|i| i.armed).and_then(command_name).unwrap_or_default();
    // The selection's fire state, when all share one.
    let now = stance(state);
    let fires: BTreeSet<u32> = state.selected.iter().map(|&u| now(u).0).collect();
    let fire = match fires.iter().next().filter(|_| fires.len() == 1) {
        Some(&command::AT_WILL) => "at_will",
        Some(&command::RETURN_FIRE) => "return",
        Some(&command::HOLD_FIRE) => "hold",
        _ => "",
    };
    commands.extend([
        set("selected", json!(state.selected.len())),
        set("armed", json!(armed)),
        set("fire", json!(fire)),
        set("holding", json!(holding(state))),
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

/// Whether any unit is picked.
pub fn any_selected() -> bool {
    STATE.with_borrow(|state| !state.selected.is_empty())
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
