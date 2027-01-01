//! The effect editor's panels (`ui/effects.rml`), in place of the HUD: the
//! weapons, the pieces and the effects on the left, the timeline of what plays
//! under the picture, with how it plays ([`crate::stage`]), and on the right
//! what the selected layer is made of ([`crate::knobs`]).

#![cfg(target_arch = "wasm32")]

use crate::effects::{PIECE, met};
use crate::knobs::{BARS, PICTURE, Row, What, palette};
use crate::stage::{self, BEAM, FILES, POWERS, Place, Stage, WEAPON, plain};
use ae_ui_sdk::{Action, Command, Declaration, Event, Model, Type, Value, json, key, mods};

const MODEL: &str = "stage";
const PANELS: &str = "ui/effects.rml";
/// The camera's distances the view buttons go to, metres: over the effect, and
/// about where a battle is played from.
const VIEWS: [(&str, f32); 3] = [("close", 25.0), ("near", 60.0), ("play", 250.0)];
/// One step of a still effect, seconds.
const STEP: f32 = 1.0 / 30.0;
/// The least size the lever sets, percent.
const LEAST: f64 = 10.0;
/// What a line of the timeline has before its bar, dp (`effects.rcss`).
const LINE_HEAD: f32 = 260.0;
/// The most ticks on the timeline, and the seconds they may be apart.
const MOST_TICKS: f32 = 9.0;
const TICKS: [f32; 9] = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0];

pub fn init() -> Declaration {
    let effect = Type::record([("name", Type::String), ("empty", Type::Bool)]);
    // (`id` is what `choose` or `add` takes.)
    let piece = Type::record([
        ("id", Type::String),
        ("name", Type::String),
        ("used", Type::Int),
        ("src", Type::String),
    ]);
    let tick = Type::record([("x", Type::String), ("text", Type::String)]);
    let layer = Type::record([
        ("id", Type::Int),
        ("text", Type::String),
        ("on", Type::Bool),
        ("alone", Type::Bool),
        ("src", Type::String),
        ("x", Type::String),
        ("wide", Type::String),
        ("cells", Type::list(Type::String)),
    ]);
    let range = Type::record([("id", Type::Int), ("text", Type::String), ("on", Type::Bool)]);
    let option = Type::record([("name", Type::String), ("on", Type::Bool)]);
    let dot = Type::record([("x", Type::String), ("y", Type::String), ("on", Type::Bool)]);
    let cell = Type::record([("name", Type::String), ("css", Type::String)]);
    let row = Type::record([
        ("id", Type::String),
        ("kind", Type::String),
        ("label", Type::String),
        ("text", Type::String),
        ("pos", Type::Int),
        ("css", Type::String),
        ("own", Type::Bool),
        ("open", Type::Bool),
        ("options", Type::list(option.clone())),
        ("pictures", Type::list(option)),
        ("cells", Type::list(cell)),
        ("bars", Type::list(Type::String)),
        ("dots", Type::list(dot)),
    ]);
    let fields = [
        ("rows", Type::list(row)),
        ("selected", Type::Int),
        ("kinds", Type::list(Type::String)),
        ("more_pictures", Type::list(piece.clone())),
        ("more_pieces", Type::list(piece.clone())),
        ("weapons", Type::list(piece.clone())),
        ("pieces", Type::list(piece)),
        ("open", Type::String),
        ("title", Type::String),
        ("piece", Type::String),
        ("about", Type::String),
        // An effect of the game, neither a piece nor a weapon.
        ("plain", Type::Bool),
        ("timeline", Type::Bool),
        ("ticks", Type::list(tick)),
        ("heads", Type::list(Type::String)),
        ("adding", Type::Bool),
        ("lists_effects", Type::Bool),
        ("can_undo", Type::Bool),
        ("can_redo", Type::Bool),
        ("unsaved", Type::Bool),
        ("trouble", Type::String),
        ("effects", Type::list(effect)),
        ("effect", Type::String),
        ("layers", Type::list(layer)),
        ("empty", Type::Bool),
        ("playing", Type::Bool),
        ("speed", Type::String),
        ("time", Type::String),
        ("made", Type::Int),
        ("place", Type::String),
        ("water", Type::Bool),
        ("armour", Type::Bool),
        ("beam", Type::Bool),
        ("end", Type::String),
        ("note", Type::String),
        ("shared", Type::Bool),
        ("crowd", Type::Bool),
        ("ranges", Type::list(range.clone())),
        ("swaps", Type::Bool),
        ("units", Type::list(range.clone())),
        ("powered", Type::Bool),
        ("powers", Type::list(range)),
        ("percent", Type::Int),
        ("scale", Type::String),
        ("before", Type::Bool),
        ("differs", Type::Bool),
        ("error", Type::String),
    ];
    Declaration {
        models: vec![Model {
            name: MODEL.into(),
            fields: fields.into_iter().map(|(name, ty)| (name.into(), ty)).collect(),
            events: [
                "choose",
                "mute",
                "alone",
                "play",
                "restart",
                "step",
                "set_speed",
                "set_place",
                "set_shot",
                "set_unit",
                "set_power",
                "on_water",
                "on_unit",
                "press",
                "close_end",
                "own_end",
                "as_crowd",
                "set_size",
                "show_before",
                "keep",
                "view",
                "select",
                "slide",
                "typed",
                "pick",
                "reset",
                "levers",
                "grab",
                "drag",
                "point_at",
                "show_adding",
                "show_list",
                "add",
                "duplicate",
                "remove",
                "shift",
                "undo",
                "redo",
                "save",
                "hold_track",
                "drag_track",
                "drop_track",
                "new_piece",
                "copy_piece",
                "drop_piece",
                "rename_piece",
            ]
            .map(String::from)
            .into(),
        }],
    }
}

pub fn update(events: Vec<Event>) -> Vec<Command> {
    let mut commands = Vec::new();
    stage::with(|s| {
        s.fit(crate::scale::width());
        for event in events {
            match event {
                Event::Started => commands.push(Command::open(PANELS)),
                Event::Ui { name, args, .. } if edited(s, &name, &args) => {}
                Event::Ui { name, .. } if name == "save" => commands.extend(save(s)),
                Event::Failed {
                    action: Action::Save,
                    target,
                } => s.not_saved(&target),
                Event::Ui { name, args, .. } => {
                    let text = args.first().and_then(|a| a.as_str()).unwrap_or_default();
                    let number = args.first().and_then(|a| a.as_f64());
                    let seen = pressed(s, &name, text, number);
                    commands.extend(seen.map(|(at, distance)| Command::Zoom {
                        distance,
                        at: Some(Stage::seen(at, distance)),
                    }));
                }
                Event::Key {
                    key: pressed,
                    down: true,
                    repeat,
                    mods: held,
                } if held & (mods::CTRL | mods::ALT | mods::META) == 0 => match pressed {
                    key::SPACE if !repeat => s.play(!s.playing),
                    k if Some(k) == key::letter('r') && !repeat => s.restart(),
                    k if Some(k) == key::letter('b') && !repeat => s.show_before(!s.shows_before),
                    k if Some(k) == key::letter('n') => s.step(STEP),
                    _ => {}
                },
                Event::Key {
                    key: pressed,
                    down: true,
                    mods: held,
                    ..
                } if held & mods::CTRL != 0 => match pressed {
                    k if Some(k) == key::letter('z') => s.go(held & mods::SHIFT == 0),
                    k if Some(k) == key::letter('y') => s.go(false),
                    k if Some(k) == key::letter('s') => commands.extend(save(s)),
                    _ => {}
                },
                _ => {}
            }
        }
        commands.extend(s.save_on(&ae_render_sdk::content::read).map(saving));
        commands.extend(values(s));
    });
    commands
}

fn save(s: &mut Stage) -> Option<Command> {
    s.save(&ae_render_sdk::content::read).map(saving)
}

fn saving((file, text): (usize, String)) -> Command {
    Command::Save {
        file: FILES[file].into(),
        text,
    }
}

/// An event of the selected layer's rows or of the list of layers; whether it
/// was one.
fn edited(s: &mut Stage, name: &str, args: &[Value]) -> bool {
    // (What looks like a number comes as one.)
    let text = |k: usize| match args.get(k) {
        Some(Value::String(s)) => s.clone(),
        Some(v) => v.to_string(),
        None => String::new(),
    };
    let number = |k: usize| args.get(k).and_then(|a| a.as_f64());
    let id = text(0);
    match name {
        "select" => s.select(number(0).map_or(usize::MAX, |n| n as usize)),
        "slide" => s.change(&id, |k| k.slid(&id, number(1)?)),
        // Every key says so; Enter takes it.
        "typed" if args.get(2).is_some_and(|e| *e == true || *e == 1) => s.change(&id, |k| k.typed(&id, &text(1))),
        "typed" => {}
        "grab" | "drag" => {
            let (Some(k), Some(x), Some(y)) = (number(1), number(2), number(3)) else {
                return true;
            };
            match name {
                "grab" => s.grab(&id, k as usize, dps(x), dps(y)),
                _ => s.drag(&id, dps(x), dps(y)),
            }
        }
        // (Of the graph's bars, the one under the pointer.)
        "point_at" => s.more(&id, number(1).map(|k| (k + 0.5) / BARS as f64)),
        "pick" if let Some((id, "point")) = id.split_once(':') => match &*text(1) {
            "add" => s.more(id, None),
            _ => s.less(id),
        },
        "pick" => s.pick(&id, &text(1)),
        "reset" => s.change(&id, |k| k.reset(&id)),
        "levers" => s.open(&id),
        "press" => match id.split_once(':') {
            Some((end, "edit")) => s.open_end(end),
            Some(("spark", "own")) => s.own_spark(),
            Some(("piece", "open")) => s.open_piece(),
            Some(("piece", "own")) => s.own_piece(),
            Some(("list", _)) => s.as_like(),
            _ => {}
        },
        "close_end" => s.close_end(),
        "own_end" => s.own_end(),
        "show_adding" => s.adding = !s.adding,
        "show_list" => s.lists_effects = id == "effects",
        "add" => {
            s.adding = false;
            s.add(&id);
        }
        "hold_track" => {
            if let (Some(k), Some(x)) = (number(0), number(1)) {
                s.hold_track(k as usize, dps(x));
            }
        }
        "drag_track" => {
            if let Some(x) = number(0) {
                s.drag_track(dps(x));
            }
        }
        "drop_track" => s.drop_track(),
        "new_piece" => s.new_piece(),
        "copy_piece" => s.copy_piece(),
        "drop_piece" => s.drop_piece(),
        "rename_piece" if args.get(1).is_some_and(|e| *e == true || *e == 1) => s.rename_piece(&id),
        "rename_piece" => {}
        "duplicate" => s.duplicate(),
        "remove" => s.remove(),
        "shift" => s.shift(id == "up"),
        "undo" => s.go(true),
        "redo" => s.go(false),
        _ => return false,
    }
    true
}

fn row(r: Row) -> Value {
    let mut out = json!({
        "id": r.id, "kind": "head", "label": r.label, "text": "", "pos": 0, "css": "rgb(0,0,0)",
        "own": r.own, "open": false, "options": [], "pictures": [], "cells": [], "bars": [], "dots": [],
    });
    let mut say = |values: Value| {
        let (Value::Object(out), Value::Object(values)) = (&mut out, values) else {
            return;
        };
        out.extend(values);
    };
    let high = |bars: Vec<i64>| json!(bars.iter().map(|b| format!("{b}%")).collect::<Vec<_>>());
    match r.what {
        What::Head => {}
        What::Curve { text, bars, open } => {
            say(json!({"kind": "curve", "text": text, "bars": high(bars), "open": open}));
        }
        What::Graph { bars, dots } => {
            let dots = dots
                .iter()
                .map(|(x, y, on)| json!({"x": format!("{x}dp"), "y": format!("{y}dp"), "on": on}));
            say(json!({"kind": "graph", "bars": high(bars), "dots": dots.collect::<Vec<_>>()}));
        }
        What::Number { text, pos } => say(json!({"kind": "number", "text": text, "pos": pos})),
        What::Color { text, css, open } => say(json!({"kind": "color", "text": text, "css": css, "open": open})),
        What::Palette => {
            let cells = palette()
                .into_iter()
                .map(|(name, css)| json!({"name": name, "css": css}));
            say(json!({"kind": "palette", "cells": cells.collect::<Vec<_>>()}));
        }
        What::Button(text) => say(json!({"kind": "button", "text": text})),
        What::Note(text) => say(json!({"kind": "note", "text": text})),
        What::Pictures(all) => {
            let all = all.into_iter().map(|(name, on)| json!({"name": name, "on": on}));
            say(json!({"kind": "pictures", "pictures": all.collect::<Vec<_>>()}));
        }
        What::Choice(all) => {
            let all = all.into_iter().map(|(name, on)| json!({"name": name, "on": on}));
            say(json!({"kind": "choice", "options": all.collect::<Vec<_>>()}));
        }
    }
    out
}

/// A button's or the lever's event `name` with its first argument. What the camera
/// is to show (x, z) and its distance, where it asks for that.
fn pressed(s: &mut Stage, name: &str, text: &str, number: Option<f64>) -> Option<([f32; 2], f32)> {
    let layer = number.map_or(usize::MAX, |n| n as usize);
    match name {
        "choose" => s.choose(text),
        "mute" => s.mute(layer),
        "alone" => s.alone(layer),
        "play" => s.play(!s.playing),
        "restart" => s.restart(),
        "step" => s.step(STEP),
        "set_speed" => s.speed = number.map_or(s.speed, |n| n as f32),
        "set_place" => {
            if let Some(place) = Place::parse(text) {
                s.set_place(place);
            }
        }
        "on_water" | "on_unit" => {
            let (is, on) = match name {
                "on_water" => (s.water, met::WATER),
                _ => (s.armour, met::UNIT),
            };
            if s.hits(if is { met::GROUND } else { on }) {
                return Some(s.view());
            }
        }
        "as_crowd" => {
            s.crowd = !s.crowd;
            s.changed();
        }
        // (The lever put where the size is sets nothing. Its range starts at 0,
        // where RmlUi puts it first: a start above that is a change of its own.)
        "set_size" => {
            let percent = number.unwrap_or(100.0).round().max(LEAST);
            if percent as i64 != percent_of(s.size) {
                s.size = percent as f32 / 100.0;
                s.changed();
            }
        }
        "set_unit" => s.set_unit(layer),
        "set_power" => s.power = POWERS.get(layer).map_or(s.power, |p| p.1),
        "show_before" => s.show_before(!s.shows_before),
        "keep" => s.keep(),
        "set_shot" => {
            s.set_shot(layer);
            return Some(s.whole_shot());
        }
        "view" => {
            let [x, _, z] = s.target();
            return VIEWS.iter().find(|v| v.0 == text).map(|v| ([x, z], v.1));
        }
        _ => {}
    }
    None
}

/// A row of buttons of which one is on.
fn buttons(all: Vec<(&str, bool)>) -> Vec<Value> {
    let one = |(k, (text, on)): (usize, (&str, bool))| json!({"id": k, "text": title_case(text), "on": on});
    all.into_iter().enumerate().map(one).collect()
}

fn title_case(name: &str) -> String {
    let (first, rest) = name.split_at(name.len().min(1));
    first.to_uppercase() + rest
}

fn percent_of(size: f32) -> i64 {
    (size * 100.0).round() as i64
}

/// A picture's file, beside the panel's own.
fn src(picture: Option<&str>) -> String {
    format!("pictures/{}.png", picture.unwrap_or("glow"))
}

/// A place of the pointer's, which markup has in pixels, in dp.
fn dps(pixels: f64) -> f32 {
    pixels as f32 / crate::scale::pixels()
}

fn dp(v: f32) -> String {
    format!("{v:.1}dp")
}

/// Out of sight: a list that the panel draws stays as long as it was.
const AWAY: &str = "-100dp";

/// The timeline's ticks: seconds, where the bars start at 0.
fn ticks(s: &Stage) -> Vec<Value> {
    let long = s.shown();
    let step = TICKS.into_iter().find(|t| long / t <= MOST_TICKS);
    let step = step.unwrap_or(TICKS[TICKS.len() - 1]);
    let places = usize::from(step < 1.0) + usize::from(step < 0.1);
    let tick = |k: u32| {
        let t = k as f32 * step;
        match t <= long {
            true => json!({"x": dp(LINE_HEAD + t / long * s.wide), "text": format!("{t:.places$}")}),
            false => json!({"x": AWAY, "text": ""}),
        }
    };
    (0..=MOST_TICKS as u32).map(tick).collect()
}

fn values(s: &Stage) -> Vec<Command> {
    let set = |field: &str, value| Command::set(MODEL, field, value);
    let cat = s.catalogue();
    let effects: Vec<_> = (cat.effects.iter().filter(|e| !e.name.starts_with(PIECE)))
        .map(|e| json!({"name": e.name, "empty": e.layers.is_empty()}))
        .chain(s.has_beam().then(|| json!({"name": BEAM, "empty": false})))
        .collect();
    let (tracks, long) = (s.tracks(), s.shown());
    let layers: Vec<_> = (s.list().into_iter().enumerate())
        .map(|(k, (text, on, alone))| {
            let (picture, x, wide, cells) = match tracks.get(k) {
                Some(t) => {
                    let (from, to) = (t.start.min(long), t.end.min(long));
                    let wide = ((to - from) / long * s.wide).max(3.0);
                    (t.picture, from / long * s.wide, wide, &t.cells[..])
                }
                None => (None, 0.0, 0.0, &[][..]),
            };
            json!({
                "id": k, "text": text, "on": on, "alone": alone,
                "src": src(picture), "x": dp(x), "wide": dp(wide), "cells": cells,
            })
        })
        .collect();
    let pieces = |all: Vec<stage::Piece>| -> Vec<Value> {
        let one = |p: stage::Piece| json!({"id": format!("{PIECE}{}", p.name), "name": plain(&p.name), "used": p.used, "src": src(p.picture)});
        all.into_iter().map(one).collect()
    };
    let weapons: Vec<_> = (s.armed().into_iter())
        .map(|w| json!({"id": format!("{WEAPON}{w}"), "name": plain(&w), "used": 0, "src": ""}))
        .collect();
    let title = match (s.piece(), s.weapon()) {
        (Some(name), _) | (_, Some(name)) => plain(name),
        _ => s.effect().to_owned(),
    };
    let head = match tracks.is_empty() {
        true => AWAY.into(),
        false => dp(LINE_HEAD + (s.age() / long).clamp(0.0, 1.0) * s.wide),
    };
    let kinds: Vec<_> = s.addable();
    let more: Vec<_> = (s.more_pictures().into_iter())
        .map(|p| json!({"id": format!("{PICTURE}{p}"), "name": p, "used": 0, "src": src(Some(p))}))
        .collect();
    let (note, shared) = s.note().unwrap_or_default();
    // As it was cannot be changed.
    let rows = if s.shows_before { Vec::new() } else { s.rows() };
    let rows: Vec<_> = rows.into_iter().map(row).collect();
    vec![
        set("rows", json!(rows)),
        set("selected", json!(s.selected())),
        set("kinds", json!(kinds)),
        set("more_pictures", json!(more)),
        set("more_pieces", json!(pieces(s.more_pieces()))),
        set("weapons", json!(weapons)),
        set("pieces", json!(pieces(s.pieces()))),
        set("open", json!(s.open_now())),
        set("title", json!(title)),
        set("piece", json!(s.piece().map(plain).unwrap_or_default())),
        set("about", json!(s.about().unwrap_or_default())),
        set("plain", json!(s.piece().is_none() && s.weapon().is_none())),
        set("timeline", json!(!tracks.is_empty())),
        set("ticks", json!(ticks(s))),
        set("heads", json!([head])),
        set("armour", json!(s.armour)),
        set("beam", json!(s.is_beam())),
        set("end", json!(s.end().unwrap_or_default())),
        set("note", json!(note)),
        set("shared", json!(shared)),
        set("adding", json!(s.adding)),
        set("lists_effects", json!(s.lists_effects)),
        set("can_undo", json!(s.can_go(true))),
        set("can_redo", json!(s.can_go(false))),
        set("unsaved", json!(s.unsaved())),
        set("trouble", json!(s.trouble.clone().unwrap_or_default())),
        set("effects", json!(effects)),
        set("effect", json!(s.effect())),
        set("empty", json!(layers.is_empty())),
        set("layers", json!(layers)),
        set("playing", json!(s.playing)),
        set("speed", json!(s.speed.to_string())),
        set(
            "time",
            json!(format!("{:.2} of {:.2} s", s.age().min(s.length()), s.length())),
        ),
        set("made", json!(s.made())),
        set("place", json!(s.place().name())),
        set("water", json!(s.water)),
        set("crowd", json!(s.crowd)),
        set(
            "ranges",
            json!(
                (s.ranges().iter().enumerate())
                    .map(|(k, r)| json!({"id": k, "text": format!("{r} m"), "on": k == s.shot}))
                    .collect::<Vec<_>>()
            ),
        ),
        set("swaps", json!(s.units().len() > 1)),
        set("powered", json!(s.has_power())),
        set("units", json!(buttons(s.units()))),
        set("powers", json!(buttons(POWERS.map(|p| (p.0, p.1 == s.power)).into()))),
        set("percent", json!(percent_of(s.size))),
        set("scale", json!(format!("{:.2}", s.scale()))),
        set("before", json!(s.shows_before)),
        set("differs", json!(s.differs())),
        set("error", json!(s.errors().unwrap_or_default())),
    ]
}
