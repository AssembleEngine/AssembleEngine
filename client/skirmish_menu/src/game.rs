//! The page of a new game: the map, what is played on it, the player's side
//! and the armies. What is chosen here becomes settings (`map`, `battle`,
//! `battle2`, `observer`, `units`) when the match begins, and the page opens with
//! what they say.

use ae_ui_sdk::{Command, Map, Setting, Type, Value, json};

/// The maps the bots' battle is laid out on (`ae-client`'s `--battle`), and the
/// one whose bridge the other is (`--battle2`).
const BATTLES: &[&str] = &["skirmish-mesas", "skirmish-straits"];
const BRIDGES: &[&str] = &["skirmish-mesas"];
/// Units a side to choose from. The first is the game's own start: a factory
/// and a handful to build up from.
const ARMIES: [&str; 6] = ["6", "50", "200", "1000", "5000", "10000"];
/// The sides by allyteam, as the game's `FACTIONS`.
const SIDES: [&str; 2] = ["Mechs", "Monsters"];

/// What is played: its name in the document, its label, a word on it, and
/// the maps it needs (none: it goes with any).
const KINDS: [(&str, &str, &str, &[&str]); 4] = [
    ("play", "Play", "You against the computer.", &[]),
    (
        "watch",
        "Watch",
        "The computer plays both sides, from their own bases.",
        &[],
    ),
    (
        "battle",
        "Battle",
        "The computer plays both sides, their bases close: it begins at once.",
        BATTLES,
    ),
    (
        "battle2",
        "River battle",
        "The computer plays both sides, across the river.",
        BRIDGES,
    ),
];

#[derive(Default)]
pub struct Game {
    maps: Vec<Map>,
    /// The chosen map's name.
    pub map: String,
    kind: &'static str,
    pub side: i64,
    pub units: String,
}

pub fn fields() -> [(&'static str, Type); 6] {
    let map = Type::record([
        ("name", Type::String),
        ("title", Type::String),
        ("about", Type::String),
        ("across", Type::String),
        ("picture", Type::String),
        ("on", Type::Bool),
    ]);
    let choice = Type::record([("name", Type::String), ("label", Type::String), ("on", Type::Bool)]);
    [
        ("maps", Type::list(map)),
        ("kinds", Type::list(choice.clone())),
        ("kind_help", Type::String),
        ("plays", Type::Bool),
        ("sides", Type::list(choice.clone())),
        ("armies", Type::list(choice)),
    ]
}

/// Whether what needs one of `maps` goes with `map`.
fn goes(maps: &[&str], map: &str) -> bool {
    maps.is_empty() || maps.contains(&map)
}

/// A map's name for the player: `skirmish-mesas` as "Mesas".
pub fn map_title(name: &str) -> String {
    let name = name.strip_prefix("skirmish-").unwrap_or(name).replace(['-', '_'], " ");
    let mut letters = name.chars();
    letters
        .next()
        .map_or_else(String::new, |first| first.to_uppercase().chain(letters).collect())
}

/// How large a map with sides of `size` metres is.
fn across(size: [f32; 2]) -> String {
    let [w, h] = size.map(|v| v / 1000.0);
    match w == h {
        true => format!("{w:.1} km across"),
        false => format!("{w:.1} by {h:.1} km"),
    }
}

/// `10000` as "10,000".
fn thousands(n: &str) -> String {
    match n.len() {
        4..=6 if n.bytes().all(|b| b.is_ascii_digit()) => format!("{},{}", &n[..n.len() - 3], &n[n.len() - 3..]),
        _ => n.into(),
    }
}

impl Game {
    pub fn take_maps(&mut self, maps: Vec<Map>) {
        self.maps = maps;
        if let Some(chosen) = self.maps.iter().find(|m| m.chosen).or(self.maps.first()) {
            self.map = chosen.name.clone();
        }
    }

    /// Take what the settings say. A map given by its path stays the one the
    /// list has as chosen.
    pub fn read(&mut self, settings: &[Setting]) {
        let value = |name: &str| settings.iter().find(|s| s.name == name).map_or("", |s| &s.value[..]);
        if self.maps.iter().any(|m| m.name == value("map")) {
            self.map = value("map").into();
        }
        self.units = value("units").into();
        self.kind = match (value("battle"), value("battle2"), value("observer")) {
            ("true", ..) => "battle",
            (_, "true", _) => "battle2",
            (.., "all") => "watch",
            _ => "play",
        };
        self.side = value("observer").parse().unwrap_or(0);
        self.fit();
    }

    /// A battle needs its map.
    fn fit(&mut self) {
        if KINDS.iter().any(|k| k.0 == self.kind && !goes(k.3, &self.map)) {
            self.kind = "watch";
        }
    }

    pub fn take_map(&mut self, name: &str) {
        self.map = name.into();
        self.fit();
    }

    pub fn take_kind(&mut self, name: &str) {
        self.kind = KINDS.iter().find(|k| k.0 == name).map_or("play", |k| k.0);
    }

    /// The settings of the game chosen. All are said, their defaults too: a map
    /// named by nobody would begin with other rules when a package brings it.
    pub fn settings(&self) -> Vec<Command> {
        let observer = match self.kind {
            "play" => self.side.to_string(),
            "watch" => "all".into(),
            _ => String::new(),
        };
        let mut settings = vec![
            Command::configure("battle", self.kind == "battle"),
            Command::configure("battle2", self.kind == "battle2"),
            Command::configure("observer", observer),
            Command::configure("units", &self.units),
        ];
        if !self.map.is_empty() {
            settings.push(Command::configure("map", &self.map));
        }
        settings
    }

    pub fn values(&self) -> Vec<(&'static str, Value)> {
        let choice = |name: &str, label: &str, on: bool| json!({"name": name, "label": label, "on": on});
        let maps: Vec<Value> = (self.maps.iter())
            .map(|m| {
                // (What a tool says of itself in brackets is not the player's.)
                let about = m.about.split(" (").next().unwrap_or_default();
                json!({
                    "name": m.name,
                    "title": map_title(&m.name),
                    "about": about,
                    "across": across(m.size),
                    "picture": m.picture.as_deref().unwrap_or_default(),
                    "on": m.name == self.map,
                })
            })
            .collect();
        let kinds: Vec<Value> = (KINDS.iter().filter(|k| goes(k.3, &self.map)))
            .map(|k| choice(k.0, k.1, k.0 == self.kind))
            .collect();
        let sides: Vec<Value> = (SIDES.iter().enumerate())
            .map(|(n, side)| choice(&n.to_string(), side, n as i64 == self.side))
            .collect();
        let own = (!ARMIES.contains(&&self.units[..])).then_some(&self.units[..]);
        let armies: Vec<Value> = (ARMIES.into_iter().chain(own.filter(|n| !n.is_empty())))
            .map(|n| choice(n, &thousands(n), n == self.units))
            .collect();
        let help = KINDS.iter().find(|k| k.0 == self.kind).map_or("", |k| k.2);
        vec![
            ("maps", json!(maps)),
            ("kinds", json!(kinds)),
            ("kind_help", json!(help)),
            ("plays", json!(self.kind == "play")),
            ("sides", json!(sides)),
            ("armies", json!(armies)),
        ]
    }
}
