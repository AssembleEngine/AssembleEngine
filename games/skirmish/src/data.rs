//! The game's data files, parsed once at first use: the weapons
//! (`content/data/weapons.json`) and the effects
//! (`content/data/effects.json`; the sim reads only each effect's name and
//! `life`, the client module its looks). The engine hands the bytes over
//! (`ae_sdk::content`) and never reads them.
//!
//! A weapon names the effects it fires (`fire`, at the muzzle) and shows
//! where it hits (`hit`); an effect is known by its index in the effects
//! list ([`effect_id`]). A name either file lacks stops the match at its
//! first tick ([`check`]).

use ae_sdk::abi::name_id;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::sync::OnceLock;

pub const WEAPONS: &str = "data/weapons.json";
pub const EFFECTS: &str = "data/effects.json";

/// A weapon as the sim uses it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeaponDef {
    pub range: f32,
    pub damage: u32,
    /// Ticks between shots (its `reload` seconds, rounded).
    pub reload: u32,
    /// Effect indices ([`effect_id`]).
    pub fire: Option<u32>,
    pub hit: Option<u32>,
}

/// An effect as the sim uses it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EffectDef {
    /// Ticks it lasts (its `life` seconds, rounded; 0: none).
    pub life: u64,
}

pub struct Tables {
    /// By the name's `name_id`.
    pub weapons: BTreeMap<u64, WeaponDef>,
    pub effects: Vec<EffectDef>,
    /// Effect names' `name_id`s, by index.
    pub effect_names: Vec<u64>,
}

#[derive(Deserialize)]
struct WeaponsFile {
    weapons: BTreeMap<String, WeaponSpec>,
}

#[derive(Deserialize)]
struct WeaponSpec {
    #[serde(default)]
    range: f32,
    #[serde(default)]
    damage: u32,
    #[serde(default)]
    reload: f32,
    fire: Option<String>,
    hit: Option<String>,
}

#[derive(Deserialize)]
struct EffectsFile {
    effects: Vec<EffectSpec>,
}

#[derive(Deserialize)]
struct EffectSpec {
    name: String,
    #[serde(default)]
    life: f32,
}

/// Seconds as ticks at the runtime's rate (`ae_sdk::tick_hz`), rounded to
/// the nearest.
pub fn ticks(seconds: f32) -> u64 {
    let t = seconds * ae_sdk::tick_hz() as f32;
    let whole = t as u64;
    whole + u64::from(t - whole as f32 >= 0.5)
}

fn parse(weapons: &[u8], effects: &[u8]) -> Result<Tables, String> {
    let effects: EffectsFile = serde_json::from_slice(effects).map_err(|e| format!("{EFFECTS}: {e}"))?;
    let effect_names: Vec<u64> = effects.effects.iter().map(|e| name_id(&e.name)).collect();
    let index = |name: &Option<String>, weapon: &str, role: &str| -> Result<Option<u32>, String> {
        let Some(name) = name else { return Ok(None) };
        let id = name_id(name);
        effect_names
            .iter()
            .position(|&e| e == id)
            .map(|k| Some(k as u32))
            .ok_or_else(|| format!("{WEAPONS}: weapon `{weapon}`'s {role} effect `{name}` is not in {EFFECTS}"))
    };
    let file: WeaponsFile = serde_json::from_slice(weapons).map_err(|e| format!("{WEAPONS}: {e}"))?;
    let mut table = BTreeMap::new();
    for (name, w) in &file.weapons {
        table.insert(
            name_id(name),
            WeaponDef {
                range: w.range,
                damage: w.damage,
                reload: ticks(w.reload) as u32,
                fire: index(&w.fire, name, "fire")?,
                hit: index(&w.hit, name, "hit")?,
            },
        );
    }
    Ok(Tables {
        weapons: table,
        effects: effects
            .effects
            .iter()
            .map(|e| EffectDef { life: ticks(e.life) })
            .collect(),
        effect_names,
    })
}

/// The tables (read and parsed at the first call).
pub fn tables() -> &'static Tables {
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let read = |path: &str| ae_sdk::content::read(path).unwrap_or_else(|| panic!("no content to read {path} from"));
        parse(&read(WEAPONS), &read(EFFECTS)).unwrap_or_else(|e| panic!("{e}"))
    })
}

/// Read and check the tables and the effects game code names (the first
/// tick's): a bad file or a name it lacks stops the match there, not
/// mid-fight. (A unit's weapon is checked when it is first used.)
pub fn check(effects: &[&str]) {
    tables();
    for name in effects {
        effect_id(name);
    }
}

/// Weapon `id` (a [`Weapon::weapon`](crate::Weapon)); a unit naming a
/// weapon the file lacks stops the match.
pub fn weapon(id: u64) -> &'static WeaponDef {
    tables()
        .weapons
        .get(&id)
        .unwrap_or_else(|| panic!("weapon {id:#x} is not in {WEAPONS}"))
}

/// The index of the effect named `name`.
pub fn effect_id(name: &str) -> u32 {
    let id = name_id(name);
    tables()
        .effect_names
        .iter()
        .position(|&e| e == id)
        .unwrap_or_else(|| panic!("effect `{name}` is not in {EFFECTS}")) as u32
}

pub fn effect(index: u32) -> &'static EffectDef {
    &tables().effects[index as usize]
}
