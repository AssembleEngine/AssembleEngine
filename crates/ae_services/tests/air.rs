//! Skirmish's aircraft over a map: how they fly, find each other, shoot, bomb
//! and fall (`games/skirmish/src/air.rs`, `pilots.rs`, `air_arms.rs`). A few
//! are in the air from the start (the second game parameter), over units that
//! hold their places.

use ae_catalog::Catalog;
use ae_sdk::abi::name_id;
use ae_sdk::weapons::{Arms, Stance};
use ae_services::catalog::CatalogPlugin;
use ae_services::model::ModelPlugin;
use ae_services::nav::{Map, NavPlugin};
use ae_services::sensors::SensorsPlugin;
use ae_services::spatial::SpatialPlugin;
use ae_sim::input::TickBundle;
use ae_sim::runtime::{Runtime, RuntimeConfig, World};
use anyhow::{Context, Result, ensure};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::{Arc, OnceLock};

const EXTENT: u64 = 2048;

fn decode<T: Copy>(bytes: &[u8]) -> T {
    assert!(bytes.len() >= size_of::<T>());
    unsafe { bytes.as_ptr().cast::<T>().read_unaligned() }
}

/// An aircraft in a tick.
#[derive(Clone, Copy, Debug)]
struct Craft {
    id: u64,
    def: u64,
    ally: u32,
    /// Nav x, height, nav y; metres a second.
    at: [f32; 3],
    vel: [f32; 3],
    /// The ground or the water under it.
    ground: f32,
    pull: f32,
    state: u32,
    mode: u32,
    prey: u64,
    /// What its pilot asks for, and how far they take the map to go.
    want: [f32; 3],
    edge: [f32; 2],
    hp: u32,
    shots: [u32; 4],
}

impl Craft {
    fn speed(&self) -> f32 {
        ae_math::sqrt(self.vel.iter().map(|v| v * v).sum())
    }

    fn over(&self) -> f32 {
        self.at[1] - self.ground
    }

    fn is(&self, def: &str) -> bool {
        self.def == name_id(def)
    }
}

struct Sky {
    rt: Runtime,
    world: World,
    workers: usize,
    stream: u64,
}

fn game() -> Result<&'static (Vec<u8>, ModelPlugin)> {
    static GAME: OnceLock<Result<(Vec<u8>, ModelPlugin), String>> = OnceLock::new();
    let load = || -> Result<_> {
        Ok((
            ae_sim::build::game("skirmish")?,
            ModelPlugin::from_content(&content()?)?,
        ))
    };
    GAME.get_or_init(|| load().map_err(|e| format!("{e:#}")))
        .as_ref()
        .map_err(|e| anyhow::anyhow!("{e}"))
}

fn content() -> Result<ae_vfs::Vfs> {
    let mut vfs = ae_vfs::Vfs::new();
    vfs.mount_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../games/skirmish/content"))?;
    Ok(vfs)
}

impl Sky {
    /// `units` on the ground a side, `jets` and `gunships` in the air.
    fn new(units: u64, jets: u64, gunships: u64, workers: usize) -> Result<Self> {
        Self::with(units, [jets, gunships, 0], workers)
    }

    /// [`Self::new`] with scouts too.
    fn with(units: u64, air: [u64; 3], workers: usize) -> Result<Self> {
        Self::over(EXTENT, None, units, air, workers, true)
    }

    /// [`Self::with`] over a map `wide` metres wide, with the bases there, whose
    /// factories build (`builds`) or do not.
    fn over(
        wide: u64,
        starts: Option<[[f32; 2]; 2]>,
        units: u64,
        [jets, gunships, scouts]: [u64; 3],
        workers: usize,
        builds: bool,
    ) -> Result<Self> {
        Self::of(
            &content()?,
            wide,
            starts,
            units,
            [jets, gunships, scouts],
            workers,
            builds,
        )
    }

    /// [`Self::over`] with this content.
    fn of(
        content: &ae_vfs::Vfs,
        wide: u64,
        starts: Option<[[f32; 2]; 2]>,
        units: u64,
        [jets, gunships, scouts]: [u64; 3],
        workers: usize,
        builds: bool,
    ) -> Result<Self> {
        let (wasm, models) = game()?;
        let schema = ae_sim::schema::Schema::from_module(wasm)?;
        let mut catalog = Catalog::load(content, "defs", &schema)?;
        if !builds {
            let parts = catalog.defs.values_mut().flat_map(|d| &mut d.components);
            // (The eleven `builds`, which come first.)
            for c in parts.filter(|c| c.name == "Factory") {
                c.bytes[..11 * 8].fill(0);
            }
        }
        let catalog = Arc::new(catalog);
        let mut nav = NavPlugin::new(Map::LandCrossing, (wide / 8) as i32);
        nav.starts = starts.map(Vec::from).unwrap_or_default();
        let cfg = match workers {
            1 => RuntimeConfig::default(),
            _ => RuntimeConfig {
                max_workers: workers,
                range_rows: 2,
                parallel_min_rows: 1,
                ..RuntimeConfig::default()
            },
        };
        let extent = nav.extent();
        let rt = Runtime::with_hosts(
            wasm,
            cfg,
            vec![
                Arc::new(nav),
                Arc::new(SpatialPlugin::new(extent, 64.0)),
                Arc::new(SensorsPlugin::new(extent)),
                Arc::new(CatalogPlugin::new(catalog)),
                Arc::new(models.clone()),
            ],
        )?;
        let param = wide << 24 | units << 40;
        let world = rt.world_with([param, jets << 16 | gunships << 32 | scouts << 48], workers)?;
        let stream = rt
            .schema
            .components
            .iter()
            .find(|c| c.name == "Order")
            .context("Order")?
            .id;
        Ok(Self {
            rt,
            world,
            workers,
            stream,
        })
    }

    fn rows(&self, name: &str) -> Result<BTreeMap<u64, Vec<u8>>> {
        Ok(self.rt.rows(&self.world, name)?.into_iter().collect())
    }

    fn tick(&mut self) -> Result<()> {
        self.rt.tick(&mut self.world, self.workers)?;
        Ok(())
    }

    fn give(&mut self, commands: Vec<ae_sim::input::Command>) -> Result<()> {
        let mut bundle = TickBundle::new(self.world.tick);
        bundle.commands = commands;
        self.rt.tick_with(&mut self.world, self.workers, &bundle)?;
        Ok(())
    }

    fn crafts(&self) -> Result<Vec<Craft>> {
        let (at, pilots, team, health, arms, defs) = (
            self.rows("Position")?,
            self.rows("Pilot")?,
            self.rows("Team")?,
            self.rows("Health")?,
            self.rows("Arms")?,
            self.rows("Def")?,
        );
        let craft = |(id, bytes): (u64, Vec<u8>)| {
            let a: [f32; 10] = decode(&bytes);
            let p: [f32; 2] = decode(&at[&id]);
            Craft {
                id,
                def: decode(&defs[&id]),
                ally: decode(&team[&id]),
                at: [p[0], a[6], p[1]],
                vel: [a[0], a[1], a[2]],
                ground: a[7],
                pull: a[8],
                state: a[9].to_bits(),
                mode: decode(&pilots[&id][24..]),
                prey: decode(&pilots[&id]),
                want: decode(&pilots[&id][32..]),
                edge: decode(&pilots[&id][68..]),
                hp: decode(&health[&id]),
                shots: decode::<Arms>(&arms[&id]).shots,
            }
        };
        Ok(self.rows("Aloft")?.into_iter().map(craft).collect())
    }
}

/// Two sides' bases, near the map's opposite corners.
const BASES: [f32; 2] = [307.0, 1741.0];

/// An order of `kind` for `c` to the base of side `to`.
fn to_base(sky: &Sky, c: &Craft, kind: u32, to: u32) -> ae_sim::input::Command {
    let at = BASES[to as usize];
    ae_bot::unit_command(c.ally, sky.stream, c.id, kind, false, at, at)
}

/// Aircraft with nothing to do stay up and about their base: the jets go
/// round, never slower than their wings carry them nor off the map, the
/// gunships hang where they are.
#[test]
fn idle_aircraft_keep_about_their_base() -> Result<()> {
    let mut sky = Sky::new(1, 3, 2, 1)?;
    sky.tick()?;
    let first: BTreeMap<u64, Craft> = sky.crafts()?.iter().map(|c| (c.id, *c)).collect();
    ensure!(first.len() == 10, "{} aircraft", first.len());
    for t in 0..1500 {
        sky.tick()?;
        for c in sky.crafts()?.iter().filter(|c| first.contains_key(&c.id)) {
            let was = &first[&c.id];
            let off = ae_math::hypot(c.at[0] - was.at[0], c.at[2] - was.at[2]);
            ensure!(c.state == 0 && c.hp == was.hp, "tick {t}: {c:?}");
            if c.is("jet") || c.is("dragon") {
                ensure!(c.speed() > 60.0 && c.over() > 25.0, "tick {t}: {c:?}");
                ensure!(off < 1300.0, "tick {t}: {off} m off, {c:?}");
                ensure!(
                    [c.at[0], c.at[2]].iter().all(|v| (20.0..2028.0).contains(v)),
                    "tick {t}: {c:?}"
                );
            } else {
                ensure!(off < 30.0 && c.over() > 20.0, "tick {t}: {off} m off, {c:?}");
            }
        }
    }
    Ok(())
}

/// Two flights of jets meet: they shoot missiles, some are hit, and those that
/// are killed fall to the ground, under their own way, and are gone.
#[test]
fn jets_shoot_each_other_down() -> Result<()> {
    let mut sky = Sky::new(1, 4, 0, 1)?;
    sky.tick()?;
    let all = sky.crafts()?;
    let orders = all
        .iter()
        .map(|c| to_base(&sky, c, ae_bot::FIGHT, 1 - c.ally))
        .collect();
    sky.give(orders)?;
    let (mut shot, mut fell, mut low) = (0, BTreeMap::new(), 0);
    let mut evaded = false;
    for t in 0..1500 {
        sky.tick()?;
        let now = sky.crafts()?;
        for c in &now {
            shot = shot.max(c.shots[0]);
            evaded |= c.mode == 3;
            if c.state == 1 {
                fell.entry(c.id).or_insert(t);
            }
            low += (c.state == 1 && c.over() < 8.0) as u32;
            ensure!(c.at.iter().chain(&c.vel).all(|v| v.is_finite()), "{c:?}");
        }
        for (id, at) in &fell {
            ensure!(t < at + 260 || now.iter().all(|c| c.id != *id), "{id} still falls");
        }
    }
    ensure!(shot >= 2 && evaded, "{shot} missiles, evaded {evaded}");
    ensure!(
        fell.len() >= 3 && low > 0,
        "{} fell, {low} ticks near the ground",
        fell.len()
    );
    Ok(())
}

/// The engines of the jets and the gunships burn from the first ticks until one is
/// killed, in flames or not, and no longer: its script holds them on. What has
/// none shows none.
#[test]
fn engines_burn_until_their_aircraft_is_killed() -> Result<()> {
    let effects: serde_json::Value = serde_json::from_slice(&content()?.read("data/effects.json")?)?;
    let effects = effects["effects"].as_array().context("effects")?;
    let index = |name: &str| effects.iter().position(|e| e["name"] == name).map(|k| k as u32);
    let (exhaust, fire) = (index("engine_exhaust"), index("aircraft_fire"));
    let mut sky = Sky::with(1, [4, 1, 1], 1)?;
    sky.tick()?;
    let orders = (sky.crafts()?.iter().filter(|c| c.is("jet") || c.is("dragon")))
        .map(|c| to_base(&sky, c, ae_bot::FIGHT, 1 - c.ally))
        .collect();
    sky.give(orders)?;
    // Whose effects of the kind `of` are on.
    let on = |sky: &Sky, of: Option<u32>| -> Result<BTreeSet<u64>> {
        let held = sky.rows("Fx")?.into_values();
        let held = held.filter(|b| Some(decode::<u32>(&b[56..])) == of);
        Ok(held.map(|b| decode::<u64>(&b[40..])).collect())
    };
    // When each fell, and how many burnt with their engines on.
    let (mut fell, mut burnt): (BTreeMap<u64, u32>, BTreeSet<u64>) = Default::default();
    for t in 0..1500 {
        let crafts = sky.crafts()?;
        if t == 60 {
            // (Under the share of its health at which one burns.)
            for c in crafts.iter().filter(|c| c.is("jet") || c.is("gunship")) {
                sky.rt.poke(&mut sky.world, c.id, "Health", "hp", c.hp / 5)?;
            }
        }
        sky.tick()?;
        if t < 3 {
            continue;
        }
        let engines = on(&sky, exhaust)?;
        for c in sky.crafts()? {
            let has = c.is("jet") || c.is("gunship");
            if c.state == 0 {
                ensure!(engines.contains(&c.id) == has, "tick {t}: {c:?}");
            } else if t > *fell.entry(c.id).or_insert(t) + 2 {
                ensure!(!engines.contains(&c.id), "tick {t}: it falls, {c:?}");
            }
        }
        burnt.extend(on(&sky, fire)?.intersection(&engines));
    }
    let both = fell.keys().filter(|id| burnt.contains(id)).count();
    ensure!(both >= 1, "{} burnt, {} fell, {both} of them", burnt.len(), fell.len());
    Ok(())
}

/// A missile whose target is shot down before it gets there goes on after it,
/// and hits it as it falls.
#[test]
fn missiles_hit_a_falling_aircraft() -> Result<()> {
    let mut sky = Sky::new(1, 12, 0, 1)?;
    sky.tick()?;
    let orders = (sky.crafts()?.iter())
        .map(|c| to_base(&sky, c, ae_bot::FIGHT, 1 - c.ally))
        .collect();
    sky.give(orders)?;
    // Each missile in the air: where it was, and whether its target fell then.
    let mut flying: BTreeMap<u64, ([f32; 3], u64, bool)> = BTreeMap::new();
    let (mut hit, mut lost) = (0, 0);
    for _ in 0..2700 {
        sky.tick()?;
        let crafts: BTreeMap<u64, Craft> = sky.crafts()?.iter().map(|c| (c.id, *c)).collect();
        let (shots, motions) = (sky.rows("Shot")?, sky.rows("ShotMotion")?);
        flying.retain(|id, (at, target, falls)| {
            if shots.contains_key(id) {
                return true;
            }
            if *falls {
                // (Each goes up to 15 m a tick.)
                let near = crafts.get(target).is_some_and(|c| {
                    let off = [0, 1, 2].map(|k| c.at[k] - at[k]);
                    off.iter().map(|v| v * v).sum::<f32>() < 20.0 * 20.0
                });
                (hit, lost) = (hit + near as u32, lost + !near as u32);
            }
            false
        });
        for (id, bytes) in &shots {
            let target = decode::<ae_sdk::shots::Shot>(bytes).target.0;
            let falls = crafts.get(&target).is_some_and(|c| c.state == 1);
            flying.insert(*id, (decode(&motions[id]), target, falls));
        }
    }
    println!("{hit} missiles hit a falling aircraft, {lost} did not");
    ensure!(hit >= 3 && hit > lost, "{hit} hit a falling aircraft, {lost} did not");
    Ok(())
}

/// What an aircraft shoots steers till it is out of its range, a sphere about
/// the muzzle, or has got to a target farther off, with the way of one turn and
/// no more: the jets' missiles and the gunships' rockets, which fly down at
/// what is on the ground, get as far as they are fired from, and hit.
#[test]
fn aircraft_shots_last_for_their_range() -> Result<()> {
    use ae_sdk::shots::{RangeShape, Shot, ShotMotion, way_out};
    // (The weapon, and its content: the range, the speed, the turn rate.)
    for (weapon, [range, speed, turns], air, units) in [
        ("air_missile", [400.0, 170.0, 1.4], [8, 0], 1),
        ("gunship_rockets", [220.0, 120.0, 0.5], [0, 8], 12),
    ] {
        let mut sky = Sky::new(units, air[0], air[1], 1)?;
        sky.tick()?;
        let orders = (sky.crafts()?.iter())
            .map(|c| to_base(&sky, c, ae_bot::FIGHT, 1 - c.ally))
            .collect();
        sky.give(orders)?;
        // Each in flight: where it is, its target, and whether it was fired
        // from near the edge of the range.
        let mut flying: BTreeMap<u64, ([f32; 3], u64, bool)> = BTreeMap::new();
        let (mut fired, mut far, mut hit, mut spent, mut steep) = (0, 0, 0, 0, 0.0f32);
        for t in 0..2400 {
            sky.tick()?;
            let (at, ground, crafts) = (sky.rows("Position")?, sky.rows("Ground")?, sky.crafts()?);
            let place = |e: u64| -> Option<[f32; 3]> {
                let (p, y): ([f32; 2], f32) = (decode(at.get(&e)?), decode(ground.get(&e)?));
                let flies = crafts.iter().find(|c| c.id == e);
                Some([p[0], flies.map_or(y, |c| c.at[1]), p[1]])
            };
            let apart = |a: [f32; 3], b: [f32; 3]| {
                let off = [0, 1, 2].map(|k| a[k] - b[k]);
                ae_math::sqrt(off.iter().map(|v| v * v).sum())
            };
            let (shots, motions) = (sky.rows("Shot")?, sky.rows("ShotMotion")?);
            flying.retain(|id, (was, target, from_far)| {
                let there = shots.contains_key(id);
                if !there && *from_far && place(*target).is_some_and(|p| apart(p, *was) < 20.0) {
                    hit += 1;
                }
                there
            });
            for (id, bytes) in &shots {
                let shot: Shot = decode(bytes);
                if shot.weapon != name_id(weapon) {
                    continue;
                }
                let m: ShotMotion = decode(&motions[id]);
                spent += (shot.fuel == 0) as u32;
                if let Some(f) = flying.get_mut(id) {
                    (f.0, f.1) = (m.pos, shot.target.0);
                    continue;
                }
                let to = [0, 1, 2].map(|k| shot.aim[k] - m.pos[k]);
                let long = apart(shot.aim, m.pos);
                ensure!(shot.reach == range && shot.from == m.pos, "tick {t}: {shot:?} at {m:?}");
                let edge = way_out(RangeShape::of(shot.shape), shot.reach, shot.reach, [0.0; 3], to);
                ensure!(
                    (edge - range).abs() < 0.1,
                    "{edge} m to the edge of a sphere of {range}"
                );
                let (lasts, asks) = (
                    (shot.fuel - shot.born) as f32 / 30.0,
                    edge.max(long) / speed + 1.0 / turns,
                );
                ensure!((lasts - asks).abs() < 0.1, "tick {t}: {lasts} s for {asks}: {shot:?}");
                let from_far = long > 0.9 * range;
                (fired, far) = (fired + 1, far + from_far as u32);
                steep = steep.max(-to[1] / long);
                flying.insert(*id, (m.pos, shot.target.0, from_far));
            }
        }
        println!("{weapon}: {fired} fired, {far} from far off, {hit} of them hit, {spent} ticks spent, {steep} down");
        ensure!(
            far >= 5 && hit * 4 >= far * 3,
            "{weapon}: {hit} of {far} of {fired} hit"
        );
        ensure!(
            weapon != "gunship_rockets" || spent == 0,
            "{weapon}: {spent} ticks spent"
        );
    }
    Ok(())
}

/// An aircraft that comes down hurts those around, as any unit that blows up
/// does: here a death's blast kills all within 60 m, and those an aircraft
/// comes down near are dead right after.
#[test]
fn a_falling_aircraft_hurts_those_it_falls_on() -> Result<()> {
    let mut vfs = content()?;
    let mut weapons: serde_json::Value = serde_json::from_slice(&vfs.read("data/weapons.json")?)?;
    let death = &mut weapons["weapons"]["unit_death"];
    death["damage"] = 5000.into();
    death["explosion"]["radius"] = 60.into();
    death["explosion"]["edge"] = 1.into();
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("air-falls");
    std::fs::create_dir_all(dir.join("data"))?;
    std::fs::write(dir.join("data/weapons.json"), serde_json::to_vec(&weapons)?)?;
    vfs.mount_dir(dir)?;
    let mut sky = Sky::of(&vfs, EXTENT, None, 40, [0, 0, 4], 1, false)?;
    sky.tick()?;
    // Each side's scouts over the other's units, which shoot them down.
    let orders = (sky.crafts()?.iter())
        .map(|c| to_base(&sky, c, ae_bot::MOVE, 1 - c.ally))
        .collect();
    sky.give(orders)?;
    let standing = |sky: &Sky| -> Result<BTreeMap<u64, [f32; 2]>> {
        let (at, health) = (sky.rows("Position")?, sky.rows("Health")?);
        let units = sky.rows("NavAgent")?.into_keys();
        Ok(units
            .filter(|e| health.get(e).is_some_and(|h| decode::<u32>(h) > 0))
            .map(|e| (e, decode(&at[&e])))
            .collect())
    };
    let (mut falling, mut down): (Vec<Craft>, _) = (Vec::new(), 0);
    for t in 0..3600 {
        let before = standing(&sky)?;
        sky.tick()?;
        let crafts = sky.crafts()?;
        // One that meets the ground is gone in the same tick.
        let gone = |c: &&Craft| c.over() < 15.0 && crafts.iter().all(|o| o.id != c.id);
        for c in falling.iter().filter(gone) {
            down += 1;
            let near: Vec<u64> = (before.iter())
                .filter(|(_, p)| ae_math::hypot(p[0] - c.at[0], p[1] - c.at[2]) < 40.0)
                .map(|(e, _)| *e)
                .collect();
            if near.is_empty() {
                continue;
            }
            for _ in 0..2 {
                sky.tick()?;
            }
            let after = standing(&sky)?;
            let left = near.iter().filter(|e| after.contains_key(e)).count();
            ensure!(left == 0, "tick {t}: {left} of {} near one live", near.len());
            println!("tick {t}: it fell on {}", near.len());
            return Ok(());
        }
        falling = crafts.into_iter().filter(|c| c.state == 1).collect();
    }
    anyhow::bail!("none of {down} fell near a unit")
}

/// The health of side `ally`'s factory (0: gone), and its id.
fn factory(sky: &Sky, ally: u32) -> Result<(u64, u32)> {
    let (team, health) = (sky.rows("Team")?, sky.rows("Health")?);
    let mut all = sky.rows("Factory")?.into_keys();
    let id = all.find(|e| decode::<u32>(&team[e]) == ally);
    Ok(id.map_or((0, 0), |e| (e, decode(&health[&e]))))
}

/// Jets told to attack a factory bomb it, in one pass after another; the other
/// side's, on hold fire, let them.
#[test]
fn jets_bomb_what_they_are_told_to() -> Result<()> {
    let mut sky = Sky::new(1, 2, 0, 1)?;
    sky.tick()?;
    let target = factory(&sky, 1)?;
    let orders = sky.crafts()?.into_iter().map(|c| match c.ally {
        0 => ae_bot::attack_command(0, sky.stream, c.id, target.0, false),
        _ => ae_bot::stance_command(1, sky.stream, c.id, Stance::HOLD, 0),
    });
    let orders = orders.collect();
    sky.give(orders)?;
    let mut dropped = 0;
    for _ in 0..1500 {
        sky.tick()?;
        dropped = dropped.max(sky.crafts()?.iter().map(|c| c.shots[2]).max().unwrap_or(0));
    }
    let left = factory(&sky, 1)?.1;
    ensure!(dropped >= 8 && left + 500 < target.1, "{dropped} bombs, {left} left");
    Ok(())
}

/// Gunships sent at a base shoot what stands there from about it, and what can
/// shoots back.
#[test]
fn gunships_fight_what_is_on_the_ground() -> Result<()> {
    let mut sky = Sky::new(6, 0, 3, 1)?;
    sky.tick()?;
    let mine: Vec<Craft> = sky.crafts()?.into_iter().filter(|c| c.ally == 0).collect();
    let orders = mine.iter().map(|c| to_base(&sky, c, ae_bot::FIGHT, 1)).collect();
    sky.give(orders)?;
    // Those that stand there now: their factory makes others.
    let (team, air) = (sky.rows("Team")?, sky.rows("Aloft")?);
    let theirs: Vec<u64> = sky
        .rows("Health")?
        .into_keys()
        .filter(|e| team.get(e).is_some_and(|t| decode::<u32>(t) == 1) && !air.contains_key(e))
        .collect();
    let whole = |sky: &Sky| -> Result<u32> {
        let health = sky.rows("Health")?;
        Ok(theirs
            .iter()
            .filter_map(|e| health.get(e))
            .map(|h| decode::<u32>(h))
            .sum())
    };
    let before = whole(&sky)?;
    let (mut hurt, mut most) = (false, [0u32; 4]);
    for _ in 0..2300 {
        sky.tick()?;
        for c in sky.crafts()?.iter().filter(|c| mine.iter().any(|m| m.id == c.id)) {
            hurt |= c.hp < 480;
            most = std::array::from_fn(|k| most[k].max(c.shots[k]));
        }
    }
    let after = whole(&sky)?;
    ensure!(most[0] > 30 && most[1] >= 8 && hurt, "shots {most:?}, hurt {hurt}");
    ensure!(after + 300 < before, "{before} -> {after}");
    Ok(())
}

/// An aircraft goes where it is told and stays about there; told to stop, it
/// keeps to where it is.
#[test]
fn aircraft_go_where_they_are_told() -> Result<()> {
    let mut sky = Sky::new(1, 1, 1, 1)?;
    sky.tick()?;
    let to = [900.0f32, 700.0];
    let mine: Vec<Craft> = sky.crafts()?.into_iter().filter(|c| c.ally == 0).collect();
    let order = |c: &Craft| ae_bot::unit_command(0, sky.stream, c.id, ae_bot::MOVE, false, to[0], to[1]);
    // (No enemy takes it off its way.)
    let hold = |c: &Craft| ae_bot::stance_command(0, sky.stream, c.id, Stance::HOLD, 0);
    let orders = mine.iter().flat_map(|c| [order(c), hold(c)]).collect();
    sky.give(orders)?;
    let off = |c: &Craft| ae_math::hypot(c.at[0] - to[0], c.at[2] - to[1]);
    let find =
        |sky: &Sky, id: u64| -> Result<Craft> { sky.crafts()?.into_iter().find(|c| c.id == id).context("it is gone") };
    for t in 0..1700 {
        sky.tick()?;
        for m in &mine {
            let c = find(&sky, m.id)?;
            let most = if c.is("jet") { 420.0 } else { 16.0 };
            ensure!(t < 1100 || off(&c) < most, "tick {t}: {} m off, {c:?}", off(&c));
        }
    }
    // Two orders, the second to stop.
    let gunship = mine.iter().find(|c| c.is("gunship")).context("a gunship")?.id;
    let go = ae_bot::unit_command(0, sky.stream, gunship, ae_bot::MOVE, false, 300.0, 700.0);
    sky.give(vec![go])?;
    for _ in 0..150 {
        sky.tick()?;
    }
    let from = find(&sky, gunship)?;
    let stop = ae_bot::unit_command(0, sky.stream, gunship, ae_bot::STOP, false, 0.0, 0.0);
    sky.give(vec![stop])?;
    for _ in 0..300 {
        sky.tick()?;
    }
    let c = find(&sky, gunship)?;
    let went = ae_math::hypot(c.at[0] - from.at[0], c.at[2] - from.at[2]);
    ensure!(went < 100.0 && c.speed() < 2.0 && off(&c) > 60.0, "{went} m on, {c:?}");
    Ok(())
}

/// Scouts go round the map from the start with nobody telling them to, carry
/// nothing, keep out of reach of the enemies on the ground they come by, and do
/// as they are told all the same. (Until the factories make the first jets,
/// which shoot them down.)
#[test]
fn scouts_patrol_on_their_own() -> Result<()> {
    let mut sky = Sky::with(12, [0, 0, 3], 1)?;
    sky.tick()?;
    let first = sky.crafts()?;
    ensure!(first.len() == 6, "{} scouts", first.len());
    // The parts of the map, 256 m wide, that side 0's have been over.
    let mut been = std::collections::BTreeSet::new();
    let mut close = 0;
    for t in 0..1790 {
        sky.tick()?;
        let team = sky.rows("Team")?;
        let ground: Vec<[f32; 2]> = {
            let air = sky.rows("Aloft")?;
            (sky.rows("NavAgent")?.keys())
                .filter(|e| !air.contains_key(e) && team.get(e).is_some_and(|t| decode::<u32>(t) == 1))
                .filter_map(|e| Some(decode(sky.rows("Position").ok()?.get(e)?)))
                .take(if t % 30 == 0 { usize::MAX } else { 0 })
                .collect()
        };
        for c in sky.crafts()?.iter().filter(|c| first.iter().any(|f| f.id == c.id)) {
            ensure!(c.shots == [0; 4] && c.prey == 0, "tick {t}: {c:?}");
            if c.ally == 0 {
                been.insert([c.at[0], c.at[2]].map(|v| (v / 256.0) as u32));
                let near = |g: &&[f32; 2]| ae_math::hypot(g[0] - c.at[0], g[1] - c.at[2]) < 240.0;
                close += ground.iter().any(|g| near(&g)) as u32;
            }
        }
    }
    let left = sky.crafts()?;
    let alive = first
        .iter()
        .filter(|f| left.iter().any(|c| c.id == f.id && c.hp > 0))
        .count();
    ensure!(
        been.len() >= 16 && alive == 6 && close == 0,
        "{} parts, {alive} alive, {close} s close",
        been.len()
    );
    println!("{} parts", been.len());
    let mine = *left.iter().find(|c| c.ally == 0).context("a scout")?;
    sky.give(vec![ae_bot::unit_command(
        0,
        sky.stream,
        mine.id,
        ae_bot::MOVE,
        false,
        500.0,
        900.0,
    )])?;
    let mut nearest = f32::INFINITY;
    for _ in 0..900 {
        sky.tick()?;
        if let Some(c) = sky.crafts()?.iter().find(|c| c.id == mine.id) {
            nearest = nearest.min(ae_math::hypot(c.at[0] - 500.0, c.at[2] - 900.0));
        }
    }
    ensure!(nearest < 20.0, "{nearest} m off");
    // It stays there for a while, then patrols again.
    let off = |sky: &Sky| -> Result<f32> {
        let all = sky.crafts()?;
        let c = all.iter().find(|c| c.id == mine.id).context("the scout")?;
        Ok(ae_math::hypot(c.at[0] - 500.0, c.at[2] - 900.0))
    };
    for t in 0.. {
        ensure!(t < 900, "still there");
        sky.tick()?;
        if off(&sky)? > 300.0 {
            break;
        }
    }
    Ok(())
}

/// A scout told to hold its position does not patrol.
#[test]
fn a_scout_that_holds_its_position_stays() -> Result<()> {
    let mut sky = Sky::with(1, [0, 0, 1], 1)?;
    sky.tick()?;
    let mine = *sky.crafts()?.iter().find(|c| c.ally == 0).context("a scout")?;
    let at = [500.0, 900.0];
    sky.give(vec![ae_bot::unit_command(
        0,
        sky.stream,
        mine.id,
        ae_bot::MOVE,
        false,
        at[0],
        at[1],
    )])?;
    let (fire, flags) = (Stance::HOLD, Stance::HOLD_POSITION);
    sky.give(vec![ae_bot::stance_command(0, sky.stream, mine.id, fire, flags)])?;
    for _ in 0..1700 {
        sky.tick()?;
    }
    let all = sky.crafts()?;
    let c = all.iter().find(|c| c.id == mine.id).context("the scout")?;
    let off = ae_math::hypot(c.at[0] - 500.0, c.at[2] - 900.0);
    ensure!(off < 30.0, "{off} m off");
    Ok(())
}

/// The share of a map 8 km wide (percent, in parts 256 m wide) that `scouts` of
/// side 0 have been near enough to see in so many minutes, with no enemy
/// aircraft; the bases in opposite corners, or at `starts`.
fn seen_by_scouts(starts: Option<[[f32; 2]; 2]>, scouts: u64, minutes: u64) -> Result<usize> {
    const WIDE: u64 = 8192;
    const PART: f32 = 256.0;
    let n = WIDE as usize / PART as usize;
    let mut sky = Sky::over(WIDE, starts, 12, [0, 0, scouts], 1, false)?;
    let mut seen = vec![false; n * n];
    for t in 0..minutes * 60 * 30 {
        sky.tick()?;
        if t % 15 != 0 {
            continue;
        }
        for c in sky.crafts()?.iter().filter(|c| c.ally == 0) {
            for (k, s) in seen.iter_mut().enumerate() {
                let at = [k % n, k / n].map(|v| (v as f32 + 0.5) * PART);
                *s |= ae_math::hypot(at[0] - c.at[0], at[1] - c.at[2]) < 700.0;
            }
        }
    }
    let share = 100 * seen.iter().filter(|s| **s).count() / seen.len();
    println!("{scouts} scouts, {minutes} min: {share}%");
    Ok(share)
}

/// Scouts see the whole map, wherever on it the bases are.
#[test]
fn scouts_see_the_whole_map() -> Result<()> {
    let share = seen_by_scouts(None, 6, 6)?;
    ensure!(share >= 92, "{share}%");
    Ok(())
}

#[test]
fn scouts_see_the_whole_map_from_its_edge() -> Result<()> {
    let share = seen_by_scouts(Some([[1604.0, 2084.0], [4676.0, 2084.0]]), 6, 6)?;
    ensure!(share >= 92, "{share}%");
    Ok(())
}

/// Two take longer, and leave no corner out either.
#[test]
fn two_scouts_see_most_of_the_map() -> Result<()> {
    let share = seen_by_scouts(None, 2, 9)?;
    ensure!(share >= 70, "{share}%");
    Ok(())
}

/// The bots' gunships and jets go to battle with their army, not ahead of it.
#[test]
fn the_bots_aircraft_fly_with_the_army() -> Result<()> {
    let mut sky = Sky::with(40, [2, 2, 0], 1)?;
    let bots = ae_bot::SkirmishBot::pair(&sky.rt)?;
    sky.tick()?;
    let first = sky.crafts()?;
    let foe = |ally: u32| BASES[1 - ally as usize];
    let left_to = |ally: u32, x: f32, y: f32| ae_math::hypot(x - foe(ally), y - foe(ally));
    // The most an aircraft was ahead of the foremost unit of its side, metres.
    let mut ahead = [0.0f32; 2];
    for t in 0..1500 {
        let mut all = Vec::new();
        for b in &bots {
            b.commands(&sky.rt, &sky.world, &mut all)?;
        }
        sky.give(all)?;
        if t < 600 || t % 15 != 0 {
            continue;
        }
        let team = sky.rows("Team")?;
        let at = sky.rows("Position")?;
        let mut front = [f32::INFINITY; 2];
        for e in sky.rows("NavAgent")?.keys() {
            let (ally, p) = (decode::<u32>(&team[e]), decode::<[f32; 2]>(&at[e]));
            front[ally as usize] = front[ally as usize].min(left_to(ally, p[0], p[1]));
        }
        for c in sky.crafts()?.iter().filter(|c| c.state == 0) {
            let k = (c.is("jet") || c.is("dragon")) as usize;
            ahead[k] = ahead[k].max(front[c.ally as usize] - left_to(c.ally, c.at[0], c.at[2]));
        }
    }
    let queues = sky.rows("Queue")?;
    let idle = first
        .iter()
        .filter(|c| queues.get(&c.id).is_some_and(|q| decode::<u32>(q) == 0))
        .count();
    println!("ahead: gunships {:.0} m, jets {:.0} m; {idle} idle", ahead[0], ahead[1]);
    ensure!(ahead[0] < 200.0 && ahead[1] < 700.0, "{ahead:?}");
    Ok(())
}

/// A battle in the air and on the ground is the same on one worker and four.
#[test]
fn a_battle_with_aircraft_is_the_same_at_four_workers() -> Result<()> {
    let run = |workers: usize| -> Result<Vec<u128>> {
        let mut sky = Sky::with(6, [3, 3, 2], workers)?;
        sky.tick()?;
        let all = sky.crafts()?;
        let orders = all
            .iter()
            .map(|c| to_base(&sky, c, ae_bot::FIGHT, 1 - c.ally))
            .collect();
        sky.give(orders)?;
        let mut digests = Vec::new();
        for t in 0..2400 {
            sky.tick()?;
            if t % 200 == 199 {
                digests.push(sky.rt.digest(&sky.world)?.total);
            }
        }
        Ok(digests)
    };
    let (one, four) = (run(1)?, run(4)?);
    ensure!(one == four, "1 and 4 workers differ:\n{one:x?}\n{four:x?}");
    Ok(())
}

/// Prints what they do: `AIR=units,jets,gunships,seconds,every,order`
/// (`order`: a kind given to all aircraft at the first second, to the other
/// side's base).
#[test]
#[ignore = "prints a flight, for a look"]
fn show() -> Result<()> {
    let text = std::env::var("AIR").unwrap_or("0,1,1,40,30".into());
    let n: Vec<u64> = text.split(',').map(|v| v.parse().unwrap()).collect();
    let mut sky = Sky::new(n[0], n[1], n[2], 1)?;
    for t in 0..n[3] * 30 {
        match n.get(5) {
            Some(&kind) if t == 30 => {
                let base = |ally: u32| if ally == 0 { 1741.0 } else { 307.0 };
                let order = |c: &Craft| {
                    let to = base(c.ally);
                    ae_bot::unit_command(c.ally, sky.stream, c.id, kind as u32, false, to, to)
                };
                let all = sky.crafts()?.iter().map(order).collect();
                sky.give(all)?;
            }
            _ => sky.tick()?,
        }
        if t % n[4] != 0 {
            continue;
        }
        if t % 150 == 0 {
            // The health of what stands on the ground, a side.
            let (team, air) = (sky.rows("Team")?, sky.rows("Aloft")?);
            let mut hp = [Vec::new(), Vec::new()];
            for (e, h) in sky.rows("Health")? {
                if let Some(t) = team.get(&e).filter(|_| !air.contains_key(&e)) {
                    hp[decode::<u32>(t) as usize & 1].push(decode::<u32>(&h));
                }
            }
            println!("ground {t}: {hp:?}");
        }
        for c in sky.crafts()? {
            println!(
                "{t:5} {:3} a{} at {:6.0} {:6.0} over {:5.1} v {:5.1} vy {:5.1} g {:4.1} st {} mode {} prey {:3} hp {:3} shots {:?} want {:5.2?} edge {:?}",
                c.id & 0xFFF,
                c.ally,
                c.at[0],
                c.at[2],
                c.over(),
                c.speed(),
                c.vel[1],
                c.pull,
                c.state,
                c.mode,
                c.prey & 0xFFF,
                c.hp,
                c.shots,
                c.want,
                c.edge
            );
        }
    }
    Ok(())
}

/// Two bots' battle: `ARMY=units,jets,gunships,scouts,seconds`, a line every
/// ten seconds.
#[test]
#[ignore = "a probe"]
fn army() -> Result<()> {
    let text = std::env::var("ARMY").unwrap_or("100,4,4,1,240".into());
    let n: Vec<u64> = text.split(',').map(|v| v.parse().unwrap()).collect();
    let mut sky = Sky::with(n[0], [n[1], n[2], n[3]], 4)?;
    let bots = ae_bot::SkirmishBot::pair(&sky.rt)?;
    sky.tick()?;
    let (mut bombs, mut runs, mut guns) = (BTreeMap::new(), 0u32, BTreeMap::new());
    for t in 0..n[4] * 30 {
        let mut all = Vec::new();
        for b in &bots {
            b.commands(&sky.rt, &sky.world, &mut all)?;
        }
        sky.give(all)?;
        for c in sky.crafts()? {
            match c.is("jet") || c.is("dragon") {
                true => bombs.insert(c.id, c.shots[2]),
                false => guns.insert(c.id, c.shots[0]),
            };
            runs += (c.mode == 5) as u32;
        }
        if t % 300 != 0 {
            continue;
        }
        let team = sky.rows("Team")?;
        let (mut ground, mut air) = ([0u32; 2], [[0u32; 3]; 2]);
        for e in sky.rows("NavAgent")?.keys() {
            ground[decode::<u32>(&team[e]) as usize] += 1;
        }
        for c in sky.crafts()?.iter().filter(|c| c.state == 0) {
            let k = if c.is("jet") || c.is("dragon") {
                0
            } else if c.is("gunship") || c.is("drake") {
                1
            } else {
                2
            };
            air[c.ally as usize][k] += 1;
        }
        let (bombs, guns) = (bombs.values().sum::<u32>(), guns.values().sum::<u32>());
        println!(
            "{:4} s ground {ground:?} air {air:?} bombs {bombs} in {runs} ticks of runs, gunships' shots {guns}",
            t / 30
        );
    }
    Ok(())
}
