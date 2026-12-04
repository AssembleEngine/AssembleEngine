//! What each player sees: the stream system that fills a player's render
//! world after each tick (the engine runs it on request, outside the tick;
//! it only reads). The observer is an allyteam. [`view_rows`] gives every
//! unit and building a level (`ae_sdk::level`), and `ae_sdk`'s
//! `Run::stream_view` copies each component whose view class
//! (`#[component(view = ..)]`) shows at that level (`ae_sdk::stream`; the
//! engine only reserves and copies):
//! * **own** when it is the allyteam's: every component but `never` ones
//!   (`owner` ones too: `Goal`, `Factory`, `Queue`);
//! * **in sight** when the allyteam has line of sight to its cell
//!   (`ae_sdk::nav::cover`, the engine's `host(sensors)`): `always`, `los`
//!   and `radar` components (`Team`, `Position`, `Body`, `Look`, `Health`,
//!   `Orientation`, `Layers`, ...);
//! * a **blip** when the allyteam only has radar there: `always` ones
//!   (`Team`) and `radar` ones as this system degrades them (`Position`
//!   and its previous tick, wobbled);
//! * otherwise absent.
//!
//! The [`SPECTATOR`] observer sees every row as its own.
//!
//! **Custom bones** (child entities with a `BoneId` and a `BoneAnim`, which
//! the client's pose pass reads beside their unit's `Layers`) go at their
//! unit's level as [`view_bones`] finds it: own, in sight, or absent (a
//! blip is drawn without a pose). The render world links each to its
//! unit, as the sim does.
//!
//! **Ids.** Every row is under its sim entity id, own or not: the client
//! names units (orders, selection) by them.
//!
//! **Effects** ([`view_fx`]): the sim's `Effect`s of the last [`FX_TICKS`]
//! ticks whose point the observer has in line of sight, as `EffectRow`s
//! under made-up ids (`ae_sdk::fx::show`); an explosion over water says
//! so. The client starts each once, by its tick: a frame that missed the
//! last streams still starts theirs.
//!
//! **Radar wobble.** A blip is moved by up to [`WOBBLE`] metres in x and y,
//! by a hash of (observer seed, entity, tick bucket), blended over
//! [`WOBBLE_TICKS`], so blips drift instead of jittering.

use ae_sdk::abi::name_id;
use ae_sdk::abi::query::{COVER_LOS, COVER_RADAR};
use ae_sdk::anim::BoneId;
use ae_sdk::fx::{self, EffectRow, row};
use ae_sdk::level::{HIDDEN, OWN, RADAR, SIGHT};
use ae_sdk::nav::{CELL_SIZE, COVER_POINTS, Position, Team, cover, start_water};
use ae_sdk::{Degraded, Entity, Run, parent, system};

/// The observer that sees everything (no allyteam).
pub const SPECTATOR: u32 = u32::MAX;

/// Radar wobble amplitude, metres (3 sensor cells), and the ticks it
/// drifts over.
pub const WOBBLE: f32 = 96.0;
pub const WOBBLE_TICKS: u64 = 30;

/// An observer's seed: keys its blips' wobble (local, never synced).
pub fn seed(ally: u32) -> u64 {
    0x0B5E_4E00 ^ ally as u64
}

fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// A hash to `[-1, 1)`.
fn unit(h: u64) -> f32 {
    (h >> 40) as f32 / (1u64 << 23) as f32 - 1.0
}

/// A blip's wobble at `tick`: (dx, dy) metres.
pub fn wobble(seed: u64, id: u64, tick: u64) -> (f32, f32) {
    let (bucket, t) = (tick / WOBBLE_TICKS, (tick % WOBBLE_TICKS) as f32 / WOBBLE_TICKS as f32);
    let at = |b: u64, axis: u64| unit(mix(seed ^ mix(id << 1 | axis) ^ mix(b)));
    let lerp = |axis| at(bucket, axis) * (1.0 - t) + at(bucket + 1, axis) * t;
    (lerp(0) * WOBBLE, lerp(1) * WOBBLE)
}

/// Every entity with a place and an owner (units, buildings): its level
/// for the observer; the host copies what each component's view class
/// shows at that level, and the wobbled positions of the radar-only rows.
#[system(stream, read(Position, Team))]
pub fn view_rows(run: &Run) {
    let ally = run.observer();
    let n = run.len();
    let (entities, pos, prev, team) = (
        run.entities(),
        run.read::<Position>(),
        run.read_prev::<Position>(),
        run.read::<Team>(),
    );
    let mut levels = vec![OWN; n];
    let others: Vec<usize> = match ally {
        SPECTATOR => Vec::new(),
        _ => (0..n).filter(|&i| team[i].ally != ally).collect(),
    };
    let mut bits = [0u8; COVER_POINTS];
    for batch in others.chunks(COVER_POINTS) {
        let points: Vec<[f32; 2]> = batch.iter().map(|&i| [pos[i].x, pos[i].y]).collect();
        cover(ally, &points, &mut bits[..batch.len()]);
        for (k, &i) in batch.iter().enumerate() {
            levels[i] = match bits[k] {
                b if b & COVER_LOS != 0 => SIGHT,
                b if b & COVER_RADAR != 0 => RADAR,
                _ => HIDDEN,
            };
        }
    }
    // The radar-only rows' positions, now and a tick ago, wobbled.
    let seed = seed(ally);
    let (mut now, mut before) = (Vec::new(), Vec::new());
    for i in (0..n).filter(|&i| levels[i] == RADAR) {
        let id = entities[i].0;
        let (dx, dy) = wobble(seed, id, run.tick());
        let (px, py) = wobble(seed, id, run.tick().wrapping_sub(1));
        now.push(Position {
            x: pos[i].x + dx,
            y: pos[i].y + dy,
        });
        before.push(Position {
            x: prev[i].x + px,
            y: prev[i].y + py,
        });
    }
    run.stream_view(&levels, &[Degraded::of(&now), Degraded::prev(&before)]);
}

/// Every custom bone at its unit's level for the observer: own, in sight
/// (line of sight to the unit's cell), else absent. Bones of the same unit
/// are near in rows, so a unit's level is asked once per run of them.
#[system(stream, read(BoneId), get(Position, Team))]
pub fn view_bones(run: &Run) {
    let ally = run.observer();
    let ids = run.entities();
    let mut levels = vec![HIDDEN; run.len()];
    let mut last: Option<(Entity, u8)> = None;
    for (i, level) in levels.iter_mut().enumerate() {
        let Some(unit) = parent(ids[i]) else { continue };
        *level = match last {
            Some((u, l)) if u == unit => l,
            _ => {
                let l = unit_level(run, ally, unit);
                last = Some((unit, l));
                l
            }
        };
    }
    run.stream_view(&levels, &[]);
}

/// `unit`'s level for observer `ally`, its radar level counted as hidden.
fn unit_level(run: &Run, ally: u32, unit: Entity) -> u8 {
    let (Some(team), Some(pos)) = (run.get_of::<Team>(unit), run.get_of::<Position>(unit)) else {
        return HIDDEN;
    };
    if ally == SPECTATOR || team.ally == ally {
        return OWN;
    }
    let mut bits = [0u8; 1];
    cover(ally, &[[pos.x, pos.y]], &mut bits);
    if bits[0] & COVER_LOS != 0 { SIGHT } else { HIDDEN }
}

/// Ticks of effects each stream carries ([`view_fx`]): a client that
/// misses up to this many streams (a frame of up to 100 ms) still starts
/// every effect.
pub const FX_TICKS: u64 = 3;

/// The effects of the last [`FX_TICKS`] ticks whose point the observer has
/// in line of sight (every one for the spectator), as render rows; an
/// [`EXPLOSION`](crate::EXPLOSION) over water (the map's water at its cell)
/// is flagged so.
#[system(stream)]
pub fn view_fx(run: &Run) {
    let ally = run.observer();
    let effects = fx::recent(run.tick().saturating_sub(FX_TICKS - 1));
    let explosion = name_id(crate::EXPLOSION);
    let mut rows = Vec::with_capacity(effects.len());
    let mut bits = [COVER_LOS; COVER_POINTS];
    let mut points = Vec::with_capacity(COVER_POINTS);
    for batch in effects.chunks(COVER_POINTS) {
        if ally != SPECTATOR {
            points.clear();
            points.extend(batch.iter().map(|e| [e.pos[0], e.pos[2]]));
            cover(ally, &points, &mut bits[..batch.len()]);
        }
        for (e, &b) in batch.iter().zip(&bits) {
            if b & COVER_LOS == 0 {
                continue;
            }
            let cell = |v: f32| libm::floorf(v / CELL_SIZE) as i32;
            let water = e.effect == explosion && start_water(cell(e.pos[0]), cell(e.pos[2])) > 0;
            rows.push(EffectRow::of(e, 0.0, if water { row::WATER } else { 0 }));
        }
    }
    fx::show(run, &rows);
}
