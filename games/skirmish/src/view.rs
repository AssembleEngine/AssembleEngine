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
//!   (the [`Visibility`] the engine's `host(sensors)` keeps): `always`, `los`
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
//! **Props** ([`view_props`]): the destroyed ones in line of sight. **Wrecks**
//! ([`view_wrecks`]): those in line of sight.
//!
//! **Singletons** ([`view_singles`]): those of view class `always` go to
//! every observer as they are, such as the match, which says who won.
//!
//! **Effects** ([`view_fx`], [`view_fx_lasting`]): not rows but records
//! on the `fx` channel's shared buffer, which the client module takes
//! turns on: the effects of no lifetime sent this tick, and each lasting
//! effect's entity from the first tick the observer sees it until it
//! expires, each once (the client acknowledges a record by the tick it
//! first drew it at). An effect over water says so. An effect whose point
//! the allyteam has on radar and not in line of sight goes as a radar
//! record ([`FX_RADAR`], `FxRecord::radar`: heard, not drawn), at most
//! [`RADAR_FX_TICK`] of no lifetime a tick and [`RADAR_FX_HELD`] lasting
//! ones held; a lasting one that comes into sight is replaced in place by
//! its full record, unacknowledged, so the client draws it.
//!
//! **Radar wobble.** A blip is moved by up to [`WOBBLE`] metres, by a hash of
//! (observer seed, entity, tick bucket), blended over [`WOBBLE_TICKS`], so
//! blips drift instead of jittering. One this puts past the edge of sight or
//! of radar the client draws on the near side of it (`radar_dots.vert`).

use crate::{
    Beam, BeamLine, FX_CHANNEL, FX_HELD, FX_LINE, FX_MISSED, FX_SURFACE, FX_WATER, Fx, FxHeld, FxRecord, fx_read,
    fx_write,
};
use crate::{Felled, Prop, ShotLook, Visibility, Wreck};
use ae_sdk::anim::BoneId;
use ae_sdk::channel;
use ae_sdk::expire::Expires;
use ae_sdk::level::{HIDDEN, OWN, RADAR, SIGHT};
use ae_sdk::math::sqrt;
use ae_sdk::nav::{CELL_SIZE, Ground, Position, Team, start_ground, start_water};
use ae_sdk::shots::{Shot, ShotMotion};
use ae_sdk::spatial::HIT_NONE;
use ae_sdk::vision::{IN_LOS, IN_RADAR};
use ae_sdk::{Degraded, Entity, Run, parent, system};

/// The observer that sees everything (no allyteam).
pub const SPECTATOR: u32 = u32::MAX;

/// How far radar may put a blip from its unit, metres (under a sensor cell),
/// and the ticks it drifts from one such place to the next.
pub const WOBBLE: f32 = 24.0;
pub const WOBBLE_TICKS: u64 = 90;

/// The radar records of effects of no lifetime [`view_fx`] adds a tick, at
/// most (the first sent), and the lasting ones the buffer holds at most
/// ([`view_fx_lasting`]): starting values, set by measuring both sides'
/// holds of the channel in a large battle.
pub const RADAR_FX_TICK: usize = 64;
pub const RADAR_FX_HELD: usize = 64;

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

/// A blip's wobble at `tick`: (dx, dy) metres, within [`WOBBLE`] of none.
pub fn wobble(seed: u64, id: u64, tick: u64) -> (f32, f32) {
    // Each turns at its own ticks, not all at once.
    let tick = tick.wrapping_add(mix(id) % WOBBLE_TICKS);
    let (bucket, t) = (tick / WOBBLE_TICKS, (tick % WOBBLE_TICKS) as f32 / WOBBLE_TICKS as f32);
    // It slows into a place and out of it.
    let t = t * t * (3.0 - 2.0 * t);
    // The square squeezed into the disc.
    let at = |b: u64| {
        let axis = |axis: u64| unit(mix(seed ^ mix(id << 1 | axis) ^ mix(b)));
        let (x, y) = (axis(0), axis(1));
        (x * sqrt(1.0 - 0.5 * y * y), y * sqrt(1.0 - 0.5 * x * x))
    };
    let (a, b) = (at(bucket), at(bucket + 1));
    let lerp = |a: f32, b: f32| (a * (1.0 - t) + b * t) * WOBBLE;
    (lerp(a.0, b.0), lerp(a.1, b.1))
}

/// Every entity with a place and an owner (units, buildings): its level
/// for the observer; the host copies what each component's view class
/// shows at that level, and the wobbled positions of the radar-only rows.
#[system(stream, read(Position, Team), single(Visibility))]
pub fn view_rows(run: &Run) {
    let ally = run.observer();
    let n = run.len();
    let (entities, pos, prev, team) = (
        run.entities(),
        run.read::<Position>(),
        run.read_prev::<Position>(),
        run.read::<Team>(),
    );
    let vision = run.single::<Visibility>();
    let levels: Vec<u8> = (0..n)
        .map(|i| match ally {
            _ if ally == SPECTATOR || team[i].ally == ally => OWN,
            _ => match sight(vision, ally, [pos[i].x, pos[i].y]) {
                Sight::Seen => SIGHT,
                Sight::Radar => RADAR,
                Sight::None => HIDDEN,
            },
        })
        .collect();
    // The radar-only rows' positions, now and a tick ago, wobbled.
    let seed = seed(ally);
    let blips = levels.iter().filter(|&&l| l == RADAR).count();
    let (mut now, mut before) = (Vec::with_capacity(blips), Vec::with_capacity(blips));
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

/// Every prop that was destroyed and whose place the observer sees now. One
/// destroyed out of sight stands for that player until they look (the client
/// remembers what it was told). Those that stand are not sent: every player
/// has the map.
#[system(stream, read(Prop, Felled, Position), single(Visibility))]
pub fn view_props(run: &Run) {
    view_seen(run);
}

/// Every wreck in line of sight.
#[system(stream, read(Wreck, Position), single(Visibility))]
pub fn view_wrecks(run: &Run) {
    view_seen(run);
}

/// The rows in the observer's line of sight, whoever's they are.
fn view_seen(run: &Run) {
    let (vision, ally) = (run.single::<Visibility>(), run.observer());
    let levels: Vec<u8> = (run.read::<Position>().iter())
        .map(|p| match sight(vision, ally, [p.x, p.y]) {
            Sight::Seen => SIGHT,
            _ => HIDDEN,
        })
        .collect();
    run.stream_view(&levels, &[]);
}

/// Every custom bone at its unit's level for the observer: own, in sight
/// (line of sight to the unit's cell), else absent. Bones of the same unit
/// are near in rows, so a unit's level is asked once per run of them.
#[system(stream, read(BoneId), get(Position, Team), single(Visibility))]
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
    match sight(run.single(), ally, [pos.x, pos.y]) {
        Sight::Seen => SIGHT,
        _ => HIDDEN,
    }
}

/// Every shot in flight: its own side's, and those in the observer's line of
/// sight where they are now (a shell comes into view and goes out of it).
/// Radar shows none. Its `Shot` stays here: it names its owner and target.
#[system(stream, read(Shot, ShotMotion, ShotLook), single(Visibility))]
pub fn view_shots(run: &Run) {
    let (ally, shots, motions) = (run.observer(), run.read::<Shot>(), run.read::<ShotMotion>());
    let vision = run.single::<Visibility>();
    let levels: Vec<u8> = (motions.iter().zip(shots))
        .map(|(m, shot)| match sight(vision, ally, [m.pos[0], m.pos[2]]) {
            _ if ally == SPECTATOR || shot.ally == ally => OWN,
            Sight::Seen => SIGHT,
            _ => HIDDEN,
        })
        .collect();
    run.stream_view(&levels, &[]);
}

/// Every beam that is on: its own side's, and those the observer has line of
/// sight to either end of, whole (so one burning in sight shows where it comes
/// from). The far end of one that meets nothing is only a point in the air: it
/// does not count. Its `Beam` stays here.
#[system(stream, read(Beam, BeamLine), single(Visibility))]
pub fn view_beams(run: &Run) {
    let (ally, beams, lines) = (run.observer(), run.read::<Beam>(), run.read::<BeamLine>());
    let vision = run.single::<Visibility>();
    let seen = |at: [f32; 3]| sight(vision, ally, [at[0], at[2]]) == Sight::Seen;
    let levels: Vec<u8> = (lines.iter().zip(beams))
        .map(|(l, b)| match ally {
            _ if ally == SPECTATOR || b.ally == ally => OWN,
            _ if seen(l.from) || (b.hit != HIT_NONE && seen(l.to)) => SIGHT,
            _ => HIDDEN,
        })
        .collect();
    run.stream_view(&levels, &[]);
}

/// How the observer has a point.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Sight {
    /// Neither line of sight nor radar: nothing reaches the client.
    None,
    /// Radar and not line of sight: a blip, a radar record.
    Radar,
    /// Line of sight: everything.
    Seen,
}

/// How observer `ally` has a point (x, nav y): line of sight to its cell,
/// else radar there (the spectator sees every one; sonar does not count).
/// Nothing is in sight before the first tick's [`Visibility`].
fn sight(vision: Option<&Visibility>, ally: u32, [x, y]: [f32; 2]) -> Sight {
    if ally == SPECTATOR {
        return Sight::Seen;
    }
    match vision.map_or(0, |v| v.at(ally, x, y)) {
        b if b & IN_LOS != 0 => Sight::Seen,
        b if b & IN_RADAR != 0 => Sight::Radar,
        _ => Sight::None,
    }
}

/// `r` as it is over water: [`FX_WATER`] when the map's covers its cell as it
/// starts (a shot's line: its far end's), and then, for what stands on the bed
/// (`from`'s ground, else the cell's), how deep that is: its height is from
/// there.
fn over_water(run: &Run, r: FxRecord) -> FxRecord {
    let cell = |v: f32| ae_sdk::math::floor(v / CELL_SIZE) as i32;
    let at = if r.flags & FX_LINE != 0 { r.local } else { r.pos };
    let (x, y) = (cell(at[0]), cell(at[2]));
    let water = start_water(x, y);
    if water <= 0 {
        return r;
    }
    let mut r = r;
    r.flags |= FX_WATER;
    if r.depth == 0.0 && r.flags & (FX_SURFACE | FX_LINE) == 0 {
        let bed = run.get_of::<Ground>(Entity(r.from));
        r.depth = bed.map_or(water as f32 / 10.0, |g| {
            (start_ground(x, y) as f32 / 10.0 - g.y).max(0.0)
        });
    }
    r
}

/// The sim's turn on the [`FX_CHANNEL`]: the effects of no lifetime sent
/// this tick whose point the observer sees join the shared buffer, those
/// it has only on radar as radar records (the first [`RADAR_FX_TICK`]),
/// and what has expired leaves it (an effect of no lifetime stays one
/// stream). A new observer empties it: [`view_fx_lasting`] adds what it
/// sees again, and the client starts those part way. A held effect
/// ([`FX_HELD`]) leaves it as it ends or goes out of sight, which stops it on
/// the client.
#[system(stream, serial, get(Fx, Ground), single(Visibility))]
pub fn view_fx(run: &Run) {
    let Some(mut turn) = channel::begin(FX_CHANNEL) else {
        return;
    };
    let ally = run.observer();
    let now = run.tick();
    let (mut header, mut records) = fx_read(&turn.shared);
    if header.observer != ally.wrapping_add(1) {
        header.observer = ally.wrapping_add(1);
        records.clear();
    }
    let vision = run.single::<Visibility>();
    let at = |p: [f32; 3]| sight(vision, ally, [p[0], p[2]]);
    // (Here and not where the lasting ones are added: with none left, that
    // system does not run.)
    let on = |r: &FxRecord| run.get_of::<Fx>(Entity(r.id)).is_some_and(|e| at(e.pos) == Sight::Seen);
    records.retain(|r| r.expires >= now && (r.flags & FX_HELD == 0 || on(r)));
    // Sends of ticks no stream took (a sim that ran ahead) are past.
    let sent: Vec<FxRecord> = turn.sent_values::<FxRecord>().filter(|r| r.expires >= now).collect();
    let mut radar = 0;
    for r in &sent {
        // A shot's line is seen from its far end too, as a beam is.
        let far = r.flags & (FX_LINE | FX_MISSED) == FX_LINE && at(r.local) == Sight::Seen;
        let full = || over_water(run, *r);
        match at(r.pos) {
            Sight::Seen => records.push(full()),
            // Seeing only the contact should not identify the shooter.
            _ if far => records.push(FxRecord { from: 0, ..full() }),
            Sight::Radar if radar < RADAR_FX_TICK => {
                radar += 1;
                records.push(full().radar());
            }
            _ => {}
        }
    }
    turn.shared = fx_write(&header, &records);
    turn.commit();
}

/// Each lasting effect ([`Fx`]) the observer sees and the shared buffer
/// does not hold yet joins it, with its start: the client starts it part
/// way when it came into sight late. One it has only on radar joins as a
/// radar record while the buffer holds fewer than [`RADAR_FX_HELD`], and
/// is replaced in place by its full record, unacknowledged, when it comes
/// into sight. A held one ([`FX_HELD`]) is only seen, never on radar. Runs after [`view_fx`] (which keeps the buffer's
/// observer).
#[system(stream, serial, read(Fx), get(Expires, Ground), single(Visibility))]
pub fn view_fx_lasting(run: &Run) {
    let (effects, ids) = (run.read::<Fx>(), run.entities());
    let (vision, ally) = (run.single::<Visibility>(), run.observer());
    let covered: Vec<(usize, Sight)> = run
        .rows()
        .map(|i| (i, sight(vision, ally, [effects[i].pos[0], effects[i].pos[2]])))
        .filter(|&(i, s)| s == Sight::Seen || (s == Sight::Radar && effects[i].flags & FX_HELD == 0))
        .collect();
    if covered.is_empty() {
        return;
    }
    let Some(mut turn) = channel::begin(FX_CHANNEL) else {
        return;
    };
    let (header, mut records) = fx_read(&turn.shared);
    let mut held = FxHeld::of(&records);
    let mut changed = false;
    for (i, sight) in covered {
        let (e, id) = (&effects[i], ids[i].0);
        if !held.wants(&records, id, sight == Sight::Seen, RADAR_FX_HELD) {
            continue;
        }
        let full = FxRecord {
            id,
            start: e.start,
            expires: run.get_of::<Expires>(ids[i]).map_or(u64::MAX, |e| e.at),
            ack: 0,
            pos: e.pos,
            scale: e.scale,
            dir: e.dir,
            depth: e.depth,
            from: e.from.0,
            to: e.to.0,
            effect: e.effect,
            seed: e.seed,
            flags: e.flags,
            local: e.local,
        };
        let full = over_water(run, full);
        changed |= held.add(&mut records, full, sight == Sight::Seen, RADAR_FX_HELD);
    }
    if changed {
        turn.shared = fx_write(&header, &records);
        turn.commit();
    }
}

/// The world's singletons that every observer may know (view class
/// `always`): the [`Match`](crate::Match), with who won.
#[system(stream)]
pub fn view_singles(run: &Run) {
    run.stream_singles();
}
