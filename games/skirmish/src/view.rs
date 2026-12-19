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

use crate::ShotLook;
use crate::{Beam, BeamLine, FX_CHANNEL, FX_LINE, FX_MISSED, FX_WATER, Fx, FxHeld, FxRecord, fx_read, fx_write};
use ae_sdk::abi::query::{COVER_LOS, COVER_RADAR};
use ae_sdk::anim::BoneId;
use ae_sdk::channel;
use ae_sdk::expire::Expires;
use ae_sdk::level::{HIDDEN, OWN, RADAR, SIGHT};
use ae_sdk::math::sqrt;
use ae_sdk::nav::{CELL_SIZE, COVER_POINTS, Position, Team, cover, start_water};
use ae_sdk::shots::{Shot, ShotMotion};
use ae_sdk::spatial::HIT_NONE;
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
    let mut others = (0..n).filter(|&i| ally != SPECTATOR && team[i].ally != ally);
    // On the stack: the workers share one heap.
    let (mut rows, mut points) = ([0usize; COVER_POINTS], [[0f32; 2]; COVER_POINTS]);
    let mut bits = [0u8; COVER_POINTS];
    loop {
        let mut count = 0;
        for i in others.by_ref().take(COVER_POINTS) {
            (rows[count], points[count]) = (i, [pos[i].x, pos[i].y]);
            count += 1;
        }
        if count == 0 {
            break;
        }
        cover(ally, &points[..count], &mut bits[..count]);
        for (k, &i) in rows[..count].iter().enumerate() {
            levels[i] = match bits[k] {
                b if b & COVER_LOS != 0 => SIGHT,
                b if b & COVER_RADAR != 0 => RADAR,
                _ => HIDDEN,
            };
        }
    }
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

/// Every shot in flight: its own side's, and those in the observer's line of
/// sight where they are now (a shell comes into view and goes out of it).
/// Radar shows none. Its `Shot` stays here: it names its owner and target.
#[system(stream, read(Shot, ShotMotion, ShotLook))]
pub fn view_shots(run: &Run) {
    let (ally, shots, motions) = (run.observer(), run.read::<Shot>(), run.read::<ShotMotion>());
    let points: Vec<[f32; 2]> = motions.iter().map(|m| [m.pos[0], m.pos[2]]).collect();
    let levels: Vec<u8> = sight(ally, &points)
        .into_iter()
        .zip(shots)
        .map(|(how, shot)| match how {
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
#[system(stream, read(Beam, BeamLine))]
pub fn view_beams(run: &Run) {
    let (ally, beams, lines) = (run.observer(), run.read::<Beam>(), run.read::<BeamLine>());
    let ends = |f: fn(&BeamLine) -> [f32; 3]| -> Vec<[f32; 2]> { lines.iter().map(|l| [f(l)[0], f(l)[2]]).collect() };
    let levels: Vec<u8> = sight(ally, &ends(|l| l.from))
        .into_iter()
        .zip(sight(ally, &ends(|l| l.to)))
        .zip(beams)
        .map(
            |((from, to), b)| match from == Sight::Seen || (to == Sight::Seen && b.hit != HIT_NONE) {
                _ if ally == SPECTATOR || b.ally == ally => OWN,
                true => SIGHT,
                false => HIDDEN,
            },
        )
        .collect();
    run.stream_view(&levels, &[]);
}

/// How the observer has an effect's point.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Sight {
    /// Neither line of sight nor radar: nothing reaches the client.
    None,
    /// Radar and not line of sight: a radar record.
    Radar,
    /// Line of sight: the full record.
    Seen,
}

/// How the observer has each point (x, nav y): line of sight to its cell,
/// else radar there (every one seen for the spectator; sonar does not
/// count).
fn sight(ally: u32, points: &[[f32; 2]]) -> Vec<Sight> {
    let mut out = vec![Sight::Seen; points.len()];
    if ally == SPECTATOR {
        return out;
    }
    let mut bits = [0u8; COVER_POINTS];
    for (batch, out) in points.chunks(COVER_POINTS).zip(out.chunks_mut(COVER_POINTS)) {
        cover(ally, batch, &mut bits[..batch.len()]);
        for (o, &b) in out.iter_mut().zip(&bits) {
            *o = match b {
                b if b & COVER_LOS != 0 => Sight::Seen,
                b if b & COVER_RADAR != 0 => Sight::Radar,
                _ => Sight::None,
            };
        }
    }
    out
}

/// [`FX_WATER`] when the map's water covers `pos`'s cell as it starts.
fn water_flag(pos: [f32; 3]) -> u32 {
    let cell = |v: f32| ae_sdk::math::floor(v / CELL_SIZE) as i32;
    if start_water(cell(pos[0]), cell(pos[2])) > 0 {
        FX_WATER
    } else {
        0
    }
}

/// The sim's turn on the [`FX_CHANNEL`]: the effects of no lifetime sent
/// this tick whose point the observer sees join the shared buffer, those
/// it has only on radar as radar records (the first [`RADAR_FX_TICK`]),
/// and what has expired leaves it (an effect of no lifetime stays one
/// stream). A new observer empties it: [`view_fx_lasting`] adds what it
/// sees again, and the client starts those part way.
#[system(stream, serial)]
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
    records.retain(|r| r.expires >= now);
    // Sends of ticks no stream took (a sim that ran ahead) are past.
    let sent: Vec<FxRecord> = turn.sent_values::<FxRecord>().filter(|r| r.expires >= now).collect();
    let points: Vec<[f32; 2]> = sent.iter().map(|r| [r.pos[0], r.pos[2]]).collect();
    // A shot's line is seen from its far end too, as a beam is.
    let lines = |r: &FxRecord| r.flags & (FX_LINE | FX_MISSED) == FX_LINE;
    let ends: Vec<[f32; 2]> = sent
        .iter()
        .filter(|r| lines(r))
        .map(|r| [r.local[0], r.local[2]])
        .collect();
    let mut ends = sight(ally, &ends).into_iter();
    let mut radar = 0;
    for (r, near) in sent.iter().zip(sight(ally, &points)) {
        let far = lines(r) && ends.next() == Some(Sight::Seen);
        let full = || FxRecord {
            flags: r.flags | water_flag(r.pos),
            ..*r
        };
        match near {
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
/// into sight. Runs after [`view_fx`] (which keeps the buffer's
/// observer).
#[system(stream, serial, read(Fx, Expires))]
pub fn view_fx_lasting(run: &Run) {
    let (effects, expires, ids) = (run.read::<Fx>(), run.read::<Expires>(), run.entities());
    let rows: Vec<usize> = run.rows().collect();
    let points: Vec<[f32; 2]> = rows.iter().map(|&i| [effects[i].pos[0], effects[i].pos[2]]).collect();
    let covered: Vec<(usize, Sight)> = rows
        .iter()
        .zip(sight(run.observer(), &points))
        .filter(|(_, s)| *s != Sight::None)
        .map(|(&i, s)| (i, s))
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
            expires: expires[i].at,
            ack: 0,
            pos: e.pos,
            scale: e.scale,
            dir: e.dir,
            depth: e.depth,
            from: e.from.0,
            to: e.to.0,
            effect: e.effect,
            seed: e.seed,
            flags: e.flags | water_flag(e.pos),
            local: e.local,
        };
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
