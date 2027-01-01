//! Who flies the aircraft: each one's pilot ([`pilots`]) takes its orders,
//! chooses whom it goes after, and asks [`crate::air`] for a direction and a
//! speed (a jet) or a velocity and a heading (a gunship). The guns go by where
//! that brings them ([`crate::air_arms`]).
//!
//! The orders are the ones the units on the ground take ([`crate::commands`]),
//! in the same queue, and mean the same; only the way there is the pilot's own:
//! * **A jet** goes round its place when it has nothing to do ([`CIRCLE`]).
//!   Another aircraft comes before anything on the ground: it turns after it,
//!   ahead of where that goes ([`pilot::CHASE`]), slows behind it, goes straight
//!   on for a while when the two have passed each other or it is slow
//!   ([`pilot::EXTEND`]), and breaks across the way of a missile
//!   ([`pilot::EVADE`]). On an order to fight or attack, with its bombs aboard,
//!   it runs straight at a target on the ground ([`pilot::BOMB`]), from far
//!   enough to be steady, and goes round while they are loaded again.
//! * **A gunship** hangs at its place. It shoots from [`STANDOFF`] of its first
//!   weapon's reach, its nose at the target, going round it and changing its
//!   mind now and then, and when it is hit ([`pilot::STRAFE`]).
//! * **A scout** is flown as a gunship is, and carries nothing to shoot with. It
//!   patrols the map from the moment it is made ([`crate::patrol`]), and goes round the
//!   enemies on the ground rather than over them ([`pilot::SHY`]), unless it is
//!   told to move somewhere.
//! * All keep over what is ahead of them ([`Pilot::floor`], measured with rays
//!   down on the ground, the water and the rocks), away from the edge of the map
//!   and from their own side's aircraft.

use crate::air::{G, axes, lift_at};
use crate::commands::{far2, ground_slot, insert, last_point, on_map, pop, push, remove};
use crate::near::Near;
use crate::{
    Airframe, Aloft, DOOMED, Inbound, Match, Pilot, Queue, SKY, START_TICKS, Seen, UnitOrder, airframe, command, data,
    entry, options, pilot, rally_point, state,
};
use ae_sdk::aim::Orientation;
use ae_sdk::anim::math::{Vec3, add, cross, dot, len, norm, scale, sub};
use ae_sdk::life::Dying;
use ae_sdk::nav::{Body, Position, Team};
use ae_sdk::spatial::{HIT_NONE, Ray, RayHit};
use ae_sdk::weapons::{Arms, Attacked, Stance, collide, domain, shot_hash};
use ae_sdk::{Entity, Run, system};

/// How far off a jet sees another aircraft to go after, metres, and how far it
/// goes for one from its place with no orders.
pub const SIGHT: f32 = 650.0;
pub const STRAYS: f32 = 1000.0;
/// How wide a jet goes round a place, metres.
pub const CIRCLE: f32 = 280.0;
/// How fast it goes round, as a share of its cruise.
const LOITERS: f32 = 0.85;
/// A jet has reached a point this near to it, metres; a gunship, this near.
pub const PASSED: f32 = 90.0;
pub const REACHED: f32 = 14.0;
/// How far from its way or its place an aircraft looks for something on the
/// ground, metres (a gunship: past its reach).
pub const PROWLS: f32 = 380.0;
pub const LEAVES: f32 = 90.0;
/// A bombing run starts at least this far from its target, metres.
pub const RUN_UP: f32 = 480.0;
/// The share of its thrust a gunship slows down with, coming to a place, and told
/// to stop (its lean takes a moment).
const BRAKES: f32 = 0.35;
const STOPS: f32 = 0.75;
/// How far from its target a gunship shoots, as a share of its first weapon's
/// reach, and how fast it goes round it, as a share of its cruise.
pub const STANDOFF: f32 = 0.68;
const ROUND: f32 = 0.5;
/// How near a scout gets to a point of its way before it goes on, metres.
pub const PASSES: f32 = 120.0;
/// How near to an enemy on the ground it goes, metres: from the first it is held
/// off, at the second it goes no nearer (over the reach of what shoots at
/// aircraft from there). For so long, seconds, before it leaves the point it was
/// on its way to for the next.
const SHIES: [f32; 2] = [420.0, 290.0];
const GIVES_UP: f32 = 9.0;
/// When a jet turns across a missile's way: this long before it is there,
/// seconds, and hard, this long.
const BREAK: f32 = 2.6;
const HARD: f32 = 0.9;
/// How near to its own side's aircraft one gets, metres: a jet, a gunship.
const APART: [f32; 2] = [55.0, 26.0];
/// How near the edge of the map a jet may head for, metres.
const MARGIN: f32 = 70.0;
/// Seconds between two looks for a target, and at the ground ahead.
const LOOKS: f32 = 0.27;
const FEELS: f32 = 0.13;
/// How far ahead that is, seconds.
const AHEAD: [f32; 4] = [0.0, 0.8, 1.7, 2.8];

/// What the head of a queue asks for, or its having none.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Goal {
    /// Its place.
    Keep,
    Go(f32, f32),
    /// There, and at whoever it meets.
    Fight(f32, f32),
    Attack(Entity),
    Area(f32, f32, f32),
    Guard(Entity, f32, f32),
    Ground(f32, f32),
}

/// Whom one is after, as they are now: the middle, or a place on the ground.
#[derive(Clone, Copy, Debug)]
struct Foe {
    at: Vec3,
    vel: Vec3,
    radius: f32,
    air: bool,
}

/// An aircraft, as its pilot has it.
struct Craft<'a> {
    f: &'a Airframe,
    a: &'a Aloft,
    at: Vec3,
    /// Its speed, and its way.
    v: f32,
    dir: Vec3,
    tick: u64,
    /// A number of its own for this second.
    luck: u64,
}

impl Craft<'_> {
    /// The direction to a place on the level, keeping `height`: easing onto it.
    fn level(&self, x: f32, z: f32, height: f32) -> Vec3 {
        let (dx, dz) = (x, z);
        let flat = ae_sdk::math::sqrt(dx * dx + dz * dz);
        let (ux, uz) = match flat > 1.0 {
            true => (dx / flat, dz / flat),
            false => (self.dir[0], self.dir[2]),
        };
        let rise = ((height - self.at[1]) / (1.6 * self.v)).clamp(-0.45, 0.45);
        norm([ux, rise, uz])
    }

    /// Round the place `at`, `r` metres off it, the way its pilot goes round.
    fn circle(&self, at: [f32; 2], r: f32, w: &Pilot, height: f32) -> Vec3 {
        // All of it on the map.
        let [x, z]: [f32; 2] = core::array::from_fn(|k| {
            let least = (r + MARGIN).min(0.5 * w.edge[k]);
            at[k].clamp(least, w.edge[k] - least)
        });
        let (dx, dz) = (self.at[0] - x, self.at[2] - z);
        let d = ae_sdk::math::sqrt(dx * dx + dz * dz).max(1.0);
        let out = [dx / d, dz / d];
        let round = [-out[1] * w.side, out[0] * w.side];
        // In to the ring from outside, out to it from inside.
        let off = ((r - d) / (0.7 * r)).clamp(-1.5, 1.0);
        self.level(
            round[0] * 4.0 + out[0] * off * 4.0,
            round[1] * 4.0 + out[1] * off * 4.0,
            height,
        )
    }
}

/// Every pilot, once a tick, after the tick's targets are known (`sort_seen`);
/// what one asks for, `fly` does in the next.
#[system(
    read(Airframe, Aloft, Team, Position, Orientation, Arms, Attacked),
    write(Pilot, Queue, Stance),
    get(Position, Body, Aloft),
    reads_events(UnitOrder, Seen, Inbound),
    single(Match),
    without(Dying)
)]
pub fn pilots(run: &Run) {
    let (frames, alofts, teams, positions, orientations, arms, attacked, ids) = (
        run.read::<Airframe>(),
        run.read::<Aloft>(),
        run.read::<Team>(),
        run.read::<Position>(),
        run.read::<Orientation>(),
        run.read::<Arms>(),
        run.read::<Attacked>(),
        run.entities(),
    );
    let (minds, queues, stances) = (run.write::<Pilot>(), run.write::<Queue>(), run.write::<Stance>());
    let (tick, near) = (run.tick(), Near::new(run.events::<Seen>()));
    let inbound = run.events::<Inbound>();
    let all = run.events::<UnitOrder>();
    let mut given: Vec<(u64, usize)> = all.iter().enumerate().map(|(k, c)| (c.entity.0, k)).collect();
    given.sort_unstable();
    let the_match = run.single::<Match>();
    feel(run);
    for i in run.rows() {
        let (f, a, w, q, e, me) = (
            &frames[i],
            &alofts[i],
            &mut minds[i],
            &mut queues[i],
            ids[i],
            teams[i].ally,
        );
        if a.height == 0.0 {
            continue;
        }
        let here = positions[i];
        let v = len(a.vel).max(1.0);
        let nose = axes(&orientations[i]).0;
        let craft = Craft {
            f,
            a,
            at: [here.x, a.height, here.y],
            v,
            dir: if v > 2.0 { scale(a.vel, 1.0 / v) } else { nose },
            tick,
            luck: shot_hash(e, tick, 0, 7),
        };
        if w.mode == pilot::NEW {
            w.mode = pilot::CRUISE;
            w.side = if craft.luck & 1 == 0 { 1.0 } else { -1.0 };
            w.home = [here.x, here.y];
            w.face = flat(nose).unwrap_or([1.0, 0.0]);
        }
        let slots = (arms[i].count as usize).min(ae_sdk::weapons::SLOTS);
        if q.state == state::NEW {
            q.state = state::IDLE;
            if slots > 0
                && tick >= START_TICKS
                && let Some((x, y)) = the_match.and_then(|m| rally_point(m, me))
            {
                push(q, entry::word(command::MOVE, 0.0), x, y, Entity(0), here);
            }
        }
        // Whom it could shoot at, with the first of its slots that picks them.
        let slot_for = |domain: u32| (0..slots).find(|&s| data::weapon(arms[i].weapon[s]).targets & domain != 0);
        let foe = |t: Entity| -> Option<Foe> {
            let p = run.get_of::<Position>(t)?;
            let s = near.find(me, t, p.x, p.y)?;
            slot_for(s.domain)?;
            Some(seen_as(run, s))
        };
        let from = given.partition_point(|c| c.0 < e.0);
        if given.get(from).is_some_and(|c| c.0 == e.0) {
            w.rests = data::ticks(crate::patrol::RESTS) as u32;
        }
        let mine = given[from..].iter().take_while(|c| c.0 == e.0).map(|c| &all[c.1]);
        // Where it stops when told to: a gunship as soon as it can, a jet flies
        // round where it was told.
        let rest = match f.kind {
            airframe::GUNSHIP => {
                let on = v / (2.0 * STOPS * f.thrust);
                Position {
                    x: here.x + a.vel[0] * on,
                    y: here.y + a.vel[2] * on,
                }
            }
            _ => here,
        };
        take_orders(run, mine, q, &mut stances[i], w, here, rest, tick, &arms[i], &|t| {
            foe(t).is_some()
        });
        let goal = head(run, q, here, &|t| foe(t).is_some());
        if q.len > 0 {
            q.state = state::HEADING;
        }
        // Whom it is after: chosen now and then, and kept while they are there.
        let looks = (e.0 + tick).is_multiple_of(data::ticks(LOOKS).max(1));
        let mut prey = match w.prey {
            Entity(0) => None,
            t => foe(t),
        };
        if prey.is_none() {
            w.prey = Entity(0);
        }
        // Whether what it drops is aboard.
        let bombs = (0..slots).find(|&s| data::weapon(arms[i].weapon[s]).drop);
        let loaded = bombs.is_some_and(|s| data::ready(&arms[i], s));
        if looks || (prey.is_none() && matches!(goal, Goal::Attack(_))) {
            let told = match goal {
                Goal::Attack(t) => Some(t),
                _ => None,
            };
            w.prey = choose(&Choice {
                near: &near,
                me,
                craft: &craft,
                goal,
                stance: stances[i].fire,
                holds: stances[i].flags & Stance::HOLD_POSITION != 0,
                home: w.home,
                held: w.prey,
                by: attacked[i].by,
                picks: (0..slots).fold(0, |m, s| m | data::weapon(arms[i].weapon[s]).targets),
                loaded,
                reach: if slots > 0 { data::reach(&arms[i], 0) } else { 0.0 },
            })
            .or(told)
            .unwrap_or(Entity(0));
            prey = foe(w.prey);
        }
        // The ground it is told to shoot at is as good as a target.
        if let (None, Goal::Ground(x, y)) = (prey, goal) {
            prey = Some(Foe {
                at: [x, w.floor, y],
                vel: [0.0; 3],
                radius: 0.0,
                air: false,
            });
        }
        let threat = inbound
            .iter()
            .filter(|m| m.target == e)
            .map(|m| (soon(&craft, m), m))
            .min_by(|a, b| a.0.total_cmp(&b.0));
        let own = friends(&near, me, e, &craft, APART[(f.kind == airframe::GUNSHIP) as usize]);
        let done = if f.kind == airframe::JET {
            jet(&craft, w, goal, prey, loaded, threat, own)
        } else {
            let hit = attacked[i].by != Entity(0) && attacked[i].at + 2 >= tick;
            let reach = if slots > 0 { data::reach(&arms[i], 0) } else { 0.0 };
            let holds = stances[i].flags & Stance::HOLD_POSITION != 0;
            // What a scout keeps away from.
            let shuns = (slots == 0 && !matches!(goal, Goal::Go(..)))
                .then(|| near.nearest_enemy(me, here.x, here.y, SHIES[0], |s| s.domain == domain::AIR))
                .flatten()
                .map(|(_, s)| [s.x, s.y]);
            gunship(&craft, w, goal, prey, reach, holds, hit, threat, shuns, own)
        };
        if done && q.len > 0 {
            let (word, x, y) = (q.kind[0], q.x[0], q.y[0]);
            pop(q, here);
            w.home = [x, y];
            if entry::kind(word) == command::PATROL && q.len > 0 {
                push(q, word, x, y, Entity(0), here);
            }
            q.state = if q.len > 0 { state::HEADING } else { state::IDLE };
        }
        // Shooting at a place on the ground is over in a while, if more follows.
        if matches!(goal, Goal::Ground(..)) && q.len > 1 {
            if q.target == Entity(0) && prey.is_some_and(|p| within(&craft, p.at, slots, &arms[i])) {
                (q.target, q.since) = (e, tick);
            }
            if q.target == e && tick >= q.since + data::ticks(crate::commands::BARRAGE) {
                pop(q, here);
            }
        }
    }
}

/// Whether a place on the ground is within its first weapon's reach.
fn within(c: &Craft, at: Vec3, slots: usize, arms: &Arms) -> bool {
    let r = if slots > 0 { data::reach(arms, 0) } else { 0.0 };
    far2((c.at[0], c.at[2]), (at[0], at[2])) <= r * r
}

/// `d` on the level, one long.
fn flat(d: Vec3) -> Option<[f32; 2]> {
    let l = ae_sdk::math::sqrt(d[0] * d[0] + d[2] * d[2]);
    (l > 1e-3).then(|| [d[0] / l, d[2] / l])
}

/// What `s` is to a pilot.
fn seen_as(run: &Run, s: &Seen) -> Foe {
    let air = s.domain == domain::AIR;
    let vel = match run.get_of::<Aloft>(s.entity) {
        Some(a) => a.vel,
        None => run.get_of::<Body>(s.entity).map_or([0.0; 3], |b| [b.vx, 0.0, b.vy]),
    };
    Foe {
        at: [s.x, if air { s.up } else { s.up + s.radius }, s.y],
        vel,
        radius: s.radius,
        air,
    }
}

/// How soon missile `m` is at `c`, seconds.
fn soon(c: &Craft, m: &Inbound) -> f32 {
    let to = sub(c.at, m.pos);
    let d = len(to).max(0.1);
    let closing = dot(sub(m.vel, c.a.vel), to) / d;
    if closing > 1.0 { d / closing } else { 60.0 }
}

/// The way off its own side's aircraft nearer than `r`, the nearer the longer
/// (at most a few long).
fn friends(near: &Near, me: u32, e: Entity, c: &Craft, r: f32) -> Vec3 {
    let mut push = [0.0; 3];
    near.allies(me, c.at[0], c.at[2], r, |s| {
        if s.entity == e || s.domain != domain::AIR {
            return;
        }
        let d = sub(c.at, [s.x, s.up, s.y]);
        let l = len(d);
        if l >= r {
            return;
        }
        // Two in one place part by their numbers.
        let away = match l > 0.5 {
            true => scale(d, 1.0 / l),
            false if e.0 < s.entity.0 => [1.0, 0.0, 0.0],
            false => [-1.0, 0.0, 0.0],
        };
        push = add(push, scale(away, 1.0 - l / r));
    });
    push
}

/// The tick's orders for one aircraft into its queue, as `orders` puts a
/// unit's.
#[allow(clippy::too_many_arguments)]
fn take_orders<'a>(
    run: &Run,
    given: impl Iterator<Item = &'a UnitOrder>,
    q: &mut Queue,
    stance: &mut Stance,
    w: &mut Pilot,
    here: Position,
    rest: Position,
    tick: u64,
    arms: &Arms,
    fits: &dyn Fn(Entity) -> bool,
) {
    let mut front = 0usize;
    for c in given {
        if !on_map(c.x, c.y) || !c.radius.is_finite() {
            continue;
        }
        let unit = match c.kind {
            command::STOP => {
                (q.len, q.state, q.target, q.since) = (0, state::IDLE, Entity(0), tick);
                (w.home, w.prey, front) = ([rest.x, rest.y], Entity(0), 0);
                continue;
            }
            command::STANCE => {
                let fire = c.options & 0xFF;
                if fire <= Stance::HOLD {
                    *stance = Stance {
                        fire,
                        flags: c.options >> 8,
                    };
                    w.prey = Entity(0);
                }
                continue;
            }
            command::ATTACK if fits(c.target) => c.target,
            command::GUARD if c.target != c.entity && run.get_of::<Position>(c.target).is_some() => c.target,
            command::GROUND if ground_slot(arms, c.x, c.y).is_none() => continue,
            command::MOVE | command::FIGHT | command::AREA | command::PATROL | command::GROUND => Entity(0),
            _ => continue,
        };
        let word = entry::word(c.kind, c.radius);
        let append = c.options & options::APPEND != 0;
        if append && c.options & options::TOGGLE != 0 {
            let near = crate::commands::CANCEL * crate::commands::CANCEL;
            let same = (0..q.len as usize).find(|&k| {
                entry::kind(q.kind[k]) == c.kind
                    && match unit {
                        Entity(0) => far2((q.x[k], q.y[k]), (c.x, c.y)) <= near,
                        _ => q.units[k] == unit,
                    }
            });
            if let Some(k) = same {
                remove(q, k, here);
                continue;
            }
        }
        if c.options & options::FRONT != 0 {
            insert(q, front, word, c.x, c.y, unit, here);
            front += 1;
            continue;
        }
        if !append {
            (q.len, q.state, q.target) = (0, state::IDLE, Entity(0));
            w.prey = Entity(0);
        }
        let last = q.len.checked_sub(1).map(|k| entry::kind(q.kind[k as usize]));
        if c.kind == command::PATROL && last != Some(command::PATROL) {
            let (x, y) = last_point(q, here);
            push(q, entry::word(command::PATROL, 0.0), x, y, Entity(0), here);
        }
        push(q, word, c.x, c.y, unit, here);
    }
}

/// What the queue's head asks for; those whose unit is gone, or not for its
/// weapons, are done with.
fn head(run: &Run, q: &mut Queue, here: Position, fits: &dyn Fn(Entity) -> bool) -> Goal {
    while q.len > 0 {
        let (x, y) = (q.x[0], q.y[0]);
        match entry::kind(q.kind[0]) {
            command::ATTACK if fits(q.units[0]) => return Goal::Attack(q.units[0]),
            command::GUARD => {
                if let Some(p) = run.get_of::<Position>(q.units[0]) {
                    return Goal::Guard(q.units[0], p.x, p.y);
                }
            }
            command::ATTACK => {}
            command::FIGHT | command::PATROL => return Goal::Fight(x, y),
            command::AREA => return Goal::Area(x, y, entry::radius(q.kind[0])),
            command::GROUND => return Goal::Ground(x, y),
            _ => return Goal::Go(x, y),
        }
        pop(q, here);
    }
    Goal::Keep
}

/// What a pilot chooses their target by.
struct Choice<'a> {
    near: &'a Near<'a>,
    me: u32,
    craft: &'a Craft<'a>,
    goal: Goal,
    stance: u32,
    holds: bool,
    home: [f32; 2],
    held: Entity,
    /// Who hit it last.
    by: Entity,
    /// What its weapons pick, together.
    picks: u32,
    loaded: bool,
    /// Its first weapon's reach.
    reach: f32,
}

/// Whom a pilot goes after, but for the one they are told to.
fn choose(c: &Choice) -> Option<Entity> {
    let at = c.craft.at;
    let jet = c.craft.f.kind == airframe::JET;
    // Under an order to attack, a jet still turns on what is behind it.
    let told = matches!(c.goal, Goal::Attack(_));
    if c.stance == Stance::HOLD {
        return None;
    }
    let fits = |s: &Seen| s.domain & c.picks != 0 && (c.stance == Stance::AT_WILL || s.entity == c.by);
    if jet {
        let sight = match c.goal {
            // On its way it only defends itself.
            Goal::Go(..) | Goal::Attack(_) => 260.0,
            _ => SIGHT,
        };
        let (x, y, reach) = match c.goal {
            Goal::Keep => (c.home[0], c.home[1], STRAYS),
            Goal::Guard(_, x, y) => (x, y, STRAYS),
            Goal::Area(x, y, r) => (x, y, r + 200.0),
            _ => (at[0], at[2], f32::INFINITY),
        };
        let skip = |s: &Seen| {
            !fits(s)
                || s.domain != domain::AIR
                || far2((s.x, s.y), (x, y)) > reach * reach
                // One it is on its way past, unless that is behind it.
                || sight < SIGHT && dot(c.craft.dir, sub([s.x, s.up, s.y], at)) > 0.0 && s.entity != c.by
        };
        let doomed = |s: &Seen| s.due >= DOOMED && s.entity != c.held;
        // The one it has, unless another is much nearer.
        let found = c.near.nearest_spared(c.me, at[0], at[2], sight, skip, doomed);
        if let Some(s) = found {
            let held = (c.held != Entity(0)).then(|| c.near.any(c.me, c.held)).flatten();
            let d2 = |s: &Seen| far2((s.x, s.y), (at[0], at[2]));
            return match held {
                Some(h) if h.domain == domain::AIR && !skip(h) && d2(h) < 4.0 * d2(&s) => Some(h.entity),
                _ => Some(s.entity),
            };
        }
        if told || !c.loaded {
            return None;
        }
    } else if told {
        return None;
    }
    // On the ground.
    let (x, y, r) = match c.goal {
        Goal::Go(..) | Goal::Ground(..) | Goal::Attack(_) => return None,
        Goal::Area(x, y, r) => (x, y, r),
        Goal::Keep | Goal::Guard(..) if jet => return None,
        Goal::Keep if c.holds => (at[0], at[2], c.reach),
        Goal::Keep => (c.home[0], c.home[1], c.reach + LEAVES),
        Goal::Guard(_, x, y) => (x, y, c.reach + LEAVES),
        Goal::Fight(..) if jet => (at[0] + c.craft.dir[0] * PROWLS, at[2] + c.craft.dir[2] * PROWLS, PROWLS),
        Goal::Fight(..) if c.holds => (at[0], at[2], c.reach),
        Goal::Fight(..) => (at[0], at[2], c.reach + LEAVES),
    };
    let skip = |s: &Seen| !fits(s) || s.domain == domain::AIR && jet || far2((s.x, s.y), (x, y)) > r * r;
    if let Some(h) = (c.held != Entity(0)).then(|| c.near.any(c.me, c.held)).flatten()
        && !skip(h)
        && h.due < 1.0
    {
        return Some(h.entity);
    }
    // (The nearest to it, of those in the circle.)
    let wide = r + ae_sdk::math::sqrt(far2((x, y), (at[0], at[2])));
    let doomed = |s: &Seen| s.due >= DOOMED;
    let found = c.near.nearest_spared(c.me, at[0], at[2], wide, skip, doomed);
    found.map(|s| s.entity)
}

/// The ground, the water and the rocks ahead of each aircraft whose turn it is:
/// [`Pilot::floor`], the highest of them; and once, how far the map goes.
fn feel(run: &Run) {
    let (alofts, positions, minds, ids) = (
        run.read::<Aloft>(),
        run.read::<Position>(),
        run.write::<Pilot>(),
        run.entities(),
    );
    let every = data::ticks(FEELS).max(1);
    let down = |x: f32, y: f32| Ray {
        from: [x, SKY, y],
        to: [x, -SKY, y],
        flags: collide::GROUND | collide::WATER | collide::NEUTRAL,
        ..Ray::default()
    };
    let (mut of, mut rays) = (Vec::new(), Vec::new());
    for i in run.rows() {
        let (p, a, w) = (&positions[i], &alofts[i], &mut minds[i]);
        if w.edge == [0.0; 2] {
            // The map starts at 0: where it ends, by halves.
            let on = |x: f32, y: f32| {
                let mut hit = [RayHit::default()];
                ae_sdk::spatial::rays(&[down(x, y)], &mut hit);
                hit[0].kind != HIT_NONE
            };
            let find = |from: f32, on: &dyn Fn(f32) -> bool| {
                let (mut inside, mut step) = (from, 16384.0);
                while step >= 1.0 {
                    if on(inside + step) {
                        inside += step;
                    }
                    step *= 0.5;
                }
                inside
            };
            w.edge = [find(p.x, &|x| on(x, p.y)), find(p.y, &|y| on(p.x, y))];
            w.floor = a.ground;
        } else if !(ids[i].0 + run.tick()).is_multiple_of(every) {
            w.floor = w.floor.max(a.ground);
            continue;
        }
        of.push(i);
        for t in AHEAD {
            let at = |c: f32, v: f32, edge: f32| (c + v * t).clamp(1.0, (edge - 1.0).max(1.0));
            rays.push(down(at(p.x, a.vel[0], w.edge[0]), at(p.y, a.vel[2], w.edge[1])));
        }
    }
    if rays.is_empty() {
        return;
    }
    let mut hits = vec![RayHit::default(); rays.len()];
    ae_sdk::spatial::rays(&rays, &mut hits);
    for (&i, met) in of.iter().zip(hits.as_chunks::<{ AHEAD.len() }>().0) {
        let top = met.iter().filter(|h| h.kind != HIT_NONE).map(|h| h.point[1]);
        minds[i].floor = top.fold(alofts[i].ground, f32::max);
    }
}

/// A jet's pilot: what they ask for, and whether they are done with the queue's
/// head.
fn jet(
    c: &Craft,
    w: &mut Pilot,
    goal: Goal,
    prey: Option<Foe>,
    loaded: bool,
    threat: Option<(f32, &Inbound)>,
    own: Vec3,
) -> bool {
    let (f, tick) = (c.f, c.tick);
    let height = w.floor + f.altitude;
    let begin = |w: &mut Pilot, mode: u32, seconds: f32| {
        if w.mode != mode {
            (w.mode, w.since) = (mode, tick);
        }
        w.until = tick + data::ticks(seconds);
    };
    let mut done = false;
    let ahead = c.level(c.dir[0] * 9.0, c.dir[2] * 9.0, height);
    let extends = w.mode == pilot::EXTEND && tick < w.until;
    let (mut want, mut speed) = (ahead, f.cruise);
    if let Some((t, m)) = threat.filter(|m| m.0 < BREAK) {
        // Across its way; and, as it comes, hard over to where it must turn most.
        if w.mode != pilot::EVADE {
            w.side = if c.luck & 1 == 0 { 1.0 } else { -1.0 };
        }
        begin(w, pilot::EVADE, 0.3);
        let along = norm(m.vel);
        let side = sub(c.dir, scale(along, dot(c.dir, along)));
        let side = match dot(side, side) > 0.02 {
            true => norm(side),
            false => norm(cross(
                along,
                if along[1].abs() < 0.9 {
                    [0.0, 1.0, 0.0]
                } else {
                    [1.0, 0.0, 0.0]
                },
            )),
        };
        want = match t < HARD {
            true => norm(add(scale(side, 0.3), scale(cross(along, side), w.side))),
            false => side,
        };
        speed = f.top;
    } else if extends {
        speed = f.top;
    } else if let Some(p) = prey.filter(|p| p.air) {
        (want, speed) = chase(c, w, &p, height, &begin);
    } else if let Some(p) = prey.filter(|_| loaded) {
        want = bomb(c, w, &p, height, &begin);
        if w.mode == pilot::EXTEND {
            speed = f.top;
        }
    } else {
        begin(w, pilot::CRUISE, 0.0);
        if !matches!(goal, Goal::Go(..) | Goal::Fight(..)) {
            speed = LOITERS * f.cruise;
        }
        let round = |x: f32, y: f32| c.circle([x, y], CIRCLE, w, height);
        want = match goal {
            Goal::Go(x, y) | Goal::Fight(x, y) => {
                // As near as it gets, in a corner of the map.
                let r = MARGIN + 0.6 * c.v * c.v / lift_at(f, c.v);
                let to = |v: f32, edge: f32| v.clamp(r.min(0.5 * edge), (edge - r).max(0.5 * edge));
                let (x, y) = (to(x, w.edge[0]), to(y, w.edge[1]));
                done = far2((c.at[0], c.at[2]), (x, y)) <= PASSED * PASSED;
                c.level(x - c.at[0], y - c.at[2], height)
            }
            Goal::Keep => round(w.home[0], w.home[1]),
            Goal::Guard(_, x, y) | Goal::Ground(x, y) => round(x, y),
            Goal::Area(x, y, _) => {
                // There, with nobody left for it.
                done = loaded && far2((c.at[0], c.at[2]), (x, y)) <= 4.0 * CIRCLE * CIRCLE;
                round(x, y)
            }
            Goal::Attack(_) => prey.map_or(want, |p| c.circle([p.at[0], p.at[2]], 1.5 * CIRCLE, w, height)),
        };
    }
    want = match w.mode {
        // On one line to one target they part ahead and behind, and a little up
        // and down.
        pilot::BOMB => {
            let along = dot(own, c.dir) + 0.3 * len(own) * w.side;
            speed *= 1.0 + (0.6 * along).clamp(-0.2, 0.2);
            norm(add(want, [0.1 * own[0], 0.2 * len(own) * w.side, 0.1 * own[2]]))
        }
        _ => norm(add(want, scale(own, 0.9))),
    };
    // Not into the ground: it pulls up in time for how fast it goes down.
    let turns = c.v * c.v / (lift_at(f, c.v) - G).max(4.0);
    let sinks = (-c.dir[1]).max(0.0);
    let room = c.at[1] - w.floor - 16.0;
    // What the pull-out takes: its circle's share, and the time to roll.
    let needs = turns * (0.5 * sinks * sinks + 0.1 * sinks) + sinks * c.v * 0.7;
    if room < needs || room < 0.0 {
        want = norm([want[0], (0.35 + 0.02 * (needs - room)).min(1.2), want[2]]);
    } else if room < 25.0 {
        want = norm([want[0], want[1].max(-0.02 * room), want[2]]);
    }
    // Nor out of sight.
    if c.at[1] > w.floor + 4.0 * f.altitude {
        want = norm([want[0], want[1].min(-0.1), want[2]]);
    }
    // Nor off the map.
    let most = lift_at(f, c.v).max(1.2 * G);
    let round = c.v * c.v / ae_sdk::math::sqrt(most * most - G * G);
    // (Bombs may take it nearer.)
    let margin = if w.mode == pilot::BOMB { 0.3 * MARGIN } else { MARGIN };
    want = keeps_on(c, w.edge, margin, 1.15 * round + 0.3 * c.v, want);
    (w.want, w.speed) = (want, speed);
    done
}

/// `want`, or the turn nearest to it that keeps the jet at least `margin` from
/// the map's edge: after it there is room for a whole circle, `r` metres wide,
/// to one side.
fn keeps_on(c: &Craft, edge: [f32; 2], margin: f32, r: f32, want: Vec3) -> Vec3 {
    let (at, ahead) = ([c.at[0], c.at[2]], 0.3 * c.v);
    let near = 3.0 * r + ahead + margin;
    if (0..2).all(|k| at[k] > near && at[k] < edge[k] - near) {
        return want;
    }
    let (Some(dir), Some(to)) = (flat(c.dir), flat(want)) else {
        return want;
    };
    // How far off the map's inside, at most, a turn by `angle` (to its right:
    // more than 0) brings it, metres.
    let out = |p: [f32; 2], r: f32| {
        let off = |k: usize| (margin + r - p[k]).max(p[k] + r - (edge[k] - margin));
        off(0).max(off(1)).max(0.0)
    };
    let off = |angle: f32| {
        let side = [-dir[1] * angle.signum(), dir[0] * angle.signum()];
        let mut worst = 0.0f32;
        const STEPS: u32 = 4;
        for i in 1..=STEPS {
            let a = angle.abs() * i as f32 / STEPS as f32;
            let (sin, cos) = (ae_sdk::math::sin(a), ae_sdk::math::cos(a));
            let p: [f32; 2] = core::array::from_fn(|k| at[k] + r * (dir[k] * sin + side[k] * (1.0 - cos)));
            worst = worst.max(out(p, 0.0));
            if i == STEPS {
                let d: [f32; 2] = core::array::from_fn(|k| dir[k] * cos + side[k] * sin);
                let round = |s: f32| {
                    let on = [p[0] + ahead * d[0], p[1] + ahead * d[1]];
                    out([on[0] - s * r * d[1], on[1] + s * r * d[0]], r)
                };
                worst = worst.max(round(1.0).min(round(-1.0)));
            }
        }
        worst
    };
    let asked = ae_sdk::math::atan2(dir[0] * to[1] - dir[1] * to[0], dir[0] * to[0] + dir[1] * to[1]);
    if off(asked) <= 0.0 {
        return want;
    }
    // Every 20 degrees, both ways round: the least off the map, then the
    // nearest to what it wants.
    const STEP: f32 = core::f32::consts::PI / 9.0;
    let (mut best, mut least) = (asked, f32::INFINITY);
    for k in -11i32..=11 {
        let angle = k as f32 * STEP;
        let apart = ae_sdk::anim::math::wrap_pi(angle - asked).abs();
        let cost = off(angle) + apart + 0.2 * angle.abs();
        if cost < least {
            (best, least) = (angle, cost);
        }
    }
    // (By no more than so far at once: it is to turn that way round.)
    let a = best.clamp(-2.2, 2.2);
    let (sin, cos) = (ae_sdk::math::sin(a), ae_sdk::math::cos(a));
    let rise = want[1].clamp(-0.4, 0.5);
    norm([dir[0] * cos - dir[1] * sin, rise, dir[1] * cos + dir[0] * sin])
}

/// After another aircraft: ahead of where it goes, no faster than it once near,
/// and off again when the two have passed.
fn chase(c: &Craft, w: &mut Pilot, p: &Foe, height: f32, begin: &dyn Fn(&mut Pilot, u32, f32)) -> (Vec3, f32) {
    let f = c.f;
    let to = sub(p.at, c.at);
    let d = len(to).max(1.0);
    let (line, theirs) = (scale(to, 1.0 / d), len(p.vel));
    let ahead = dot(c.dir, line);
    // How much it looks at us.
    let at_us = if theirs > 5.0 { -dot(p.vel, line) / theirs } else { 0.0 };
    let passed = ahead < -0.15 && d < 130.0 && at_us < 0.8;
    let slow = ahead < 0.3 && c.v < 1.45 * f.stall;
    if passed || slow {
        // Straight on, a little down if there is room: speed for the turn.
        begin(w, pilot::EXTEND, if slow { 1.6 } else { 1.1 });
        return (
            c.level(c.dir[0] * 9.0, c.dir[2] * 9.0, height.min(c.at[1] - 10.0)),
            f.top,
        );
    }
    begin(w, pilot::CHASE, 0.0);
    // Where it will be when a shot is there, or, further off, when we are.
    let t = (d / c.v.max(60.0)).min(2.0) * if d < 170.0 { 0.35 } else { 0.8 };
    let mut aim = add(to, scale(p.vel, t));
    if d < 45.0 && ahead > 0.0 {
        // Over it, not through it.
        aim[1] += 25.0;
    }
    let speed = match d < 170.0 && ahead > 0.5 && at_us < 0.0 {
        true => (theirs + 0.45 * (d - 75.0)).clamp(1.5 * f.stall, f.top),
        false => f.top,
    };
    (norm(aim), speed)
}

/// At something on the ground, to drop on it: straight and level, from far
/// enough to be steady; once over it, off again.
fn bomb(c: &Craft, w: &mut Pilot, p: &Foe, height: f32, begin: &dyn Fn(&mut Pilot, u32, f32)) -> Vec3 {
    let (dx, dz) = (p.at[0] - c.at[0], p.at[2] - c.at[2]);
    let d = ae_sdk::math::sqrt(dx * dx + dz * dz).max(1.0);
    let along = flat(c.dir).map_or(0.0, |h| (h[0] * dx + h[1] * dz) / d);
    if w.mode == pilot::BOMB && (d < 60.0 || along < 0.0 && d < 0.5 * RUN_UP) {
        begin(w, pilot::EXTEND, 3.0);
        return c.level(c.dir[0] * 9.0, c.dir[2] * 9.0, height);
    }
    // It has turned in with what is left of the way, or is far enough off to.
    let runs = d > RUN_UP || along > 0.96 && d > 0.8 * RUN_UP;
    if w.mode == pilot::BOMB || runs {
        begin(w, pilot::BOMB, 0.0);
        // Where they will be when it is there.
        let t = d / c.v;
        return c.level(dx + p.vel[0] * t, dz + p.vel[2] * t, height);
    }
    begin(w, pilot::CRUISE, 0.0);
    // Away first, bearing off the way it is going anyway.
    let out = [c.dir[0] - 1.2 * dx / d, c.dir[2] - 1.2 * dz / d];
    c.level(out[0] * 9.0, out[1] * 9.0, height)
}

/// A gunship's pilot: what they ask for, and whether they are done with the
/// queue's head.
#[allow(clippy::too_many_arguments)]
fn gunship(
    c: &Craft,
    w: &mut Pilot,
    goal: Goal,
    prey: Option<Foe>,
    reach: f32,
    holds: bool,
    hit: bool,
    threat: Option<(f32, &Inbound)>,
    shuns: Option<[f32; 2]>,
    own: Vec3,
) -> bool {
    let (f, tick) = (c.f, c.tick);
    let mut height = w.floor + f.altitude;
    let mut done = false;
    let mut go = [0.0f32; 2];
    // Toward `(x, y)`, so as to stop there.
    let toward = |x: f32, y: f32| {
        let (dx, dy) = (x - c.at[0], y - c.at[2]);
        let d = ae_sdk::math::sqrt(dx * dx + dy * dy);
        let v = f
            .cruise
            .min(ae_sdk::math::sqrt(2.0 * BRAKES * f.thrust * d))
            .min(0.4 * d);
        (d, if d > 0.1 { [dx / d * v, dy / d * v] } else { [0.0; 2] })
    };
    if let Some(p) = prey {
        if w.mode != pilot::STRAFE || tick >= w.until || hit && tick >= w.since + data::ticks(1.2) {
            // The other way round, or on, for some seconds.
            if w.mode == pilot::STRAFE && (hit || c.luck & 3 != 0) {
                w.side = -w.side;
            }
            (w.mode, w.since) = (pilot::STRAFE, tick);
            w.until = tick + data::ticks(3.0 + (c.luck >> 8 & 0xFF) as f32 / 64.0);
        }
        // Each leg at a height of its own.
        height += (shot_hash(Entity(w.since), w.until, 0, 1) & 15) as f32 - 6.0;
        let (dx, dy) = (c.at[0] - p.at[0], c.at[2] - p.at[2]);
        let d = ae_sdk::math::sqrt(dx * dx + dy * dy).max(1.0);
        let out = [dx / d, dy / d];
        let stand = STANDOFF * reach + p.radius;
        if d < 2.0 * reach {
            w.face = [-out[0], -out[1]];
        } else {
            w.face = flat(sub(p.at, c.at)).unwrap_or(w.face);
        }
        let in_out = ((stand - d) * 0.6).clamp(-f.cruise, 0.7 * f.cruise);
        let near = 1.0 - ((d - stand).abs() / 60.0).min(1.0);
        let round = w.side * ROUND * f.cruise * near;
        go = [
            out[0] * in_out - out[1] * round + 0.6 * p.vel[0],
            out[1] * in_out + out[0] * round + 0.6 * p.vel[2],
        ];
        if holds {
            go = toward(w.home[0], w.home[1]).1;
        }
    } else {
        let mode = if shuns.is_some() { pilot::SHY } else { pilot::CRUISE };
        if w.mode != mode {
            (w.mode, w.since) = (mode, tick);
        }
        let to = match goal {
            Goal::Go(x, y) | Goal::Fight(x, y) | Goal::Ground(x, y) => Some((x, y)),
            Goal::Area(x, y, _) => Some((x, y)),
            Goal::Guard(_, x, y) => {
                // Beside it.
                let d2 = far2((x, y), (c.at[0], c.at[2]));
                (d2 > 40.0 * 40.0).then_some((x, y))
            }
            Goal::Keep => Some((w.home[0], w.home[1])),
            Goal::Attack(_) => None,
        };
        if let Some((x, y)) = to {
            let (d, v) = toward(x, y);
            go = v;
            done = goal != Goal::Keep && d <= REACHED || matches!(goal, Goal::Area(..)) && d <= 0.5 * reach;
            if d > 25.0 {
                w.face = [(x - c.at[0]) / d, (y - c.at[2]) / d];
            }
            // A scout only passes by.
            done |= reach == 0.0 && matches!(goal, Goal::Fight(..)) && d <= PASSES;
        }
        if let Some([x, y]) = shuns {
            let (dx, dy) = (c.at[0] - x, c.at[2] - y);
            let d = ae_sdk::math::sqrt(dx * dx + dy * dy).max(1.0);
            let out = [dx / d, dy / d];
            let close = ((SHIES[0] - d) / (SHIES[0] - SHIES[1])).clamp(0.0, 1.5);
            // Not nearer: round it, the way its pilot goes round, and off it.
            let nears = (-(go[0] * out[0] + go[1] * out[1])).max(0.0) * close.min(1.0);
            let away = nears + (close - 0.5).max(0.0) * f.cruise;
            let round = nears * w.side;
            go = [
                go[0] + out[0] * away - out[1] * round,
                go[1] + out[1] * away + out[0] * round,
            ];
            w.face = flat([go[0], 0.0, go[1]]).unwrap_or(w.face);
            if matches!(goal, Goal::Fight(..)) && tick >= w.since + data::ticks(GIVES_UP) {
                // It is not to be had: the next point, the other way round.
                (done, w.since, w.side) = (true, tick, -w.side);
            }
        }
    }
    if let Some((_, m)) = threat.filter(|m| m.0 < 1.8) {
        // Off its line, and down.
        let along = flat(m.vel).unwrap_or([1.0, 0.0]);
        let across = [-along[1] * w.side, along[0] * w.side];
        go = [across[0] * f.top, across[1] * f.top];
        height -= 0.35 * f.altitude;
    }
    go = [go[0] + own[0] * f.cruise, go[1] + own[2] * f.cruise];
    let most = ae_sdk::math::sqrt(go[0] * go[0] + go[1] * go[1]);
    if most > f.top {
        go = go.map(|g| g * f.top / most);
    }
    // Over what is ahead before it is there.
    let low = c.at[1] - w.floor;
    if low < 10.0 {
        go = go.map(|g| g * (0.15 + 0.085 * low.max(0.0)));
    }
    for ((g, at), edge) in go.iter_mut().zip([c.at[0], c.at[2]]).zip(w.edge) {
        if at < 30.0 {
            *g = g.max(4.0);
        } else if at > edge - 30.0 {
            *g = g.min(-4.0);
        }
    }
    let climb = ((height - c.at[1]) * 0.8).clamp(-f.climb, f.climb);
    (w.want, w.speed) = ([go[0], climb, go[1]], most);
    done
}
