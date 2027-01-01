//! Players' orders into each unit's queue, and the queue's head into nav
//! orders (`docs/COMMANDS.md`).
//!
//! * [`issue`]: each [`Order`] of the tick with its parts ([`OrderUnits`],
//!   [`OrderPath`]) into one [`UnitOrder`] per unit: the order's own, or on
//!   a drawn line ([`options::LINE`]) the unit's place along it
//!   ([`formation`]), or for a single unit the line as waypoints.
//! * [`orders`]: those into the queues ([`Queue`]: replace, append, insert at
//!   the front, toggle), then each unit's head into nav orders, as each kind
//!   says ([`command`]).

use crate::near::Near;
use crate::{
    ACQUIRE, HOLD_WITHIN, HOME_AFTER, Match, Order, OrderPath, OrderUnits, Queue, START_TICKS, Seek, Seen, UnitOrder,
    command, data, entry, formation, options, rally_from, seek, state,
};
use crate::{MAX_ORDER_UNITS, ORDER_UNITS, PART, QUEUE};
use ae_sdk::life::Dying;
use ae_sdk::nav::{Body, CELL_SIZE, MoveOrder, NavMode, Position, Team, mode, start_water};
use ae_sdk::weapons::{Arms, Attacked, Engage, Stance, blocked, domain, target};
use ae_sdk::{Entity, Run, emit, emit_all, system};

/// No map reaches this far (metres): a command for a place beyond it, or
/// for a NaN, is refused. Nav's arithmetic would stop the sim on one.
const FAR: f32 = 1e6;
/// A waypoint with another behind it is reached this close (metres), or
/// within two of the unit's radii if more: units cut the corner instead
/// of stopping at it.
pub const CUT: f32 = 6.0;
/// A second Shift-click this close to a queued point (metres) removes it
/// ([`options::TOGGLE`]).
pub const CANCEL: f32 = 4.0;
/// A fight chases an enemy no further than this beyond its search reach
/// (`Engage::b`) from its way (metres).
pub const FIGHT_STRAY: f32 = 40.0;
/// After an engagement a fighting unit more than this far off its way
/// (metres) goes back to it first, to the point [`REJOIN_AHEAD`] on from
/// the nearest; within [`REJOINED`] of that it goes on.
pub const REJOIN: f32 = 24.0;
pub const REJOIN_AHEAD: f32 = 16.0;
pub const REJOINED: f32 = 8.0;
/// A guard stands within this of the unit it guards (metres; or three of
/// its radii if more), and goes after what hit it in the last
/// [`GUARD_RECENT`] seconds within its reach plus [`FIGHT_STRAY`] of it.
pub const GUARD_NEAR: f32 = 16.0;
pub const GUARD_RECENT: f32 = 2.0;
/// A single unit's drawn line becomes waypoints at least this far apart
/// (metres).
pub const ROUTE_STEP: f32 = 24.0;
/// How long a unit in range shoots at the ground it is told to
/// ([`command::GROUND`]) with another command behind it, seconds.
pub const BARRAGE: f32 = 5.0;
/// A unit that kites (`Engage::KITE`) backs off from an enemy it outranges
/// that is nearer than the enemy's reach and this, metres, by at most
/// [`KITE_STEP`] at a time and [`KITE_LEASH`] from where it stopped to
/// shoot. A step back that takes longer than [`KITE_FOR`] seconds leads
/// nowhere: it stands for [`KITE_REST`].
pub const KITE_CLEAR: f32 = 8.0;
pub const KITE_STEP: f32 = 48.0;
pub const KITE_LEASH: f32 = 80.0;
pub const KITE_FOR: f32 = 5.0;
pub const KITE_REST: f32 = 4.0;

/// Nav order groups of one tick: orders to the same point share a group
/// (one flow field), whichever row range gives them (`orders` runs once a
/// range, so the id is the point's, not a count kept by the call): a hash
/// of the tick and the point's bits, in 62 bits (a stop's point is NaN, so
/// never a move's).
struct Groups {
    tick: u64,
}

impl Groups {
    fn of(&mut self, x: f32, y: f32) -> u64 {
        let mix = |mut h: u64| {
            h ^= h >> 33;
            h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
            h ^= h >> 33;
            h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
            h ^ (h >> 33)
        };
        let h = mix(mix(self.tick) ^ ((x.to_bits() as u64) << 32 | y.to_bits() as u64));
        1u64 << 62 | h >> 2
    }

    /// The units of `ally` each sent to a place of its own share one (their
    /// point is a NaN and the allyteam, as neither a move's nor a stop's).
    fn of_places(&mut self, ally: u32) -> u64 {
        self.of(f32::NAN, f32::from_bits(1 + ally))
    }
}

pub(crate) fn on_map(x: f32, y: f32) -> bool {
    x.abs() <= FAR && y.abs() <= FAR
}

/// The enemy a unit's queue has it attack now: its head's
/// ([`command::ATTACK`]), or the one an area or a guard took.
pub fn told(q: &Queue) -> Option<Entity> {
    if q.len == 0 {
        return None;
    }
    match entry::kind(q.kind[0]) {
        command::ATTACK => Some(q.units[0]),
        command::AREA | command::GUARD
            if matches!(q.state, state::CHASE | state::HOLD | state::SEEK | state::BACK) && q.target != Entity(0) =>
        {
            Some(q.target)
        }
        _ => None,
    }
}

/// The ground a unit's queue has it shoot at now ([`command::GROUND`]).
pub fn told_ground(q: &Queue) -> Option<(f32, f32)> {
    (q.len > 0 && entry::kind(q.kind[0]) == command::GROUND).then(|| (q.x[0], q.y[0]))
}

/// What a weapon must pick (`ae_sdk::weapons::domain`) to shoot at the
/// ground at a point: in water, anything there.
pub(crate) fn ground_domain(x: f32, y: f32) -> u32 {
    let cell = |v: f32| ae_sdk::math::floor(v / CELL_SIZE) as i32;
    match start_water(cell(x), cell(y)) > 0 {
        true => domain::DEFAULT,
        false => domain::GROUND,
    }
}

/// The slot of `a` to shoot at what is in one of `domains`: the first whose
/// weapon picks that and can fire from where the unit is, or the first that
/// picks it.
fn slot_for(a: &Arms, domains: u32) -> Option<usize> {
    let picks = || {
        let slots = 0..(a.count as usize).min(ae_sdk::weapons::SLOTS);
        slots.filter(|&s| data::weapon(a.weapon[s]).targets & domains != 0)
    };
    picks().find(|&s| !a.muted(s)).or_else(|| picks().next())
}

/// The slot of `a` to shoot at the ground at a point ([`slot_for`]).
pub(crate) fn ground_slot(a: &Arms, x: f32, y: f32) -> Option<usize> {
    slot_for(a, ground_domain(x, y))
}

/// Where a unit at `at` with the engagement `g` backs off to, if it is to:
/// away from the enemy at `foe`, to where it still shoots at it. `None` when
/// that leads nowhere, or further than [`KITE_LEASH`] from `from`.
fn back_to(g: &Engage, at: (f32, f32), foe: (f32, f32), from: (f32, f32)) -> Option<(f32, f32)> {
    let d = ae_sdk::math::sqrt(far2(at, foe));
    let (ux, uy) = match d > 0.1 {
        true => ((at.0 - foe.0) / d, (at.1 - foe.1) / d),
        false => (1.0, 0.0),
    };
    // Nav may put it in the middle of a cell near there: within `a` all the
    // same.
    let step = (g.a - 0.75 * CELL_SIZE - d).min(KITE_STEP);
    let to = (at.0 + ux * step, at.1 + uy * step);
    let gains = step >= 0.5 * CELL_SIZE;
    let strays = far2(to, from) > KITE_LEASH * KITE_LEASH && far2(to, from) > far2(at, from);
    (gains && !strays).then_some(to)
}

/// Remove entry `k`; the head's state goes with the head, and the next
/// head's way starts at `at` (where the unit is).
pub(crate) fn remove(q: &mut Queue, k: usize, at: Position) {
    let n = q.len as usize;
    if k >= n {
        return;
    }
    for j in k + 1..n {
        q.kind[j - 1] = q.kind[j];
        q.x[j - 1] = q.x[j];
        q.y[j - 1] = q.y[j];
        q.units[j - 1] = q.units[j];
    }
    q.len -= 1;
    (q.kind[n - 1], q.units[n - 1]) = (0, Entity(0));
    if k == 0 {
        q.state = state::IDLE;
        q.target = Entity(0);
        q.short = 0.0;
        (q.from_x, q.from_y) = (at.x, at.y);
    }
}

pub(crate) fn pop(q: &mut Queue, at: Position) {
    remove(q, 0, at);
}

/// Put entry (`word`, `x`, `y`, `unit`) at `k` (`len` at the most); a full
/// queue drops its last to make room before the end, and refuses one at the
/// end. A new head starts its way at `at`.
pub(crate) fn insert(q: &mut Queue, k: usize, word: u32, x: f32, y: f32, unit: Entity, at: Position) {
    let mut n = q.len as usize;
    if n == QUEUE {
        if k >= n {
            return;
        }
        n -= 1;
    }
    let k = k.min(n);
    for j in (k..n).rev() {
        q.kind[j + 1] = q.kind[j];
        q.x[j + 1] = q.x[j];
        q.y[j + 1] = q.y[j];
        q.units[j + 1] = q.units[j];
    }
    (q.kind[k], q.x[k], q.y[k], q.units[k]) = (word, x, y, unit);
    q.len = n as u32 + 1;
    if k == 0 {
        q.state = state::IDLE;
        q.target = Entity(0);
        q.short = 0.0;
        (q.from_x, q.from_y) = (at.x, at.y);
    }
}

pub(crate) fn push(q: &mut Queue, word: u32, x: f32, y: f32, unit: Entity, at: Position) {
    insert(q, q.len as usize, word, x, y, unit, at);
}

/// The last point the queue goes to, or `at`.
pub(crate) fn last_point(q: &Queue, at: Position) -> (f32, f32) {
    (0..q.len as usize)
        .rev()
        .find(|&k| command::has_point(entry::kind(q.kind[k])))
        .map_or((at.x, at.y), |k| (q.x[k], q.y[k]))
}

/// The point of segment `a`→`b` nearest `p`, and how far along it is
/// (0 to 1).
fn nearest_on(a: (f32, f32), b: (f32, f32), p: (f32, f32)) -> ((f32, f32), f32) {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let len2 = dx * dx + dy * dy;
    let t = match len2 > 0.0 {
        true => (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / len2).clamp(0.0, 1.0),
        false => 0.0,
    };
    ((a.0 + dx * t, a.1 + dy * t), t)
}

pub(crate) fn far2(a: (f32, f32), b: (f32, f32)) -> f32 {
    (a.0 - b.0) * (a.0 - b.0) + (a.1 - b.1) * (a.1 - b.1)
}

/// The tick's orders, each into one [`UnitOrder`] per unit it names that
/// is the sender's and has a queue:
/// * an order with a drawn line ([`options::LINE`]) of at least two points
///   on the map: for one unit its points as waypoints ([`ROUTE_STEP`]
///   apart, as many as the queue holds), the first as the order says, the
///   rest after it; for more, each unit's place along it
///   ([`formation::slots`], [`formation::assign`]), from where each stands
///   or, appended, from its last queued point;
/// * any other: the order itself for each unit.
///
/// Parts are paired with their order by sender and `seq`; an order whose
/// line misses parts is taken without its line. A guard order's unit must
/// be the sender's own.
#[system(
    reads_events(Order, OrderUnits, OrderPath),
    get(Team, Position, Body, Queue),
    emits(UnitOrder)
)]
pub fn issue(run: &Run) {
    let orders = run.events::<Order>();
    if orders.is_empty() {
        return;
    }
    let (more, paths) = (run.events::<OrderUnits>(), run.events::<OrderPath>());
    // Parts in order of (sender, seq, part), then as sent.
    let mut more_at: Vec<(u32, u32, usize)> = more.iter().enumerate().map(|(k, p)| (p.player, p.seq, k)).collect();
    more_at.sort_unstable();
    let mut paths_at: Vec<(u32, u32, u32, usize)> = paths
        .iter()
        .enumerate()
        .map(|(k, p)| (p.player, p.seq, p.part, k))
        .collect();
    paths_at.sort_unstable();
    let mut out: Vec<UnitOrder> = Vec::new();
    for o in orders {
        let count = o.count.min(MAX_ORDER_UNITS) as usize;
        let mut units: Vec<Entity> = o.units.iter().copied().take(count.min(ORDER_UNITS)).collect();
        let from = more_at.partition_point(|m| (m.0, m.1) < (o.player, o.seq));
        for m in more_at[from..].iter().take_while(|m| (m.0, m.1) == (o.player, o.seq)) {
            if units.len() >= count {
                break;
            }
            units.extend(more[m.2].units.iter().copied().take(count - units.len()));
        }
        let own = |e: Entity| run.get_of::<Team>(e).is_some_and(|t| t.ally == o.player);
        units.retain(|&e| e != Entity(0) && own(e) && run.get_of::<Queue>(e).is_some());
        units.sort_unstable_by_key(|e| e.0);
        units.dedup();
        if units.is_empty() || o.kind == command::GUARD && !own(o.target) {
            continue;
        }
        let one = |e: Entity, options: u32, x: f32, y: f32| UnitOrder {
            entity: e,
            kind: o.kind,
            options,
            x,
            y,
            target: o.target,
            radius: o.radius,
            reserved: 0,
        };
        let line = match o.options & options::LINE != 0 && command::has_point(o.kind) {
            true => line_of(o, &paths_at, paths),
            false => None,
        };
        let plain = o.options & !(options::LINE);
        let Some(line) = line.filter(|l| formation::length(l) > 0.0) else {
            out.extend(units.iter().map(|&e| one(e, plain, o.x, o.y)));
            continue;
        };
        let then = plain & !options::TOGGLE;
        if let [e] = units[..] {
            // Each waypoint after the first goes behind it: at the end, or
            // after it at the front.
            let after = match then & options::FRONT {
                0 => then | options::APPEND,
                _ => then,
            };
            for (k, p) in formation::route(&line, ROUTE_STEP, QUEUE).into_iter().enumerate() {
                out.push(one(e, if k == 0 { then } else { after }, p[0], p[1]));
            }
            continue;
        }
        let appended = then & options::APPEND != 0;
        let starts: Vec<[f32; 2]> = units
            .iter()
            .map(|&e| {
                let at = run.get_of::<Position>(e).unwrap_or(Position { x: 0.0, y: 0.0 });
                let (x, y) = match (appended, run.get_of::<Queue>(e)) {
                    (true, Some(q)) => last_point(&q, at),
                    _ => (at.x, at.y),
                };
                [x, y]
            })
            .collect();
        let radius = units
            .iter()
            .filter_map(|&e| run.get_of::<Body>(e))
            .fold(0.0f32, |r, b| r.max(b.radius));
        let n = units.len() as f32;
        let middle = starts
            .iter()
            .fold([0.0f32; 2], |m, s| [m[0] + s[0] / n, m[1] + s[1] / n]);
        let slots = formation::slots(&line, units.len(), formation::spacing(radius), middle);
        let place = formation::assign(&starts, &slots, formation::chord(&line));
        for (k, &e) in units.iter().enumerate() {
            let p = slots[place[k]];
            out.push(one(e, then | options::LINE, p[0], p[1]));
        }
    }
    emit_all(&out);
}

/// The line of order `o`: its `points` from its path parts, if every one
/// came and is on the map (at most [`formation::MAX_POINTS`]).
fn line_of(o: &Order, at: &[(u32, u32, u32, usize)], paths: &[OrderPath]) -> Option<Vec<[f32; 2]>> {
    let n = o.points as usize;
    if !(2..=formation::MAX_POINTS).contains(&n) {
        return None;
    }
    let mut line: Vec<Option<[f32; 2]>> = vec![None; n];
    let from = at.partition_point(|m| (m.0, m.1) < (o.player, o.seq));
    for m in at[from..].iter().take_while(|m| (m.0, m.1) == (o.player, o.seq)) {
        let p = &paths[m.3];
        for j in 0..PART {
            let k = p.part as usize * PART + j;
            if k < n && line[k].is_none() && on_map(p.x[j], p.y[j]) {
                line[k] = Some([p.x[j], p.y[j]]);
            }
        }
    }
    line.into_iter().collect()
}

/// Players' orders into queues ([`issue`]'s [`UnitOrder`]s, in the order
/// given), then each unit's head into nav orders:
/// * a new unit queues a move to its allyteam's rally point;
/// * an order replaces the queue, or with [`options::APPEND`] goes at its
///   end (dropped when full), or with [`options::FRONT`] before the head
///   (several in a tick in the order given; a full queue drops its last),
///   which resumes after it; appended with [`options::TOGGLE`] it removes a
///   queued entry of its kind within [`CANCEL`] of its point (or on its
///   unit) instead. A patrol given to a queue that does not end in one
///   queues the queue's last point (or where the unit stands) first;
/// * a move goes to its point; on arrival (or when it cannot get there), or
///   within [`CUT`] when another point follows, the queue moves on;
/// * a fight goes the same way and engages on it: every 8 ticks (staggered
///   by entity) it looks for the nearest enemy its first slot that is not
///   [`muted`](Arms::muted) picks (an amphibian's torpedoes on the bed; with all
///   muted it stops for none) within
///   its [`Engage`]'s reach (`b`, by that slot's): within the unit's distance (`a`) it stops
///   and holds (the weapons fire on their own); beyond, it chases while the
///   enemy is within `b` + [`FIGHT_STRAY`] of its way (the line from where
///   it left nav's path, [`Queue::from_x`], to its point) and the unit does
///   not hold its position. With none left it goes back to that line
///   ([`REJOIN`]) and on. (Nav's path goes round what stands in the way, so
///   the line is drawn from where the unit was on it, not from where the
///   command began.) Enemies that slot gave up on are
///   passed by, and while that slot is wary ([`Arms::wary`]) it stops only
///   for what the slot has taken. So it does on return fire, for its
///   attacker; told to hold its fire, or with [`Engage::NONE`], it engages
///   nothing on its way. A patrol is a
///   fight whose point goes to the back of the queue when reached;
/// * an attack on a unit ([`command::ATTACK`]) goes after it, stops within
///   [`Engage`]'s distance (by the reach of the first slot that picks it)
///   and is over once it is gone, cannot be reached or is not for the
///   unit's weapons (an ally, a domain none of them picks). While the first
///   slot has given up on it the unit goes on closer, unless it holds its
///   position;
/// * an area attack attacks, as above, the enemy nearest its middle within
///   its radius that the first slot picks, and the next; with none left, or
///   one it cannot get near, it is over;
/// * a guard stays within [`GUARD_NEAR`] of its unit, following it, and
///   attacks, as above, what hit that unit in the last [`GUARD_RECENT`]
///   seconds while it is within reach of it; it is over when the unit is
///   gone;
/// * an attack on the ground ([`command::GROUND`]) goes within range of its
///   point, stops, and shoots at it (`acquire` aims it): for [`BARRAGE`]
///   with another command behind it, else until told otherwise. It is over
///   when the unit cannot get there, or once its line of fire has been
///   blocked for its [`Engage`]'s patience (by an ally: it waits);
/// * whatever it attacks (but the ground), a unit that has stopped to shoot
///   and kites ([`Engage::KITE`]) backs off from the nearest enemy that it
///   outranges and that is about to reach it ([`KITE_CLEAR`], [`back_to`]),
///   shooting, and stands again once it is there, or where it is when nav has
///   no way there for it at once; never one that holds its position;
/// * a unit `fire` found a place to shoot from for ([`Seek`]) goes there,
///   until its first slot is no longer blocked (its line cleared, its
///   target is gone or given up on) or it arrives, still blocked, and
///   `fire` looks again from there (a place it could not get to is not
///   tried again, [`Seek::tried`]). An attack then goes on as above;
///   a unit with no orders stays, shooting, until it has had no target for
///   [`HOME_AFTER`], and goes back to its place. A command ends it, a
///   stance that holds its position too;
/// * a stance order sets the unit's [`Stance`] and leaves its queue.
///
/// A unit gets one nav order a tick, the last it was given. Runs after
/// `scan` (this tick's `Presence`) and `engage`; nav takes its orders next
/// tick. Only armed units (a weapon in their `Arms`) take orders; a dying
/// unit takes none.
#[system(
    read(Team, Position, NavMode, Arms, Engage, Body),
    write(Queue, Stance, Seek),
    reads_events(UnitOrder, Seen),
    single(Match),
    emits(MoveOrder),
    get(Position, Attacked, Engage),
    without(Dying)
)]
pub fn orders(run: &Run) {
    let (teams, positions, modes, arms, engages, bodies, queues, stances, seeks, ids) = (
        run.read::<Team>(),
        run.read::<Position>(),
        run.read::<NavMode>(),
        run.read::<Arms>(),
        run.read::<Engage>(),
        run.read::<Body>(),
        run.write::<Queue>(),
        run.write::<Stance>(),
        run.write::<Seek>(),
        run.entities(),
    );
    let tick = run.tick();
    let all = run.events::<UnitOrder>();
    let mut cmds: Vec<(u64, usize)> = all.iter().enumerate().map(|(k, c)| (c.entity.0, k)).collect();
    cmds.sort_unstable();
    let seen = run.events::<Seen>();
    let the_match = run.single::<Match>();
    let mut groups = Groups { tick };
    let near = Near::new(seen);
    for i in run.rows() {
        if arms[i].count == 0 {
            continue;
        }
        let (q, e, ally, b) = (&mut queues[i], ids[i], teams[i].ally, positions[i]);
        let at = (b.x, b.y);
        // What nav is told: one order a unit and tick, the last given (nav
        // takes a tick's orders by groups, not by unit).
        let mut order: Option<MoveOrder> = None;
        'unit: {
            if q.state == state::NEW && tick < START_TICKS {
                // A starting unit: it holds its place.
                q.state = state::IDLE;
            } else if q.state == state::NEW
                && let Some((x, y)) = the_match.and_then(|m| rally_from(m, ally, at))
            {
                push(q, entry::word(command::MOVE, 0.0), x, y, Entity(0), b);
                q.state = state::IDLE;
            }
            let g = engages[i];
            // An enemy it may be told to attack, with the slot for it.
            let foe = |unit: Entity| {
                let at = run.get_of::<Position>(unit).filter(|_| g.mode != Engage::NONE)?;
                let p = near.find(ally, unit, at.x, at.y)?;
                Some((*p, slot_for(&arms[i], p.domain)?))
            };
            // (Before its commands: one may clear the state, not the walk.)
            let walks = matches!(q.state, state::CHASE | state::SEEK | state::REJOIN | state::BACK);
            let stop = |groups: &mut Groups| Some(MoveOrder::stop(e, groups.of(f32::NAN, 0.0)));
            let from = cmds.partition_point(|c| c.0 < e.0);
            // Where this tick's next order for the front goes.
            let mut front = 0usize;
            for &(_, k) in cmds[from..].iter().take_while(|c| c.0 == e.0) {
                let c = all[k];
                if !on_map(c.x, c.y) || !c.radius.is_finite() {
                    continue;
                }
                if c.kind == command::STOP {
                    q.len = 0;
                    q.state = state::IDLE;
                    q.target = Entity(0);
                    q.since = tick;
                    seeks[i] = Seek::default();
                    order = stop(&mut groups);
                    front = 0;
                    continue;
                }
                if c.kind == command::STANCE {
                    let fire = c.options & 0xFF;
                    if fire <= Stance::HOLD {
                        stances[i] = Stance {
                            fire,
                            flags: c.options >> 8,
                        };
                    }
                    // Told to hold its position on the way to a place to shoot
                    // from (or back): here.
                    if stances[i].flags & Stance::HOLD_POSITION != 0 && seeks[i].state != seek::NONE {
                        seeks[i] = Seek::default();
                        if q.len == 0 {
                            order = stop(&mut groups);
                        } else if q.state == state::SEEK {
                            q.state = state::IDLE;
                        }
                    }
                    continue;
                }
                let unit = match c.kind {
                    command::ATTACK | command::GUARD => c.target,
                    command::MOVE | command::FIGHT | command::AREA | command::PATROL | command::GROUND => Entity(0),
                    _ => continue,
                };
                // No such enemy, or none for its weapons: what it was doing.
                if c.kind == command::ATTACK && foe(c.target).is_none()
                    || c.kind == command::GROUND && ground_slot(&arms[i], c.x, c.y).is_none()
                    || c.kind == command::GUARD && (c.target == e || run.get_of::<Position>(c.target).is_none())
                {
                    continue;
                }
                let place = if c.options & options::LINE != 0 {
                    entry::PLACE
                } else {
                    0
                };
                let word = entry::word(c.kind, c.radius) | place;
                if c.options & options::TOGGLE != 0 && c.options & options::APPEND != 0 {
                    let same = (0..q.len as usize).find(|&k| {
                        entry::kind(q.kind[k]) == c.kind
                            && match unit {
                                Entity(0) => far2((q.x[k], q.y[k]), (c.x, c.y)) <= CANCEL * CANCEL,
                                _ => q.units[k] == unit,
                            }
                    });
                    if let Some(k) = same {
                        remove(q, k, b);
                        if k == 0 {
                            seeks[i] = Seek::default();
                            if q.len == 0 && walks {
                                order = stop(&mut groups);
                            }
                        }
                        continue;
                    }
                }
                if c.options & options::FRONT != 0 {
                    insert(q, front, word, c.x, c.y, unit, b);
                    front += 1;
                } else {
                    if c.options & options::APPEND == 0 {
                        q.len = 0;
                        q.state = state::IDLE;
                        q.target = Entity(0);
                    }
                    let last = q.len.checked_sub(1).map(|k| entry::kind(q.kind[k as usize]));
                    if c.kind == command::PATROL && last != Some(command::PATROL) {
                        let (x, y) = last_point(q, b);
                        push(q, entry::word(command::PATROL, 0.0), x, y, Entity(0), b);
                    }
                    push(q, word, c.x, c.y, unit, b);
                }
                seeks[i] = Seek::default();
                if q.state == state::SEEK {
                    q.state = state::IDLE;
                }
            }
            // Those that are gone, or not for it, are done with.
            let mut done = false;
            while q.len > 0 {
                let gone = match entry::kind(q.kind[0]) {
                    command::ATTACK => foe(q.units[0]).is_none(),
                    command::GUARD => run.get_of::<Position>(q.units[0]).is_none(),
                    _ => false,
                };
                if !gone {
                    break;
                }
                pop(q, b);
                done = true;
            }
            if done {
                seeks[i] = Seek::default();
                if q.len == 0 {
                    if walks {
                        order = stop(&mut groups);
                    }
                    break 'unit;
                }
            }
            // On its way to a place to shoot from, or back from one.
            let there = |since: u64| matches!(modes[i].mode, mode::ARRIVED | mode::UNREACHABLE) && tick > since + 2;
            let k = &mut seeks[i];
            if arms[i].blocked[0] == blocked::NONE {
                k.tried = 0;
            }
            // Its line is clear again, or it looks on from where it arrived:
            // what it engages is decided this tick.
            let mut resumed = false;
            'seek: {
                if k.state == seek::NONE {
                    break 'seek;
                }
                let blocked = arms[i].blocked[0] != blocked::NONE;
                let idle = q.len == 0;
                if !idle && !command::engages(entry::kind(q.kind[0])) {
                    *k = Seek::default();
                } else if k.state == seek::FOUND {
                    (k.state, k.at) = (seek::GOING, tick);
                    if !idle {
                        (q.state, q.target, q.since, q.ox, q.oy) = (state::SEEK, arms[i].target[0], tick, k.x, k.y);
                    }
                    order = Some(MoveOrder::move_to(e, k.x, k.y, groups.of(k.x, k.y)));
                    break 'unit;
                } else if k.state == seek::GOING && blocked && !there(k.at) {
                    break 'unit;
                } else if k.state == seek::GOING || !idle {
                    if !idle {
                        *k = Seek {
                            tried: k.tried,
                            from_x: k.from_x,
                            from_y: k.from_y,
                            ..Seek::default()
                        };
                        q.state = state::IDLE;
                        resumed = true;
                        break 'seek;
                    }
                    (k.state, k.at, k.searched) = (seek::AWAY, tick, 0);
                    order = stop(&mut groups);
                } else if k.state == seek::AWAY {
                    if arms[i].target_kind[0] != target::NONE {
                        k.at = tick;
                    } else if tick >= k.at + data::ticks(HOME_AFTER) {
                        (k.state, k.at) = (seek::HOME, tick);
                        order = Some(MoveOrder::move_to(e, k.home_x, k.home_y, groups.of(k.home_x, k.home_y)));
                    }
                } else if there(k.at) {
                    *k = Seek::default();
                }
            }
            if q.len == 0 {
                break 'unit;
            }
            // Back on its way: on to its point.
            if q.state == state::REJOIN && (there(q.since) || far2(at, (q.ox, q.oy)) <= REJOINED * REJOINED) {
                q.state = state::IDLE;
            }
            // The head reached, or passed close by with another point
            // behind it: the next command (a patrol's goes to the back).
            let head = entry::kind(q.kind[0]);
            if command::has_point(head) && !matches!(head, command::AREA | command::GROUND) && q.state == state::HEADING
            {
                let reach = CUT.max(2.0 * bodies[i].radius);
                let next = q.len > 1 && command::has_point(entry::kind(q.kind[1]));
                let close = next && far2(at, (q.x[0], q.y[0])) <= reach * reach;
                if there(q.since) || close {
                    let (word, x, y) = (q.kind[0], q.x[0], q.y[0]);
                    pop(q, b);
                    (q.from_x, q.from_y) = (x, y);
                    if head == command::PATROL && q.len > 0 {
                        push(q, word, x, y, Entity(0), b);
                    }
                    if q.len == 0 {
                        break 'unit;
                    }
                }
            }
            let (word, hx, hy) = (q.kind[0], q.x[0], q.y[0]);
            let kind = entry::kind(word);
            let checks = resumed || q.state == state::IDLE || (e.0 + tick).is_multiple_of(8);
            // It keeps out of reach of what it outranges.
            let kites = g.mode == Engage::KITE && stances[i].flags & Stance::HOLD_POSITION == 0;
            if q.state == state::BACK || q.state == state::HOLD && kites && checks && kind != command::GROUND {
                let backs = q.state == state::BACK;
                let late = tick >= q.since + data::ticks(KITE_FOR);
                // (Or none yet: nav gives most a route at once, or has more to
                // plan than it can, which others need more than this.)
                let no_way = tick > q.since + 2 && matches!(modes[i].mode, mode::UNREACHABLE | mode::WAITING);
                let arrived = there(q.since) || far2(at, (q.ox, q.oy)) <= CELL_SIZE * CELL_SIZE;
                if backs && (no_way || late && !arrived) {
                    q.stands_until = (tick + data::ticks(KITE_REST)) as u32;
                }
                // The nearest it outranges, and how far off it is safe.
                let safe = |p: &Seen| {
                    let reach = run.get_of::<Engage>(p.entity).map_or(0.0, |e| e.reach);
                    (reach > 0.0 && reach + KITE_CLEAR < g.a).then_some(reach + KITE_CLEAR)
                };
                let threat = match kites && tick >= q.stands_until as u64 && (checks || arrived) {
                    true => near.nearest_enemy(ally, at.0, at.1, g.a, |p| safe(p).is_none()),
                    false => None,
                };
                let to = threat.and_then(|(d2, p)| {
                    let near_it = safe(&p).is_some_and(|s| d2 < s * s);
                    near_it
                        .then(|| back_to(&g, at, (p.x, p.y), (q.from_x, q.from_y)))
                        .flatten()
                });
                let goes = |to: (f32, f32)| !backs || arrived || far2(to, (q.ox, q.oy)) > KITE_STEP * KITE_STEP;
                if let Some((x, y)) = to.filter(|&to| goes(to)) {
                    (q.state, q.since, q.ox, q.oy) = (state::BACK, tick, x, y);
                    order = Some(MoveOrder::place(e, x, y, groups.of_places(ally)));
                    break 'unit;
                }
                if backs {
                    let on = kites && !arrived && !late && (threat.is_some() || !checks);
                    if on && !no_way {
                        break 'unit;
                    }
                    (q.state, q.since) = (state::HOLD, tick);
                    order = stop(&mut groups);
                }
            }
            // The enemy it attacks this tick, if its head is to attack one.
            let attack: Option<Entity> = match kind {
                command::ATTACK => Some(q.units[0]),
                command::AREA => {
                    let (r, a) = (entry::radius(word), &arms[i]);
                    let inside = |p: &Seen| far2((p.x, p.y), (hx, hy)) <= r * r;
                    let held = told(q).and_then(&foe).filter(|(p, _)| inside(p)).map(|(p, _)| p.entity);
                    let pick = || {
                        let targets = data::weapon(a.weapon[0]).targets;
                        let skip = |p: &Seen| a.gave_up_on(0, p.entity, tick) || targets & p.domain == 0;
                        near.nearest_enemy(ally, hx, hy, r, skip).map(|(_, p)| p.entity)
                    };
                    match held.or_else(|| checks.then(pick).flatten()) {
                        Some(t) => Some(t),
                        None if checks => {
                            pop(q, b);
                            if walks || q.len == 0 {
                                order = stop(&mut groups);
                            }
                            break 'unit;
                        }
                        None => break 'unit,
                    }
                }
                command::GUARD => {
                    let ward = q.units[0];
                    let Some(w) = run.get_of::<Position>(ward) else {
                        break 'unit;
                    };
                    let reach = g.b + FIGHT_STRAY;
                    let by_ward = |t: Entity| foe(t).filter(|(p, _)| far2((p.x, p.y), (w.x, w.y)) <= reach * reach);
                    let held = told(q).and_then(by_ward).map(|(p, _)| p.entity);
                    let hit = run
                        .get_of::<Attacked>(ward)
                        .filter(|h| h.by != Entity(0) && h.at + data::ticks(GUARD_RECENT) >= tick)
                        .and_then(|h| by_ward(h.by))
                        .map(|(p, _)| p.entity);
                    match held.or(hit) {
                        Some(t) => Some(t),
                        None => {
                            if !checks {
                                break 'unit;
                            }
                            let close = GUARD_NEAR.max(3.0 * bodies[i].radius);
                            let moved = far2((w.x, w.y), (q.ox, q.oy)) > CELL_SIZE * CELL_SIZE * 4.0;
                            if far2(at, (w.x, w.y)) > close * close {
                                if q.state != state::HEADING || moved {
                                    (q.state, q.target, q.since, q.ox, q.oy) =
                                        (state::HEADING, Entity(0), tick, w.x, w.y);
                                    order = Some(MoveOrder::move_to(e, w.x, w.y, groups.of(w.x, w.y)));
                                }
                            } else if q.state != state::BESIDE {
                                let was = q.state;
                                (q.state, q.target, q.since) = (state::BESIDE, Entity(0), tick);
                                if was != state::IDLE {
                                    order = stop(&mut groups);
                                }
                            }
                            break 'unit;
                        }
                    }
                }
                _ => None,
            };
            // It (none: the ground), where it is, and the slot for it.
            let prey: Option<(Entity, f32, f32, usize)> = match attack {
                Some(t) => match foe(t) {
                    Some((p, s)) => Some((t, p.x, p.y, s)),
                    // (Gone: the next tick's to see.)
                    None => break 'unit,
                },
                None if kind == command::GROUND => match ground_slot(&arms[i], hx, hy) {
                    Some(s) => Some((Entity(0), hx, hy, s)),
                    None => {
                        pop(q, b);
                        break 'unit;
                    }
                },
                None => None,
            };
            if let Some((t, px, py, s)) = prey {
                // A new one (an area's or a guard's next): from the start.
                if q.target != t && kind != command::ATTACK {
                    (q.state, q.short) = (state::IDLE, 0.0);
                }
                if !(checks || q.state == state::IDLE) {
                    break 'unit;
                }
                let a = &arms[i];
                let within = match s {
                    0 => g.a,
                    _ => HOLD_WITHIN * data::reach(a, s),
                };
                let d2 = far2((px, py), at);
                // From where it is it can shoot at nothing (its gun is under the
                // water): in range or not, it goes on.
                let muted = a.muted(s);
                let hidden = (muted || a.gave_up_on(s, t, tick)) && stances[i].flags & Stance::HOLD_POSITION == 0;
                if d2 <= within * within && !hidden {
                    if q.state != state::HOLD {
                        (q.state, q.target, q.since) = (state::HOLD, t, tick);
                        (q.from_x, q.from_y) = at;
                        order = stop(&mut groups);
                    } else if kind == command::GROUND {
                        let patience = data::ticks(g.patience) * if seeks[i].tried != 0 { 2 } else { 1 };
                        let stuck =
                            a.blocked[s] != blocked::ALLY && a.blocked_for(s, tick).is_some_and(|t| t >= patience);
                        if stuck || q.len > 1 && tick >= q.since + data::ticks(BARRAGE) {
                            pop(q, b);
                        }
                    }
                    break 'unit;
                }
                // Given up: an attack or an area is over, a guard goes back
                // to its unit.
                let give_up = |q: &mut Queue| match kind {
                    command::GUARD => (q.state, q.target) = (state::IDLE, Entity(0)),
                    _ => pop(q, b),
                };
                let stands = q.state == state::CHASE && there(q.since);
                if stands && modes[i].mode == mode::UNREACHABLE {
                    give_up(q);
                    break 'unit;
                }
                // It follows where the enemy goes, the closer once it is there.
                let far = if stands { CELL_SIZE } else { 32.0 };
                let moved = far2((px, py), (q.ox, q.oy)) > far * far;
                // It arrived and is still out of range: its place in a large
                // group was, or no way leads nearer. It goes again from here,
                // and is done when that got it no nearer.
                let short = stands && !moved && (muted || d2 > within * within);
                if short {
                    let (d, last) = (ae_sdk::math::sqrt(d2), q.short);
                    if last > 0.0 && d > last - CELL_SIZE {
                        give_up(q);
                        break 'unit;
                    }
                    q.short = d;
                } else if moved || q.state != state::CHASE {
                    q.short = 0.0;
                }
                if q.state != state::CHASE || moved || short {
                    (q.state, q.target, q.since, q.ox, q.oy) = (state::CHASE, t, tick, px, py);
                    order = Some(MoveOrder::move_to(e, px, py, groups.of(px, py)));
                }
                break 'unit;
            }
            let fights = matches!(kind, command::FIGHT | command::PATROL);
            if fights && g.mode != Engage::NONE && (resumed || (e.0 + tick).is_multiple_of(8)) {
                let a = &arms[i];
                // On its way (nav's, round what stands in it) the unit is
                // where it left it, should it engage.
                if matches!(q.state, state::IDLE | state::HEADING) {
                    (q.from_x, q.from_y) = at;
                }
                let way = ((q.from_x, q.from_y), (hx, hy));
                // The slot it fights with here: none, and no enemy stops it.
                let slot = (0..(a.count as usize).min(ae_sdk::weapons::SLOTS)).find(|&s| !a.muted(s));
                let s = slot.unwrap_or(0);
                let (within, about) = match s {
                    0 => (g.a, g.b),
                    _ => (HOLD_WITHIN * data::reach(a, s), ACQUIRE * data::reach(a, s)),
                };
                // (who, where).
                let best = match stances[i].fire {
                    Stance::HOLD => None,
                    _ if slot.is_none() => None,
                    // What its slot may shoot or found it can, where it stands.
                    fire if fire == Stance::RETURN || a.wary(s, tick) => {
                        let [x, _, y] = a.point(s);
                        // A shot it shoots at on the way does not stop it.
                        let engaged = a.target_kind[s] == target::OBJECT && !a.at_shot(s);
                        engaged.then_some((a.target[s], x, y))
                    }
                    _ => {
                        let targets = data::weapon(a.weapon[s]).targets;
                        near.nearest_enemy(ally, at.0, at.1, about, |p| {
                            a.gave_up_on(s, p.entity, tick) || targets & p.domain == 0
                        })
                        .map(|(_, p)| (p.entity, p.x, p.y))
                    }
                };
                let holds = stances[i].flags & Stance::HOLD_POSITION != 0;
                let stray = about + FIGHT_STRAY;
                let leashed = |x: f32, y: f32| far2(nearest_on(way.0, way.1, (x, y)).0, (x, y)) <= stray * stray;
                match best {
                    Some((p, x, y)) if far2((x, y), at) <= within * within => {
                        if q.state != state::HOLD {
                            (q.state, q.target, q.since) = (state::HOLD, p, tick);
                            order = stop(&mut groups);
                        }
                    }
                    Some((p, x, y)) if !holds && leashed(x, y) => {
                        let moved = far2((x, y), (q.ox, q.oy)) > 32.0 * 32.0;
                        if q.state != state::CHASE || q.target != p || moved {
                            (q.state, q.target, q.since, q.ox, q.oy) = (state::CHASE, p, tick, x, y);
                            order = Some(MoveOrder::move_to(e, x, y, groups.of(x, y)));
                        }
                    }
                    _ if matches!(q.state, state::HOLD | state::CHASE) => {
                        // Done with it: back to the way if it strayed, then on
                        // (from behind where it left it: on, it comes by there).
                        q.target = Entity(0);
                        let (near_on, t) = nearest_on(way.0, way.1, at);
                        if t > 0.0 && far2(near_on, at) > REJOIN * REJOIN {
                            let (dx, dy) = (way.1.0 - way.0.0, way.1.1 - way.0.1);
                            let len = ae_sdk::math::sqrt(dx * dx + dy * dy);
                            let ahead = match len > 0.0 {
                                true => (t + REJOIN_AHEAD / len).min(1.0),
                                false => 1.0,
                            };
                            let (x, y) = (way.0.0 + dx * ahead, way.0.1 + dy * ahead);
                            (q.state, q.since, q.ox, q.oy) = (state::REJOIN, tick, x, y);
                            order = Some(MoveOrder::place(e, x, y, groups.of_places(ally)));
                        } else {
                            q.state = state::IDLE;
                        }
                    }
                    _ => {}
                }
            }
            if q.state == state::IDLE {
                (q.state, q.target, q.since, q.ox, q.oy) = (state::HEADING, Entity(0), tick, hx, hy);
                order = Some(match word & entry::PLACE {
                    0 => MoveOrder::move_to(e, hx, hy, groups.of(hx, hy)),
                    _ => MoveOrder::place(e, hx, hy, groups.of_places(ally)),
                });
            }
        }
        if let Some(order) = order {
            emit(&order);
        }
    }
}
