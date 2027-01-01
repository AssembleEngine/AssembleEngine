//! Host-side bots: command generators that play an allyteam the way a
//! player does, through tick commands. A bot runs outside the sim, reads
//! only what its allyteam owns (and what every player knows, such as where
//! the bases are), and its commands go into the tick bundle, so replays
//! record them and lockstep peers need not run the bot to stay in sync.
//! Everything a bot decides follows from the world, so the same world gives
//! the same commands on every machine.
//!
//! [`SkirmishBot`] plays `games/skirmish`: it waits until `wave` of its
//! units stand idle (the factory's new units gather at the rally point)
//! and then sends all of them, in one order, to fight their way to the
//! enemy base (from the game's `Match`, which every player sees). Its
//! aircraft fly with a wave ([`SkirmishBot::fly`]), and make up for up to a
//! third of its units: gunships guard units at its front, jets units further
//! back, and now and then some of the jets bomb who shoots at it, or the
//! enemy's factory once the wave is there. Scouts patrol on their own. Its
//! navy is a fleet of its own: it waits for `fleet` idle units, and fights its
//! way to the enemy's shipyard and then on to the base, as near as each can
//! get.

use ae_sim::input::Command;
use ae_sim::runtime::{Runtime, World};
use anyhow::{Context, Result};
use std::collections::{BTreeMap, BTreeSet};

/// The skirmish bot of allyteam `ally`.
#[derive(Clone, Debug)]
pub struct SkirmishBot {
    pub ally: u32,
    /// Idle units it waits for before it attacks.
    pub wave: usize,
    /// The same of its navy ([`NAVY`]).
    pub fleet: usize,
    /// Ticks between decisions (each bot decides at its own phase).
    pub every: u64,
    team_ally: usize,
    queue_len: usize,
    queue_state: usize,
    queue_kind: usize,
    kind: usize,
    arms: usize,
    health: usize,
    place: [usize; 2],
    attacked: [usize; 2],
    profile: usize,
}

/// The movement classes (`games/skirmish`'s `MOVERS`) of what a shipyard
/// builds: ships, submarines and crawlers.
pub const NAVY: [u32; 3] = [2, 5, 6];
/// As many as a side starts with, so that both navies leave at the start.
const FLEET: usize = 4;

/// `games/skirmish`'s `airframe::JET`.
const JET: u32 = 1;
/// Decisions between two bombing runs, and one in how many jets flies each.
const STRIKES: u64 = 10;
const STRIKERS: u64 = 2;
/// How near the foremost unit is to the enemy's base when the jets go for the
/// factory, metres.
const SIEGE: f32 = 600.0;
/// How long ago a unit under fire was hit at most, ticks.
const LATELY: u64 = 60;
/// The aircraft's orders' `seq`: from this on (lower ones are the army's).
const AIR_SEQ: u32 = 8;

/// `games/skirmish`'s `command` kinds and `state::NEW`.
pub const MOVE: u32 = 1;
/// The smart attack-move: engages around its way and goes back onto it.
pub const FIGHT: u32 = 2;
pub const STOP: u32 = 3;
/// Sets the unit's stance (`ae_sdk::weapons::Stance`); [`stance_command`]
/// builds it.
pub const STANCE: u32 = 4;
/// Attacks one enemy; [`attack_command`] builds it.
pub const ATTACK: u32 = 5;
/// Attacks the enemies in a circle.
pub const AREA: u32 = 6;
pub const PATROL: u32 = 7;
/// Stays beside an own unit and attacks what attacks it.
pub const GUARD: u32 = 8;
/// Shoots at the ground at a point.
pub const GROUND: u32 = 9;
const NEW: u32 = 0;

/// `games/skirmish`'s order options.
pub mod options {
    pub const APPEND: u32 = 1;
    pub const FRONT: u32 = 2;
    pub const TOGGLE: u32 = 4;
    pub const LINE: u32 = 8;
}

/// Units an `Order` record names itself, and an `OrderUnits` or `OrderPath`
/// record's units or points.
const ORDER_UNITS: usize = 4;
const PART: usize = 8;

/// What a skirmish order says ([`order`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct Spec {
    pub kind: u32,
    pub options: u32,
    pub x: f32,
    pub y: f32,
    pub target: u64,
    pub radius: f32,
}

/// A skirmish order from `player` for `units` as `spec` says, with a drawn
/// `line` (with [`options::LINE`]), as tick commands: its `Order` record
/// (the first 4 units), then `OrderUnits` records for the rest and
/// `OrderPath` records for the line, all carrying `seq` (unique among the
/// player's orders of a tick when it has parts). The runtime writes the
/// sender fields.
pub fn order(player: u32, seq: u32, spec: Spec, units: &[u64], line: &[[f32; 2]]) -> Vec<Command> {
    let words = |bytes: &mut Vec<u8>, ws: &[u32]| ws.iter().for_each(|w| bytes.extend_from_slice(&w.to_le_bytes()));
    let mut head = Vec::with_capacity(80);
    words(
        &mut head,
        &[spec.kind, spec.options, spec.x.to_bits(), spec.y.to_bits()],
    );
    head.extend_from_slice(&spec.target.to_le_bytes());
    words(
        &mut head,
        &[spec.radius.to_bits(), seq, units.len() as u32, line.len() as u32],
    );
    for k in 0..ORDER_UNITS {
        head.extend_from_slice(&units.get(k).copied().unwrap_or(0).to_le_bytes());
    }
    words(&mut head, &[0, 0]);
    let mut out = vec![Command {
        player,
        stream: ae_abi::name_id("Order"),
        bytes: head,
    }];
    for chunk in units.get(ORDER_UNITS..).unwrap_or(&[]).chunks(PART) {
        let mut bytes = Vec::with_capacity(72);
        words(&mut bytes, &[seq, 0]);
        for k in 0..PART {
            bytes.extend_from_slice(&chunk.get(k).copied().unwrap_or(0).to_le_bytes());
        }
        out.push(Command {
            player,
            stream: ae_abi::name_id("OrderUnits"),
            bytes,
        });
    }
    for (part, chunk) in line.chunks(PART).enumerate() {
        let mut bytes = Vec::with_capacity(80);
        words(&mut bytes, &[seq, part as u32]);
        let at = |k: usize, c: usize| chunk.get(k).map_or(0.0, |p| p[c]).to_bits();
        words(&mut bytes, &(0..PART).map(|k| at(k, 0)).collect::<Vec<_>>());
        words(&mut bytes, &(0..PART).map(|k| at(k, 1)).collect::<Vec<_>>());
        words(&mut bytes, &[0, 0]);
        out.push(Command {
            player,
            stream: ae_abi::name_id("OrderPath"),
            bytes,
        });
    }
    out
}

/// A skirmish `Order` of `kind` to `(x, y)` for one unit, `entity`, from
/// `player` on `stream` (the game's `Order` id), appended with `append`.
pub fn unit_command(player: u32, stream: u64, entity: u64, kind: u32, append: bool, x: f32, y: f32) -> Command {
    let spec = Spec {
        kind,
        options: append as u32,
        x,
        y,
        ..Spec::default()
    };
    let mut c = order(player, 0, spec, &[entity], &[]).remove(0);
    c.stream = stream;
    c
}

/// A skirmish [`ATTACK`] order: `entity` is to attack `target`.
pub fn attack_command(player: u32, stream: u64, entity: u64, target: u64, append: bool) -> Command {
    let mut c = unit_command(player, stream, entity, ATTACK, append, 0.0, 0.0);
    c.bytes[16..24].copy_from_slice(&target.to_le_bytes());
    c
}

/// A skirmish [`STANCE`] order: the stance's `fire` and `flags` in its
/// options (bits 0..8 and 8..32).
pub fn stance_command(player: u32, stream: u64, entity: u64, fire: u32, flags: u32) -> Command {
    let mut c = unit_command(player, stream, entity, STANCE, false, 0.0, 0.0);
    c.bytes[4..8].copy_from_slice(&((fire & 0xFF) | (flags << 8)).to_le_bytes());
    c
}

fn field(rt: &Runtime, component: &str, name: &str) -> Result<usize> {
    let c = rt
        .schema
        .components
        .iter()
        .find(|c| c.name == component)
        .with_context(|| format!("no component `{component}`: not the skirmish game?"))?;
    Ok(c.fields
        .iter()
        .find(|f| f.name == name)
        .with_context(|| format!("no field `{component}.{name}`"))?
        .offset as usize)
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}

fn f32_at(bytes: &[u8], at: usize) -> f32 {
    f32::from_bits(u32_at(bytes, at))
}

/// The skirmish game's bases, from its `Match` (every player sees it);
/// `None` before the game's first tick.
pub fn bases(rt: &Runtime, world: &World) -> Result<Option<[(f32, f32); 2]>> {
    let (bx, by) = (field(rt, "Match", "base_x")?, field(rt, "Match", "base_y")?);
    Ok(rt
        .rows(world, "Match")?
        .first()
        .map(|(_, m)| [(f32_at(m, bx), f32_at(m, by)), (f32_at(m, bx + 4), f32_at(m, by + 4))]))
}

/// The shipyards the sides start with, from the game's `Match` as [`bases`];
/// `None` for a side without.
pub fn yards(rt: &Runtime, world: &World) -> Result<[Option<(f32, f32)>; 2]> {
    let (has, x, y) = (
        field(rt, "Match", "yards")?,
        field(rt, "Match", "yard_x")?,
        field(rt, "Match", "yard_y")?,
    );
    let rows = rt.rows(world, "Match")?;
    let Some((_, m)) = rows.first() else {
        return Ok([None; 2]);
    };
    Ok([0, 1].map(|a| (u32_at(m, has) >> a & 1 == 1).then(|| (f32_at(m, x + 4 * a), f32_at(m, y + 4 * a)))))
}

impl SkirmishBot {
    pub fn new(rt: &Runtime, ally: u32, wave: usize) -> Result<Self> {
        rt.schema
            .components
            .iter()
            .find(|c| c.name == "Order")
            .context("no `Order` stream: not the skirmish game?")?;
        Ok(Self {
            ally,
            wave,
            fleet: FLEET,
            every: 30,
            team_ally: field(rt, "Team", "ally")?,
            queue_len: field(rt, "Queue", "len")?,
            queue_state: field(rt, "Queue", "state")?,
            queue_kind: field(rt, "Queue", "kind")?,
            kind: field(rt, "Airframe", "kind")?,
            arms: field(rt, "Arms", "count")?,
            health: field(rt, "Health", "hp")?,
            place: [field(rt, "Position", "x")?, field(rt, "Position", "y")?],
            attacked: [field(rt, "Attacked", "at")?, field(rt, "Attacked", "by")?],
            profile: field(rt, "NavAgent", "profile")?,
        })
    }

    /// The standard pair: allyteam 0 attacks in waves of 8, allyteam 1 in
    /// waves of 16, their navies alike (`ae-headless --script bot`, the client's opponent, the
    /// golden match).
    pub fn pair(rt: &Runtime) -> Result<[Self; 2]> {
        Ok([Self::new(rt, 0, 8)?, Self::new(rt, 1, 16)?])
    }

    /// This tick's commands, appended to `out` (player = the allyteam).
    pub fn commands(&self, rt: &Runtime, world: &World, out: &mut Vec<Command>) -> Result<()> {
        if world.tick % self.every != (7 + 11 * self.ally as u64) % self.every {
            return Ok(());
        }
        let mut own: Vec<u64> = rt
            .rows(world, "Team")?
            .into_iter()
            .filter(|(_, b)| u32_at(b, self.team_ally) == self.ally)
            .map(|(e, _)| e)
            .collect();
        own.sort_unstable();
        let queues: BTreeMap<u64, Vec<u8>> = rt
            .rows(world, "Queue")?
            .into_iter()
            .filter(|(e, b)| own.binary_search(e).is_ok() && u32_at(b, self.queue_state) != NEW)
            .collect();
        let frames: BTreeMap<u64, Vec<u8>> = rt.rows(world, "Airframe")?.into_iter().collect();
        let navy: BTreeSet<u64> = rt
            .rows(world, "NavAgent")?
            .into_iter()
            .filter(|(_, b)| NAVY.contains(&u32_at(b, self.profile)))
            .map(|(e, _)| e)
            .collect();
        let foe = (self.ally as usize + 1) % 2;
        let Some(base) = bases(rt, world)?.map(|b| b[foe]) else {
            return Ok(());
        };
        let armed = self.fly(rt, world, base, &own, &queues, &frames, &navy, out)?;
        let (fleet, army): (Vec<u64>, Vec<u64>) = queues
            .iter()
            .filter(|(e, b)| u32_at(b, self.queue_len) == 0 && !frames.contains_key(e))
            .map(|(&e, _)| e)
            .partition(|e| navy.contains(e));
        let fight = |(x, y): (f32, f32), options: u32| Spec {
            kind: FIGHT,
            options,
            x,
            y,
            ..Spec::default()
        };
        if army.len() + armed.min(self.wave / 3) >= self.wave {
            out.extend(order(self.ally, 0, fight(base, 0), &army, &[]));
        }
        if fleet.len() >= self.fleet {
            // (Orders with parts differ in their `seq`.)
            let yard = yards(rt, world)?[foe];
            if let Some(yard) = yard {
                out.extend(order(self.ally, 1, fight(yard, 0), &fleet, &[]));
            }
            let after = if yard.is_some() { options::APPEND } else { 0 };
            out.extend(order(self.ally, 2, fight(base, after), &fleet, &[]));
        }
        Ok(())
    }

    /// The armed aircraft's orders. Those with none guard a unit that is on its
    /// way to the enemy's base `foe`, each one of its own: a gunship one of the
    /// foremost third, a jet one of the rear half, so that both fight over the
    /// army and not ahead of it. Every [`STRIKES`] decisions a share of the jets
    /// attacks what on the ground just hit the foremost unit under fire (its
    /// side sees that), or, with a unit within [`SIEGE`] of the enemy's base, its
    /// factory (matches seldom end without: 0 of 26 against 11), and then guards
    /// again. All of the jets at once die there. With no unit on its way
    /// they stay where they are. The `navy` is no army of theirs: what is
    /// under water they cannot shoot at. Returns how many there are.
    #[allow(clippy::too_many_arguments)]
    fn fly(
        &self,
        rt: &Runtime,
        world: &World,
        foe: (f32, f32),
        own: &[u64],
        queues: &BTreeMap<u64, Vec<u8>>,
        frames: &BTreeMap<u64, Vec<u8>>,
        navy: &BTreeSet<u64>,
        out: &mut Vec<Command>,
    ) -> Result<usize> {
        let armed: BTreeSet<u64> = rt
            .rows(world, "Arms")?
            .into_iter()
            .filter(|(e, b)| frames.contains_key(e) && queues.contains_key(e) && u32_at(b, self.arms) > 0)
            .map(|(e, _)| e)
            .collect();
        if armed.is_empty() {
            return Ok(armed.len());
        }
        let alive: BTreeSet<u64> = rt
            .rows(world, "Health")?
            .into_iter()
            .filter(|(_, b)| u32_at(b, self.health) > 0)
            .map(|(e, _)| e)
            .collect();
        // How far what is at a `Position` is from the enemy's base, squared.
        let off = |b: &[u8]| {
            let at = self.place.map(|o| f32_at(b, o));
            let (dx, dy) = (at[0] - foe.0, at[1] - foe.1);
            dx * dx + dy * dy
        };
        // Its units on their way, the foremost first.
        let mut wards: Vec<(f32, u64)> = rt
            .rows(world, "Position")?
            .into_iter()
            .filter(|(e, _)| {
                let goes = queues.get(e).is_some_and(|q| u32_at(q, self.queue_len) > 0);
                goes && !frames.contains_key(e) && !navy.contains(e) && alive.contains(e)
            })
            .map(|(e, b)| (off(&b), e))
            .collect();
        wards.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        if wards.is_empty() {
            return Ok(armed.len());
        }
        let mut seq = AIR_SEQ;
        let mut give = |spec: Spec, unit: u64| {
            out.extend(order(self.ally, seq, spec, &[unit], &[]));
            seq += 1;
        };
        let guard = |e: u64, options: u32| {
            let jet = u32_at(&frames[&e], self.kind) == JET;
            let among = match jet {
                true => &wards[wards.len() / 2..],
                false => &wards[..wards.len().div_ceil(3)],
            };
            // (An entity's number is in the low half of its id.)
            let n = (e & 0xFFFF_FFFF).wrapping_mul(7919);
            Spec {
                kind: GUARD,
                options,
                target: among[(n % among.len() as u64) as usize].1,
                ..Spec::default()
            }
        };
        let decision = world.tick / self.every;
        let units: BTreeSet<u64> = rt.rows(world, "Queue")?.into_iter().map(|(e, _)| e).collect();
        let strike = decision.is_multiple_of(STRIKES);
        let hit: BTreeMap<u64, u64> = match strike {
            true => rt
                .rows(world, "Attacked")?
                .into_iter()
                .map(|(e, b)| (e, self.attacked.map(|o| u64_at(&b, o))))
                .filter(|(_, [at, by])| {
                    let ground = units.contains(by) && !frames.contains_key(by) && alive.contains(by);
                    *at > 0 && at + LATELY >= world.tick && ground
                })
                .map(|(e, [_, by])| (e, by))
                .collect(),
            false => BTreeMap::new(),
        };
        // At the enemy's base, its factory (not its shipyard).
        let factory = match strike && wards[0].0 < SIEGE * SIEGE {
            true => {
                let theirs = |e: &u64| own.binary_search(e).is_err();
                let all: BTreeSet<u64> = (rt.rows(world, "Factory")?.into_iter().map(|(e, _)| e))
                    .filter(theirs)
                    .collect();
                rt.rows(world, "Position")?
                    .into_iter()
                    .filter(|(e, _)| all.contains(e))
                    .map(|(e, b)| (off(&b), e))
                    .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
                    .map(|(_, e)| e)
            }
            false => None,
        };
        let target = factory.or_else(|| wards.iter().find_map(|w| hit.get(&w.1)).copied());
        for &e in &armed {
            let q = &queues[&e];
            let idle = u32_at(q, self.queue_len) == 0;
            let guards = !idle && u32_at(q, self.queue_kind) & 0xFF == GUARD;
            let strikes = u32_at(&frames[&e], self.kind) == JET
                && ((e & 0xFFFF_FFFF) + decision / STRIKES).is_multiple_of(STRIKERS);
            if let Some(target) = target.filter(|_| strikes && (idle || guards)) {
                let run = Spec {
                    kind: ATTACK,
                    target,
                    ..Spec::default()
                };
                give(run, e);
                give(guard(e, options::APPEND), e);
            } else if idle {
                give(guard(e, 0), e);
            }
        }
        Ok(armed.len())
    }
}
