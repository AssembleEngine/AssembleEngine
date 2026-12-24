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
//! enemy base (from the game's `Match`, which every player sees).

use ae_sim::input::Command;
use ae_sim::runtime::{Runtime, World};
use anyhow::{Context, Result};

/// The skirmish bot of allyteam `ally`.
#[derive(Clone, Debug)]
pub struct SkirmishBot {
    pub ally: u32,
    /// Idle units it waits for before it attacks.
    pub wave: usize,
    /// Ticks between decisions (each bot decides at its own phase).
    pub every: u64,
    team_ally: usize,
    queue_len: usize,
    queue_state: usize,
}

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
            every: 30,
            team_ally: field(rt, "Team", "ally")?,
            queue_len: field(rt, "Queue", "len")?,
            queue_state: field(rt, "Queue", "state")?,
        })
    }

    /// The standard pair: allyteam 0 attacks in waves of 8, allyteam 1 in
    /// waves of 16 (`ae-headless --script bot`, the client's opponent, the
    /// golden match).
    pub fn pair(rt: &Runtime) -> Result<[Self; 2]> {
        Ok([Self::new(rt, 0, 8)?, Self::new(rt, 1, 16)?])
    }

    /// This tick's commands, appended to `out` (player = the allyteam).
    pub fn commands(&self, rt: &Runtime, world: &World, out: &mut Vec<Command>) -> Result<()> {
        if world.tick % self.every != (7 + 11 * self.ally as u64) % self.every {
            return Ok(());
        }
        let mut teams: Vec<(u64, u32)> = rt
            .rows(world, "Team")?
            .into_iter()
            .map(|(e, b)| (e, u32_at(&b, self.team_ally)))
            .collect();
        teams.sort_unstable();
        let mut idle: Vec<u64> = rt
            .rows(world, "Queue")?
            .into_iter()
            .filter(|(e, b)| {
                u32_at(b, self.queue_len) == 0
                    && u32_at(b, self.queue_state) != NEW
                    && teams
                        .binary_search_by_key(e, |t| t.0)
                        .is_ok_and(|k| teams[k].1 == self.ally)
            })
            .map(|(e, _)| e)
            .collect();
        if idle.len() < self.wave {
            return Ok(());
        }
        idle.sort_unstable();
        let Some(bases) = bases(rt, world)? else { return Ok(()) };
        let (x, y) = bases[(self.ally as usize + 1) % 2];
        let spec = Spec {
            kind: FIGHT,
            x,
            y,
            ..Spec::default()
        };
        out.extend(order(self.ally, 0, spec, &idle, &[]));
        Ok(())
    }
}
