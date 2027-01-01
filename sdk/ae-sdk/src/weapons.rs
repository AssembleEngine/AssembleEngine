//! Weapon slots (feature `weapons`): what a unit's weapons hold between
//! ticks ([`Arms`]), the weapons content gives it ([`Loadout`]), the
//! explosion every shot ends in ([`Explosion`]), its fire state
//! ([`Stance`]), how it keeps its distance ([`Engage`]), who last hit it
//! ([`Attacked`]), and the hooks a game's weapon systems call for a unit
//! ([`UnitHooks`]); and the parts of blasts every game shares: whom an
//! explosion may hurt ([`collide`]), where it is ([`medium`]), its falloff
//! ([`falloff`]) and the rows it reaches ([`Reach`]). The systems are the
//! game's; these are the parts every game shares, and the hooks' defaults.
//!
//! A unit has [`SLOTS`] weapon slots; slot `s` of [`Arms`] aims through
//! slot `s` of [`Weapons`](crate::aim::Weapons). Systems loop over the
//! first [`Arms::count`]; the rest are empty and do nothing.
//!
//! Opt-in like `aim`: every component compiled takes an entity id in the
//! module.

use crate::aim::WEAPONS;
use crate::{Component, Entity, Run};

/// Weapon slots a unit has (the slots of [`Weapons`](crate::aim::Weapons)).
pub const SLOTS: usize = WEAPONS;

/// [`Arms::target_kind`]s.
pub mod target {
    /// No target: the slot does not fire.
    pub const NONE: u32 = 0;
    /// A fixed point in the world ([`Arms::target_point`](super::Arms::target_point)).
    pub const POINT: u32 = 1;
    /// An entity ([`Arms::target`](super::Arms::target)); its point is its
    /// aim point as the game's targeting last saw it.
    pub const OBJECT: u32 = 2;
}

/// The weapons content gives a unit, by the `name_id` of their names (content
/// gives them as names; 0: none), mounted into [`Arms`] in this order,
/// empty entries skipped ([`Arms::mounted`]). Scalars, since array fields
/// cannot be set from data.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Component)]
pub struct Loadout {
    pub w0: u64,
    pub w1: u64,
    pub w2: u64,
    pub w3: u64,
}

const _: () = assert!(SLOTS == 4, "one Loadout field a slot");

impl Loadout {
    /// The entries in slot order (0: none).
    pub fn weapons(&self) -> [u64; SLOTS] {
        [self.w0, self.w1, self.w2, self.w3]
    }
}

/// A weapon definition's spreads, copied into a slot when it is mounted:
/// `h`, `v` and `moving` are half-angles in radians ([`spread`]); `speed`
/// is the share a flying shot's speed varies by, either way.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Spreads {
    pub h: f32,
    pub v: f32,
    pub moving: f32,
    pub speed: f32,
}

/// A unit's weapon slots: per slot, the weapon (the `name_id` of its
/// definition's name), its target and its cooldown, the runtime copies of
/// the fields upgrades may change (the spreads from the definition; the
/// range, reload and damage factors, 1 when mounted), why its line of fire
/// is blocked and for how long, and its shots. Slots `0..count` hold
/// weapons.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Component)]
pub struct Arms {
    pub weapon: [u64; SLOTS],
    /// With [`target::OBJECT`]: the entity.
    pub target: [Entity; SLOTS],
    /// The target's point, three floats a slot: world nav x, world height
    /// (metres), nav y (an object's aim point, as the game's targeting
    /// last saw it).
    pub target_point: [f32; 3 * SLOTS],
    /// [`target`] kinds.
    pub target_kind: [u32; SLOTS],
    /// Ticks until the slot may fire again (0: ready).
    pub cooldown: [u32; SLOTS],
    /// Half-angles of the shots' spread, radians: horizontal, vertical,
    /// and added to both while the unit moves ([`spread`]).
    pub spread_h: [f32; SLOTS],
    pub spread_v: [f32; SLOTS],
    pub spread_moving: [f32; SLOTS],
    /// Flying shots' speed spread: a share of the speed, either way.
    pub speed_spread: [f32; SLOTS],
    /// Factors on the definition's range, reload and damage.
    pub range: [f32; SLOTS],
    pub reload: [f32; SLOTS],
    pub damage: [f32; SLOTS],
    /// Why the slot's line of fire was blocked the last time it was ready
    /// to fire ([`blocked`]; [`blocked::NONE`] once the line is clear or
    /// the slot loses its target or gives up on it).
    pub blocked: [u32; SLOTS],
    /// The tick the block began in: the first the slot was ready to fire
    /// and blocked since its line was last clear (0 with
    /// [`blocked::NONE`]).
    pub blocked_at: [u64; SLOTS],
    /// The tick the blocked slot last looked along its line of fire in, for
    /// a game that does not look every tick.
    pub looked_at: [u64; SLOTS],
    /// The targets the slot gave up on ([`Arms::give_up`]), [`GIVEN_UP`] a
    /// slot, and the tick each may be taken again at.
    pub given_up: [Entity; GIVEN_UP * SLOTS],
    pub given_up_until: [u64; GIVEN_UP * SLOTS],
    /// What became of them since, four bits each ([`Arms::sighted`],
    /// [`Arms::provoked`]).
    pub given_up_marks: [u32; SLOTS],
    /// The tick until which the slot is wary ([`Arms::wary`]).
    pub wary_until: [u64; SLOTS],
    /// Which arc the slot's shots take to this target, for a weapon that may
    /// take either ([`arc`]).
    pub arc: [u32; SLOTS],
    /// Shots the slot has fired (wrapping).
    pub shots: [u32; SLOTS],
    /// What its last shot hit ([`outcome`]).
    pub outcome: [u32; SLOTS],
    /// For a weapon whose shot is a beam: the tick the slot's last beam came
    /// on in, and the first tick it is off in ([`Arms::beam_on`]). The game
    /// keeps a beam on by moving the second on.
    pub beam_from: [u64; SLOTS],
    pub beam_until: [u64; SLOTS],
    /// Slots in use.
    pub count: u32,
    /// The slots whose target is a shot to shoot down ([`Arms::at_shot`]), a
    /// bit each.
    pub at_shots: u32,
}

impl Arms {
    /// `loadout`'s weapons in slots from 0 (empty entries skipped), each
    /// with its definition's spreads (`spreads` of the weapon) and factors
    /// of 1; no targets, ready to fire.
    pub fn mounted(loadout: &Loadout, spreads: impl Fn(u64) -> Spreads) -> Arms {
        let mut a = Arms::default();
        for w in loadout.weapons().into_iter().filter(|&w| w != 0) {
            let s = a.count as usize;
            let sp = spreads(w);
            a.weapon[s] = w;
            (a.spread_h[s], a.spread_v[s], a.spread_moving[s], a.speed_spread[s]) = (sp.h, sp.v, sp.moving, sp.speed);
            (a.range[s], a.reload[s], a.damage[s]) = (1.0, 1.0, 1.0);
            a.count += 1;
        }
        a
    }

    /// Slot `s`'s target point.
    pub fn point(&self, s: usize) -> [f32; 3] {
        [
            self.target_point[3 * s],
            self.target_point[3 * s + 1],
            self.target_point[3 * s + 2],
        ]
    }

    /// Slot `s` targets entity `e`, seen at `at`.
    pub fn set_object(&mut self, s: usize, e: Entity, at: [f32; 3]) {
        self.target_kind[s] = target::OBJECT;
        self.target[s] = e;
        self.target_point[3 * s..3 * s + 3].copy_from_slice(&at);
        self.at_shots &= !(1 << s);
    }

    /// Slot `s` targets `e`, a shot to shoot down, seen at `at`.
    pub fn set_shot(&mut self, s: usize, e: Entity, at: [f32; 3]) {
        self.set_object(s, e, at);
        self.at_shots |= 1 << s;
    }

    /// Slot `s`'s target is a shot ([`Arms::set_shot`]).
    pub fn at_shot(&self, s: usize) -> bool {
        self.at_shots & 1 << s != 0
    }

    /// Slot `s` targets the point `at`.
    pub fn set_point(&mut self, s: usize, at: [f32; 3]) {
        self.target_kind[s] = target::POINT;
        self.target[s] = Entity(0);
        self.at_shots &= !(1 << s);
        self.target_point[3 * s..3 * s + 3].copy_from_slice(&at);
    }

    /// Slot `s` has no target (and so nothing blocks it).
    pub fn clear(&mut self, s: usize) {
        self.target_kind[s] = target::NONE;
        self.target[s] = Entity(0);
        self.at_shots &= !(1 << s);
        self.target_point[3 * s..3 * s + 3].copy_from_slice(&[0.0; 3]);
        self.unblock(s);
    }

    /// Slot `s`'s line of fire is blocked for `why` ([`blocked`]) in tick
    /// `now`. A block goes on whatever blocked it before and whichever
    /// target the slot turns to, so neither a line that an ally and the
    /// ground block by turns nor two targets nearest by turns make it last
    /// longer. The game ends it ([`Arms::unblock`]) when the target dies.
    pub fn block(&mut self, s: usize, why: u32, now: u64) {
        if self.blocked[s] == blocked::NONE {
            self.blocked_at[s] = now;
        }
        self.blocked[s] = why;
    }

    /// Slot `s`'s beam is on in tick `now`.
    pub fn beam_on(&self, s: usize, now: u64) -> bool {
        now < self.beam_until[s]
    }

    /// Slot `s`'s beam was on in the tick before `now`: fired again now it
    /// goes on without a break.
    pub fn beam_was_on(&self, s: usize, now: u64) -> bool {
        now <= self.beam_until[s] && self.beam_until[s] > 0
    }

    /// Slot `s` fires its beam in tick `now` for `ticks`: one that is still
    /// on ([`Arms::beam_was_on`]) stays the same beam. Whether it is a new one.
    pub fn beam(&mut self, s: usize, now: u64, ticks: u64) -> bool {
        let new = !self.beam_was_on(s, now);
        if new {
            self.beam_from[s] = now;
        }
        self.beam_until[s] = now + ticks;
        new
    }

    /// Slot `s`'s beam goes off.
    pub fn beam_off(&mut self, s: usize) {
        self.beam_until[s] = 0;
    }

    /// The time of slot `s`'s block stands still for this tick: the slot
    /// turned to something else (a shot to shoot down), and goes back to what
    /// it was blocked at.
    pub fn hold_block(&mut self, s: usize) {
        if self.blocked[s] != blocked::NONE {
            self.blocked_at[s] += 1;
        }
    }

    /// Slot `s` is no longer blocked.
    pub fn unblock(&mut self, s: usize) {
        (self.blocked[s], self.blocked_at[s]) = (blocked::NONE, 0);
    }

    /// Slot `s` can shoot at nothing from where its muzzle is
    /// ([`blocked::MEDIUM`]), whatever is in range.
    pub fn muted(&self, s: usize) -> bool {
        self.blocked[s] == blocked::MEDIUM
    }

    /// The ticks slot `s` has been blocked for at tick `now` (`None`: it is
    /// not). Time, not tries: it runs on while the slot is not aimed.
    pub fn blocked_for(&self, s: usize, now: u64) -> Option<u64> {
        (self.blocked[s] != blocked::NONE).then(|| now.saturating_sub(self.blocked_at[s]))
    }

    /// Slot `s` gives up on its target, not to take it again before tick
    /// `until` ([`Arms::gave_up_on`]), and has none; it is wary till then
    /// ([`Arms::wary`]). Of the [`GIVEN_UP`] it remembers, the one soonest
    /// over goes (the first of equals).
    pub fn give_up(&mut self, s: usize, until: u64) {
        if self.target[s] != Entity(0) {
            let of = GIVEN_UP * s..GIVEN_UP * (s + 1);
            // Its own entry if it has one, else the soonest over.
            let k = of
                .clone()
                .find(|&k| self.given_up[k] == self.target[s])
                .or_else(|| of.min_by_key(|&k| (self.given_up_until[k], k)))
                .expect("a slot remembers at least one");
            // Taken back for a hit and given up on again: no hit brings it
            // back this time.
            let again = self.given_up[k] == self.target[s] && self.mark(k) & RETAKEN != 0;
            self.set_mark(k, if again { SPENT } else { 0 });
            (self.given_up[k], self.given_up_until[k]) = (self.target[s], until);
        }
        self.wary_until[s] = until;
        self.clear(s);
    }

    /// Slot `s` gave up on a target lately: where that one was hidden others
    /// are, so the game gives it only targets its line of fire to is clear.
    pub fn wary(&self, s: usize, now: u64) -> bool {
        now < self.wary_until[s]
    }

    /// Slot `s` fired at tick `now`: if it is wary, it stays so at least until
    /// `until`. While there is something it can shoot it does not go back to
    /// what it could not.
    pub fn stay_wary(&mut self, s: usize, now: u64, until: u64) {
        if self.wary(s, now) {
            self.wary_until[s] = self.wary_until[s].max(until);
        }
    }

    /// Slot `s` gave up on entity `e` and may not take it yet at tick
    /// `now`.
    pub fn gave_up_on(&self, s: usize, e: Entity, now: u64) -> bool {
        self.entry(s, e, now).is_some()
    }

    /// The entities slot `s` gave up on and may not take yet at tick `now`.
    pub fn given_up_by(&self, s: usize, now: u64) -> impl Iterator<Item = Entity> + '_ {
        (GIVEN_UP * s..GIVEN_UP * (s + 1))
            .filter(move |&k| self.given_up[k] != Entity(0) && now < self.given_up_until[k])
            .map(|k| self.given_up[k])
    }

    /// A look at tick `now` found slot `s`'s line of fire to `e` `clear` or
    /// not: whether the slot may take it. One it gave up on it may once it
    /// has stepped into the open: a look since found it hidden, and this one
    /// does not (then it is no longer given up on). One that looked clear all
    /// along was blocked by what looks do not see, and stays given up on.
    pub fn sighted(&mut self, s: usize, e: Entity, clear: bool, now: u64) -> bool {
        let Some(k) = self.entry(s, e, now) else {
            return clear;
        };
        if !clear {
            self.set_mark(k, self.mark(k) | HIDDEN);
        }
        let out = clear && self.mark(k) & HIDDEN != 0;
        if out {
            self.given_up_until[k] = 0;
        }
        out
    }

    /// `e`, which slot `s` gave up on, hit the unit: whether the slot takes
    /// it back for that, blocked or not (then it is no longer given up on).
    /// Once: given up on again it stays so for its time, however often it
    /// hits, so one that shoots from where it cannot be shot does not hold
    /// the unit up for good.
    pub fn provoked(&mut self, s: usize, e: Entity, now: u64) -> bool {
        let Some(k) = self.entry(s, e, now).filter(|&k| self.mark(k) & SPENT == 0) else {
            return false;
        };
        self.set_mark(k, RETAKEN);
        self.given_up_until[k] = 0;
        true
    }

    /// Slot `s` has shot at its target: what went before between them does not
    /// count the next time it gives up on it ([`Arms::provoked`]).
    pub fn answered(&mut self, s: usize) {
        let e = self.target[s];
        if e != Entity(0)
            && let Some(k) = (GIVEN_UP * s..GIVEN_UP * (s + 1)).find(|&k| self.given_up[k] == e)
        {
            self.set_mark(k, 0);
        }
    }

    /// Where slot `s` remembers giving up on `e`, while that counts.
    fn entry(&self, s: usize, e: Entity, now: u64) -> Option<usize> {
        (GIVEN_UP * s..GIVEN_UP * (s + 1)).find(|&k| self.given_up[k] == e && now < self.given_up_until[k])
    }

    fn mark(&self, k: usize) -> u32 {
        self.given_up_marks[k / GIVEN_UP] >> (4 * (k % GIVEN_UP)) & 0xF
    }

    fn set_mark(&mut self, k: usize, mark: u32) {
        let (m, at) = (&mut self.given_up_marks[k / GIVEN_UP], 4 * (k % GIVEN_UP));
        *m = *m & !(0xF << at) | mark << at;
    }
}

/// [`Arms::given_up_marks`]: a look since found it hidden.
const HIDDEN: u32 = 1;
/// It was taken back for a hit.
const RETAKEN: u32 = 2;
/// Given up on again after that.
const SPENT: u32 = 4;
const _: () = assert!(4 * GIVEN_UP <= 32, "four bits each in a slot's marks");

/// How many targets a slot remembers giving up on. Hidden ones need none of
/// it (a wary slot takes only targets in its line of fire, however many are
/// not); it keeps the slot off those that look clear and are blocked at the
/// muzzle: with two more of them than this, all nearer than one it can shoot,
/// it would go round them for ever.
pub const GIVEN_UP: usize = 8;

/// [`Arms::blocked`]: why a slot's line of fire is blocked.
pub mod blocked {
    /// It is not (or the slot has not tried).
    pub const NONE: u32 = 0;
    /// An ally the weapon's shots would hit is in the way, and it avoids
    /// allies.
    pub const ALLY: u32 = 1;
    /// The ground, or what stands on it as cover, is in the way, before the
    /// target.
    pub const GROUND: u32 = 2;
    /// The water's surface is in the way, before the target. No other place
    /// above it helps.
    pub const WATER: u32 = 3;
    /// No shot of the weapon's speed gets there.
    pub const REACH: u32 = 4;
    /// Its muzzle is where the weapon's shots cannot start: under the water,
    /// or, for one whose shots start in it, out of it. No enemy is
    /// worth stopping for there ([`Arms::muted`](super::Arms::muted)).
    pub const MEDIUM: u32 = 5;
}

/// [`Arms::arc`].
pub mod arc {
    /// The flat one (the first tried).
    pub const LOW: u32 = 0;
    /// The steep one: the ground is in the flat one's way.
    pub const HIGH: u32 = 1;
}

/// [`Arms::outcome`]: what a slot's last shot hit.
pub mod outcome {
    /// It has not fired.
    pub const NONE: u32 = 0;
    /// Its target unit; a shot that hits its target alone (no ray)
    /// always counts here.
    pub const TARGET: u32 = 1;
    /// Another enemy.
    pub const ENEMY: u32 = 2;
    /// An ally (only a weapon that collides with allies).
    pub const ALLY: u32 = 3;
    /// A unit of no allyteam, or cover (`ae_sdk::spatial::Cover`).
    pub const NEUTRAL: u32 = 4;
    /// The ground.
    pub const GROUND: u32 = 5;
    /// The water's surface.
    pub const WATER: u32 = 6;
    /// Nothing within its range: the shot is lost.
    pub const LOST: u32 = 7;
    /// It flew off (`ae_sdk::shots`): what it hits is its impact's to tell.
    pub const FLYING: u32 = 8;
    /// It is a beam: what it hits changes while it is on.
    pub const BEAM: u32 = 9;
}

/// The random value of shot `k` of slot `slot`'s firing in `tick` by
/// `entity` (`k` the shot's index in that firing): a stateless hash (the
/// splitmix64 finaliser, chained), so it depends on nothing but these, not
/// on the order shots are resolved in or the workers.
pub fn shot_hash(entity: Entity, tick: u64, slot: u32, k: u32) -> u64 {
    let mix = |mut h: u64| {
        h = h.wrapping_add(0x9e37_79b9_7f4a_7c15);
        h ^= h >> 30;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^ (h >> 31)
    };
    mix(mix(mix(entity.0) ^ tick) ^ ((slot as u64) << 32 | k as u64))
}

/// A point drawn uniformly over the ellipse of half-axes `h` and `v` (the
/// spread's horizontal and vertical half-angles, radians) from the hash
/// `hash` ([`shot_hash`]): `(horizontal, vertical)` angles. Two 24-bit
/// fractions of the hash (exact in f32) give the radius (`sqrt` of the
/// first, so the area is uniform) and the angle; all through
/// [`crate::math`], so the same bits everywhere.
pub fn spread(hash: u64, h: f32, v: f32) -> (f32, f32) {
    const UNIT: f32 = 1.0 / (1u32 << 24) as f32;
    let a = (hash >> 40) as f32 * UNIT;
    let b = ((hash >> 16) & 0xFF_FFFF) as f32 * UNIT;
    let r = crate::math::sqrt(a);
    let t = b * core::f32::consts::TAU;
    (r * crate::math::cos(t) * h, r * crate::math::sin(t) * v)
}

/// The direction `dir` (world: x, height, y) turned by the angles `h`
/// (toward its right for `h > 0`, level: seen from above, from +x toward +y
/// of the nav plane) and `v` (up, across it), radians, each under a quarter
/// turn, as a unit vector: the angles are measured across the aim, so a
/// spread is as wide on a steep shot as on a level one. A vertical `dir`'s
/// right is +y. `dir` need not be unit length but must not be zero.
pub fn turned(dir: [f32; 3], h: f32, v: f32) -> [f32; 3] {
    use crate::math::{cos, sin, sqrt};
    let unit = |d: [f32; 3]| {
        let len = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
        [d[0] / len, d[1] / len, d[2] / len]
    };
    let d = unit(dir);
    let flat = sqrt(d[0] * d[0] + d[2] * d[2]);
    let right = if flat > 1e-6 {
        [-d[2] / flat, 0.0, d[0] / flat]
    } else {
        [0.0, 0.0, 1.0]
    };
    // right × d: up, across the aim.
    let up = [
        right[1] * d[2] - right[2] * d[1],
        right[2] * d[0] - right[0] * d[2],
        right[0] * d[1] - right[1] * d[0],
    ];
    let (a, b) = (sin(h) / cos(h), sin(v) / cos(v));
    unit([
        d[0] + a * right[0] + b * up[0],
        d[1] + a * right[1] + b * up[1],
        d[2] + a * right[2] + b * up[2],
    ])
}

/// [`Explosion::flags`]: what an explosion may hurt and a shot may hit, by
/// how the row stands to its owner (a weapon's `collide` list in content).
/// The bits and the rule are `ae_abi::collide`'s, which `spatial:rays`
/// takes too (`ae_sdk::spatial::Ray::flags`): of the units of an
/// allyteam a ray stops only on those an explosion of the same mask may
/// hurt.
pub mod collide {
    pub use crate::abi::collide::{ALL, ALLY, ENEMY, GROUND, NEUTRAL, OWN, PROJECTILE, UNITS, WATER};

    /// A weapon's mask when content gives none.
    pub const DEFAULT: u32 = ENEMY | NEUTRAL | GROUND | WATER;

    /// The bit of `name` (`enemy`, `ally`, `own`, `neutral`, `ground`,
    /// `water`, `projectile`).
    pub fn bit(name: &str) -> Option<u32> {
        Some(match name {
            "enemy" => ENEMY,
            "ally" => ALLY,
            "own" => OWN,
            "neutral" => NEUTRAL,
            "ground" => GROUND,
            "water" => WATER,
            "projectile" => PROJECTILE,
            _ => return None,
        })
    }

    /// The bit that decides whether an explosion of `owner` (allyteam
    /// `owner_ally`) may hurt row `row` (allyteam `ally`): [`OWN`],
    /// [`ALLY`] or [`ENEMY`] (`ae_abi::collide::relation` for a row with
    /// an allyteam).
    pub fn relation(owner: crate::Entity, owner_ally: u32, row: crate::Entity, ally: u32) -> u32 {
        crate::abi::collide::relation(owner.0, owner_ally, row.0, Some(ally))
    }
}

/// Where a target is, as a weapon's `targets` list names it: bits.
pub mod domain {
    /// On land, or wading.
    pub const GROUND: u32 = 1;
    /// On the water.
    pub const SURFACE: u32 = 2;
    /// Under its surface.
    pub const UNDERWATER: u32 = 4;
    /// Flying.
    pub const AIR: u32 = 8;
    /// A shot in flight that can be shot down.
    pub const PROJECTILE: u32 = 16;
    /// Every unit that does not fly.
    pub const DEFAULT: u32 = GROUND | SURFACE | UNDERWATER;

    pub fn bit(name: &str) -> Option<u32> {
        Some(match name {
            "ground" => GROUND,
            "surface" => SURFACE,
            "underwater" => UNDERWATER,
            "air" => AIR,
            "projectile" => PROJECTILE,
            _ => return None,
        })
    }
}

/// [`Explosion::medium`]s: where its point is.
pub mod medium {
    /// On or near the ground (the default).
    pub const GROUND: u32 = 0;
    /// On or just above the water's surface.
    pub const WATER: u32 = 1;
    /// Below the water's surface.
    pub const UNDERWATER: u32 = 2;
    /// High above the ground.
    pub const AIR: u32 = 3;
    /// Media there are (an index into a weapon's effects by medium).
    pub const COUNT: usize = 4;

    /// The medium of a point `y` (world height, metres) over ground at
    /// `ground`, with the water's surface at `surface` (`None`: dry), for
    /// an explosion of `radius` metres: [`UNDERWATER`] below the surface,
    /// [`WATER`] within `max(radius, 1)` above it, [`AIR`] more than that
    /// above the ground, else [`GROUND`].
    pub fn of(y: f32, ground: f32, surface: Option<f32>, radius: f32) -> u32 {
        let near = if radius > 1.0 { radius } else { 1.0 };
        match surface {
            Some(s) if y < s => UNDERWATER,
            Some(s) if y - s <= near => WATER,
            _ if y - ground > near => AIR,
            _ => GROUND,
        }
    }
}

/// An explosion: where a shot ends, or a unit or a building that blows up.
/// The game's hit system hands each row the explosions that reach it
/// ([`UnitHooks::on_hit`], [`Reach`]): `direct` gets it in full whatever
/// the radius, every other row its sphere reaches a share by its falloff
/// ([`falloff`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Component)]
#[component(event)]
pub struct Explosion {
    /// Who fired it (for attribution only: it may be gone).
    pub owner: Entity,
    /// The entity hit directly (0: none): the shot's target, or the unit or
    /// cover a shot along a ray hit first.
    pub direct: Entity,
    /// The weapon (the `name_id` of its definition's name).
    pub weapon: u64,
    /// World nav x, world height (metres), nav y: where it goes off. As the
    /// `prepare` hook gets it, the target's aim point (an object's, as the
    /// game's targeting last saw it) or the point targeted; a shot along a
    /// ray then moves it to what the ray hits.
    pub point: [f32; 3],
    /// Metres; 0: it reaches `direct` alone.
    pub radius: f32,
    /// The fraction of the damage left at `radius` (linear falloff).
    pub edge: f32,
    /// How hard it pushes what it reaches away from its point, with the
    /// damage's falloff; the game's `on_hit` says what that does to a body
    /// (Skirmish: metres a second for one of 3 m radius, by a
    /// [`Push`](crate::nav::Push)).
    pub impulse: f32,
    pub damage: u32,
    /// The owner's allyteam.
    pub ally: u32,
    /// The owner's slot that fired it ([`Explosion::NO_SLOT`]: none did, it
    /// is the owner's death).
    pub slot: u32,
    /// Not 0: custom code handles it, the default handling skips it.
    pub handled: u32,
    /// The [`collide`] mask: whom it may hurt.
    pub flags: u32,
    /// Where its point is ([`medium`]).
    pub medium: u32,
    /// What the shot met there (`ae_sdk::spatial`'s `HIT_*`: a unit, the
    /// ground or the water's surface; `HIT_NONE`: no ray was cast).
    pub hit: u32,
    /// 0: it does all of its damage at once. Else it is one tick of a beam,
    /// the beam's `beam`th: its damage and impulse are a second's
    /// ([`tick_share`]).
    pub beam: u32,
}

impl Explosion {
    /// [`Explosion::slot`] of one that no slot fired: its owner's death.
    pub const NO_SLOT: u32 = u32::MAX;
}

/// What tick `n` (from 1) of something that does `a_second` a second does,
/// at `hz` ticks a second: whole numbers that add up to `a_second` over any
/// second.
pub fn tick_share(a_second: u32, n: u32, hz: u32) -> u32 {
    let by = |n: u32| a_second as u64 * n as u64 / hz as u64;
    (by(n) - by(n.saturating_sub(1))) as u32
}

/// The share of an explosion's damage that reaches a body whose surface
/// is `d` metres from its point (`d` 0: at or inside it): linear from 1
/// at the point to `edge` at `radius`, `None` at `radius` or beyond (an
/// explosion of radius 0 reaches no one this way: only its `direct`).
pub fn falloff(radius: f32, edge: f32, d: f32) -> Option<f32> {
    (d < radius).then(|| 1.0 - (1.0 - edge) * d / radius)
}

/// `damage` times the share `frac` that reaches, truncated toward zero,
/// and at least 1 for anything that reaches. A full share is `damage`
/// itself (no trip through f32, which holds integers exactly only to 2^24).
pub fn amount(damage: u32, frac: f32) -> u32 {
    if frac >= 1.0 {
        return damage.max(1);
    }
    ((damage as f32 * frac) as u32).max(1)
}

/// How far a sphere at `centre` of radius `r` is from `point`: from the
/// point to its surface, 0 inside it.
pub fn distance(point: [f32; 3], centre: [f32; 3], r: f32) -> f32 {
    let (dx, dy, dz) = (point[0] - centre[0], point[1] - centre[1], point[2] - centre[2]);
    let d = crate::math::sqrt(dx * dx + dy * dy + dz * dz) - r;
    if d > 0.0 { d } else { 0.0 }
}

/// An explosion that reaches a row, as [`UnitHooks::on_hit`] gets it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub x: Explosion,
    /// Its index in the tick's explosions (the order hits come in).
    pub index: u32,
    /// The share of its damage that reaches (1: the row it hits directly;
    /// else [`falloff`]).
    pub frac: f32,
}

impl Hit {
    /// The damage that reaches ([`amount`]; of a beam's tick, in a second:
    /// [`Explosion::beam`]).
    pub fn amount(&self) -> u32 {
        amount(self.x.damage, self.frac)
    }
}

/// Side of [`Reach`]'s cells, metres.
pub const BLAST_CELL: f32 = 64.0;

/// A tick's explosions by the rows they reach, for a system over the rows
/// that can be hit: each explosion by the entity it hits directly, and
/// each with a radius that no custom code handles (`handled` 0) in every
/// [`BLAST_CELL`] cell its sphere's square touches. A row then looks up
/// the cells its own sphere's square touches ([`Reach::hits`]).
pub struct Reach<'a> {
    all: &'a [Explosion],
    /// (direct, index), ascending.
    direct: Vec<(u64, u32)>,
    /// (cell key, index), ascending: a row of cells is one run.
    cells: Vec<(u64, u32)>,
}

impl<'a> Reach<'a> {
    pub fn new(all: &'a [Explosion]) -> Self {
        let mut direct: Vec<(u64, u32)> = all
            .iter()
            .enumerate()
            .filter(|(_, x)| x.direct != Entity(0))
            .map(|(k, x)| (x.direct.0, k as u32))
            .collect();
        direct.sort_unstable();
        let mut cells = Vec::new();
        for (k, x) in all.iter().enumerate() {
            if x.handled != 0 || x.radius <= 0.0 {
                continue;
            }
            let (x0, x1, y0, y1) = Self::span(x.point[0], x.point[2], x.radius);
            for cy in y0..=y1 {
                for cx in x0..=x1 {
                    cells.push((Self::key(cx, cy), k as u32));
                }
            }
        }
        cells.sort_unstable();
        Reach { all, direct, cells }
    }

    fn cell(v: f32) -> u32 {
        // Offset so that the order of cells is the order of coordinates
        // (20 bits: ±33,000 km), as Skirmish's `Near`.
        ((crate::math::floor(v / BLAST_CELL) as i32).wrapping_add(1 << 19) as u32) & 0xF_FFFF
    }

    fn key(cx: u32, cy: u32) -> u64 {
        (cy as u64) << 20 | cx as u64
    }

    /// The cells `(x0, x1, y0, y1)` a square of half side `r` around
    /// `(x, y)` touches, padded so that rounding never drops one.
    fn span(x: f32, y: f32, r: f32) -> (u32, u32, u32, u32) {
        let pad = r * 1.001 + 0.01;
        (
            Self::cell(x - pad),
            Self::cell(x + pad),
            Self::cell(y - pad),
            Self::cell(y + pad),
        )
    }

    /// Into `out` (cleared first), in event order: every explosion that
    /// hits `e` (of allyteam `ally`) directly, in full, whatever its
    /// `handled` and mask (the hooks decide); then, merged in, every
    /// explosion that does not, has a radius, is not handled, may hurt `e`
    /// ([`Explosion::flags`], [`collide::relation`]) and reaches the
    /// sphere at `centre` (world nav x, height, nav y) of radius `r`, with
    /// its [`falloff`].
    pub fn hits(&self, e: Entity, ally: u32, centre: [f32; 3], r: f32, out: &mut Vec<Hit>) {
        self.find(e, Some(ally), centre, r, |p| distance(p, centre, r), out);
    }

    /// [`Reach::hits`] for what is of no allyteam ([`collide::NEUTRAL`]) and
    /// not a sphere: `off` is how far a point is from it, and `r` around
    /// `centre` holds it across the nav plane.
    pub fn hits_neutral(&self, e: Entity, centre: [f32; 3], r: f32, off: impl Fn([f32; 3]) -> f32, out: &mut Vec<Hit>) {
        self.find(e, None, centre, r, off, out);
    }

    fn find(
        &self,
        e: Entity,
        ally: Option<u32>,
        centre: [f32; 3],
        r: f32,
        off: impl Fn([f32; 3]) -> f32,
        out: &mut Vec<Hit>,
    ) {
        out.clear();
        let from = self.direct.partition_point(|h| h.0 < e.0);
        for &(_, k) in self.direct[from..].iter().take_while(|h| h.0 == e.0) {
            out.push(Hit {
                x: self.all[k as usize],
                index: k,
                frac: 1.0,
            });
        }
        if self.cells.is_empty() {
            return;
        }
        let direct = out.len();
        let (x0, x1, y0, y1) = Self::span(centre[0], centre[2], r);
        for cy in y0..=y1 {
            let (lo, hi) = (Self::key(x0, cy), Self::key(x1, cy));
            let at = self.cells.partition_point(|c| c.0 < lo);
            for &(_, k) in self.cells[at..].iter().take_while(|c| c.0 <= hi) {
                let x = &self.all[k as usize];
                let relation = crate::abi::collide::relation(x.owner.0, x.ally, e.0, ally);
                if x.direct == e || x.flags & relation == 0 {
                    continue;
                }
                // In several cells both squares touch: taken once.
                if out[direct..].iter().any(|h| h.index == k) {
                    continue;
                }
                if let Some(frac) = falloff(x.radius, x.edge, off(x.point)) {
                    out.push(Hit { x: *x, index: k, frac });
                }
            }
        }
        if out.len() > 1 {
            out.sort_unstable_by_key(|h| h.index);
        }
    }
}

/// A unit's fire state and movement flags, set by its player's commands.
/// All zeros: [`Stance::AT_WILL`], no flags.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Component)]
pub struct Stance {
    /// [`Stance::AT_WILL`], [`Stance::RETURN`] or [`Stance::HOLD`].
    pub fire: u32,
    /// [`Stance::STAND_OFF`], [`Stance::CLOSE_IN`] (nothing acts on them
    /// yet), [`Stance::HOLD_POSITION`] (the unit does not move for a clear
    /// line of fire).
    pub flags: u32,
}

impl Stance {
    /// Targets chosen on its own (the nearest enemy in range).
    pub const AT_WILL: u32 = 0;
    /// Only the unit [`Attacked`] names (the latest tick's attacker), while in
    /// range.
    pub const RETURN: u32 = 1;
    /// No target chosen on its own.
    pub const HOLD: u32 = 2;
    pub const STAND_OFF: u32 = 1;
    pub const CLOSE_IN: u32 = 2;
    pub const HOLD_POSITION: u32 = 4;
}

/// How a unit keeps its distance from what it engages (`orders` reads it),
/// from the [`UnitHooks::engage`] hook or a game system: [`Engage::HOLD_AT`]
/// and [`Engage::CLOSE_TO`] stop within `a` metres, with enemies looked
/// for out to `b`; [`Engage::KITE`] does too, and backs off, shooting, from
/// enemies that come near whose `reach` is less than its own `a`. All
/// zeros: [`Engage::NONE`], it engages nothing on its way.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Component)]
pub struct Engage {
    pub mode: u32,
    pub a: f32,
    pub b: f32,
    /// How long a slot whose line of fire is blocked keeps its target,
    /// seconds, before it gives up on it ([`Arms::give_up`]); 0: at once.
    pub patience: f32,
    /// How far from its place a unit with no orders may go for a clear
    /// line, metres (0: it does not move for one).
    pub leash: f32,
    /// How far the farthest-reaching of its slots shoots, metres: what those
    /// that kite it keep out of.
    pub reach: f32,
}

impl Engage {
    pub const NONE: u32 = 0;
    pub const HOLD_AT: u32 = 1;
    pub const CLOSE_TO: u32 = 2;
    pub const KITE: u32 = 3;
}

/// Who last hit the unit (an enemy) and when (`by` 0: nobody yet).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Component)]
pub struct Attacked {
    pub by: Entity,
    /// The tick (the sim's `run.tick()`).
    pub at: u64,
}

/// A row as a hook sees it: the calling system's `run` (only the terms it
/// declares can be reached) and the row.
#[derive(Clone, Copy)]
pub struct Ctx<'a> {
    pub run: &'a Run,
    pub row: usize,
    pub entity: Entity,
}

/// The hooks a game's weapon systems call for a unit, synchronously, from
/// the system that does the thing; a hook writes only what that system
/// declares. A row's [`Arms`] comes as an argument (its system holds the
/// column: do not take it through `ctx.run` again). Every hook has a
/// default, so a plain unit defines none.
pub trait UnitHooks {
    /// Slot `slot`, aimed at its target and off cooldown, may fire
    /// (default: yes).
    fn can_fire(&self, _ctx: Ctx, _arms: &Arms, _slot: usize) -> bool {
        true
    }

    /// Slot `slot` is about to fire `explosion` (its weapon's, on the slot's
    /// target): the hook may change it (retarget it: a shot along a ray
    /// aims at its `point` and collides with its `flags`; mark it
    /// `handled`; default: nothing). Called before the line of fire is
    /// checked, so on every tick a blocked slot tries: the shot may not
    /// follow. What a shot costs goes in [`UnitHooks::fire`].
    fn prepare(&self, _ctx: Ctx, _arms: &Arms, _slot: usize, _explosion: &mut Explosion) {}

    /// Slot `slot` has fired, once a shot (a beam: each time it comes on or is
    /// kept on): ammunition, resources, the next
    /// barrel (default: nothing). `arms` has the shot in it already
    /// (`shots`, `outcome`, `cooldown`), and the hook may change it.
    fn fire(&self, _ctx: Ctx, _arms: &mut Arms, _slot: usize) {}

    /// The explosions that reach the row this tick, in event order, each
    /// with the share of its damage that reaches ([`Reach::hits`]; default:
    /// nothing happens).
    fn on_hit(&self, _ctx: Ctx, _hits: &[Hit]) {}

    /// How the unit keeps its distance (default: [`Engage::NONE`]).
    fn engage(&self, _ctx: Ctx, _arms: &Arms) -> Engage {
        Engage::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blast(owner: u64, ally: u32, point: [f32; 3], radius: f32) -> Explosion {
        Explosion {
            owner: Entity(owner),
            weapon: 7,
            point,
            radius,
            edge: 0.5,
            damage: 100,
            ally,
            flags: collide::DEFAULT,
            ..Explosion::default()
        }
    }

    #[test]
    fn a_block_waits_while_the_slot_shoots_at_a_shot() {
        let mut a = Arms::default();
        a.set_object(1, Entity(7), [0.0; 3]);
        a.block(1, blocked::GROUND, 10);
        assert_eq!(a.blocked_for(1, 14), Some(4));
        for _ in 15..=20 {
            a.set_shot(1, Entity(8), [0.0; 3]);
            a.hold_block(1);
        }
        assert!(a.at_shot(1) && !a.at_shot(0));
        assert_eq!(a.blocked_for(1, 20), Some(4));
        // Back to the unit: the block goes on.
        a.set_object(1, Entity(7), [0.0; 3]);
        a.block(1, blocked::GROUND, 21);
        assert!(!a.at_shot(1));
        assert_eq!(a.blocked_for(1, 22), Some(6));
        // One that is not blocked has nothing to wait.
        a.unblock(1);
        a.hold_block(1);
        assert_eq!((a.blocked_for(1, 23), a.blocked_at[1]), (None, 0));
    }

    #[test]
    fn a_beam_stays_the_same_while_it_is_fired_again_in_time() {
        let mut a = Arms::default();
        assert!(!a.beam_on(0, 0) && !a.beam_was_on(0, 0));
        assert!(a.beam(0, 10, 5));
        assert!(a.beam_on(0, 14) && !a.beam_on(0, 15) && a.beam_was_on(0, 15));
        // On the tick it would go off: the same one.
        assert!(!a.beam(0, 15, 5));
        assert_eq!((a.beam_from[0], a.beam_until[0]), (10, 20));
        // A tick late: another.
        assert!(a.beam(0, 21, 5));
        assert_eq!(a.beam_from[0], 21);
        a.beam_off(0);
        assert!(!a.beam_on(0, 22) && !a.beam_was_on(0, 22));
    }

    #[test]
    fn a_seconds_damage_comes_in_whole_numbers() {
        for a_second in [0, 1, 7, 30, 55, 1000] {
            for from in [1, 17] {
                let sum: u32 = (from..from + 30).map(|n| tick_share(a_second, n, 30)).sum();
                assert_eq!(sum, a_second);
            }
        }
        assert_eq!((1..=4).map(|n| tick_share(45, n, 30)).collect::<Vec<_>>(), [1, 2, 1, 2]);
    }

    #[test]
    fn falloff_is_linear_to_the_edge_and_truncates() {
        // At the point (or inside the body): all of it.
        assert_eq!(falloff(6.0, 0.3, 0.0), Some(1.0));
        // Half way: half way from 1 to the edge.
        assert_eq!(falloff(6.0, 0.3, 3.0), Some(1.0 - 0.7 * 0.5));
        // Just inside the radius: about the edge; at it, nothing.
        assert!((falloff(6.0, 0.3, 5.999).unwrap() - 0.3).abs() < 1e-3);
        assert_eq!(falloff(6.0, 0.3, 6.0), None);
        assert_eq!(falloff(6.0, 0.3, 7.0), None);
        // An edge of 1: no falloff; radius 0 reaches no one.
        assert_eq!(falloff(6.0, 1.0, 5.0), Some(1.0));
        assert_eq!(falloff(0.0, 1.0, 0.0), None);
        // Truncated toward zero, at least 1.
        assert_eq!(amount(60, 0.645), 38);
        assert_eq!(amount(60, 0.999), 59);
        assert_eq!(amount(60, 1.0), 60);
        assert_eq!(amount(3, 0.1), 1);
        // The body's surface: inside it is 0.
        assert_eq!(distance([0.0, 0.0, 0.0], [5.0, 0.0, 0.0], 2.0), 3.0);
        assert_eq!(distance([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 2.0), 0.0);
    }

    #[test]
    fn the_collide_mask_picks_whom_a_blast_hurts() {
        let (owner, friend, foe) = (Entity(1), Entity(2), Entity(3));
        assert_eq!(collide::relation(owner, 0, owner, 0), collide::OWN);
        assert_eq!(collide::relation(owner, 0, friend, 0), collide::ALLY);
        assert_eq!(collide::relation(owner, 0, foe, 1), collide::ENEMY);
        assert_eq!(collide::bit("ally"), Some(collide::ALLY));
        assert_eq!(collide::bit("allies"), None);
        // Owner 1 of allyteam 0 at the origin; rows 2 (ally) and 3 (enemy)
        // beside it, and the owner itself.
        let at = [0.0, 0.0, 0.0];
        let hurt = |flags: u32| -> Vec<u64> {
            let all = [Explosion {
                flags,
                ..blast(1, 0, at, 6.0)
            }];
            let reach = Reach::new(&all);
            let mut out = Vec::new();
            [(owner, 0), (friend, 0), (foe, 1)]
                .into_iter()
                .filter(|&(e, ally)| {
                    reach.hits(e, ally, [1.0, 0.0, 0.0], 1.0, &mut out);
                    !out.is_empty()
                })
                .map(|(e, _)| e.0)
                .collect()
        };
        assert_eq!(hurt(collide::DEFAULT), [3]);
        assert_eq!(hurt(collide::ENEMY | collide::ALLY), [2, 3]);
        assert_eq!(hurt(collide::OWN), [1]);
        assert_eq!(hurt(collide::GROUND), Vec::<u64>::new());
    }

    #[test]
    fn a_blast_on_a_cell_border_reaches_both_cells_once() {
        // On the border x = 64 between two cells, radius 6: rows 2 m to
        // either side are reached, each once; one 10 m off is not.
        let all = [
            blast(1, 0, [64.0, 0.0, 10.0], 6.0),
            // Direct on row 5, which is also in its sphere: once, in full.
            Explosion {
                direct: Entity(5),
                ..blast(1, 0, [61.0, 0.0, 10.0], 6.0)
            },
            // Radius 0 and handled ones reach no one but their direct.
            blast(1, 0, [64.0, 0.0, 10.0], 0.0),
            Explosion {
                handled: 1,
                ..blast(1, 0, [64.0, 0.0, 10.0], 6.0)
            },
        ];
        let reach = Reach::new(&all);
        let mut out = Vec::new();
        let hits = |e: u64, x: f32, out: &mut Vec<Hit>| -> Vec<(u32, f32)> {
            reach.hits(Entity(e), 1, [x, 0.0, 10.0], 1.0, out);
            out.iter().map(|h| (h.index, h.frac)).collect()
        };
        // 1 m from the point to its surface (2 m less its radius 1).
        let near = falloff(6.0, 0.5, 1.0).unwrap();
        assert_eq!(hits(4, 62.0, &mut out), [(0, near), (1, 1.0)]);
        assert_eq!(hits(6, 66.0, &mut out)[0], (0, near));
        assert_eq!(hits(6, 66.0, &mut out).len(), 2);
        assert_eq!(hits(5, 63.0, &mut out), [(0, 1.0), (1, 1.0)]);
        assert_eq!(hits(7, 74.0, &mut out), []);
        // Event order, direct and splash merged.
        let all = [
            blast(1, 0, [0.0, 0.0, 0.0], 6.0),
            Explosion {
                direct: Entity(9),
                ..blast(1, 0, [100.0, 0.0, 0.0], 0.0)
            },
        ];
        let reach = Reach::new(&all);
        reach.hits(Entity(9), 1, [0.5, 0.0, 0.0], 1.0, &mut out);
        assert_eq!(out.iter().map(|h| h.index).collect::<Vec<_>>(), [0, 1]);
        assert_eq!(out[1].amount(), 100);
    }

    #[test]
    fn the_relation_is_the_abi_rule() {
        // The SDK's (a row of an allyteam) and the ABI's agree; a row of
        // none is neutral.
        for (owner, oa, row, ra) in [(1, 0, 1, 0), (1, 0, 2, 0), (1, 0, 3, 1), (1, 5, 1, 4)] {
            assert_eq!(
                collide::relation(Entity(owner), oa, Entity(row), ra),
                crate::abi::collide::relation(owner, oa, row, Some(ra))
            );
        }
        assert_eq!(crate::abi::collide::relation(1, 0, 2, None), collide::NEUTRAL);
        assert_eq!(collide::ALL, 127);
    }

    #[test]
    fn shot_hashes_are_stateless_and_spread_fills_its_ellipse() {
        let h = shot_hash(Entity(0x1_0000_0007), 1234, 1, 0);
        assert_eq!(h, shot_hash(Entity(0x1_0000_0007), 1234, 1, 0));
        // Each input moves it.
        for other in [
            shot_hash(Entity(0x1_0000_0008), 1234, 1, 0),
            shot_hash(Entity(0x1_0000_0007), 1235, 1, 0),
            shot_hash(Entity(0x1_0000_0007), 1234, 2, 0),
            shot_hash(Entity(0x1_0000_0007), 1234, 1, 1),
        ] {
            assert_ne!(h, other);
        }
        assert_eq!(spread(h, 0.0, 0.0), (0.0, 0.0));
        // Uniform over the ellipse of half-axes 0.02 and 0.01: inside it,
        // a quarter in each quadrant, a quarter inside the half-size one,
        // the mean at the centre.
        let (hx, vy) = (0.02f32, 0.01f32);
        let n = 40_000u32;
        let (mut quadrant, mut inner, mut sum) = ([0u32; 4], 0u32, (0.0f64, 0.0f64));
        for k in 0..n {
            let (x, y) = spread(shot_hash(Entity(7 + k as u64 / 100), k as u64, k % 4, k % 3), hx, vy);
            let e = (x / hx) * (x / hx) + (y / vy) * (y / vy);
            assert!(e <= 1.0 + 1e-5, "{x} {y} outside");
            quadrant[(x >= 0.0) as usize * 2 + (y >= 0.0) as usize] += 1;
            inner += (e <= 0.25) as u32;
            sum = (sum.0 + (x / hx) as f64, sum.1 + (y / vy) as f64);
        }
        let near = |count: u32, share: f64| ((count as f64 / n as f64) - share).abs() < 0.01;
        assert!(quadrant.iter().all(|&q| near(q, 0.25)), "{quadrant:?}");
        assert!(near(inner, 0.25), "{inner} of {n} inside half size");
        assert!(
            (sum.0 / n as f64).abs() < 0.01 && (sum.1 / n as f64).abs() < 0.01,
            "{sum:?}"
        );
    }

    #[test]
    fn turned_directions_keep_their_length_and_angle() {
        let d = turned([3.0, 0.0, 4.0], 0.0, 0.0);
        assert!((d[0] - 0.6).abs() < 1e-6 && d[1].abs() < 1e-6 && (d[2] - 0.8).abs() < 1e-6);
        // Turned and raised by small angles: unit length, that far off.
        let base = [0.6f32, 0.0, 0.8];
        let t = turned(base, 0.02, 0.01);
        let len = crate::math::sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
        assert!((len - 1.0).abs() < 1e-6);
        let cos = base[0] * t[0] + base[1] * t[1] + base[2] * t[2];
        let want = crate::math::cos(0.02) * crate::math::cos(0.01);
        assert!((cos - want).abs() < 1e-6, "{cos} vs {want}");
        assert!((crate::math::asin(t[1]) - 0.01).abs() < 1e-5);
        // Straight up: no NaN.
        let up = turned([0.0, 2.0, 0.0], 0.1, -0.1);
        assert!(up.iter().all(|v| v.is_finite()) && up[1] > 0.99);
    }

    #[test]
    fn a_turn_is_as_wide_on_a_steep_aim() {
        // The angle off the aim is the one asked for, whatever its slope,
        // to either side and up or down.
        for dir in [[1.0f32, 0.0, 0.0], [0.5, -1.0, 0.3], [-0.2, 3.0, 0.1], [0.0, -1.0, 0.0]] {
            let straight = turned(dir, 0.0, 0.0);
            for (h, v) in [(0.02f32, 0.0f32), (-0.02, 0.0), (0.0, 0.02), (0.0, -0.02)] {
                let t = turned(dir, h, v);
                let across = [t[0] - straight[0], t[1] - straight[1], t[2] - straight[2]];
                let chord = crate::math::sqrt(across.iter().map(|c| c * c).sum::<f32>());
                assert!((chord - 0.02).abs() < 1e-5, "{dir:?} by {h}, {v}: {chord}");
            }
        }
    }

    #[test]
    fn a_block_lasts_across_reasons_and_targets_until_cleared() {
        let mut a = Arms::default();
        a.set_object(1, Entity(9), [1.0, 2.0, 3.0]);
        assert_eq!(a.blocked_for(1, 100), None);
        a.block(1, blocked::ALLY, 100);
        assert_eq!(a.blocked_for(1, 100), Some(0));
        // Time counts whether or not it tries; another reason goes on.
        assert_eq!(a.blocked_for(1, 107), Some(7));
        a.block(1, blocked::GROUND, 110);
        assert_eq!((a.blocked[1], a.blocked_for(1, 110)), (blocked::GROUND, Some(10)));
        // Another target does not restart it; no target does.
        a.set_object(1, Entity(8), [1.0, 2.0, 3.0]);
        a.block(1, blocked::GROUND, 115);
        assert_eq!(a.blocked_for(1, 115), Some(15));
        a.clear(1);
        assert_eq!((a.blocked[1], a.blocked_for(1, 120)), (blocked::NONE, None));
    }

    #[test]
    fn a_slot_is_wary_after_giving_up_and_while_it_fires() {
        let mut a = Arms::default();
        a.stay_wary(1, 10, 500);
        assert!(!a.wary(1, 10), "only giving up makes it wary");
        a.set_object(1, Entity(9), [0.0; 3]);
        a.give_up(1, 100);
        assert!(a.wary(1, 99) && !a.wary(1, 100) && !a.wary(0, 50));
        a.stay_wary(1, 50, 60);
        assert!(a.wary(1, 99), "a shot never shortens it");
        a.stay_wary(1, 99, 200);
        assert!(a.wary(1, 199) && !a.wary(1, 200), "a shot keeps it so");
        assert!(!a.gave_up_on(1, Entity(9), 100), "not the target's time");
        a.stay_wary(1, 200, 300);
        assert!(!a.wary(1, 200), "a shot after it does not");
    }

    #[test]
    fn a_slot_gives_up_on_targets_for_a_while() {
        let mut a = Arms::default();
        a.set_object(1, Entity(9), [1.0, 2.0, 3.0]);
        a.block(1, blocked::GROUND, 100);
        a.give_up(1, 200);
        assert_eq!((a.target_kind[1], a.blocked[1]), (target::NONE, blocked::NONE));
        assert!(a.gave_up_on(1, Entity(9), 199) && !a.gave_up_on(1, Entity(9), 200));
        // Another slot, another entity, and no entity: not given up on.
        assert!(!a.gave_up_on(0, Entity(9), 150) && !a.gave_up_on(1, Entity(8), 150));
        assert!(!a.gave_up_on(1, Entity(0), 150));
        // It remembers GIVEN_UP of them; one more drops the soonest over.
        for k in 1..GIVEN_UP as u64 {
            a.set_object(1, Entity(9 + k), [0.0; 3]);
            a.give_up(1, 200 + k);
        }
        assert!((0..GIVEN_UP as u64).all(|k| a.gave_up_on(1, Entity(9 + k), 150)));
        // Again: the same entry, not a second.
        a.set_object(1, Entity(9), [0.0; 3]);
        a.give_up(1, 300);
        assert!((0..GIVEN_UP as u64).all(|k| a.gave_up_on(1, Entity(9 + k), 150)));
        a.set_object(1, Entity(99), [0.0; 3]);
        a.give_up(1, 300);
        assert!(a.gave_up_on(1, Entity(99), 250) && a.gave_up_on(1, Entity(9), 250));
        assert!(!a.gave_up_on(1, Entity(10), 150) && a.gave_up_on(1, Entity(11), 150));
        // A point target has nothing to remember.
        a.set_point(2, [1.0; 3]);
        a.give_up(2, 300);
        assert_eq!(a.given_up[2 * GIVEN_UP..], [Entity(0); GIVEN_UP * (SLOTS - 2)]);
    }

    #[test]
    fn a_target_given_up_on_comes_back_into_the_open_or_for_a_hit() {
        let e = Entity(9);
        let mut a = Arms::default();
        let give_up = |a: &mut Arms, until| {
            a.set_object(1, e, [0.0; 3]);
            a.give_up(1, until);
        };
        give_up(&mut a, 200);
        assert_eq!(a.given_up_by(1, 100).collect::<Vec<_>>(), [e]);
        // Clear all along: what blocked it looks do not see.
        assert!(!a.sighted(1, e, true, 100));
        // Hidden, then in the open.
        assert!(!a.sighted(1, e, false, 110) && a.gave_up_on(1, e, 110));
        assert!(a.sighted(1, e, true, 120) && !a.gave_up_on(1, e, 120));
        // One not given up on: as the look found it.
        assert!(a.sighted(1, Entity(8), true, 120) && !a.sighted(1, Entity(8), false, 120));
        // Given up on again it must hide again first.
        give_up(&mut a, 300);
        assert!(!a.sighted(1, e, true, 210));
        // For a hit once, not after it is given up on again.
        assert!(!a.provoked(0, e, 210) && !a.provoked(1, Entity(8), 210));
        assert!(a.provoked(1, e, 210) && !a.gave_up_on(1, e, 210));
        give_up(&mut a, 400);
        assert!(!a.provoked(1, e, 310) && a.gave_up_on(1, e, 310));
        // Into the open still counts; and the next time a hit does again.
        assert!(!a.sighted(1, e, false, 320) && a.sighted(1, e, true, 330));
        give_up(&mut a, 600);
        assert!(a.provoked(1, e, 500));
        // Shot at since: the hit that brought it back is not held against it.
        a.set_object(1, e, [0.0; 3]);
        a.answered(1);
        a.give_up(1, 900);
        assert!(a.provoked(1, e, 700));
    }

    #[test]
    fn media_by_height_and_water() {
        use medium::*;
        // Dry: within max(radius, 1) of the ground, or above it.
        assert_eq!(of(10.5, 10.0, None, 0.0), GROUND);
        assert_eq!(of(11.5, 10.0, None, 0.0), AIR);
        assert_eq!(of(15.0, 10.0, None, 6.0), GROUND);
        assert_eq!(of(16.5, 10.0, None, 6.0), AIR);
        // Wet: below the surface, at it, or high above it.
        assert_eq!(of(4.0, 0.0, Some(5.0), 0.0), UNDERWATER);
        assert_eq!(of(5.5, 0.0, Some(5.0), 0.0), WATER);
        assert_eq!(of(8.0, 0.0, Some(5.0), 0.0), AIR);
    }
}
