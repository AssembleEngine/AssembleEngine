//! Skirmish's unit hooks (`ae_sdk::weapons::UnitHooks`): one kind,
//! [`Standard`], for every unit and building ([`hooks`]); per-def dispatch
//! comes with a second kind. It fires whenever `fire` lets it (the
//! defaults), holds at 0.9 of its first weapon's range
//! ([`Standard::engage`]) and takes each hit's share of the damage less its armour
//! ([`Standard::on_hit`]).

use crate::{
    ACQUIRE, Aloft, Armor, BEAM_FELT, BEAM_SHOWN, BLOW_BEAM, BLOW_BLAST, BLOW_SHOT, Blow, HOLD_WITHIN, Health, LEASH,
    PATIENCE, SHIP, SUBMARINE, beam_shows, damage, data, effect, names,
};
use ae_sdk::aim::Orientation;
use ae_sdk::anim::Layers;
use ae_sdk::fx;
use ae_sdk::life::{self, Dying};
use ae_sdk::nav::{Body, NavAgent, Position, Push, Team};
use ae_sdk::script::{Callins, callin};
use ae_sdk::weapons::{Arms, Attacked, Ctx, Engage, Explosion, Hit, UnitHooks, collide, medium, tick_share};
use ae_sdk::{Entity, add, emit};

/// The hooks of the row's kind (one for now).
pub fn hooks() -> &'static dyn UnitHooks {
    &Standard
}

/// Every unit and building.
pub struct Standard;

impl UnitHooks for Standard {
    /// Hold at 0.9 of slot 0's reach; attack-moves look for enemies out to
    /// [`ACQUIRE`] times it. A target out of the line of fire is kept for
    /// [`PATIENCE`] (`fire` doubles it while the unit is on its way to a
    /// clear one); with no orders the unit goes up to [`LEASH`] for one. All
    /// kite but ships and submarines: whom, their reaches say (`orders`). A
    /// long hull that glides astern as it fires looks pushed by its own guns.
    ///
    /// The calling system (`engage`) declares `get(NavAgent)`.
    fn engage(&self, ctx: Ctx, arms: &Arms) -> Engage {
        if arms.count == 0 {
            return Engage::default();
        }
        let range = data::reach(arms, 0);
        let class = ctx.run.get_of::<NavAgent>(ctx.entity).map(|n| n.profile as usize);
        Engage {
            mode: match class {
                Some(SHIP | SUBMARINE) => Engage::HOLD_AT,
                _ => Engage::KITE,
            },
            a: range * HOLD_WITHIN,
            b: range * ACQUIRE,
            patience: PATIENCE,
            leash: LEASH,
            reach: (1..(arms.count as usize).min(ae_sdk::weapons::SLOTS))
                .map(|s| data::reach(arms, s))
                .fold(range, f32::max),
        }
    }

    /// The hits that reach the row ([`Hit`]s) that no custom code handles
    /// (`handled` 0) and that may hurt it (each explosion's collide mask:
    /// enemies by default): each does its share of the damage
    /// (`Hit::amount`: the damage times its falloff, truncated, at least 1)
    /// less the row's [`Armor`] (at least 1); the tick's first hit by
    /// (allyteam, amount, weapon, owner) shows its weapon's impact, and the
    /// first such from an enemy that lives (a shell may land after its
    /// shooter died) is recorded ([`Attacked`]). A unit that is not dying shows
    /// the impact at its chest and gets `HIT`, and `HURT` when little health is
    /// left ([`damage`](mod@damage)), and is pushed away from each hit's point by
    /// its impulse ([`mass`]); a unit or a building at 0 health is
    /// killed (`life::kill`: its death script runs, with the [`Blow`] that did
    /// it). A dying one only loses health. A beam's hit
    /// (`Explosion::beam`) is a second's damage less the armour, of which
    /// the tick does its share; it shows every [`BEAM_SHOWN`] and gives `HIT`
    /// every [`BEAM_FELT`]. A death's blast (`Explosion::NO_SLOT`) shows no
    /// impact: it is one fireball, not one on each it reaches.
    ///
    /// The calling system (`on_hit`) declares `read(Team, Position, Body,
    /// Ground, Armor)`, `write(Health, Callins, Attacked)` and `get(Layers,
    /// Orientation, Dying, BoneId, BoneAnim, Position, Aloft)` and `emits(Push)`.
    fn on_hit(&self, ctx: Ctx, hits: &[Hit]) {
        let (run, i, e) = (ctx.run, ctx.row, ctx.entity);
        let ally = run.read::<Team>()[i].ally;
        let armor = run.read::<Armor>()[i].value;
        let (p, b) = (run.read::<Position>()[i], run.read::<Body>()[i]);
        let mut push = [0.0f32; 2];
        // The hits: their total, the first by (allyteam, amount, weapon,
        // owner), whose weapon shows its impact, and the first from an
        // enemy that lives, who is recorded.
        let lives = |e: Entity| run.get_of::<Position>(e).is_some() && run.get_of::<Dying>(e).is_none();
        let mut total = 0u32;
        // A beam hits every tick: it shows and is felt only now and then.
        let (mut hurt, mut felt) = (false, false);
        let mut first: Option<(u32, u32, u64, u64)> = None;
        let mut enemy: Option<(u32, u32, u64, u64)> = None;
        // What the hardest did this tick (the first of equals).
        let mut hardest: Option<(u32, &Hit)> = None;
        for h in hits {
            let x = &h.x;
            if x.handled != 0 || x.flags & collide::relation(x.owner, x.ally, e, ally) == 0 {
                continue;
            }
            let amount = h.amount().saturating_sub(armor).max(1);
            // A beam's is a second's, less the armour once.
            let done = match x.beam {
                0 => amount,
                n => tick_share(amount, n, ae_sdk::tick_hz()),
            };
            total = total.saturating_add(done);
            if x.impulse > 0.0 {
                let by = match x.beam {
                    0 => x.impulse,
                    _ => x.impulse / ae_sdk::tick_hz() as f32,
                };
                let ([dx, dy], by) = (away(x, &p), by * h.frac / mass(b.radius));
                push = [push[0] + dx * by, push[1] + dy * by];
            }
            if hardest.is_none_or(|(most, _)| done > most) {
                hardest = Some((done, h));
            }
            (hurt, felt) = (true, felt | beam_shows(x.beam, BEAM_FELT));
            let k = (x.ally, amount, x.weapon, x.owner.0);
            if x.slot != Explosion::NO_SLOT && beam_shows(x.beam, BEAM_SHOWN) && first.is_none_or(|f| k < f) {
                first = Some(k);
            }
            if x.ally != ally && enemy.is_none_or(|f| k < f) && lives(x.owner) {
                enemy = Some(k);
            }
        }
        if !hurt {
            return;
        }
        let tick = run.tick();
        let health = &mut run.write::<Health>()[i];
        let had = *health;
        health.hp = had.hp.saturating_sub(total);
        let hp = health.hp;
        if let Some((.., owner)) = enemy {
            run.write::<Attacked>()[i] = Attacked {
                by: Entity(owner),
                at: tick,
            };
        }
        if run.get_of::<Dying>(e).is_some() {
            return;
        }
        // (Nav has no unit of a building or an aircraft, nor of one it kills.)
        if hp > 0 && push != [0.0; 2] {
            let [vx, vy] = push;
            emit(&Push { entity: e, vx, vy });
        }
        // (In the water a blast shows only where it goes off, `blasts`: a splash by
        // a ship and a fireball on it would be two hits.)
        let wet = run.get_of::<Aloft>(e).is_none() && crate::flight::water_at(p.x, p.y).1.is_some();
        let effect = first
            .map(|(_, _, weapon, _)| &data::weapon(weapon).explosion)
            .filter(|x| !(wet && x.radius > 0.0))
            .and_then(|x| x.effect(medium::GROUND));
        let dir = first.map_or([0.0; 3], |f| effect::came(run, Entity(f.3), [p.x, p.y]));
        // (A building has no chest to show it at.)
        if let (Some(l), Some(o)) = (run.get_of::<Layers>(e), run.get_of::<Orientation>(e))
            && let Some(effect) = effect
        {
            // An aircraft shows it at its middle.
            let aloft = run.get_of::<Aloft>(e);
            let chest = names(l.model).map(|n| n.chest).filter(|_| aloft.is_none());
            let at = fx::at_bone(e, l.model, tick, chest.unwrap_or(0), [0.0; 3], &p, &b, &o);
            let seed = fx::seed(e, tick, effect as u64, chest.unwrap_or(0));
            let up = aloft.map_or(0.0, |a| a.height - a.ground);
            let pos = [at.pos[0], at.pos[1] + up, at.pos[2]];
            let at = effect::At {
                dir,
                ..effect::At::new(pos, b.radius, seed).on(e, at.local)
            };
            effect::spawn(tick, effect, at);
        }
        let posts: &mut Callins = &mut run.write::<Callins>()[i];
        if felt {
            posts.post(callin::HIT);
            if damage::left(&Health { hp, ..had }) <= damage::SPARKS {
                posts.post(damage::HURT);
            }
        }
        if hp == 0 {
            life::kill(e, posts, tick, 0);
            if let Some((_, h)) = hardest {
                add(e, &blow(&h.x, &p, total, had));
            }
        }
    }
}

/// The way from `x`'s point to `p`, a unit vector across the nav plane, or
/// zero at the point itself.
fn away(x: &Explosion, p: &Position) -> [f32; 2] {
    let (dx, dy) = (p.x - x.point[0], p.y - x.point[2]);
    let len = ae_sdk::math::sqrt(dx * dx + dy * dy);
    if len > 0.1 { [dx / len, dy / len] } else { [0.0; 2] }
}

/// What a body of `radius` metres weighs against an impulse: 1 at 3 m, by the
/// ground it covers (a scout 0.7, a heavy 2.8).
fn mass(radius: f32) -> f32 {
    let r = radius / 3.0;
    r * r
}

/// The blow that killed what is at `p`, which `had` this health before the
/// tick's hits, `x` the hardest of them and `damage` what they did together.
pub(crate) fn blow(x: &Explosion, p: &Position, damage: u32, had: Health) -> Blow {
    let [dx, dy] = away(x, p);
    Blow {
        weapon: x.weapon,
        by: x.owner,
        damage,
        overkill: damage.saturating_sub(had.hp),
        max: had.max,
        how: match (x.beam, x.radius > 0.0) {
            (0, false) => BLOW_SHOT,
            (0, true) => BLOW_BLAST,
            _ => BLOW_BEAM,
        },
        dx,
        dy,
    }
}
