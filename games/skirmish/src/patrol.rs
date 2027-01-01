//! Where the scouts go: an unarmed aircraft with no orders patrols the map.
//!
//! The map is in parts about [`PART`] wide, and each side keeps when it last saw
//! each ([`Patrols`]: what any of its units sees counts, so scouts leave to the
//! army what the army is in). A scout flies to the part unseen for longest, for
//! the time it takes to get there, and away from where another is on its way
//! ([`worth`]); there, it goes on to the next. A part it cannot get to for the
//! enemies on the ground ([`crate::pilots`]) is left alone for a while.
//!
//! It goes there with an order of its own to patrol, so it is flown and drawn as
//! one that was told to. A player's order comes before that: the scout does it, stays
//! there for [`RESTS`] and then patrols again, unless it is to hold its position.

use crate::commands::push;
use crate::{Airframe, Aloft, Patrols, Pilot, Queue, Visibility, command, data, entry, state};
use ae_sdk::life::Dying;
use ae_sdk::math::{floor, sqrt};
use ae_sdk::nav::{Position, Team};
use ae_sdk::vision::IN_LOS;
use ae_sdk::weapons::{Arms, Stance};
use ae_sdk::{Entity, Run, system};

/// About how wide a part is, metres: under what a scout sees to either side.
const PART: f32 = 700.0;
/// How long a scout stays where it was sent, seconds.
pub const RESTS: f32 = 10.0;
/// Seconds between two looks at what is in sight.
const LOOKS: f32 = 0.5;
/// How long a part a scout does not get to is left alone, past the time it
/// takes to fly there, seconds.
const LEFT: f32 = 45.0;
/// What a part next to one that another scout is on its way to is worth, as a
/// share.
const NEXT_TO: f32 = 0.2;

/// The parts of a map `edge` metres wide and high.
#[derive(Clone, Copy)]
struct Parts {
    n: [usize; 2],
    size: [f32; 2],
}

impl Parts {
    fn of(edge: [f32; 2]) -> Self {
        let n = edge.map(|e| (floor(e / PART + 0.5) as usize).clamp(1, Patrols::MOST));
        Self {
            n,
            size: [edge[0] / n[0] as f32, edge[1] / n[1] as f32],
        }
    }

    /// Each part's number and its middle.
    fn each(self) -> impl Iterator<Item = (usize, [f32; 2])> {
        (0..self.n[1]).flat_map(move |y| {
            (0..self.n[0]).map(move |x| {
                let at = [(x as f32 + 0.5) * self.size[0], (y as f32 + 0.5) * self.size[1]];
                (y * Patrols::MOST + x, at)
            })
        })
    }

    /// Whether two parts touch.
    fn touch(a: usize, b: usize) -> bool {
        let at = |k: usize| (k % Patrols::MOST, k / Patrols::MOST);
        let ((ax, ay), (bx, by)) = (at(a), at(b));
        ax.abs_diff(bx) <= 1 && ay.abs_diff(by) <= 1
    }
}

/// What it is worth to fly `away` seconds to a part unseen for `unseen` seconds:
/// an old one far off is worth more than a fresh one near by.
fn worth(unseen: f32, away: f32) -> f32 {
    (unseen + 1.0) * (unseen + 1.0) / (away + 10.0)
}

/// Sends the scouts that have nothing to do on, one after the other: each
/// knows where those before it go.
#[system(
    serial,
    read(Airframe, Aloft, Team, Position, Arms, Stance),
    write(Pilot, Queue),
    single(Visibility),
    single_mut(Patrols),
    without(Dying)
)]
pub fn patrol(run: &Run) {
    let (Some(sight), Some(p)) = (run.single::<Visibility>(), run.single_mut::<Patrols>()) else {
        return;
    };
    let (frames, alofts, teams, positions, arms, stances) = (
        run.read::<Airframe>(),
        run.read::<Aloft>(),
        run.read::<Team>(),
        run.read::<Position>(),
        run.read::<Arms>(),
        run.read::<Stance>(),
    );
    let (minds, queues) = (run.write::<Pilot>(), run.write::<Queue>());
    let (tick, hz) = (run.tick() as u32, ae_sdk::tick_hz() as f32);
    let g = &sight.grid;
    let parts = Parts::of([g.width as f32 * g.cell, g.height as f32 * g.cell]);
    if run.tick().is_multiple_of(data::ticks(LOOKS).max(1)) {
        for (me, (seen, taken)) in p.seen.iter_mut().zip(&mut p.taken).enumerate() {
            for (k, [x, y]) in parts.each() {
                if sight.at(me as u32, x, y) & IN_LOS != 0 {
                    (seen[k], taken[k]) = (tick, 0);
                }
            }
        }
    }
    for i in run.rows() {
        let (w, q, me) = (&mut minds[i], &mut queues[i], teams[i].ally as usize);
        let holds = stances[i].flags & Stance::HOLD_POSITION != 0;
        if arms[i].count > 0 || alofts[i].height == 0.0 || q.len > 0 || holds || me >= p.seen.len() {
            continue;
        }
        if w.rests > 0 {
            w.rests -= 1;
            continue;
        }
        let (here, cruise) = (positions[i], frames[i].cruise.max(1.0));
        let (seen, taken) = (&p.seen[me], &mut p.taken[me]);
        let away = |[x, y]: [f32; 2]| {
            let (dx, dy) = (x - here.x, y - here.y);
            sqrt(dx * dx + dy * dy) / cruise
        };
        let mut best: Option<(f32, usize, [f32; 2])> = None;
        for (k, at) in parts.each().filter(|&(k, _)| taken[k] <= tick) {
            let beside = parts.each().any(|(o, _)| taken[o] > tick && Parts::touch(k, o));
            let mut v = worth((tick - seen[k]) as f32 / hz, away(at));
            if beside {
                v *= NEXT_TO;
            }
            if best.is_none_or(|b| v > b.0) {
                best = Some((v, k, at));
            }
        }
        if let Some((_, k, [x, y])) = best {
            taken[k] = tick + ((away([x, y]) + LEFT) * hz) as u32;
            push(q, entry::word(command::PATROL, 0.0), x, y, Entity(0), here);
            q.state = state::HEADING;
        }
    }
}
