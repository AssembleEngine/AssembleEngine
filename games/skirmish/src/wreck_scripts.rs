//! What becomes of a wreck: its script, one a kind, by the name its entry in
//! `content/data/wrecks.json` gives (`script`; [`Lies`]).
//!
//! A script says what the wreck shows and does as it lies, and how it goes:
//! * [`machine`]: it cooks off ([`cook_off`]), then lies its time.
//! * [`still`]: it lies its time: corpses and heaps.
//!
//! The file has the numbers and names that the scripts go by: `lasts_ms`,
//! `next` and `effect`. Shot apart or run over, any wreck breaks
//! ([`broken`]); a system only tells its script so, by a callin.

use crate::wrecks::{self, Lies, kind};
use crate::{FxSlots, Sinking, WRECK_SINKS_MS, WRECK_SMOKE, WRECKS_STAY, Wreck, data, effect, flight};
use ae_sdk::nav::{Crushed, Ground, Position};
use ae_sdk::script::{self, Callins, Script, Unit, callin, first};
use ae_sdk::{Run, despawn, ms_ticks, system};
use core::future::Future;
use core::ops::Range;

/// The callin of a wreck a unit walked over.
const CRUSHED: u32 = callin::GAME << 1;
/// The callin of a wreck that stays, when there are too many of them.
const MAKE_ROOM: u32 = callin::GAME << 2;

/// The callin of one that struck the ground on its way down, in its body's pose.
pub const STRIKES: u32 = callin::GAME << 4;

/// How long after it came a wreck that cooks off starts to burn, and how long
/// it burns, at least and at most: each its own, so that a battle's do not
/// blow up together.
const COOKS_FROM_MS: u32 = 600;
const COOKS_MS: Range<u32> = 1900..3400;
/// How long a wreck that is destroyed takes to go into the ground.
pub const SINKS_MS: u32 = 1800;
/// How long a wreck leaks air once it lies under water, and how long it is
/// between two bursts of bubbles at first; at the end they come five times as far apart.
const LEAKS_MS: u32 = 25_000;
const LEAKS_EVERY_MS: Range<u32> = 150..500;
const FIRE: &str = "wreck_fire";
const BURST: &str = "wreck_burst";

/// How a wreck's script ends.
enum End {
    /// It is gone.
    Gone,
    /// It is this wreck from now on, with that one's script.
    Next(u64),
}

/// Every wreck's script.
#[system(read(Position, Ground), write(Wreck, Script, Callins, FxSlots), get(Sinking))]
pub fn wreck_scripts(run: &Run) {
    script::resume(run, wreck);
}

pub async fn wreck(w: Unit) {
    loop {
        let is = w.get::<Wreck>();
        let end = if is.ends != u64::MAX {
            // It came as it goes into the ground.
            gone(w).await;
            End::Gone
        } else {
            match kind(is.model).script {
                Lies::Machine => machine(w).await,
                Lies::Still => still(w).await,
            }
        };
        match end {
            End::Gone => return despawn(w.entity()),
            End::Next(name) => {
                let next = wrecks::turn_into(w.entity(), &w.get(), name, w.tick(), (w.get(), w.get::<Ground>().y));
                w.set(next);
            }
        }
    }
}

async fn machine(w: Unit) -> End {
    unless_broken(w, async {
        cook_off(w).await;
        lie(w).await;
    })
    .await
}

async fn still(w: Unit) -> End {
    unless_broken(w, lie(w)).await
}

/// It burns a while, then blows up and flies apart. One blown apart as it came
/// only blows up. A hull that goes down blows up as it strikes the bed, if
/// it has not till then.
async fn cook_off(w: Unit) {
    let r = w.get::<Wreck>().radius;
    if w.get::<Wreck>().breaks == u64::MAX {
        let burns = async {
            w.sleep(COOKS_FROM_MS).await;
            let cooks = w.random(COOKS_MS);
            let fire = data::effect_id(FIRE);
            // (Shot apart meanwhile, it stops burning.)
            let _fire = effect::hold(w, fire, at(w, (0.35 * r).clamp(0.8, 2.5)), cooks);
            w.sleep(cooks).await;
        };
        first!(w.callin(STRIKES), burns).await;
        w.update(|x: &mut Wreck| x.breaks = x.breaks.min(w.tick()));
    }
    show(w, data::effect_id(BURST), r);
}

/// It lies its time (`lasts_ms` from when it came), the last of it going into
/// the ground; one of no such time stays, until there are more than
/// [`WRECKS_STAY`] and it is the oldest.
async fn lie(w: Unit) {
    down(w).await;
    leak(w).await;
    let is = w.get::<Wreck>();
    match kind(is.model).lasts_ms {
        0 => {
            w.callin(MAKE_ROOM).await;
            sink(w, WRECK_SINKS_MS).await;
        }
        ms => {
            let ends = (is.tick + ms_ticks(ms)).max(w.tick());
            let sinks = ms_ticks(WRECK_SINKS_MS).min(ends - w.tick());
            wait_till(w, ends - sinks).await;
            w.update(|x: &mut Wreck| (x.ends, x.sinks) = (ends, sinks));
            gone(w).await;
        }
    }
}

/// `life`, until the wreck is shot apart or run over.
async fn unless_broken(w: Unit, life: impl Future<Output = ()>) -> End {
    let (by, _) = first!(w.callin(callin::KILLED | CRUSHED), life).await;
    match by {
        Some(by) => broken(w, by & CRUSHED != 0).await,
        None => End::Gone,
    }
}

/// Destroyed: its `next` one is in its place, or it goes into the ground. A
/// puff hides the change; one that was not run over shows its `effect` too.
async fn broken(w: Unit, crushed: bool) -> End {
    let is = w.get::<Wreck>();
    let was = kind(is.model);
    show(w, data::effect_id(WRECK_SMOKE), is.radius);
    if let Some(effect) = was.effect.filter(|_| !crushed) {
        show(w, effect, is.radius);
    }
    let breaks = if crushed { 0 } else { w.tick() };
    w.update(|x: &mut Wreck| x.breaks = x.breaks.min(breaks));
    if let Some(next) = was.next {
        return End::Next(next);
    }
    wrecks::no_longer_there(w.entity());
    down(w).await;
    sink(w, SINKS_MS).await;
    End::Gone
}

/// The air left in it rises, less and less of it, from here and there; on dry land there is none.
async fn leak(w: Unit) {
    let (from, lasts) = (w.tick(), ms_ticks(LEAKS_MS));
    let p = w.get::<Position>();
    if flight::water_at(p.x, p.y).1.is_none() {
        return;
    }
    while w.tick() < from + lasts {
        let left = 1.0 - (w.tick() - from) as f32 / lasts as f32;
        wrecks::bubbles(w.tick(), &w.get(), p, w.get::<Ground>().y, left, w.seed());
        w.sleep((w.random(LEAKS_EVERY_MS) as f32 * (5.0 - 4.0 * left)) as u32)
            .await;
    }
}

/// Until it lies on the ground.
async fn down(w: Unit) {
    w.until(|| w.get_of::<Sinking>(w.entity()).is_none()).await;
}

/// It goes into the ground over `ms`, or sooner if it was about to be gone.
async fn sink(w: Unit, ms: u32) {
    let (now, sinks) = (w.tick(), ms_ticks(ms));
    w.update(|x: &mut Wreck| (x.ends, x.sinks) = (x.ends.min(now + sinks), sinks));
    gone(w).await;
}

/// Until its end, which is set.
async fn gone(w: Unit) {
    wait_till(w, w.get::<Wreck>().ends).await;
}

async fn wait_till(w: Unit, tick: u64) {
    let left = tick.saturating_sub(w.tick());
    if left > 0 {
        // (`sleep` rounds up: back to `left` ticks.)
        w.sleep((left * 1000 / script::tick_hz() as u64) as u32).await;
    }
}

/// Where the wreck shows an effect, low in its middle.
fn at(w: Unit, scale: f32) -> effect::At {
    let (p, r) = (w.get::<Position>(), w.get::<Wreck>().radius);
    effect::At::new([p.x, 0.3 * r, p.y], scale, w.seed()).over(w.get::<Ground>().y)
}

fn show(w: Unit, effect: u32, scale: f32) {
    effect::spawn(w.tick(), effect, at(w, scale));
}

/// The wrecks units went through this tick.
#[system(read(Wreck), write(Callins), reads_events(Crushed))]
pub fn crushed_wrecks(run: &Run) {
    let all = run.events::<Crushed>();
    if all.is_empty() {
        return;
    }
    let (posts, ids) = (run.write::<Callins>(), run.entities());
    let over: std::collections::BTreeSet<u64> = all.iter().map(|c| c.obstacle.0).collect();
    for i in run.rows().filter(|&i| over.contains(&ids[i].0)) {
        posts[i].post(CRUSHED);
    }
}

/// Of the wrecks that stay, the oldest past [`WRECKS_STAY`] make room.
#[system(serial, read(Wreck), write(Callins))]
pub fn thin_wrecks(run: &Run) {
    let (wrecks, posts, ids) = (run.read::<Wreck>(), run.write::<Callins>(), run.entities());
    let stays = |w: &Wreck| w.ends == u64::MAX && kind(w.model).lasts_ms == 0;
    let mut all: Vec<_> = run
        .rows()
        .filter(|&i| stays(&wrecks[i]))
        .map(|i| (wrecks[i].tick, ids[i].0, i))
        .collect();
    let over = all.len().saturating_sub(WRECKS_STAY);
    if over > 0 {
        all.sort_unstable();
        for &(.., i) in &all[..over] {
            posts[i].post(MAKE_ROOM);
        }
    }
}
