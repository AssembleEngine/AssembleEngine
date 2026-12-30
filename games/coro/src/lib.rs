//! Coro: the unit-coroutine spike (M14 step 4). Every unit runs a plain
//! Rust `async fn` ([`unit`]) for a few rounds: sleeps of varied length,
//! a nested `async fn` waiting tick by tick, heap use inside a poll, a
//! spawn from inside a resumed poll, and locals (a running value, a
//! histogram) kept across every `await` in the future's slot. Its results
//! go to its `Counter`, so the world digest covers what the scripts did.
//!
//! Game parameter: bits 0..32 the unit count (a quarter more join at tick
//! [`WAVE`]); bit 32 [`BAD_READ`], bit 33 [`BAD_DROP`]: break the heap rule
//! (a `Vec` kept across an `await`, then read and forgotten, or dropped);
//! bit 34 [`CHURN`]: at tick [`CHURN_AT`] every unit on an entity index
//! divisible by 4 is despawned mid-script, so the wave's units can land on
//! slots that still hold a stale future; bit 35 [`NO_AWAIT`], bit 36
//! [`READY_AWAIT`]: loops that never wait (without an `await`, and with one
//! that is over at once).
//!
//! Systems, in schedule order:
//! * `start`: the units (tick 0 and [`WAVE`]), each with a `Script` and a
//!   `Counter`.
//! * `scripts`: `ae_sdk::script::resume` over the units.
//! * `churn` ([`CHURN`] only): the despawns of tick [`CHURN_AT`].
//! * `fade`: sparks (spawned by scripts) despawned [`SPARK_TICKS`] after
//!   they were made.

use ae_sdk::script::{self, Script, Unit};
use ae_sdk::{Component, Entity, Run, Spawn, schedule, system};

/// Script slots (the most units with an unfinished script at once), each the
/// size of [`unit`]'s future. A little over the 3,750 units of the test:
/// with the sparks their entity indices go past it.
pub const SLOTS: u32 = 3800;
ae_sdk::script_slots!(SLOTS, unit);

/// The tick more units join.
pub const WAVE: u64 = 40;
pub const SPARK_TICKS: u64 = 4;
pub const BAD_READ: u64 = 1 << 32;
pub const BAD_DROP: u64 = 1 << 33;
pub const CHURN: u64 = 1 << 34;
pub const NO_AWAIT: u64 = 1 << 35;
pub const READY_AWAIT: u64 = 1 << 36;
/// Before [`WAVE`], while every script is still running.
pub const CHURN_AT: u64 = 20;

#[repr(C)]
#[derive(Clone, Copy, Component)]
pub struct Counter {
    pub sum: u64,
    /// Ticks slept, by round.
    pub hist: [u32; 8],
    pub rounds: u32,
    /// Heap blocks kept across an `await` that read back wrong.
    pub bad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Component)]
pub struct Spark {
    pub from: Entity,
    pub born: u64,
    pub value: u64,
}

fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[system()]
fn start(run: &Run) {
    let n = run.param() as u32;
    let count = match run.tick() {
        0 => n,
        WAVE => n / 4,
        _ => return,
    };
    for _ in 0..count {
        Spawn::new()
            .with(&Script::default())
            .with(&Counter {
                sum: 0,
                hist: [0; 8],
                rounds: 0,
                bad: 0,
            })
            .submit();
    }
}

/// `n` ticks, one at a time, folding each into the unit's sum.
async fn pulse(u: Unit, seed: u64, n: u64) {
    let mut x = seed;
    for _ in 0..n {
        u.sleep(0).await;
        x = mix(x ^ u.tick());
        u.update(|c: &mut Counter| c.sum ^= x);
    }
}

/// A unit's script.
async fn unit(u: Unit) {
    let (me, param) = (u.entity(), u.param());
    // (Endless on purpose: a test asks for a script that never waits.)
    #[allow(clippy::while_immutable_condition)]
    while param & NO_AWAIT != 0 {
        u.update(|c: &mut Counter| c.sum += 1);
    }
    #[allow(clippy::while_immutable_condition)]
    while param & READY_AWAIT != 0 {
        u.until(|| true).await;
    }
    let mut acc = mix(me.0);
    let mut hist = [0u32; 8];
    let rounds = 4 + (acc % 6) as u32;
    for k in 0..rounds {
        let wait = 1 + acc % 9;
        // `wait` ticks, as milliseconds that round up to them.
        u.sleep((wait * 1000 / ae_sdk::tick_hz() as u64) as u32).await;
        hist[k as usize % 8] += wait as u32;
        acc = mix(acc ^ u.tick() ^ (k as u64) << 48);
        // Heap inside one poll: made and dropped before the next `await`.
        let folded = {
            let v: Vec<u64> = (0..acc % 50).map(|j| mix(acc.wrapping_add(j))).collect();
            v.iter().fold(0u64, |a, &x| a.wrapping_add(x))
        };
        pulse(u, folded, 1 + acc % 3).await;
        if k % 2 == 0 {
            Spawn::new()
                .with(&Spark {
                    from: me,
                    born: u.tick(),
                    value: acc,
                })
                .submit();
        }
        u.update(|c: &mut Counter| {
            c.rounds += 1;
            c.hist = hist;
            c.sum = c.sum.wrapping_add(acc);
        });
        if k == 1 && param & (BAD_READ | BAD_DROP) != 0 {
            // Against the rule: a block kept across an `await`.
            let kept = vec![7u64; 4];
            u.sleep(0).await;
            let wrong = kept.iter().any(|&x| x != 7) as u32;
            u.update(|c: &mut Counter| c.bad += wrong);
            if param & BAD_DROP == 0 {
                core::mem::forget(kept);
            }
        }
    }
}

#[system(write(Script, Counter))]
fn scripts(run: &Run) {
    script::resume(run, unit);
}

#[system(read(Counter))]
fn churn(run: &Run) {
    if run.param() & CHURN == 0 || run.tick() != CHURN_AT {
        return;
    }
    let ids = run.entities();
    for i in run.rows() {
        if ids[i].index().is_multiple_of(4) {
            ae_sdk::despawn(ids[i]);
        }
    }
}

#[system(read(Spark))]
fn fade(run: &Run) {
    let (sparks, ids) = (run.read::<Spark>(), run.entities());
    for i in run.rows() {
        if run.tick() >= sparks[i].born + SPARK_TICKS {
            ae_sdk::despawn(ids[i]);
        }
    }
}

schedule!(start, scripts, churn, fade);
