//! Unit coroutines (`games/coro`, M14 step 4): a plain Rust `async fn` per
//! unit, its future in a host-owned slot (`ae_sdk::script`), resumed by an
//! ordinary parallel system in small work ranges, so a future made on one
//! worker instance is resumed on others.
//!
//! Checked at 1, 2, 4 and 8 workers (most first):
//! * the world digest, and a hash of the whole slot arena twice mid-run
//!   (the suspended futures' bytes: what a save would store) are the same;
//! * with 2 or more workers, futures were resumed on another instance than
//!   the poll before (`Script::moved`);
//! * every script ran all its rounds and finished; no heap block came back
//!   wrong.
//!
//! Then units despawned mid-script (`CHURN`) and the wave's new units on
//! their entity indices: each new script starts clean in a slot that held
//! a stale future and runs to its end, the same at any worker count.
//!
//! Slots are the host's to give: the units with an unfinished script hold
//! the lowest ones, though entity indices go past the arena (the sparks
//! scripts spawn take some too), a finished one holds none, and one unit too
//! many is an error that says so.
//!
//! Then the heap rule, broken on purpose: a `Vec` kept across an `await`
//! reads back as poison (`script-checks`), and dropping it traps.
//!
//! And scripts whose loop never waits: a trap that names the unit.
//!
//! Run on its own: `cargo test -p ae_sim --test coroutines -- --nocapture`.

use ae_sim::runtime::{Runtime, RuntimeConfig, World};
use anyhow::{Result, ensure};
use xxhash_rust::xxh3::xxh3_64;

const UNITS: u64 = 3000;
const TICKS: u64 = 200;
/// Ticks the slot arena is hashed after.
const SNAPSHOTS: [u64; 2] = [30, 80];
const BAD_READ: u64 = 1 << 32;
const BAD_DROP: u64 = 1 << 33;
const CHURN: u64 = 1 << 34;

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

#[derive(Debug)]
struct Outcome {
    digest: u128,
    slots: [u64; 2],
    units: usize,
    done: usize,
    polls: u64,
    moved: u64,
    rounds: u64,
    bad: u64,
    /// Bytes of a future (the largest).
    size: u32,
    /// Units on a recycled entity index divisible by 4 (a later generation,
    /// the entity's high half): with `CHURN`, where a unit was despawned
    /// mid-script.
    reused: usize,
}

fn inspect(rt: &Runtime, w: &World) -> Result<Outcome> {
    let scripts = rt.rows(w, "Script")?;
    let counters = rt.rows(w, "Counter")?;
    ensure!(scripts.len() == counters.len(), "every unit has a Script and a Counter");
    // Script { state, polls: u32, due: u64, size, moved, last, waits, slot,
    // reserved: u32 };
    // Counter { sum: u64, hist: [u32; 8], rounds, bad: u32 }.
    Ok(Outcome {
        digest: 0,
        slots: [0; 2],
        units: scripts.len(),
        done: scripts.iter().filter(|(_, b)| u32_at(b, 0) == 2).count(),
        polls: scripts.iter().map(|(_, b)| u32_at(b, 4) as u64).sum(),
        moved: scripts.iter().map(|(_, b)| u32_at(b, 20) as u64).sum(),
        size: scripts.iter().map(|(_, b)| u32_at(b, 16)).max().unwrap_or(0),
        rounds: counters.iter().map(|(_, b)| u32_at(b, 40) as u64).sum(),
        bad: counters.iter().map(|(_, b)| u32_at(b, 44) as u64).sum(),
        reused: scripts
            .iter()
            .filter(|(e, _)| (*e as u32).is_multiple_of(4) && (e >> 32) != 0)
            .count(),
    })
}

/// `coro`'s arena and its wave's tick.
const SLOTS: u32 = 3800;
const WAVE: u64 = 40;

/// Every unfinished script holds a slot of its own, all within the first
/// `most` (the most there were at once), and finished ones hold none.
fn check_slots(rt: &Runtime, w: &World, most: u32) -> Result<()> {
    let mut held = Vec::new();
    for (e, b) in rt.rows(w, "Script")? {
        match (u32_at(&b, 0), u32_at(&b, 32)) {
            (2, u32::MAX) => {}
            (1, slot) => held.push(slot),
            (state, slot) => anyhow::bail!("{e:x}: state {state}, slot {slot:#x}"),
        }
    }
    held.sort_unstable();
    ensure!(held.windows(2).all(|p| p[0] < p[1]), "two units in one slot");
    let top = rt
        .rows(w, "Script")?
        .iter()
        .chain(&rt.rows(w, "Spark")?)
        .map(|r| r.0 as u32)
        .max();
    ensure!(top > Some(SLOTS), "no entity index past the slots: {top:?}");
    ensure!(
        held.last().is_some_and(|&s| s <= most),
        "the highest slot {:?}, though {most} would do",
        held.last()
    );
    Ok(())
}

fn run(rt: &mut Runtime, workers: usize, param: u64, ticks: u64) -> Result<Outcome> {
    let mut world = rt.world(param)?;
    let mut slots = [0; 2];
    for t in 1..=ticks {
        rt.tick(&mut world, workers)?;
        if t == WAVE + 2 {
            // The wave fits where the churn made room.
            let (units, wave) = ((param as u32), param as u32 / 4);
            check_slots(rt, &world, if param & CHURN == 0 { units + wave } else { units })?;
        }
        if let Some(k) = SNAPSHOTS.iter().position(|&s| s == t) {
            slots[k] = xxh3_64(rt.script_slots());
        }
    }
    let mut out = inspect(rt, &world)?;
    out.digest = rt.digest(&world)?.total;
    out.slots = slots;
    Ok(out)
}

#[test]
fn coroutines_resume_anywhere_with_the_same_result() -> Result<()> {
    let wasm = ae_sim::build::game("coro")?;
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let max = cores.clamp(1, 8);
    // Small ranges: about 30 jobs per tick for the scripts, so ranges change
    // workers from tick to tick.
    let cfg = RuntimeConfig {
        max_workers: max,
        range_rows: 128,
        parallel_min_rows: 256,
        ..RuntimeConfig::default()
    };
    let mut rt = Runtime::new(&wasm, cfg)?;

    let mut order = vec![max];
    order.extend([1, 2, 4, 8].into_iter().filter(|&w| w < max));
    let mut base: Option<(usize, Outcome)> = None;
    for &w in &order {
        let started = std::time::Instant::now();
        let r = run(&mut rt, w, UNITS, TICKS)?;
        eprintln!(
            "{w} worker(s): digest {:016x}, slots {:016x} {:016x}; {} units, {} done, {} polls, {} resumed on another instance, {} rounds, future {} bytes, {:.2} s",
            r.digest as u64,
            r.slots[0],
            r.slots[1],
            r.units,
            r.done,
            r.polls,
            r.moved,
            r.rounds,
            r.size,
            started.elapsed().as_secs_f64()
        );
        ensure!(
            r.units == (UNITS + UNITS / 4) as usize,
            "{w} workers: {} units",
            r.units
        );
        ensure!(
            r.done == r.units,
            "{w} workers: {} of {} scripts finished",
            r.done,
            r.units
        );
        ensure!(r.bad == 0, "{w} workers: {} heap blocks read back wrong", r.bad);
        ensure!(
            r.slots[0] != r.slots[1],
            "{w} workers: the slot arena did not change between snapshots"
        );
        ensure!(
            w == 1 || r.moved > 0,
            "{w} workers: no future was resumed on another instance"
        );
        match &base {
            None => base = Some((w, r)),
            Some((bw, b)) => {
                ensure!(
                    r.digest == b.digest,
                    "{w} workers: digest {:032x}, {bw} workers {:032x}",
                    r.digest,
                    b.digest
                );
                ensure!(
                    r.slots == b.slots,
                    "{w} workers: slot arena {:x?}, {bw} workers {:x?}",
                    r.slots,
                    b.slots
                );
                ensure!(
                    (r.polls, r.rounds) == (b.polls, b.rounds),
                    "{w} workers: polls or rounds differ from {bw} workers"
                );
            }
        }
    }

    // Units despawned mid-script, new ones on their indices: every new
    // script starts clean in its old slot (the stale future dropped) and
    // runs to its end, the same at any worker count.
    let mut churned: Option<(u128, u64, u64)> = None;
    for &w in &[max, 1] {
        let r = run(&mut rt, w, UNITS | CHURN, TICKS)?;
        let reused = r.reused;
        let gone = (UNITS + UNITS / 4) as usize - r.units;
        eprintln!(
            "churn, {w} worker(s): digest {:016x}; {gone} despawned at tick 20, {reused} new units on their indices, {} of {} done",
            r.digest as u64, r.done, r.units
        );
        ensure!(gone > 0 && reused > 0, "{w} workers: the churn reused no slot");
        ensure!(
            r.done == r.units && r.bad == 0,
            "{w} workers: {} of {} scripts finished after the churn",
            r.done,
            r.units
        );
        match churned {
            None => churned = Some((r.digest, r.polls, r.rounds)),
            Some(b) => ensure!(
                (r.digest, r.polls, r.rounds) == b,
                "churn: {w} workers differ from {max}"
            ),
        }
    }

    // More units than slots: an error, not a trap in the module.
    let e = run(&mut rt, max, SLOTS as u64 + 1, 2)
        .err()
        .ok_or_else(|| anyhow::anyhow!("more scripts than slots ran"))?;
    ensure!(format!("{e:?}").contains("no script slot"), "{e:?}");

    // A block kept across an `await` reads back as poison...
    let r = run(&mut rt, max, UNITS | BAD_READ, 60)?;
    eprintln!("kept across an await: {} of {} read back wrong", r.bad, r.units);
    ensure!(
        r.bad > 0,
        "no block kept across an await read back wrong (is the arena poisoned?)"
    );
    // ...and freeing it traps (last: the trapped instance is not reused).
    let e = run(&mut rt, max, UNITS | BAD_DROP, 60)
        .err()
        .ok_or_else(|| anyhow::anyhow!("dropping a block kept across an await did not trap"))?;
    let text = format!("{e:?}");
    eprintln!(
        "dropped across an await: {}",
        text.lines()
            .find(|l| l.contains("heap_survived"))
            .unwrap_or(text.lines().next().unwrap_or(""))
    );
    ensure!(
        text.contains("heap_survived_an_await"),
        "the trap is not the heap check: {text}"
    );
    Ok(())
}

/// A loop without an `await`, and one whose `await` is over at once, trap
/// and say which unit it is and where, in place of a hang.
#[test]
fn a_script_that_never_waits_traps_and_names_its_unit() -> Result<()> {
    const NO_AWAIT: u64 = 1 << 35;
    const READY_AWAIT: u64 = 1 << 36;
    let wasm = ae_sim::build::game("coro")?;
    let source = std::fs::read_to_string(ae_sim::build::repo_root().join("games/coro/src/lib.rs"))?;
    for (param, call) in [(NO_AWAIT, "c.sum += 1"), (READY_AWAIT, "u.until(|| true)")] {
        // A runtime each: a trapped instance is not reused.
        let mut rt = Runtime::new(&wasm, RuntimeConfig::default())?;
        let e = run(&mut rt, 1, 1 | param, 3)
            .err()
            .ok_or_else(|| anyhow::anyhow!("a script that never waits ran"))?;
        let text = format!("{e:#}");
        eprintln!("{text}");
        ensure!(text.contains("system `scripts` trapped"), "{text}");
        ensure!(text.contains("the script of entity 0x"), "{text}");
        ensure!(text.contains("never waits"), "{text}");
        let line = source.lines().position(|l| l.contains(call)).expect("the loop's call") + 1;
        // Windows writes the panic's path `src\lib.rs`.
        let at = format!("src/lib.rs:{line}:");
        ensure!(text.replace('\\', "/").contains(&at), "not line {line}: {text}");
    }
    Ok(())
}
