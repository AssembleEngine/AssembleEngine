//! The sandbox game (`games/sandbox`) through the whole runtime: schema
//! section, schedule layers, worker crew, commands, events and digest.
//!
//! Then the same run on a memory that starts with the module's part only,
//! which the page pool grows as the world needs (same digest), with every
//! pool address shifted (same digest), and the interpolated `Position`'s
//! shadow.

use ae_sim::runtime::{Runtime, RuntimeConfig};
use anyhow::{Result, ensure};

const UNITS: u64 = 4000;
const TICKS: u64 = 240;
/// Stress churn (units live about 6 s), so deaths, spawns and events
/// happen every wear tick.
const STRESS: u64 = 500 << 32;

/// Final digest (low 64 bits) of the stress run, identical in dev and
/// release builds and at every worker count. Regenerate deliberately: run
/// with `--nocapture` and copy the printed value.
const EXPECTED: u64 = 0x0df1_9cb1_c1c3_d654;

struct Outcome {
    digest: u128,
    units: usize,
    deaths: u64,
    events: u64,
    commands: u64,
    held: usize,
}

fn run(rt: &mut Runtime, workers: usize, param: u64) -> Result<Outcome> {
    let mut world = rt.world(param)?;
    let (mut events, mut commands) = (0, 0);
    for _ in 0..TICKS {
        let s = rt.tick(&mut world, workers)?;
        events += s.events;
        commands += s.commands;
    }
    let census = rt.rows(&world, "Census")?;
    ensure!(census.len() == 1, "one census singleton, found {}", census.len());
    let deaths = u64::from_le_bytes(census[0].1[..8].try_into().unwrap());
    Ok(Outcome {
        digest: rt.digest(&world)?.total,
        units: rt.count(&world, "Position")?,
        deaths,
        events,
        commands,
        held: rt.events_held(&world),
    })
}

#[test]
fn sandbox_is_identical_at_every_worker_count() -> Result<()> {
    let wasm = ae_sim::build::game("sandbox")?;
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 8);
    // Small ranges so even 4k units spread over many jobs.
    let cfg = RuntimeConfig {
        max_workers: workers,
        range_rows: 256,
        parallel_min_rows: 512,
        ..RuntimeConfig::default()
    };
    let mut rt = Runtime::new(&wasm, cfg)?;

    let names = |layer: &Vec<usize>| layer.iter().map(|&i| rt.system_name(i).to_string()).collect::<Vec<_>>();
    let layers: Vec<Vec<String>> = rt.schedule.layers.iter().map(names).collect();
    assert_eq!(
        layers,
        [vec!["setup", "think"], vec!["integrate"], vec!["wear"], vec!["census"]]
    );

    let base = run(&mut rt, 1, UNITS | STRESS)?;
    eprintln!(
        "1 worker: digest {:032x} ({:016x}), {} units, {} deaths, {} events, {} commands",
        base.digest, base.digest as u64, base.units, base.deaths, base.events, base.commands
    );
    ensure!(
        base.units == UNITS as usize,
        "every death is replaced: {} units",
        base.units
    );
    ensure!(
        base.deaths > 500,
        "the stress run should kill units, {} died",
        base.deaths
    );
    ensure!(
        base.deaths == base.events,
        "census counted {} deaths from {} events",
        base.deaths,
        base.events
    );
    ensure!(
        base.held == 0,
        "census reads every event the tick it is emitted; {} held",
        base.held
    );
    ensure!(base.commands >= 2 * base.deaths, "each death despawns and spawns");
    ensure!(
        base.digest as u64 == EXPECTED,
        "digest {:016x} differs from the pinned {EXPECTED:016x}",
        base.digest as u64
    );

    for w in [2, 3, 4, 8].into_iter().filter(|&w| w <= workers) {
        let r = run(&mut rt, w, UNITS | STRESS)?;
        ensure!(
            r.digest == base.digest,
            "{w} workers: digest {:032x}, 1 worker {:032x}",
            r.digest,
            base.digest
        );
        ensure!(
            (r.deaths, r.events, r.commands) == (base.deaths, base.events, base.commands),
            "{w} workers: different counts"
        );
    }

    // The digest sees the parameter: default churn gives another world.
    let calm = run(&mut rt, workers, UNITS)?;
    ensure!(
        calm.digest != base.digest && calm.deaths < base.deaths / 4,
        "default churn should differ from stress"
    );
    Ok(())
}

#[test]
fn the_pool_grows_the_memory_with_the_same_digest() -> Result<()> {
    let wasm = ae_sim::build::game("sandbox")?;
    let defaults = RuntimeConfig::default();
    // Room for the module's part only: the pool grows the memory for every
    // page.
    let cfg = RuntimeConfig {
        range_rows: 256,
        parallel_min_rows: 512,
        memory_pages: defaults.module_pages,
        ..defaults
    };
    let mut rt = Runtime::new(&wasm, cfg)?;
    let start = rt.memory_bytes();
    let r = run(&mut rt, 1, UNITS | STRESS)?;
    let end = rt.memory_bytes();
    eprintln!(
        "memory {:.1} MiB at start, {:.1} MiB after the run",
        start as f64 / (1 << 20) as f64,
        end as f64 / (1 << 20) as f64
    );
    ensure!(end > start, "the pool did not grow the memory ({start} bytes)");
    ensure!(
        r.digest as u64 == EXPECTED,
        "digest {:016x} differs from the pinned {EXPECTED:016x}",
        r.digest as u64
    );
    Ok(())
}

/// No result depends on an address: with every page of the pool shifted
/// (an odd number of 4 KiB pages set aside first), and a second run in the
/// pages the first gave back, the digest is the pinned one.
#[test]
fn shifted_addresses_give_the_same_digest() -> Result<()> {
    let wasm = ae_sim::build::game("sandbox")?;
    let cfg = RuntimeConfig {
        range_rows: 256,
        parallel_min_rows: 512,
        pool_skew_pages: 37,
        ..RuntimeConfig::default()
    };
    let mut rt = Runtime::new(&wasm, cfg)?;
    for workers in [1, 2] {
        let r = run(&mut rt, workers, UNITS | STRESS)?;
        ensure!(
            r.digest as u64 == EXPECTED,
            "digest {:016x} at {workers} workers differs from the pinned {EXPECTED:016x}",
            r.digest as u64
        );
    }
    Ok(())
}

/// `Position` is interpolated: after a tick its shadow holds what the
/// position was before the tick, for every unit that was there, and a unit
/// spawned during the tick starts with its shadow at its position.
#[test]
fn the_shadow_holds_the_previous_ticks_position() -> Result<()> {
    let wasm = ae_sim::build::game("sandbox")?;
    let mut rt = Runtime::new(&wasm, RuntimeConfig::default())?;
    let mut world = rt.world(STRESS | 2000)?;
    // Past the first deaths (units live about 6 s at this wear).
    for _ in 0..200 {
        rt.tick(&mut world, 2)?;
    }
    let (mut kept, mut moved, mut spawned) = (0, 0, 0);
    for _ in 0..10 {
        let before = rt.rows(&world, "Position")?;
        rt.tick(&mut world, 2)?;
        let after = rt.rows(&world, "Position")?;
        let shadow = rt.shadow_rows(&world, "Position")?;
        ensure!(shadow.len() == after.len(), "a shadow per position");
        for ((e, now), (s, prev)) in after.iter().zip(&shadow) {
            ensure!(e == s, "the same entities");
            match before.binary_search_by_key(e, |r| r.0) {
                Ok(i) => {
                    ensure!(
                        *prev == before[i].1,
                        "entity {e:#x}: the shadow is the last tick's position"
                    );
                    kept += 1;
                    moved += usize::from(prev != now);
                }
                Err(_) => {
                    ensure!(prev == now, "entity {e:#x}: a new unit's shadow is its position");
                    spawned += 1;
                }
            }
        }
    }
    ensure!(kept > 1000 && moved > 1000, "{kept} kept, {moved} moved");
    ensure!(spawned > 0, "stress churn spawns units");
    Ok(())
}

/// Runtimes of one worker count share a pool, and their ticks may come at
/// once (the tests of one binary do this all the time).
#[test]
fn sims_that_share_a_pool_tick_at_once() -> Result<()> {
    let wasm = ae_sim::build::game("sandbox")?;
    let digests = std::thread::scope(|scope| {
        let sims: Vec<_> = (0..4)
            .map(|_| {
                scope.spawn(|| -> Result<_> {
                    let cfg = RuntimeConfig {
                        max_workers: 4,
                        ..RuntimeConfig::default()
                    };
                    let mut rt = Runtime::new(&wasm, cfg)?;
                    let mut world = rt.world(4_000)?;
                    for _ in 0..400 {
                        rt.tick(&mut world, 4)?;
                    }
                    Ok(rt.digest(&world)?.total)
                })
            })
            .collect();
        let join = |s: std::thread::ScopedJoinHandle<_>| s.join().expect("a sim's thread");
        sims.into_iter().map(join).collect::<Result<Vec<_>>>()
    })?;
    assert!(digests.windows(2).all(|d| d[0] == d[1]), "{digests:x?}");
    Ok(())
}
