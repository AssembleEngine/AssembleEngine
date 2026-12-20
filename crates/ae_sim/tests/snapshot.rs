use ae_sim::{
    build,
    runtime::{
        Runtime, RuntimeConfig, World,
        snapshot::{Header, Origin},
    },
};
use anyhow::Result;

fn config(workers: usize) -> RuntimeConfig {
    RuntimeConfig {
        max_workers: workers,
        memory_pages: 256,
        range_rows: 16,
        parallel_min_rows: 1,
        pool_skew_pages: 13,
        ..Default::default()
    }
}

fn pair(wasm: &[u8], params: [u64; 2], workers: usize) -> Result<(Runtime, World)> {
    let rt = Runtime::new(wasm, config(workers))?;
    let w = rt.world_with(params, workers)?;
    Ok((rt, w))
}

fn guest(name: &str) -> Result<Vec<u8>> {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/{name}_guest/Cargo.toml"));
    build::build_guest(&manifest, &format!("ae_sim_tests_{name}_guest"))
}

#[test]
fn snapshot_hidden_heap() -> Result<()> {
    let wasm = guest("snapshot")?;
    let (mut rt, mut w) = pair(&wasm, [0, 123], 4)?;
    let (mut control, mut c) = pair(&wasm, [0, 456], 1)?;
    for _ in 0..4 {
        rt.tick(&mut w, 4)?;
        control.tick(&mut c, 1)?;
    }
    let bytes = rt.snapshot(&w)?;
    let (mut restored, mut other) = pair(&wasm, [0, 123], 4)?;
    restored.restore(&mut other, &bytes)?;
    for tick in 4..17 {
        rt.tick(&mut w, 4)?;
        restored.tick(&mut other, 1)?;
        control.tick(&mut c, 1)?;
        assert_eq!(restored.digest(&other)?, rt.digest(&w)?);
        assert_eq!(rt.digest(&w)? == control.digest(&c)?, tick < 12);
    }
    drop(rt);
    restored.restore(&mut other, &bytes)?;
    while other.tick < 17 {
        restored.tick(&mut other, 2)?;
    }
    assert_eq!(restored.rows(&other, "Revealed")?[0].1, (123u64 ^ 0xfeed).to_le_bytes());
    Ok(())
}

#[test]
fn snapshot_expand_rewind_and_reuse() -> Result<()> {
    for (game, params) in [
        ("alloc", [128, 0]),
        ("coro", [256 | (1 << 34), 0]),
        ("sandbox", [256 | (60000 << 32), 0]),
        ("hierarchy", [40, 0]),
        ("singles", [40, 0]),
    ] {
        let wasm = if matches!(game, "hierarchy" | "singles") {
            guest(game)?
        } else {
            build::game(game)?
        };
        let (mut rt, mut w) = pair(&wasm, params, 1)?;
        let (mut dest, mut d) = pair(&wasm, params, 4)?;
        for _ in 0..4 {
            rt.tick(&mut w, 1)?;
        }
        let image = rt.snapshot(&w)?;
        dest.restore(&mut d, &image)?;
        for tick in 4..60 {
            if tick == 23 || tick == 41 {
                let next = dest.snapshot(&d)?;
                dest.restore(&mut d, &next)?;
            }
            rt.tick(&mut w, 1)?;
            dest.tick(&mut d, if tick < 23 { 4 } else { 2 })?;
            assert_eq!(rt.digest(&w)?, dest.digest(&d)?, "{game} after tick {tick}");
        }
        if game == "coro" {
            assert!(dest.rows(&d, "Counter")?.iter().any(|(id, _)| *id >> 32 != 0));
        }
    }
    Ok(())
}

/// The first byte at which two guest memories differ, the shorter one read
/// as zeros past its end.
fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    (short.iter().zip(long).position(|(x, y)| x != y)).or_else(|| {
        long[short.len()..]
            .iter()
            .position(|x| *x != 0)
            .map(|at| short.len() + at)
    })
}

/// A restored world's memory is the original's, byte for byte, pages nobody
/// owns included, and stays so: on a new runtime and on one that ran
/// further before. One worker a side, so that the layout follows from the
/// ticks alone.
#[test]
fn snapshot_memory_equals_the_original() -> Result<()> {
    for (game, params) in [
        ("alloc", [128, 0]),
        ("coro", [256 | (1 << 34), 0]),
        ("sandbox", [256 | (60000 << 32), 0]),
        // Frees four megabytes every eight ticks, and reads them afterwards.
        ("snapshot", [0, 7]),
    ] {
        let wasm = if game == "snapshot" {
            guest(game)?
        } else {
            build::game(game)?
        };
        let (mut rt, mut w) = pair(&wasm, params, 1)?;
        let (mut new, mut n) = pair(&wasm, params, 1)?;
        let (mut used, mut u) = pair(&wasm, params, 1)?;
        // Tick 27: between the guest's free at tick 26 and its read at 28.
        for tick in 0..50 {
            if tick < 27 {
                rt.tick(&mut w, 1)?;
            }
            used.tick(&mut u, 1)?;
        }
        let image = rt.snapshot(&w)?;
        new.restore(&mut n, &image)?;
        used.restore(&mut u, &image)?;
        for tick in 27..=60 {
            let original = rt.guest_memory()?;
            for (name, other) in [("new", &new), ("used", &used)] {
                let at = first_difference(&original, &other.guest_memory()?);
                assert_eq!(at, None, "{game}: the {name} runtime's memory differs at tick {tick}");
            }
            rt.tick(&mut w, 1)?;
            new.tick(&mut n, 1)?;
            used.tick(&mut u, 1)?;
        }
        if game == "snapshot" {
            assert!(
                rt.pool_freed().0 >= 8 << 20,
                "the guest's blocks came back to the pool: {:?}",
                rt.pool_freed()
            );
            for (name, (other, world)) in [("original", (&rt, &w)), ("new", (&new, &n)), ("used", (&used, &u))] {
                let rows = other.rows(world, "Stale")?;
                assert_eq!(rows.len(), 8, "{name}");
                assert!(
                    rows.iter().all(|(_, word)| word == &[0; 8]),
                    "{name}: a freed page read as zeros"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn snapshot_one_worker_exact_and_chain() -> Result<()> {
    let wasm = build::game("alloc")?;
    let (mut rt, mut w) = pair(&wasm, [128, 0], 1)?;
    for _ in 0..4 {
        rt.tick(&mut w, 1)?;
    }
    let first = rt.snapshot(&w)?;
    let (mut dest, mut d) = pair(&wasm, [128, 0], 1)?;
    dest.restore(&mut d, &first)?;
    for _ in 0..16 {
        let bytes = dest.snapshot(&d)?;
        assert_eq!(bytes.len(), first.len());
        assert!(bytes == first);
        dest.restore(&mut d, &bytes)?;
    }
    for _ in 0..6 {
        rt.tick(&mut w, 1)?;
        dest.tick(&mut d, 1)?;
        let a = rt.snapshot(&w)?;
        let b = dest.snapshot(&d)?;
        assert!(
            a == b,
            "first difference {:?}",
            a.iter().zip(b).skip(24).position(|(x, y)| *x != y)
        );
    }
    Ok(())
}

/// An image says what its world was made of, and only a world made of the
/// same takes it: each difference is named, and changes nothing.
#[test]
fn snapshot_of_another_origin_is_refused() -> Result<()> {
    let origin = |engine: &str, config: &[(&str, &str)]| Origin {
        engine: engine.into(),
        config: config.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
    };
    let wasm = guest("snapshot")?;
    let (mut rt, mut w) = pair(&wasm, [0, 123], 1)?;
    let ours = origin("1+abc", &[("content", "c0"), ("map", "land")]);
    rt.set_origin(ours.clone());
    rt.tick(&mut w, 1)?;
    let bytes = rt.snapshot(&w)?;
    assert_eq!(Header::read(&bytes)?.origin, ours);

    let (mut dest, mut d) = pair(&wasm, [0, 123], 1)?;
    let before = dest.digest(&d)?.total;
    for (theirs, said) in [
        (Origin::default(), "engine 1+abc, this is "),
        (
            origin("1+abc.dirty.1", &[("content", "c0"), ("map", "land")]),
            "engine 1+abc, this is 1+abc.dirty.1",
        ),
        (
            origin("1+abc", &[("content", "c1"), ("map", "land")]),
            "content = c0 in the save, c1 here",
        ),
        (
            origin("1+abc", &[("content", "c0")]),
            "map = land in the save, unset here",
        ),
        (
            origin("1+abc", &[("content", "c0"), ("map", "land"), ("starts", "x")]),
            "starts is set here but not in the save",
        ),
    ] {
        dest.set_origin(theirs);
        for error in [
            dest.restore(&mut d, &bytes).unwrap_err(),
            dest.join_snapshot(&mut d, &bytes).unwrap_err(),
        ] {
            assert!(error.to_string().contains(said), "{error}");
        }
        assert_eq!((d.tick, dest.digest(&d)?.total), (0, before));
    }
    let (mut other, mut o) = pair(&wasm, [0, 124], 1)?;
    other.set_origin(ours.clone());
    let error = other.restore(&mut o, &bytes).unwrap_err().to_string();
    assert!(error.contains("game parameters"), "{error}");

    // The same origin takes it, and a join's new runtime keeps the origin.
    dest.set_origin(ours.clone());
    dest.join_snapshot(&mut d, &bytes)?;
    assert_eq!(dest.digest(&d)?.total, rt.digest(&w)?.total);
    assert_eq!(Header::read(&dest.snapshot(&d)?)?.origin, ours);
    Ok(())
}

/// An image of a world with more workers needs a runtime with as many
/// instances, but the world keeps its own count: the ticks run on that many,
/// and host systems sized for another would keep a second pool awake.
#[test]
fn snapshot_of_more_workers_keeps_the_receivers_count() -> Result<()> {
    let wasm = guest("snapshot")?;
    let (mut rt, mut w) = pair(&wasm, [0, 123], 3)?;
    rt.tick(&mut w, 3)?;
    let bytes = rt.snapshot(&w)?;
    let (mut dest, mut d) = pair(&wasm, [0, 123], 2)?;
    dest.join_snapshot(&mut d, &bytes)?;
    assert_eq!((dest.max_workers(), d.workers()), (3, 2), "a join");
    // Again, now that the runtime has the donor's instances.
    dest.join_snapshot(&mut d, &bytes)?;
    assert_eq!((dest.max_workers(), d.workers()), (3, 2), "a second join");
    dest.restore(&mut d, &bytes)?;
    assert_eq!(d.workers(), 2, "a restore in place");
    assert_eq!(dest.digest(&d)?.total, rt.digest(&w)?.total);
    Ok(())
}

#[test]
fn snapshot_rejections() -> Result<()> {
    let wasm = guest("snapshot")?;
    let (mut rt, mut w) = pair(&wasm, [0, 123], 1)?;
    rt.tick(&mut w, 1)?;
    let mut bytes = rt.snapshot(&w)?;
    assert_eq!(Header::read(&bytes)?.tick, 1);
    for change in [
        RuntimeConfig {
            tick_hz: 12,
            ..config(1)
        },
        RuntimeConfig {
            event_pages: 3,
            ..config(1)
        },
    ] {
        let mut dest = Runtime::new(&wasm, change)?;
        let mut d = dest.world_with([0, 123], 1)?;
        assert!(dest.restore(&mut d, &bytes).is_err());
    }
    let (mut dest, mut d) = pair(&build::game("alloc")?, [0, 123], 1)?;
    assert!(dest.restore(&mut d, &bytes).is_err());
    assert!(rt.restore(&mut w, &bytes[..bytes.len() - 1]).is_err());
    let mut old = bytes.clone();
    old[7] = 3;
    let error = rt.restore(&mut w, &old).unwrap_err().to_string();
    assert!(error.contains("version"), "{error}");
    bytes[25] ^= 1;
    assert!(rt.restore(&mut w, &bytes).is_err());
    assert_eq!(w.tick, 1);
    Ok(())
}

#[test]
fn snapshot_across_processes() -> Result<()> {
    let wasm = guest("snapshot")?;
    let (mut rt, mut world) = pair(&wasm, [0, 123], 1)?;
    if let Some(file) = std::env::var_os("AE_SNAPSHOT_CHILD") {
        rt.restore(&mut world, &std::fs::read(file)?)?;
        assert_eq!(world.tick, 5);
        while world.tick < 14 {
            rt.tick(&mut world, 1)?;
        }
        assert_eq!(rt.rows(&world, "Revealed")?[0].1, (123u64 ^ 0xfeed).to_le_bytes());
        return Ok(());
    }
    while world.tick < 5 {
        rt.tick(&mut world, 1)?;
    }
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("cross-{}.aesnap", std::process::id()));
    std::fs::write(&path, rt.snapshot(&world)?)?;
    let exe = std::env::var_os("AE_SNAPSHOT_RECEIVER").unwrap_or(std::env::current_exe()?.into_os_string());
    let result = std::process::Command::new(exe)
        .args(["--exact", "snapshot_across_processes"])
        .env("AE_SNAPSHOT_CHILD", &path)
        .status()?;
    std::fs::remove_file(path)?;
    assert!(result.success());
    Ok(())
}
