use ae_sim::{
    build,
    runtime::{Runtime, RuntimeConfig, World, snapshot::Header},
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
