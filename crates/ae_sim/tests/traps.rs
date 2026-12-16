//! A trapping system becomes a tick error that names the system and carries
//! what the guest wrote to stderr: a panic's message, or Rust's message for a
//! failed allocation (`trap_guest`), or the NaN trap. So does a stream system that breaks its rules. And the guest heap's room: the whole
//! pool by default, less with a limit.

use ae_sim::runtime::{Runtime, RuntimeConfig};
use ae_store::pages::PagePool;
use ae_store::render::RenderWorld;
use anyhow::{Result, ensure};
use std::path::Path;
use std::sync::Arc;

fn runtime(cfg: RuntimeConfig) -> Result<Runtime> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/trap_guest/Cargo.toml");
    let wasm = ae_sim::build::build_guest(&manifest, "ae_sim_tests_trap_guest")?;
    Runtime::new(&wasm, cfg)
}

fn tick_error(param: u64, cfg: RuntimeConfig) -> Result<String> {
    let mut rt = runtime(cfg)?;
    let mut world = rt.world(param)?;
    rt.tick(&mut world, 1)?;
    let err = rt.tick(&mut world, 1).expect_err("tick 1 traps");
    Ok(format!("{err:#}"))
}

#[test]
fn a_panic_names_the_system_and_says_why() -> Result<()> {
    let text = tick_error(1, RuntimeConfig::default())?;
    assert!(text.contains("system `fail` trapped"), "{text}");
    assert!(text.contains("trap_guest: deliberate panic at tick 1"), "{text}");
    Ok(())
}

/// Ranges of a stream system run at once, so one that takes a channel's turn
/// must say it is serial, whether or not the process has the channel.
#[test]
fn a_channel_turn_needs_a_serial_stream_system() -> Result<()> {
    let mut rt = runtime(RuntimeConfig::default())?;
    let mut world = rt.world(0)?;
    rt.tick(&mut world, 1)?;
    let render = Arc::new(RenderWorld::new(
        Box::new(Arc::new(PagePool::reserved(16 << 20))),
        &rt.render_components(),
    )?);
    let mut writer = render.writer().unwrap();
    let mut frame = writer.begin();
    let err = rt
        .stream(&mut world, 0, 1, &mut frame)
        .expect_err("the turn is refused");
    let text = format!("{err:#}");
    assert!(text.contains("system `turn` trapped"), "{text}");
    assert!(text.contains("must be serial"), "{text}");
    Ok(())
}

/// A float operation that makes a NaN stops the tick (`ae_wasm::sim_config`).
#[test]
fn a_nan_names_the_system() -> Result<()> {
    let text = tick_error(4, RuntimeConfig::default())?;
    assert!(text.contains("system `fail` trapped"), "{text}");
    assert!(text.contains("float operation produced a NaN"), "{text}");
    Ok(())
}

/// A memory of at most 1 GiB has no room for 1.5 GiB.
#[test]
fn a_failed_allocation_says_so() -> Result<()> {
    let cfg = RuntimeConfig {
        memory_pages: 1024,
        max_memory_pages: 16384,
        ..RuntimeConfig::default()
    };
    let text = tick_error(2, cfg)?;
    assert!(text.contains("system `fail` trapped"), "{text}");
    assert!(text.contains("memory allocation of 1610612736 bytes failed"), "{text}");
    Ok(())
}

/// A limit on the guest heap fails the allocation although the pool has
/// room for it.
#[test]
fn the_guest_heap_stops_at_its_limit() -> Result<()> {
    let cfg = RuntimeConfig {
        guest_heap_limit: Some(256 << 20),
        ..RuntimeConfig::default()
    };
    let text = tick_error(2, cfg)?;
    assert!(text.contains("memory allocation of 1610612736 bytes failed"), "{text}");
    Ok(())
}

/// With no limit the heap takes what the pool has: 1 GiB, grown into a
/// memory that started smaller, and gives the pages back when it is freed.
#[test]
fn the_guest_heap_grows_with_the_pool_and_gives_pages_back() -> Result<()> {
    let cfg = RuntimeConfig {
        memory_pages: 1024,
        ..RuntimeConfig::default()
    };
    let mut rt = runtime(cfg)?;
    let mut world = rt.world(3)?;
    for _ in 0..2 {
        rt.tick(&mut world, 1)?;
    }
    ensure!(
        rt.memory_bytes() > 1 << 30,
        "the memory did not grow for the heap ({} bytes)",
        rt.memory_bytes()
    );
    ensure!(
        rt.heap_bytes() < 16 << 20,
        "the heap kept {} bytes of pages after the block was freed",
        rt.heap_bytes()
    );
    Ok(())
}
