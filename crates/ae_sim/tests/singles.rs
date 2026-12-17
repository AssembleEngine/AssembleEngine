//! Singletons, values of the world itself, on the `singles_guest` module, at
//! 1, 2 and 4 workers:
//! * the world has none until one is set, and of several sets in one layer
//!   the last in key order stays, whichever worker ran it;
//! * a system that writes one in place is done before the ones that read it
//!   run, in the same tick;
//! * the digest follows its value, as a part of its own;
//! * a frame has the `always` one as it is, and of the `never` one only what
//!   a stream system made for the observer.

use ae_sim::runtime::{Runtime, RuntimeConfig};
use ae_store::ComponentId;
use ae_store::pages::PagePool;
use ae_store::render::RenderWorld;
use anyhow::{Result, ensure};
use std::path::Path;
use std::sync::Arc;

const UNITS: u64 = 100;
const RANGE: usize = 16;
/// The guest's.
const OPEN: u64 = 2;
const NONE: u32 = u32::MAX;

fn words(bytes: &[u8]) -> Vec<u32> {
    let words = bytes.as_chunks::<4>().0;
    words.iter().map(|w| u32::from_le_bytes(*w)).collect()
}

#[test]
fn a_singleton_is_set_ordered_hashed_and_streamed() -> Result<()> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/singles_guest/Cargo.toml");
    let wasm = ae_sim::build::build_guest(&manifest, "ae_sim_tests_singles_guest")?;
    let cfg = RuntimeConfig {
        max_workers: 4,
        range_rows: RANGE,
        parallel_min_rows: 1,
        ..RuntimeConfig::default()
    };
    let mut rt = Runtime::new(&wasm, cfg)?;
    let mut digests = Vec::new();
    for workers in [4, 1, 2] {
        let mut world = rt.world_for(UNITS, workers)?;
        let render = Arc::new(RenderWorld::new(
            Box::new(Arc::new(PagePool::reserved(16 << 20))),
            &rt.render_components(),
        )?);
        let (mut writer, mut reader) = (render.writer().unwrap(), render.reader().unwrap());
        for tick in 0..6 {
            rt.tick(&mut world, workers)?;
            let state = rt.rows(&world, "State")?;
            let digest = rt.digest(&world)?;
            let part = digest.parts.iter().find(|p| p.0 == "State").expect("its part");
            let notes = rt.rows(&world, "Note")?;
            ensure!(notes.len() == UNITS as usize, "{} units", notes.len());
            let noted = |units: u32| notes.iter().all(|n| words(&n.1) == [units]);
            let units = if tick < OPEN {
                ensure!(state.is_empty() && part.2 == 0 && rt.count(&world, "State")? == 0);
                ensure!(tick == 0 || noted(NONE), "tick {tick}: no state to read");
                None
            } else {
                // Set when the layer of `open` was done, which `count`
                // shares: it counts from the next tick on.
                let units = (tick - OPEN) * UNITS;
                let last = (UNITS as usize).div_ceil(RANGE) as u32 - 1;
                ensure!(state.len() == 1 && state[0].0 == 0 && part.2 == 1);
                ensure!(
                    words(&state[0].1) == [units as u32, last],
                    "{workers} workers, tick {tick}: {:?}",
                    words(&state[0].1)
                );
                ensure!(noted(units as u32), "tick {tick}: the readers ran after the writer");
                Some(units as u32)
            };
            for observer in [0, 1] {
                let mut frame = writer.begin();
                rt.stream(&mut world, observer, workers, &mut frame)?;
                frame.publish(world.tick);
                let view = reader.acquire().expect("a frame");
                let first = |name: &str| {
                    let at = view.single(ComponentId(ae_abi::name_id(name)));
                    at.map(|p| unsafe { p.cast::<u32>().read() })
                };
                ensure!(first("State") == units, "the state as it is");
                let word = units.map(|_| if observer == 0 { 7 } else { 0 });
                ensure!(first("Secret") == word, "what observer {observer} may know");
            }
            // Streaming changed nothing; a poke of it shows.
            ensure!(rt.digest(&world)? == digest);
            digests.push((workers, tick, digest.total));
            if tick == 5 {
                ensure!(rt.poke(&mut world, 0, "State", "units", 1)?);
                let poked = rt.digest(&world)?;
                let differ: Vec<_> = (digest.parts.iter().zip(&poked.parts))
                    .filter(|(a, b)| a != b)
                    .map(|(a, _)| a.0.as_str())
                    .collect();
                ensure!(differ == ["State"], "{differ:?}");
            }
        }
    }
    for (workers, tick, digest) in &digests[6..] {
        ensure!(
            digests[*tick as usize].2 == *digest,
            "{workers} workers, tick {tick}: another digest"
        );
    }
    Ok(())
}
