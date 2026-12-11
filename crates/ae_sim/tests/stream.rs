//! Stream systems: the sandbox's `view` fills a render world after each
//! tick, for one observer or two, without touching the sim (the pinned
//! digest holds with streaming off, on, and on twice per tick), and the
//! frame holds what the view classes show: every unit with its shadow
//! for observer 0 (it owns them all), and no `never` component; for
//! observer 1, healthy units in sight exactly and the rest on radar only:
//! their rounded positions and shadows, no health; and one made-up row
//! (`StreamRow`) as it was made.

use ae_sim::runtime::{Runtime, RuntimeConfig};
use ae_store::ComponentId;
use ae_store::pages::PagePool;
use ae_store::render::{RenderWorld, View};
use anyhow::{Result, ensure};
use std::collections::BTreeMap;
use std::sync::Arc;

const UNITS: u64 = 4000;
const TICKS: u64 = 240;
const STRESS: u64 = 500 << 32;
/// `sandbox.rs`'s pinned digest of this run.
const EXPECTED: u64 = 0x0df1_9cb1_c1c3_d654;

fn id(name: &str) -> ComponentId {
    ComponentId(ae_abi::name_id(name))
}

/// `(entity, bytes)` of every row holding `component`, from R.
fn frame_rows(view: &View<'_>, world: &RenderWorld, component: &str) -> Result<BTreeMap<u64, Vec<u8>>> {
    let c = id(component);
    let size = world.component_size(c).unwrap();
    let mut out = BTreeMap::new();
    for chunk in view.chunks(world.query(&[c])?, &[c])? {
        let ids = unsafe { std::slice::from_raw_parts(chunk.entities, chunk.rows) };
        let bytes = unsafe { std::slice::from_raw_parts(chunk.columns[0], chunk.rows * size) };
        for (k, &e) in ids.iter().enumerate() {
            out.insert(e, bytes[k * size..(k + 1) * size].to_vec());
        }
    }
    Ok(out)
}

fn f32_at(bytes: &[u8], at: usize) -> f32 {
    f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

#[test]
fn streaming_leaves_the_sim_alone_and_fills_the_frame() -> Result<()> {
    let wasm = ae_sim::build::game("sandbox")?;
    let cfg = RuntimeConfig {
        range_rows: 256,
        parallel_min_rows: 512,
        ..RuntimeConfig::default()
    };
    let mut rt = Runtime::new(&wasm, cfg)?;
    let layers = rt.schedule.layers.len();
    ensure!(layers == 4, "the stream system is not scheduled: {layers} layers");

    // Two render worlds over pools of their own (a client's would be its
    // module's).
    let render = |rt: &Runtime| -> Result<Arc<RenderWorld>> {
        Ok(Arc::new(RenderWorld::new(
            Box::new(Arc::new(PagePool::reserved(64 << 20))),
            &rt.render_components(),
        )?))
    };
    for observers in [0usize, 1, 2] {
        let worlds: Vec<_> = (0..observers).map(|_| render(&rt)).collect::<Result<_>>()?;
        let mut writers: Vec<_> = worlds.iter().map(|w| w.writer().unwrap()).collect();
        let mut readers: Vec<_> = worlds.iter().map(|w| w.reader().unwrap()).collect();
        let mut world = rt.world(UNITS | STRESS)?;
        for _ in 0..TICKS {
            rt.tick(&mut world, 2)?;
            for (observer, writer) in writers.iter_mut().enumerate() {
                let mut frame = writer.begin();
                rt.stream(&mut world, observer as u32, &mut frame)?;
                frame.publish(world.tick);
            }
        }
        let digest = rt.digest(&world)?.total as u64;
        ensure!(
            digest == EXPECTED,
            "{observers} observers: digest {digest:016x} differs from the pinned {EXPECTED:016x}"
        );
        if observers == 0 {
            continue;
        }

        // Observer 0: every unit, its position, health and shadow, as the sim has them.
        let sim = |name| -> Result<BTreeMap<u64, Vec<u8>>> { Ok(rt.rows(&world, name)?.into_iter().collect()) };
        let shadow: BTreeMap<u64, Vec<u8>> = rt.shadow_rows(&world, "Position")?.into_iter().collect();
        let view = readers[0].acquire().unwrap();
        ensure!(view.stamp().tick == world.tick, "the newest frame");
        ensure!(
            frame_rows(&view, &worlds[0], "Position")? == sim("Position")?,
            "positions"
        );
        ensure!(frame_rows(&view, &worlds[0], "Health")? == sim("Health")?, "health");
        ensure!(frame_rows(&view, &worlds[0], "Position.prev")? == shadow, "shadows");
        for never in ["Velocity", "Brain"] {
            ensure!(
                frame_rows(&view, &worlds[0], never)?.is_empty(),
                "`{never}` is `never` but reached the frame"
            );
        }
        drop(view);

        if observers < 2 {
            continue;
        }
        // Observer 1: healthy units exactly; the others as blips with no
        // health, their position rounded to 10 m.
        let view = readers[1].acquire().unwrap();
        let (pos, hp) = (sim("Position")?, sim("Health")?);
        let seen_pos = frame_rows(&view, &worlds[1], "Position")?;
        let seen_hp = frame_rows(&view, &worlds[1], "Health")?;
        let seen_prev = frame_rows(&view, &worlds[1], "Position.prev")?;
        ensure!(seen_pos.len() == pos.len(), "a row per unit");
        let (mut exact, mut blips) = (0, 0);
        for (e, p) in &pos {
            if f32_at(&hp[e], 0) > 50.0 {
                ensure!(seen_pos[e] == *p && seen_hp[e] == hp[e], "unit {e:#x} seen exactly");
                exact += 1;
            } else {
                ensure!(!seen_hp.contains_key(e), "a blip has no health");
                let round = |v: f32| ae_math::round(v / 10.0) * 10.0;
                ensure!(
                    f32_at(&seen_pos[e], 0) == round(f32_at(p, 0)) && f32_at(&seen_pos[e], 4) == round(f32_at(p, 4)),
                    "unit {e:#x}: a rounded blip"
                );
                let s = &shadow[e];
                ensure!(
                    f32_at(&seen_prev[e], 0) == round(f32_at(s, 0)) && f32_at(&seen_prev[e], 4) == round(f32_at(s, 4)),
                    "unit {e:#x}: a rounded blip's previous tick"
                );
                blips += 1;
            }
        }
        ensure!(exact > 100 && blips > 100, "{exact} exact, {blips} blips");
        // The made-up row (`StreamRow`): health only, under its own id.
        const MARKER: u64 = 1 << 32 | ((1 << 20) - 1);
        ensure!(
            seen_hp
                .get(&MARKER)
                .is_some_and(|h| f32_at(h, 0) == 1.0 && f32_at(h, 4) == 2.0)
                && !seen_pos.contains_key(&MARKER),
            "the made-up row"
        );
    }
    Ok(())
}
