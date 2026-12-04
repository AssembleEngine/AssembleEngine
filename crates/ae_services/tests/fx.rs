//! Effects at joints (M14 step 6, B) and channels on the `fx_guest` test
//! module: units turned their own way (a third tilted) send a `"flash"` at
//! the head and a `"smoke"` at the spine every tick on the `fx` channel
//! (`ae_sdk::channel`). No clip plays and no bone is custom, so the bones
//! are where the model's rest pose puts them (the sim never samples
//! clips). The test reads the channel's outbox each tick.
//!
//! Checked at 8 and 1 workers (most first), the world and the outbox the
//! same:
//! * two records a unit a tick, in key order (entity ascending, flash then
//!   smoke), over small ranges split across workers;
//! * each `pos` is the bone's world position plus its offset, the rest
//!   pose fitted to the unit's radius and turned by its orientation (here
//!   from the model in f32 matrices, within a rounding tolerance of the
//!   guest's); `dir` is the unit's forward; the seed is the hash of entity,
//!   tick, effect and bone;
//! * the world digests are equal, and equal to a run with no channel (the
//!   sends dropped).
//!
//! One runtime at a time: the column arena is process-wide.

use ae_model::Model;
use ae_sdk::aim::Orientation;
use ae_sdk::fx::seed;
use ae_sdk::nav::{Body, Position};
use ae_services::model::ModelPlugin;
use ae_sim::runtime::{Runtime, RuntimeConfig};
use ae_store::channel::Channels;
use anyhow::{Result, ensure};
use glam::{Mat4, Quat, Vec3};
use std::path::Path;
use std::sync::Arc;

const UNITS: u64 = 200;
const TICKS: u64 = 60;
const HZ: u32 = 30;
const HEAD: &str = "b_Head_05";
const SPINE: &str = "b_Spine01_02";
const FORWARD: [f32; 3] = [0.3, 0.0, 0.0];
const UP: [f32; 3] = [0.0, 0.2, 0.0];

fn fox() -> Model {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/models/khronos/Fox/Fox.glb");
    ae_gltf::convert_file(&path).unwrap().model
}

/// Bone `bone`'s rest position in model space.
fn rest_position(m: &Model, bone: usize) -> Vec3 {
    let mut g = Mat4::IDENTITY;
    let mut b = Some(bone as u32);
    while let Some(k) = b {
        g = Mat4::from_cols_array(&m.bones[k as usize].rest) * g;
        b = m.bones[k as usize].parent;
    }
    g.w_axis.truncate()
}

fn close(a: [f32; 3], b: [f32; 3], scale: f32) -> bool {
    a.iter().zip(&b).all(|(x, y)| (x - y).abs() <= 1e-5 * scale.max(1.0))
}

/// `fx_guest`'s `Mark`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Mark {
    entity: u64,
    tick: u64,
    effect: u64,
    pos: [f32; 3],
    dir: [f32; 3],
    seed: u32,
    bone: u32,
}

fn decode<T: Copy>(bytes: &[u8]) -> T {
    assert_eq!(bytes.len(), size_of::<T>());
    unsafe { bytes.as_ptr().cast::<T>().read_unaligned() }
}

/// The rows of `component`, by entity (ascending).
fn rows<T: Copy>(rt: &Runtime, world: &ae_sim::runtime::World, component: &str) -> Result<Vec<(u64, T)>> {
    Ok(rt
        .rows(world, component)?
        .into_iter()
        .map(|(e, b)| (e, decode(&b)))
        .collect())
}

#[test]
fn effects_at_joints_follow_the_pose_the_same_at_any_worker_count() -> Result<()> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fx_guest/Cargo.toml");
    let wasm = ae_sim::build::build_guest(&manifest, "ae_services_fx_guest")?;
    let model = fox();
    let bone = |name: &str| model.bone(name).unwrap() as u16;
    let (head, spine) = (bone(HEAD), bone(SPINE));
    let footprint = ae_model::footprint(&model.bounds);
    let models = ModelPlugin::new([("fox".to_string(), model.clone())]);
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let max = cores.clamp(1, 8);
    // Small ranges, so the rows of one tick are split across workers.
    let cfg = RuntimeConfig {
        max_workers: max,
        range_rows: 16,
        parallel_min_rows: 1,
        tick_hz: HZ,
        ..RuntimeConfig::default()
    };
    let channels = Channels::new();
    let channel = channels.get(ae_sdk::abi::name_id("fx")).unwrap();
    let mut rt = Runtime::with_hosts(&wasm, cfg, vec![Arc::new(models)])?;
    let param = UNITS | (30u64 << 16) | (30u64 << 24);
    let unheard = {
        let mut world = rt.world_for(param, max)?;
        for _ in 0..TICKS {
            rt.tick(&mut world, max)?;
        }
        rt.digest(&world)?.total
    };
    rt.set_channels(channels);

    let mut order = vec![max];
    order.extend([1, 2, 4, 8].into_iter().filter(|&w| w < max));
    let mut base: Option<(usize, u128, Vec<Mark>)> = None;
    for &w in &order {
        let mut world = rt.world_for(param, w)?;
        let mut got: Vec<Mark> = Vec::new();
        for t in 1..=TICKS {
            rt.tick(&mut world, w)?;
            let tick = world.tick;
            ensure!(tick == t, "tick {tick}, expected {t}");
            let effects: Vec<Mark> = channel.take_sent().iter().map(|r| decode(r)).collect();
            ensure!(
                effects.len() == 2 * UNITS as usize,
                "tick {t}: {} effects",
                effects.len()
            );
            let bodies: Vec<(u64, Body)> = rows(&rt, &world, "Body")?;
            let positions: Vec<(u64, Position)> = rows(&rt, &world, "Position")?;
            let orientations: Vec<(u64, Orientation)> = rows(&rt, &world, "Orientation")?;
            ensure!(bodies.len() == UNITS as usize && orientations.len() == bodies.len());
            for (k, e) in effects.iter().enumerate() {
                let unit = k / 2;
                let (entity, body) = &bodies[unit];
                let at = &positions[unit].1;
                let (bone, offset) = match k % 2 {
                    0 => (head, FORWARD),
                    _ => (spine, UP),
                };
                ensure!(
                    e.entity == *entity,
                    "tick {t}: effect {k} for {} expected {entity}",
                    e.entity
                );
                // `run.tick()` is the tick being computed (0 for the first); the
                // world's and the stream's is one more.
                ensure!(
                    e.tick == t - 1 && e.bone == bone as u32,
                    "tick {t}: effect {k} tick {} bone {} expected {} {bone}",
                    e.tick,
                    e.bone,
                    t - 1
                );
                let facing = Quat::from_array(orientations[unit].1.rot);
                let v = facing * (rest_position(&model, bone as usize) * (body.radius / footprint));
                let d = facing * Vec3::from(offset);
                let want = [at.x + v.x + d.x, v.y + d.y, at.y + v.z + d.z];
                ensure!(
                    close(e.pos, want, at.x.abs().max(at.y.abs())),
                    "tick {t}: effect {k} at {:?}, expected {want:?}",
                    e.pos
                );
                let dir = (facing * Vec3::X).to_array();
                ensure!(
                    close(e.dir, dir, 1.0),
                    "tick {t}: effect {k} direction {:?}, expected {dir:?}",
                    e.dir
                );
                ensure!(
                    e.seed == seed(ae_sdk::Entity(e.entity), t - 1, e.effect, bone),
                    "tick {t}: effect {k} seed {}",
                    e.seed
                );
                ensure!(
                    e.effect == ae_sdk::abi::name_id(if k % 2 == 0 { "flash" } else { "smoke" }),
                    "tick {t}: effect {k} name"
                );
            }
            got.extend(effects);
        }
        let digest = rt.digest(&world)?.total;
        ensure!(digest == unheard, "{w} workers: sending changed the digest");
        match &base {
            None => base = Some((w, digest, got.clone())),
            Some((w0, d0, g0)) => {
                ensure!(
                    digest == *d0,
                    "{w} workers: digest {digest:016x}, {w0} workers {d0:016x}"
                );
                ensure!(got == *g0, "{w} workers: the outbox differs from {w0} workers");
            }
        }
        eprintln!(
            "{w} worker(s): digest {digest:016x}, {} effects, all at their bones",
            got.len()
        );
    }
    Ok(())
}
