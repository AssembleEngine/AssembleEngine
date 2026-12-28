//! Animation in the sim (docs/animation.md §14) on the `anim_guest` test
//! module: units on the Fox, each scripted through one case by its role,
//! log what their waits returned and where their bones point as the sim
//! sees them. Checked, the same at every worker count:
//! * a turn waited for to its end returns true, its bone at the goal;
//! * a wait on a record another command replaces returns false: a turn of
//!   the same bone, a spin, a release with a fade or at once; a spin has no
//!   end (false at once) and its spin-down ends;
//! * a `once` clip ends; played over, its wait returns false; a looping
//!   clip's at once;
//! * commands to one bone in one frame resolve in merge order: in one poll
//!   the later; from a later system, that one;
//! * a bone released and taken again on the tick `reap` despawns it is one
//!   live bone where the new turn puts it;
//! * waits on, and a release of, a bone that is not custom return false and
//!   change nothing;
//! * a callin starts its function (`on!`) in the tick it is seen and drops the
//!   one that runs, unless its `if` does not hold or that one waits for it
//!   itself;
//! * released bones are despawned once faded, and the digests are equal.

use ae_sdk::anim::{BoneAnim, BoneId};
use ae_services::model::ModelPlugin;
use ae_sim::runtime::{Runtime, RuntimeConfig, World};
use anyhow::{Result, ensure};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

const TICKS: u64 = 150;
const ROLES: u32 = 11;
const TRUE: u32 = 1;
const FALSE: u32 = 2;

/// The guest's `Log`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Log {
    results: [u32; 8],
    ticks: [u32; 8],
    yaws: [i32; 4],
    waits: u32,
    yawed: u32,
    done: u32,
    reserved: u32,
}

fn decode<T: Copy>(bytes: &[u8]) -> T {
    assert_eq!(bytes.len(), size_of::<T>());
    unsafe { bytes.as_ptr().cast::<T>().read_unaligned() }
}

/// Each unit's role and log, and its bones' `(bone, released)`.
type Outcome = BTreeMap<u64, (u32, Log, Vec<(u16, bool)>)>;

fn outcome(rt: &Runtime, world: &World) -> Result<Outcome> {
    let roles: BTreeMap<u64, [u32; 2]> = rt
        .rows(world, "Role")?
        .into_iter()
        .map(|(e, b)| (e, decode(&b)))
        .collect();
    let anims: BTreeMap<u64, BoneAnim> = rt
        .rows(world, "BoneAnim")?
        .into_iter()
        .map(|(e, b)| (e, decode(&b)))
        .collect();
    let mut bones: BTreeMap<u64, Vec<(u16, bool)>> = BTreeMap::new();
    for (e, id) in rt.rows(world, "BoneId")? {
        let unit = rt.parent(world, e).expect("a bone has its unit");
        let id: BoneId = decode(&id);
        bones.entry(unit).or_default().push((id.bone, anims[&e].is_released()));
    }
    let mut out = Outcome::new();
    for (e, log) in rt.rows(world, "Log")? {
        out.insert(e, (roles[&e][0], decode(&log), bones.remove(&e).unwrap_or_default()));
    }
    ensure!(bones.is_empty(), "bones of units that are gone: {bones:?}");
    Ok(out)
}

fn check(out: &Outcome, head: u16) -> Result<()> {
    let near = |got: i32, want: i32| (got - want).abs() <= 20;
    let mut seen = [0u32; ROLES as usize];
    for (e, (role, log, bones)) in out {
        seen[*role as usize] += 1;
        let waits = &log.results[..log.waits as usize];
        let yaws = &log.yaws[..log.yawed as usize];
        let heads: Vec<bool> = bones.iter().filter(|b| b.0 == head).map(|b| b.1).collect();
        let what = format!("unit {e:#x}, role {role}: {log:?}, bones {bones:?}");
        ensure!(log.done != 0, "{what}: its case did not end");
        match role {
            0 => ensure!(
                waits == [TRUE] && log.ticks[0] >= 15 && near(yaws[0], 90_000) && heads == [false],
                "{what}: a turn waited to its end"
            ),
            1 => ensure!(
                waits == [FALSE, TRUE] && near(yaws[0], -30_000),
                "{what}: retargeted by a turn"
            ),
            2 => ensure!(waits == [FALSE, FALSE, TRUE], "{what}: replaced by a spin, spun down"),
            3 | 4 => ensure!(waits == [FALSE] && heads.is_empty(), "{what}: released"),
            5 => ensure!(waits == [TRUE, FALSE, FALSE], "{what}: clip layers"),
            6 => ensure!(near(yaws[0], 60_000), "{what}: the later of one poll's turns"),
            7 => ensure!(near(yaws[0], 50_000), "{what}: the later system's turn"),
            8 => ensure!(
                near(yaws[0], 40_000) && heads == [false],
                "{what}: one live head after the retake"
            ),
            10 => ensure!(
                waits == [1, 2, 3, 5, 1, 4, 1]
                    && log.ticks[..7] == [0, 7, 10, 13, 13, 16, 16].map(|t| log.ticks[0] + t),
                "{what}: a function for each callin"
            ),
            _ => ensure!(
                waits == [FALSE, FALSE] && bones.is_empty(),
                "{what}: waits on a bone that is not custom"
            ),
        }
    }
    ensure!(seen.iter().all(|&n| n > 0), "every role ran: {seen:?}");
    Ok(())
}

#[test]
fn waits_conflicts_and_released_bones_the_same_at_any_worker_count() -> Result<()> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/anim_guest/Cargo.toml");
    let wasm = ae_sim::build::build_guest(&manifest, "ae_services_anim_guest")?;
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/models/khronos/Fox/Fox.glb");
    let fox = ae_gltf::convert_file(&path)?.model;
    let head = fox.bone("b_Head_05").unwrap() as u16;
    let models = ModelPlugin::new([("fox".to_string(), fox)]);
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let max = cores.clamp(1, 8);
    // Small ranges, so one tick's units are split across workers.
    let cfg = RuntimeConfig {
        max_workers: max,
        range_rows: 16,
        parallel_min_rows: 1,
        tick_hz: 30,
        ..RuntimeConfig::default()
    };
    let mut rt = Runtime::with_hosts(&wasm, cfg, vec![Arc::new(models)])?;
    let mut order = vec![max];
    order.extend([1, 2, 4].into_iter().filter(|&w| w < max));
    let mut base: Option<(usize, u128, Outcome)> = None;
    for &w in &order {
        let mut world = rt.world_for(0, w)?;
        for _ in 0..TICKS {
            rt.tick(&mut world, w)?;
        }
        let out = outcome(&rt, &world)?;
        check(&out, head)?;
        let digest = rt.digest(&world)?.total;
        match &base {
            None => base = Some((w, digest, out)),
            Some((w0, d0, o0)) => {
                ensure!(
                    digest == *d0,
                    "{w} workers: digest {digest:032x}, {w0} workers {d0:032x}"
                );
                ensure!(out == *o0, "{w} workers: the logs differ from {w0} workers");
            }
        }
        eprintln!("{w} worker(s): digest {digest:032x}");
    }
    Ok(())
}
