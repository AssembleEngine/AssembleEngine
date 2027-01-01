//! `host(shots)` on the `shots_guest`: shots that fly across balls moving at
//! 26 m/s meet each where it was at that moment of the tick, against an f64
//! solve of the two motions; a shot with a broken motion, one past the
//! limits and one past its time end without a hit; a falling one keeps to
//! its arc; one passes an ally, and a unit put across its path, and meets
//! one that sinks past it; one meets a dying unit whose volume stays; each ends once, the same at any worker count.

use ae_services::spatial::SpatialPlugin;
use ae_sim::runtime::{Runtime, RuntimeConfig};
use anyhow::{Result, ensure};
use std::path::Path;
use std::sync::Arc;

// The guest's numbers.
const LANES: u32 = 400;
const LANE: f32 = 40.0;
const RADIUS: f64 = 1.0;
const SPEED: f64 = 26.0;
const TICKS: u64 = 70;

fn part(n: u32, k: u32) -> f32 {
    ((n.wrapping_mul(2_654_435_761).wrapping_add(k.wrapping_mul(0x9E37_79B9)) >> 8) & 0xFFFF) as f32 / 65536.0
}

fn lane(n: u32) -> (f32, f32, f32) {
    let speed = 80.0 + 320.0 * part(n, 1);
    let at = 20.0 + 60.0 * part(n, 2);
    (speed, at, at / speed + (part(n, 3) - 0.5) * 0.2)
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Landed {
    hit: u64,
    tick: u64,
    point: [f32; 3],
    kind: u32,
    lane: u32,
    ends: u32,
}

/// When (seconds) the shot and the ball of lane `n` first touch, and the
/// nearest they come (metres between the shot and the ball's surface).
fn meets(n: u32) -> (Option<f64>, f64) {
    let (speed, at, when) = lane(n);
    let (v, at, when) = (speed as f64, at as f64, when as f64);
    // The shot from the ball: (v t - at, SPEED (when - t)).
    let (a, b, c) = (
        v * v + SPEED * SPEED,
        -2.0 * (v * at + SPEED * SPEED * when),
        at * at + SPEED * SPEED * when * when,
    );
    let nearest = ae_math::f64::sqrt((c - b * b / (4.0 * a)).max(0.0)) - RADIUS;
    let disc = b * b - 4.0 * a * (c - RADIUS * RADIUS);
    (
        (disc >= 0.0).then(|| (-b - ae_math::f64::sqrt(disc)) / (2.0 * a)),
        nearest,
    )
}

fn run(rt: &mut Runtime, workers: usize) -> Result<(u128, Vec<Landed>)> {
    let mut world = rt.world_for(0, workers)?;
    for _ in 0..TICKS {
        rt.tick(&mut world, workers)?;
    }
    ensure!(rt.rows(&world, "Shot")?.is_empty(), "shots still in the air");
    let mut landed: Vec<Landed> = rt
        .rows(&world, "Landed")?
        .iter()
        .map(|(_, b)| unsafe { b.as_ptr().cast::<Landed>().read_unaligned() })
        .collect();
    landed.sort_by_key(|l| l.lane);
    Ok((rt.digest(&world)?.total, landed))
}

#[test]
fn shots_meet_moving_targets_where_they_were() -> Result<()> {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/shots_guest/Cargo.toml");
    let wasm = ae_sim::build::build_guest(&manifest, "ae_services_shots_guest")?;
    let mut rt = Runtime::with_hosts(
        &wasm,
        RuntimeConfig {
            max_workers: 4,
            range_rows: 16,
            parallel_min_rows: 1,
            ..RuntimeConfig::default()
        },
        vec![Arc::new(SpatialPlugin::new([LANES as f32 * LANE + 200.0; 2], 64.0))],
    )?;
    let (digest, landed) = run(&mut rt, 4)?;
    for workers in [1, 2] {
        let other = run(&mut rt, workers)?;
        ensure!(other.0 == digest, "{workers} workers differ from 4");
    }
    ensure!(
        landed.len() as u32 == LANES + 14 && landed.iter().zip(0..).all(|(l, n)| l.lane == n && l.ends == 1),
        "each shot ends once: {} ends",
        landed.len()
    );
    let (mut hits, mut passes) = (0, 0);
    for l in &landed[..LANES as usize] {
        let (when, nearest) = meets(l.lane);
        // Too near the rim to tell.
        if nearest.abs() < 0.02 {
            continue;
        }
        match when {
            Some(t) => {
                hits += 1;
                let x = 100.0 + lane(l.lane).0 as f64 * t;
                ensure!(l.kind == 1 && l.hit != 0, "a pass where they meet at {t:.4} s: {l:?}");
                ensure!((l.point[0] as f64 - x).abs() < 0.1, "met at x {x:.3}: {l:?}");
                // Fired in tick 0, its first step is tick 1's.
                let tick = (t * 30.0) as i64 + 1;
                ensure!((l.tick as i64 - tick).abs() <= 1, "met in tick {tick}: {l:?}");
            }
            None => {
                passes += 1;
                ensure!(l.kind == 0 && l.tick == 60, "they pass {nearest:.3} m apart: {l:?}");
            }
        }
    }
    println!("{hits} hits, {passes} passes");
    ensure!(hits > 50 && passes > 50, "{hits} hits, {passes} passes");
    let (special, fused) = landed[LANES as usize..].split_at(7);
    let [near, slowed, met, meets, corner, falls, dies] = fused else {
        anyhow::bail!("{fused:?}")
    };
    // Abeam of it, 4 m from its surface.
    ensure!(
        near.kind == 4 && near.hit != 0 && (near.point[0] - 130.0).abs() < 0.05,
        "its fuse goes off: {near:?}"
    );
    // It goes off as it leaves the 3 m round the box, 5 m off its long side's
    // line: 1.4 m from its corner a moment before.
    ensure!(
        corner.kind == 4 && corner.hit != 0 && (corner.point[0] - 209.0).abs() < 0.05,
        "past the corner of a box: {corner:?}"
    );
    // A dying one is passed, unless its volume says that it is still there.
    ensure!(
        falls.kind == 1 && falls.hit != 0 && (falls.point[0] - 118.0).abs() < 0.05,
        "{falls:?}"
    );
    ensure!(dies.kind == 0 && dies.tick == 30, "{dies:?}");
    // 60 m/s over a drag of 3 a second, and down at 2 m/s in the end.
    ensure!(
        slowed.kind == 0 && (117.0..120.0).contains(&slowed.point[0]) && (8.0..9.2).contains(&slowed.point[1]),
        "{slowed:?}"
    );
    // Tick 1's shot first moves in tick 2, when the other has gone 2 m: 58 m
    // between them, 4 m a tick, half each.
    ensure!(
        meets.kind == 5 && meets.hit != 0 && (meets.point[0] - 131.0).abs() < 0.05 && meets.tick == 16,
        "{meets:?}"
    );
    ensure!(
        met.kind == 0 && met.tick == 30,
        "a game decides what that does: {met:?}"
    );
    let (sinks, special) = special.split_last().unwrap();
    ensure!(
        sinks.kind == 1 && sinks.tick == 10 && (sinks.point[0] - 119.0).abs() < 1.0,
        "met as it went down past the shot: {sinks:?}"
    );
    // Not the ally in the way, nor the ball put across the path.
    ensure!(special.iter().all(|l| l.kind == 0 && l.hit == 0), "{special:?}");
    let ticks: Vec<u64> = special.iter().map(|l| l.tick).collect();
    ensure!(ticks == [1, 1, 10, 30, 30, 30], "{special:?}");
    ensure!(special[0].point == [0.0; 3], "no broken number gets out: {special:?}");
    // 10 m up, falling for a second at 20 m/s².
    ensure!(special[3].point[1].abs() < 1e-3, "{special:?}");
    Ok(())
}
