//! Skirmish's stream system (`games/skirmish/src/view.rs`) on one live
//! match seen by both allyteams, against the sim's rows and the coverage
//! `host(sensors)` stamped for the frame.
//!
//! * Streaming changes nothing: the digest is the same with streaming off,
//!   for one observer and for two, and at 1 and 2 workers.
//! * The coverage `host(sensors)` stamps equals one stamped here from the
//!   sim's `Position`, `Team` and `Sensor` rows.
//! * Each tick, per observer, the render world holds exactly what the
//!   view classes show: the allyteam's own units and buildings with their
//!   values (and previous tick's positions) as the sim has them, `owner`
//!   components too; every enemy in line of sight with its values but no
//!   `owner` component; every enemy only on radar as a blip with only its
//!   position (within the wobble of where it is) and team; no other enemy;
//!   no `never` component anywhere. Every row is under its sim entity id.
//! * Through a fight (deaths, removals, factory units on recycled
//!   indices), streaming both allyteams every tick leaves the digest
//!   alone, every row of R is a live sim entity, and units on recycled
//!   indices (a later generation) reach R.
//! * Effects, on each observer's `fx` channel (a hub each; what the tick
//!   sent goes to both): after each stream, the shared buffer holds
//!   exactly the tick's effects of no lifetime whose point the allyteam
//!   has in line of sight, and every lasting effect's entity (`Fx`, each
//!   death's explosion) the allyteam sees, each a live `Fx` entity, each
//!   once; a record the client acknowledged (stamped here as the client
//!   would) keeps its `ack` on later streams.

use ae_sensors::{Coverage, SensorGrid, Sensors};
use ae_services::catalog::CatalogPlugin;
use ae_services::model::ModelPlugin;
use ae_services::nav::{Map, NavPlugin};
use ae_services::sensors::{CoverageFeed, SENSOR_CELL, SensorsPlugin};
use ae_services::spatial::SpatialPlugin;
use ae_sim::runtime::{Runtime, RuntimeConfig, World};
use ae_store::ComponentId;
use ae_store::channel::{Channel, Channels, Side};
use ae_store::pages::PagePool;
use ae_store::render::{RenderWorld, View};
use anyhow::{Result, ensure};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// As `view.rs`: the discs at the edge of the foxes' sight, the rest of
/// the enemy on the factories' radar.
const UNITS: u64 = 300;
const PARAM: u64 = 700 << 24 | UNITS << 40;
const MAP_CELLS: i32 = 256;
const TICKS: u64 = 120;
/// `games/skirmish/src/view.rs`'s.
const WOBBLE: f32 = 96.0;

/// Skirmish's `FxRecord` (104 bytes) as this test reads it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Rec {
    id: u64,
    start: u64,
    expires: u64,
    ack: u64,
    pos: [f32; 3],
    flags: u32,
    bytes: [u8; 104],
}

fn rec(b: &[u8]) -> Rec {
    let u = |at: usize| u64::from_le_bytes(b[at..at + 8].try_into().unwrap());
    let f = |at: usize| f32::from_le_bytes(b[at..at + 4].try_into().unwrap());
    Rec {
        id: u(0),
        start: u(8),
        expires: u(16),
        ack: u(24),
        pos: [f(32), f(36), f(40)],
        flags: u32::from_le_bytes(b[88..92].try_into().unwrap()),
        bytes: b.try_into().unwrap(),
    }
}

/// The `fx` channel's shared buffer: its header's observer (plus one) and
/// its records.
fn shared(bytes: &[u8]) -> (u32, Vec<Rec>) {
    if bytes.len() < 8 {
        return (0, Vec::new());
    }
    let observer = u32::from_le_bytes(bytes[..4].try_into().unwrap());
    (
        observer,
        bytes[8..].as_chunks::<104>().0.iter().map(|r| rec(r)).collect(),
    )
}

fn id(name: &str) -> ComponentId {
    ComponentId(ae_abi::name_id(name))
}

/// `(entity, bytes)` of every row of R holding `component`.
fn frame_rows(view: &View<'_>, world: &RenderWorld, component: &str) -> Result<BTreeMap<u64, Vec<u8>>> {
    let c = id(component);
    let size = world.component_size(c).unwrap();
    let mut out = BTreeMap::new();
    for chunk in view.chunks(world.query(&[c])?, &[c])? {
        let ids = unsafe { std::slice::from_raw_parts(chunk.entities, chunk.rows) };
        let bytes = unsafe { std::slice::from_raw_parts(chunk.columns[0], chunk.rows * size) };
        for (k, &e) in ids.iter().enumerate() {
            ensure!(
                out.insert(e, bytes[k * size..(k + 1) * size].to_vec()).is_none(),
                "{e:#x} twice"
            );
        }
    }
    Ok(out)
}

fn xy(bytes: &[u8]) -> (f32, f32) {
    let f = |at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    (f(0), f(4))
}

type Hosts = Box<dyn Fn(SensorsPlugin) -> Vec<Arc<dyn ae_sim::host::HostPlugin>>>;

struct Setup {
    wasm: Vec<u8>,
    hosts: Hosts,
    extent: f32,
}

fn setup() -> Result<Setup> {
    let wasm = ae_sim::build::game("skirmish")?;
    let schema = ae_sim::schema::Schema::from_module(&wasm)?;
    let mut vfs = ae_vfs::Vfs::new();
    vfs.mount_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../games/skirmish/content"))?;
    let catalog = Arc::new(ae_catalog::Catalog::load(&vfs, "defs", &schema)?);
    let models = ModelPlugin::from_content(&vfs)?;
    assert!(!models.is_empty(), "the content's fox");
    let nav = NavPlugin::new(Map::LandCrossing, MAP_CELLS);
    let extent = nav.extent();
    let hosts = move |sensors: SensorsPlugin| -> Vec<Arc<dyn ae_sim::host::HostPlugin>> {
        vec![
            Arc::new(nav.clone()),
            Arc::new(SpatialPlugin::square(nav.extent(), 64.0)),
            Arc::new(sensors),
            Arc::new(CatalogPlugin::new(catalog.clone())),
            Arc::new(models.clone()),
        ]
    };
    Ok(Setup {
        wasm,
        hosts: Box::new(hosts),
        extent,
    })
}

/// The runtime, its world and the coverage its `host(sensors)` stamps.
fn runtime(s: &Setup, workers: usize) -> Result<(Runtime, World, CoverageFeed)> {
    runtime_for(s, workers, PARAM)
}

fn runtime_for(s: &Setup, workers: usize, param: u64) -> Result<(Runtime, World, CoverageFeed)> {
    let cfg = RuntimeConfig {
        max_workers: workers,
        range_rows: 128,
        parallel_min_rows: 256,
        ..RuntimeConfig::default()
    };
    let sensors = SensorsPlugin::new(s.extent);
    let coverage = sensors.latest();
    let rt = Runtime::with_hosts(&s.wasm, cfg, (s.hosts)(sensors))?;
    let world = rt.world_for(param, workers)?;
    Ok((rt, world, coverage))
}

fn render_world(rt: &Runtime) -> Result<Arc<RenderWorld>> {
    Ok(Arc::new(RenderWorld::new(
        Box::new(Arc::new(PagePool::reserved(256 << 20))),
        &rt.render_components(),
    )?))
}

#[test]
fn streaming_leaves_the_match_alone() -> Result<()> {
    let s = setup()?;
    let run = |workers: usize, observers: u32| -> Result<u128> {
        let (mut rt, mut world, _) = runtime(&s, workers)?;
        let worlds: Vec<_> = (0..observers).map(|_| render_world(&rt)).collect::<Result<_>>()?;
        let mut writers: Vec<_> = worlds.iter().map(|w| w.writer().unwrap()).collect();
        for _ in 0..TICKS {
            rt.tick(&mut world, workers)?;
            for (o, writer) in writers.iter_mut().enumerate() {
                let mut frame = writer.begin();
                rt.stream(&mut world, o as u32, &mut frame)?;
                frame.publish(world.tick);
            }
        }
        Ok(rt.digest(&world)?.total)
    };
    let plain = run(2, 0)?;
    for (workers, observers) in [(2, 1), (2, 2), (1, 2)] {
        ensure!(
            run(workers, observers)? == plain,
            "{observers} observers at {workers} workers changed the match"
        );
    }
    Ok(())
}

#[test]
fn each_allyteam_sees_its_own_what_is_in_sight_and_blips_on_radar() -> Result<()> {
    let s = setup()?;
    let (mut rt, mut world, coverage) = runtime(&s, 2)?;
    let worlds = [render_world(&rt)?, render_world(&rt)?];
    let mut writers: Vec<_> = worlds.iter().map(|w| w.writer().unwrap()).collect();
    let mut readers: Vec<_> = worlds.iter().map(|w| w.reader().unwrap()).collect();
    let mut totals = [[0usize; 3]; 2];
    let mut bones = 0;
    let mut placings = 0;
    for _ in 0..TICKS {
        rt.tick(&mut world, 2)?;
        for (o, writer) in writers.iter_mut().enumerate() {
            let mut frame = writer.begin();
            rt.stream(&mut world, o as u32, &mut frame)?;
            frame.publish(world.tick);
        }
        let stamped = coverage.lock().unwrap().clone().expect("the frame's coverage");
        let rows = |c: &str| -> Result<BTreeMap<u64, Vec<u8>>> { Ok(rt.rows(&world, c)?.into_iter().collect()) };
        let (sim_pos, sim_hp, sim_anim, sim_team) =
            (rows("Position")?, rows("Health")?, rows("Layers")?, rows("Team")?);
        // The coverage, stamped here from the sim's rows.
        let sensors = rows("Sensor")?;
        let (mut x, mut y, mut ally_of, mut los, mut radar) = (vec![], vec![], vec![], vec![], vec![]);
        for (e, b) in &sensors {
            let (Some(p), Some(t)) = (sim_pos.get(e), sim_team.get(e)) else {
                continue;
            };
            let ((px, py), (l, r)) = (xy(p), xy(b));
            x.push(px);
            y.push(py);
            ally_of.push(ally(t));
            los.push(l);
            radar.push(r);
        }
        let mut cover = Coverage::new(SensorGrid::new(s.extent, s.extent, SENSOR_CELL), 2);
        let units = Sensors {
            x: &x,
            y: &y,
            ally: &ally_of,
            los: &los,
            radar: &radar,
            sonar: None,
        };
        cover.stamp(&units, false);
        ensure!(
            cover.los == stamped.los && cover.radar == stamped.radar,
            "tick {}: host(sensors)' coverage differs from the sim's sensors",
            world.tick
        );
        let sim_prev: BTreeMap<u64, Vec<u8>> = rt.shadow_rows(&world, "Position")?.into_iter().collect();
        let owner_only = ["Goal", "Factory", "Queue"];
        let sim_owner = owner_only.iter().map(|c| rows(c)).collect::<Result<Vec<_>>>()?;
        // What the module stands, tilts and picks a unit by (`los`).
        let placing = ["Ground", "Upright", "Volume"];
        let sim_placing = placing.iter().map(|c| rows(c)).collect::<Result<Vec<_>>>()?;
        // What the stream system reads: everything with a place and an
        // owner.
        let drawn: Vec<u64> = sim_pos.keys().copied().filter(|e| sim_team.contains_key(e)).collect();
        for (o, reader) in readers.iter_mut().enumerate() {
            let view = reader.acquire().unwrap();
            ensure!(view.stamp().tick == world.tick, "the newest frame");
            let w = &worlds[o];
            let pos = frame_rows(&view, w, "Position")?;
            let prev = frame_rows(&view, w, "Position.prev")?;
            let look = frame_rows(&view, w, "Look")?;
            let hp = frame_rows(&view, w, "Health")?;
            let anim = frame_rows(&view, w, "Layers")?;
            let team = frame_rows(&view, w, "Team")?;
            let owner = owner_only
                .iter()
                .map(|c| frame_rows(&view, w, c))
                .collect::<Result<Vec<_>>>()?;
            let placed = placing
                .iter()
                .map(|c| frame_rows(&view, w, c))
                .collect::<Result<Vec<_>>>()?;
            for never in [
                "NavAgent",
                "NavMode",
                "Sensor",
                "Def",
                "Weapon",
                "Armor",
                "WeaponCooldown",
                "Aim",
            ] {
                ensure!(
                    frame_rows(&view, w, never)?.is_empty(),
                    "`{never}` is `never` but reached observer {o}"
                );
            }
            ensure!(
                team.len() == pos.len() && prev.len() == pos.len(),
                "every row has a team and a shadow"
            );
            // The rows the allyteam should get, by kind.
            let mut want: [BTreeSet<u64>; 3] = Default::default();
            for &e in &drawn {
                let (x, y) = xy(&sim_pos[&e]);
                let kind = if ally(&sim_team[&e]) == o as u32 {
                    0
                } else {
                    match cover.sees(o, x, y) {
                        (true, _) => 1,
                        (false, true) => 2,
                        _ => continue,
                    }
                };
                want[kind].insert(e);
            }
            let mut got: [BTreeSet<u64>; 3] = Default::default();
            for (&e, p) in &pos {
                ensure!(team[&e] == sim_team[&e], "unit {e:#x}'s team");
                if look.contains_key(&e) {
                    let kind = if ally(&team[&e]) == o as u32 { 0 } else { 1 };
                    got[kind].insert(e);
                    ensure!(*p == sim_pos[&e] && prev[&e] == sim_prev[&e], "unit {e:#x}'s position");
                    ensure!(hp[&e] == sim_hp[&e], "unit {e:#x}'s health");
                    for (c, (got, sim)) in owner_only.iter().zip(owner.iter().zip(&sim_owner)) {
                        ensure!(
                            got.get(&e) == sim.get(&e).filter(|_| kind == 0),
                            "unit {e:#x}'s `{c}`: only its owner sees it"
                        );
                    }
                    if let Some(a) = sim_anim.get(&e) {
                        ensure!(anim[&e] == *a, "unit {e:#x}'s layers");
                    }
                    for (c, (got, sim)) in placing.iter().zip(placed.iter().zip(&sim_placing)) {
                        ensure!(got.get(&e) == sim.get(&e), "unit {e:#x}'s `{c}`");
                    }
                    placings += placed.iter().filter(|p| p.contains_key(&e)).count();
                } else {
                    got[2].insert(e);
                    ensure!(
                        !hp.contains_key(&e)
                            && !anim.contains_key(&e)
                            && owner.iter().chain(&placed).all(|o| !o.contains_key(&e)),
                        "a blip shows more than where"
                    );
                    let ((x, y), (tx, ty)) = (xy(p), xy(&sim_pos[&e]));
                    ensure!(
                        (x - tx).abs() <= WOBBLE && (y - ty).abs() <= WOBBLE,
                        "blip {e:#x} at ({x}, {y}), the unit at ({tx}, {ty})"
                    );
                }
            }
            bones += check_bones(&rt, &world, &view, w, &format!("tick {} observer {o}", world.tick))?;
            for (kind, name) in ["own", "in sight", "blips"].iter().enumerate() {
                ensure!(
                    got[kind] == want[kind],
                    "tick {} observer {o}: {name} {:?}, expected {:?}",
                    world.tick,
                    got[kind],
                    want[kind]
                );
                totals[o][kind] += got[kind].len();
            }
        }
    }
    println!("own/in sight/blips over the run: {totals:?}; {bones} custom bones; {placings} placing rows");
    ensure!(
        placings > 0,
        "no unit's `Ground`, `Upright` or `Volume` reached a frame"
    );
    for t in totals {
        ensure!(t.iter().all(|&n| n > 0), "every kind of row shows up: {totals:?}");
    }
    Ok(())
}

/// A frame's custom bones against the sim's: a bone row is in the frame
/// exactly when its unit's `Layers` is (both `los`: `view_bones` streams a
/// bone at its unit's level), and the render world links it to its unit as
/// the sim does. The bones in the frame.
fn check_bones(rt: &Runtime, world: &World, view: &View<'_>, w: &RenderWorld, what: &str) -> Result<usize> {
    let layers = frame_rows(view, w, "Layers")?;
    let bones: Vec<u64> = frame_rows(view, w, "BoneId")?.into_keys().collect();
    let mut parents = vec![0; bones.len()];
    view.parents(&bones, &mut parents);
    for (&b, &p) in bones.iter().zip(&parents) {
        let unit = rt.parent(world, b);
        ensure!(
            unit == Some(p) && layers.contains_key(&p),
            "{what}: bone {b:#x} linked to {p:#x} in the frame, {unit:?} in the sim"
        );
    }
    for (b, _) in rt.rows(world, "BoneId")? {
        let unit = rt.parent(world, b).expect("a bone has its unit");
        ensure!(
            !layers.contains_key(&unit) || bones.contains(&b),
            "{what}: unit {unit:#x} is in the frame without its bone {b:#x}"
        );
    }
    Ok(bones.len())
}

fn ally(team: &[u8]) -> u32 {
    u32::from_le_bytes(team[..4].try_into().unwrap())
}

/// `ground_feed.rs`'s fight: the discs start within weapon range, units
/// die and are removed, the factories' first units take their indices.
#[test]
fn streaming_through_removals_and_recycled_indices() -> Result<()> {
    const UNITS: u64 = 200;
    const PARAM: u64 = 500 << 24 | UNITS << 40;
    const TICKS: u64 = 2000;
    let s = setup()?;
    let plain = {
        let (mut rt, mut world, _) = runtime_for(&s, 2, PARAM)?;
        for _ in 0..TICKS {
            rt.tick(&mut world, 2)?;
        }
        rt.digest(&world)?.total
    };
    let (mut rt, mut world, coverage) = runtime_for(&s, 2, PARAM)?;
    let worlds = [render_world(&rt)?, render_world(&rt)?];
    // An `fx` channel each observer: the tick sends on the first, and what
    // it sent goes to both.
    let hubs = [Channels::new(), Channels::new()];
    let fx: Vec<Arc<Channel>> = hubs.iter().map(|h| h.get(ae_abi::name_id("fx")).unwrap()).collect();
    let (mut transient, mut lasting) = (0, BTreeSet::new());
    let mut acked: [BTreeMap<u64, u64>; 2] = Default::default();
    let mut writers: Vec<_> = worlds.iter().map(|w| w.writer().unwrap()).collect();
    let mut readers: Vec<_> = worlds.iter().map(|w| w.reader().unwrap()).collect();
    let (mut recycled, mut removed) = (BTreeSet::new(), BTreeSet::new());
    let mut live_before: BTreeSet<u64> = BTreeSet::new();
    let mut bones = 0;
    for _ in 0..TICKS {
        rt.set_channels(hubs[0].clone());
        rt.tick(&mut world, 2)?;
        let sent: Vec<Rec> = fx[0].take_sent().iter().map(|r| rec(r)).collect();
        for c in &fx {
            c.send(sent.iter().map(|r| &r.bytes[..]));
        }
        for (o, writer) in writers.iter_mut().enumerate() {
            rt.set_channels(hubs[o].clone());
            let mut frame = writer.begin();
            rt.stream(&mut world, o as u32, &mut frame)?;
            frame.publish(world.tick);
        }
        let live: BTreeSet<u64> = rt.rows(&world, "Position")?.into_iter().map(|(e, _)| e).collect();
        let effects: BTreeMap<u64, Vec<u8>> = rt.rows(&world, "Fx")?.into_iter().collect();
        let t = world.tick;
        let stamped = coverage.lock().unwrap().clone().expect("the frame's coverage");
        removed.extend(live_before.difference(&live).copied());
        for (o, reader) in readers.iter_mut().enumerate() {
            let view = reader.acquire().unwrap();
            let sees = |x: f32, y: f32| {
                let (cx, cy) = stamped.grid.cell(x, y);
                stamped.los[o].get(cx, cy)
            };
            let (observer, records) = shared(&fx[o].shared());
            ensure!(
                observer == o as u32 + 1,
                "tick {t}: the buffer is observer {observer}'s"
            );
            let key = |r: &Rec| r.bytes;
            let mut want: Vec<_> = sent.iter().filter(|r| sees(r.pos[0], r.pos[2])).map(key).collect();
            let mut got: Vec<_> = records.iter().filter(|r| r.id == 0).map(key).collect();
            want.sort_unstable();
            got.sort_unstable();
            ensure!(
                got == want,
                "tick {t} observer {o}: {} effects of no lifetime, {} sent in sight",
                got.len(),
                want.len()
            );
            transient += got.len();
            let held: Vec<&Rec> = records.iter().filter(|r| r.id != 0).collect();
            let ids: BTreeSet<u64> = held.iter().map(|r| r.id).collect();
            ensure!(ids.len() == held.len(), "tick {t} observer {o}: a lasting effect twice");
            for r in &held {
                ensure!(
                    effects.contains_key(&r.id) && r.expires >= t && r.start < t && r.flags == 0,
                    "tick {t} observer {o}: {r:?} is no live lasting effect"
                );
                if let Some(&at) = acked[o].get(&r.id) {
                    ensure!(r.ack == at, "tick {t} observer {o}: {:#x} lost its ack", r.id);
                }
                lasting.insert(r.id);
            }
            for (e, bytes) in &effects {
                let x = f32::from_le_bytes(bytes[8..12].try_into().unwrap());
                let y = f32::from_le_bytes(bytes[16..20].try_into().unwrap());
                ensure!(
                    !sees(x, y) || ids.contains(e),
                    "tick {t} observer {o}: lasting effect {e:#x} in sight, not in the buffer"
                );
            }
            // The client's turn: it acknowledges what it has not drawn.
            let mut turn = fx[o].begin(Side::Render);
            for r in turn.shared[8..].as_chunks_mut::<104>().0 {
                if r[24..32] == [0; 8] {
                    r[24..32].copy_from_slice(&t.to_le_bytes());
                    let id = u64::from_le_bytes(r[..8].try_into().unwrap());
                    if id != 0 {
                        acked[o].insert(id, t);
                    }
                }
            }
            fx[o].commit(Side::Render, turn.shared);
            bones += check_bones(
                &rt,
                &world,
                &view,
                &worlds[o],
                &format!("tick {} observer {o}", world.tick),
            )?;
            for &e in frame_rows(&view, &worlds[o], "Team")?.keys() {
                ensure!(
                    live.contains(&e),
                    "tick {} observer {o}: {e:#x} is no live entity",
                    world.tick
                );
                if e >> 32 != 0 {
                    recycled.insert(e);
                }
            }
        }
        live_before = live;
    }
    ensure!(rt.digest(&world)?.total == plain, "streaming changed the match");
    ensure!(!removed.is_empty(), "no unit was removed");
    ensure!(!recycled.is_empty(), "no unit on a recycled index reached R");
    ensure!(bones > 0, "no custom bone reached R");
    ensure!(!lasting.is_empty(), "no death's explosion reached the channel");
    ensure!(transient > 0, "no effect of no lifetime reached the channel");
    println!(
        "{} removed, {} on recycled indices, {bones} custom bone rows, {transient} effects of no lifetime and {} explosions on the channel over {TICKS} ticks",
        removed.len(),
        recycled.len(),
        lasting.len()
    );
    Ok(())
}

/// A new observer on the same `fx` channel (the client's Y): the buffer is
/// emptied and holds only what the new allyteam sees, every lasting effect
/// unacknowledged again, so the client starts it part way.
#[test]
fn a_new_observer_starts_the_fx_buffer_over() -> Result<()> {
    const UNITS: u64 = 200;
    const PARAM: u64 = 500 << 24 | UNITS << 40;
    let s = setup()?;
    let (mut rt, mut world, coverage) = runtime_for(&s, 2, PARAM)?;
    let world_r = render_world(&rt)?;
    let mut writer = world_r.writer().unwrap();
    let hub = Channels::new();
    let fx = hub.get(ae_abi::name_id("fx")).unwrap();
    rt.set_channels(hub);
    let mut stream = |rt: &mut Runtime, world: &mut World, o: u32| -> Result<()> {
        let mut frame = writer.begin();
        rt.stream(world, o, &mut frame)?;
        frame.publish(world.tick);
        Ok(())
    };
    // Observer 0 until it holds a lasting effect, all acknowledged.
    let mut ticks = 0;
    loop {
        rt.tick(&mut world, 2)?;
        stream(&mut rt, &mut world, 0)?;
        let mut turn = fx.begin(Side::Render);
        for r in turn.shared[8..].as_chunks_mut::<104>().0 {
            r[24..32].copy_from_slice(&world.tick.to_le_bytes());
        }
        fx.commit(Side::Render, turn.shared);
        let (_, records) = shared(&fx.shared());
        if records.iter().any(|r| r.id != 0) {
            break;
        }
        ticks += 1;
        ensure!(ticks < 2000, "no lasting effect in 2,000 ticks");
    }
    // Observer 1, on the same channel, the next tick.
    rt.tick(&mut world, 2)?;
    stream(&mut rt, &mut world, 1)?;
    let stamped = coverage.lock().unwrap().clone().expect("the frame's coverage");
    let (observer, records) = shared(&fx.shared());
    ensure!(observer == 2, "the buffer is observer 1's: {observer}");
    for r in &records {
        let (cx, cy) = stamped.grid.cell(r.pos[0], r.pos[2]);
        ensure!(stamped.los[1].get(cx, cy), "{r:?}: not in observer 1's sight");
        ensure!(r.ack == 0, "{r:?}: still acknowledged");
    }
    println!("after {ticks} ticks, {} records for the new observer", records.len());
    Ok(())
}
