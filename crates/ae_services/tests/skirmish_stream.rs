//! Skirmish's stream system (`games/skirmish/src/view.rs`) on one live
//! match seen by both allyteams, against the sim's rows and the coverage
//! stamped here from them.
//!
//! * Streaming changes nothing: the digest is the same with streaming off,
//!   for one observer and for two, and at 1 and 2 workers.
//! * After each tick the sim's `Visibility` (`host(sensors)`) holds, per
//!   allyteam, the coverage stamped here from the `Position`, `Team` and
//!   `Sensor` rows the tick left, and every cell any tick covered before.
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
//!   sent goes to all): after each stream, the shared buffer holds
//!   exactly the tick's effects of no lifetime whose point the allyteam
//!   has in line of sight (a shot's line: either end, the far one if the
//!   shot met something), as sent, and the first `RADAR_FX_TICK` of
//!   those it has only on radar as radar records (`FX_RADAR`; `dir`,
//!   `from`, `to` and `local` zeroed, `FX_ATTACHED`, `FX_LINE` and
//!   `FX_MISSED` cleared), none outside
//!   both; and every lasting effect's entity (`Fx`, each death's
//!   explosion) the allyteam sees, in full, and those it has only on radar
//!   as radar records up to `RADAR_FX_HELD`, each a live `Fx` entity, each
//!   once. A held radar record whose effect comes into sight is replaced
//!   by the full record, unacknowledged; any other record the client
//!   acknowledged (stamped here as the client would) keeps its `ack` on
//!   later streams. An effect a script holds (`FX_HELD`) is there in full
//!   while the allyteam sees it, and else not at all. The spectator's buffer holds every effect, in full.

use ae_sdk::shots::Shot;
use ae_sdk::vision::{IN_LOS, IN_RADAR, IN_SONAR, PREV_LOS, PREV_RADAR, PREV_SONAR};
use ae_sensors::{Coverage, SensorGrid, Sensors};
use ae_services::catalog::CatalogPlugin;
use ae_services::model::ModelPlugin;
use ae_services::nav::{Map, NavPlugin};
use ae_services::sensors::{SENSOR_CELL, SensorsPlugin, Visibility};
use ae_services::spatial::SpatialPlugin;
use ae_sim::runtime::{Runtime, RuntimeConfig, World};
use ae_store::ComponentId;
use ae_store::channel::{Channel, Channels, Side};
use ae_store::pages::PagePool;
use ae_store::render::{RenderWorld, View};
use anyhow::{Context, Result, ensure};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// As `view.rs`: the discs at the edge of the units' sight, the rest of
/// the enemy on the factories' radar.
const UNITS: u64 = 300;
const PARAM: u64 = 700 << 24 | UNITS << 40;
const MAP_CELLS: i32 = 256;
const TICKS: u64 = 120;
/// `games/skirmish/src/view.rs`'s (the guest does not build natively):
/// [`the_copied_constants_are_the_games`] checks them against its source.
const WOBBLE: f32 = 24.0;
const RADAR_FX_TICK: usize = 64;
const RADAR_FX_HELD: usize = 64;
/// `games/skirmish/components/src/lib.rs`'s, checked the same way.
const FX_ATTACHED: u32 = 2;
const FX_AIR: u32 = 256;
const FX_RADAR: u32 = 4;
const FX_LINE: u32 = 8;
const FX_MISSED: u32 = 16;
const FX_HELD: u32 = 32;
const FX_JOINT: u32 = 64;
const FX_BONE_SHIFT: u32 = 16;
const SPECTATOR: u32 = u32::MAX;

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

/// A record as radar shows it (`FxRecord::radar`): `dir` (48..60),
/// `from` (64..72), `to` (72..80) and `local` (92..104) zeroed,
/// `FX_ATTACHED`, `FX_LINE`, `FX_MISSED`, `FX_JOINT` and its bone cleared,
/// `FX_RADAR` set.
fn radar(r: &Rec) -> [u8; 104] {
    let mut b = r.bytes;
    for range in [48..60, 64..80, 92..104] {
        b[range].fill(0);
    }
    b[88..92].copy_from_slice(
        &((r.flags & !(FX_ATTACHED | FX_LINE | FX_MISSED | FX_JOINT) & 0xffff) | FX_RADAR).to_le_bytes(),
    );
    b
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
    extent: [f32; 2],
}

fn setup() -> Result<Setup> {
    setup_with(None)
}

/// A mount with `weapons` in place of the content's.
fn weapons_overlay(weapons: &serde_json::Value) -> Result<std::path::PathBuf> {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("skirmish_stream");
    std::fs::create_dir_all(dir.join("data"))?;
    std::fs::write(dir.join("data/weapons.json"), serde_json::to_vec(weapons)?)?;
    Ok(dir)
}

/// [`setup`] with `overlay` mounted over Skirmish's content.
fn setup_with(overlay: Option<&std::path::Path>) -> Result<Setup> {
    let wasm = ae_sim::build::game("skirmish")?;
    let schema = ae_sim::schema::Schema::from_module(&wasm)?;
    let mut vfs = ae_vfs::Vfs::new();
    vfs.mount_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../games/skirmish/content"))?;
    if let Some(dir) = overlay {
        vfs.mount_dir(dir)?;
    }
    let catalog = Arc::new(ae_catalog::Catalog::load(&vfs, "defs", &schema)?);
    let models = ModelPlugin::from_content(&vfs)?;
    assert!(!models.is_empty(), "the content's models");
    let nav = NavPlugin::new(Map::LandCrossing, MAP_CELLS);
    let extent = nav.extent();
    let hosts = move |sensors: SensorsPlugin| -> Vec<Arc<dyn ae_sim::host::HostPlugin>> {
        vec![
            Arc::new(nav.clone()),
            Arc::new(SpatialPlugin::new(nav.extent(), 64.0)),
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

/// The runtime and its world.
fn runtime(s: &Setup, workers: usize) -> Result<(Runtime, World)> {
    runtime_for(s, workers, PARAM)
}

fn runtime_for(s: &Setup, workers: usize, param: u64) -> Result<(Runtime, World)> {
    let cfg = RuntimeConfig {
        max_workers: workers,
        range_rows: 128,
        parallel_min_rows: 256,
        ..RuntimeConfig::default()
    };
    let rt = Runtime::with_hosts(&s.wasm, cfg, (s.hosts)(SensorsPlugin::new(s.extent)))?;
    let world = rt.world_for(param, workers)?;
    Ok((rt, world))
}

fn render_world(rt: &Runtime) -> Result<Arc<RenderWorld>> {
    Ok(Arc::new(RenderWorld::new(
        Box::new(Arc::new(PagePool::reserved(256 << 20))),
        &rt.render_components(),
    )?))
}

/// What each allyteam covers, from the sim's rows.
fn coverage_of(rt: &Runtime, world: &World, s: &Setup) -> Result<Coverage> {
    let rows = |c: &str| -> Result<BTreeMap<u64, Vec<u8>>> { Ok(rt.rows(world, c)?.into_iter().collect()) };
    let (sim_pos, sim_team) = (rows("Position")?, rows("Team")?);
    let (mut x, mut y, mut ally_of, mut los, mut radar) = (vec![], vec![], vec![], vec![], vec![]);
    for (e, b) in &rows("Sensor")? {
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
    let mut cover = Coverage::new(SensorGrid::new(s.extent[0], s.extent[1], SENSOR_CELL), 2);
    let units = Sensors {
        x: &x,
        y: &y,
        ally: &ally_of,
        los: &los,
        radar: &radar,
        sonar: None,
    };
    cover.stamp(&units, false);
    Ok(cover)
}

/// The sim's `Visibility` is `cover` now, and with it every cell of `ever`,
/// the coverages of the ticks before; `cover` joins `ever`.
fn check_visibility(rt: &Runtime, world: &World, cover: &Coverage, ever: &mut Option<Coverage>) -> Result<()> {
    let v = Visibility::of(rt, world).context("the sim has no `Visibility`")?;
    let grid = cover.grid;
    ensure!(
        (v.grid.width, v.grid.height, v.grid.cell, v.sides.len()) == (grid.width, grid.height, grid.cell_size, 2),
        "{:?}, {} sides",
        v.grid,
        v.sides.len()
    );
    let ever = ever.get_or_insert_with(|| cover.clone());
    for (a, side) in v.sides.iter().enumerate() {
        ever.los[a].or(&cover.los[a]);
        ever.radar[a].or(&cover.radar[a]);
        for (flag, bits) in [
            (IN_LOS, &cover.los),
            (IN_RADAR, &cover.radar),
            (IN_SONAR, &cover.sonar),
            (PREV_LOS, &ever.los),
            (PREV_RADAR, &ever.radar),
            (PREV_SONAR, &ever.sonar),
        ] {
            ensure!(
                side.plane(&v.grid, flag) == bits[a].words,
                "tick {}: allyteam {a}'s bitmap of flag {flag} differs from the sim's sensors",
                world.tick
            );
        }
        // Point by point, off the map too.
        for k in 0..40 {
            let (x, y) = (k as f32 * 97.3 - 100.0, 3700.0 - k as f32 * 111.7);
            let flags = side.at(&v.grid, x, y);
            ensure!(
                (flags & IN_LOS != 0, flags & IN_RADAR != 0) == cover.sees(a, x, y),
                "tick {}: allyteam {a} at ({x}, {y}): flags {flags}",
                world.tick
            );
        }
    }
    Ok(())
}

/// The constants this file copies from Skirmish's source are the ones
/// there, so a change to a cap or a flag fails here rather than leaving
/// the checks on the old value.
#[test]
fn the_copied_constants_are_the_games() -> Result<()> {
    let game = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../games/skirmish");
    let view = std::fs::read_to_string(game.join("src/view.rs"))?;
    let components = std::fs::read_to_string(game.join("components/src/lib.rs"))?;
    for (source, line) in [
        (&view, format!("pub const WOBBLE: f32 = {WOBBLE:?};")),
        (&view, format!("pub const RADAR_FX_TICK: usize = {RADAR_FX_TICK};")),
        (&view, format!("pub const RADAR_FX_HELD: usize = {RADAR_FX_HELD};")),
        (&components, format!("pub const FX_ATTACHED: u32 = {FX_ATTACHED};")),
        (&components, format!("pub const FX_AIR: u32 = {FX_AIR};")),
        (&components, format!("pub const FX_LINE: u32 = {FX_LINE};")),
        (&components, format!("pub const FX_MISSED: u32 = {FX_MISSED};")),
        (&components, format!("pub const FX_RADAR: u32 = {FX_RADAR};")),
        (&components, format!("pub const FX_HELD: u32 = {FX_HELD};")),
        (&components, format!("pub const FX_JOINT: u32 = {FX_JOINT};")),
        (&components, format!("pub const FX_BONE_SHIFT: u32 = {FX_BONE_SHIFT};")),
    ] {
        ensure!(
            source.lines().any(|l| l.trim() == line),
            "Skirmish's source has no `{line}`"
        );
    }
    Ok(())
}

#[test]
fn streaming_leaves_the_match_alone() -> Result<()> {
    let s = setup()?;
    let run = |workers: usize, observers: u32| -> Result<u128> {
        let (mut rt, mut world) = runtime(&s, workers)?;
        let worlds: Vec<_> = (0..observers).map(|_| render_world(&rt)).collect::<Result<_>>()?;
        let mut writers: Vec<_> = worlds.iter().map(|w| w.writer().unwrap()).collect();
        for _ in 0..TICKS {
            rt.tick(&mut world, workers)?;
            for (o, writer) in writers.iter_mut().enumerate() {
                let mut frame = writer.begin();
                rt.stream(&mut world, o as u32, workers, &mut frame)?;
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

/// The match reaches each player and the spectator, before and after
/// the sim names a winner: here allyteam 0, which holds both factories.
#[test]
fn every_observer_learns_who_won() -> Result<()> {
    let s = setup()?;
    let (mut rt, mut world) = runtime(&s, 1)?;
    let render = render_world(&rt)?;
    let (mut writer, mut reader) = (render.writer().unwrap(), render.reader().unwrap());
    let mut seen = |rt: &mut Runtime, world: &mut World, observer: u32| -> Result<(u32, u64)> {
        let mut frame = writer.begin();
        rt.stream(world, observer, 1, &mut frame)?;
        frame.publish(world.tick);
        let view = reader.acquire().context("a frame")?;
        let at = view.single(id("Match")).context("the frame has no match")?;
        // SAFETY: a `Match`, 32 bytes, in the frame `view` holds.
        let row = unsafe { std::slice::from_raw_parts(at, 32) };
        Ok((
            u32::from_le_bytes(row[..4].try_into()?),
            u64::from_le_bytes(row[8..16].try_into()?),
        ))
    };
    rt.tick(&mut world, 1)?;
    rt.tick(&mut world, 1)?;
    for observer in [0, 1, u32::MAX] {
        ensure!(seen(&mut rt, &mut world, observer)? == (u32::MAX, 0), "no winner yet");
    }
    for (factory, _) in rt.rows(&world, "Factory")? {
        rt.poke(&mut world, factory, "Team", "ally", 0)?;
    }
    let decided = world.tick;
    rt.tick(&mut world, 1)?;
    for observer in [0, 1, u32::MAX] {
        ensure!(
            seen(&mut rt, &mut world, observer)? == (0, decided),
            "observer {observer}"
        );
    }
    Ok(())
}

#[test]
fn each_allyteam_sees_its_own_what_is_in_sight_and_blips_on_radar() -> Result<()> {
    let s = setup()?;
    let (mut rt, mut world) = runtime(&s, 2)?;
    let worlds = [render_world(&rt)?, render_world(&rt)?];
    let mut writers: Vec<_> = worlds.iter().map(|w| w.writer().unwrap()).collect();
    let mut readers: Vec<_> = worlds.iter().map(|w| w.reader().unwrap()).collect();
    let mut totals = [[0usize; 3]; 2];
    let mut ever = None;
    let mut bones = 0;
    let mut placings = 0;
    for _ in 0..TICKS {
        rt.tick(&mut world, 2)?;
        for (o, writer) in writers.iter_mut().enumerate() {
            let mut frame = writer.begin();
            rt.stream(&mut world, o as u32, 2, &mut frame)?;
            frame.publish(world.tick);
        }
        let rows = |c: &str| -> Result<BTreeMap<u64, Vec<u8>>> { Ok(rt.rows(&world, c)?.into_iter().collect()) };
        let (sim_pos, sim_hp, sim_anim, sim_team) =
            (rows("Position")?, rows("Health")?, rows("Layers")?, rows("Team")?);
        let cover = coverage_of(&rt, &world, &s)?;
        check_visibility(&rt, &world, &cover, &mut ever)?;
        let sim_prev: BTreeMap<u64, Vec<u8>> = rt.shadow_rows(&world, "Position")?.into_iter().collect();
        let owner_only = ["Goal", "Factory", "Queue", "Sensor"];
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
                "NavAgent", "NavMode", "Def", "Armor", "Loadout", "Arms", "Stance", "Engage", "Seek", "Attacked",
                "Shot", "Beam",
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
                        (x - tx) * (x - tx) + (y - ty) * (y - ty) <= (WOBBLE + 1e-2) * (WOBBLE + 1e-2),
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

/// Heavies that shell each other from out of sight: a shell shows to the other
/// side only where that sees, and comes into view on its way.
#[test]
fn shells_come_out_of_the_fog() -> Result<()> {
    let content = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../games/skirmish/content/data/weapons.json"
    );
    let mut weapons: serde_json::Value = serde_json::from_slice(&std::fs::read(content)?)?;
    let gun = &mut weapons["weapons"]["heavy_gun"];
    for (k, v) in [("range", 2500.0), ("speed", 250.0), ("gravity", 20.0)] {
        gun[k] = serde_json::json!(v);
    }
    weapons["weapons"]["gunner_gun"]["range"] = serde_json::json!(2500.0);
    let s = setup_with(Some(&weapons_overlay(&weapons)?))?;
    let (mut rt, mut world) = runtime(&s, 2)?;
    let worlds = [render_world(&rt)?, render_world(&rt)?];
    let mut writers: Vec<_> = worlds.iter().map(|w| w.writer().unwrap()).collect();
    let mut readers: Vec<_> = worlds.iter().map(|w| w.reader().unwrap()).collect();
    let (mut shells, mut beams) = ([0usize; 3], [0usize; 3]);
    for _ in 0..400 {
        rt.tick(&mut world, 2)?;
        for (o, writer) in writers.iter_mut().enumerate() {
            let mut frame = writer.begin();
            rt.stream(&mut world, o as u32, 2, &mut frame)?;
            frame.publish(world.tick);
        }
        let stamped = coverage_of(&rt, &world, &s)?;
        for (o, reader) in readers.iter_mut().enumerate() {
            let view = reader.acquire().unwrap();
            let sees = |x: f32, y: f32| {
                let (cx, cy) = stamped.grid.cell(x, y);
                stamped.los[o].get(cx, cy)
            };
            let n = check_shots(&rt, &world, &view, &worlds[o], o as u32, &sees)?;
            shells = [0, 1, 2].map(|k| shells[k] + n[k]);
            let n = check_beams(&rt, &world, &view, &worlds[o], o as u32, &sees)?;
            beams = [0, 1, 2].map(|k| beams[k] + n[k]);
        }
    }
    println!("shots, own/in sight/out of it: {shells:?}");
    println!("beams, own/in sight/out of it: {beams:?}");
    ensure!(shells.iter().all(|&n| n > 0), "every kind of shot: {shells:?}");
    ensure!(beams[0] > 0 && beams[1] > 0, "beams of both sides seen: {beams:?}");
    Ok(())
}

/// A frame's shots against the sim's: observer `o`'s own side's and those it
/// `sees`, each as the sim has it now and had it a tick ago, and no other. One
/// with no `ShotLook` (a gun's at a rocket: its trace is what is seen) shows to
/// nobody. How many are its own, in its sight and out of it.
fn check_shots(
    rt: &Runtime,
    world: &World,
    view: &View<'_>,
    w: &RenderWorld,
    o: u32,
    sees: &dyn Fn(f32, f32) -> bool,
) -> Result<[usize; 3]> {
    let (now, was) = (
        frame_rows(view, w, "ShotMotion")?,
        frame_rows(view, w, "ShotMotion.prev")?,
    );
    let looks = frame_rows(view, w, "ShotLook")?;
    ensure!(
        looks.keys().eq(now.keys()),
        "shot appearance visibility differs from motion"
    );
    let motions: BTreeMap<u64, Vec<u8>> = rt.rows(world, "ShotMotion")?.into_iter().collect();
    let before: BTreeMap<u64, Vec<u8>> = rt.shadow_rows(world, "ShotMotion")?.into_iter().collect();
    let shots: BTreeMap<u64, Vec<u8>> = rt.rows(world, "Shot")?.into_iter().collect();
    let looking: BTreeMap<u64, Vec<u8>> = rt.rows(world, "ShotLook")?.into_iter().collect();
    let mut kinds = [0; 3];
    for (e, shot) in &shots {
        if !looking.contains_key(e) {
            ensure!(!now.contains_key(e), "shot {e:#x} has no look and shows");
            continue;
        }
        ensure!(shot.len() == size_of::<Shot>(), "a `Shot`'s bytes");
        let shot = unsafe { shot.as_ptr().cast::<Shot>().read_unaligned() };
        let at = |k: usize| f32::from_le_bytes(motions[e][k..k + 4].try_into().unwrap());
        let kind = match shot.ally == o {
            true => 0,
            false if sees(at(0), at(8)) => 1,
            false => 2,
        };
        let shows = |m: &BTreeMap<u64, Vec<u8>>| m.get(e).filter(|_| kind < 2).cloned();
        ensure!(
            now.get(e) == shows(&motions).as_ref() && was.get(e) == shows(&before).as_ref(),
            "tick {} observer {o}: shot {e:#x}, {}",
            world.tick,
            ["its own", "in sight", "out of sight"][kind]
        );
        kinds[kind] += 1;
    }
    ensure!(now.keys().all(|e| shots.contains_key(e)), "a shot the sim has not");
    ensure!(frame_rows(view, w, "Shot")?.is_empty(), "`Shot` reached observer {o}");
    Ok(kinds)
}

/// [`check_shots`] for the beams: one shows whole to whom sees either end.
fn check_beams(
    rt: &Runtime,
    world: &World,
    view: &View<'_>,
    w: &RenderWorld,
    o: u32,
    sees: &dyn Fn(f32, f32) -> bool,
) -> Result<[usize; 3]> {
    let (now, was) = (frame_rows(view, w, "BeamLine")?, frame_rows(view, w, "BeamLine.prev")?);
    let lines: BTreeMap<u64, Vec<u8>> = rt.rows(world, "BeamLine")?.into_iter().collect();
    let before: BTreeMap<u64, Vec<u8>> = rt.shadow_rows(world, "BeamLine")?.into_iter().collect();
    let mut kinds = [0; 3];
    let mut shown = 0;
    for (e, beam) in rt.rows(world, "Beam")? {
        // After its owner, weapon, birth and slot.
        let side = u32::from_le_bytes(beam[28..32].try_into().unwrap());
        // Its last word: what it met (0: nothing).
        let hit = u32::from_le_bytes(beam[84..88].try_into().unwrap());
        let at = |k: usize| f32::from_le_bytes(lines[&e][4 * k..4 * k + 4].try_into().unwrap());
        let kind = match side == o {
            true => 0,
            false if sees(at(0), at(2)) || hit != 0 && sees(at(3), at(5)) => 1,
            false => 2,
        };
        let shows = |m: &BTreeMap<u64, Vec<u8>>| m.get(&e).filter(|_| kind < 2).cloned();
        ensure!(
            now.get(&e) == shows(&lines).as_ref() && was.get(&e) == shows(&before).as_ref(),
            "tick {} observer {o}: beam {e:#x} of {side}, kind {kind}",
            world.tick
        );
        shown += (kind < 2) as usize;
        kinds[kind] += 1;
    }
    ensure!(now.len() == shown, "a beam the sim has not");
    ensure!(frame_rows(view, w, "Beam")?.is_empty(), "`Beam` reached observer {o}");
    Ok(kinds)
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
        let (mut rt, mut world) = runtime_for(&s, 2, PARAM)?;
        for _ in 0..TICKS {
            rt.tick(&mut world, 2)?;
        }
        rt.digest(&world)?.total
    };
    let (mut rt, mut world) = runtime_for(&s, 2, PARAM)?;
    let worlds = [render_world(&rt)?, render_world(&rt)?, render_world(&rt)?];
    // An `fx` channel each observer (the two allyteams, then the
    // spectator): the tick sends on the first, and what it sent goes to
    // all.
    let hubs = [Channels::new(), Channels::new(), Channels::new()];
    let observers = [0, 1, SPECTATOR];
    let fx: Vec<Arc<Channel>> = hubs.iter().map(|h| h.get(ae_abi::name_id("fx")).unwrap()).collect();
    let mut fx_check = FxCheck::default();
    let mut writers: Vec<_> = worlds.iter().map(|w| w.writer().unwrap()).collect();
    let mut readers: Vec<_> = worlds.iter().map(|w| w.reader().unwrap()).collect();
    let (mut recycled, mut removed) = (BTreeSet::new(), BTreeSet::new());
    let mut shells = [0usize; 3];
    let mut ever = None;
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
            rt.stream(&mut world, observers[o], 2, &mut frame)?;
            frame.publish(world.tick);
        }
        let live: BTreeSet<u64> = rt.rows(&world, "Position")?.into_iter().map(|(e, _)| e).collect();
        let effects: BTreeMap<u64, Vec<u8>> = rt.rows(&world, "Fx")?.into_iter().collect();
        let t = world.tick;
        let stamped = coverage_of(&rt, &world, &s)?;
        check_visibility(&rt, &world, &stamped, &mut ever)?;
        removed.extend(live_before.difference(&live).copied());
        fx_check.spectator(t, &sent, &shared(&fx[2].shared()).1, &effects)?;
        for (o, reader) in readers.iter_mut().take(2).enumerate() {
            let view = reader.acquire().unwrap();
            fx_check.observer(o, t, &sent, sent.len(), &fx[o], &effects, &stamped)?;
            bones += check_bones(
                &rt,
                &world,
                &view,
                &worlds[o],
                &format!("tick {} observer {o}", world.tick),
            )?;
            let sees = |x: f32, y: f32| stamped.sees(o, x, y).0;
            let n = check_shots(&rt, &world, &view, &worlds[o], o as u32, &sees)?;
            shells = [0, 1, 2].map(|k| shells[k] + n[k]);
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
    println!("shots, own/in sight/out of it: {shells:?}");
    ensure!(shells[0] > 0 && shells[1] > 0, "no shot reached a frame: {shells:?}");
    ensure!(!removed.is_empty(), "no unit was removed");
    ensure!(!recycled.is_empty(), "no unit on a recycled index reached R");
    ensure!(bones > 0, "no custom bone reached R");
    ensure!(!fx_check.lasting.is_empty(), "no death's explosion reached the channel");
    ensure!(fx_check.transient > 0, "no effect of no lifetime reached the channel");
    ensure!(!fx_check.scripts_hold.is_empty(), "no effect a script held");
    println!(
        "{} removed, {} on recycled indices, {bones} custom bone rows over {TICKS} ticks; {fx_check}",
        removed.len(),
        recycled.len(),
    );
    Ok(())
}

/// Radar records from a fight of 250 units a side ([`radar_fight`]): an
/// explosion lasts 20 s, so the allyteams' sight changes while some are
/// held and their radar records are replaced by full ones.
#[test]
fn effects_on_radar_only_reach_the_buffer_as_radar_records() -> Result<()> {
    let fx_check = radar_fight(250, "20.0", "150.0")?;
    println!(
        "{} radar records sent, {} lasting, {} came into sight",
        fx_check.radar_sent,
        fx_check.radar_lasting.len(),
        fx_check.upgrades
    );
    ensure!(fx_check.transient > 0, "no effect of no lifetime in sight");
    ensure!(fx_check.radar_sent > 0, "no radar record of no lifetime the fight made");
    ensure!(
        fx_check.radar_on_unit > 0,
        "no radar record of an effect on a unit (nothing for radar to zero)"
    );
    ensure!(fx_check.capped > 0, "no tick past the cap");
    ensure!(fx_check.unseen > 0, "no effect outside sight and radar");
    ensure!(!fx_check.radar_lasting.is_empty(), "no lasting radar record");
    ensure!(fx_check.upgrades > 0, "no lasting radar record came into sight");
    Ok(())
}

/// The held cap through the stream system: a fight of 450 units a side
/// ([`radar_fight`]) whose explosions last 100 s, so an observer's buffer
/// fills with [`RADAR_FX_HELD`] lasting radar records and later deaths on
/// its radar only are left out (the check allows that only at the cap).
/// A unit sees 100 m, not the other test's 150: more deaths are out of
/// sight, so the cap is passed by far and not by a few deaths that any
/// change to how units fight or move may take away.
#[test]
fn lasting_radar_records_stop_at_the_held_cap() -> Result<()> {
    let fx_check = radar_fight(450, "100.0", "100.0")?;
    ensure!(
        fx_check.held_full > 0,
        "no observer's buffer held {RADAR_FX_HELD} radar records"
    );
    ensure!(fx_check.held_out > 0, "no lasting effect on radar left out at the cap");
    Ok(())
}

/// A fight of `side` units a side for 3,000 ticks, on Skirmish's defs
/// changed so that a unit sees `los` m (short of every weapon's range) and
/// has radar to 250 m, and a factory sees 100 m and has radar to 300 m;
/// so shots, hits and deaths across the front are on the other
/// allyteam's radar and out of its sight, and the far side of the map is
/// in neither; and an explosion lasts `life` seconds. Every 30 ticks the
/// test adds 100 copies of a sent effect at points the first allyteam had
/// on radar only a tick ago, past [`RADAR_FX_TICK`], and 20 at points it
/// had in neither. The buffers are checked each tick as in the fight
/// above ([`FxCheck`]), with the spectator's.
fn radar_fight(side: u64, life: &str, los: &str) -> Result<FxCheck> {
    const TICKS: u64 = 4000;
    let param: u64 = 500 << 24 | side << 40;
    let content = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../games/skirmish/content");
    let units = std::fs::read_to_string(content.join("defs/units.json"))?;
    let (unit, factory) = (
        "\"los\": 350.0,\n          \"radar\": 0.0",
        "\"los\": 500.0,\n          \"radar\": 1500.0",
    );
    // (Those of `unit`, which the others extend; the naval units have their own.)
    let at = units.find("\n    \"unit\": {").context("units.json's `unit`")?;
    let (others, own) = units.split_at(at);
    ensure!(
        own.matches(unit).count() == 1 && others.matches(factory).count() == 1,
        "units.json's sensors moved"
    );
    let own = own.replace(unit, &format!("\"los\": {los},\n          \"radar\": 250.0"));
    let units = others.replace(factory, "\"los\": 100.0,\n          \"radar\": 300.0") + &own;
    // The explosions (a unit's death's and the factory's) last `life` s, so
    // units that come up later see some.
    let mut effects = std::fs::read_to_string(content.join("data/effects.json"))?;
    for name in ["explosion", "unit_blast"] {
        let at = format!("\"name\": \"{name}\",\n      \"life\": ");
        let old = format!("{at}1.5,");
        ensure!(effects.matches(&old).count() == 1, "effects.json's {name} moved");
        effects = effects.replace(&old, &format!("{at}{life},"));
    }
    let overlay = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("skirmish_stream_radar_{side}"));
    std::fs::create_dir_all(overlay.join("defs"))?;
    std::fs::create_dir_all(overlay.join("data"))?;
    std::fs::write(overlay.join("defs/units.json"), units)?;
    std::fs::write(overlay.join("data/effects.json"), effects)?;
    let s = setup_with(Some(&overlay))?;
    let (mut rt, mut world) = runtime_for(&s, 2, param)?;
    let worlds = [render_world(&rt)?, render_world(&rt)?, render_world(&rt)?];
    let mut writers: Vec<_> = worlds.iter().map(|w| w.writer().unwrap()).collect();
    let hubs = [Channels::new(), Channels::new(), Channels::new()];
    let observers = [0, 1, SPECTATOR];
    let fx: Vec<Arc<Channel>> = hubs.iter().map(|h| h.get(ae_abi::name_id("fx")).unwrap()).collect();
    let mut fx_check = FxCheck::default();
    let mut last: Option<Coverage> = None;
    let mut added = 0;
    for _ in 0..TICKS {
        rt.set_channels(hubs[0].clone());
        rt.tick(&mut world, 2)?;
        let mut sent: Vec<Rec> = fx[0].take_sent().iter().map(|r| rec(r)).collect();
        let own = sent.len();
        // Every 30 ticks: 100 copies of the first sent at the cells
        // allyteam 0 had on radar only, 20 at cells it had in neither.
        if world.tick % 30 == 0
            && let (Some(c), Some(&first)) = (&last, sent.first())
        {
            let g = &c.grid;
            let cells = || (0..g.height).flat_map(|y| (0..g.width).map(move |x| (x, y)));
            let radar_only = cells().filter(|&(x, y)| c.radar[0].get(x, y) && !c.los[0].get(x, y));
            let neither = cells().filter(|&(x, y)| !c.radar[0].get(x, y) && !c.los[0].get(x, y));
            for (k, (x, y)) in radar_only.take(100).chain(neither.take(20)).enumerate() {
                let mut r = first;
                r.pos[0] = (x as f32 + 0.5) * g.cell_size;
                r.pos[2] = (y as f32 + 0.5) * g.cell_size;
                r.bytes[32..36].copy_from_slice(&r.pos[0].to_le_bytes());
                r.bytes[40..44].copy_from_slice(&r.pos[2].to_le_bytes());
                // Told apart by their seeds.
                r.bytes[84..88].copy_from_slice(&(k as u32).to_le_bytes());
                sent.push(r);
                added += 1;
            }
        }
        for c in &fx {
            c.send(sent.iter().map(|r| &r.bytes[..]));
        }
        for (o, writer) in writers.iter_mut().enumerate() {
            rt.set_channels(hubs[o].clone());
            let mut frame = writer.begin();
            rt.stream(&mut world, observers[o], 2, &mut frame)?;
            frame.publish(world.tick);
        }
        let effects: BTreeMap<u64, Vec<u8>> = rt.rows(&world, "Fx")?.into_iter().collect();
        let t = world.tick;
        let stamped = coverage_of(&rt, &world, &s)?;
        fx_check.spectator(t, &sent, &shared(&fx[2].shared()).1, &effects)?;
        for (o, c) in fx.iter().take(2).enumerate() {
            fx_check.observer(o, t, &sent, own, c, &effects, &stamped)?;
        }
        last = Some(stamped);
    }
    println!("{side} a side that see {los} m, explosions of {life} s: {added} copies added; {fx_check}");
    Ok(fx_check)
}

/// What [`FxCheck`] saw over a run, and what it keeps between ticks.
#[derive(Default)]
struct FxCheck {
    /// Effects of no lifetime in full, lasting effects' ids.
    transient: usize,
    lasting: BTreeSet<u64>,
    /// Those a script held (their ids).
    scripts_hold: BTreeSet<u64>,
    /// Shots' lines seen from their far end alone.
    lines: usize,
    /// Radar records of no lifetime, lasting ones (ids), lasting ones
    /// upgraded in place, and the observers' ticks a cap held some back.
    radar_once: usize,
    radar_lasting: BTreeSet<u64>,
    upgrades: usize,
    capped: usize,
    /// The most lasting radar records an observer's buffer held at once,
    /// and the observers' ticks it held [`RADAR_FX_HELD`].
    held_most: usize,
    held_full: usize,
    /// Lasting effects on an observer's radar only and not in its buffer
    /// (allowed only at the cap), summed over the observers' ticks.
    held_out: usize,
    /// Effects of no lifetime sent outside an observer's sight and radar.
    unseen: usize,
    /// Radar records of no lifetime from the tick's own sends (not the
    /// test's copies), and of those, the ones on a unit (`FX_ATTACHED`
    /// or a `from`): what radar zeroes.
    radar_sent: usize,
    radar_on_unit: usize,
    /// Per observer: the ack the client gave each lasting effect, and
    /// the radar records held at the last check.
    acked: [BTreeMap<u64, u64>; 2],
    on_radar: [BTreeSet<u64>; 2],
}

impl std::fmt::Display for FxCheck {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} lines seen from their far end; {} effects of no lifetime and {} explosions on the channel, {} outside sight and radar; radar records: {} of no lifetime ({} from the sim's sends, {} of them on a unit; {} capped), {} explosions ({} held at most, {} observer-ticks at the cap, {} left out there), {} upgraded",
            self.lines,
            self.transient,
            self.lasting.len(),
            self.unseen,
            self.radar_once,
            self.radar_sent,
            self.radar_on_unit,
            self.capped,
            self.radar_lasting.len(),
            self.held_most,
            self.held_full,
            self.held_out,
            self.upgrades
        )
    }
}

/// Whether a script holds the effect of this `Fx` row.
fn is_held(bytes: &[u8]) -> bool {
    u32::from_le_bytes(bytes[64..68].try_into().unwrap()) & FX_HELD != 0
}

/// A lasting effect's place (x, nav y) from its `Fx` row.
fn effect_xy(bytes: &[u8]) -> (f32, f32) {
    let f = |at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    (f(8), f(16))
}

impl FxCheck {
    /// The spectator's buffer at tick `t`: every effect, in full; no
    /// radar record.
    fn spectator(&self, t: u64, sent: &[Rec], records: &[Rec], effects: &BTreeMap<u64, Vec<u8>>) -> Result<()> {
        let mut want: Vec<_> = sent.iter().map(|r| r.bytes).collect();
        let mut got: Vec<_> = records.iter().filter(|r| r.id == 0).map(|r| r.bytes).collect();
        want.sort_unstable();
        got.sort_unstable();
        ensure!(got == want, "tick {t} spectator: not every effect of no lifetime");
        ensure!(
            records.iter().all(|r| r.flags & FX_RADAR == 0),
            "tick {t} spectator: a radar record"
        );
        let ids: BTreeSet<u64> = records.iter().map(|r| r.id).filter(|&id| id != 0).collect();
        ensure!(
            effects.keys().all(|e| ids.contains(e)),
            "tick {t} spectator: a lasting effect missing"
        );
        Ok(())
    }

    /// Allyteam `o`'s buffer at tick `t` against what the tick sent (its
    /// own: the first `own`, then the test's copies), the live `Fx` rows
    /// and the coverage stamped for the frame; then the client's turn: it
    /// acknowledges what it has not drawn.
    #[allow(clippy::too_many_arguments)]
    fn observer(
        &mut self,
        o: usize,
        t: u64,
        sent: &[Rec],
        own: usize,
        fx: &Channel,
        effects: &BTreeMap<u64, Vec<u8>>,
        stamped: &Coverage,
    ) -> Result<()> {
        // Line of sight, radar.
        let sees = |x: f32, y: f32| stamped.sees(o, x, y);
        // `FX_LINE` without `FX_MISSED`, and its far end (`local`).
        let far = |r: &Rec| {
            let at = |k: usize| f32::from_le_bytes(r.bytes[k..k + 4].try_into().unwrap());
            r.flags & (FX_LINE | FX_MISSED) == FX_LINE && sees(at(92), at(100)).0
        };
        // Of a shot's line the far end shows it whole.
        let how = |r: &Rec| match sees(r.pos[0], r.pos[2]) {
            near if near.0 || !far(r) => near,
            _ => (true, true),
        };
        self.lines += sent.iter().filter(|r| !sees(r.pos[0], r.pos[2]).0 && far(r)).count();
        let (observer, records) = shared(&fx.shared());
        ensure!(
            observer == o as u32 + 1,
            "tick {t}: the buffer is observer {observer}'s"
        );
        // Of no lifetime: in sight as sent, radar-only as radar records
        // (the first RADAR_FX_TICK sent), none outside both.
        let mut want: Vec<_> = sent
            .iter()
            .filter(|r| how(r).0)
            .map(|r| {
                let mut bytes = r.bytes;
                if !sees(r.pos[0], r.pos[2]).0 {
                    bytes[64..72].fill(0); // A visible hit alone hides the shooter.
                }
                bytes
            })
            .collect();
        let radar_only: Vec<(usize, &Rec)> = sent
            .iter()
            .enumerate()
            .filter(|(_, r)| how(r) == (false, true))
            .collect();
        self.capped += usize::from(radar_only.len() > RADAR_FX_TICK);
        for (_, r) in radar_only.iter().take(RADAR_FX_TICK).filter(|(k, _)| *k < own) {
            self.radar_sent += 1;
            let from = u64::from_le_bytes(r.bytes[64..72].try_into().unwrap());
            self.radar_on_unit += usize::from(r.flags & FX_ATTACHED != 0 || from != 0);
        }
        let radar_only: Vec<&Rec> = radar_only.into_iter().map(|(_, r)| r).collect();
        self.unseen += sent.iter().filter(|r| how(r) == (false, false)).count();
        let mut want_radar: Vec<_> = radar_only.iter().take(RADAR_FX_TICK).map(|r| radar(r)).collect();
        let once = records.iter().filter(|r| r.id == 0);
        let mut got: Vec<_> = once
            .clone()
            .filter(|r| r.flags & FX_RADAR == 0)
            .map(|r| r.bytes)
            .collect();
        let mut got_radar: Vec<_> = once.filter(|r| r.flags & FX_RADAR != 0).map(|r| r.bytes).collect();
        for v in [&mut want, &mut got, &mut want_radar, &mut got_radar] {
            v.sort_unstable();
        }
        ensure!(
            got == want,
            "tick {t} observer {o}: {} effects of no lifetime, {} sent in sight",
            got.len(),
            want.len()
        );
        ensure!(
            got_radar == want_radar,
            "tick {t} observer {o}: {} radar records of no lifetime, {} sent on radar only",
            got_radar.len(),
            want_radar.len()
        );
        self.transient += got.len();
        self.radar_once += got_radar.len();
        // Lasting: each live, each once; in full or as a radar record.
        let held: Vec<&Rec> = records.iter().filter(|r| r.id != 0).collect();
        let ids: BTreeSet<u64> = held.iter().map(|r| r.id).collect();
        ensure!(ids.len() == held.len(), "tick {t} observer {o}: a lasting effect twice");
        let mut held_radar = BTreeSet::new();
        for r in &held {
            let flags = match effects.get(&r.id) {
                // (An aircraft's smoke is in the air.)
                Some(e) if is_held(e) => FX_HELD | FX_ATTACHED | FX_JOINT | FX_AIR | u32::MAX << FX_BONE_SHIFT,
                _ => FX_RADAR,
            };
            ensure!(
                effects.contains_key(&r.id) && r.expires >= t && r.start < t && r.flags & !flags == 0,
                "tick {t} observer {o}: {r:?} is no live lasting effect"
            );
            let (x, y) = effect_xy(&effects[&r.id]);
            if r.flags & FX_RADAR != 0 {
                ensure!(
                    r.bytes == radar(r) && !sees(x, y).0,
                    "tick {t} observer {o}: radar record {r:?} in sight or not zeroed"
                );
                held_radar.insert(r.id);
                self.radar_lasting.insert(r.id);
            } else if self.on_radar[o].remove(&r.id) {
                // Upgraded in place: unacknowledged, for the client to
                // draw.
                ensure!(r.ack == 0, "tick {t} observer {o}: an upgrade kept its ack");
                self.acked[o].remove(&r.id);
                self.upgrades += 1;
            }
            if let Some(&at) = self.acked[o].get(&r.id) {
                ensure!(r.ack == at, "tick {t} observer {o}: {:#x} lost its ack", r.id);
            }
            self.lasting.insert(r.id);
        }
        self.held_most = self.held_most.max(held_radar.len());
        self.held_full += usize::from(held_radar.len() == RADAR_FX_HELD);
        ensure!(
            held_radar.len() <= RADAR_FX_HELD,
            "tick {t} observer {o}: {} radar records held",
            held_radar.len()
        );
        for (e, bytes) in effects {
            let (x, y) = effect_xy(bytes);
            if is_held(bytes) {
                ensure!(
                    ids.contains(e) == sees(x, y).0,
                    "tick {t} observer {o}: held effect {e:#x} in the buffer and not in sight, or the reverse"
                );
                self.scripts_hold.insert(*e);
                if !ids.contains(e) {
                    self.acked[o].remove(e);
                }
                continue;
            }
            match sees(x, y) {
                (true, _) => ensure!(
                    ids.contains(e) && !held_radar.contains(e),
                    "tick {t} observer {o}: lasting effect {e:#x} in sight, not in full in the buffer"
                ),
                (false, true) if !ids.contains(e) => {
                    ensure!(
                        held_radar.len() == RADAR_FX_HELD,
                        "tick {t} observer {o}: lasting effect {e:#x} on radar, not in the buffer"
                    );
                    self.held_out += 1;
                }
                _ => {}
            }
        }
        self.on_radar[o] = held_radar;
        // The client's turn.
        let mut turn = fx.begin(Side::Render);
        for r in turn.shared[8..].as_chunks_mut::<104>().0 {
            if r[24..32] == [0; 8] {
                r[24..32].copy_from_slice(&t.to_le_bytes());
                let id = u64::from_le_bytes(r[..8].try_into().unwrap());
                if id != 0 {
                    self.acked[o].insert(id, t);
                }
            }
        }
        fx.commit(Side::Render, turn.shared);
        Ok(())
    }
}

/// A new observer on the same `fx` channel (the client's Y): the buffer is
/// emptied and holds only what the new allyteam sees, every lasting effect
/// unacknowledged again, so the client starts it part way.
#[test]
fn a_new_observer_starts_the_fx_buffer_over() -> Result<()> {
    const UNITS: u64 = 200;
    const PARAM: u64 = 500 << 24 | UNITS << 40;
    let s = setup()?;
    let (mut rt, mut world) = runtime_for(&s, 2, PARAM)?;
    let world_r = render_world(&rt)?;
    let mut writer = world_r.writer().unwrap();
    let hub = Channels::new();
    let fx = hub.get(ae_abi::name_id("fx")).unwrap();
    rt.set_channels(hub);
    let mut stream = |rt: &mut Runtime, world: &mut World, o: u32| -> Result<()> {
        let mut frame = writer.begin();
        rt.stream(world, o, 2, &mut frame)?;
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
    let stamped = coverage_of(&rt, &world, &s)?;
    let (observer, records) = shared(&fx.shared());
    ensure!(observer == 2, "the buffer is observer 1's: {observer}");
    for r in &records {
        let (los, radar) = stamped.sees(1, r.pos[0], r.pos[2]);
        match r.flags & FX_RADAR {
            0 => ensure!(los, "{r:?}: not in observer 1's sight"),
            _ => ensure!(!los && radar, "{r:?}: a radar record not on observer 1's radar alone"),
        }
        ensure!(r.ack == 0, "{r:?}: still acknowledged");
    }
    println!("after {ticks} ticks, {} records for the new observer", records.len());
    Ok(())
}
