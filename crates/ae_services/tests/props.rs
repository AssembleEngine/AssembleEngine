//! Skirmish's props on its own map, the Mesas, as its sim has them: an entity
//! for each, what each class may walk through, the routes between the bases,
//! and what a player is told of one that was destroyed.

use ae_abi::name_id;
use ae_bot::{MOVE, unit_command};
use ae_catalog::Catalog;
use ae_map::GameMap;
use ae_map::props::{PROPS_JSON, Props};
use ae_nav::math::{CellPos, WorldPos};
use ae_nav::nav::hierarchy::NavHierarchy;
use ae_nav::obstacles::{Obstacles, Shape};
use ae_sdk::nav::{Obstacle, Position};
use ae_sdk::spatial::Cover;
use ae_services::catalog::CatalogPlugin;
use ae_services::model::ModelPlugin;
use ae_services::nav::{NavPlugin, classes};
use ae_services::sensors::SensorsPlugin;
use ae_services::spatial::SpatialPlugin;
use ae_sim::input::TickBundle;
use ae_sim::runtime::{Runtime, RuntimeConfig, World};
use ae_store::ComponentId;
use ae_store::pages::PagePool;
use ae_store::render::{RenderWorld, View};
use anyhow::{Context, Result, ensure};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn games() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../games/skirmish")
}

/// The game on the Mesas, and the map's props.
fn game(workers: usize) -> Result<(Runtime, Props, NavPlugin)> {
    let mut vfs = ae_vfs::Vfs::new();
    vfs.mount_dir(games().join("content"))?;
    game_of(vfs, workers)
}

/// The content with nothing left of the dead, for a battle that is about the
/// props.
fn no_wrecks() -> Result<ae_vfs::Vfs> {
    let mut vfs = ae_vfs::Vfs::new();
    vfs.mount_dir(games().join("content"))?;
    let mut defs: serde_json::Value = serde_json::from_slice(&vfs.read("defs/units.json")?)?;
    for def in defs["defs"].as_object_mut().context("defs")?.values_mut() {
        def["components"]
            .as_object_mut()
            .context("components")?
            .remove("Remains");
    }
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("props-no-wrecks");
    std::fs::create_dir_all(dir.join("defs"))?;
    std::fs::write(dir.join("defs/units.json"), serde_json::to_vec(&defs)?)?;
    vfs.mount_dir(dir)?;
    Ok(vfs)
}

/// The game of this content on the Mesas.
fn game_of(vfs: ae_vfs::Vfs, workers: usize) -> Result<(Runtime, Props, NavPlugin)> {
    game_from(vfs, workers, None)
}

/// [`game_of`], its bases where `starts` says.
fn game_from(
    mut vfs: ae_vfs::Vfs,
    workers: usize,
    starts: Option<Vec<[f32; 2]>>,
) -> Result<(Runtime, Props, NavPlugin)> {
    vfs.mount_dir(games().join("maps/mesas"))?;
    from_mounts(vfs, workers, starts)
}

/// The game of these mounts, the map among them.
fn game_as_mounted(vfs: ae_vfs::Vfs, workers: usize) -> Result<(Runtime, Props, NavPlugin)> {
    from_mounts(vfs, workers, None)
}

fn from_mounts(vfs: ae_vfs::Vfs, workers: usize, starts: Option<Vec<[f32; 2]>>) -> Result<(Runtime, Props, NavPlugin)> {
    let map = GameMap::load(&vfs)?;
    let terrain = Arc::new(map.to_terrain());
    let props = Props::load(
        &vfs,
        PROPS_JSON,
        [terrain.geom.world_width(), terrain.geom.world_height()],
    )?
    .context("the map's props")?;
    let nav = NavPlugin {
        props: Some(Arc::new(props.clone())),
        ..NavPlugin::loaded(terrain, starts.unwrap_or(map.info.starts.clone()))
    };
    let wasm = ae_sim::build::game("skirmish")?;
    let schema = ae_sim::schema::Schema::from_module(&wasm)?;
    let plugins: Vec<Arc<dyn ae_sim::host::HostPlugin>> = vec![
        Arc::new(nav.clone()),
        Arc::new(SpatialPlugin::new(nav.extent(), 64.0)),
        Arc::new(SensorsPlugin::new(nav.extent())),
        Arc::new(CatalogPlugin::new(Arc::new(Catalog::load(&vfs, "defs", &schema)?))),
        Arc::new(ModelPlugin::from_content(&vfs)?),
    ];
    let cfg = RuntimeConfig {
        max_workers: workers,
        ..RuntimeConfig::default()
    };
    Ok((Runtime::with_hosts(&wasm, cfg, plugins)?, props, nav))
}

fn rows<T: Copy>(rt: &Runtime, world: &World, name: &str) -> Result<BTreeMap<u64, T>> {
    let read = |(e, b): (u64, Vec<u8>)| {
        assert_eq!(b.len(), size_of::<T>(), "{name}");
        // SAFETY: a component's bytes, of its size.
        (e, unsafe { b.as_ptr().cast::<T>().read_unaligned() })
    };
    Ok(rt.rows(world, name)?.into_iter().map(read).collect())
}

/// The game's `Prop`.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
struct Prop {
    index: u32,
    _kind: u32,
    foot: f32,
    top: f32,
}

/// A prop's model's triangles as the client draws them, on the ground `v`: as
/// `loadStill` (`units_common.glsl`), worked out on its own.
fn drawn(
    model: &ae_model::Model,
    p: &ae_map::props::Prop,
    v: &ae_ground::version::GroundVersion,
) -> Vec<[[f32; 3]; 3]> {
    let &ae_map::props::Prop(_, x, z, turn, radius, sink, lean) = p;
    let ground = |x: f32, z: f32| ae_ground::sample::height(v, 8.0, x, z);
    let reach = radius.max(4.0);
    let slope = [
        (ground(x + reach, z) - ground(x - reach, z)) / (2.0 * reach),
        (ground(x, z + reach) - ground(x, z - reach)) / (2.0 * reach),
    ];
    let n = [-slope[0] * lean, 1.0, -slope[1] * lean];
    let len = ae_math::sqrt(n.iter().map(|c| c * c).sum::<f32>());
    let n = n.map(|c| c / len);
    let (sin, cos) = (ae_math::sin(turn.to_radians()), ae_math::cos(turn.to_radians()));
    let scale = radius / model.footprint();
    let place = |v: [f32; 3]| {
        let [a, b, c] = v.map(|c| c * scale);
        // Turned about +y, then by the shortest arc from +y to `n`.
        let (a, c) = (a * cos + c * sin, c * cos - a * sin);
        let axis = [n[2], 0.0, -n[0]];
        let cross = [-axis[2] * b, axis[2] * a - axis[0] * c, axis[0] * b];
        let dot = (axis[0] * a + axis[2] * c) / (1.0 + n[1]);
        [
            x + a * n[1] + cross[0] + axis[0] * dot,
            ground(x, z) - sink + b * n[1] + cross[1],
            z + c * n[1] + cross[2] + axis[2] * dot,
        ]
    };
    let mut out = Vec::new();
    for p in &model.primitives {
        let of = &model.indices[p.first_index as usize..][..p.index_count as usize];
        let at = |i: u32| place(model.vertices[(p.first_vertex + i) as usize].position);
        out.extend(of.as_chunks::<3>().0.iter().map(|t| t.map(at)));
    }
    out
}

/// Whether the segment from `a` along `d` meets a triangle.
fn meets(t: &[[f32; 3]; 3], a: [f32; 3], d: [f32; 3]) -> bool {
    let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross = |a: [f32; 3], b: [f32; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let (e, f, o) = (sub(t[1], t[0]), sub(t[2], t[0]), sub(a, t[0]));
    let (p, q) = (cross(d, f), cross(o, e));
    let det = dot(e, p);
    if det.abs() < 1e-9 {
        return false;
    }
    let (u, v, w) = (dot(o, p) / det, dot(d, q) / det, dot(f, q) / det);
    u >= 0.0 && v >= 0.0 && u + v <= 1.0 && (0.0..=1.0).contains(&w)
}

/// A shot ends on the rocks that are drawn: of level lines past a rock that
/// meet it or its cover above the ground, most meet both. Every rock is cover
/// and a tree and a log are not.
#[test]
fn rocks_stop_shots_where_they_are_drawn() -> Result<()> {
    let (mut rt, props, nav) = game(1)?;
    let mut world = rt.world_for(0, 1)?;
    rt.tick(&mut world, 1)?;
    let kinds: BTreeMap<u64, Prop> = rows(&rt, &world, "Prop")?;
    let covers: BTreeMap<u64, Cover> = rows(&rt, &world, "Cover")?;
    let places: BTreeMap<u64, Position> = rows(&rt, &world, "Position")?;
    let entity: BTreeMap<u32, u64> = kinds.iter().map(|(e, p)| (p.index, *e)).collect();
    let ground = &nav.start_terrain().ground;
    for (k, kind) in props.kinds.iter().enumerate() {
        let rock = !kind.contains("tree") && kind != "log";
        let file = games().join(format!("content/models/props/{kind}.aemodel"));
        let model = ae_model::Model::from_bytes(&std::fs::read(file)?)?;
        let of_kind = props.props.iter().enumerate().filter(|p| p.1.0 == k as u32);
        let (mut both, mut either) = (0, 0);
        for (i, p) in of_kind.step_by(60).take(12) {
            let e = entity[&(i as u32)];
            let drawn = drawn(&model, p, ground);
            // Leaning, its highest point is a little off.
            let top = drawn.iter().flatten().fold(f32::MIN, |m, v| m.max(v[1]));
            ensure!(
                (kinds[&e].top - top).abs() < 0.45 * p.4 && kinds[&e].foot < top,
                "{kind} {i}: {:?}, drawn up to {top}",
                kinds[&e]
            );
            ensure!(covers.contains_key(&e) == rock);
            if !rock {
                continue;
            }
            let (c, at) = (&covers[&e], places[&e]);
            let solid = ae_spatial::solid::Solid {
                ground: [at.x, c.foot, at.y],
                rot: c.rot,
                centre: c.centre,
                shape: ae_spatial::solid::Shape::Ellipsoid(c.half),
            };
            // Level lines through a grid over it, from all sides.
            for n in 0..8 * 15 * 9 {
                let (way, across, up) = (n % 8, n / 8 % 15, n / 120);
                let turn = way as f32 * std::f32::consts::PI / 8.0 + 0.1;
                let (sin, cos) = (ae_math::sin(turn), ae_math::cos(turn));
                let off = (across as f32 - 7.0) / 7.0 * 1.2 * p.4;
                let h = top - (up as f32 + 0.5) / 9.0 * 1.4 * p.4;
                let d = [cos * 4.0 * p.4, 0.0, sin * 4.0 * p.4];
                let from = [p.1 - sin * off - 0.5 * d[0], h, p.2 + cos * off - 0.5 * d[2]];
                let to = [from[0] + d[0], h, from[2] + d[2]];
                let cover = solid.enter(from, to);
                let mesh = drawn.iter().any(|t| meets(t, from, d));
                // Not what the ground hides.
                let nearest = cover.unwrap_or(0.5);
                if h < ae_ground::sample::height(ground, 8.0, from[0] + d[0] * nearest, from[2] + d[2] * nearest) {
                    continue;
                }
                either += usize::from(mesh || cover.is_some());
                both += usize::from(mesh && cover.is_some());
            }
        }
        if rock {
            eprintln!("{kind}: of {either} lines that meet it or its cover, {both} meet both");
            let least = if kind == "cliff" { 60 } else { 72 };
            ensure!(
                either > 200 && both * 100 >= either * least,
                "{kind}: {both} of {either}"
            );
        }
    }
    Ok(())
}

/// What stands in the way is what is drawn: at the height of a unit, nearly
/// all of each rock and log is in its obstacle, and the obstacle reaches no
/// farther than it. (A tree's is its trunk.)
#[test]
fn obstacles_are_where_the_models_are() -> Result<()> {
    let (mut rt, props, _) = game(1)?;
    let mut world = rt.world_for(0, 1)?;
    rt.tick(&mut world, 1)?;
    let kinds: BTreeMap<u64, Prop> = rows(&rt, &world, "Prop")?;
    let obstacles: BTreeMap<u64, Obstacle> = rows(&rt, &world, "Obstacle")?;
    let places: BTreeMap<u64, Position> = rows(&rt, &world, "Position")?;
    let entity: BTreeMap<u32, u64> = kinds.iter().map(|(e, p)| (p.index, *e)).collect();
    for (k, kind) in props.kinds.iter().enumerate() {
        let file = games().join(format!("content/models/props/{kind}.aemodel"));
        let model = ae_model::Model::from_bytes(&std::fs::read(file)?)?;
        let tree = kind.contains("tree");
        let of_kind = props.props.iter().enumerate().filter(|p| p.1.0 == k as u32);
        let (mut inside, mut all, mut reach) = (0, 0, [0.0f32; 2]);
        for (i, p) in of_kind.take(12) {
            let (e, scale) = (entity[&(i as u32)], p.4 / model.footprint());
            let (o, at) = (&obstacles[&e], &places[&e]);
            let shape = Shape {
                id: e,
                pos: WorldPos::new(at.x, at.y),
                dir: WorldPos::new(o.dx, o.dy),
                half: o.half,
                radius: o.radius,
                lets_out: o.lets_out != 0,
            };
            // As `loadStill` turns it (`units_common.glsl`).
            let (sin, cos) = (ae_math::sin(p.3.to_radians()), ae_math::cos(p.3.to_radians()));
            let mut along = [f32::MAX, f32::MIN];
            for v in &model.vertices {
                let [x, y, z] = v.position.map(|c| c * scale);
                if !(0.0..if tree { 0.3 } else { 3.0 }).contains(&(y - p.5)) {
                    continue;
                }
                let w = WorldPos::new(p.1 + x * cos + z * sin, p.2 - x * sin + z * cos);
                let off = shape.nearest(w).dist(w) - o.radius;
                all += 1;
                inside += usize::from(off < 0.15 * p.4);
                let t = (w.x - at.x) * o.dx + (w.y - at.y) * o.dy;
                along = [along[0].min(t), along[1].max(t)];
            }
            if !tree && along[0] < along[1] {
                reach[0] += (along[1] - along[0]) / p.4;
                reach[1] += 2.0 * (o.half + o.radius) / p.4;
            }
        }
        eprintln!(
            "{kind}: {inside} of {all} in it; {:.2} long, the obstacle {:.2}",
            reach[0] / 12.0,
            reach[1] / 12.0
        );
        ensure!(
            all == 0 || inside * 100 >= all * 90,
            "{kind}: {inside} of {all} vertices in its obstacle"
        );
        ensure!(tree || (reach[1] / reach[0] - 1.0).abs() < 0.25, "{kind}: {reach:?}");
    }
    Ok(())
}

/// Every prop of the map is an entity; every class finds its way between the
/// bases with the props in, and both bases have room around them.
#[test]
fn the_mesas_props_stand_and_leave_a_way() -> Result<()> {
    let (mut rt, props, nav) = game(4)?;
    let mut world = rt.world_for(0, 4)?;
    for _ in 0..3 {
        rt.tick(&mut world, 4)?;
    }
    let kinds: BTreeMap<u64, Prop> = rows(&rt, &world, "Prop")?;
    let health: BTreeMap<u64, [u32; 2]> = rows(&rt, &world, "Health")?;
    // The props' (the factories are obstacles too).
    let obstacles: BTreeMap<u64, Obstacle> = (rows(&rt, &world, "Obstacle")?.into_iter())
        .filter(|(e, _)| kinds.contains_key(e))
        .collect();
    let places: BTreeMap<u64, Position> = rows(&rt, &world, "Position")?;
    ensure!(kinds.len() == props.props.len(), "{} props", kinds.len());
    ensure!(obstacles.len() == props.props.len(), "{} obstacles", obstacles.len());
    let mut all = Vec::new();
    for (e, o) in &obstacles {
        let p = places[e];
        let of = props.props[kinds[e].index as usize];
        let off = WorldPos::new(p.x, p.y).dist(WorldPos::new(of.1, of.2));
        ensure!(off <= 0.2 * of.4, "prop {} stands {off} m off", kinds[e].index);
        ensure!(health[e] == [o.strength; 2], "prop {}: {:?}", kinds[e].index, health[e]);
        let shape = Shape {
            id: *e,
            pos: WorldPos::new(p.x, p.y),
            dir: WorldPos::new(o.dx, o.dy),
            half: o.half,
            radius: o.radius,
            lets_out: o.lets_out != 0,
        };
        all.push((shape, o.strength));
    }

    let schema = ae_sim::schema::Schema::from_module(&ae_sim::build::game("skirmish")?)?;
    let classes = classes(&schema)?.context("the game's classes")?;
    let bare = nav.start_terrain().clone();
    let mut terrain = bare.clone();
    terrain.obstacles = Some(Arc::new(Obstacles::new(all.clone())));
    let (bare, with) = (
        NavHierarchy::build_parallel(Arc::new(bare), &classes, 4),
        NavHierarchy::build_parallel(Arc::new(terrain), &classes, 4),
    );
    for c in classes.iter().filter(|c| c.medium.min_depth == 0) {
        let base = |h: &NavHierarchy, k: usize| {
            let at = CellPos::new((nav.starts[k][0] / 8.0) as i32, (nav.starts[k][1] / 8.0) as i32);
            h.component_at(c.id, at)
        };
        let (a, b) = (base(&with, 0), base(&with, 1));
        let open = |h: &NavHierarchy| h.grid(c.id).passable_count;
        let solid = all.iter().filter(|a| a.1 >= c.crush).count();
        // Of the cells open without the props, those cut off from the bases.
        let cut = |h: &NavHierarchy| {
            let g = &h.terrain.geom;
            let cells = (0..g.cells_y).flat_map(|y| (0..g.cells_x).map(move |x| CellPos::new(x, y)));
            let home = base(h, 0);
            cells
                .filter(|&p| h.grid(c.id).is_passable(&h.terrain, p) && h.component_at(c.id, p) != home)
                .count()
        };
        eprintln!(
            "{}: {solid} props solid; {} cells open without them, {} with; cut off from base 0: {} and {}",
            c.name,
            open(&bare),
            open(&with),
            cut(&bare),
            cut(&with)
        );
        ensure!(a.is_some() && a == b, "{}: the bases are cut off", c.name);
        ensure!(
            open(&with) * 10 > open(&bare) * 8,
            "{}: the props close a fifth",
            c.name
        );
    }
    Ok(())
}

/// The Mesas with a kind of its own, `name`, which its last prop is of.
fn with_own(name: &str) -> Result<ae_vfs::Vfs> {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("props-own-{name}"));
    std::fs::create_dir_all(dir.join("data"))?;
    let kinds = format!(
        r#"{{"version": 1, "kinds": {{"{name}": {{"health": 1.0, "radius": 0.1, "effect": "wood_crushed", "height": 0.5}}}}}}"#
    );
    std::fs::write(dir.join("data/map_props.json"), kinds)?;
    let mut props: serde_json::Value = serde_json::from_slice(&std::fs::read(games().join("maps/mesas/props.json"))?)?;
    let kinds = props["kinds"].as_array_mut().context("kinds")?;
    kinds.push(name.into());
    let own = kinds.len() - 1;
    let last = props["props"].as_array_mut().and_then(|p| p.last_mut());
    last.context("no props")?[0] = own.into();
    std::fs::write(dir.join("props.json"), serde_json::to_vec(&props)?)?;
    let mut vfs = ae_vfs::Vfs::new();
    vfs.mount_dir(games().join("content"))?;
    vfs.mount_dir(games().join("maps/mesas"))?;
    vfs.mount_dir(dir)?;
    Ok(vfs)
}

/// A map may bring kinds of its own: they are props like the game's, whose
/// kinds stay as they were. One with the name of one of the game's is refused.
#[test]
fn a_map_may_bring_its_own_kinds() -> Result<()> {
    let first = |vfs: ae_vfs::Vfs| -> Result<(BTreeMap<u64, Prop>, BTreeMap<u64, Obstacle>)> {
        let (mut rt, _, _) = game_as_mounted(vfs, 1)?;
        let mut world = rt.world_for(0, 1)?;
        rt.tick(&mut world, 1)?;
        Ok((rows(&rt, &world, "Prop")?, rows(&rt, &world, "Obstacle")?))
    };
    let mut plain = ae_vfs::Vfs::new();
    plain.mount_dir(games().join("content"))?;
    plain.mount_dir(games().join("maps/mesas"))?;
    let (before, _) = first(plain)?;
    let (after, obstacles) = first(with_own("toadstool")?)?;
    ensure!(before.len() == after.len());
    let last = before.values().map(|p| p.index).max().context("no props")?;
    for (e, p) in &after {
        match p.index == last {
            true => ensure!(p._kind == 11 && obstacles[e].strength < 60, "{p:?}, {:?}", obstacles[e]),
            false => ensure!(p._kind == before[e]._kind, "{p:?}, {:?}", before[e]),
        }
    }
    let clash = first(with_own("tree_a")?).expect_err("a kind of the game's");
    ensure!(format!("{clash:#}").contains("tree_a"), "{clash:#}");
    Ok(())
}

/// Where both sides' units go to meet: a field of big rocks at a mesa's foot.
const MEET: [f32; 2] = [4975.0, 3880.0];

/// A battle among rocks and trees: blasts fell trees and wear rocks down, a
/// prop is always as strong as it is healthy, units shoot round the rocks and
/// not at them, and all of it is the same at any number of workers.
#[test]
fn a_battle_wears_the_props_down() -> Result<()> {
    let mut digests = Vec::new();
    for workers in [4, 1] {
        let (mut rt, props, _) = game_of(no_wrecks()?, workers)?;
        let mut world = rt.world_for(PARAM, workers)?;
        let stream = name_id("Order");
        let mut sent: Vec<u64> = Vec::new();
        while world.tick < 9000 {
            let mut bundle = TickBundle::new(world.tick);
            if world.tick == 40 {
                let teams: BTreeMap<u64, u32> = rows(&rt, &world, "Team")?;
                for e in rows::<[f32; 2]>(&rt, &world, "NavAgent")?.keys() {
                    let [x, y] = MEET;
                    bundle
                        .commands
                        .push(unit_command(teams[e], stream, *e, ae_bot::FIGHT, false, x, y));
                    sent.push(*e);
                }
            }
            rt.tick_with(&mut world, workers, &bundle)?;
            if !world.tick.is_multiple_of(250) {
                continue;
            }
            let health: BTreeMap<u64, [u32; 2]> = rows(&rt, &world, "Health")?;
            // (A dying unit is as strong as its wreck will be.)
            let dying: BTreeMap<u64, Vec<u8>> = rt.rows(&world, "Dying")?.into_iter().collect();
            for (e, o) in rows::<Obstacle>(&rt, &world, "Obstacle")? {
                // (A building's strength is its own.)
                if dying.contains_key(&e) || o.lets_out != 0 {
                    continue;
                }
                ensure!(health[&e][0] == o.strength && o.strength > 0, "{e:#x}: {o:?}");
            }
        }
        digests.push(rt.digest(&world)?.total);
        if workers == 1 {
            break;
        }
        let kinds: BTreeMap<u64, Prop> = rows(&rt, &world, "Prop")?;
        let health: BTreeMap<u64, [u32; 2]> = rows(&rt, &world, "Health")?;
        let kind = |e: &u64| props.kinds[props.props[kinds[e].index as usize].0 as usize].as_str();
        let mut worn: BTreeMap<&str, u32> = BTreeMap::new();
        for (e, _) in kinds.iter().filter(|(e, _)| health.get(e).is_some_and(|h| h[0] < h[1])) {
            *worn.entry(kind(e)).or_default() += 1;
        }
        let mut felled: BTreeMap<&str, u32> = BTreeMap::new();
        for e in rows::<Felled>(&rt, &world, "Felled")?.keys() {
            *felled.entry(kind(e)).or_default() += 1;
        }
        let there = rows::<[f32; 2]>(&rt, &world, "NavAgent")?;
        let (units, left) = (sent.len(), sent.iter().filter(|e| there.contains_key(e)).count());
        let covers = rows::<Cover>(&rt, &world, "Cover")?.len();
        eprintln!("{left} of {units} units left; worn {worn:?}, felled {felled:?}; {covers} rocks stop shots");
        ensure!(left * 10 < units * 8, "a battle: {left} of {units} left");
        ensure!(felled.keys().any(|k| k.contains("tree")), "trees fell: {felled:?}");
        let rocks: u32 = (worn.iter().chain(&felled))
            .filter(|(k, _)| !k.contains("tree") && **k != "log")
            .map(|(_, n)| n)
            .sum();
        // (4 before the factories stood in the way, 2 since: the count of one battle.)
        ensure!(rocks >= 2, "rocks are worn: {worn:?}, {felled:?}");
    }
    ensure!(digests[0] == digests[1], "4 workers and 1: {digests:x?}");
    Ok(())
}

/// The battle among props, its dead leaving wrecks in the way, goes on the same
/// from a save: the obstacles nav goes by and the repair of the routes that
/// waits for them, the rocks that stop shots and how hard the ground is.
#[test]
fn a_saved_battle_among_props_goes_on_the_same() -> Result<()> {
    let content = || -> Result<ae_vfs::Vfs> {
        let mut vfs = ae_vfs::Vfs::new();
        vfs.mount_dir(games().join("content"))?;
        let mut defs: serde_json::Value = serde_json::from_slice(&vfs.read("defs/units.json")?)?;
        for def in ["scout", "alien"] {
            defs["defs"][def]["components"]["Remains"] = serde_json::json!({ "wreck": "mike" });
        }
        // Stronger than a scout crushes, and gone soon.
        let mut wrecks: serde_json::Value = serde_json::from_slice(&vfs.read("data/wrecks.json")?)?;
        wrecks["wrecks"]["mike"]["lasts_ms"] = serde_json::json!(20_000);
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("props-wrecks");
        std::fs::create_dir_all(dir.join("defs"))?;
        std::fs::create_dir_all(dir.join("data"))?;
        std::fs::write(dir.join("data/wrecks.json"), serde_json::to_vec(&wrecks)?)?;
        std::fs::write(dir.join("defs/units.json"), serde_json::to_vec(&defs)?)?;
        vfs.mount_dir(dir)?;
        Ok(vfs)
    };
    let (mut rt, _, _) = game_of(content()?, 4)?;
    let mut world = rt.world_for(PARAM, 4)?;
    let mut cuts = Vec::new();
    let mut digests = BTreeMap::new();
    let (mut obstacles, mut came_or_went) = (0, 0);
    while cuts.last().is_none_or(|c: &(u64, Vec<u8>)| world.tick < c.0 + 240) {
        ensure!(world.tick < 9000, "no battle");
        let mut bundle = TickBundle::new(world.tick);
        if world.tick == 40 {
            let teams: BTreeMap<u64, u32> = rows(&rt, &world, "Team")?;
            for e in rows::<[f32; 2]>(&rt, &world, "NavAgent")?.keys() {
                let ([x, y], stream) = (MEET, name_id("Order"));
                bundle
                    .commands
                    .push(unit_command(teams[e], stream, *e, ae_bot::FIGHT, false, x, y));
            }
        }
        rt.tick_with(&mut world, 4, &bundle)?;
        let now = rt.count(&world, "Obstacle")?;
        let changed = std::mem::replace(&mut obstacles, now) != now;
        if !cuts.is_empty() {
            digests.insert(world.tick, rt.digest(&world)?.total);
            came_or_went += u32::from(changed);
        }
        // In the tick a wreck came, so that its repair waits, and later ones.
        let wrecks = rt.count(&world, "Wreck").unwrap_or(0);
        let due = cuts.last().is_none_or(|c| world.tick > c.0 + 10);
        if wrecks >= 4 && changed && due && cuts.len() < 3 {
            eprintln!("saved at tick {}: {wrecks} wrecks", world.tick);
            cuts.push((world.tick, rt.snapshot(&world)?));
        }
    }
    eprintln!("obstacles came or went in {came_or_went} ticks since");
    ensure!(came_or_went > 5, "{came_or_went}");
    for ((from, image), workers) in cuts.iter().zip([1, 4, 2]) {
        // Room for as many workers as the one that saved had.
        let (mut rt, _, _) = game_of(content()?, 4)?;
        let mut world = rt.world_for(PARAM, workers)?;
        rt.restore(&mut world, image)?;
        ensure!(rt.snapshot(&world)? == *image, "saved again at {from}");
        for (tick, digest) in digests.range(from + 1..) {
            rt.tick(&mut world, workers)?;
            ensure!(
                world.tick == *tick && rt.digest(&world)?.total == *digest,
                "from {from}, {workers} workers: another world at tick {tick}"
            );
        }
    }
    Ok(())
}

fn frame_rows(view: &View<'_>, world: &RenderWorld, component: &str) -> Result<BTreeMap<u64, Vec<u8>>> {
    let c = ComponentId(name_id(component));
    let size = world.component_size(c).context("a component of R")?;
    let mut out = BTreeMap::new();
    for chunk in view.chunks(world.query(&[c])?, &[c])? {
        // SAFETY: the chunk's columns, as long as it says.
        let (ids, bytes) = unsafe {
            (
                std::slice::from_raw_parts(chunk.entities, chunk.rows),
                std::slice::from_raw_parts(chunk.columns[0], chunk.rows * size),
            )
        };
        out.extend(ids.iter().zip(bytes.chunks_exact(size)).map(|(&e, b)| (e, b.to_vec())));
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
struct Felled {
    tick: u64,
    dir: [f32; 2],
    /// 1: broken, still in the way; 2: gone.
    degree: [u32; 2],
}

/// Where allyteam 0's units go: through the thickest groves and rocks within
/// reach of their base.
const THROUGH: [[f32; 2]; 4] = [[2550.0, 750.0], [3225.0, 1125.0], [3525.0, 1425.0], [3375.0, 1875.0]];
const TICKS: u64 = 6500;
/// 60 units a side.
const PARAM: u64 = 60 << 40;

/// Units sent through the groves fell what they can crush, go round the rest,
/// and get there, the same at any number of workers; a player is told of a
/// felled prop while its place is in their sight, and the other side of none.
#[test]
fn units_fell_what_they_can_and_go_round_the_rest() -> Result<()> {
    let mut digests = Vec::new();
    for workers in [4, 1] {
        let (mut rt, props, _) = game(workers)?;
        let mut world = rt.world_for(PARAM, workers)?;
        let render = RenderWorld::new(
            Box::new(Arc::new(PagePool::reserved(256 << 20))),
            &rt.render_components(),
        )?;
        let render = Arc::new(render);
        let (mut writer, mut reader) = (render.writer().unwrap(), render.reader().unwrap());
        let stream = name_id("Order");
        let mut told: BTreeSet<u64> = BTreeSet::new();
        // Ticks each unit was deeper in something solid to it than a hair.
        let mut deep = 0.0f32;
        let mut sent: Vec<u64> = Vec::new();
        while world.tick < TICKS {
            let mut bundle = TickBundle::new(world.tick);
            if world.tick == 40 {
                let teams: BTreeMap<u64, u32> = rows(&rt, &world, "Team")?;
                for e in rows::<[f32; 2]>(&rt, &world, "NavAgent")?
                    .keys()
                    .filter(|e| teams[e] == 0)
                {
                    for (k, [x, y]) in THROUGH.into_iter().enumerate() {
                        bundle.commands.push(unit_command(0, stream, *e, MOVE, k > 0, x, y));
                    }
                    sent.push(*e);
                }
            }
            rt.tick_with(&mut world, workers, &bundle)?;
            if workers == 1 || !world.tick.is_multiple_of(50) {
                continue;
            }
            let felled: BTreeMap<u64, Felled> = rows(&rt, &world, "Felled")?;
            let gone: BTreeMap<u64, Felled> = felled
                .iter()
                .filter(|f| f.1.degree[0] == 2)
                .map(|(&e, &f)| (e, f))
                .collect();
            let kinds: BTreeMap<u64, Prop> = rows(&rt, &world, "Prop")?;
            let obstacles: BTreeMap<u64, Obstacle> = (rows(&rt, &world, "Obstacle")?.into_iter())
                .filter(|(e, _)| kinds.contains_key(e))
                .collect();
            ensure!(
                gone.len() + obstacles.len() == props.props.len(),
                "a prop is one or the other"
            );
            ensure!(gone.keys().all(|e| !obstacles.contains_key(e)), "felled and in the way");
            let places: BTreeMap<u64, Position> = rows(&rt, &world, "Position")?;
            let agents: BTreeMap<u64, [u32; 2]> = rows(&rt, &world, "NavAgent")?;
            let bodies: BTreeMap<u64, [f32; 3]> = rows(&rt, &world, "Body")?;
            let shapes = obstacles.iter().map(|(&id, o)| {
                let shape = Shape {
                    id,
                    pos: WorldPos::new(places[&id].x, places[&id].y),
                    dir: WorldPos::new(o.dx, o.dy),
                    half: o.half,
                    radius: o.radius,
                    lets_out: o.lets_out != 0,
                };
                (shape, o.strength)
            });
            let solid = Obstacles::new(shapes.collect());
            for (e, [_, class]) in &agents {
                let crush = [60, 400, 0, 0, 150][*class as usize];
                let at = WorldPos::new(places[e].x, places[e].y);
                while !solid.clear(at, bodies[e][2] - deep, crush) {
                    deep += 0.05;
                }
            }
            for observer in [0, 1] {
                let mut frame = writer.begin();
                rt.stream(&mut world, observer, workers, &mut frame)?;
                frame.publish(world.tick);
                let view = reader.acquire().context("a frame")?;
                let seen = frame_rows(&view, &render, "Felled")?;
                ensure!(frame_rows(&view, &render, "Obstacle")?.is_empty());
                ensure!(
                    frame_rows(&view, &render, "Prop")?.len() == seen.len(),
                    "only the felled are sent"
                );
                ensure!(observer == 0 || seen.is_empty(), "nothing in allyteam 1's sight");
                for (e, b) in seen {
                    ensure!(felled.contains_key(&e) && b.len() == size_of::<Felled>());
                    told.insert(e);
                }
            }
        }
        digests.push(rt.digest(&world)?.total);
        if workers == 1 {
            break;
        }
        let felled: BTreeMap<u64, Felled> = rows(&rt, &world, "Felled")?;
        let kinds: BTreeMap<u64, Prop> = rows(&rt, &world, "Prop")?;
        let mut by_kind: BTreeMap<&str, u32> = BTreeMap::new();
        for (e, f) in &felled {
            *by_kind
                .entry(&props.kinds[props.props[kinds[e].index as usize].0 as usize])
                .or_default() += 1;
            ensure!((WorldPos::new(f.dir[0], f.dir[1]).length() - 1.0).abs() < 1e-3, "{f:?}");
        }
        // Those in sight as they fell were told, all of them.
        let modes: BTreeMap<u64, u32> = rows(&rt, &world, "NavMode")?;
        let queues: BTreeMap<u64, Vec<u8>> = rt.rows(&world, "Queue")?.into_iter().collect();
        let going = (queues.iter())
            .filter(|(e, q)| sent.contains(e) && q[640..644] != [0; 4])
            .count();
        eprintln!(
            "felled {by_kind:?}, {} told; {deep} m deep at most; {going} of {} still on their way; modes {:?}",
            told.len(),
            sent.len(),
            modes
                .iter()
                .filter(|(e, _)| sent.contains(e))
                .fold([0; 6], |mut n, (_, &m)| {
                    n[m as usize] += 1;
                    n
                })
        );
        ensure!(felled.len() > 30, "{} felled", felled.len());
        ensure!(felled.keys().all(|e| told.contains(e)), "allyteam 0 saw each go");
        ensure!(deep < 0.4, "{deep} m deep in a rock");
        ensure!(going == 0, "{going} units did not get there");
    }
    ensure!(digests[0] == digests[1], "4 workers and 1: {digests:x?}");
    Ok(())
}

/// Armies whose bases are in the river and among rocks and trees start where
/// each unit can stand, and stay there: nothing pushes or moves one away.
#[test]
fn starting_units_stand_where_they_can() -> Result<()> {
    const BASES: [[f32; 2]; 2] = [[4800.0, 3600.0], [4600.0, 3900.0]];
    let mut vfs = ae_vfs::Vfs::new();
    vfs.mount_dir(games().join("content"))?;
    let (mut rt, _, nav) = game_from(vfs, 4, Some(BASES.to_vec()))?;
    let schema = ae_sim::schema::Schema::from_module(&ae_sim::build::game("skirmish")?)?;
    let profiles = classes(&schema)?.context("the game's classes")?;
    let terrain = nav.start_terrain();
    let mut world = rt.world_for(120 << 40, 4)?;
    let mut first: BTreeMap<u64, [f32; 2]> = BTreeMap::new();
    while world.tick < 60 {
        let bundle = TickBundle::new(world.tick);
        rt.tick_with(&mut world, 4, &bundle)?;
        let agents: BTreeMap<u64, [u32; 2]> = rows(&rt, &world, "NavAgent")?;
        let at: BTreeMap<u64, [f32; 2]> = rows(&rt, &world, "Position")?;
        for (e, [_, profile]) in agents {
            let [x, y] = at[&e];
            let [x0, y0] = *first.entry(e).or_insert([x, y]);
            let (class, cell) = (
                &profiles[profile as usize],
                terrain.cell_of_world(WorldPos::new(x0, y0)),
            );
            ensure!(
                class.fits(terrain, cell),
                "a {} starts at ({x0}, {y0}), {} dm deep",
                class.name,
                terrain.depth(cell.x, cell.y)
            );
            let moved = WorldPos::new(x, y).dist(WorldPos::new(x0, y0));
            ensure!(moved < 0.5, "a {} went {moved} m from ({x0}, {y0})", class.name);
        }
    }
    ensure!(first.len() == 240, "{} units", first.len());
    Ok(())
}
