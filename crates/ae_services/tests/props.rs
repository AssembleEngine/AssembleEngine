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
    vfs.mount_dir(games().join("maps/mesas"))?;
    let map = GameMap::load(&vfs)?;
    let terrain = Arc::new(map.to_terrain());
    let props = Props::load(&vfs, PROPS_JSON, terrain.geom.world_width())?.context("the map's props")?;
    let nav = NavPlugin {
        props: Some(Arc::new(props.clone())),
        ..NavPlugin::loaded(terrain, map.info.starts.clone())
    };
    let wasm = ae_sim::build::game("skirmish")?;
    let schema = ae_sim::schema::Schema::from_module(&wasm)?;
    let plugins: Vec<Arc<dyn ae_sim::host::HostPlugin>> = vec![
        Arc::new(nav.clone()),
        Arc::new(SpatialPlugin::square(nav.extent(), 64.0)),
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

/// What stands in the way is what is drawn: at the height of a unit, nearly
/// all of each rock and log is in its obstacle, and the obstacle reaches no
/// farther than it. (A tree's is its trunk.)
#[test]
fn obstacles_are_where_the_models_are() -> Result<()> {
    let (mut rt, props, _) = game(1)?;
    let mut world = rt.world_for(0, 1)?;
    rt.tick(&mut world, 1)?;
    let kinds: BTreeMap<u64, [u32; 2]> = rows(&rt, &world, "Prop")?;
    let obstacles: BTreeMap<u64, Obstacle> = rows(&rt, &world, "Obstacle")?;
    let places: BTreeMap<u64, Position> = rows(&rt, &world, "Position")?;
    let entity: BTreeMap<u32, u64> = kinds.iter().map(|(e, p)| (p[0], *e)).collect();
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
    let kinds: BTreeMap<u64, [u32; 2]> = rows(&rt, &world, "Prop")?;
    let health: BTreeMap<u64, [u32; 2]> = rows(&rt, &world, "Health")?;
    let obstacles: BTreeMap<u64, Obstacle> = rows(&rt, &world, "Obstacle")?;
    let places: BTreeMap<u64, Position> = rows(&rt, &world, "Position")?;
    ensure!(kinds.len() == props.props.len(), "{} props", kinds.len());
    ensure!(obstacles.len() == props.props.len(), "{} obstacles", obstacles.len());
    let mut all = Vec::new();
    for (e, o) in &obstacles {
        let p = places[e];
        let of = props.props[kinds[e][0] as usize];
        let off = WorldPos::new(p.x, p.y).dist(WorldPos::new(of.1, of.2));
        ensure!(off <= 0.2 * of.4, "prop {} stands {off} m off", kinds[e][0]);
        ensure!(health[e] == [o.strength; 2], "prop {}: {:?}", kinds[e][0], health[e]);
        let shape = Shape {
            id: *e,
            pos: WorldPos::new(p.x, p.y),
            dir: WorldPos::new(o.dx, o.dy),
            half: o.half,
            radius: o.radius,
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
    for c in classes.iter().filter(|c| c.name != "Ship") {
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
        let stream = name_id("UnitCommand");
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
            let obstacles: BTreeMap<u64, Obstacle> = rows(&rt, &world, "Obstacle")?;
            ensure!(
                felled.len() + obstacles.len() == props.props.len(),
                "a prop is one or the other"
            );
            ensure!(
                felled.keys().all(|e| !obstacles.contains_key(e)),
                "felled and in the way"
            );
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
        let kinds: BTreeMap<u64, [u32; 2]> = rows(&rt, &world, "Prop")?;
        let mut by_kind: BTreeMap<&str, u32> = BTreeMap::new();
        for (e, f) in &felled {
            *by_kind
                .entry(&props.kinds[props.props[kinds[e][0] as usize].0 as usize])
                .or_default() += 1;
            ensure!((WorldPos::new(f.dir[0], f.dir[1]).length() - 1.0).abs() < 1e-3, "{f:?}");
        }
        // Those in sight as they fell were told, all of them.
        let modes: BTreeMap<u64, u32> = rows(&rt, &world, "NavMode")?;
        let queues: BTreeMap<u64, Vec<u8>> = rt.rows(&world, "Queue")?.into_iter().collect();
        let going = (queues.iter())
            .filter(|(e, q)| sent.contains(e) && q[48..52] != [0; 4])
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
