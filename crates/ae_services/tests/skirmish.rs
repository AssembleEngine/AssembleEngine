//! The skirmish game spawning from its content: the catalogue
//! (`games/skirmish/content/defs/`) is loaded through the VFS, checked
//! against the game's schema, and the catalogue service spawns the
//! `SpawnRequest`s of the game's `start` system; the animation service has
//! the content's fox (`content/models/fox.aemodel`).
//! * Each allyteam gets one factory at its base and its starting foxes
//!   around it (the roster: three `fox`, two `big_fox`, one `marsh_fox`),
//!   with the def's values (health, radius, sensors, nav agent and its
//!   movement class) and its `Team`.
//! * They are views' `Own` rows for their allyteam (the gap M4 left for
//!   game-spawned units is closed); the other base is far out of sight.
//! * The world is the same at 1 and 2 workers.
//! * Two bots play a whole match (`ae_bot::SkirmishBot`): units gather at
//!   their rally points, the bots attack-move waves at the enemy base, and
//!   the match ends with a winner at a pinned tick and digest (the golden),
//!   the same at 1, 2 and 4 workers over small row ranges. On the way the foxes run and idle, every
//!   shot leaves a muzzle flash at the shooter's head, a fox at 0 health
//!   is killed into its death script (`Dying`, never shooting again) and
//!   removed when the script ends.
//!
//! One runtime at a time: the column arena is process-wide.

use ae_bot::SkirmishBot;
use ae_catalog::{Catalog, def_id};
use ae_sdk::abi::name_id;
use ae_sdk::anim::Anim;
use ae_services::anim::AnimPlugin;
use ae_services::catalog::CatalogPlugin;
use ae_services::fx::{FxFeed, FxPlugin};
use ae_services::nav::{Map, NavPlugin};
use ae_services::spatial::SpatialPlugin;
use ae_services::view::ViewPipeline;
use ae_sim::input::TickBundle;
use ae_sim::runtime::{Runtime, RuntimeConfig};
use ae_view::{Observer, RowState};
use anyhow::{Result, ensure};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

const UNITS: u64 = 6;
const EXTENT: u64 = 2048;
const TICK_SECONDS: f32 = 1.0 / 30.0;

/// Rows of a component: `(entity, bytes)`.
type Rows = Vec<(u64, Vec<u8>)>;
/// Digest, `Def`, `Team` and `Body` rows, both observers' views, the pipeline.
type Outcome = (u128, Rows, Rows, Rows, Vec<ae_view::ViewTable>, ViewPipeline);

/// The tests take turns (one runtime at a time).
static ONE_RUNTIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn decode<T: Copy>(bytes: &[u8]) -> T {
    unsafe { bytes.as_ptr().cast::<T>().read_unaligned() }
}

/// The game, its content's catalogue and animation models.
struct Game {
    wasm: Vec<u8>,
    vfs: ae_vfs::Vfs,
    catalog: Arc<Catalog>,
    anim: AnimPlugin,
    nav: NavPlugin,
}

impl Game {
    fn new() -> Result<Self> {
        let wasm = ae_sim::build::game("skirmish")?;
        let schema = ae_sim::schema::Schema::from_module(&wasm)?;
        let mut vfs = ae_vfs::Vfs::new();
        vfs.mount_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../games/skirmish/content"))?;
        let catalog = Arc::new(Catalog::load(&vfs, "defs", &schema)?);
        let anim = AnimPlugin::from_content(&vfs, TICK_SECONDS)?.expect("the content's fox");
        let nav = NavPlugin::new(Map::LandCrossing, (EXTENT / 8) as i32);
        Ok(Self {
            wasm,
            vfs,
            catalog,
            anim,
            nav,
        })
    }

    fn runtime(&self, cfg: RuntimeConfig, fx: Option<Arc<FxFeed>>) -> Result<Runtime> {
        Runtime::with_hosts(
            &self.wasm,
            cfg,
            vec![
                Arc::new(self.nav.clone()),
                Arc::new(SpatialPlugin::square(self.nav.extent(), 64.0)),
                Arc::new(CatalogPlugin::new(self.catalog.clone())),
                Arc::new(self.anim.clone()),
                Arc::new(FxPlugin::new(fx)),
            ],
        )
    }
}

/// What the bot match showed besides its result.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct Watched {
    /// Effects by name: muzzle flashes, impacts, death smoke.
    flashes: u64,
    impacts: u64,
    smokes: u64,
    /// Units seen dying, and of those, seen gone again.
    killed: u64,
    removed: u64,
    /// Unit-ticks (sampled) idling and running, and flashes of units
    /// already dying.
    idle: u64,
    running: u64,
    shot_while_dying: u64,
}

#[test]
fn defs_spawn_with_their_values_and_team() -> Result<()> {
    let _one = ONE_RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
    let game = Game::new()?;
    let text = game.vfs.read_string("defs/units.json")?;
    ensure!(
        ae_catalog::CatalogFile::parse(&text)?.write() == text,
        "the content file is in canonical form"
    );
    let factory_def = game.catalog.get("factory").unwrap().component("Factory").unwrap();
    ensure!(
        factory_def.bytes[..8] == def_id("fox").to_le_bytes(),
        "`\"builds\": \"fox\"` is the fox def's id"
    );
    let kinds = ["fox", "big_fox", "marsh_fox"];
    ensure!(
        game.catalog.defs.len() == 1 + kinds.len(),
        "the factory and the foxes (the rest are abstract): {:?}",
        game.catalog.defs.values().map(|d| &d.name).collect::<Vec<_>>()
    );
    // Each fox's size and movement class (Scout, Heavy, Amphibious).
    let shape: BTreeMap<u64, (f32, u32)> = [("fox", (2.5, 0)), ("big_fox", (5.0, 1)), ("marsh_fox", (3.5, 4))]
        .into_iter()
        .map(|(n, s)| (def_id(n), s))
        .collect();
    let param = EXTENT << 24 | UNITS << 40;
    let run = |workers: usize| -> Result<Outcome> {
        let cfg = RuntimeConfig {
            max_workers: 2,
            ..RuntimeConfig::default()
        };
        let mut rt = game.runtime(cfg, None)?;
        let mut world = rt.world_for(param, workers)?;
        for _ in 0..10 {
            rt.tick(&mut world, workers)?;
        }
        let mut pipeline = ViewPipeline::new(&rt.schema, &["Def", "Health"], 2, game.nav.extent())?;
        pipeline.capture(&rt, &world)?;
        let tables = pipeline.observe(&mut [Observer::new(0, 1), Observer::new(1, 2)]);
        let agents: BTreeMap<u64, [u32; 3]> = rt
            .rows(&world, "NavAgent")?
            .into_iter()
            .map(|(e, b)| (e, decode(&b)))
            .collect();
        for (e, b) in rt.rows(&world, "Def")? {
            let def: u64 = decode(&b);
            if let Some(&(_, profile)) = shape.get(&def) {
                ensure!(agents[&e][1] == profile, "entity {e}: profile {}", agents[&e][1]);
            }
        }
        Ok((
            rt.digest(&world)?.total,
            rt.rows(&world, "Def")?,
            rt.rows(&world, "Team")?,
            rt.rows(&world, "Body")?,
            tables,
            pipeline,
        ))
    };
    let (d2, defs, teams, bodies, tables, _) = run(2)?;
    let teams: BTreeMap<u64, u32> = teams.into_iter().map(|(e, b)| (e, decode::<u32>(&b))).collect();
    let bodies: BTreeMap<u64, [f32; 5]> = bodies.into_iter().map(|(e, b)| (e, decode(&b))).collect();
    let mut count: BTreeMap<(u64, u32), usize> = BTreeMap::new();
    for (e, b) in &defs {
        let def: u64 = decode(b);
        let ally = teams[e];
        *count.entry((def, ally)).or_default() += 1;
        let [x, y, _, _, radius] = bodies[e];
        let base = if ally == 0 {
            0.15 * EXTENT as f32
        } else {
            0.85 * EXTENT as f32
        };
        let d = (x - base).hypot(y - base);
        if def == def_id("factory") {
            ensure!(
                d < 1.0 && radius == 20.0,
                "factory of {ally} at ({x}, {y}), radius {radius}"
            );
        } else {
            let want = shape[&def].0;
            ensure!(
                d < 130.0 && radius == want,
                "fox of {ally} {d:.0} m from base, radius {radius} (its def says {want})"
            );
        }
    }
    for ally in 0..2 {
        let n = |def: &str| count.get(&(def_id(def), ally)).copied().unwrap_or(0);
        ensure!(
            (n("factory"), n("fox"), n("big_fox"), n("marsh_fox")) == (1, 3, 2, 1),
            "allyteam {ally}: {count:?}"
        );
    }
    for (o, t) in tables.iter().enumerate() {
        let own = t.state.iter().filter(|s| **s == RowState::Own).count();
        ensure!(
            own == 1 + UNITS as usize && t.len() == own,
            "observer {o}: {own} own rows of {} (the other base is out of sight)",
            t.len()
        );
    }
    let (d1, ..) = run(1)?;
    ensure!(d1 == d2, "1 and 2 workers differ");

    // A whole match, bot against bot (`SkirmishBot::pair`): allyteam 0's
    // bot attacks in waves of 8, allyteam 1's in waves of 16. Same winner,
    // tick, digest and effects at 4, 1 and 2 workers, and the pinned golden
    // (debug and release builds agree). A gameplay change moves it: re-pin
    // it on purpose and say so in the commit.
    let rig = game.anim.rig(name_id("fox")).expect("the fox rig").clone();
    let (survey, run_clip) = (rig.clip("Survey").unwrap(), rig.clip("Run").unwrap());
    // Small row ranges, so the parallel systems (`face`, `scripts`) and
    // every serial one run over many ranges, and up to 4 workers share them.
    let decisive = |workers: usize| -> Result<(u32, u64, u128, Watched)> {
        let cfg = RuntimeConfig {
            max_workers: 4,
            range_rows: 16,
            parallel_min_rows: 1,
            ..RuntimeConfig::default()
        };
        let feed = Arc::new(FxFeed::default());
        let mut rt = game.runtime(cfg, Some(feed.clone()))?;
        let mut world = rt.world_for(param, workers)?;
        let bots = SkirmishBot::pair(&rt)?;
        // Attack-moves engage: unit-ticks chasing and holding, and returns
        // from either to heading on.
        let (mut engaged, mut states) = ([0u64; 3], BTreeMap::<u64, u32>::new());
        let mut seen = Watched::default();
        // Units seen dying, and whether they are gone since.
        let mut dying: BTreeMap<u64, bool> = BTreeMap::new();
        let (flash, smoke, fire) = (name_id("flash"), name_id("smoke"), name_id("fire"));
        for _ in 0..12000 {
            let mut bundle = TickBundle::new(world.tick);
            for b in &bots {
                b.commands(&rt, &world, &mut bundle.commands)?;
            }
            rt.tick_with(&mut world, workers, &bundle)?;
            for (e, q) in rt.rows(&world, "Queue")? {
                let state: u32 = decode(&q[52..]);
                match state {
                    3 => engaged[0] += 1,
                    4 => engaged[1] += 1,
                    2 if matches!(states.get(&e), Some(3 | 4)) => engaged[2] += 1,
                    _ => {}
                }
                states.insert(e, state);
            }
            let effects = feed.take();
            let shooters: BTreeSet<u64> = effects
                .iter()
                .filter(|f| f.effect == flash)
                .map(|f| f.entity.0)
                .collect();
            for f in &effects {
                match f.effect {
                    e if e == flash => seen.flashes += 1,
                    e if e == fire => seen.impacts += 1,
                    e if e == smoke => seen.smokes += 1,
                    _ => {}
                }
            }
            // A unit may fire in the tick it is killed (`fire` runs before
            // `react`), never after.
            seen.shot_while_dying += shooters.iter().filter(|e| dying.contains_key(e)).count() as u64;
            for (e, _) in rt.rows(&world, "Dying")? {
                if let std::collections::btree_map::Entry::Vacant(v) = dying.entry(e) {
                    seen.killed += 1;
                    v.insert(false);
                }
            }
            if world.tick.is_multiple_of(10) {
                let alive: BTreeSet<u64> = rt.rows(&world, "Body")?.into_iter().map(|r| r.0).collect();
                for (e, gone) in dying.iter_mut() {
                    if !*gone && !alive.contains(e) {
                        *gone = true;
                        seen.removed += 1;
                    }
                }
                for (_, a) in rt.rows(&world, "Anim")? {
                    let a: Anim = decode(&a);
                    match a.clip[0] {
                        c if c == survey => seen.idle += 1,
                        c if c == run_clip => seen.running += 1,
                        _ => {}
                    }
                }
            }
            let m: [u32; 4] = decode(&rt.rows(&world, "Match")?[0].1);
            if m[0] != u32::MAX && world.tick > m[2] as u64 + 30 {
                ensure!(
                    engaged.iter().all(|&n| n > 0),
                    "chase, hold and resume unit-ticks: {engaged:?}"
                );
                println!(
                    "engaged: {} unit-ticks chasing, {} holding, {} resumed; {seen:?}",
                    engaged[0], engaged[1], engaged[2]
                );
                return Ok((m[0], m[2] as u64, rt.digest(&world)?.total, seen));
            }
        }
        println!("no winner; {seen:?}");
        Ok((u32::MAX, 0, rt.digest(&world)?.total, seen))
    };
    let (winner, at, d, seen) = decisive(4)?;
    println!("bot match: winner {winner:#x} at tick {at}, digest {:032x}", d);
    ensure!(
        seen.flashes > 0 && seen.impacts > 0 && seen.idle > 0 && seen.running > 0,
        "the foxes shot, were hit, idled and ran: {seen:?}"
    );
    ensure!(
        seen.killed > 0 && seen.smokes > 0 && seen.removed > 0 && seen.shot_while_dying == 0,
        "foxes killed into their death, smoked and removed, none shooting while dying: {seen:?}"
    );
    for workers in [1, 2] {
        ensure!(
            decisive(workers)? == (winner, at, d, seen),
            "the match differs at {workers} worker(s)"
        );
    }
    ensure!(
        (winner, at, d) == (1, 8404, 0x2ce7_3add_3292_8988_ea54_eaaf_24dc_3784),
        "the golden bot match: winner {winner:#x} at tick {at}, digest {d:032x}"
    );
    println!(
        "{} spawned per allyteam, own rows in both views; digest {:016x}",
        1 + UNITS,
        d2 as u64
    );
    Ok(())
}

/// `UnitCommand`s into a fox's `Queue`: a move replaces the rally order,
/// appended commands queue behind it, the head is popped on arrival, and a
/// stop clears the queue.
#[test]
fn unit_commands_queue_and_advance() -> Result<()> {
    let _one = ONE_RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
    let game = Game::new()?;
    let mut rt = game.runtime(RuntimeConfig::default(), None)?;
    let mut world = rt.world_for(EXTENT << 24 | UNITS << 40, 1)?;
    let stream = rt
        .schema
        .components
        .iter()
        .find(|c| c.name == "UnitCommand")
        .unwrap()
        .id;
    for _ in 0..5 {
        rt.tick(&mut world, 1)?;
    }
    // Queue: kind[4], x[4], y[4], len, state, ...
    let queue = |rt: &Runtime, w: &ae_sim::runtime::World, e: u64| -> Result<(u32, u32, [f32; 4])> {
        let b = rt
            .rows(w, "Queue")?
            .into_iter()
            .find(|r| r.0 == e)
            .map(|r| r.1)
            .unwrap();
        Ok((decode(&b[48..]), decode(&b[52..]), decode(&b[16..])))
    };
    let fox = rt.rows(&world, "Queue")?[0].0;
    let (len, state, _) = queue(&rt, &world, fox)?;
    ensure!(
        len == 1 && state == 2,
        "a new fox heads for its rally point: len {len}, state {state}"
    );
    let command = |kind: u32, append: bool, x: f32, y: f32| ae_bot::unit_command(0, stream, fox, kind, append, x, y);
    let (bx, by) = ae_bot::bases(&rt, &world)?.unwrap()[0];
    let mut bundle = TickBundle::new(world.tick);
    bundle.commands = vec![
        command(ae_bot::MOVE, false, bx + 40.0, by),
        command(ae_bot::MOVE, true, bx + 600.0, by + 600.0),
        command(ae_bot::ATTACK, true, bx, by),
    ];
    rt.tick_with(&mut world, 1, &bundle)?;
    let (len, state, xs) = queue(&rt, &world, fox)?;
    ensure!(
        len == 3 && state == 2 && xs[..3] == [bx + 40.0, bx + 600.0, bx],
        "replaced, then two appended: len {len}, state {state}, x {xs:?}"
    );
    // 40 m away: arrives, and the queue moves on to the far point.
    let mut advanced = false;
    for _ in 0..300 {
        rt.tick(&mut world, 1)?;
        let (len, _, xs) = queue(&rt, &world, fox)?;
        if len == 2 {
            ensure!(xs[0] == bx + 600.0, "the next head is the far point: {xs:?}");
            advanced = true;
            break;
        }
    }
    ensure!(advanced, "the fox never arrived at its first point");
    let mut bundle = TickBundle::new(world.tick);
    bundle.commands = vec![command(ae_bot::STOP, false, 0.0, 0.0)];
    rt.tick_with(&mut world, 1, &bundle)?;
    let (len, state, _) = queue(&rt, &world, fox)?;
    ensure!(len == 0 && state == 1, "stopped: len {len}, state {state}");
    Ok(())
}

/// The content's fox is the Khronos Fox converted by `ae-tool model
/// convert` in this engine's format, with its rig file beside it: after a
/// format or converter change, convert it again
/// (`ae-tool model convert assets/models/khronos/Fox/Fox.glb
/// games/skirmish/content/models/fox.aemodel`).
#[test]
fn the_content_fox_is_the_converted_khronos_fox() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let source = root.join("assets/models/khronos/Fox/Fox.glb");
    let content = root.join("games/skirmish/content/models");
    let fresh = ae_gltf::convert_file(&source)?.model.to_bytes();
    ensure!(
        std::fs::read(content.join("fox.aemodel"))? == fresh,
        "games/skirmish/content/models/fox.aemodel is stale: convert Fox.glb again"
    );
    ensure!(
        std::fs::read(content.join("fox.rig.json"))? == std::fs::read(source.with_extension("rig.json"))?,
        "the content's fox.rig.json differs from Fox.rig.json"
    );
    Ok(())
}
