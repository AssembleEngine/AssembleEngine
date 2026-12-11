//! The skirmish game spawning from its content: the catalogue
//! (`games/skirmish/content/defs/`) is loaded through the VFS, checked
//! against the game's schema, and the catalogue service spawns the
//! `SpawnRequest`s of the game's `start` system; the model service has
//! the content's models (the four mechs and four monsters the defs name,
//! and the Fox).
//! * Each allyteam gets one factory of its faction at its base and its
//!   starting foxes around it (the roster: two scouts, two gunners, a
//!   heavy and an amphibian; allyteam 0's the mechs `fox`, `gunner`,
//!   `big_fox` and `marsh_fox` from a `factory`, allyteam 1's the monsters
//!   `alien`, `demon`, `orc` and `frog` from a `den`), with the def's values (health, radius, sensors, nav agent and its
//!   movement class) and its `Team`.
//! * Each allyteam's render world (`Runtime::stream`, Skirmish's stream
//!   systems) holds them as its own rows and nothing else: the other base
//!   is far out of sight and radar.
//! * The world is the same at 1 and 2 workers.
//! * Two bots play a whole match (`ae_bot::SkirmishBot`): the starting
//!   foxes hold their places, the factories start a minute in and their
//!   foxes gather at the rally points, the bots attack-move waves at the
//!   enemy base, and the match ends with a winner at a pinned tick and
//!   digest (the golden), the same at 1, 2 and 4 workers over small row
//!   ranges. On the way the foxes run and idle, every shot sends its
//!   weapon's muzzle flash on the `fx` channel (read here from the
//!   channel's outbox), a hit its impact; a fox at 0 health is killed into
//!   its death script (`Dying`, never shooting again), its death weapon's
//!   explosion a lasting effect entity (`Fx`), and removed when the script
//!   ends.
//! * Ten thousand foxes stand in their disc while a few enemies circle it:
//!   answered aims point where they were asked, fallen foxes lie for the
//!   death script's sleep in ticks, the entity indices stay inside the
//!   script slots, the same at 4 and 1 workers.
//!
//! One runtime at a time: the column arena is process-wide.

use ae_bot::SkirmishBot;
use ae_catalog::{Catalog, def_id};
use ae_ground::out::GroundOut;
use ae_ground::version::GroundVersion;
use ae_model::Model;
use ae_sdk::abi::name_id;
use ae_sdk::anim::{BoneAnim, BoneId, Layers, Rest, math};
use ae_services::catalog::CatalogPlugin;
use ae_services::model::{ModelPlugin, affine_rows};
use ae_services::nav::{Map, NavPlugin};
use ae_services::spatial::SpatialPlugin;
use ae_sim::input::TickBundle;
use ae_sim::runtime::{Runtime, RuntimeConfig, World};
use ae_store::ComponentId;
use ae_store::channel::{Channel, Channels};
use ae_store::pages::PagePool;
use ae_store::render::RenderWorld;
use anyhow::{Result, ensure};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

const UNITS: u64 = 6;
const EXTENT: u64 = 2048;
const TICK_SECONDS: f32 = 1.0 / 30.0;

/// A unit model's clips (as `Layers` numbers them, from 1) and the bone
/// that points along its aim, with where it points at rest.
struct Rig {
    model: Arc<Model>,
    idle: u16,
    run: u16,
    muzzle: usize,
    pointing: [f32; 3],
}

/// Rows of a component: `(entity, bytes)`.
type Rows = Vec<(u64, Vec<u8>)>;
/// Digest, `Def`, `Team`, `Position` and `Body` rows, and each observer's
/// streamed rows' `(entity, Team.ally)`.
type Outcome = (u128, Rows, Rows, Rows, Rows, Vec<Vec<(u64, u32)>>);

/// `(entity, Team.ally)` of every row `observer`'s render world gets.
fn streamed(rt: &mut Runtime, world: &mut World, observer: u32) -> Result<Vec<(u64, u32)>> {
    let render = Arc::new(RenderWorld::new(
        Box::new(Arc::new(PagePool::reserved(64 << 20))),
        &rt.render_components(),
    )?);
    let mut writer = render.writer().unwrap();
    let mut frame = writer.begin();
    rt.stream(world, observer, &mut frame)?;
    frame.publish(world.tick);
    let mut reader = render.reader().unwrap();
    let view = reader.acquire().unwrap();
    let team = ComponentId(name_id("Team"));
    let mut out = Vec::new();
    for chunk in view.chunks(render.query(&[team])?, &[team])? {
        let ids = unsafe { std::slice::from_raw_parts(chunk.entities, chunk.rows) };
        let bytes = unsafe { std::slice::from_raw_parts(chunk.columns[0], chunk.rows * 4) };
        for (k, &e) in ids.iter().enumerate() {
            out.push((e, decode::<u32>(&bytes[k * 4..])));
        }
    }
    Ok(out)
}

/// The tests take turns (one runtime at a time).
static ONE_RUNTIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn decode<T: Copy>(bytes: &[u8]) -> T {
    unsafe { bytes.as_ptr().cast::<T>().read_unaligned() }
}

/// The game's `fx` channel, as a test reads what the sim sends on it (the
/// outbox; no stream pass takes it).
struct FxTap {
    channels: Channels,
    channel: Arc<Channel>,
    /// `content/data/effects.json`'s effect names, by index.
    names: Vec<String>,
}

impl FxTap {
    fn new(vfs: &ae_vfs::Vfs) -> Result<Self> {
        let file: serde_json::Value = serde_json::from_slice(&vfs.read("data/effects.json")?)?;
        let names = file["effects"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| e["name"].as_str().unwrap().to_string())
            .collect();
        let channels = Channels::new();
        let channel = channels.get(name_id("fx")).unwrap();
        Ok(Self {
            channels,
            channel,
            names,
        })
    }

    /// What the ticks since the last call sent: each record's effect name
    /// and `from` entity (Skirmish's `FxRecord`: `from` at byte 64, the
    /// effect's index at 80).
    fn take(&self) -> Vec<(&str, u64)> {
        self.take_placed()
            .into_iter()
            .map(|(name, from, _)| (name, from))
            .collect()
    }

    /// [`Self::take`] with each record's `pos` (byte 32) and, when it is
    /// on its unit (`FX_ATTACHED` in `flags`, byte 88), its `local` (byte
    /// 92).
    fn take_placed(&self) -> Vec<(&str, u64, Sent)> {
        let f3 = |r: &[u8], at: usize| -> [f32; 3] {
            std::array::from_fn(|k| f32::from_le_bytes(r[at + 4 * k..at + 4 * k + 4].try_into().unwrap()))
        };
        self.channel
            .take_sent()
            .iter()
            .map(|r| {
                assert_eq!(r.len(), 104, "an FxRecord");
                let from = u64::from_le_bytes(r[64..72].try_into().unwrap());
                let effect = u32::from_le_bytes(r[80..84].try_into().unwrap());
                let flags = u32::from_le_bytes(r[88..92].try_into().unwrap());
                let local = (flags & 2 != 0).then(|| f3(r, 92));
                (self.names[effect as usize].as_str(), from, (f3(r, 32), local))
            })
            .collect()
    }
}

/// A sent effect record's `pos`, and its `local` when it is on its unit.
type Sent = ([f32; 3], Option<[f32; 3]>);

/// The game, its content's catalogue and models.
struct Game {
    wasm: Vec<u8>,
    vfs: ae_vfs::Vfs,
    catalog: Arc<Catalog>,
    models: ModelPlugin,
    nav: NavPlugin,
}

impl Game {
    fn new() -> Result<Self> {
        let wasm = ae_sim::build::game("skirmish")?;
        let schema = ae_sim::schema::Schema::from_module(&wasm)?;
        let mut vfs = ae_vfs::Vfs::new();
        vfs.mount_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../games/skirmish/content"))?;
        let catalog = Arc::new(Catalog::load(&vfs, "defs", &schema)?);
        let models = ModelPlugin::from_content(&vfs)?;
        ensure!(!models.is_empty(), "the content's fox");
        let nav = NavPlugin::new(Map::LandCrossing, (EXTENT / 8) as i32);
        Ok(Self {
            wasm,
            vfs,
            catalog,
            models,
            nav,
        })
    }

    /// The content's model `id` (a `Layers.model`) and what the game's
    /// script uses of it.
    fn rig(&self, id: u64) -> Rig {
        let model = self.models.model(id).expect("a content model").clone();
        let clip = |name: &str| model.clip(name).map(|c| c as u16 + 1);
        let bone = |name: &str| model.bone(name);
        // Skirmish's `names`: the Fox's head; a mech's gun arm (its right,
        // out to the right at rest); a monster's (its left, from the
        // shoulder to the hand at rest: computed here from the file's rest
        // matrices); or a head.
        let rest_at = |b: usize| {
            let mut g = math::IDENTITY;
            let mut chain = vec![b];
            while let Some(p) = model.bones[*chain.last().unwrap()].parent {
                chain.push(p as usize);
            }
            for &k in chain.iter().rev() {
                g = math::mul(&g, &affine_rows(&model.bones[k].rest));
            }
            [g[3], g[7], g[11]]
        };
        let (muzzle, pointing) = match (
            bone("b_Head_05"),
            bone("UpperArm.R").zip(bone("PalmR.R")),
            bone("UpperArm.L").zip(bone("Middle1.L")),
            bone("Head"),
        ) {
            (Some(head), ..) => (head, [1.0, 0.0, 0.0]),
            (None, Some((arm, _)), ..) => (arm, [0.0, 0.0, 1.0]),
            (None, None, Some((arm, hand)), _) => (arm, math::norm(math::sub(rest_at(hand), rest_at(arm)))),
            (None, None, None, Some(head)) => (head, [1.0, 0.0, 0.0]),
            _ => panic!("model {id:#x} has no head or gun arm"),
        };
        Rig {
            idle: clip("Survey").or_else(|| clip("Idle")).expect("an idle clip"),
            run: clip("Run").expect("a Run clip"),
            muzzle,
            pointing,
            model,
        }
    }

    fn runtime(&self, cfg: RuntimeConfig, fx: Option<&FxTap>) -> Result<Runtime> {
        self.runtime_with_ground(cfg, fx, None)
    }

    /// With the world's ground versions published to `ground`, and the `fx`
    /// channel `fx` taps.
    fn runtime_with_ground(
        &self,
        cfg: RuntimeConfig,
        fx: Option<&FxTap>,
        ground: Option<Arc<GroundOut>>,
    ) -> Result<Runtime> {
        let mut rt = Runtime::with_hosts(
            &self.wasm,
            cfg,
            vec![
                Arc::new(NavPlugin {
                    ground,
                    ..self.nav.clone()
                }),
                Arc::new(SpatialPlugin::square(self.nav.extent(), 64.0)),
                Arc::new(ae_services::sensors::SensorsPlugin::new(self.nav.extent())),
                Arc::new(CatalogPlugin::new(self.catalog.clone())),
                Arc::new(self.models.clone()),
            ],
        )?;
        if let Some(fx) = fx {
            rt.set_channels(fx.channels.clone());
        }
        Ok(rt)
    }
}

/// What the bot match showed besides its result.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct Watched {
    /// Effects by name: muzzle flashes, impacts, death smoke, explosions
    /// (a fox's death, a building's destruction).
    flashes: u64,
    impacts: u64,
    smokes: u64,
    /// Effects sent on their unit, each checked against its unit.
    attached: u64,
    explosions: u64,
    /// Units seen dying, and of those, seen gone again.
    killed: u64,
    removed: u64,
    /// Craters dug: cells below the map's starting ground at the end.
    craters: u64,
    /// Steps between open 8-neighbours steeper at the end than
    /// `CRATER_MAX_STEP` and than at the start.
    steepened: u64,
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
    let den_def = game.catalog.get("den").unwrap().component("Factory").unwrap();
    ensure!(
        den_def.bytes[..8] == def_id("alien").to_le_bytes(),
        "the den builds the monsters"
    );
    // Each faction's factory and unit kinds: the mechs', then the
    // monsters' (each a mech kind's values on another model).
    let factions = [
        ["factory", "fox", "big_fox", "marsh_fox", "gunner"],
        ["den", "alien", "orc", "frog", "demon"],
    ];
    ensure!(
        game.catalog.defs.len() == factions.len() * factions[0].len(),
        "the factories and the unit kinds (the rest are abstract): {:?}",
        game.catalog.defs.values().map(|d| &d.name).collect::<Vec<_>>()
    );
    // Each kind's size and movement class (Scout, Heavy, Amphibious, Scout).
    let shape: BTreeMap<u64, (f32, u32)> = [
        ("fox", (2.5, 0)),
        ("big_fox", (5.0, 1)),
        ("marsh_fox", (3.5, 4)),
        ("gunner", (3.0, 0)),
        ("alien", (2.5, 0)),
        ("orc", (5.0, 1)),
        ("frog", (3.5, 4)),
        ("demon", (3.0, 0)),
    ]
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
        let views = (0..2)
            .map(|o| streamed(&mut rt, &mut world, o))
            .collect::<Result<Vec<_>>>()?;
        let agents: BTreeMap<u64, [u32; 2]> = rt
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
            rt.rows(&world, "Position")?,
            rt.rows(&world, "Body")?,
            views,
        ))
    };
    let (d2, defs, teams, positions, bodies, views) = run(2)?;
    let teams: BTreeMap<u64, u32> = teams.into_iter().map(|(e, b)| (e, decode::<u32>(&b))).collect();
    let positions: BTreeMap<u64, [f32; 2]> = positions.into_iter().map(|(e, b)| (e, decode(&b))).collect();
    let bodies: BTreeMap<u64, [f32; 3]> = bodies.into_iter().map(|(e, b)| (e, decode(&b))).collect();
    let mut count: BTreeMap<(u64, u32), usize> = BTreeMap::new();
    for (e, b) in &defs {
        let def: u64 = decode(b);
        let ally = teams[e];
        *count.entry((def, ally)).or_default() += 1;
        let ([x, y], [_, _, radius]) = (positions[e], bodies[e]);
        let base = if ally == 0 {
            0.15 * EXTENT as f32
        } else {
            0.85 * EXTENT as f32
        };
        let d = (x - base).hypot(y - base);
        if def == def_id(factions[ally as usize][0]) {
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
    // The roster: a factory, two scouts, a heavy, an amphibian and two
    // gunners, each allyteam of its own faction.
    for (ally, kinds) in factions.iter().enumerate() {
        let n = |def: &str| count.get(&(def_id(def), ally as u32)).copied().unwrap_or(0);
        ensure!(
            kinds.map(n) == [1, 2, 1, 1, 2],
            "allyteam {ally} ({kinds:?}): {count:?}"
        );
    }
    for (o, rows) in views.iter().enumerate() {
        let own = rows.iter().filter(|&&(_, ally)| ally == o as u32).count();
        ensure!(
            own == 1 + UNITS as usize && rows.len() == own,
            "observer {o}: {own} own rows of {} (the other base is out of sight)",
            rows.len()
        );
    }
    let (d1, ..) = run(1)?;
    ensure!(d1 == d2, "1 and 2 workers differ");

    // A whole match, bot against bot (`SkirmishBot::pair`): allyteam 0's
    // bot attacks in waves of 8, allyteam 1's in waves of 16. Same winner,
    // tick, digest and effects at 4, 1 and 2 workers, and the pinned golden
    // (debug and release builds agree). A gameplay change moves it: re-pin
    // it on purpose and say so in the commit.
    // Each unit model's idle and run clips.
    let gaits: BTreeMap<u64, (u16, u16)> = ["leela", "mike", "george", "stan", "alien", "orc", "frog", "demon"]
        .into_iter()
        .map(|name| {
            let r = game.rig(name_id(name));
            (name_id(name), (r.idle, r.run))
        })
        .collect();
    // Small row ranges, so the parallel systems (`face`, `scripts`) and
    // every serial one run over many ranges, and up to 4 workers share them.
    let decisive = |workers: usize| -> Result<(u32, u64, u128, Watched, Parts)> {
        let cfg = RuntimeConfig {
            max_workers: 4,
            range_rows: 16,
            parallel_min_rows: 1,
            ..RuntimeConfig::default()
        };
        let fx = FxTap::new(&game.vfs)?;
        let ground = Arc::new(GroundOut::default());
        let mut rt = game.runtime_with_ground(cfg, Some(&fx), Some(ground.clone()))?;
        let mut world = rt.world_for(param, workers)?;
        let bots = SkirmishBot::pair(&rt)?;
        let start = ae_nav::scenario::land_crossing_terrain((EXTENT / 8) as i32);
        // The ground a player sees: the last version published.
        let mut landed = Arc::clone(&start.ground);
        // Attack-moves engage: unit-ticks chasing and holding, and returns
        // from either to heading on.
        let (mut engaged, mut states) = ([0u64; 3], BTreeMap::<u64, u32>::new());
        let mut seen = Watched::default();
        // Units seen dying, and whether they are gone since.
        let mut dying: BTreeMap<u64, bool> = BTreeMap::new();
        // Lasting effects' entities seen (each death's explosion).
        let mut lasting: BTreeSet<u64> = BTreeSet::new();
        for _ in 0..30000 {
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
            let placed = fx.take_placed();
            // An effect on a unit: its offset, turned by the unit's
            // orientation from its ground point, is where it was sent.
            if placed.iter().any(|p| p.2.1.is_some()) {
                let rows = |name: &str| -> Result<BTreeMap<u64, Vec<f32>>> {
                    Ok(rt
                        .rows(&world, name)?
                        .into_iter()
                        .map(|(e, b)| {
                            (
                                e,
                                b.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
                            )
                        })
                        .collect())
                };
                let (positions, orientations) = (rows("Position")?, rows("Orientation")?);
                for (name, from, (pos, local)) in &placed {
                    let Some(l) = local else { continue };
                    let (p, q) = (&positions[from], &orientations[from]);
                    let (x, y, z, w) = (q[0], q[1], q[2], q[3]);
                    // `l` turned by (x, y, z, w).
                    let t = [
                        2.0 * (y * l[2] - z * l[1]),
                        2.0 * (z * l[0] - x * l[2]),
                        2.0 * (x * l[1] - y * l[0]),
                    ];
                    let v = [
                        l[0] + w * t[0] + (y * t[2] - z * t[1]),
                        l[1] + w * t[1] + (z * t[0] - x * t[2]),
                        l[2] + w * t[2] + (x * t[1] - y * t[0]),
                    ];
                    let want = [p[0] + v[0], v[1], p[1] + v[2]];
                    ensure!(
                        (0..3).all(|k| (pos[k] - want[k]).abs() < 1e-3),
                        "{name} on {from:#x}: sent at {pos:?}, its offset {l:?} gives {want:?}"
                    );
                    seen.attached += 1;
                }
            }
            let effects: Vec<(&str, u64)> = placed.iter().map(|p| (p.0, p.1)).collect();
            let shooters: BTreeSet<u64> = effects.iter().filter(|f| f.0 == "muzzle_flash").map(|f| f.1).collect();
            for f in &effects {
                match f.0 {
                    "muzzle_flash" => seen.flashes += 1,
                    "impact" => seen.impacts += 1,
                    "wreck_smoke" => seen.smokes += 1,
                    _ => {}
                }
            }
            for (e, _) in rt.rows(&world, "Fx")? {
                seen.explosions += lasting.insert(e) as u64;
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
                for (_, l) in rt.rows(&world, "Layers")? {
                    let l: Layers = decode(&l);
                    let (idle, run) = gaits[&l.model];
                    match gait(&l) {
                        c if c == idle => seen.idle += 1,
                        c if c == run => seen.running += 1,
                        _ => {}
                    }
                }
            }
            if let Some((version, _)) = ground.take() {
                landed = version;
            }
            let m: [u32; 4] = decode(&rt.rows(&world, "Match")?[0].1);
            if m[0] != u32::MAX && world.tick > m[2] as u64 + 30 {
                let t = &*landed;
                seen.craters = (0..t.cells_y)
                    .flat_map(|y| (0..t.cells_x).map(move |x| (x, y)))
                    .filter(|&(x, y)| t.surface(x, y) < start.surface(x, y))
                    .count() as u64;
                seen.steepened = steepened(t, &start.ground, crater_max_step());
                ensure!(
                    engaged.iter().all(|&n| n > 0),
                    "chase, hold and resume unit-ticks: {engaged:?}"
                );
                println!(
                    "engaged: {} unit-ticks chasing, {} holding, {} resumed; {seen:?}",
                    engaged[0], engaged[1], engaged[2]
                );
                let digest = rt.digest(&world)?;
                return Ok((m[0], m[2] as u64, digest.total, seen, digest.parts));
            }
        }
        println!("no winner; {seen:?}");
        let digest = rt.digest(&world)?;
        Ok((u32::MAX, 0, digest.total, seen, digest.parts))
    };
    let (winner, at, d, seen, parts) = decisive(4)?;
    println!("bot match: winner {winner:#x} at tick {at}, digest {:032x}", d);
    ensure!(
        seen.flashes > 0 && seen.impacts > 0 && seen.idle > 0 && seen.running > 0 && seen.attached > 0,
        "the foxes shot, were hit, idled and ran: {seen:?}"
    );
    ensure!(
        seen.killed > 0 && seen.smokes > 0 && seen.removed > 0 && seen.shot_while_dying == 0,
        "foxes killed into their death, smoked and removed, none shooting while dying: {seen:?}"
    );
    ensure!(
        seen.explosions > seen.killed,
        "every killed fox exploded, and the loser's factory: {seen:?}"
    );
    ensure!(
        seen.craters > 0 && seen.steepened == 0,
        "killed foxes left craters, none with a step no unit climbs: {seen:?}"
    );
    for workers in [1, 2] {
        ensure!(
            decisive(workers)? == (winner, at, d, seen, parts.clone()),
            "the match differs at {workers} worker(s)"
        );
    }
    // The golden's digest part by part (name, hash, rows or system index),
    // pinned so a change that adds a part can show every other part equal.
    // Checked before the total, so one run shows both.
    let unpinned = parts_differ(&parts, GOLDEN_PARTS);
    ensure!(
        unpinned.is_empty(),
        "the golden bot match's digest parts differ (winner {winner:#x} at tick {at}, digest {d:032x}):\n{}\nall parts:\n{}",
        unpinned.join("\n"),
        parts_table(&parts)
    );
    ensure!(
        (winner, at, d) == (0, 11280, 0x29c2_885c_3867_b76e_9cab_1d78_3317_7d78),
        "the golden bot match: winner {winner:#x} at tick {at}, digest {d:032x}"
    );
    println!(
        "{} spawned per allyteam, own rows in both render worlds; digest {:016x}",
        1 + UNITS,
        d2 as u64
    );
    Ok(())
}

/// A world digest's parts: (name, hash, rows or a host system's index).
type Parts = Vec<(String, u128, u64)>;

/// The golden bot match's digest parts, in digest order.
const GOLDEN_PARTS: &[(&str, u128, u64)] = &[
    ("Fx", 0xeb7cc8a972a84c5dd6dfac53d0cf8475, 2),
    ("BoneId", 0xaaff0612c204f42c299ffdff6a2b740f, 36),
    ("NavAgent", 0xd847fd878d82732063e8c9a0abdb4804, 80),
    ("NavMode", 0x7ad5f08f291b0a3e7dcecfd804bfd44d, 80),
    ("Team", 0xe6d4d1d80738a38df495b923ae21a3ed, 81),
    ("BoneAnim", 0x2ad09b1b89c5d352dc2b851aa100d041, 36),
    ("Orientation", 0xae72e590cf695c35ac779d32c2a56aef, 80),
    ("Look", 0x2359e18f9b3e8d9964da4b605f94bddb, 81),
    ("Volume", 0x715069a4192e9855609a4175efbd5df4, 81),
    ("Weapons", 0x32b0c7e1c81e984c469ec98aa56204b3, 80),
    ("Upright", 0x90579c0e555c361c97d839db41bd5228, 80),
    ("Match", 0x7dadd190af71736f3c7b9f2ebef044a5, 1),
    ("WeaponCooldown", 0xe88036a705ae815d49928271431f6d48, 80),
    ("Weapon", 0xca0942568435d88a2f7aa860c52b04f9, 80),
    ("Script", 0x8171e664809d64e38c77d05a22f6d3ff, 80),
    ("Ground", 0x9b337d06697753872a02e22bc977e065, 81),
    ("Callins", 0x535f6547473b14bdb5d42a6707a51f38, 80),
    ("Death", 0x9c7f5f1dcb177573bdb3837ecc69595c, 81),
    ("Health", 0xfe2febd3e0550dca4a3996d068dfe9e5, 81),
    ("Position", 0x0ee8451ab7b2d3aeb7ffc7ca461e1be2, 81),
    ("Goal", 0x00000000000000000000000000000000, 0),
    ("Queue", 0xa751eadb3afe014dcc18f2fac4d17d6d, 80),
    ("Factory", 0x68c27a806b7c2a555d2ea85f96c4763c, 1),
    ("Sensor", 0xaf4f2a22eabeabcb00ebb001169ddc27, 81),
    ("Expires", 0x76f28c7f25c1b7ba0d7249a483cadb8b, 2),
    ("Layers", 0x4037ca83e71f129d22bde0e250d0d92c, 80),
    ("Def", 0xab549eacc1d9667fb1bbd40a58eb1be9, 81),
    ("Dying", 0x1fb110b94d6f534b6817db018fe2e7fd, 3),
    ("Armor", 0x3397f2142c9e37d27630460f2fc2ca3d, 81),
    ("Body", 0x7efcd0fa56c47c65d41c427b5fcb3a2b, 81),
    ("Aim", 0x9c46aa1a56b548ac0c948edca1f7d5a9, 80),
    ("(hierarchy)", 0xf3887411db5e2825804d4645bd7c3dd3, 36),
    ("(events)", 0x6716133d7a591fd50d2e0ba48cc306c2, 0),
    ("(host catalog_spawn)", 0x7f0c7cd17f9d6e9d40bba146f2341e66, 4),
    ("(host ground)", 0x0d88020ebb220edcaab44541ce72ca51, 5),
    ("(host nav)", 0x66e81d54351722c27387702f5c889d6d, 6),
];

/// One line for each part of `parts` that differs from `pinned`, by
/// position, and for each one missing on either side.
fn parts_differ(parts: &[(String, u128, u64)], pinned: &[(&str, u128, u64)]) -> Vec<String> {
    let mut out = Vec::new();
    for i in 0..parts.len().max(pinned.len()) {
        match (parts.get(i), pinned.get(i)) {
            (Some((n, h, r)), Some(&(pn, ph, pr))) if (n.as_str(), *h, *r) == (pn, ph, pr) => {}
            (got, want) => out.push(format!("part {i}: got {got:?}, pinned {want:?}")),
        }
    }
    out
}

/// `parts` as the Rust table [`GOLDEN_PARTS`] holds.
fn parts_table(parts: &[(String, u128, u64)]) -> String {
    parts
        .iter()
        .map(|(n, h, r)| format!("    ({n:?}, 0x{h:032x}, {r}),"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Skirmish's `CRATER_MAX_STEP` (the guest crate is not a dependency).
fn crater_max_step() -> i32 {
    80
}

/// Steps between open 8-neighbours of `t` steeper than `limit` and than
/// the same step in `start`.
fn steepened(t: &GroundVersion, start: &GroundVersion, limit: i32) -> u64 {
    let (w, h) = (t.cells_x, t.cells_y);
    let mut n = 0;
    for y in 0..h {
        for x in 0..w {
            for (dx, dy) in [(1, 0), (-1, 1), (0, 1), (1, 1)] {
                let (a, b) = (x + dx, y + dy);
                if !(0..w).contains(&a) || b >= h {
                    continue;
                }
                if t.blocked(x, y) || t.blocked(a, b) {
                    continue;
                }
                let step = |t: &GroundVersion| (t.bed(x, y) as i32 - t.bed(a, b) as i32).abs();
                n += (step(t) > limit.max(step(start))) as u64;
            }
        }
    }
    n
}

/// `UnitCommand`s into a fox's `Queue`: a starting fox holds its place
/// until a move, appended commands queue behind it, the head is popped on arrival, and a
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
        len == 0 && state == 1,
        "a starting fox holds its place: len {len}, state {state}"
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

/// The gait clip a fox shows: the top of its two gait layers that is
/// playing (Skirmish's crossfade puts the new clip on layer 1 over layer
/// 0, or under it on layer 0 while layer 1 fades out).
fn gait(l: &Layers) -> u16 {
    match l.playing(1) {
        0 => l.playing(0),
        c => c,
    }
}

/// The content's fox is the Khronos Fox converted by `ae-tool model
/// convert` in this engine's format: after a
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
    Ok(())
}

/// Allyteam 0's foxes of the many-fox match, and allyteam 1's few that
/// circle them.
const MANY: u64 = 10_000;
const CIRCLING: u64 = 120;
/// The many-fox match's map side for the bases (inside the 2,048 m map,
/// so the circling foxes start near the disc).
const MANY_SIDE: u64 = 1600;
const MANY_TICKS: u64 = 600;
/// `games/skirmish`'s `LIE_MS` at 30 Hz: a fallen fox's smoke goes up as
/// it starts to lie, and it is removed `ceil(3000 × 30 / 1000)` ticks later.
const LIE_TICKS: u64 = 90;
/// How far an answered aim's head may point off the asked direction, as
/// the sim sees the head (custom bones over rest locals: clips do not
/// move it): the script answers within 2° (`AIM_COS`).
const ANSWERED_AIM_BOUND: f32 = 2.0;

/// What the many-fox match showed.
#[derive(Clone, Debug, Default, PartialEq)]
struct Many {
    digest: u128,
    answered: u64,
    /// Largest and mean error of an answered aim, degrees.
    worst: f32,
    mean: f32,
    flashes: u64,
    killed: u64,
    /// Fallen foxes removed, and of those, removed exactly `LIE_TICKS`
    /// after their smoke.
    removed: u64,
    lay_right: u64,
    /// The highest entity index (the script slots).
    top_index: u32,
}

/// A unit's custom bones as the world holds them: `BoneId` and
/// `BoneAnim` rows by their parent unit.
fn custom_bones(rt: &Runtime, world: &World) -> Result<BTreeMap<u64, BTreeMap<u16, BoneAnim>>> {
    let anims: BTreeMap<u64, Vec<u8>> = rt.rows(world, "BoneAnim")?.into_iter().collect();
    let mut out: BTreeMap<u64, BTreeMap<u16, BoneAnim>> = BTreeMap::new();
    for (e, id) in rt.rows(world, "BoneId")? {
        let unit = rt.parent(world, e).expect("a bone has its unit");
        let id: BoneId = decode(&id);
        out.entry(unit).or_default().insert(id.bone, decode(&anims[&e]));
    }
    Ok(out)
}

/// How far the rig's muzzle bone (the head, or a gun arm) points from
/// `dir`, degrees, as the sim sees it at frame `now`: each bone up the
/// chain its custom local if it has one (not released), else its rest
/// local, composed as 3x4 matrices (`ae_sdk::anim::synced`), then turned
/// by the unit's orientation (`ae_sdk::aim::bone_world`), computed here
/// with `ae_sdk::anim`'s maths.
fn muzzle_off(
    rig: &Rig,
    bones: Option<&BTreeMap<u16, BoneAnim>>,
    now: u64,
    o: &ae_sdk::aim::Orientation,
    dir: [f32; 3],
) -> f32 {
    let fox = &*rig.model;
    let mut chain = vec![rig.muzzle];
    while let Some(p) = fox.bones[*chain.last().unwrap()].parent {
        chain.push(p as usize);
    }
    let (mut g, mut r) = (math::IDENTITY, math::IDENTITY);
    for &b in chain.iter().rev() {
        let bone = &fox.bones[b];
        let rest_local = affine_rows(&bone.rest);
        let custom = bones.and_then(|c| c.get(&(b as u16))).filter(|a| !a.is_released());
        let local = match custom {
            Some(a) => {
                let rest = Rest {
                    parent: bone.parent.unwrap_or(u32::MAX),
                    translation: bone.translation,
                    rotation: bone.rotation,
                    scale: bone.scale,
                };
                let (t, q, s) = a.local(&rest, now, false, TICK_SECONDS);
                math::trs(t, q, s)
            }
            None => rest_local,
        };
        g = math::mul(&g, &local);
        r = math::mul(&r, &rest_local);
    }
    let carried = math::mat3_mul(&math::mat3(&g), &math::mat3_inverse(&math::mat3(&r)));
    let basis = math::mat3_mul(&math::quat_mat3(o.rot), &carried);
    let f = math::mat3_apply(&basis, rig.pointing);
    let n = (dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]).sqrt();
    let fl = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
    ((f[0] * dir[0] + f[1] * dir[1] + f[2] * dir[2]) / (n * fl))
        .clamp(-1.0, 1.0)
        .acos()
        .to_degrees()
}

/// Ten thousand foxes standing in their disc while a few enemies circle
/// it on move orders (`UnitCommand` every 45 ticks to a point 30° on
/// around the disc, 100 m out): the foxes in range take them as targets,
/// aim and fire, the circling ones fire back and die. Checked:
/// * every answered aim's head points along the asked direction, within
///   the bound, from the model, the custom bones and the orientation in
///   the world (computed here, not by the game);
/// * every fallen fox lies `LIE_TICKS` from its smoke to its removal (the
///   death script's `sleep(LIE_MS)` in ticks);
/// * the entity indices stay below the game's script slots;
/// * the world, the aims and the deaths are the same at 4 and 1 workers.
#[test]
fn ten_thousand_foxes_aim_at_circling_enemies() -> Result<()> {
    let _one = ONE_RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
    let game = Game::new()?;
    let mut rigs: BTreeMap<u64, Rig> = BTreeMap::new();
    let param = MANY_SIDE << 24 | MANY << 40 | CIRCLING << 56;
    let mut run = |workers: usize| -> Result<Many> {
        let cfg = RuntimeConfig {
            max_workers: 4,
            ..RuntimeConfig::default()
        };
        let fx = FxTap::new(&game.vfs)?;
        let mut rt = game.runtime(cfg, Some(&fx))?;
        let stream = rt
            .schema
            .components
            .iter()
            .find(|c| c.name == "UnitCommand")
            .unwrap()
            .id;
        let mut world = rt.world_for(param, workers)?;
        let mut out = Many::default();
        let mut aimed: BTreeMap<u64, u32> = BTreeMap::new();
        let mut smoked: BTreeMap<u64, u64> = BTreeMap::new();
        let mut errors = 0.0f64;
        for _ in 0..MANY_TICKS {
            let mut bundle = TickBundle::new(world.tick);
            if world.tick.is_multiple_of(45)
                && let Some(bases) = ae_bot::bases(&rt, &world)?
            {
                let (cx, cy) = bases[0];
                let queues: BTreeSet<u64> = rt.rows(&world, "Queue")?.into_iter().map(|r| r.0).collect();
                let teams: BTreeMap<u64, u32> = rt
                    .rows(&world, "Team")?
                    .into_iter()
                    .map(|(e, b)| (e, decode(&b)))
                    .collect();
                for (e, b) in rt.rows(&world, "Position")? {
                    if teams.get(&e) != Some(&1) || !queues.contains(&e) {
                        continue;
                    }
                    let body: ae_sdk::nav::Position = decode(&b);
                    let a = (body.y - cy).atan2(body.x - cx) + 30f32.to_radians();
                    // 100 m outside the disc's edge.
                    let r = 678.0 + 100.0;
                    bundle.commands.push(ae_bot::unit_command(
                        1,
                        stream,
                        e,
                        ae_bot::MOVE,
                        false,
                        cx + r * a.cos(),
                        cy + r * a.sin(),
                    ));
                }
            }
            rt.tick_with(&mut world, workers, &bundle)?;
            let tick = world.tick;
            for (effect, from) in fx.take() {
                if effect == "wreck_smoke" {
                    smoked.insert(from, tick);
                } else if effect == "muzzle_flash" {
                    out.flashes += 1;
                }
            }
            let weapons: Vec<(u64, ae_sdk::aim::Weapons)> = rt
                .rows(&world, "Weapons")?
                .into_iter()
                .map(|(e, b)| (e, decode(&b)))
                .collect();
            // A withdrawn answer (a gun arm's chain released on a lost
            // target zeroes `asked` and `aimed`): its request ids start
            // again, so the next answers count as new.
            for (e, w) in &weapons {
                if w.aimed[0] == 0 {
                    aimed.remove(e);
                }
            }
            let answered: Vec<(u64, ae_sdk::aim::Weapons)> = weapons
                .into_iter()
                .filter(|(e, w)| w.is_aimed(0) && aimed.insert(*e, w.aimed[0]) != Some(w.aimed[0]))
                .collect();
            if !answered.is_empty() {
                let of =
                    |name: &str| -> Result<BTreeMap<u64, Vec<u8>>> { Ok(rt.rows(&world, name)?.into_iter().collect()) };
                let orientations = of("Orientation")?;
                let layers = of("Layers")?;
                let custom = custom_bones(&rt, &world)?;
                for (e, w) in &answered {
                    let model = decode::<Layers>(&layers[e]).model;
                    let rig = rigs.entry(model).or_insert_with(|| game.rig(model));
                    // Answered in the tick just run (`run.tick()`, one
                    // before the world's).
                    let err = muzzle_off(rig, custom.get(e), tick - 1, &decode(&orientations[e]), w.dir(0));
                    out.answered += 1;
                    out.worst = out.worst.max(err);
                    errors += err as f64;
                }
            }
            let dying: BTreeSet<u64> = rt.rows(&world, "Dying")?.into_iter().map(|r| r.0).collect();
            let alive: BTreeSet<u64> = rt.rows(&world, "Body")?.into_iter().map(|r| r.0).collect();
            smoked.retain(|e, at| {
                if alive.contains(e) {
                    return true;
                }
                out.removed += 1;
                out.lay_right += (tick - *at == LIE_TICKS) as u64;
                false
            });
            out.killed = out.killed.max(dying.len() as u64 + out.removed);
            if let Some(&e) = alive.last() {
                out.top_index = out
                    .top_index
                    .max(alive.iter().map(|&e| e as u32).max().unwrap_or(e as u32));
            }
        }
        out.mean = (errors / out.answered.max(1) as f64) as f32;
        out.digest = rt.digest(&world)?.total;
        Ok(out)
    };
    let four = run(4)?;
    println!("{MANY} foxes, {CIRCLING} circling: {four:?}");
    ensure!(
        four.answered > 1000 && four.flashes > 500,
        "the foxes aimed and fired at the circling ones: {four:?}"
    );
    ensure!(
        four.worst < ANSWERED_AIM_BOUND,
        "an answered aim points {:.2}° off the asked direction (bound {ANSWERED_AIM_BOUND}°)",
        four.worst
    );
    ensure!(
        four.removed > 20 && four.lay_right == four.removed,
        "fallen foxes lie {LIE_TICKS} ticks after their smoke: {four:?}"
    );
    ensure!(
        four.top_index < 1 << 15,
        "entity index {} past the script slots",
        four.top_index
    );
    let one = run(1)?;
    ensure!(one == four, "1 worker differs from 4:\n{one:?}\n{four:?}");
    Ok(())
}
