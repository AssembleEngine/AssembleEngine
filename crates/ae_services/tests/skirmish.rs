//! The skirmish game spawning from its content: the catalogue
//! (`games/skirmish/content/defs/`) is loaded through the VFS, checked
//! against the game's schema, and the catalogue service spawns the
//! `SpawnRequest`s of the game's `start` system; the model service has
//! the content's models (the four mechs and four monsters the defs name).
//! * Each allyteam gets one factory of its faction at its base and its
//!   starting units around it (the roster: two scouts, two gunners, a
//!   heavy and an amphibian; allyteam 0's the mechs `scout`, `gunner`,
//!   `heavy` and `amphibian` from a `factory`, allyteam 1's the monsters
//!   `alien`, `demon`, `orc` and `frog` from a `den`), with the def's values (health, radius, sensors, nav agent and its
//!   movement class) and its `Team`.
//! * Each allyteam's render world (`Runtime::stream`, Skirmish's stream
//!   systems) holds them as its own rows and nothing else: the other base
//!   is far out of sight and radar.
//! * The world is the same at 1 and 2 workers.
//! * Two bots play a whole match (`ae_bot::SkirmishBot`): the starting
//!   units hold their places, the factories start a minute in and their
//!   units gather at the rally points, the bots attack-move waves at the
//!   enemy base, and the match ends with a winner at a pinned tick and
//!   digest (the golden), the same at 1 and 4 workers over small row
//!   ranges. On the way the units run and idle, every shot sends its
//!   weapon's muzzle flash on the `fx` channel (read here from the
//!   channel's outbox), a hit its impact, a Heavy's cannon blast its own
//!   impact where it goes off and digs craters there; a unit at 0 health is killed into
//!   its death script (`Dying`, never shooting again), its death weapon's
//!   explosion a lasting effect entity (`Fx`), and removed when the script
//!   ends. Of the shots along rays most hit their target, none an ally (the
//!   Heavies' shells are only counted), and no ally holds a slot's fire, as
//!   no weapon's shots hit allies (`Arms`, read each tick). A match still on at the cap fails.
//! * Small fights on a level spot ([`fight`]): what blocks a line of fire
//!   and what a blocked unit does about it (moves for a clear one, goes
//!   back, gives up and takes the next target), allies in the way of
//!   weapons that hit them and of those that do not, the water, rocks that
//!   stop shots, wear down and sink with their ground, the spread,
//!   shots that fly (their hits and splash, lead, arcs, lifetimes);
//!   and weapon files the game refuses.
//! * Ten thousand units stand in their disc while a few enemies circle it:
//!   answered aims point where they were asked, fallen units lie for the
//!   death script's sleep in ticks.
//!
//! Runtimes share nothing, so the tests run in parallel, a few at a time for
//! their memory ([`turn`]).

use ae_bot::SkirmishBot;
use ae_catalog::{Catalog, def_id};
use ae_ground::out::GroundOut;
use ae_ground::version::GroundVersion;
use ae_model::Model;
use ae_sdk::abi::name_id;
use ae_sdk::anim::{BoneAnim, BoneId, Layers, Rest, math};
use ae_sdk::weapons::{Arms, GIVEN_UP, Stance, arc, blocked, outcome};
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
use ae_wasm::Metering;
use anyhow::{Context, Result, ensure};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

const UNITS: u64 = 6;
/// The golden bot match's tick cap: a match still on by then has stalled
/// (it fails).
const MATCH_CAP: u64 = 45_000;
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
    rt.stream(world, observer, 2, &mut frame)?;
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

/// How many of the tests' runtimes live at once, for the machine's memory.
const RUNTIMES: usize = 6;

/// A test's leave to have a runtime, until dropped.
struct Turn;

static TAKEN: Mutex<usize> = Mutex::new(0);
static GIVEN_BACK: Condvar = Condvar::new();

/// Waits while [`RUNTIMES`] others have a runtime.
fn turn() -> Turn {
    let taken = TAKEN.lock().unwrap();
    *GIVEN_BACK.wait_while(taken, |n| *n >= RUNTIMES).unwrap() += 1;
    Turn
}

impl Drop for Turn {
    fn drop(&mut self) {
        *TAKEN.lock().unwrap() -= 1;
        GIVEN_BACK.notify_one();
    }
}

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
            .map(|(name, from, _, _)| (name, from))
            .collect()
    }

    /// Where each effect that went off in the air was since the last call
    /// (`FX_AIR` in `flags`), its height over the ground.
    fn take_air(&self) -> Vec<[f32; 3]> {
        let word = |r: &[u8], at: usize| u32::from_le_bytes(r[at..at + 4].try_into().unwrap());
        let sent = self.channel.take_sent();
        let air = sent.iter().filter(|r| word(r, 88) & 256 != 0);
        air.map(|r| [32, 36, 40].map(|at| f32::from_bits(word(r, at))))
            .collect()
    }

    /// [`Self::take`] with each record's `to` entity (byte 72), its `pos`
    /// (byte 32), when it is on its unit (`FX_ATTACHED` in `flags`, byte 88)
    /// its `local` (byte 92), and its `dir` (byte 48).
    fn take_placed(&self) -> Vec<(&str, u64, u64, Sent)> {
        let f3 = |r: &[u8], at: usize| -> [f32; 3] {
            std::array::from_fn(|k| f32::from_le_bytes(r[at + 4 * k..at + 4 * k + 4].try_into().unwrap()))
        };
        self.channel
            .take_sent()
            .iter()
            .map(|r| {
                assert_eq!(r.len(), 104, "an FxRecord");
                let from = u64::from_le_bytes(r[64..72].try_into().unwrap());
                let to = u64::from_le_bytes(r[72..80].try_into().unwrap());
                let effect = u32::from_le_bytes(r[80..84].try_into().unwrap());
                let flags = u32::from_le_bytes(r[88..92].try_into().unwrap());
                let local = (flags & 2 != 0).then(|| f3(r, 92));
                (
                    self.names[effect as usize].as_str(),
                    from,
                    to,
                    (f3(r, 32), local, f3(r, 48)),
                )
            })
            .collect()
    }
}

/// A sent effect record's `pos`, its `local` when it is on its unit, and its
/// `dir`.
type Sent = ([f32; 3], Option<[f32; 3]>, [f32; 3]);

/// What every test's [`Game`] shares: the game built, its models read and
/// its map made once for the process. Not the catalogue: it carries the
/// content's `data/` files, and a test's own weapons are one.
struct Shared {
    wasm: Vec<u8>,
    schema: ae_sim::schema::Schema,
    models: ModelPlugin,
    nav: NavPlugin,
}

fn content() -> Result<ae_vfs::Vfs> {
    let mut vfs = ae_vfs::Vfs::new();
    vfs.mount_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../games/skirmish/content"))?;
    Ok(vfs)
}

fn shared() -> Result<&'static Shared> {
    static SHARED: OnceLock<Result<Shared, String>> = OnceLock::new();
    let load = || -> Result<Shared> {
        let wasm = match std::env::var_os("AE_SNAPSHOT_WASM") {
            Some(path) => std::fs::read(path)?,
            None => ae_sim::build::game("skirmish")?,
        };
        let schema = ae_sim::schema::Schema::from_module(&wasm)?;
        let models = ModelPlugin::from_content(&content()?)?;
        ensure!(!models.is_empty(), "the content's unit");
        Ok(Shared {
            wasm,
            schema,
            models,
            nav: NavPlugin::new(Map::LandCrossing, (EXTENT / 8) as i32),
        })
    };
    SHARED
        .get_or_init(|| load().map_err(|e| format!("{e:#}")))
        .as_ref()
        .map_err(|e| anyhow::anyhow!("{e}"))
}

/// The game, its content's catalogue and models.
struct Game {
    wasm: &'static [u8],
    vfs: ae_vfs::Vfs,
    catalog: Arc<Catalog>,
    models: ModelPlugin,
    nav: NavPlugin,
    /// The workers a [`fight`] runs on.
    workers: usize,
    /// What stands on a [`fight`]'s spot.
    rocks: Vec<Rock>,
    /// A [`fight`]'s bases are the map's own, not nearer ones ([`bases_near`]).
    own_bases: bool,
}

/// A prop of a [`fight`]: its kind, its place (metres east and south of the
/// spot's middle), its turn in degrees and its radius.
#[derive(Clone, Copy, Debug)]
struct Rock(&'static str, (f32, f32), f32, f32);

impl Game {
    fn new() -> Result<Self> {
        Self::with_weapons("", |_| {})
    }

    /// With the Heavy's cannon an instant one, for the fights that are about
    /// lines of fire and not about flight ([`of_rays`]).
    fn of_rays() -> Result<Self> {
        Self::with_weapons("of_rays", of_rays)
    }

    /// With the content's weapons as `edit` changes them, for the test
    /// `name` (in its files' directory); the Gunner's beam is a gun that hits on
    /// the tick it fires ([`gunner_shoots`]).
    fn with_weapons(name: &str, edit: impl Fn(&mut serde_json::Value)) -> Result<Self> {
        let shared = shared()?;
        let mut vfs = content()?;
        if !name.is_empty() {
            let mut weapons = serde_json::from_slice(&vfs.read("data/weapons.json")?)?;
            gunner_shoots(&mut weapons);
            edit(&mut weapons);
            // Its own: tests that run at once may share a name.
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
                .join("skirmish")
                .join(format!("{}-{name}", NEXT.fetch_add(1, Ordering::Relaxed)));
            std::fs::create_dir_all(dir.join("data"))?;
            std::fs::write(dir.join("data/weapons.json"), serde_json::to_vec(&weapons)?)?;
            vfs.mount_dir(dir)?;
        }
        Ok(Self {
            wasm: &shared.wasm,
            catalog: Arc::new(Catalog::load(&vfs, "defs", &shared.schema)?),
            vfs,
            models: shared.models.clone(),
            nav: shared.nav.clone(),
            workers: 1,
            rocks: Vec::new(),
            own_bases: false,
        })
    }

    fn with_rocks(self, rocks: &[Rock]) -> Self {
        Self {
            rocks: rocks.to_vec(),
            ..self
        }
    }

    /// With a [`fight`]'s bases where the map has them: for one whose numbers
    /// turn on the very tick and heading its fighters arrive with. The walk
    /// takes longer.
    fn with_own_bases(self) -> Self {
        Self {
            own_bases: true,
            ..self
        }
    }

    /// With props of `kind` of this health a square metre.
    fn softer(mut self, kind: &str, health: f32) -> Result<Self> {
        let mut props: serde_json::Value = serde_json::from_slice(&self.vfs.read("data/props.json")?)?;
        props["kinds"][kind]["health"] = serde_json::json!(health);
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("skirmish/softer");
        std::fs::create_dir_all(dir.join("data"))?;
        std::fs::write(dir.join("data/props.json"), serde_json::to_vec(&props)?)?;
        self.vfs.mount_dir(dir)?;
        // (The guest reads the data files the catalogue came with.)
        self.catalog = Arc::new(Catalog::load(&self.vfs, "defs", &shared()?.schema)?);
        Ok(self)
    }

    /// With every unit leaving `wreck` for `lasts_ms` where it dies, and nothing
    /// after it. They are in units' way `radius` body radii wide (0: not), with the
    /// health the content gives that wreck.
    fn with_wrecks(self, wreck: &str, lasts_ms: u32, radius: f32) -> Result<Self> {
        let mut wrecks: serde_json::Value = serde_json::from_slice(&self.vfs.read("data/wrecks.json")?)?;
        let health = wrecks["wrecks"][wreck]["health"].clone();
        wrecks["wrecks"] = serde_json::json!({ wreck: {
            "health": health, "lasts_ms": lasts_ms, "radius": radius.max(1.0), "height": 0.5, "way": radius > 0.0,
        }});
        self.leaving(Some((wreck, wrecks)))
    }

    /// With every unit and building leaving the wreck named, of these
    /// `data/wrecks.json`; `None`: leaving nothing.
    fn leaving(mut self, wreck: Option<(&str, serde_json::Value)>) -> Result<Self> {
        let mut defs: serde_json::Value = serde_json::from_slice(&self.vfs.read("defs/units.json")?)?;
        for def in defs["defs"].as_object_mut().expect("defs").values_mut() {
            let components = def["components"].as_object_mut().expect("components");
            if components.remove("Remains").is_some()
                && let Some((name, _)) = &wreck
            {
                components.insert("Remains".into(), serde_json::json!({ "wreck": name }));
            }
        }
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
            .join("skirmish")
            .join(format!("wrecks-{}", NEXT.fetch_add(1, Ordering::Relaxed)));
        std::fs::create_dir_all(dir.join("defs"))?;
        std::fs::create_dir_all(dir.join("data"))?;
        std::fs::write(dir.join("defs/units.json"), serde_json::to_vec(&defs)?)?;
        if let Some((_, wrecks)) = &wreck {
            std::fs::write(dir.join("data/wrecks.json"), serde_json::to_vec(wrecks)?)?;
        }
        self.vfs.mount_dir(dir)?;
        self.catalog = Arc::new(Catalog::load(&self.vfs, "defs", &shared()?.schema)?);
        Ok(self)
    }

    /// The content's model `id` (a `Layers.model`) and what the game's
    /// script uses of it.
    fn rig(&self, id: u64) -> Rig {
        let model = self.models.model(id).expect("a content model").clone();
        let clip = |name: &str| model.clip(name).map(|c| c as u16 + 1);
        let bone = |name: &str| model.bone(name);
        // Skirmish's `names`: a mech's gun arm (its right,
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
            bone("UpperArm.R").zip(bone("PalmR.R")),
            bone("UpperArm.L").zip(bone("Middle1.L")),
            bone("Head"),
        ) {
            (Some((arm, _)), ..) => (arm, [0.0, 0.0, 1.0]),
            (None, Some((arm, hand)), _) => (arm, math::norm(math::sub(rest_at(hand), rest_at(arm)))),
            (None, None, Some(head)) => (head, [1.0, 0.0, 0.0]),
            _ => panic!("model {id:#x} has no head or gun arm"),
        };
        Rig {
            idle: clip("Idle").expect("an idle clip"),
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
            self.wasm,
            cfg,
            vec![
                Arc::new(NavPlugin {
                    ground,
                    ..self.nav.clone()
                }),
                Arc::new(SpatialPlugin::new(self.nav.extent(), 64.0)),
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
    /// (a unit's death, a building's destruction).
    flashes: u64,
    impacts: u64,
    aimed: u64,
    smokes: u64,
    /// Effects sent on their unit, each checked against its unit.
    attached: u64,
    explosions: u64,
    /// Units seen dying, and of those, seen gone again.
    killed: u64,
    removed: u64,
    /// Craters dug: cells below the map's starting ground at the end.
    craters: u64,
    /// Ground commits with no kill's crater among them (a kill's crater
    /// lands two ticks after it): blasts' impact craters.
    impact_craters: u64,
    /// Blasts' effects (an impact on no unit).
    blasts: u64,
    /// Steps between open 8-neighbours steeper at the end than
    /// `CRATER_MAX_STEP` and than at the start.
    steepened: u64,
    /// Unit-ticks (sampled) idling and running, and flashes of units
    /// already dying.
    idle: u64,
    running: u64,
    shot_while_dying: u64,
    /// The weapon slots' shots (`Arms::shots`, `Arms::outcome`): fired, and
    /// what each hit: the slot's target, another enemy, an ally, a neutral
    /// unit, the ground, the water, nothing (lost).
    shots: u64,
    hit_target: u64,
    hit_enemy: u64,
    hit_ally: u64,
    hit_neutral: u64,
    hit_ground: u64,
    hit_water: u64,
    lost: u64,
    /// Shots that flew off (the Heavies' shells), and the most rows of them
    /// at once. A shell that meets the ground shows a blast (`blasts`).
    flown: u64,
    /// Of beams, and how many of them kept one on.
    beams: u64,
    kept_on: u64,
    aloft: u64,
    /// The cannon's shells that flew off and ended, and those whose target
    /// was dead or dying by then.
    ended: u64,
    late: u64,
    /// Slot-ticks a slot was aimed at a shot, to shoot it down.
    at_shots: u64,
    /// Slot-ticks a slot was blocked (`Arms::blocked`), by an ally, by the
    /// ground or the water, and targets given up on (`Arms::given_up`).
    blocked_ally: u64,
    blocked_ground: u64,
    gave_up: u64,
}

impl Watched {
    /// The tick's shots and blocks from each row's `Arms`, against the
    /// last tick's (`last`, by entity; rows start at zero when mounted).
    fn arms(&mut self, now: &[(u64, Vec<u8>)], last: &mut BTreeMap<u64, Arms>) {
        for (e, bytes) in now {
            let a: Arms = decode(bytes);
            let was = last.insert(*e, a).unwrap_or_default();
            for s in 0..a.count as usize {
                match a.blocked[s] {
                    blocked::NONE => {}
                    blocked::ALLY => self.blocked_ally += 1,
                    _ => self.blocked_ground += 1,
                }
                self.gave_up += (GIVEN_UP * s..GIVEN_UP * (s + 1))
                    .filter(|&k| a.given_up_until[k] != was.given_up_until[k])
                    .count() as u64;
                // A slot fires at most once a tick (its reload is longer).
                if a.shots[s] == was.shots[s] {
                    continue;
                }
                assert_eq!(a.shots[s], was.shots[s].wrapping_add(1), "one shot a tick");
                self.shots += 1;
                match a.outcome[s] {
                    outcome::TARGET => self.hit_target += 1,
                    outcome::ENEMY => self.hit_enemy += 1,
                    outcome::ALLY => self.hit_ally += 1,
                    outcome::NEUTRAL => self.hit_neutral += 1,
                    outcome::GROUND => self.hit_ground += 1,
                    outcome::WATER => self.hit_water += 1,
                    outcome::LOST => self.lost += 1,
                    outcome::FLYING => self.flown += 1,
                    outcome::BEAM => {
                        self.beams += 1;
                        // Fired again while on, it shows no new flash.
                        self.kept_on += (a.beam_from[s] == was.beam_from[s]) as u64;
                    }
                    o => panic!("outcome {o} of a shot"),
                }
            }
        }
    }
}

#[test]
fn defs_spawn_with_their_values_and_team() -> Result<()> {
    let _turn = turn();
    let game = Game::new()?;
    let text = game.vfs.read_string("defs/units.json")?;
    ensure!(
        ae_catalog::CatalogFile::parse(&text)?.write() == text,
        "the content file is in canonical form"
    );
    let factory_def = game.catalog.get("factory").unwrap().component("Factory").unwrap();
    ensure!(
        factory_def.bytes[..8] == def_id("scout").to_le_bytes(),
        "`\"builds\": \"scout\"` is the scout def's id"
    );
    let den_def = game.catalog.get("den").unwrap().component("Factory").unwrap();
    ensure!(
        den_def.bytes[..8] == def_id("alien").to_le_bytes(),
        "the den builds the monsters"
    );
    // Each faction's factory and unit kinds: the mechs', then the
    // monsters' (each a mech kind's values on another model).
    let factions = [
        ["factory", "scout", "heavy", "amphibian", "gunner"],
        ["den", "alien", "orc", "frog", "demon"],
    ];
    // (Their navies: `navies_start_in_deep_water_and_fight`.)
    const NAVAL: usize = 8;
    ensure!(
        game.catalog.defs.len() == factions.len() * (factions[0].len() + AIRCRAFT) + NAVAL,
        "the factories and the unit kinds (the rest are abstract): {:?}",
        game.catalog.defs.values().map(|d| &d.name).collect::<Vec<_>>()
    );
    // (And three aircraft each, which `tests/air.rs` flies.)
    const AIRCRAFT: usize = 3;
    // Each kind's size and movement class (Scout, Heavy, Amphibious, Scout).
    let shape: BTreeMap<u64, (f32, u32)> = [
        ("scout", (2.5, 0)),
        ("heavy", (5.0, 1)),
        ("amphibian", (3.5, 4)),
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
        let d = ae_math::hypot(x - base, y - base);
        if def == def_id(factions[ally as usize][0]) {
            ensure!(
                d < 1.0 && radius == 20.0,
                "factory of {ally} at ({x}, {y}), radius {radius}"
            );
        } else {
            let want = shape[&def].0;
            ensure!(
                d < 130.0 && radius == want,
                "unit of {ally} {d:.0} m from base, radius {radius} (its def says {want})"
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
    Ok(())
}

/// A whole match, bot against bot (`SkirmishBot::pair`): allyteam 0's bot
/// attacks in waves of 8, allyteam 1's in waves of 16. What it shows is
/// checked tick by tick at 4 workers, and it ends at the pinned golden
/// (debug and release builds agree), part by part;
/// [`the_bot_match_is_the_same_at_one_worker`] plays it at 1 to the same
/// golden. A gameplay change moves it: re-pin it on purpose and say so in
/// the commit.
///
/// The effects it sends are not compared between worker counts here:
/// `fx.rs` does that, and that nobody listening changes nothing.
#[test]
fn a_bot_match_plays_out_to_its_golden() -> Result<()> {
    // What a weapon shows as it fires.
    const FLASHES: [&str; 5] = [
        "muzzle_flash",
        "laser_muzzle",
        "rocket_launch",
        "missile_launch",
        "bomb_release",
    ];
    let _turn = turn();
    let game = Game::new()?;
    // Each unit model's idle and run clips.
    let gaits: BTreeMap<u64, (u16, u16)> = ["leela", "mike", "george", "stan", "alien", "orc", "frog", "demon"]
        .into_iter()
        .map(|name| {
            let r = game.rig(name_id(name));
            (name_id(name), (r.idle, r.run))
        })
        .collect();
    let watched = |workers: usize| -> Result<(u32, u64, u128, Watched, Parts)> {
        let fx = FxTap::new(&game.vfs)?;
        let ground = Arc::new(GroundOut::default());
        let mut rt = game.runtime_with_ground(match_config(), Some(&fx), Some(ground.clone()))?;
        let mut world = rt.world_for(MATCH_PARAM, workers)?;
        let bots = SkirmishBot::pair(&rt)?;
        let start = ae_nav::scenario::land_crossing_terrain((EXTENT / 8) as i32);
        // The ground a player sees: the last version published.
        let mut landed = Arc::clone(&start.ground);
        // Attack-moves engage: unit-ticks chasing and holding, and returns
        // from either to heading on.
        let (mut engaged, mut states) = ([0u64; 3], BTreeMap::<u64, u32>::new());
        let mut seen = Watched::default();
        // Each row's `Arms` as the last tick left it.
        let mut arms = BTreeMap::new();
        // Units seen dying, and whether they are gone since.
        let mut dying: BTreeMap<u64, bool> = BTreeMap::new();
        // The shots in the air and their targets.
        let mut flying: BTreeMap<u64, u64> = BTreeMap::new();
        // Lasting effects' entities seen (each death's explosion).
        let mut lasting: BTreeSet<u64> = BTreeSet::new();
        // The ticks units were killed at (`Dying.killed_at`).
        let mut kills: BTreeSet<u64> = BTreeSet::new();
        while world.tick < MATCH_CAP {
            let now = world.tick;
            let mut bundle = TickBundle::new(world.tick);
            for b in &bots {
                b.commands(&rt, &world, &mut bundle.commands)?;
            }
            rt.tick_with(&mut world, workers, &bundle)?;
            seen.arms(&rt.rows(&world, "Arms")?, &mut arms);
            let aloft = rt.rows(&world, "Shot")?;
            seen.aloft = seen.aloft.max(aloft.len() as u64);
            let up: BTreeSet<u64> = aloft.iter().map(|s| s.0).collect();
            flying.retain(|e, target| {
                let flies = up.contains(e);
                if !flies {
                    seen.ended += 1;
                    seen.late += dying.contains_key(target) as u64;
                }
                flies
            });
            let targets = arms.values().flat_map(|a| a.target);
            seen.at_shots += targets.filter(|t| up.contains(&t.0)).count() as u64;
            flying.extend(
                aloft
                    .iter()
                    .map(|(e, s)| (*e, decode::<ae_sdk::shots::Shot>(s)))
                    .filter(|(_, s)| s.weapon == name_id("heavy_gun"))
                    .map(|(e, s)| (e, s.target.0)),
            );
            for (e, s) in &aloft {
                let s: ae_sdk::shots::Shot = decode(s);
                ensure!(s.ends > now && s.born <= now, "{e:#x} flies on past its time: {s:?}");
                ensure!(
                    s.born < now || !dying.contains_key(&s.target.0),
                    "{e:#x} is fired at a unit already dying: {s:?}"
                );
            }
            for (e, q) in rt.rows(&world, "Queue")? {
                let state: u32 = decode(&q[644..]);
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
            if placed.iter().any(|p| p.3.1.is_some()) {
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
                let flying = rows("Aloft")?;
                for (name, from, _, (pos, local, _)) in &placed {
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
                    // An aircraft's is over the ground under it, and it may
                    // have flown on in the tick (`height` and `ground`, 6 and 7).
                    let (up, off) = flying.get(from).map_or((0.0, 1e-3), |a| (a[6] - a[7], 8.0));
                    let want = [p[0] + v[0], up + v[1], p[1] + v[2]];
                    ensure!(
                        (0..3).all(|k| (pos[k] - want[k]).abs() < off),
                        "{name} on {from:#x}: sent at {pos:?}, its offset {l:?} gives {want:?}"
                    );
                    seen.attached += 1;
                }
            }
            let effects: Vec<(&str, u64)> = placed.iter().map(|p| (p.0, p.1)).collect();
            let shooters: BTreeSet<u64> = effects.iter().filter(|f| FLASHES.contains(&f.0)).map(|f| f.1).collect();
            seen.blasts += placed
                .iter()
                .filter(|(name, from, _, (_, local, _))| *name == "heavy_hit" && *from == 0 && local.is_none())
                .count() as u64;
            // A hit says which way its shot came, while who fired it stands, and
            // not how far that is.
            for (name, .., (_, _, dir)) in placed.iter().filter(|p| matches!(p.0, "impact" | "heavy_hit")) {
                let long = dir.iter().map(|v| v * v).sum::<f32>();
                ensure!(
                    long == 0.0 || (long - 1.0).abs() < 1e-3,
                    "{name}: its shot came {dir:?}"
                );
                seen.aimed += u64::from(long > 0.0);
            }
            for f in &effects {
                match f.0 {
                    f if FLASHES.contains(&f) => seen.flashes += 1,
                    "impact" | "heavy_hit" | "laser_hit" | "amphibian_hit" => seen.impacts += 1,
                    "wreck_smoke" => seen.smokes += 1,
                    _ => {}
                }
            }
            for (e, _) in rt.rows(&world, "Fx")? {
                seen.explosions += lasting.insert(e) as u64;
            }
            // A unit may fire in the tick it is killed (`fire` runs before
            // `on_hit`), never after.
            seen.shot_while_dying += shooters.iter().filter(|e| dying.contains_key(e)).count() as u64;
            for (e, d) in rt.rows(&world, "Dying")? {
                kills.insert(decode::<u64>(&d));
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
                    // (An aircraft has none.)
                    let Some(&(idle, run)) = gaits.get(&l.model) else {
                        continue;
                    };
                    match gait(&l) {
                        c if c == idle => seen.idle += 1,
                        c if c == run => seen.running += 1,
                        _ => {}
                    }
                }
            }
            if let Some((version, _)) = ground.take() {
                landed = version;
                // A kill's crater is emitted the tick after it and lands
                // the tick after that: a commit with no kill in the ticks
                // before (a margin either way) landed blasts' craters only.
                seen.impact_craters += kills.range(now.saturating_sub(4)..=now).next().is_none() as u64;
            }
            if let Some((winner, at)) = match_over(&rt, &world)? {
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
                return Ok((winner, at, digest.total, seen, digest.parts));
            }
        }
        anyhow::bail!("no winner by tick {MATCH_CAP} at {workers} worker(s): a stalled match; {seen:?}")
    };
    let (winner, at, d, seen, parts) = watched(4)?;
    println!("bot match: winner {winner:#x} at tick {at}, digest {:032x}", d);
    ensure!(
        seen.flashes > 0
            && seen.impacts > 0
            && seen.aimed > 0
            && seen.idle > 0
            && seen.running > 0
            && seen.attached > 0,
        "the units shot, were hit, idled and ran: {seen:?}"
    );
    ensure!(
        seen.killed > 0 && seen.smokes > 0 && seen.removed > 0 && seen.shot_while_dying == 0,
        "units killed into their death, smoked and removed, none shooting while dying: {seen:?}"
    );
    ensure!(
        seen.explosions > seen.killed,
        "every killed unit exploded, and the loser's factory: {seen:?}"
    );
    ensure!(
        seen.craters > 0 && seen.steepened == 0,
        "killed units left craters, none with a step no unit climbs: {seen:?}"
    );
    ensure!(
        seen.blasts > 0 && seen.impact_craters > 0,
        "the Heavies' cannon blasts showed and dug craters: {seen:?}"
    );
    // Shots along rays: each with its flash; most on their target, none on
    // an ally, and no ally in the way of one (no weapon collides with
    // allies).
    let hits = [
        seen.hit_target,
        seen.hit_enemy,
        seen.hit_ally,
        seen.hit_neutral,
        seen.hit_ground,
        seen.hit_water,
        seen.lost,
        seen.flown,
        seen.beams,
    ];
    ensure!(
        seen.shots == seen.flashes + seen.kept_on && hits.iter().sum::<u64>() == seen.shots,
        "a flash and an outcome a shot: {seen:?}"
    );
    // (A wreck that comes to lie in a line of fire in the tick of the shot takes
    // it: one shot of this match.)
    ensure!(
        seen.flown > 100
            && seen.hit_target * 10 > (seen.shots - seen.flown - seen.beams) * 9
            && seen.hit_ally == 0
            && seen.hit_neutral * 1000 < seen.shots,
        "shots along rays hit their targets ({} of {}), no ally: {seen:?}",
        seen.hit_target,
        seen.shots - seen.flown - seen.beams
    );
    ensure!(
        seen.kept_on > 0 && seen.beams > seen.kept_on,
        "beams that stay on: {seen:?}"
    );
    // 68% when a slot takes the nearest whatever is in flight at it, 48% as it
    // is.
    ensure!(
        seen.late * 100 < seen.ended * 58,
        "{} of {} shells came down after their target had died",
        seen.late,
        seen.ended
    );
    ensure!(seen.at_shots > 0, "no one shot at a rocket: {seen:?}");
    ensure!(
        seen.blocked_ally == 0,
        "an ally held the fire of a weapon whose shots pass it: {seen:?}"
    );
    at_the_golden(winner, at, d, &parts)
}

/// The match of [`a_bot_match_plays_out_to_its_golden`] at 1 worker, with
/// nobody listening to its effects or ground: the same golden, so the worker
/// count changes nothing.
#[test]
fn the_bot_match_is_the_same_at_one_worker() -> Result<()> {
    let _turn = turn();
    let game = Game::new()?;
    let mut rt = game.runtime(match_config(), None)?;
    let mut world = rt.world_for(MATCH_PARAM, 1)?;
    let bots = SkirmishBot::pair(&rt)?;
    while world.tick < MATCH_CAP {
        let mut bundle = TickBundle::new(world.tick);
        for b in &bots {
            b.commands(&rt, &world, &mut bundle.commands)?;
        }
        rt.tick_with(&mut world, 1, &bundle)?;
        if let Some((winner, at)) = match_over(&rt, &world)? {
            let digest = rt.digest(&world)?;
            at_the_golden(winner, at, digest.total, &digest.parts)?;
            // It ends as the loser's last factory begins to die; within 3 s
            // that leaves its ruin.
            let ruins = [
                name_id("station"),
                name_id("altar"),
                name_id("station_heap"),
                name_id("altar_heap"),
            ];
            for _ in 0..90 {
                let bundle = TickBundle::new(world.tick);
                rt.tick_with(&mut world, 1, &bundle)?;
                let left = rt.rows(&world, "Wreck")?;
                if left.iter().any(|w| ruins.contains(&decode::<Wreck>(&w.1).model)) {
                    return Ok(());
                }
            }
            anyhow::bail!("no factory left a wreck");
        }
    }
    anyhow::bail!("no winner by tick {MATCH_CAP} at 1 worker")
}

/// The golden bot match's world parameter.
const MATCH_PARAM: u64 = EXTENT << 24 | MATCH_UNITS << 40;
/// Its units a side at the start. The bots leave most matches
/// undecided at [`MATCH_CAP`], whatever the size: this one ends.
const MATCH_UNITS: u64 = 11;

/// A factory makes its units inside it, and they walk out: each unit seen in a
/// factory came into the world there, is out within 10 s, and none comes in
/// again; nor does any other.
#[test]
fn a_factory_lets_its_units_out_and_none_in() -> Result<()> {
    let game = Game::new()?;
    let mut rt = game.runtime(match_config(), None)?;
    let mut world = rt.world_for(MATCH_PARAM, 4)?;
    let bots = SkirmishBot::pair(&rt)?;
    // Each unit's first tick, and the tick it was last in a factory.
    let (mut born, mut inside): (BTreeMap<u64, u64>, BTreeMap<u64, u64>) = Default::default();
    let mut out = BTreeSet::new();
    while world.tick < 3600 {
        let mut bundle = TickBundle::new(world.tick);
        for b in &bots {
            b.commands(&rt, &world, &mut bundle.commands)?;
        }
        rt.tick_with(&mut world, 4, &bundle)?;
        let of = |name: &str| -> Result<BTreeMap<u64, Vec<u8>>> { Ok(rt.rows(&world, name)?.into_iter().collect()) };
        let places: BTreeMap<u64, [f32; 2]> = of("Position")?.iter().map(|(e, b)| (*e, decode(b))).collect();
        let bodies = of("Body")?;
        let factories: Vec<[f32; 2]> = of("Factory")?.keys().map(|e| places[e]).collect();
        for e in of("NavAgent")?.keys() {
            let ([x, y], r) = (places[e], decode::<[f32; 3]>(&bodies[e])[2]);
            born.entry(*e).or_insert(world.tick);
            let deep = factories
                .iter()
                .map(|f| 20.0 + r - ae_math::sqrt((f[0] - x) * (f[0] - x) + (f[1] - y) * (f[1] - y)))
                .fold(f32::MIN, f32::max);
            if deep > 0.05 {
                ensure!(
                    !out.contains(e),
                    "{e:#x} back in a factory at tick {}, {deep} m",
                    world.tick
                );
                ensure!(
                    born[e] + 3 >= world.tick || inside.contains_key(e),
                    "{e:#x} walked into a factory"
                );
                inside.insert(*e, world.tick);
                ensure!(world.tick < born[e] + 300, "{e:#x} still in its factory after 10 s");
            } else if deep <= 0.0 && inside.contains_key(e) {
                out.insert(*e);
            }
        }
    }
    eprintln!("{} units made in a factory, {} out of it", inside.len(), out.len());
    ensure!(inside.len() >= 10, "{} made", inside.len());
    ensure!(out.len() + 2 >= inside.len(), "{} of {} out", out.len(), inside.len());
    Ok(())
}

/// Small row ranges, so the parallel systems (`face`, `scripts`) and every
/// serial one run over many ranges, and up to 4 workers share them.
fn match_config() -> RuntimeConfig {
    RuntimeConfig {
        max_workers: 4,
        range_rows: 16,
        parallel_min_rows: 1,
        ..RuntimeConfig::default()
    }
}

/// The match's winner and the tick it was decided at, 30 ticks later.
fn match_over(rt: &Runtime, world: &World) -> Result<Option<(u32, u64)>> {
    let m: [u32; 4] = decode(&rt.rows(world, "Match")?[0].1);
    Ok((m[0] != u32::MAX && world.tick > m[2] as u64 + 30).then_some((m[0], m[2] as u64)))
}

/// The match ended at the pinned golden. The digest's parts (name, hash,
/// rows or system index) are checked before the total, so a change that
/// adds a part can show every other part equal in one run.
fn at_the_golden(winner: u32, at: u64, d: u128, parts: &Parts) -> Result<()> {
    let unpinned = parts_differ(parts, GOLDEN_PARTS);
    ensure!(
        unpinned.is_empty(),
        "the golden bot match's digest parts differ (winner {winner:#x} at tick {at}, digest {d:032x}):\n{}\nall parts:\n{}",
        unpinned.join("\n"),
        parts_table(parts)
    );
    ensure!(
        (winner, at, d) == (1, 14771, 0x11e6_a225_8d59_0667_662d_62ac_13ad_ddf2),
        "the golden bot match: winner {winner:#x} at tick {at}, digest {d:032x}"
    );
    Ok(())
}

/// A world digest's parts: (name, hash, rows or a host system's index).
type Parts = Vec<(String, u128, u64)>;

/// The golden bot match's digest parts, in digest order.
const GOLDEN_PARTS: &[(&str, u128, u64)] = &[
    ("Stance", 0x92003523174d8e17a92094ed3a2af2c3, 91),
    ("Arms", 0xdc3ca79b1810276adf4cfc0699b87a0a, 91),
    ("Fx", 0xf4f065249a6b07b70711cad4e1fe1578, 12),
    ("BoneId", 0x2d185af86e89fe764b953f41cdc8cd55, 39),
    ("NavAgent", 0x04dd98a05222db80e1cf6b84899795d1, 81),
    ("Attacked", 0xb9a6394385916ebebe9b0a405fc73753, 93),
    ("Airframe", 0x3e9ed204a6a6957c9cb9e665a8645044, 10),
    ("NavMode", 0x06abf025eb44b2e22abad60e8d317dfd, 81),
    ("Team", 0x91fb4452775e390656051463c8b538af, 93),
    ("Helm", 0x00000000000000000000000000000000, 0),
    ("BoneAnim", 0xd66af9f6d1e1890ee63f459e00fcd902, 39),
    ("Orientation", 0x065c0bdc6e03f5578b33c56f24bb0286, 91),
    ("Aloft", 0xf4ecc070ac5371194f6f8e24d8af4fff, 10),
    ("Look", 0x2254be71c43c7008bc86262c210a68fd, 93),
    ("Sinking", 0x00000000000000000000000000000000, 0),
    ("Seek", 0x0fe4f98205d13a4d7884715cf94a6d6a, 91),
    ("Volume", 0xd4bac995ef6b8b2ae540b7ff7af4b929, 93),
    ("Weapons", 0x5f8ea9225a96407d9fe566b27a78be0c, 91),
    ("ShotLook", 0x5cf86e3532e50ecb813b16a0bf18b044, 15),
    ("Cover", 0x00000000000000000000000000000000, 0),
    ("Obstacle", 0x881e29ea24a10b40dee981f704530830, 35),
    ("Shot", 0x2dc145b5b58af9550aa231f048bebb02, 23),
    ("Felled", 0x00000000000000000000000000000000, 0),
    ("Upright", 0x60bc06f83d02e35ea3fde3bb51a51486, 81),
    ("FxSlots", 0x5eef7606325fa7b2ee70d67c3ce0c280, 133),
    ("Script", 0x5831abe41c97544bf66c3dd238bc8741, 135),
    ("Wreck", 0x3a726ca96272638b46bae555adc8121d, 42),
    ("Ground", 0x49bf8e2f3ea5f67ccd392d156bb31c9e, 135),
    ("Beam", 0x61236f889fae17dc4a0cd5eee5ccec8b, 1),
    ("Stand", 0x00000000000000000000000000000000, 0),
    ("Prop", 0x00000000000000000000000000000000, 0),
    ("Callins", 0xf87cd00df1995bfefa0f2032fc91ad67, 135),
    ("Death", 0x9ae8452b8ee3a0b9aea60e1fabfc727f, 93),
    ("Health", 0x2613139a27ec9ac4678998e0673c579e, 133),
    ("BeamLine", 0x1b67db44a400ed044cf22f1d7e9d61e1, 1),
    ("Position", 0xd233049ffb2c2b3ca0fb52c7f3bf3332, 135),
    ("Remains", 0x967bd0b839a802c983f51ea557641566, 93),
    ("Goal", 0x00000000000000000000000000000000, 0),
    ("Queue", 0x9e951707c8166313303eea734ba87751, 91),
    ("Factory", 0xd41d44121c4d193497516e6c9903665b, 2),
    ("Sensor", 0x79ad7d0ae99f70ee4ef4d46bf3b3c3aa, 93),
    ("Expires", 0xb41274a1c8ad7a251777950c8fd4251e, 3),
    ("Layers", 0x7bad92a523e2ad19f45890dba18385e5, 91),
    ("Def", 0x344762df1f5bcacafb63fe39664c7242, 93),
    ("Engage", 0xfce603618b3aa90dcdcdbee28037748f, 91),
    ("Pilot", 0x45306215cb0ac35d4c18832aade36948, 10),
    ("Dying", 0x370ad5291a50d117156fe6158bb8c091, 1),
    ("Loadout", 0xd5f3b0c023a4a8b21c48ae96fad4e352, 88),
    ("Blow", 0xa5125a37a40b38501e91ba75ba9a5cd6, 1),
    ("Armor", 0xbe88ce57dfb3c2b17aca5a63db55130e, 93),
    ("Dive", 0x00000000000000000000000000000000, 0),
    ("Body", 0x5008220d02c4854e8455d584ff3e6b1a, 93),
    ("ShotMotion", 0x812a3e6852e22f089e8c8b71a7b30e7c, 23),
    ("Visibility", 0xe4873cf4a66d33341036acdf0620ecf4, 1),
    ("Match", 0xaab359d8d651ee94eb377d7d2018c6b1, 1),
    ("Patrols", 0x0bb830376f7df78adc3d1d2e51a9dd26, 1),
    ("(hierarchy)", 0x5a33e5f5c002d05833fcea9165288247, 39),
    ("(events)", 0x46f77d61b5b5a4e83314da46b50922da, 1),
    ("(host catalog_spawn)", 0x7dcaa1d2d9eb11ab5c191fb1a46ebede, 5),
    ("(host ground)", 0xf0d862d9d7266bc7c0970e368e8028cb, 6),
    ("(host nav)", 0xe6fc0bb6be198194fd5946abc75eeabd, 8),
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

/// `spatial:rays` on a small world (`ae_sdk::spatial::rays`' op, asked
/// natively of the index `host(spatial)` built in the last tick):
/// * a unit turned by a move is hit where its box is: straight down onto
///   its box's far end along its long axis (placed with glam's rotation of
///   its `Orientation`), not just past it, nor as far out along its short
///   axis; a ray that skips the unit goes through to the ground;
/// * the rays filter units by their relation to the shooter (the ray's
///   allyteam): the unit (allyteam 0) is passed through by a ray of
///   allyteam 0 that collides with enemies only, to the same ground hit as
///   the skip's, and stops one that collides with allies too, or one of
///   allyteam 1;
/// * a level ray into the map's highest hill hits the ground (the
///   ground's own march on the version the world's store holds, bit for
///   bit), and in one batch with the others;
/// * a batch over the op's capacity, a NaN, an unknown flag trap.
#[test]
fn rays_hit_units_and_the_ground() -> Result<()> {
    use ae_sdk::spatial::{HIT_GROUND, HIT_NONE, HIT_UNIT, Ray, RayHit, collide};
    use ae_sdk::{Entity, abi::query};
    use glam::{Quat, Vec3};
    let _turn = turn();
    let game = Game::new()?;
    let out = Arc::new(GroundOut::default());
    let mut rt = game.runtime_with_ground(RuntimeConfig::default(), None, Some(out.clone()))?;
    // Its host systems' pool has 4 threads.
    let mut world = rt.world_for(EXTENT << 24 | UNITS << 40, 4)?;
    rt.tick(&mut world, 1)?;
    let stream = rt.schema.components.iter().find(|c| c.name == "Order").unwrap().id;
    let row = |rt: &Runtime, w: &World, name: &str, e: u64| -> Result<Vec<u8>> {
        rt.rows(w, name)?
            .into_iter()
            .find(|r| r.0 == e)
            .map(|r| r.1)
            .ok_or_else(|| anyhow::anyhow!("no {name} on {e:#x}"))
    };
    // Allyteam 0's unit whose box (a model's) is longest one way across:
    // moved off the diagonal so it turns.
    let mut boxes = Vec::new();
    for (e, b) in rt.rows(&world, "Volume")? {
        let v: ae_sdk::spatial::Volume = decode(&b);
        let team: u32 = decode(&row(&rt, &world, "Team", e)?);
        let (long, short) = (v.half[0].max(v.half[2]), v.half[0].min(v.half[2]));
        if v.shape == ae_sdk::spatial::VOLUME_BOX && team == 0 && short > 0.0 {
            boxes.push((long / short, e));
        }
    }
    boxes.sort_by(|a, b| a.0.total_cmp(&b.0));
    let &(_, unit) = boxes.last().expect("a unit with a box");
    let p: [f32; 2] = decode(&row(&rt, &world, "Position", unit)?);
    let mut bundle = TickBundle::new(world.tick);
    bundle.commands = vec![ae_bot::unit_command(
        0,
        stream,
        unit,
        ae_bot::MOVE,
        false,
        p[0] + 30.0,
        p[1] + 20.0,
    )];
    rt.tick_with(&mut world, 1, &bundle)?;
    // Until it stands still: the index's orientation (the last tick's) is
    // then the rows' (to the last bit or so: `face` renormalises it).
    let mut last = [0.0f32; 6];
    for k in 0.. {
        rt.tick(&mut world, 1)?;
        let o: [f32; 4] = decode(&row(&rt, &world, "Orientation", unit)?);
        let q: [f32; 2] = decode(&row(&rt, &world, "Position", unit)?);
        let now = [o[0], o[1], o[2], o[3], q[0], q[1]];
        if k > 30 && now.iter().zip(&last).all(|(a, b)| (a - b).abs() < 1e-5) {
            break;
        }
        ensure!(k < 600, "the unit never stood still: {now:?}");
        last = now;
    }
    let p: [f32; 2] = decode(&row(&rt, &world, "Position", unit)?);
    let ground_y: f32 = decode(&row(&rt, &world, "Ground", unit)?);
    let rot = Quat::from_array(decode::<[f32; 4]>(&row(&rt, &world, "Orientation", unit)?)).normalize();
    let v: ae_sdk::spatial::Volume = decode(&row(&rt, &world, "Volume", unit)?);
    let (forward, _, _) = rot.to_euler(glam::EulerRot::YXZ);
    ensure!(forward.abs() > 0.2, "the unit turned: {rot:?}");
    let base = Vec3::new(p[0], ground_y, p[1]);
    let local = |x: f32, z: f32| base + rot * (Vec3::from(v.centre) + Vec3::new(x, 0.0, z));
    let (hx, hz) = (v.half[0], v.half[2]);
    ensure!(
        hx.max(hz) > 2.0 * hx.min(hz),
        "the box is much longer one way than the other: {v:?}"
    );
    let top = base.y + v.centre[1] + v.half[0].max(v.half[1]).max(v.half[2]) * 2.0 + 5.0;
    // Rays of allyteam 0, the unit's, unless `ally` says otherwise.
    let down_of = |at: Vec3, skip: u64, flags: u32, ally: u32| Ray {
        from: [at.x, top, at.z],
        to: [at.x, base.y - 5.0, at.z],
        skip: Entity(skip),
        flags,
        ally,
    };
    let down = |at: Vec3, skip: u64, flags: u32| down_of(at, skip, flags, 0);
    let units = collide::ENEMY | collide::ALLY;
    let all = units | collide::GROUND | collide::WATER;
    let enemies = collide::ENEMY | collide::GROUND | collide::WATER;
    // The map's highest point, and a level ray into it from 100 m west.
    let version = out
        .take()
        .map(|(v, _)| v)
        .unwrap_or_else(|| Arc::clone(&game.nav.start_terrain().ground));
    let cell = 8.0;
    let (mut hill, mut height) = ((0.0, 0.0), f32::MIN);
    for y in 0..version.cells_y {
        for x in 0..version.cells_x {
            let (wx, wy) = ((x as f32 + 0.5) * cell, (y as f32 + 0.5) * cell);
            let h = ae_ground::sample::height(&version, cell, wx, wy);
            if h > height && wx > 120.0 {
                (hill, height) = ((wx, wy), h);
            }
        }
    }
    let low = ae_ground::sample::height(&version, cell, hill.0 - 100.0, hill.1);
    ensure!(height > low + 2.0, "a hill: {height} m over {low} m 100 m west");
    let level = Ray {
        from: [hill.0 - 100.0, height - 1.0, hill.1],
        to: [hill.0 + 20.0, height - 1.0, hill.1],
        skip: Entity(0),
        flags: collide::GROUND | collide::WATER,
        ally: 0,
    };
    // Along its long axis (forward or right) 0.9 of the way out, 1.1, and
    // 0.9 as far along the short one.
    let (end, past, side) = match hx >= hz {
        true => (local(hx * 0.9, 0.0), local(hx * 1.1, 0.0), local(0.0, hx * 0.9)),
        false => (local(0.0, hz * 0.9), local(0.0, hz * 1.1), local(hz * 0.9, 0.0)),
    };
    let rays = [
        down(end, 0, all),
        down(past, 0, units),
        down(side, 0, units),
        down(end, unit, all),
        level,
        // The unit is an ally: passed through, then stopping the ray.
        down(end, 0, enemies),
        down(end, 0, enemies | collide::ALLY),
        // An enemy to allyteam 1.
        down_of(end, 0, enemies, 1),
        // OWN matches nothing: the shooter is never hit.
        down(end, unit, collide::OWN | collide::GROUND),
    ];
    let index = world.spatial().expect("host(spatial) built an index");
    let op = name_id(query::SPATIAL_RAYS);
    let answers = index.answers.as_ref().expect("ray answers");
    ensure!(index.ops.contains(&op));
    let bytes = |rays: &[Ray]| -> Vec<u8> { rays.iter().flat_map(|r| ae_sim::host::bytes_of(r).to_vec()).collect() };
    let mut raw = vec![0u8; rays.len() * query::HIT_BYTES];
    let n = answers.answer(op, &bytes(&rays), &mut raw)?;
    ensure!(n == raw.len());
    let hits: Vec<RayHit> = raw.chunks(query::HIT_BYTES).map(decode).collect();
    println!("rays: {hits:?}");
    ensure!(
        hits[0].kind == HIT_UNIT && hits[0].entity == Entity(unit),
        "down onto the box's far end: {:?}",
        hits[0]
    );
    ensure!(
        hits[1].entity != Entity(unit) && hits[2].entity != Entity(unit),
        "past the end, and beside the middle as far out, miss it: {:?} {:?}",
        hits[1],
        hits[2]
    );
    ensure!(
        hits[3].kind == HIT_GROUND && hits[3].toi > hits[0].toi,
        "skipping the unit, the ground under it: {:?}",
        hits[3]
    );
    let march = ae_ground::ray::march(&version, cell, level.from, level.to, true, true).expect("the hill");
    ensure!(
        hits[4].kind == HIT_GROUND && hits[4].toi == march.toi && hits[4].point == march.point && hits[4].toi < 1.0,
        "the level ray hits the hill: {:?} vs {march:?}",
        hits[4]
    );
    ensure!(hits[4].point[0] > hill.0 - 100.0 && hits[4].point[0] <= hill.0 + 1e-3);
    ensure!(
        hits[5] == hits[3],
        "an ally a ray does not collide with is passed through to the ground: {:?} vs {:?}",
        hits[5],
        hits[3]
    );
    ensure!(
        hits[6] == hits[0] && hits[7] == hits[0],
        "an ally stops a ray that collides with allies, an enemy one of enemies: {:?} {:?} vs {:?}",
        hits[6],
        hits[7],
        hits[0]
    );
    ensure!(hits[8] == hits[3], "OWN never hits the shooter: {:?}", hits[8]);
    // Only the unit's own unit is hit by the vertical ray; the hit is on its
    // box's top or above it.
    ensure!(hits[0].point[1] <= top && hits[0].point[1] > base.y);
    ensure!(hits.iter().all(|h| h.kind != HIT_NONE || h.toi == 0.0));
    // A full call goes to the pool (4 threads): each
    // ray is answered as it is in a call of few.
    let full: Vec<Ray> = rays.iter().copied().cycle().take(query::MAX_RAYS).collect();
    let mut pooled = vec![0u8; full.len() * query::HIT_BYTES];
    ensure!(answers.answer(op, &bytes(&full), &mut pooled)? == pooled.len());
    ensure!(
        pooled.chunks(raw.len()).all(|part| part == &raw[..part.len()]),
        "a full call's answers are not those of its rays alone"
    );
    let mut bad = full.clone();
    bad[query::MAX_RAYS - 1].to[0] = f32::INFINITY;
    ensure!(answers.answer(op, &bytes(&bad), &mut pooled).is_err());
    // Over capacity, a NaN, an unknown flag: errors (the module traps).
    let many = vec![rays[0]; query::MAX_RAYS + 1];
    let mut big = vec![0u8; many.len() * query::HIT_BYTES];
    ensure!(answers.answer(op, &bytes(&many), &mut big).is_err());
    let mut nan = rays[0];
    nan.to[1] = f32::NAN;
    ensure!(answers.answer(op, &bytes(&[nan]), &mut raw).is_err());
    let mut odd = rays[0];
    odd.flags = collide::ALL + 1;
    ensure!(answers.answer(op, &bytes(&[odd]), &mut raw).is_err());
    Ok(())
}

/// A unit of a [`fight`]: the one of allyteam `team` with `weapon` in its
/// first slot that no fighter before it is, its place (metres east and
/// south of the spot's middle) and its stance once the fight starts.
#[derive(Clone, Copy)]
struct Fighter {
    weapon: &'static str,
    team: u32,
    at: (f32, f32),
    fire: u32,
    flags: u32,
}

impl Fighter {
    /// At will.
    fn new(weapon: &'static str, team: u32, at: (f32, f32)) -> Self {
        Fighter {
            weapon,
            team,
            at,
            fire: Stance::AT_WILL,
            flags: 0,
        }
    }

    /// Holds its fire.
    fn passive(self) -> Self {
        Fighter {
            fire: Stance::HOLD,
            ..self
        }
    }

    /// Holds its position.
    fn rooted(self) -> Self {
        Fighter {
            flags: Stance::HOLD_POSITION,
            ..self
        }
    }
}

/// Where a [`fight`] takes place.
enum Spot {
    /// The most level open spot of the dry map, away from the bases, with a
    /// hill in its middle: its height and how far its foot reaches, metres
    /// (0: none).
    Level(f32, f32),
    /// The same, with a wall 16 m north of the middle and round all the
    /// ground beyond it: open, but no unit gets there.
    Shut(f32, f32),
    /// The same on the map with water, a metre above it, with a lake this
    /// deep from 20 m south of the middle on, decimetres.
    Lake(f32, f32, i16),
    /// The map with water: fighter 0 on a dry bank, fighter 1 in water dug
    /// to this depth, decimetres, 60 to 110 m away (their places are found,
    /// not given).
    Bank(i16),
}

/// What a [`fight_with`]'s script tells a fighter (by its index): places are
/// metres east and south of the spot's middle.
enum Order {
    Move(usize, (f32, f32)),
    /// A fight to the place.
    Attack(usize, (f32, f32)),
    /// Attack that fighter, after what it was told before (`true`).
    Target(usize, usize, bool),
    /// Its stance's `fire` and `flags`.
    Stance(usize, u32, u32),
    /// Any order (`ae_bot::Spec`, its place from the middle) for these
    /// fighters, its `target` a fighter's index, with a drawn line.
    Give(Vec<usize>, ae_bot::Spec, Vec<(f32, f32)>),
}

/// A fighter as a tick left it: its slots, place, health (0: gone) and what
/// its search for a place to shoot from is at (`Seek::state`, and the place).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Frame {
    arms: Arms,
    at: [f32; 2],
    health: u32,
    seek: u32,
    place: [f32; 2],
    /// Its script holds the bone it aims with (a gun arm: it is up).
    up: bool,
    /// Its queue: length, state, the head's kind and point.
    queue: (u32, u32, u32, [f32; 2]),
}

/// What a [`fight`] showed: every fighter as it started, and after each
/// tick.
struct Fight {
    /// The spot's middle.
    middle: [f32; 2],
    /// The fighters' entities.
    who: Vec<u64>,
    start: Vec<Frame>,
    ticks: Vec<Vec<Frame>>,
    /// The shots in the air after each tick: the entity and the place.
    aloft: Vec<BTreeMap<u64, [f32; 3]>>,
    /// What went off in the air in each tick (`FX_AIR`): where, its height
    /// over the ground.
    air: Vec<Vec<[f32; 3]>>,
    /// The beams that are on after each tick: from where to where.
    beams: Vec<BTreeMap<u64, [[f32; 3]; 2]>>,
    /// Which fighters there still are after each tick, dying ones too, and
    /// the wrecks with their places.
    there: Vec<Vec<bool>>,
    wrecks: Vec<BTreeMap<u64, (Wreck, [f32; 2])>>,
    /// The most the ground sank near the spot's middle, metres.
    dug: f32,
    /// The health of each [`Game::rocks`] after each tick (0: gone).
    rocks: Vec<Vec<u32>>,
    /// How far the ground sank at the corners of the cell each is in, at the
    /// least and at the most, metres.
    sank: Vec<[f32; 2]>,
    /// The height of each one's foot at the end (none once it is gone), as the
    /// game has it and over the ground there, and how far off its cover's is
    /// (0 for one that is none).
    feet: Vec<Option<[f32; 3]>>,
}

/// The game's `Wreck`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
struct Wreck {
    model: u64,
    tick: u64,
    ends: u64,
    sinks: u64,
    breaks: u64,
    radius: f32,
    sin: f32,
    cos: f32,
    lean: f32,
}

impl Fight {
    /// The first tick fighter `who` is as `f` says.
    fn when(&self, who: usize, f: impl Fn(&Frame) -> bool) -> Option<usize> {
        self.ticks.iter().position(|t| f(&t[who]))
    }

    fn last(&self, who: usize) -> &Frame {
        &self.ticks.last().unwrap()[who]
    }

    /// Every change of what fighter `who`'s search is at: the tick, the
    /// state and, on its way, the place (metres east and south of the
    /// middle).
    fn seeks(&self, who: usize) -> Vec<(usize, u32, Option<[f32; 2]>)> {
        let (mut was, mut out) = ((self.start[who].seek, self.start[who].place), Vec::new());
        for (k, t) in self.ticks.iter().enumerate() {
            let now = (t[who].seek, t[who].place);
            if now != was {
                let m = self.middle;
                let place = (now.0 == 1 || now.0 == 2).then(|| [now.1[0] - m[0], now.1[1] - m[1]]);
                out.push((k, now.0, place));
                was = now;
            }
        }
        out
    }

    /// How far fighter `who` was from its starting place in `tick`.
    fn strayed(&self, who: usize, tick: usize) -> f32 {
        apart(self.start[who].at, self.ticks[tick][who].at)
    }

    /// Every shot of fighter `who`'s slot 0: the tick, what it hit.
    fn shots(&self, who: usize) -> Vec<(usize, u32)> {
        self.shots_of(who, 0)
    }

    /// [`Fight::shots`], of slot `s`.
    fn shots_of(&self, who: usize, s: usize) -> Vec<(usize, u32)> {
        let mut was = self.start[who].arms.shots[s];
        let mut out = Vec::new();
        for (k, t) in self.ticks.iter().enumerate() {
            if t[who].health > 0 && t[who].arms.shots[s] != was {
                was = t[who].arms.shots[s];
                out.push((k, t[who].arms.outcome[s]));
            }
        }
        out
    }

    /// Every loss of health of fighter `who`: the tick and how much.
    fn hurts(&self, who: usize) -> Vec<(usize, u32)> {
        let health = |k: usize| self.ticks[k][who].health;
        (1..self.ticks.len())
            .filter(|&k| health(k) < health(k - 1))
            .map(|k| (k, health(k - 1) - health(k)))
            .collect()
    }

    /// The first and the last place of every shot that ended.
    fn flights(&self) -> Vec<([f32; 3], [f32; 3])> {
        let mut seen: BTreeMap<u64, ([f32; 3], [f32; 3])> = BTreeMap::new();
        let mut out = Vec::new();
        for now in &self.aloft {
            seen.retain(|e, f| {
                now.contains_key(e) || {
                    out.push(*f);
                    false
                }
            });
            for (&e, &at) in now {
                seen.entry(e).or_insert((at, at)).1 = at;
            }
        }
        out
    }
}

fn apart(a: [f32; 2], b: [f32; 2]) -> f32 {
    let (x, y) = (a[0] - b[0], a[1] - b[1]);
    ae_sdk::math::sqrt(x * x + y * y)
}

/// Start points for a [`fight`] at cell `at`: each allyteam's own base, or
/// where that is further off, open dry ground about 600 m along the way to
/// it. The fighters walk from there, up to 1.7 km from the map's own: most of
/// a fight's ticks. They come from the same side, so they face the same way as
/// it begins. Nearer, those that stay at the bases would have fighters in range.
fn bases_near(g: &GroundVersion, at: (i32, i32)) -> Result<Vec<[f32; 2]>> {
    const CELL: f32 = 8.0;
    /// How near a base may be, cells.
    const NEAR: f32 = 75.0;
    /// Room for a factory and its units ([`UNITS`] a side), cells.
    const ROOM: i32 = 9;
    let open = |x: i32, y: i32| {
        (-ROOM..=ROOM).all(|j| (-ROOM..=ROOM).all(|i| !g.blocked(x + i, y + j) && g.depth(x + i, y + j) == 0))
    };
    [0.15, 0.85]
        .into_iter()
        .map(|own| {
            // The game's own bases without start points (its `bases`).
            let own = own * EXTENT as f32;
            let from = [(at.0 as f32 + 0.5) * CELL, (at.1 as f32 + 0.5) * CELL];
            let far = apart(from, [own, own]) / CELL;
            if far <= NEAR {
                return Ok([own, own]);
            }
            let to = from.map(|c| (c + (own - c) * NEAR / far) / CELL);
            (ROOM..g.cells_y - ROOM)
                .flat_map(|y| (ROOM..g.cells_x - ROOM).map(move |x| (x, y)))
                .map(|(x, y)| (apart(to, [x as f32 + 0.5, y as f32 + 0.5]), x, y))
                .filter(|&(off, x, y)| off < 40.0 && open(x, y))
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .map(|(_, x, y)| [(x as f32 + 0.5) * CELL, (y as f32 + 0.5) * CELL])
                .ok_or_else(|| anyhow::anyhow!("no room for a base by {at:?}"))
        })
        .collect()
}

/// `fighters` at their places on `spot` for `ticks` ticks (the bot match's
/// armies rarely meet across a hill), from their starting units, the rest
/// of which stay at the bases: all walk there holding their fire, then take
/// their stances, and fighter 0 attack-moves to fighter 1's place with
/// `attack`.
fn fight(game: Game, spot: Spot, fighters: &[Fighter], attack: bool, ticks: usize) -> Result<Fight> {
    fight_with(game, spot, fighters, attack, ticks, &mut |_| Vec::new())
}

/// The factories of `catalog` build no aircraft: idle ones look for a fight
/// farther from their base than a [`fight`]'s spot is.
fn grounded(catalog: &mut Arc<Catalog>) {
    // The places of `builds_5`, `builds_10` and `builds_11`.
    const AIRCRAFT: [usize; 3] = [4 * 8, 9 * 8, 10 * 8];
    let defs = Arc::make_mut(catalog).defs.values_mut();
    for c in defs.flat_map(|d| &mut d.components).filter(|c| c.name == "Factory") {
        AIRCRAFT.iter().for_each(|&at| c.bytes[at..at + 8].fill(0));
    }
}

/// [`fight`], with what `script` orders before each tick of it.
fn fight_with(
    mut game: Game,
    spot: Spot,
    fighters: &[Fighter],
    attack: bool,
    ticks: usize,
    script: &mut dyn FnMut(&Fight) -> Vec<Order>,
) -> Result<Fight> {
    const CELL: f32 = 8.0;
    let _turn = turn();
    grounded(&mut game.catalog);
    let cells = (EXTENT / 8) as i32;
    let workers = game.workers;
    let centre = |c: (i32, i32)| ((c.0 as f32 + 0.5) * CELL, (c.1 as f32 + 0.5) * CELL);
    let mut places: Vec<(f32, f32)> = Vec::new();
    let middle = match spot {
        Spot::Level(high, foot) | Spot::Shut(high, foot) | Spot::Lake(high, foot, _) => {
            let wet = matches!(spot, Spot::Lake(..));
            let map = if wet { Map::WaterCrossing } else { Map::LandCrossing };
            let plain = NavPlugin::new(map, cells);
            let start = plain.start_terrain();
            let height = |x: i32, y: i32| start.ground.surface(x, y) as i32;
            let half = 20;
            let (mut best, mut at) = (i32::MAX, (0, 0));
            for y in (half..start.ground.cells_y - half).step_by(4) {
                for x in (half..start.ground.cells_x - half).step_by(4) {
                    // The bases are in the x = y corners.
                    if (x - y).abs() < 70 {
                        continue;
                    }
                    let around = || (-half..=half).flat_map(|j| (-half..=half).map(move |i| (x + i, y + j)));
                    if around().any(|(x, y)| start.ground.blocked(x, y) || start.ground.depth(x, y) > 0) {
                        continue;
                    }
                    let lo = around().map(|(x, y)| height(x, y)).min().unwrap();
                    let hi = around().map(|(x, y)| height(x, y)).max().unwrap();
                    // By a lake the lowest over the water, else the most level.
                    let rough = if wet {
                        hi - start.ground.water_level as i32
                    } else {
                        hi - lo
                    };
                    if rough < best {
                        (best, at) = (rough, (x, y));
                    }
                }
            }
            ensure!(best < i32::MAX, "a level open spot");
            let mut patch = ae_nav::terrain::TerrainPatch::new();
            println!("the spot: {at:?}, {best} dm rough");
            let level = start.ground.water_level;
            let wide = if wet { 2 * half } else { half };
            for (i, j) in (-wide..=wide).flat_map(|j| (-wide..=wide).map(move |i| (i, j))) {
                let (x, y) = (at.0 + i, at.1 + j);
                if !(0..start.ground.cells_x).contains(&x) || !(0..start.ground.cells_y).contains(&y) {
                    continue;
                }
                let d = ae_sdk::math::sqrt((i * i + j * j) as f32) * CELL;
                let up = match d < foot {
                    true => (high * 5.0 * (1.0 + ae_sdk::math::cos(std::f32::consts::PI * d / foot))) as i32,
                    false => 0,
                };
                // How far off the spot, cells: there the land rises to what
                // it was.
                let off = i.abs().max(j.abs()) - half + 2;
                let (blocked, height) = match spot {
                    Spot::Lake(.., deep) if off <= 0 && j >= 3 => {
                        // Down to its bed in steps an amphibian can take.
                        (None, Some(level as i32 - (deep as i32).min(70 * (j - 2))))
                    }
                    Spot::Lake(..) => {
                        let low = level as i32 + 10;
                        (None, Some(up + height(x, y).clamp(low, low + 50 * off.max(0))))
                    }
                    Spot::Shut(..) if j == -2 || j < -2 && i.abs().max(-j) == half => {
                        (Some(true), Some(height(x, y) + up))
                    }
                    _ if d < foot => (None, Some(height(x, y) + up)),
                    _ => (None, None),
                };
                patch.push(ae_nav::terrain::CellEdit {
                    x,
                    y,
                    blocked,
                    height: height.map(|h| h as i16),
                    lower: None,
                    // Ordinary ground: units walk at their top speed.
                    cost: (!start.ground.blocked(x, y)).then_some(10),
                    material: None,
                });
            }
            patch.finish();
            let mut terrain = start.with_patch(patch).0;
            let c = centre(at);
            // Hard ground under the cliff pieces, as on the game's map.
            let hard = |x: i32, y: i32| {
                let (x, y) = centre((x, y));
                let mut cliffs = game.rocks.iter().filter(|r| r.0 == "cliff");
                match cliffs.any(|r| (x - c.0 - r.1.0).abs().max((y - c.1 - r.1.1).abs()) < r.3 + 2.0 * CELL) {
                    true => 50,
                    false => 1,
                }
            };
            terrain.ground = Arc::new((*terrain.ground).clone().with_hardness(hard));
            game.nav = NavPlugin {
                starts: match game.own_bases {
                    true => Vec::new(),
                    false => bases_near(&terrain.ground, at)?,
                },
                terrain: Some(Arc::new(terrain)),
                ..NavPlugin::new(map, cells)
            };
            if !game.rocks.is_empty() {
                let mut props = ae_map::props::Props {
                    version: ae_map::props::VERSION,
                    kinds: Vec::new(),
                    props: Vec::new(),
                };
                for &Rock(kind, (x, y), turn, radius) in &game.rocks {
                    let of = props.kinds.len() as u32;
                    props.kinds.push(kind.into());
                    props
                        .props
                        .push(ae_map::props::Prop(of, c.0 + x, c.1 + y, turn, radius, 0.0, 0.0));
                }
                game.nav.props = Some(Arc::new(props));
            }
            places.extend(fighters.iter().map(|f| (c.0 + f.at.0, c.1 + f.at.1)));
            // Who stays at a base (within 43 m of it) shoots 240 m at most.
            for (base, p) in game.nav.starts.iter().flat_map(|b| places.iter().map(move |p| (b, p))) {
                let off = apart(*base, [p.0, p.1]);
                ensure!(off > 300.0, "a base {off} m from a fighter's place {p:?}");
            }
            at
        }
        Spot::Bank(deep) => {
            let water = NavPlugin::new(Map::WaterCrossing, cells);
            let start = water.start_terrain();
            let g = &start.ground;
            let all = |r: i32, x: i32, y: i32, f: &dyn Fn(i32, i32) -> bool| {
                (-r..=r).all(|j| (-r..=r).all(|i| f(x + i, y + j)))
            };
            let cells_of = || (3..g.cells_y - 3).flat_map(|y| (3..g.cells_x - 3).map(move |x| (x, y)));
            let dry: Vec<(i32, i32)> = cells_of()
                .filter(|&(x, y)| all(2, x, y, &|x, y| g.depth(x, y) == 0 && !g.blocked(x, y)))
                .collect();
            let pair = cells_of()
                .filter(|&(x, y)| all(3, x, y, &|x, y| g.depth(x, y) > 30 && !g.blocked(x, y)))
                .find_map(|w| {
                    dry.iter()
                        .find(|d| {
                            let m = apart([d.0 as f32, d.1 as f32], [w.0 as f32, w.1 as f32]) * CELL;
                            (60.0..110.0).contains(&m)
                        })
                        .map(|&d| (d, w))
                });
            let Some((d, w)) = pair else {
                anyhow::bail!("no bank by open water");
            };
            let mut patch = ae_nav::terrain::TerrainPatch::new();
            for (i, j) in (-3..=3).flat_map(|j| (-3..=3).map(move |i| (i, j))) {
                patch.push(ae_nav::terrain::CellEdit {
                    x: w.0 + i,
                    y: w.1 + j,
                    blocked: None,
                    height: Some(g.water_level - deep),
                    lower: None,
                    cost: None,
                    material: None,
                });
            }
            patch.finish();
            let terrain = start.with_patch(patch).0;
            game.nav = NavPlugin {
                terrain: Some(Arc::new(terrain)),
                ..water.clone()
            };
            places.extend([centre(d), centre(w)]);
            w
        }
    };
    let out = Arc::new(GroundOut::default());
    // On several workers, ranges of two rows: the few units here share them.
    let cfg = match workers {
        1 => RuntimeConfig::default(),
        _ => RuntimeConfig {
            max_workers: workers,
            range_rows: 2,
            parallel_min_rows: 1,
            ..RuntimeConfig::default()
        },
    };
    let fx = FxTap::new(&game.vfs)?;
    let mut rt = game.runtime_with_ground(cfg, Some(&fx), Some(out.clone()))?;
    let mut world = rt.world_for(EXTENT << 24 | UNITS << 40, workers)?;
    for _ in 0..5 {
        rt.tick(&mut world, workers)?;
    }
    let stream = rt.schema.components.iter().find(|c| c.name == "Order").unwrap().id;
    let row = |rt: &Runtime, w: &World, name: &str, e: u64| -> Result<Option<Vec<u8>>> {
        Ok(rt.rows(w, name)?.into_iter().find(|r| r.0 == e).map(|r| r.1))
    };
    // The fighters among the starting units.
    let mut who: Vec<u64> = Vec::new();
    for f in fighters {
        let mut found = None;
        for (e, bytes) in rt.rows(&world, "Arms")? {
            let arms: Arms = decode(&bytes);
            let team: u32 = decode(&row(&rt, &world, "Team", e)?.unwrap());
            if found.is_none() && arms.weapon[0] == name_id(f.weapon) && team == f.team && !who.contains(&e) {
                found = Some(e);
            }
        }
        who.push(found.ok_or_else(|| anyhow::anyhow!("no `{}` of allyteam {} left", f.weapon, f.team))?);
    }
    let frames = |rt: &Runtime, w: &World, last: Option<&Vec<Frame>>| -> Result<Vec<Frame>> {
        let mut now = Vec::new();
        let custom = custom_bones(rt, w)?;
        for (k, &e) in who.iter().enumerate() {
            now.push(match (row(rt, w, "Position", e)?, last) {
                (Some(at), _) => {
                    let seek = row(rt, w, "Seek", e)?.unwrap();
                    let health: u32 = decode(&row(rt, w, "Health", e)?.unwrap());
                    // Queue: kind[32], x[32], y[32], units[32], len, state.
                    let q = row(rt, w, "Queue", e)?.unwrap();
                    let queue = (
                        decode(&q[640..]),
                        decode(&q[644..]),
                        decode::<u32>(&q) & 0xFF,
                        [decode(&q[128..]), decode(&q[256..])],
                    );
                    Frame {
                        queue,
                        arms: decode(&row(rt, w, "Arms", e)?.unwrap()),
                        at: decode(&at),
                        health,
                        seek: decode(&seek[16..]),
                        place: decode(&seek),
                        up: {
                            let model = decode::<Layers>(&row(rt, w, "Layers", e)?.unwrap()).model;
                            let bone = game.rig(model).muzzle as u16;
                            custom
                                .get(&e)
                                .and_then(|c| c.get(&bone))
                                .is_some_and(|b| !b.is_released())
                        },
                    }
                }
                // Gone since.
                (None, Some(last)) => Frame { health: 0, ..last[k] },
                (None, None) => anyhow::bail!("fighter {k} is gone before the fight"),
            });
        }
        Ok(now)
    };
    let mut bundle = TickBundle::new(world.tick);
    for ((f, &e), p) in fighters.iter().zip(&who).zip(&places) {
        bundle
            .commands
            .push(ae_bot::stance_command(f.team, stream, e, Stance::HOLD, 0));
        bundle
            .commands
            .push(ae_bot::unit_command(f.team, stream, e, ae_bot::MOVE, false, p.0, p.1));
    }
    rt.tick_with(&mut world, workers, &bundle)?;
    for k in 0.. {
        rt.tick(&mut world, workers)?;
        let at: BTreeMap<u64, Vec<u8>> = rt.rows(&world, "Position")?.into_iter().collect();
        let there = who.iter().zip(&places).all(|(e, p)| {
            let at = at.get(e).expect("a fighter is gone before the fight");
            apart(decode(at), [p.0, p.1]) < 8.0
        });
        let mut idle = true;
        for &e in &who {
            idle &= decode::<u32>(&row(&rt, &world, "Queue", e)?.unwrap()[640..]) == 0;
        }
        if there && idle {
            break;
        }
        ensure!(
            k < 12_000,
            "they never arrived at {places:?}: {:?}",
            frames(&rt, &world, None)?.iter().map(|f| f.at).collect::<Vec<_>>()
        );
    }
    let mut seen = Fight {
        middle: centre(middle).into(),
        who: who.clone(),
        start: frames(&rt, &world, None)?,
        ticks: Vec::new(),
        aloft: Vec::new(),
        air: Vec::new(),
        beams: Vec::new(),
        there: Vec::new(),
        wrecks: Vec::new(),
        dug: 0.0,
        rocks: Vec::new(),
        sank: Vec::new(),
        feet: Vec::new(),
    };
    let mut bundle = TickBundle::new(world.tick);
    for (f, &e) in fighters.iter().zip(&who) {
        bundle
            .commands
            .push(ae_bot::stance_command(f.team, stream, e, f.fire, f.flags));
    }
    if attack {
        let (f, p) = (&fighters[0], places[1]);
        bundle.commands.push(ae_bot::unit_command(
            f.team,
            stream,
            who[0],
            ae_bot::FIGHT,
            false,
            p.0,
            p.1,
        ));
    }
    rt.tick_with(&mut world, workers, &bundle)?;
    while seen.ticks.len() < ticks {
        let mut bundle = TickBundle::new(world.tick);
        for (seq, order) in script(&seen).into_iter().enumerate() {
            let m = seen.middle;
            if let Order::Give(ks, mut spec, line) = order {
                let team = fighters[ks[0]].team;
                let units: Vec<u64> = ks.iter().map(|&k| who[k]).collect();
                (spec.x, spec.y) = (m[0] + spec.x, m[1] + spec.y);
                if spec.kind == ae_bot::ATTACK || spec.kind == ae_bot::GUARD {
                    spec.target = who[spec.target as usize];
                }
                let line: Vec<[f32; 2]> = line.iter().map(|&(x, y)| [m[0] + x, m[1] + y]).collect();
                bundle
                    .commands
                    .extend(ae_bot::order(team, seq as u32, spec, &units, &line));
                continue;
            }
            bundle.commands.push(match order {
                Order::Move(k, (x, y)) | Order::Attack(k, (x, y)) => {
                    let kind = match order {
                        Order::Move(..) => ae_bot::MOVE,
                        _ => ae_bot::FIGHT,
                    };
                    ae_bot::unit_command(fighters[k].team, stream, who[k], kind, false, m[0] + x, m[1] + y)
                }
                Order::Target(k, at, append) => {
                    ae_bot::attack_command(fighters[k].team, stream, who[k], who[at], append)
                }
                Order::Stance(k, fire, flags) => ae_bot::stance_command(fighters[k].team, stream, who[k], fire, flags),
                Order::Give(..) => unreachable!("given above"),
            });
        }
        rt.tick_with(&mut world, workers, &bundle)?;
        let now = frames(&rt, &world, Some(seen.ticks.last().unwrap_or(&seen.start)))?;
        seen.ticks.push(now);
        let aloft = rt.rows(&world, "ShotMotion")?.into_iter();
        seen.aloft.push(aloft.map(|(e, b)| (e, decode(&b))).collect());
        seen.air.push(fx.take_air());
        let beams = rt.rows(&world, "BeamLine")?.into_iter();
        seen.beams.push(beams.map(|(e, b)| (e, decode(&b))).collect());
        let wrecks: BTreeMap<u64, Wreck> = (rt.rows(&world, "Wreck")?.into_iter())
            .map(|(e, b)| (e, decode(&b)))
            .collect();
        let places: BTreeMap<u64, [f32; 2]> = (rt.rows(&world, "Position")?.into_iter())
            .map(|(e, b)| (e, decode(&b)))
            .collect();
        seen.there.push(who.iter().map(|e| places.contains_key(e)).collect());
        seen.wrecks
            .push(wrecks.into_iter().map(|(e, w)| (e, (w, places[&e]))).collect());
        let mut health = vec![0; game.rocks.len()];
        if !health.is_empty() {
            let of: BTreeMap<u64, Vec<u8>> = rt.rows(&world, "Health")?.into_iter().collect();
            for (e, prop) in rt.rows(&world, "Prop")? {
                health[decode::<u32>(&prop) as usize] = of.get(&e).map_or(0, |h| decode(h));
            }
        }
        seen.rocks.push(health);
    }
    let start = &game.nav.start_terrain().ground;
    if let Some((now, _)) = out.take() {
        let c = centre(middle);
        seen.sank.extend(game.rocks.iter().map(|&Rock(_, (x, y), ..)| {
            let (x, y) = (((c.0 + x) / CELL) as i32, ((c.1 + y) / CELL) as i32);
            let sank =
                [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(i, j)| start.corner(x + i, y + j) - now.corner(x + i, y + j));
            [
                sank.into_iter().fold(f32::MAX, f32::min),
                sank.into_iter().fold(f32::MIN, f32::max),
            ]
        }));
        let covers: BTreeMap<u64, Vec<u8>> = rt.rows(&world, "Cover")?.into_iter().collect();
        let felled: BTreeSet<u64> = rt.rows(&world, "Felled")?.into_iter().map(|r| r.0).collect();
        seen.feet = vec![None; game.rocks.len()];
        for (e, prop) in rt.rows(&world, "Prop")? {
            let k = decode::<u32>(&prop) as usize;
            if felled.contains(&e) {
                continue;
            }
            let Rock(_, (x, y), ..) = game.rocks[k];
            let foot: f32 = decode(&prop[8..]);
            let over = foot - ae_ground::sample::height(&now, CELL, c.0 + x, c.1 + y);
            let cover = covers
                .get(&e)
                .map_or(0.0, |c| decode::<ae_sdk::spatial::Cover>(c).foot - foot);
            seen.feet[k] = Some([foot, over, cover]);
        }
        for (i, j) in (-16..=16).flat_map(|j| (-16..=16).map(move |i| (i, j))) {
            let (x, y) = (middle.0 + i, middle.1 + j);
            if (0..start.cells_x).contains(&x) && (0..start.cells_y).contains(&y) {
                seen.dug = seen.dug.max((start.surface(x, y) - now.surface(x, y)) as f32 / 10.0);
            }
        }
    }
    Ok(seen)
}

/// Seconds as ticks of the tests' runtime.
fn ticks_of(seconds: f32) -> usize {
    (seconds / TICK_SECONDS + 0.5) as usize
}

/// `games/skirmish`'s, seconds: how long a blocked target is kept, how long
/// one given up on is left alone, and its water's.
const PATIENCE: f32 = 5.0;
const GIVE_UP_FOR: f32 = 15.0;
const SETTLE: f32 = 0.5;
/// Its `LEASH`, metres.
const LEASH: f32 = 40.0;

/// A unit told to attack one behind a hill is blocked by the ground and holds
/// its fire; it goes where its line is clear and hits its target from there,
/// with no shot into the hill on the way. An ally right before its muzzle,
/// whom its shots pass, changes nothing: the hill behind is still seen.
#[test]
fn a_unit_blocked_by_a_hill_finds_a_place_and_hits() -> Result<()> {
    for ally in [false, true] {
        let mut who = vec![
            Fighter::new("scout_gun", 0, (-65.0, 0.0)),
            Fighter::new("scout_gun", 1, (65.0, 0.0)).passive(),
        ];
        if ally {
            who.push(Fighter::new("heavy_gun", 0, (-50.0, 0.0)).passive());
        }
        let f = fight(Game::of_rays()?, Spot::Level(9.0, 45.0), &who, true, 400)?;
        let blocked_at = f.when(0, |f| f.arms.blocked[0] == blocked::GROUND);
        let went_at = f.when(0, |f| f.seek != 0);
        let shots = f.shots(0);
        println!(
            "ally {ally}: blocked at {blocked_at:?}, went at {went_at:?}, {} shots, the first {:?}",
            shots.len(),
            shots.first()
        );
        let (Some(b), Some(w), Some(&(k, _))) = (blocked_at, went_at, shots.first()) else {
            anyhow::bail!("ally {ally}: blocked, went and fired: {:?}", f.last(0));
        };
        ensure!(b < w && w < k, "it fires from the place it went to");
        ensure!(w - b >= ticks_of(SETTLE), "it waits a moment before it moves");
        ensure!(f.strayed(0, k) > 10.0, "it moved {} m", f.strayed(0, k));
        ensure!(
            shots.iter().all(|s| s.1 == outcome::TARGET),
            "every shot hits its target, none the hill: {shots:?}"
        );
        ensure!(f.last(1).health < f.start[1].health, "its target is hurt");
        if ally {
            ensure!(f.last(2).health == f.start[2].health, "the ally is not");
        }
    }
    Ok(())
}

/// A rock in the line of fire is as a hill: the unit holds its fire, goes
/// where its line is clear, and hits its target with every shot.
#[test]
fn a_unit_blocked_by_a_rock_finds_a_place_and_hits() -> Result<()> {
    let who = [
        Fighter::new("scout_gun", 0, (-65.0, 0.0)),
        Fighter::new("scout_gun", 1, (65.0, 0.0)).passive(),
    ];
    // Across the line: 7 m high, 26 m long.
    let game = Game::of_rays()?.with_rocks(&[Rock("outcrop", (0.0, 0.0), 90.0, 14.0)]);
    let f = fight(game, Spot::Level(0.0, 0.0), &who, true, 400)?;
    let blocked_at = f.when(0, |f| f.arms.blocked[0] == blocked::GROUND);
    let went_at = f.when(0, |f| f.seek != 0);
    let shots = f.shots(0);
    println!("blocked at {blocked_at:?}, went at {went_at:?}, {shots:?}");
    let (Some(b), Some(w), Some(&(k, _))) = (blocked_at, went_at, shots.first()) else {
        anyhow::bail!("blocked, went and fired: {:?}", f.last(0));
    };
    ensure!(b < w && w < k && f.strayed(0, k) > 8.0, "{} m", f.strayed(0, k));
    ensure!(shots.iter().all(|s| s.1 == outcome::TARGET), "{shots:?}");
    ensure!(f.last(1).health < f.start[1].health, "its target is hurt");
    ensure!(
        f.rocks.iter().all(|r| r[0] == f.rocks[0][0] && r[0] > 0),
        "nothing hit the rock"
    );
    Ok(())
}

/// A unit whose def says so leaves a wreck: it takes the unit's place, as it
/// lay, in the tick the unit goes, as soon as its death has played, and goes
/// when its time is up. Without, the unit lies there a while and nothing stays.
#[test]
fn a_dead_unit_gives_way_to_its_wreck() -> Result<()> {
    let who = [
        Fighter::new("heavy_gun", 0, (-30.0, 0.0)),
        Fighter::new("scout_gun", 1, (30.0, 0.0)).passive(),
    ];
    const LASTS: f32 = 4.0;
    let run = |wrecks: bool, workers: usize| -> Result<Fight> {
        let mut game = Game::of_rays()?;
        if wrecks {
            game = game.with_wrecks("leela", (LASTS * 1000.0) as u32, 0.0)?;
        } else {
            game = game.leaving(None)?;
        }
        game.workers = workers;
        fight(game, Spot::Level(0.0, 0.0), &who, true, 900)
    };
    let (f, without) = (run(true, 1)?, run(false, 1)?);
    let gone = |f: &Fight| f.there.iter().position(|t| !t[1]);
    let dead = f.when(1, |f| f.health == 0);
    let (Some(k), Some(later), Some(dead)) = (gone(&f), gone(&without), dead) else {
        anyhow::bail!("it dies: {:?}", f.last(1));
    };
    println!("dead at {dead}, gone at {k}, without a wreck at {later}");
    ensure!(
        later - k == ticks_of(3.0),
        "as soon as it is down, and not after it lay there"
    );
    ensure!(k - dead > 10, "its death plays first");
    ensure!(without.wrecks.iter().all(|w| w.is_empty()), "no wreck without");
    ensure!(
        f.wrecks[..k].iter().all(|w| w.is_empty()),
        "none while the unit is there"
    );
    let (&e, &(w, at)) = f.wrecks[k].iter().next().expect("its wreck the moment it goes");
    println!("{w:?}");
    ensure!(w.model == name_id("leela") && w.radius == 2.5 && w.lean == 0.5, "{w:?}");
    ensure!(at == f.last(1).at, "at {at:?}, the unit was at {:?}", f.last(1).at);
    ensure!((w.sin * w.sin + w.cos * w.cos - 1.0).abs() < 1e-5, "a turn: {w:?}");
    let last = f.wrecks.iter().rev().find_map(|w| w.values().next()).unwrap().0;
    ensure!(
        last.ends - w.tick == ticks_of(LASTS) as u64 && last.sinks > 0,
        "{last:?}"
    );
    let lies = f.wrecks.iter().filter(|w| !w.is_empty()).count();
    ensure!(lies == ticks_of(LASTS), "it lay {lies} ticks");
    ensure!(
        f.wrecks.iter().filter(|w| !w.is_empty()).all(|now| now.len() == 1
            && (Wreck {
                ends: w.ends,
                sinks: w.sinks,
                ..now[&e].0
            }) == w),
        "the one, as it was"
    );
    ensure!(run(true, 4)?.wrecks == f.wrecks, "the same on 4 workers");
    Ok(())
}

/// A wreck that would come to lie off the map lies where its unit stood: one
/// that died at the edge, falling over it, stopped the simulation
/// (`nav_obstacles` takes nothing off the map).
#[test]
fn a_wreck_never_lies_off_the_map() -> Result<()> {
    let who = [
        Fighter::new("heavy_gun", 0, (-30.0, 0.0)),
        Fighter::new("scout_gun", 1, (30.0, 0.0)).passive(),
    ];
    // Further off than any map is wide, whichever way it falls.
    let wrecks = serde_json::json!({ "version": 1, "wrecks": { "leela": {
        "health": 60, "lasts_ms": 4000, "at": [2000.0, 0.0], "radius": 1.0, "height": 0.5,
    }}});
    let game = Game::of_rays()?.leaving(Some(("leela", wrecks)))?;
    let f = fight(game, Spot::Level(0.0, 0.0), &who, true, 300)?;
    let k = f.there.iter().position(|t| !t[1]).expect("it dies");
    let (_, &(w, at)) = f.wrecks[k].iter().next().expect("it leaves a wreck");
    ensure!(
        at == f.last(1).at,
        "{w:?} at {at:?}, the unit was at {:?}",
        f.last(1).at
    );
    Ok(())
}

/// A wreck is in units' way: a scout goes round a heavy unit's, and none that
/// stood beside the unit as it died is pushed. A heavy unit walks over it, and
/// it is gone.
#[test]
fn units_go_round_a_wreck_or_over_it() -> Result<()> {
    let who = [
        Fighter::new("heavy_gun", 0, (-70.0, 0.0)).passive(),
        Fighter::new("heavy_gun", 1, (0.0, 0.0)).passive().rooted(),
        Fighter::new("scout_gun", 1, (0.0, 9.0)).passive().rooted(),
        Fighter::new("scout_gun", 1, (0.0, -60.0)).passive(),
    ];
    let run = |workers: usize| -> Result<(Fight, [usize; 2])> {
        let mut game = Game::with_weapons("one_shot", |w| {
            of_rays(w);
            w["weapons"]["heavy_gun"]["damage"] = serde_json::json!(900);
            // For the one beside it to live.
            w["weapons"]["heavy_gun"]["explosion"]["radius"] = serde_json::json!(0.5);
            // And stay: its death pushes no one.
            w["weapons"]["heavy_death"]["explosion"]["radius"] = serde_json::json!(0.0);
        })?
        .with_wrecks("mike", 60_000, 1.0)?;
        game.workers = workers;
        let (mut held, mut sent) = (false, [0; 2]);
        let f = fight_with(game, Spot::Level(0.0, 0.0), &who, false, 1500, &mut |f| {
            let mut out = Vec::new();
            if f.ticks.is_empty() {
                out.push(Order::Target(0, 1, false));
            }
            if !held && f.ticks.last().is_some_and(|t| t[1].health == 0) {
                held = true;
                out.push(Order::Move(0, (-70.0, 0.0)));
            }
            // The scout through the wreck, then the heavy unit.
            if sent[0] == 0 && f.there.last().is_some_and(|t| !t[1]) {
                sent[0] = f.ticks.len();
                out.push(Order::Move(3, (0.0, 70.0)));
            }
            if sent[0] > 0 && sent[1] == 0 && f.ticks.len() == sent[0] + 450 {
                sent[1] = f.ticks.len();
                out.push(Order::Move(0, (70.0, 0.0)));
            }
            out
        })?;
        Ok((f, sent))
    };
    let (f, [scout, heavy]) = run(1)?;
    ensure!(scout > 0 && heavy > 0, "it dies: {:?}", f.last(1));
    let (wreck, at) = *f.wrecks[scout].values().next().expect("the wreck");
    ensure!(wreck.radius == 5.0, "the heavy unit's: {wreck:?}");
    let near = |who: usize, ticks: std::ops::Range<usize>| {
        ticks.map(|k| apart(f.ticks[k][who].at, at)).fold(f32::MAX, f32::min)
    };
    let dead = f.when(1, |f| f.health == 0).unwrap();
    let pushed = apart(f.ticks[dead][2].at, f.ticks[scout + 30][2].at);
    let (round, there) = (
        near(3, scout..heavy),
        apart(f.ticks[heavy - 1][3].at, [f.middle[0], f.middle[1] + 70.0]),
    );
    println!("the one beside it moved {pushed} m; the scout kept {round} m off and ended {there} m from its place");
    ensure!(pushed < 0.5, "pushed {pushed} m");
    ensure!((7.4..14.0).contains(&round), "{round} m: 2.5 and 5 m wide");
    ensure!(there < 8.0, "{there} m from where it was sent");
    ensure!(
        f.wrecks[scout..heavy].iter().all(|w| w.len() == 1),
        "the scout leaves it"
    );
    let gone = (heavy..f.wrecks.len()).find(|&k| f.wrecks[k].is_empty());
    println!("sent at {heavy}, the wreck is gone at {gone:?}");
    ensure!(gone.is_some(), "the heavy unit walks over it");
    ensure!(apart(f.last(0).at, [f.middle[0] + 70.0, f.middle[1]]) < 8.0, "and on");
    let again = run(4)?.0;
    ensure!(
        again.ticks == f.ticks && again.wrecks == f.wrecks,
        "the same on 4 workers"
    );
    Ok(())
}

/// One that a heavy unit walks over while it dies gives way to its wreck at
/// the same tick as one that nobody walks over, but crushed: with no `next`,
/// it sinks into the ground at once, where the other lies its time.
#[test]
fn a_unit_walked_over_as_it_died_leaves_its_wreck_crushed() -> Result<()> {
    let who = [
        Fighter::new("heavy_gun", 0, (-9.0, 0.0)).passive(),
        Fighter::new("scout_gun", 1, (0.0, 0.0)).passive().rooted(),
    ];
    let run = |over: bool, workers: usize| -> Result<Fight> {
        let mut game = Game::with_weapons("one_shot", |w| {
            of_rays(w);
            w["weapons"]["heavy_gun"]["damage"] = serde_json::json!(900);
            // A blast this hard would leave no body to walk over.
            w["weapons"]["heavy_gun"]["explosion"]["radius"] = serde_json::json!(0.0);
        })?
        .with_wrecks("leela", 60_000, 1.0)?;
        game.workers = workers;
        let mut sent = false;
        fight_with(game, Spot::Level(0.0, 0.0), &who, false, 300, &mut |f| {
            if f.ticks.is_empty() {
                // It holds its position, or it would back off from what it
                // outranges.
                return vec![
                    Order::Stance(0, Stance::AT_WILL, Stance::HOLD_POSITION),
                    Order::Target(0, 1, false),
                ];
            }
            if sent || f.ticks.last().is_none_or(|t| t[1].health > 0) {
                return Vec::new();
            }
            sent = true;
            let x = if over { 60.0 } else { -60.0 };
            vec![Order::Move(0, (x, 0.0))]
        })
    };
    let alone = run(false, 1)?;
    let left = alone.wrecks.iter().position(|w| !w.is_empty());
    let left = left.expect("one left alone has a wreck");
    let over = run(true, 1)?;
    let dead = over.when(1, |f| f.health == 0);
    let gone = over.there.iter().position(|t| !t[1]);
    let off = apart(over.ticks[left - 1][0].at, over.ticks[left - 1][1].at);
    println!("dead at {dead:?}, its wreck due at {left}, the heavy unit {off} m off it then, gone at {gone:?}");
    ensure!(off < 7.0, "on it by then: {off} m, 2.5 and 5 m wide");
    ensure!(gone == Some(left), "its body gives way at the wreck's time");
    let lying = |f: &Fight| f.wrecks[left].values().map(|w| w.0).collect::<Vec<_>>();
    let (alone_lying, over_lying) = (lying(&alone), lying(&over));
    let (&[lies], &[crushed]) = (&alone_lying[..], &over_lying[..]) else {
        anyhow::bail!("one wreck each: {alone_lying:?}, {over_lying:?}");
    };
    println!("left alone {lies:?}, walked over {crushed:?}");
    ensure!(lies.ends > lies.tick + 1_000, "left alone, it lies its time");
    ensure!(
        crushed.sinks > 0 && crushed.ends == crushed.tick + crushed.sinks,
        "walked over, it sinks at once"
    );
    let last = over.wrecks.iter().rposition(|w| !w.is_empty());
    ensure!(
        last.is_some_and(|l| l < left + crushed.sinks as usize + 2),
        "and is gone: last seen {last:?}"
    );
    ensure!(run(true, 4)?.ticks == over.ticks, "the same on 4 workers");
    Ok(())
}

/// What kills a unit says how it dies: a blast much harder than it needed to
/// be blows a machine apart where it stood, its wreck flying apart as it comes,
/// and leaves the heap of a beast that has one; the same damage by a shot with
/// no blast has it fall first.
#[test]
fn a_blast_much_too_hard_blows_a_unit_apart() -> Result<()> {
    // Allyteam 0's are machines, 1's are beasts.
    let run = |weapon: &'static str, team: u32, radius: f32, workers: usize| -> Result<(Fight, usize, usize)> {
        let who = [
            Fighter::new("heavy_gun", 1 - team, (-30.0, 0.0)).passive(),
            Fighter::new(weapon, team, (30.0, 0.0)).passive().rooted(),
        ];
        let mut game = Game::with_weapons(if radius > 0.0 { "too_hard" } else { "hard_shot" }, |w| {
            of_rays(w);
            w["weapons"]["heavy_gun"]["damage"] = serde_json::json!(900);
            w["weapons"]["heavy_gun"]["explosion"]["radius"] = serde_json::json!(radius);
        })?;
        game.workers = workers;
        let f = fight_with(
            game,
            Spot::Level(0.0, 0.0),
            &who,
            false,
            400,
            &mut |f| match f.ticks.is_empty() {
                true => vec![Order::Target(0, 1, false)],
                false => Vec::new(),
            },
        )?;
        let dead = f.when(1, |f| f.health == 0).expect("it dies");
        let left = f.wrecks.iter().position(|w| !w.is_empty()).expect("it leaves a wreck");
        ensure!(!f.there[left][1] && f.there[left - 1][1], "its wreck as it goes");
        Ok((f, dead, left))
    };
    let first = |f: &Fight, k: usize| *f.wrecks[k].values().next().unwrap();

    let (f, dead, left) = run("scout_gun", 0, 6.0, 1)?;
    let (w, at) = first(&f, left);
    println!("a machine, dead at {dead}, wreck at {left}: {w:?}");
    ensure!(left <= dead + 2, "no clip plays");
    ensure!(w.model == name_id("leela") && w.breaks == w.tick, "{w:?}");
    ensure!(at == f.ticks[dead][1].at, "where it stood");
    ensure!(
        run("scout_gun", 0, 6.0, 4)?.0.wrecks == f.wrecks,
        "the same on 4 workers"
    );

    let (f, dead, left) = run("scout_gun", 0, 0.0, 1)?;
    let (w, _) = first(&f, left);
    println!("by a shot, dead at {dead}, wreck at {left}: {w:?}");
    ensure!(left > dead + 10, "it falls first");
    ensure!(w.model == name_id("leela") && w.breaks == u64::MAX, "{w:?}");
    // It cooks off: it burns a while, then flies apart.
    let broke = (left..f.wrecks.len()).find(|&k| first(&f, k).0.breaks != u64::MAX);
    let broke = broke.expect("it flies apart");
    println!("flies apart at {broke}");
    ensure!(first(&f, broke).0.breaks == first(&f, left).0.tick + (broke - left) as u64);
    ensure!(
        (ticks_of(2.5)..=ticks_of(4.0) + 2).contains(&(broke - left)),
        "{}",
        broke - left
    );

    let (f, dead, left) = run("heavy_gun", 1, 6.0, 1)?;
    let (w, at) = first(&f, left);
    println!("a beast, dead at {dead}, wreck at {left}: {w:?}");
    ensure!(left <= dead + 2 && w.model == name_id("orc_heap"), "{w:?}");
    ensure!(at == f.ticks[dead][1].at, "where it stood");
    Ok(())
}

/// Right behind a rock, where the nearest places are in it, a unit goes past
/// its end and not into it.
#[test]
fn no_place_to_shoot_from_is_in_a_rock() -> Result<()> {
    let who = [
        Fighter::new("scout_gun", 0, (-24.0, 0.0)),
        Fighter::new("scout_gun", 1, (80.0, 0.0)).passive(),
    ];
    // 35 m deep on the line, 64 m across it.
    let game = Game::of_rays()?.with_rocks(&[Rock("outcrop", (0.0, 0.0), 90.0, 34.0)]);
    let f = fight(game, Spot::Level(0.0, 0.0), &who, true, 500)?;
    let places: Vec<[f32; 2]> = f.seeks(0).into_iter().filter_map(|s| s.2).collect();
    let shots = f.shots(0);
    println!("places {places:?}, {shots:?}");
    ensure!(!places.is_empty(), "it looks for a place");
    for [x, y] in places {
        // The ellipse of its cover.
        let (u, v) = (x / 17.3, y / 31.6);
        ensure!(u * u + v * v > 0.9, "{x}, {y} is in the rock");
    }
    ensure!(
        !shots.is_empty() && shots.iter().all(|s| s.1 == outcome::TARGET),
        "{shots:?}"
    );
    Ok(())
}

/// The shots that stray into a rock beside the line end on it, those along
/// rays, those that fly and a beam, and each takes its damage off it.
#[test]
fn shots_end_on_rocks() -> Result<()> {
    let who = [
        Fighter::new("heavy_gun", 0, (-60.0, 0.0)).rooted(),
        Fighter::new("gunner_gun", 1, (70.0, 0.0)).passive(),
    ];
    let wide = |w: &mut serde_json::Value| {
        let gun = &mut w["weapons"]["heavy_gun"];
        (gun["spread_h"], gun["spread_v"]) = (serde_json::json!(0.2), serde_json::json!(0.0));
        (gun["damage"], gun["reload"]) = (serde_json::json!(10), serde_json::json!(0.4));
        gun["explosion"] = serde_json::json!({});
    };
    let rocks = [
        Rock("boulder_b", (0.0, 12.0), 0.0, 7.0),
        Rock("boulder_b", (0.0, -12.0), 0.0, 7.0),
    ];
    for flies in [false, true] {
        let game = Game::with_weapons(if flies { "stray_shells" } else { "stray_rays" }, |w| {
            match flies {
                // Flat, or they go over.
                true => {
                    shells(w);
                    w["weapons"]["heavy_gun"]["speed"] = serde_json::json!(300.0);
                }
                false => {
                    of_rays(w);
                    w["weapons"]["heavy_mg"]["range"] = serde_json::json!(0.0);
                }
            }
            wide(w);
        })?
        .with_own_bases();
        let f = fight(game.with_rocks(&rocks), Spot::Level(0.0, 0.0), &who, false, 600)?;
        let shots = f.shots(0);
        let met = shots.iter().filter(|s| s.1 == outcome::NEUTRAL).count();
        let lost: u32 = (0..2).map(|k| f.rocks[0][k] - f.rocks.last().unwrap()[k]).sum();
        // Where the shells ended short of the enemy, above the ground.
        let ended = f
            .flights()
            .iter()
            .filter(|l| (l.1[0] - f.middle[0]).abs() < 14.0)
            .count();
        println!(
            "flies {flies}: {} shots, {met} on a rock, {ended} of them flew; {lost} off the rocks",
            shots.len()
        );
        ensure!(lost >= 50 && lost.is_multiple_of(10), "{lost} off the rocks");
        match flies {
            true => ensure!(ended as u32 * 10 >= lost, "{ended} ended there"),
            false => ensure!(met as u32 * 10 == lost, "{met} met them"),
        }
    }
    // A beam that follows its target behind one.
    let game = Game::with_weapons("beam_on_rock", |w| {
        beam(w, serde_json::json!({"duration": 4.0, "sweep": 3.0, "damage": 60}));
    })?
    .with_own_bases();
    let who = [
        Fighter::new("gunner_gun", 0, (-60.0, 0.0)).rooted().passive(),
        Fighter::new("scout_gun", 1, (60.0, -60.0)).passive(),
    ];
    let game = game.with_rocks(&[Rock("outcrop", (0.0, 0.0), 90.0, 14.0)]);
    let f = fight_with(
        game,
        Spot::Level(0.0, 0.0),
        &who,
        false,
        300,
        &mut |seen| match seen.ticks.len() {
            0 => vec![Order::Move(1, (60.0, 0.0))],
            5 => vec![Order::Stance(0, Stance::AT_WILL, Stance::HOLD_POSITION)],
            _ => Vec::new(),
        },
    )?;
    let lost = f.rocks[0][0] - f.rocks.last().unwrap()[0];
    // Ticks a beam ended on the rock: before its middle, off the ground.
    let on = (f.beams.iter().flat_map(|b| b.values()))
        .filter(|l| (l[1][0] - f.middle[0]).abs() < 14.0 && (l[1][2] - f.middle[1]).abs() < 14.0)
        .count();
    println!("a beam: {on} ticks on the rock, {lost} off it");
    ensure!(on > 5 && (2 * on as i64 - lost as i64).abs() <= 2, "60 a second");
    Ok(())
}

/// Shells that burst on a unit fell a dead tree beside it and wear a boulder
/// down. The boulder sinks with the ground that is dug away under it, and what
/// stops shots of it too; a cliff piece on hard ground hardly does.
#[test]
fn blasts_fell_props_and_rocks_sink_with_their_ground() -> Result<()> {
    let who = [
        Fighter::new("heavy_gun", 0, (-80.0, 0.0)).rooted(),
        Fighter::new("gunner_gun", 1, (60.0, 0.0)).passive(),
    ];
    let (mut runs, mut small) = (Vec::new(), None);
    // The small one on four workers too: the same in every tick.
    for (radius, workers) in [(4.0, 1), (1.2, 1), (1.2, 4)] {
        let game = Game::with_weapons("shells_dig", |w| {
            shells(w);
            let gun = &mut w["weapons"]["heavy_gun"];
            gun["damage"] = serde_json::json!(15);
            gun["reload"] = serde_json::json!(0.5);
            gun["explosion"]["radius"] = serde_json::json!(14.0);
            gun["explosion"]["crater"]["radius"] = serde_json::json!(16.0);
            gun["explosion"]["crater"]["depth"] = serde_json::json!(1.0);
        })?;
        let rocks = [
            Rock("boulder_b", (60.0, -8.0), 0.0, radius),
            Rock("dead_tree_a", (60.0, 8.0), 0.0, 5.0),
            Rock("cliff", (60.0, 30.0), 0.0, 4.0),
        ];
        let game = Game {
            workers,
            ..game.with_rocks(&rocks)
        };
        let f = fight(game, Spot::Level(0.0, 0.0), &who, false, 700)?;
        let gone = |k: usize| f.rocks.iter().position(|r| r[k] == 0);
        println!(
            "a boulder of {radius} m: {} hits, its health {} to {}, gone at {:?}, the tree's at {:?}; the ground sank {:?}, they stand at {:?}",
            f.hurts(1).len(),
            f.rocks[0][0],
            f.rocks.last().unwrap()[0],
            gone(0),
            gone(1),
            f.sank,
            f.feet
        );
        ensure!(gone(1).is_some(), "the tree stands");
        ensure!(f.rocks.last().unwrap()[0] < f.rocks[0][0], "the boulder is worn");
        // What stands is on the ground as it is now, its cover with it.
        ensure!(
            f.feet
                .iter()
                .flatten()
                .all(|&[_, over, cover]| over.abs() < 0.06 && cover == 0.0),
            "{:?}",
            f.feet
        );
        ensure!(
            f.feet[2].is_some() && f.sank[2][1] < 0.6,
            "hard ground under the cliff: {:?}",
            f.sank
        );
        if workers == 4 {
            ensure!(small == Some((f.ticks, f.rocks, f.sank)), "another fight on 4 workers");
            break;
        }
        runs.push((gone(0).is_some(), f.sank.clone()));
        small = Some((f.ticks, f.rocks, f.sank));
    }
    let [(false, big), (true, small)] = &runs[..] else {
        anyhow::bail!("the big boulder stands, the small one is gone: {runs:?}");
    };
    ensure!(big[0][1] > 0.5, "under the boulder: {big:?}");
    ensure!(big[1][1] > 0.5, "beside it: {big:?}");
    ensure!(small[0][1] > 0.5, "where the small one was: {small:?}");
    Ok(())
}

/// Shells destroy big things by degrees: a heavy unit leaves its wreck, the wreck
/// a heap in the same place, which then goes; a large boulder breaks, and what
/// is left of it, not as strong, is felled in its turn. A small one is gone
/// at once.
#[test]
fn big_things_are_destroyed_by_degrees() -> Result<()> {
    let who = [
        Fighter::new("heavy_gun", 0, (-80.0, 0.0)).rooted(),
        Fighter::new("heavy_gun", 1, (60.0, 0.0)).passive().rooted(),
        Fighter::new("gunner_gun", 1, (78.0, 7.0)).passive().rooted(),
        Fighter::new("gunner_gun", 1, (78.0, -7.0)).passive().rooted(),
        Fighter::new("scout_gun", 1, (71.0, 10.0)).passive().rooted(),
        Fighter::new("scout_gun", 1, (71.0, -10.0)).passive().rooted(),
    ];
    let run = |workers: usize| -> Result<Fight> {
        let game = Game::with_weapons("by_degrees", |w| {
            shells(w);
            let gun = &mut w["weapons"]["heavy_gun"];
            gun["damage"] = serde_json::json!(60);
            gun["reload"] = serde_json::json!(0.4);
            gun["explosion"]["radius"] = serde_json::json!(16.0);
            gun["explosion"]["crater"] = serde_json::Value::Null;
        })?;
        let game = game.softer("boulder_b", 34.0)?; // (Just more than a heavy unit crushes.)
        let rocks = [
            Rock("boulder_b", (74.0, 0.0), 0.0, 3.5),
            Rock("boulder_b", (54.0, 7.0), 0.0, 2.0),
        ];
        let game = Game {
            workers,
            ..game.with_rocks(&rocks)
        };
        fight(game, Spot::Level(0.0, 0.0), &who, false, 3000)
    };
    let f = run(1)?;
    // What each wreck was, in turn, and that it stayed where it was.
    let mut was: BTreeMap<u64, (Vec<u64>, [f32; 2])> = BTreeMap::new();
    for (&e, (w, at)) in f.wrecks.iter().flatten() {
        let (models, place) = was.entry(e).or_insert((Vec::new(), *at));
        if models.last() != Some(&w.model) {
            models.push(w.model);
        }
        ensure!(place == at, "a wreck moved");
    }
    let degrees = [name_id("orc"), name_id("orc_heap")];
    println!(
        "{} wrecks, {:?}",
        was.len(),
        was.values().map(|w| w.0.len()).collect::<Vec<_>>()
    );
    ensure!(was.len() >= 2, "{} wrecks", was.len());
    ensure!(
        (was.values()).all(|(m, _)| m.len() == 1 || m[..] == degrees) && was.values().any(|(m, _)| m.len() == 2),
        "a wreck, then a heap: {was:?}"
    );
    // The boulder's health falls, starts anew at 0.4 of what it was, and ends.
    let health = |k: usize| f.rocks.iter().map(move |r| r[k]).collect::<Vec<_>>();
    let ups = |h: &[u32]| h.windows(2).filter(|w| w[1] > w[0]).map(|w| w[1]).collect::<Vec<_>>();
    let (big, small) = (health(0), health(1));
    println!("the boulder: {} then {:?}, at last {:?}", big[0], ups(&big), big.last());
    ensure!(
        ups(&big) == [big[0] * 2 / 5] && big.last() == Some(&0),
        "{:?}",
        ups(&big)
    );
    ensure!(ups(&small).is_empty() && small.last() == Some(&0), "{:?}", ups(&small));
    let again = run(4)?;
    ensure!(
        again.wrecks == f.wrecks && again.rocks == f.rocks,
        "the same on 4 workers"
    );
    Ok(())
}

/// A unit that holds its position behind a hill never moves and never fires
/// into the hill: it gives up on the enemy there, though it is the nearest,
/// and shoots the next, which stands in the open; with no other it stays
/// silent, and tries the first again later.
#[test]
fn a_unit_that_may_not_move_gives_up_and_takes_the_next_target() -> Result<()> {
    for second in [true, false] {
        let mut who = vec![
            Fighter::new("heavy_gun", 0, (-65.0, 0.0)).rooted(),
            Fighter::new("scout_gun", 1, (65.0, 0.0)).passive(),
        ];
        if second {
            who.push(Fighter::new("gunner_gun", 1, (-65.0, 145.0)).passive());
        }
        let f = fight(
            Game::of_rays()?,
            Spot::Level(9.0, 45.0),
            &who,
            false,
            ticks_of(PATIENCE + GIVE_UP_FOR) + 120,
        )?;
        let blocked_at = f
            .when(0, |f| f.arms.blocked[0] == blocked::GROUND)
            .unwrap_or(usize::MAX);
        let gave_up_at = f.when(0, |f| f.arms.given_up_until[0] != 0).unwrap_or(usize::MAX);
        let shots = f.shots(0);
        println!(
            "second {second}: blocked at {blocked_at}, gave up at {gave_up_at}, {} shots, the first {:?}; strayed {} m",
            shots.len(),
            shots.first(),
            f.strayed(0, f.ticks.len() - 1)
        );
        ensure!(
            gave_up_at != usize::MAX && gave_up_at - blocked_at <= 2 * ticks_of(PATIENCE),
            "it gives up in time"
        );
        ensure!(
            (0..f.ticks.len()).all(|k| f.strayed(0, k) < 3.0 && f.ticks[k][0].seek == 0),
            "it holds its position"
        );
        ensure!(
            f.last(1).health == f.start[1].health && shots.iter().all(|s| s.1 != outcome::GROUND),
            "nothing is fired into the hill: {shots:?}"
        );
        if second {
            ensure!(
                shots.first().is_some_and(|s| s.0 > gave_up_at) && f.last(2).health < f.start[2].health,
                "it turns to the one in the open: {shots:?}"
            );
        } else {
            ensure!(shots.is_empty(), "it stays silent: {shots:?}");
            let again = f.ticks[gave_up_at + 2..]
                .iter()
                .position(|t| t[0].arms.target_kind[0] != 0)
                .map(|k| k + 2);
            ensure!(
                again.is_some_and(|k| k >= ticks_of(GIVE_UP_FOR) - 2),
                "it tries the first again after {GIVE_UP_FOR} s: {again:?}"
            );
        }
    }
    Ok(())
}

/// A unit with no orders moves for a clear line too, within its leash, and
/// once its target is dead goes back to where it stood. Holding its position
/// it stays, though the same place is as near; and behind a hill too wide for
/// its leash it goes nowhere far, where one told to attack finds a place.
#[test]
fn an_idle_unit_goes_for_a_clear_line_and_comes_back() -> Result<()> {
    let who = [
        Fighter::new("scout_gun", 0, (-50.0, 0.0)),
        Fighter::new("scout_gun", 1, (50.0, 0.0)).passive(),
    ];
    let f = fight(Game::of_rays()?, Spot::Level(9.0, 20.0), &who, false, 900)?;
    let shots = f.shots(0);
    let far = (0..f.ticks.len()).map(|k| f.strayed(0, k)).fold(0.0, f32::max);
    let end = f.strayed(0, f.ticks.len() - 1);
    println!(
        "{} shots, the first {:?}; went {far} m, ended {end} m off",
        shots.len(),
        shots.first()
    );
    ensure!(
        f.ticks[0][0].arms.shots[0] == f.start[0].arms.shots[0] && !shots.is_empty(),
        "blocked first, then it fires"
    );
    ensure!(shots.iter().all(|s| s.1 == outcome::TARGET), "{shots:?}");
    ensure!(f.last(1).health == 0, "it kills its target: {:?}", f.last(1));
    ensure!(far > 8.0 && far < LEASH + 8.0, "it went {far} m");
    ensure!(end < 6.0 && f.last(0).seek == 0, "it is back: {end} m off");

    let mut rooted = who;
    rooted[0] = rooted[0].rooted();
    let f = fight(Game::of_rays()?, Spot::Level(9.0, 20.0), &rooted, false, 200)?;
    ensure!(
        (0..f.ticks.len()).all(|k| f.strayed(0, k) < 3.0) && f.shots(0).is_empty(),
        "holding its position it stays and holds its fire: {:?}",
        f.last(0)
    );

    // Told so on its way there: it stops.
    let f = fight_with(
        Game::of_rays()?,
        Spot::Level(9.0, 20.0),
        &who,
        false,
        250,
        &mut |seen| match seen.when(0, |f| f.seek != 0) {
            Some(k) if seen.ticks.len() == k + 10 => {
                vec![Order::Stance(0, Stance::AT_WILL, Stance::HOLD_POSITION)]
            }
            _ => Vec::new(),
        },
    )?;
    let k = f.when(0, |f| f.seek != 0).unwrap_or(usize::MAX - 10) + 10;
    ensure!(
        f.ticks.get(k - 1).is_some_and(|t| t[0].seek != 0) && f.ticks[k..].iter().all(|t| t[0].seek == 0),
        "on its way when told at {k}, and no more after"
    );
    let on = apart(f.ticks[k + 15][0].at, f.last(0).at);
    ensure!(
        f.strayed(0, k) > 1.0 && on < 2.0,
        "it stops where it is told, not {on} m on: {} m off at {k}",
        f.strayed(0, k)
    );

    let mut wide = who;
    (wide[0].at, wide[1].at) = ((-65.0, 0.0), (65.0, 0.0));
    let f = fight(Game::of_rays()?, Spot::Level(14.0, 64.0), &wide, false, 300)?;
    let far = (0..f.ticks.len()).map(|k| f.strayed(0, k)).fold(0.0, f32::max);
    println!("behind a wide hill: went {far} m, {} shots", f.shots(0).len());
    ensure!(far < LEASH + 8.0, "its leash holds it: {far} m");
    ensure!(
        f.when(0, |f| f.arms.given_up_until[0] != 0).is_some() && f.shots(0).is_empty(),
        "it finds no place and gives up: {:?}",
        f.last(0)
    );
    Ok(())
}

/// Five units of allyteam 1, side by side in the shadow of [`Spot::Level`]'s
/// hill (9 m, 45 m) seen from 65 m west of its middle.
fn crowd() -> [Fighter; 5] {
    [
        ("scout_gun", (65.0, 0.0)),
        ("scout_gun", (64.0, 11.0)),
        ("heavy_gun", (64.0, -11.0)),
        ("gunner_gun", (76.0, 6.0)),
        ("amphibian_gun", (76.0, -6.0)),
    ]
    .map(|(weapon, at)| Fighter::new(weapon, 1, at).passive())
}

/// More enemies behind a hill than a slot remembers, all nearer than one in
/// the open: a unit that holds its position gives up on one and then takes
/// the one it can shoot, and no other until that one is dead. The same at 4
/// workers over ranges of two rows.
#[test]
fn a_crowd_behind_a_hill_does_not_silence_a_unit() -> Result<()> {
    let mut who = vec![Fighter::new("heavy_gun", 0, (-65.0, 0.0)).rooted()];
    who.extend(crowd());
    who.push(Fighter::new("gunner_gun", 1, (-65.0, 145.0)).passive());
    let f = fight(Game::of_rays()?, Spot::Level(9.0, 45.0), &who, false, 900)?;
    let at_4 = Game {
        workers: 4,
        ..Game::of_rays()?
    };
    let f4 = fight(at_4, Spot::Level(9.0, 45.0), &who, false, 900)?;
    ensure!(f.start == f4.start && f.ticks == f4.ticks, "1 and 4 workers differ");
    let blocked_at = f.when(0, |f| f.arms.blocked[0] == blocked::GROUND);
    let shots = f.shots(0);
    let dead = f.when(6, |f| f.health == 0);
    println!("blocked at {blocked_at:?}, shots {shots:?}, the open one dead at {dead:?}");
    ensure!(
        blocked_at
            .zip(shots.first())
            .is_some_and(|(b, s)| s.0 - b <= ticks_of(PATIENCE + 2.0)),
        "it gives up on one, not on each: blocked at {blocked_at:?}, {shots:?}"
    );
    ensure!(
        dead.is_some() && shots.windows(2).all(|w| w[1].0 - w[0].0 <= 32),
        "it stays on the one it hits: {shots:?}"
    );
    // With that one dead it tries the hidden ones again once the time it
    // gave up for is over; its shots did not put that off.
    let gave_up = f.when(0, |f| f.arms.given_up_until[0] != 0).unwrap_or(0);
    let again = (dead.unwrap_or(0) + 2..f.ticks.len()).find(|&k| f.ticks[k][0].arms.target_kind[0] != 0);
    ensure!(
        again.is_some_and(|k| k >= gave_up + ticks_of(GIVE_UP_FOR) - 2 && k <= gave_up + ticks_of(GIVE_UP_FOR) + 5),
        "gave up at {gave_up}, again at {again:?}"
    );
    ensure!(shots.iter().all(|s| s.1 == outcome::TARGET), "{shots:?}");
    Ok(())
}

/// A unit that gave up on a hidden enemy shoots another, which then walks
/// behind the hill too, with two more in the open on its two sides: it turns
/// to one of them and fires, and does not swing between the two.
#[test]
fn a_unit_whose_target_hides_settles_on_one_it_can_shoot() -> Result<()> {
    let who = [
        Fighter::new("heavy_gun", 0, (-65.0, 0.0)).rooted(),
        Fighter::new("scout_gun", 1, (20.0, 0.0)).passive(),
        Fighter::new("heavy_gun", 1, (10.0, -70.0)).passive(),
        Fighter::new("gunner_gun", 1, (-65.0, 145.0)).passive(),
        Fighter::new("gunner_gun", 1, (-65.0, -145.0)).passive(),
    ];
    let mut told = false;
    let f = fight_with(
        Game::of_rays()?,
        Spot::Level(9.0, 45.0),
        &who,
        false,
        600,
        &mut |seen| {
            let fired = seen
                .ticks
                .last()
                .is_some_and(|t| t[0].arms.shots[0] != seen.start[0].arms.shots[0]);
            if told || !fired {
                return Vec::new();
            }
            told = true;
            vec![Order::Move(2, (45.0, -5.0))]
        },
    )?;
    let shots = f.shots(0);
    let targets: Vec<(usize, u64)> = (1..f.ticks.len())
        .map(|k| (k, f.ticks[k][0].arms.target[0].0, f.ticks[k - 1][0].arms.target[0].0))
        .filter(|t| t.1 != t.2)
        .map(|t| (t.0, t.1))
        .collect();
    println!("shots {shots:?}; targets {targets:x?}");
    let hides = shots
        .first()
        .and_then(|s| (s.0..f.ticks.len()).find(|&k| f.ticks[k][0].arms.blocked[0] == blocked::GROUND));
    let Some(hides) = hides else {
        anyhow::bail!("its target never hid");
    };
    let next = shots.iter().find(|s| s.0 > hides);
    ensure!(
        next.is_some_and(|s| s.0 < hides + ticks_of(2.5)),
        "hidden at {hides}, the next shot {next:?}"
    );
    Ok(())
}

/// An attack order whose unit may not look for a place stops for enemies
/// behind a hill, gives up on them and goes on to its point.
#[test]
fn an_attack_order_goes_on_past_enemies_it_cannot_shoot() -> Result<()> {
    let mut who = vec![Fighter::new("heavy_gun", 0, (-65.0, 0.0)).rooted()];
    who.extend(crowd());
    let f = fight_with(
        Game::of_rays()?,
        Spot::Level(9.0, 45.0),
        &who,
        false,
        400,
        &mut |seen| match seen.ticks.len() {
            0 => vec![Order::Attack(0, (-140.0, 0.0))],
            _ => Vec::new(),
        },
    )?;
    let blocked_at = f.when(0, |f| f.arms.blocked[0] == blocked::GROUND);
    let left = (0..f.ticks.len()).find(|&k| f.strayed(0, k) > 20.0);
    println!("blocked at {blocked_at:?}, 20 m on at {left:?}");
    ensure!(
        blocked_at
            .zip(left)
            .is_some_and(|(b, l)| l > b + ticks_of(PATIENCE) && l < b + ticks_of(PATIENCE + 4.0)),
        "it waits, then goes on: blocked at {blocked_at:?}, 20 m on at {left:?}"
    );
    Ok(())
}

/// A unit with no orders that went for a clear line looks again from there:
/// its target steps back into the hill's shadow, and it goes for a second
/// place.
#[test]
fn an_idle_unit_looks_again_from_where_it_went() -> Result<()> {
    let who = [
        Fighter::new("scout_gun", 0, (-50.0, 0.0)),
        Fighter::new("heavy_gun", 1, (50.0, 0.0)).passive(),
    ];
    let mut hidden = None;
    let f = fight_with(
        Game::of_rays()?,
        Spot::Level(9.0, 20.0),
        &who,
        false,
        600,
        &mut |seen| {
            let Some(now) = seen.ticks.last() else {
                return Vec::new();
            };
            if hidden.is_some() || now[0].arms.shots[0] == seen.start[0].arms.shots[0] {
                return Vec::new();
            }
            // Where it shoots from: the target goes across the hill from it.
            hidden = Some(seen.ticks.len());
            let (x, y) = (now[0].at[0] - seen.middle[0], now[0].at[1] - seen.middle[1]);
            let k = 50.0 / ae_sdk::math::sqrt(x * x + y * y);
            vec![Order::Move(1, (-x * k, -y * k))]
        },
    )?;
    let hidden = hidden.unwrap_or(usize::MAX - 1);
    let seeks = f.seeks(0);
    let again = (hidden + 1..f.ticks.len()).find(|&k| f.ticks[k][0].arms.blocked[0] == blocked::GROUND);
    println!("hides at {hidden}, blocked again at {again:?}; seeks {seeks:?}");
    let Some(again) = again else {
        anyhow::bail!("the target never got behind the hill");
    };
    ensure!(
        seeks.iter().any(|&(k, s, _)| k > again && s == 2),
        "blocked again at {again}, it goes for another place: {seeks:?}"
    );
    ensure!(
        f.shots(0).iter().any(|s| s.0 > again + ticks_of(SETTLE)),
        "and hits from there"
    );
    Ok(())
}

/// A unit with no orders that left its post for a clear line, with only
/// enemies left that it cannot shoot from anywhere on its leash, gives up on
/// them and goes home, however many they are.
#[test]
fn an_idle_unit_goes_home_from_a_hidden_crowd() -> Result<()> {
    let mut who = vec![
        Fighter::new("scout_gun", 0, (-65.0, 0.0)),
        Fighter::new("scout_gun", 1, (30.0, -65.0)).passive(),
    ];
    let hidden = [
        ("scout_gun", (65.0, 4.0)),
        ("gunner_gun", (64.0, 14.0)),
        ("gunner_gun", (62.0, 24.0)),
        ("heavy_gun", (74.0, 10.0)),
        ("amphibian_gun", (73.0, 21.0)),
    ];
    who.extend(hidden.map(|(weapon, at)| Fighter::new(weapon, 1, at).passive()));
    let f = fight(Game::of_rays()?, Spot::Level(14.0, 64.0), &who, false, 900)?;
    let dead = f.when(1, |f| f.health == 0);
    let blocked_after = dead.and_then(|d| (d + 1..f.ticks.len()).find(|&k| f.ticks[k][0].arms.blocked[0] != 0));
    println!(
        "dead at {dead:?}, blocked after at {blocked_after:?}, seeks {:?}, shots {:?}, {} m off at the end",
        f.seeks(0),
        f.shots(0),
        f.strayed(0, f.ticks.len() - 1)
    );
    let (Some(_), Some(b)) = (dead, blocked_after) else {
        anyhow::bail!("it kills the one in reach, then is blocked");
    };
    ensure!(f.strayed(0, b) > 8.0, "it is away: {} m", f.strayed(0, b));
    let home = (b..f.ticks.len()).find(|&k| f.strayed(0, k) < 6.0);
    ensure!(
        home.is_some_and(|k| k < b + ticks_of(PATIENCE + 5.0)),
        "it goes home: {home:?}"
    );
    Ok(())
}

/// The nearest place with a clear line is where the unit cannot get: it
/// takes one on the other side, and does not try the first until it gives up.
#[test]
fn a_place_no_one_can_reach_is_not_tried_again() -> Result<()> {
    let who = [
        Fighter::new("scout_gun", 0, (-100.0, 0.0)),
        Fighter::new("scout_gun", 1, (35.0, 0.0)).passive(),
    ];
    let f = fight(Game::of_rays()?, Spot::Shut(9.0, 30.0), &who, true, 300)?;
    let blocked_at = f.when(0, |f| f.arms.blocked[0] == blocked::GROUND);
    let gave_up = f.when(0, |f| f.arms.given_up_until[0] != 0);
    let shots = f.shots(0);
    let seeks = f.seeks(0);
    println!(
        "blocked at {blocked_at:?}, gave up {gave_up:?}, first shot {:?}, seeks {seeks:?}",
        shots.first()
    );
    ensure!(
        blocked_at.is_some() && !shots.is_empty() && gave_up.is_none(),
        "it finds the place it can reach in time"
    );
    Ok(())
}

/// An amphibian stands on a lake's bed, so from the lake beside the hill its
/// line is not clear: it goes round by land.
#[test]
fn a_place_under_water_is_judged_from_the_bed() -> Result<()> {
    let who = [
        Fighter::new("amphibian_gun", 0, (-65.0, 0.0)),
        Fighter::new("scout_gun", 1, (65.0, 0.0)).passive(),
    ];
    let f = fight(Game::of_rays()?, Spot::Lake(14.0, 64.0, 130), &who, true, 300)?;
    let shots = f.shots(0);
    let south = f
        .ticks
        .iter()
        .map(|t| t[0].at[1] - f.middle[1])
        .fold(f32::MIN, f32::max);
    println!(
        "first shot {:?}, at most {south} m south, seeks {:?}, blocked {:?}, gave up {:?}",
        shots.first(),
        f.seeks(0),
        f.when(0, |f| f.arms.blocked[0] == blocked::GROUND),
        f.when(0, |f| f.arms.given_up_until[0] != 0)
    );
    ensure!(
        f.when(0, |f| f.arms.blocked[0] == blocked::GROUND).is_some(),
        "the hill blocks it first"
    );
    ensure!(
        south < 20.0 && f.when(0, |f| f.arms.blocked[0] == blocked::WATER).is_none(),
        "it stays out of the lake: {south} m south"
    );
    ensure!(
        !shots.is_empty() && shots.iter().all(|s| s.1 == outcome::TARGET),
        "and hits: {shots:?}"
    );
    Ok(())
}

/// An attack order on a stance that does not fire at will stops for no enemy
/// the unit may not shoot: told to hold its fire it walks past them all, on
/// return fire it stops for the one that shoots at it, and shoots back.
#[test]
fn an_attack_order_stops_only_for_what_its_stance_may_shoot() -> Result<()> {
    for (fire, hit) in [(Stance::HOLD, false), (Stance::RETURN, false), (Stance::RETURN, true)] {
        let mut who = [
            Fighter::new("heavy_gun", 0, (-65.0, 60.0)),
            Fighter::new("gunner_gun", 1, (65.0, 0.0)).rooted(),
        ];
        who[0].fire = fire;
        if !hit {
            who[1] = who[1].passive();
        }
        let level = Spot::Level(0.0, 0.0);
        let f = fight_with(
            Game::of_rays()?,
            level,
            &who,
            false,
            300,
            &mut |seen| match seen.ticks.len() {
                0 => vec![Order::Attack(0, (-65.0, -100.0))],
                _ => Vec::new(),
            },
        )?;
        let (far, shots) = (f.strayed(0, f.ticks.len() - 1), f.shots(0));
        println!("stance {fire}, shot at {hit}: {far} m on, shots {shots:?}");
        if hit {
            // It stands while it shoots (until the enemy is dead).
            let moved = match shots[..] {
                [first, .., last] => apart(f.ticks[first.0][0].at, f.ticks[last.0][0].at),
                _ => f32::INFINITY,
            };
            ensure!(
                moved < 8.0,
                "it stops and shoots back: {moved} m on meanwhile, {shots:?}"
            );
        } else {
            ensure!(far > 100.0 && shots.is_empty(), "it walks on: {far} m, {shots:?}");
        }
    }
    Ok(())
}

/// A target given up on is taken again, before its time is over, once it steps
/// into the open: at will and on return fire.
#[test]
fn a_target_that_steps_into_the_open_is_taken_again() -> Result<()> {
    for fire in [Stance::AT_WILL, Stance::RETURN] {
        let mut who = [
            Fighter::new("heavy_gun", 0, (-65.0, 0.0)).rooted(),
            Fighter::new("gunner_gun", 1, (55.0, 30.0)).passive(),
        ];
        who[0].fire = fire;
        // One shot through the hill gives the unit on return fire its enemy.
        let game = Game::with_weapons("through_hills", through_hills)?;
        let mut left = None;
        let f = fight_with(game, Spot::Level(9.0, 45.0), &who, false, 700, &mut |seen| {
            let k = seen.ticks.len();
            if k == 0 {
                return vec![Order::Stance(1, Stance::AT_WILL, Stance::HOLD_POSITION)];
            }
            let now = &seen.ticks[k - 1];
            if left.is_none() && now[0].arms.given_up_until[0] != 0 {
                left = Some(k);
                return vec![Order::Move(1, (40.0, 100.0))];
            }
            match now[1].arms.shots[0] != seen.start[1].arms.shots[0] {
                true => vec![Order::Stance(1, Stance::HOLD, 0)],
                false => Vec::new(),
            }
        })?;
        let shots = f.shots(0);
        println!("stance {fire}: gave up at {left:?}, shots {shots:?}");
        let Some(left) = left else {
            anyhow::bail!("it never gave up");
        };
        ensure!(
            shots
                .first()
                .is_some_and(|s| s.0 > left && s.0 < left + ticks_of(GIVE_UP_FOR - 5.0)),
            "it shoots once it can: gave up at {left}, {shots:?}"
        );
    }
    Ok(())
}

/// The Gunner's weapon, a beam in the content, is a plain gun for the fights
/// that are not about beams.
fn gunner_shoots(w: &mut serde_json::Value) {
    w["weapons"]["gunner_gun"] = serde_json::json!({
        "family": "instant", "range": 200.0, "damage": 30, "reload": 0.5, "fire": "muzzle_flash",
        "explosion": { "effect": { "ground": "impact" } }
    });
}

/// The Gunner's weapon is a beam of 45 damage a second that turns by 1 rad/s,
/// with `more`.
fn beam(w: &mut serde_json::Value, more: serde_json::Value) {
    let mut gun = serde_json::json!({
        "family": "beam", "duration": 1.0, "sweep": 1.0, "range": 200.0, "damage": 45, "reload": 0.0
    });
    let more = more.as_object().unwrap().clone();
    gun.as_object_mut().unwrap().extend(more);
    w["weapons"]["gunner_gun"] = gun;
}

/// A beam does its damage a second to a target at the end of its range, the
/// armour taken off once a second and not once a tick; with no reload it stays
/// one beam, and with one it is off for that long.
#[test]
fn a_beam_burns_by_the_second() -> Result<()> {
    for (reload, on) in [(0.0, 90), (0.5, 60)] {
        let game = Game::with_weapons(&format!("beam_{reload}"), |w| {
            beam(w, serde_json::json!({"reload": reload}))
        })?;
        let who = [
            Fighter::new("gunner_gun", 0, (-95.0, 0.0)).rooted(),
            Fighter::new("heavy_gun", 1, (95.0, 0.0)).passive(),
        ];
        let f = fight(game, Spot::Level(0.0, 0.0), &who, false, 240)?;
        let lit: Vec<usize> = (0..240).filter(|&k| !f.beams[k].is_empty()).collect();
        let first = *lit.first().ok_or_else(|| anyhow::anyhow!("no beam"))?;
        let health = |k: usize| f.ticks[k][1].health;
        // Three seconds of the beam (from the tick it came on in).
        let window = first..first + 90;
        let burning = window.clone().filter(|k| lit.contains(k)).count();
        let hurt = health(first - 1) - health(first + 89);
        println!(
            "reload {reload}: from {first}, on for {burning} of 90, {hurt} damage; {:?}",
            f.shots(0)
        );
        ensure!(burning == on, "{burning} ticks on");
        // 45 less its armour of 8.
        ensure!(hurt == 37 * on as u32 / 30, "{hurt} damage");
        let beams: BTreeSet<u64> = window.flat_map(|k| f.beams[k].keys().copied()).collect();
        ensure!(beams.len() == if reload == 0.0 { 1 } else { 2 }, "{beams:x?}");
        ensure!(f.shots(0).iter().all(|s| s.1 == outcome::BEAM), "{:?}", f.shots(0));
    }
    Ok(())
}

/// When its target dies a beam goes on to the next without going off, no
/// faster than it may turn, and so burns that only once it gets there.
#[test]
fn a_beam_sweeps_to_the_next_target() -> Result<()> {
    let game = Game::with_weapons("beam_sweep", |w| beam(w, serde_json::json!({"damage": 200})))?;
    let who = [
        Fighter::new("gunner_gun", 0, (-60.0, 0.0)).rooted(),
        Fighter::new("scout_gun", 1, (20.0, 0.0)).passive(),
        Fighter::new("heavy_gun", 1, (-50.0, 110.0)).passive(),
    ];
    let f = fight(game, Spot::Level(0.0, 0.0), &who, false, 200)?;
    let first = (0..200).find(|&k| !f.beams[k].is_empty()).expect("a beam");
    let dead = f.when(1, |x| x.health == 0).expect("the first dies");
    let next = f.hurts(2).first().expect("the second is burnt").0;
    println!("on at {first}, the first dead at {dead}, the second burnt from {next}");
    let dir = |k: usize| {
        let [from, to] = *f.beams[k].values().next().expect("the beam is on");
        math::norm(math::sub(to, from))
    };
    // So small an angle is as long as its chord.
    let turn = |a: [f32; 3], b: [f32; 3]| math::len(math::sub(a, b));
    for k in first..next {
        ensure!(f.beams[k].len() == 1, "one beam in tick {k}: {:?}", f.beams[k]);
        // 1 rad/s.
        let t = turn(dir(k), dir(k + 1));
        ensure!(t < 1.0 / 30.0 + 1e-4, "it turns by {t} in tick {k}");
    }
    // 85 degrees.
    ensure!((35..70).contains(&(next - dead)), "from {dead} to {next}");
    Ok(())
}

/// A beam goes off in the tick its unit is told to hold its fire, and when its
/// shooter dies.
#[test]
fn a_beam_goes_off_with_its_shooter() -> Result<()> {
    for dies in [false, true] {
        let game = Game::with_weapons(&format!("beam_off_{dies}"), |w| {
            beam(w, serde_json::json!({"duration": 20.0, "damage": 12}));
            w["weapons"]["scout_gun"]["damage"] = serde_json::json!(5000);
        })?;
        let who = [
            Fighter::new("gunner_gun", 0, (-50.0, 0.0)).rooted(),
            Fighter::new("scout_gun", 1, (50.0, 0.0)).rooted().passive(),
        ];
        let f = fight_with(
            game,
            Spot::Level(0.0, 0.0),
            &who,
            false,
            180,
            &mut |seen| match (seen.ticks.len(), dies) {
                (90, false) => vec![Order::Stance(0, Stance::HOLD, 0)],
                (120, false) => vec![Order::Stance(0, Stance::AT_WILL, 0)],
                (90, true) => vec![Order::Stance(1, Stance::AT_WILL, 0)],
                _ => Vec::new(),
            },
        )?;
        let lit: Vec<usize> = (0..180).filter(|&k| !f.beams[k].is_empty()).collect();
        let end = match dies {
            true => f.when(0, |x| x.health == 0).expect("the shooter dies"),
            false => 90,
        };
        println!(
            "dies {dies}: on from {:?} to {:?}, over at {end}",
            lit.first(),
            lit.last()
        );
        ensure!(lit.first().is_some_and(|&k| k < 80), "a beam");
        // At will again it comes on again: the 20 s are not waited out.
        ensure!(dies || lit.last() == Some(&179), "{:?}", lit.last());
        let lit: Vec<usize> = lit.into_iter().filter(|&k| k < 120).collect();
        ensure!(
            lit.last().is_some_and(|&k| (end - 1..=end).contains(&k)),
            "{:?}",
            lit.last()
        );
        ensure!(f.hurts(1).iter().all(|h| h.0 <= end || h.0 > 120), "{:?}", f.hurts(1));
    }
    Ok(())
}

/// A beam whose target goes behind a hill burns the hill: it digs there. One
/// with no crater does not.
#[test]
fn a_beam_digs_where_it_burns_the_ground() -> Result<()> {
    // The last digs too little in a second to show.
    for depth in [2.0, 0.0, 0.07] {
        let game = Game::with_weapons(&format!("beam_digs_{depth}"), |w| {
            beam(
                w,
                serde_json::json!({"duration": 30.0, "damage": 1, "explosion": { "crater":
                    { "radius": 12.0, "depth": depth, "rim": 0.0, "ejecta": 2.0, "retention": 0.0 } }}),
            )
        })?;
        let who = [
            Fighter::new("gunner_gun", 0, (-75.0, 0.0)).rooted(),
            Fighter::new("scout_gun", 1, (50.0, 90.0)).passive(),
        ];
        let f = fight_with(
            game,
            Spot::Level(9.0, 45.0),
            &who,
            false,
            450,
            &mut |seen| match seen.ticks.len() {
                30 => vec![Order::Move(1, (75.0, 0.0))],
                _ => Vec::new(),
            },
        )?;
        println!("depth {depth}: dug {} m, burnt at {:?}", f.dug, f.hurts(1).last());
        ensure!((f.dug > 0.15) == (depth > 0.0), "dug {} m", f.dug);
    }
    Ok(())
}

/// The Heavy's cannon hits on the tick it fires.
fn of_rays(w: &mut serde_json::Value) {
    let gun = w["weapons"]["heavy_gun"].as_object_mut().unwrap();
    for k in ["speed", "gravity", "arc", "lead"] {
        gun.remove(k);
    }
    gun.insert("family".into(), serde_json::json!("instant"));
    gun.insert("spread_v".into(), serde_json::json!(0.006));
}

/// The Heavy's cannon fires shells (100 m/s, falling at 20 m/s²), no spread,
/// and its machine gun is out of the fight.
fn shells(w: &mut serde_json::Value) {
    let gun = &mut w["weapons"]["heavy_gun"];
    for (k, v) in [
        ("speed", 100.0),
        ("gravity", 20.0),
        ("spread_h", 0.0),
        ("spread_v", 0.0),
    ] {
        gun[k] = serde_json::json!(v);
    }
    gun["family"] = serde_json::json!("projectile");
    for other in ["heavy_mg", "amphibian_rockets"] {
        w["weapons"][other]["range"] = serde_json::json!(0.0);
    }
}

/// A shell takes its time: the enemy is hurt only once it has flown there,
/// and every one hits a target that stands.
#[test]
fn shells_fly_and_hit() -> Result<()> {
    let who = [
        Fighter::new("heavy_gun", 0, (-80.0, 0.0)).rooted(),
        Fighter::new("gunner_gun", 1, (100.0, 0.0)).passive(),
    ];
    let f = fight(
        Game::with_weapons("shells", shells)?,
        Spot::Level(0.0, 0.0),
        &who,
        false,
        240,
    )?;
    let (shots, hurts) = (f.shots(0), f.hurts(1));
    println!("shots {shots:?}, hurt at {hurts:?}");
    // On it, not beside it: the full 60 less its armor, or all it had.
    let all = |h: &(usize, u32)| h.1 == 57 || f.ticks[h.0][1].health == 0;
    ensure!(hurts.iter().all(all), "near misses: {hurts:?}");
    ensure!(
        shots.iter().all(|s| s.1 == outcome::FLYING) && shots.len() >= 3,
        "{shots:?}"
    );
    // 180 m at 100 m/s: about 1.85 s, each.
    for (s, (h, _)) in shots.iter().zip(&hurts) {
        ensure!((50..=60).contains(&(h - s.0)), "fired at {}, hit at {h}", s.0);
    }
    ensure!(
        hurts.len() + 3 >= shots.len() && hurts.len() >= 3,
        "{shots:?}, hurt at {hurts:?}"
    );
    Ok(())
}

/// Shells meet a target that walks across where it will be; without the lead
/// they fall behind it and dig.
#[test]
fn shells_lead_a_moving_target() -> Result<()> {
    for lead in [1.0, 0.0] {
        let game = Game::with_weapons(if lead > 0.0 { "shells_lead" } else { "shells_no_lead" }, |w| {
            shells(w);
            w["weapons"]["heavy_gun"]["lead"] = serde_json::json!(lead);
            // It lives through them all.
            w["weapons"]["heavy_gun"]["damage"] = serde_json::json!(10);
        })?;
        let who = [
            Fighter::new("heavy_gun", 0, (-80.0, 0.0)).rooted().passive(),
            Fighter::new("gunner_gun", 1, (70.0, -110.0)).passive(),
        ];
        let f = fight_with(game, Spot::Level(0.0, 0.0), &who, false, 330, &mut |seen| {
            match seen.ticks.len() {
                0 => vec![Order::Move(1, (70.0, 150.0))],
                // It is at its speed by now.
                60 => vec![Order::Stance(0, Stance::AT_WILL, Stance::HOLD_POSITION)],
                _ => Vec::new(),
            }
        })?;
        let (shots, hurts) = (f.shots(0), f.hurts(1));
        let landed = shots.iter().filter(|s| s.0 + 60 < f.ticks.len()).count();
        println!("lead {lead}: shots {shots:?}, hurt at {hurts:?}, dug {} m", f.dug);
        ensure!(landed >= 3, "{shots:?}");
        match lead > 0.0 {
            // 10 less its armor: each on it, not beside it.
            true => ensure!(
                hurts.len() >= landed && hurts.iter().all(|h| h.1 == 7),
                "{landed} shells landed, hurt at {hurts:?}"
            ),
            false => ensure!(hurts.is_empty() && f.dug > 0.0, "hurt at {hurts:?}, dug {} m", f.dug),
        }
    }
    Ok(())
}

/// With a hill between them a weapon of flat arcs is blocked and gives up;
/// one that may shoot either way raises its gun and drops its shells behind
/// it.
#[test]
fn shells_go_over_a_hill() -> Result<()> {
    let who = [
        Fighter::new("heavy_gun", 0, (-80.0, 0.0)).rooted(),
        Fighter::new("gunner_gun", 1, (80.0, 0.0)).passive(),
    ];
    let hill = || Spot::Level(22.0, 64.0);
    let f = fight(Game::with_weapons("shells", shells)?, hill(), &who, false, 400)?;
    ensure!(
        f.shots(0).is_empty() && f.when(0, |f| f.arms.given_up_until[0] != 0).is_some(),
        "the hill stops a flat arc: {:?}",
        f.shots(0)
    );
    let lob = |w: &mut serde_json::Value| {
        shells(w);
        w["weapons"]["heavy_gun"]["arc"] = serde_json::json!("auto");
    };
    let f = fight(Game::with_weapons("shells_auto", lob)?, hill(), &who, false, 700)?;
    let (shots, hurt) = (f.shots(0), f.when(1, |x| x.health < f.start[1].health));
    println!("shots {shots:?}, hurt at {hurt:?}");
    let Some((first, hurt)) = shots.first().zip(hurt) else {
        anyhow::bail!("it never hit: {shots:?}, hurt at {hurt:?}");
    };
    // Up and down again: near 10 s.
    ensure!(
        (270..=310).contains(&(hurt - first.0)),
        "fired at {}, hit at {hurt}",
        first.0
    );
    let chosen = f.when(0, |x| x.arms.arc[0] == arc::HIGH);
    ensure!(
        first.0 < 120 && chosen.is_some_and(|c| first.0 > c),
        "the gun is raised first, at once: over the hill from {chosen:?}, {shots:?}"
    );
    Ok(())
}

/// While the shell that will kill the nearest enemy is in the air the gun
/// turns to the next; one that walks may not be where the shell comes down,
/// and gets a second; and the last enemy left is shot at all the same.
#[test]
fn shells_are_not_wasted_on_the_doomed() -> Result<()> {
    // Who each shell of fighter 0 was fired at, by index.
    let targets = |f: &Fight, of: &[u64]| -> Vec<usize> {
        let whom = |k: usize| f.ticks[k][0].arms.target[0].0;
        let shots = f.shots(0);
        shots
            .iter()
            .map(|s| of.iter().position(|&e| e == whom(s.0)).unwrap())
            .collect()
    };
    let game = |name: &str, damage: u32| {
        Game::with_weapons(name, |w| {
            shells(w);
            let gun = &mut w["weapons"]["heavy_gun"];
            gun["damage"] = serde_json::json!(damage);
            gun["reload"] = serde_json::json!(0.5);
            gun["explosion"]["radius"] = serde_json::json!(0.0);
        })
    };
    let heavy = Fighter::new("heavy_gun", 0, (-90.0, 0.0)).rooted();
    let near = Fighter::new("gunner_gun", 1, (70.0, 0.0)).passive();
    let far = Fighter::new("gunner_gun", 1, (95.0, 20.0)).passive();
    // Two that stand, each dead of one shell.
    let f = fight(
        game("shells_kill", 400)?,
        Spot::Level(0.0, 0.0),
        &[heavy, near, far],
        false,
        150,
    )?;
    let dead = |who: usize| f.when(who, |x| x.health == 0);
    let who: Vec<u64> = f.who.clone();
    let to = targets(&f, &who);
    println!(
        "fired at {to:?} in {:?}, dead at {:?} {:?}",
        f.shots(0),
        dead(1),
        dead(2)
    );
    ensure!(to.starts_with(&[1, 2]), "the second is for the second: {to:?}");
    ensure!(
        f.shots(0)[1].0 < dead(1).unwrap_or(0) && dead(2).is_some(),
        "fired while the first flew"
    );
    // Both are as good as dead: the nearest again, not nothing.
    ensure!(to.len() >= 3 && to[2] == 1, "{to:?}");
    // The nearest walks across.
    let f = fight_with(
        game("shells_kill", 400)?,
        Spot::Level(0.0, 0.0),
        &[
            heavy.passive(),
            Fighter {
                at: (50.0, -110.0),
                ..near
            },
            far,
        ],
        false,
        170,
        &mut |seen| match seen.ticks.len() {
            0 => vec![Order::Move(1, (50.0, 150.0))],
            60 => vec![Order::Stance(0, Stance::AT_WILL, Stance::HOLD_POSITION)],
            _ => Vec::new(),
        },
    )?;
    let to = targets(&f, &f.who);
    println!("the nearest walks: fired at {to:?}");
    ensure!(to.starts_with(&[1, 1]), "one shell may miss it: {to:?}");
    Ok(())
}

/// The Heavy's cannon fires rockets of these phases, with `extra` fields, and
/// its machine gun is out of the fight.
fn rockets(w: &mut serde_json::Value, phases: serde_json::Value, extra: serde_json::Value) {
    shells(w);
    let gun = w["weapons"]["heavy_gun"].as_object_mut().unwrap();
    for k in ["speed", "gravity", "arc", "lead"] {
        gun.remove(k);
    }
    gun.insert("phases".into(), phases);
    for (k, v) in extra.as_object().unwrap() {
        gun.insert(k.clone(), v.clone());
    }
}

/// Rockets follow a target that turns back while they fly; without steering
/// they pass it. They coast first, and light up in their second phase.
#[test]
fn rockets_follow_a_target_that_turns() -> Result<()> {
    for turn in [3.0, 0.0] {
        let game = Game::with_weapons(if turn > 0.0 { "rockets" } else { "rockets_blind" }, |w| {
            let second = match turn > 0.0 {
                true => serde_json::json!({"speed": 60.0, "accel": 80.0, "turn_rate": turn}),
                false => serde_json::json!({"speed": 60.0}),
            };
            rockets(
                w,
                serde_json::json!([{"speed": 30.0, "time": 0.3}, second]),
                serde_json::json!({"damage": 10, "reload": 0.5}),
            );
            w["weapons"]["heavy_gun"]["explosion"]["radius"] = serde_json::json!(0.0);
        })?;
        let who = [
            Fighter::new("heavy_gun", 0, (-80.0, 0.0)).rooted().passive(),
            Fighter::new("gunner_gun", 1, (70.0, -60.0)).passive(),
        ];
        // To and fro across the line, a second and a half each way.
        let f = fight_with(game, Spot::Level(0.0, 0.0), &who, false, 400, &mut |seen| {
            let t = seen.ticks.len();
            let mut out = Vec::new();
            if t == 30 {
                out.push(Order::Stance(0, Stance::AT_WILL, Stance::HOLD_POSITION));
            }
            if t < 360 && t % 45 == 0 {
                let y = if t / 45 % 2 == 0 { 60.0 } else { -60.0 };
                out.push(Order::Move(1, (70.0, y)));
            }
            out
        })?;
        let (shots, hurts) = (f.shots(0), f.hurts(1));
        let landed = shots.iter().filter(|s| s.0 + 110 < f.ticks.len()).count();
        println!("turn rate {turn}: {landed} landed, hurt at {hurts:?}");
        ensure!(landed >= 8, "{shots:?}");
        match turn > 0.0 {
            true => ensure!(hurts.len() + 1 >= landed, "{landed} landed, hurt at {hurts:?}"),
            false => ensure!(hurts.len() * 2 < landed, "{landed} landed, hurt at {hurts:?}"),
        }
    }
    Ok(())
}

/// Rockets that climb go over a hill that hides their target, and down on it.
#[test]
fn rockets_climb_over_a_hill() -> Result<()> {
    let game = || {
        Game::with_weapons("rockets_over", |w| {
            rockets(
                w,
                serde_json::json!([{"speed": 40.0, "accel": 40.0, "turn_rate": 2.5, "height": 15.0, "gravity": 20.0}]),
                serde_json::json!({"damage": 30}),
            )
        })
    };
    let who = [
        Fighter::new("heavy_gun", 0, (-80.0, 0.0)).rooted(),
        Fighter::new("gunner_gun", 1, (80.0, 0.0)).passive(),
    ];
    let f = fight(game()?, Spot::Level(22.0, 64.0), &who, false, 400)?;
    let (shots, hurts) = (f.shots(0), f.hurts(1));
    println!("shots {shots:?}, hurt at {hurts:?}");
    // 27 each, on it: 220 in all.
    ensure!(hurts.len() >= 8 && hurts[..7].iter().all(|h| h.1 == 27), "{hurts:?}");
    Ok(())
}

/// The rockets in the air when their target dies go for the enemy nearest to
/// it; without `retarget` they come down where it was.
#[test]
fn rockets_take_another_target() -> Result<()> {
    for retarget in [80.0, 0.0] {
        let game = Game::with_weapons(
            if retarget > 0.0 {
                "rockets_again"
            } else {
                "rockets_once"
            },
            |w| {
                rockets(
                    w,
                    serde_json::json!([{"speed": 40.0, "turn_rate": 2.0}]),
                    // Two kill; four or five fly at once, out of reach of any
                    // but the first.
                    serde_json::json!({"damage": 120, "reload": 0.6, "range": 130.0, "retarget": retarget}),
                )
            },
        )?;
        let who = [
            Fighter::new("heavy_gun", 0, (-80.0, 0.0)).rooted(),
            Fighter::new("gunner_gun", 1, (35.0, 0.0)).passive(),
            Fighter::new("gunner_gun", 1, (85.0, 30.0)).passive(),
            // Farther from the first, nearer than that to the gun's line.
            Fighter::new("scout_gun", 1, (100.0, -20.0)).passive(),
        ];
        let f = fight(game, Spot::Level(0.0, 0.0), &who, false, 300)?;
        let dead = f.when(1, |x| x.health == 0);
        println!(
            "retarget {retarget}: first dead at {dead:?}, second hurt at {:?}",
            f.hurts(2)
        );
        ensure!(dead.is_some(), "two rockets kill it");
        ensure!(
            f.hurts(2).is_empty() == (retarget == 0.0) && f.aloft.last().unwrap().is_empty(),
            "the second hurt at {:?}",
            f.hurts(2)
        );
        let first = |who: usize| f.hurts(who).first().map_or(usize::MAX, |h| h.0);
        ensure!(
            retarget == 0.0 || first(2) < first(3),
            "the nearer first: {:?} {:?}",
            f.hurts(2),
            f.hurts(3)
        );
    }
    Ok(())
}

/// A torpedo is thrown into the water and swims to its target at its depth,
/// then down to it; a depth charge comes down on it, sinks and goes off at it.
/// Neither is fired at a unit on land.
#[test]
fn torpedoes_and_depth_charges_reach_a_target_under_water() -> Result<()> {
    let torpedo = |height: f32| {
        serde_json::json!([
            {"speed": 30.0, "gravity": 15.0},
            {"medium": "water", "speed": 25.0, "accel": 20.0, "turn_rate": 2.0, "height": height, "fuse": 2.0}
        ])
    };
    let charge = serde_json::json!([
        {"speed": 60.0, "gravity": 20.0},
        {"medium": "water", "gravity": 6.0, "drag": 1.5, "fuse": 4.0, "time": 8.0}
    ]);
    let mut depths = Vec::new();
    for (name, phases, extra) in [
        ("torpedo", torpedo(4.0), serde_json::json!({"throw": 45.0})),
        ("torpedo_deep", torpedo(7.0), serde_json::json!({"throw": 45.0})),
        ("depth_charge", charge, serde_json::json!({"range": 170.0})),
    ] {
        let mut extra = extra;
        for (k, v) in [
            ("damage", serde_json::json!(40)),
            ("targets", serde_json::json!(["surface", "underwater"])),
        ] {
            extra[k] = v;
        }
        let game = Game::with_weapons(name, |w| rockets(w, phases.clone(), extra.clone()))?;
        let who = [
            Fighter::new("heavy_gun", 0, (0.0, 0.0)).rooted(),
            Fighter::new("amphibian_gun", 1, (0.0, 110.0)).passive(),
            // Nearer, on land.
            Fighter::new("gunner_gun", 1, (60.0, 0.0)).passive(),
        ];
        let f = fight(game, Spot::Lake(0.0, 0.0, 150), &who, false, 600)?;
        let (shots, hurts) = (f.shots(0), f.hurts(1));
        println!("{name}: shots {shots:?}, hurt at {hurts:?}; {:?}", f.flights().first());
        ensure!(
            shots.len() >= 3 && hurts.len() >= 3 && f.hurts(2).is_empty(),
            "{name}: shots {shots:?}, hurt at {hurts:?}, the one on land {:?}",
            f.hurts(2)
        );
        // Between where it has found its depth and where it goes down.
        let level: Vec<f32> = (f.aloft.iter().flat_map(|now| now.values()))
            .filter(|at| (70.0..80.0).contains(&(at[2] - f.middle[1])))
            .map(|at| at[1])
            .collect();
        depths.push((name, level));
    }
    let mid = |k: usize| depths[k].1.iter().sum::<f32>() / depths[k].1.len() as f32;
    println!("depths {} {}", mid(0), mid(1));
    ensure!(
        (2.0..3.5).contains(&(mid(0) - mid(1))) && depths[0].1.iter().all(|y| (y - mid(0)).abs() < 0.5),
        "each swims at its depth: {depths:?}"
    );
    Ok(())
}

/// Where a weapon is fired from and at what follows from what its shots go through,
/// whatever its kind: from where they start, at what is where they end.
#[test]
fn a_weapons_shots_start_and_end_in_their_own_medium() -> Result<()> {
    let shell = serde_json::json!({"speed": 60.0, "gravity": 20.0});
    // (Its fields, whether it starts in the water, and ends there.)
    let kinds = [
        ("gun", serde_json::json!({}), false, false),
        ("certain", serde_json::json!({"target_only": true}), false, false),
        (
            "beam",
            serde_json::json!({"family": "beam", "duration": 1.0, "sweep": 1.0, "reload": 0.0}),
            false,
            false,
        ),
        (
            "shell",
            serde_json::json!({"family": "projectile", "phases": [shell]}),
            false,
            false,
        ),
        (
            "rocket",
            serde_json::json!({"family": "projectile", "phases": [{"speed": 60.0, "turn_rate": 2.0, "height": 10.0}]}),
            false,
            false,
        ),
        (
            "charge",
            serde_json::json!({"family": "projectile", "phases": [
                shell, {"medium": "water", "gravity": 6.0, "drag": 1.5, "fuse": 4.0, "time": 8.0}
            ]}),
            false,
            true,
        ),
        (
            "torpedo",
            serde_json::json!({"family": "projectile", "phases": [{"medium": "water", "speed": 25.0, "fuse": 2.0}]}),
            true,
            true,
        ),
        (
            "missile",
            serde_json::json!({"family": "projectile", "arc": "high", "phases": [
                {"medium": "water", "speed": 60.0, "gravity": 20.0}, {"gravity": 20.0}
            ]}),
            true,
            false,
        ),
    ];
    let mut wrong = Vec::new();
    for (kind, fields, starts_wet, ends_wet) in &kinds {
        for (from_wet, at_wet) in [(false, false), (false, true), (true, false), (true, true)] {
            let game = Game::with_weapons(&format!("path_{kind}"), |w| {
                w["weapons"]["amphibian_rockets"]["range"] = serde_json::json!(0.0);
                let gun = w["weapons"]["amphibian_gun"].as_object_mut().unwrap();
                gun["range"] = serde_json::json!(170.0);
                gun["explosion"] = serde_json::json!({"radius": 5.0});
                gun.remove("trace");
                gun.extend(fields.as_object().unwrap().clone());
            })?;
            let y = |wet: bool| if wet { 120.0 } else { 0.0 };
            let who = [
                Fighter::new("amphibian_gun", 0, (-30.0, y(from_wet))).rooted(),
                Fighter::new("amphibian_gun", 1, (30.0, y(at_wet))).passive(),
            ];
            let f = fight(game, Spot::Lake(0.0, 0.0, 150), &who, false, 240)?;
            let can = (from_wet, at_wet) == (*starts_wet, *ends_wet);
            let (shots, muted) = (f.shots(0).len(), f.last(0).arms.muted(0));
            let has = f.when(0, |f| f.arms.target_kind[0] != 0).is_some();
            println!("{kind} from {from_wet} at {at_wet}: {shots} shots, muted {muted}, a target {has}");
            // It neither waits for what it cannot hit nor gives up on it: that is no target.
            if (shots > 0) != can || has != can || muted != (from_wet != *starts_wet) {
                wrong.push((*kind, from_wet, at_wet, shots, has, muted));
            }
        }
    }
    ensure!(
        wrong.is_empty(),
        "(from the water, at it, shots, a target, muted): {wrong:?}"
    );
    Ok(())
}

/// A beam that is on goes off as its gun comes under the water, and on again once
/// that is out.
#[test]
fn a_beam_goes_off_under_the_water() -> Result<()> {
    let game = Game::with_weapons("beam_wades", |w| {
        w["weapons"]["amphibian_rockets"]["range"] = serde_json::json!(0.0);
        w["weapons"]["amphibian_gun"] = serde_json::json!({
            "family": "beam", "duration": 30.0, "sweep": 2.0, "range": 250.0, "damage": 1, "reload": 0.0
        });
    })?;
    let who = [
        Fighter::new("amphibian_gun", 0, (0.0, 0.0)),
        Fighter::new("gunner_gun", 1, (60.0, 0.0)).passive(),
    ];
    let f = fight_with(
        game,
        Spot::Lake(0.0, 0.0, 150),
        &who,
        false,
        1500,
        &mut |seen| match seen.ticks.len() {
            60 => vec![Order::Move(0, (0.0, 110.0))],
            500 => vec![Order::Move(0, (0.0, 0.0))],
            _ => Vec::new(),
        },
    )?;
    let muted: Vec<usize> = (0..f.ticks.len()).filter(|&k| f.ticks[k][0].arms.muted(0)).collect();
    let lit: Vec<usize> = (0..f.ticks.len()).filter(|&k| !f.beams[k].is_empty()).collect();
    let (Some(&under), Some(&out)) = (muted.first(), muted.last()) else {
        anyhow::bail!("it never went under");
    };
    println!(
        "under from {under} to {out}, lit {} ticks, last before {:?}, first after {:?}",
        lit.len(),
        lit.iter().rfind(|&&k| k < under),
        lit.iter().find(|&&k| k > out)
    );
    ensure!(
        lit.iter().any(|&k| k + 2 >= under && k < under),
        "it is on until it goes under"
    );
    // (A tick for the beam's row to go.)
    ensure!(!lit.iter().any(|k| (under + 1..=out).contains(k)), "on under the water");
    ensure!(lit.iter().any(|&k| k > out), "on again");
    Ok(())
}

/// A unit that wades to its knees shoots as on land, though its gun hangs in the
/// water until it is raised.
#[test]
fn a_wading_unit_raises_its_gun_and_shoots() -> Result<()> {
    for (weapon, team) in [("scout_gun", 0), ("scout_gun", 1), ("heavy_gun", 0), ("heavy_gun", 1)] {
        let who = [
            Fighter::new(weapon, team, (0.0, 60.0)).rooted(),
            Fighter::new("gunner_gun", 1 - team, (0.0, -20.0)).passive(),
        ];
        let f = fight(Game::of_rays()?, Spot::Lake(0.0, 0.0, 14), &who, false, 240)?;
        println!("{weapon} of {team}: {} shots", f.shots(0).len());
        ensure!(
            !f.shots(0).is_empty() && !f.hurts(1).is_empty(),
            "{weapon} of {team} does not shoot"
        );
    }
    Ok(())
}

/// Told on the bed to attack one on land that is in range, a unit does not
/// stop there, where its gun is under the water: it comes out and shoots.
#[test]
fn a_unit_told_to_attack_comes_out_of_the_water_to_shoot() -> Result<()> {
    for told in [true, false] {
        let who = [
            Fighter::new("amphibian_gun", 0, (0.0, 120.0)),
            Fighter::new("gunner_gun", 1, (0.0, -20.0)).passive(),
        ];
        let f = fight_with(
            Game::of_rays()?,
            Spot::Lake(0.0, 0.0, 150),
            &who,
            false,
            900,
            &mut |seen| match seen.ticks.len() {
                1 if told => vec![Order::Target(0, 1, false)],
                1 => vec![Order::Attack(0, (0.0, -60.0))],
                _ => Vec::new(),
            },
        )?;
        let first = f.shots(0).first().map(|s| s.0);
        println!(
            "told {told}: first shot {first:?}, from {:?}",
            first.map(|k| f.ticks[k][0].at)
        );
        ensure!(f.ticks[10][0].arms.muted(0), "it starts under the water");
        ensure!(
            first.is_some_and(|k| !f.ticks[k][0].arms.muted(0)) && !f.hurts(1).is_empty(),
            "told {told}: it shoots once it is out: {first:?}"
        );
    }
    Ok(())
}

/// On the bed the Amphibian and the frog fight with their torpedoes, where they
/// stand, told to attack and on an attack-move, which stops in range of an
/// enemy as one on land does; on land these stay where they are.
#[test]
fn amphibians_fight_on_the_bed_with_torpedoes() -> Result<()> {
    const TORPEDOES: usize = 2;
    let mut wrong = Vec::new();
    for team in [0, 1] {
        for how in ["stands", "told", "attack-move", "on land"] {
            let y = if how == "on land" { -20.0 } else { 110.0 };
            let who = [
                Fighter::new("amphibian_gun", team, (-70.0, y)),
                Fighter::new("amphibian_gun", 1 - team, (70.0, y)).passive(),
            ];
            let game = Game::new()?;
            let f = fight_with(game, Spot::Lake(0.0, 0.0, 150), &who, false, 420, &mut |seen| match (
                seen.ticks.len(),
                how,
            ) {
                (1, "told") => vec![Order::Target(0, 1, false)],
                (1, "attack-move") => vec![Order::Attack(0, (70.0, y))],
                _ => Vec::new(),
            })?;
            let (gun, torpedoes) = (f.shots(0).len(), f.shots_of(0, TORPEDOES).len());
            let hits = f.hurts(1).len();
            let strayed = (0..f.ticks.len()).map(|k| f.strayed(0, k)).fold(0.0, f32::max);
            println!("{team} {how}: {gun} of its gun, {torpedoes} torpedoes, {hits} hits, {strayed} m on");
            let wet = how != "on land";
            if (torpedoes > 1) != wet || (gun > 0) == wet || hits == 0 || strayed > 20.0 {
                wrong.push((team, how, gun, torpedoes, hits, strayed));
            }
        }
    }
    ensure!(wrong.is_empty(), "{wrong:?}");
    Ok(())
}

/// How long a rocket steers follows from its weapon's range: one of any speed,
/// that gathers it slowly or climbs first, gets to a target near the end of it.
#[test]
fn rockets_reach_as_far_as_their_range() -> Result<()> {
    for (k, phases) in [
        serde_json::json!([{"speed": 15.0, "turn_rate": 2.0}]),
        serde_json::json!([{"speed": 120.0, "turn_rate": 2.0}]),
        serde_json::json!([{"speed": 5.0, "time": 0.5}, {"speed": 40.0, "accel": 8.0, "turn_rate": 2.0}]),
        serde_json::json!([{"speed": 10.0, "time": 0.5}, {"speed": 60.0, "accel": 20.0, "turn_rate": 2.0}]),
        serde_json::json!([{"speed": 25.0, "turn_rate": 2.0, "height": 25.0}]),
    ]
    .into_iter()
    .enumerate()
    {
        let game = Game::with_weapons(&format!("rockets_far_{k}"), |w| {
            rockets(
                w,
                phases.clone(),
                serde_json::json!({"damage": 10, "range": 180.0, "reload": 2.0}),
            )
        })?;
        let who = [
            Fighter::new("heavy_gun", 0, (-88.0, 0.0)).rooted(),
            Fighter::new("gunner_gun", 1, (88.0, 0.0)).passive(),
        ];
        let f = fight(game, Spot::Level(0.0, 0.0), &who, false, 900)?;
        let (over, hurts) = (f.flights().len(), f.hurts(1).len());
        println!("{phases}: {over} flew, {hurts} hit");
        ensure!(hurts >= 3 && hurts + 1 >= over, "{phases}: {over} flew, {hurts} hit");
    }
    Ok(())
}

/// A target that runs from a slow rocket gets away: the rocket goes no further
/// than its weapon reaches, and falls.
#[test]
fn rockets_fall_past_their_range() -> Result<()> {
    let game = Game::with_weapons("rockets_outrun", |w| {
        rockets(
            w,
            serde_json::json!([{"speed": 22.0, "turn_rate": 2.0, "gravity": 20.0}]),
            serde_json::json!({"damage": 20, "range": 100.0}),
        )
    })?;
    let who = [
        Fighter::new("heavy_gun", 0, (-120.0, 0.0)).rooted().passive(),
        Fighter::new("gunner_gun", 1, (-80.0, 0.0)).passive(),
    ];
    let f = fight_with(
        game,
        Spot::Level(0.0, 0.0),
        &who,
        false,
        450,
        &mut |seen| match seen.ticks.len() {
            0 => vec![Order::Move(1, (140.0, 0.0))],
            15 => vec![Order::Stance(0, Stance::AT_WILL, Stance::HOLD_POSITION)],
            _ => Vec::new(),
        },
    )?;
    let far: Vec<f32> = f.flights().iter().map(|f| f.1[0] - f.0[0]).collect();
    println!("hurt at {:?}, flew {far:?}", f.hurts(1));
    // Its range, what it has over for a turn it need not make, and its fall.
    ensure!(
        !far.is_empty() && f.hurts(1).is_empty() && far.iter().all(|x| (100.0..145.0).contains(x)),
        "{far:?}, hurt at {:?}",
        f.hurts(1)
    );
    Ok(())
}

/// A depth charge that comes down beside its target goes off in time as it
/// sinks; with a fuse, sooner: as it passes it.
#[test]
fn depth_charges_go_off_by_their_fuse_or_in_time() -> Result<()> {
    let mut hurts = Vec::new();
    for fuse in [5.0, 0.0] {
        let game = Game::with_weapons(&format!("charge_{}", fuse as u32), |w| {
            let phases = serde_json::json!([
                {"speed": 60.0, "gravity": 20.0},
                {"medium": "water", "gravity": 12.0, "drag": 4.0, "fuse": fuse, "time": 2.5}
            ]);
            // Into the water short of the target.
            let extra = serde_json::json!({"damage": 40, "range": 170.0, "throw": 106.0, "targets": ["underwater"]});
            rockets(w, phases, extra);
        })?;
        let who = [
            Fighter::new("heavy_gun", 0, (0.0, 0.0)).rooted(),
            Fighter::new("amphibian_gun", 1, (0.0, 110.0)).passive(),
        ];
        let f = fight(game, Spot::Lake(0.0, 0.0, 150), &who, false, 300)?;
        let bed = f.flights().iter().map(|f| f.1[1]).fold(f32::MAX, f32::min);
        let mut lasts: BTreeMap<u64, usize> = BTreeMap::new();
        f.aloft
            .iter()
            .flat_map(|now| now.keys())
            .for_each(|&e| *lasts.entry(e).or_default() += 1);
        let ends: Vec<_> = f.flights().iter().map(|x| [x.1[1], x.1[2] - f.middle[1]]).collect();
        println!(
            "fuse {fuse}: {:?} at {ends:?} (low {bed}), {:?}",
            f.hurts(1),
            lasts.values()
        );
        hurts.push((f.hurts(1), lasts.values().copied().collect::<Vec<_>>(), ends));
    }
    // The first to leave is whole: how long it lasted.
    let (beside, timed) = (&hurts[0], &hurts[1]);
    ensure!(
        beside.0.len() >= 3 && timed.0.len() >= 3 && beside.1[0] + 10 < timed.1[0],
        "its fuse sets it off sooner: {hurts:?}"
    );
    // 2.5 s after it came into the water, above the bed.
    ensure!(
        timed.2.iter().all(|e| *e == timed.2[0]) && timed.2[0][0] > beside.2[0][0] - 4.0,
        "in time: {timed:?}"
    );
    Ok(())
}

/// A slot that gave up on one behind a hill spares those that will die as any
/// other does: of two in the open, each dead of one shell, the second shell is
/// for the second, while the first flies.
#[test]
fn a_wary_gun_spares_the_doomed() -> Result<()> {
    let game = Game::with_weapons("shells_wary", |w| {
        shells(w);
        let gun = &mut w["weapons"]["heavy_gun"];
        gun["damage"] = serde_json::json!(400);
        gun["reload"] = serde_json::json!(0.5);
        gun["explosion"]["radius"] = serde_json::json!(0.0);
        // Fast and flat: not over the hill.
        gun["speed"] = serde_json::json!(130.0);
        gun["gravity"] = serde_json::json!(5.0);
    })?;
    let who = [
        Fighter::new("heavy_gun", 0, (-65.0, 0.0)).rooted(),
        Fighter::new("scout_gun", 1, (65.0, 0.0)).passive(),
        Fighter::new("gunner_gun", 1, (-65.0, 145.0)).passive(),
        Fighter::new("gunner_gun", 1, (-85.0, 155.0)).passive(),
    ];
    let f = fight(game, Spot::Level(14.0, 45.0), &who, false, ticks_of(PATIENCE) + 200)?;
    let gave_up = f.when(0, |f| f.arms.given_up_until[0] != 0);
    let to: Vec<(usize, usize)> = f
        .shots(0)
        .iter()
        .map(|s| {
            (
                s.0,
                f.who
                    .iter()
                    .position(|&e| e == f.ticks[s.0][0].arms.target[0].0)
                    .unwrap(),
            )
        })
        .collect();
    let dead = [2, 3].map(|k| f.when(k, |x| x.health == 0));
    println!("gave up {gave_up:?}, fired at {to:?}, dead {dead:?}");
    ensure!(
        gave_up.is_some_and(|g| to.first().is_some_and(|t| t.0 > g)),
        "{gave_up:?} {to:?}"
    );
    ensure!(
        to.len() >= 2 && to[0].1 == 2 && to[1].1 == 3 && dead[0].is_some_and(|d| to[1].0 < d),
        "fired at {to:?}, dead {dead:?}"
    );
    Ok(())
}

/// A gun blocked at the nearest enemy gives up on it in time though rockets
/// come by meanwhile, and it shoots at those.
#[test]
fn rockets_do_not_keep_a_gun_at_a_hidden_enemy() -> Result<()> {
    let game = Game::with_weapons("rockets_by", |w| {
        shells(w);
        w["weapons"]["heavy_gun"]["range"] = serde_json::json!(0.0);
        w["weapons"]["heavy_mg"]["range"] = serde_json::json!(160.0);
        w["weapons"]["amphibian_gun"]["range"] = serde_json::json!(0.0);
        for (k, v) in [("range", 300.0), ("damage", 5.0), ("reload", 3.0)] {
            w["weapons"]["amphibian_rockets"][k] = match k {
                "damage" => serde_json::json!(v as u32),
                _ => serde_json::json!(v),
            };
        }
    })?;
    let who = [
        Fighter::new("heavy_gun", 0, (-65.0, 0.0)).rooted(),
        // Behind the hill, and out of the gun's range.
        Fighter::new("scout_gun", 1, (65.0, 0.0)).passive(),
        Fighter::new("amphibian_gun", 1, (-85.0, 175.0)).rooted(),
    ];
    let f = fight(game, Spot::Level(14.0, 45.0), &who, false, 6 * ticks_of(PATIENCE))?;
    let slot = |k: usize| &f.ticks[k][0].arms;
    let blocked = (0..f.ticks.len()).find(|&k| slot(k).blocked[1] == blocked::GROUND);
    let gave_up = (0..f.ticks.len()).find(|&k| slot(k).given_up[ae_sdk::weapons::GIVEN_UP].0 == f.who[1]);
    let turns = (1..f.ticks.len())
        .filter(|&k| slot(k).at_shot(1) && !slot(k - 1).at_shot(1))
        .count();
    // The clock stands while it shoots at a rocket, however long that takes.
    let waited = blocked
        .zip(gave_up)
        .map(|(b, g)| (b..g).filter(|&k| !slot(k).at_shot(1)).count());
    println!("blocked {blocked:?}, gave up {gave_up:?} after {waited:?} at no rocket, turned to {turns} rockets");
    ensure!(
        turns >= 2 && waited.is_some_and(|w| w.abs_diff(ticks_of(PATIENCE)) <= 15),
        "blocked {blocked:?}, gave up {gave_up:?} after {waited:?}, {turns} rockets"
    );
    Ok(())
}

/// A machine gun whose cannon has nothing to shoot at raises the arm both
/// fire from before it shoots: the sim knows where the hand is only while the
/// script holds the arm. The arm goes down when the enemy is dead.
#[test]
fn a_second_gun_raises_the_arm_before_it_shoots() -> Result<()> {
    let game = Game::with_weapons("second_gun", |w| {
        w["weapons"]["heavy_gun"]["range"] = serde_json::json!(0.0);
    })?;
    let who = [
        Fighter::new("heavy_gun", 0, (-50.0, 0.0)).rooted(),
        Fighter::new("gunner_gun", 1, (50.0, 0.0)).passive(),
    ];
    let f = fight(game, Spot::Level(0.0, 0.0), &who, false, 600)?;
    let shots = |k: usize| f.ticks[k][0].arms.shots[1];
    let fired: Vec<usize> = (1..f.ticks.len()).filter(|&k| shots(k) != shots(k - 1)).collect();
    let down = fired.iter().filter(|&&k| !f.ticks[k][0].up).count();
    let dead = f.when(1, |x| x.health == 0);
    println!(
        "{} shots from tick {:?}, {down} with the arm down; dead {dead:?}",
        fired.len(),
        fired.first()
    );
    ensure!(
        fired.len() > 10 && down == 0,
        "{down} of {} shots with the arm down",
        fired.len()
    );
    ensure!(
        dead.is_some() && !f.last(0).up,
        "dead {dead:?}, the arm is up: {}",
        f.last(0).up
    );
    Ok(())
}

/// An attack-move goes on past an enemy its gun does not pick.
#[test]
fn an_attack_order_goes_past_what_its_gun_does_not_pick() -> Result<()> {
    for picks in ["air", "ground"] {
        let game = Game::with_weapons(&format!("picks_{picks}"), |w| {
            of_rays(w);
            w["weapons"]["heavy_mg"]["range"] = serde_json::json!(0.0);
            w["weapons"]["heavy_gun"]["targets"] = serde_json::json!([picks]);
            w["weapons"]["heavy_gun"]["damage"] = serde_json::json!(4);
        })?;
        let who = [
            Fighter::new("heavy_gun", 0, (-100.0, 0.0)),
            Fighter::new("gunner_gun", 1, (100.0, 0.0)).passive(),
        ];
        let f = fight(game, Spot::Level(0.0, 0.0), &who, true, 500)?;
        let gone = f.strayed(0, f.ticks.len() - 1);
        println!("picks {picks}: went {gone} m, {} shots", f.shots(0).len());
        match picks {
            "ground" => ensure!(gone < 20.0 && !f.shots(0).is_empty(), "it stops and shoots: {gone} m"),
            _ => ensure!(gone > 50.0 && f.shots(0).is_empty(), "it goes on: {gone} m"),
        }
    }
    Ok(())
}

/// The fighters a [`fight`]'s fighter 0 fired at, by index, in order.
fn fired_at(f: &Fight) -> Vec<usize> {
    let whom = |k: usize| f.ticks[k][0].arms.target[0].0;
    let of = |e: u64| f.who.iter().position(|&w| w == e).unwrap_or(usize::MAX);
    f.shots(0).iter().map(|s| of(whom(s.0))).collect()
}

/// Told to attack an enemy out of range, past a nearer one, a unit that holds
/// its fire goes after it and shoots at it alone, also when it walks off; then
/// at the next it was told to. An order to attack an ally, or one that is
/// dead, changes nothing. The same at 4 workers.
#[test]
fn a_unit_goes_after_the_one_it_is_told_to_attack() -> Result<()> {
    let who = [
        Fighter::new("scout_gun", 0, (-110.0, 0.0)).passive(),
        Fighter::new("gunner_gun", 1, (-10.0, 60.0)).passive(),
        Fighter::new("gunner_gun", 1, (100.0, 0.0)).passive(),
        Fighter::new("scout_gun", 0, (-110.0, 30.0)).passive(),
    ];
    let run = |workers: usize| {
        let game = Game {
            workers,
            ..Game::of_rays()?
        };
        fight_with(game, Spot::Level(0.0, 0.0), &who, false, 900, &mut |seen| {
            let mut out = Vec::new();
            match seen.ticks.len() {
                0 => out.extend([Order::Target(0, 2, false), Order::Target(0, 1, true)]),
                20 => out.push(Order::Target(0, 3, false)),
                30 => out.push(Order::Move(2, (150.0, 60.0))),
                _ => {}
            }
            // Its body lies there for a while.
            if seen.ticks.len() > 1 {
                let dead = |t: &Vec<Frame>| t[2].health == 0;
                let n = seen.ticks.len();
                if dead(&seen.ticks[n - 1]) && !dead(&seen.ticks[n - 2]) {
                    out.push(Order::Target(0, 2, false));
                }
            }
            out
        })
    };
    let f = run(1)?;
    let to = fired_at(&f);
    let dead = [1, 2].map(|k| f.when(k, |x| x.health == 0));
    println!("fired at {to:?}, dead {dead:?}, strayed {}", f.strayed(0, 899));
    ensure!(to.first() == Some(&2) && to.is_sorted_by(|a, b| a >= b), "{to:?}");
    ensure!(to.last() == Some(&1), "then the other: {to:?}");
    ensure!(matches!(dead, [Some(a), Some(b)] if b < a), "{dead:?}");
    ensure!(f.last(3).health == f.start[3].health, "no ally is hurt");
    ensure!(
        apart(f.ticks[880][0].at, f.last(0).at) < 0.5,
        "with nothing left to do it stands"
    );
    let f4 = run(4)?;
    ensure!(f.ticks == f4.ticks, "1 and 4 workers differ");
    Ok(())
}

/// A spec of `kind` at `(x, y)` (from the middle), `options` set.
fn spec(kind: u32, options: u32, (x, y): (f32, f32)) -> ae_bot::Spec {
    ae_bot::Spec {
        kind,
        options,
        x,
        y,
        ..ae_bot::Spec::default()
    }
}

/// An allyteam's six starting units told to move along a line drawn across
/// their way stand on it, one at each of six places spread evenly from end
/// to end, in the order they stood in (their ways do not cross); the order
/// names four of them in itself and two in a part. The same at 4 workers.
#[test]
fn a_line_order_stands_its_units_along_the_line() -> Result<()> {
    let kinds = [
        "scout_gun",
        "gunner_gun",
        "heavy_gun",
        "scout_gun",
        "amphibian_gun",
        "gunner_gun",
    ];
    let who: Vec<Fighter> = (kinds.iter().enumerate())
        .map(|(k, w)| Fighter::new(w, 0, (-80.0, -40.0 + 16.0 * k as f32)).passive())
        .collect();
    let run = |workers: usize| {
        let game = Game {
            workers,
            ..Game::new()?
        };
        fight_with(
            game,
            Spot::Level(0.0, 0.0),
            &who,
            false,
            600,
            &mut |seen| match seen.ticks.len() {
                0 => vec![Order::Give(
                    (0..6).collect(),
                    spec(ae_bot::MOVE, ae_bot::options::LINE, (0.0, 0.0)),
                    vec![(0.0, -50.0), (0.0, 50.0)],
                )],
                _ => Vec::new(),
            },
        )
    };
    let f = run(1)?;
    let m = f.middle;
    let ends: Vec<[f32; 2]> = (0..6)
        .map(|k| [f.last(k).at[0] - m[0], f.last(k).at[1] - m[1]])
        .collect();
    println!("they stand at {ends:?}");
    for (k, e) in ends.iter().enumerate() {
        let slot = -50.0 + 20.0 * k as f32;
        ensure!(
            e[0].abs() < 3.0 && (e[1] - slot).abs() < 3.0,
            "unit {k} at {e:?}, not at its place (0, {slot})"
        );
    }
    let f4 = run(4)?;
    ensure!(f.ticks == f4.ticks, "1 and 4 workers differ");
    Ok(())
}

/// A single unit told to move along a drawn line follows it: its points
/// become its waypoints, it passes the corner and ends at the line's end.
#[test]
fn a_single_unit_follows_its_drawn_line() -> Result<()> {
    let who = [Fighter::new("scout_gun", 0, (-80.0, -60.0)).passive()];
    let line = vec![(-80.0, -60.0), (-80.0, 60.0), (80.0, 60.0)];
    let f = fight_with(
        Game::new()?,
        Spot::Level(0.0, 0.0),
        &who,
        false,
        900,
        &mut |seen| match seen.ticks.len() {
            0 => vec![Order::Give(
                vec![0],
                spec(ae_bot::MOVE, ae_bot::options::LINE, (0.0, 0.0)),
                line.clone(),
            )],
            _ => Vec::new(),
        },
    )?;
    let m = f.middle;
    let corner = [m[0] - 80.0, m[1] + 60.0];
    let closest = f.ticks.iter().map(|t| apart(t[0].at, corner)).fold(f32::MAX, f32::min);
    let (len, ..) = f.ticks[0][0].queue;
    let end = f.last(0).at;
    println!(
        "{len} waypoints; passed {closest} m from the corner; ends {:?} from the middle, queue {:?}",
        [end[0] - m[0], end[1] - m[1]],
        f.last(0).queue
    );
    ensure!(len == 2, "the line's points after the first are its waypoints: {len}");
    ensure!(closest < 8.0, "it went by the corner: {closest} m off");
    ensure!(
        apart(f.last(0).at, [m[0] + 80.0, m[1] + 60.0]) < 6.0,
        "it ends at the line's end"
    );
    Ok(())
}

/// Queued moves: the unit goes on to the next point before it stops at the
/// first (within a few metres of it); a move inserted at the front goes
/// first and the queue resumes after it; a second Shift-click on a queued
/// point removes it.
#[test]
fn queued_points_are_cut_inserted_in_front_and_toggled() -> Result<()> {
    use ae_bot::options::{APPEND, FRONT, TOGGLE};
    let who = [Fighter::new("scout_gun", 0, (-100.0, 0.0)).passive()];
    let f = fight_with(Game::new()?, Spot::Level(0.0, 0.0), &who, false, 900, &mut |seen| {
        let give = |kind, options, at| Order::Give(vec![0], spec(kind, options, at), Vec::new());
        match seen.ticks.len() {
            0 => vec![
                give(ae_bot::MOVE, 0, (0.0, 0.0)),
                give(ae_bot::MOVE, APPEND, (100.0, 0.0)),
                give(ae_bot::MOVE, APPEND, (100.0, 80.0)),
                // The same point again: off the queue.
                give(ae_bot::MOVE, APPEND | TOGGLE, (100.0, 81.0)),
            ],
            1 => vec![give(ae_bot::MOVE, FRONT, (-100.0, 60.0))],
            _ => Vec::new(),
        }
    })?;
    let m = f.middle;
    let heads: Vec<(usize, (u32, [f32; 2]))> = {
        let mut out: Vec<(usize, (u32, [f32; 2]))> = Vec::new();
        for (k, t) in f.ticks.iter().enumerate() {
            let (len, _, _, at) = t[0].queue;
            let head = (len, [at[0] - m[0], at[1] - m[1]]);
            if out.last().is_none_or(|l| l.1 != head) {
                out.push((k, head));
            }
        }
        out
    };
    println!("heads {heads:?}");
    let points: Vec<[f32; 2]> = heads.iter().filter(|h| h.1.0 > 0).map(|h| h.1.1).collect();
    ensure!(
        points == [[0.0, 0.0], [-100.0, 60.0], [0.0, 0.0], [100.0, 0.0]],
        "toggled off, then the front one first, then on: {points:?}"
    );
    ensure!(
        heads[1].1.0 == 3,
        "the toggled point is gone, the inserted one came: {heads:?}"
    );
    // It left (0, 0) for (100, 0) a few metres short of it.
    let on = heads.iter().find(|h| h.1.1 == [100.0, 0.0]).unwrap().0;
    let short = apart(f.ticks[on][0].at, [m[0], m[1]]);
    ensure!(short > 0.5 && short < 7.0, "on {short} m from the point");
    ensure!(apart(f.last(0).at, [m[0] + 100.0, m[1]]) < 4.0);
    Ok(())
}

/// A patrol goes back and forth between where the unit stood and its point,
/// the queue's two entries turning round.
#[test]
fn a_patrol_goes_back_and_forth() -> Result<()> {
    let who = [Fighter::new("scout_gun", 0, (-60.0, 0.0)).passive()];
    let f = fight_with(
        Game::new()?,
        Spot::Level(0.0, 0.0),
        &who,
        false,
        1500,
        &mut |seen| match seen.ticks.len() {
            0 => vec![Order::Give(vec![0], spec(ae_bot::PATROL, 0, (60.0, 0.0)), Vec::new())],
            _ => Vec::new(),
        },
    )?;
    let m = f.middle;
    // Each time it comes near an end.
    let mut ends = Vec::new();
    for t in &f.ticks {
        let x = t[0].at[0] - m[0];
        let end = if x > 50.0 {
            1
        } else if x < -50.0 {
            -1
        } else {
            0
        };
        if end != 0 && ends.last() != Some(&end) {
            ends.push(end);
        }
    }
    println!("ends {ends:?}");
    ensure!(ends.len() >= 4, "back and forth: {ends:?}");
    ensure!(f.ticks.iter().all(|t| t[0].queue.0 == 2), "always both points");
    Ok(())
}

/// A guard follows the unit it guards, and attacks the enemy that shoots at
/// that one.
#[test]
fn a_guard_follows_its_unit_and_attacks_its_attacker() -> Result<()> {
    let who = [
        Fighter::new("scout_gun", 0, (-120.0, 0.0)).passive(),
        Fighter::new("scout_gun", 0, (-100.0, 0.0)).passive(),
        Fighter::new("gunner_gun", 1, (120.0, 120.0)).passive(),
    ];
    let f = fight_with(
        Game::of_rays()?,
        Spot::Level(0.0, 0.0),
        &who,
        false,
        1200,
        &mut |seen| {
            let mut guard = spec(ae_bot::GUARD, 0, (0.0, 0.0));
            guard.target = 1;
            match seen.ticks.len() {
                0 => vec![Order::Give(vec![0], guard, Vec::new()), Order::Move(1, (60.0, 0.0))],
                // The enemy shoots, at what is in range.
                300 => vec![Order::Stance(2, Stance::AT_WILL, 0)],
                _ => Vec::new(),
            }
        },
    )?;
    let near = f.ticks[250][0].at;
    let ward = f.ticks[250][1].at;
    println!(
        "at 250 the guard is {} m from its unit; fired at {:?}",
        apart(near, ward),
        fired_at(&f)
    );
    ensure!(apart(near, ward) < 20.0, "it followed");
    let hit = f.hurts(1);
    ensure!(
        !hit.is_empty() || f.last(2).health == 0,
        "the enemy shot at the guarded unit"
    );
    ensure!(fired_at(&f).contains(&2), "the guard shot back: {:?}", fired_at(&f));
    Ok(())
}

/// An area attack shoots at the enemies in its circle, one after the other,
/// and at none outside it; with none left in it the queue is empty.
#[test]
fn an_area_attack_takes_the_enemies_in_its_circle() -> Result<()> {
    let who = [
        Fighter::new("scout_gun", 0, (-120.0, 0.0)).passive(),
        Fighter::new("gunner_gun", 1, (60.0, -10.0)).passive(),
        Fighter::new("gunner_gun", 1, (60.0, 10.0)).passive(),
        Fighter::new("heavy_gun", 1, (-40.0, 40.0)).passive(),
    ];
    let f = fight_with(
        Game::of_rays()?,
        Spot::Level(0.0, 0.0),
        &who,
        false,
        1500,
        &mut |seen| {
            let mut area = spec(ae_bot::AREA, 0, (60.0, 0.0));
            area.radius = 30.0;
            match seen.ticks.len() {
                0 => vec![Order::Give(vec![0], area, Vec::new())],
                _ => Vec::new(),
            }
        },
    )?;
    let to = fired_at(&f);
    let dead = [1, 2, 3].map(|k| f.when(k, |x| x.health == 0));
    println!("fired at {to:?}, dead {dead:?}");
    ensure!(to.contains(&1) && to.contains(&2) && !to.contains(&3), "{to:?}");
    ensure!(dead[0].is_some() && dead[1].is_some() && dead[2].is_none(), "{dead:?}");
    ensure!(f.last(0).queue.0 == 0, "done");
    Ok(())
}

/// A fight engages the enemy near its way, chases it while it stays near
/// the way, lets it go once it runs off, and goes back to its way and on
/// to its point.
#[test]
fn a_fight_keeps_to_its_way() -> Result<()> {
    let who = [
        Fighter::new("scout_gun", 0, (-120.0, 0.0)),
        Fighter::new("heavy_gun", 1, (0.0, 200.0)).passive(),
    ];
    let f = fight_with(
        Game::of_rays()?,
        Spot::Level(0.0, 0.0),
        &who,
        false,
        2400,
        &mut |seen| {
            match seen.ticks.len() {
                0 => vec![Order::Attack(0, (120.0, 0.0))],
                // It runs.
                60 => vec![Order::Move(1, (0.0, 700.0))],
                _ => Vec::new(),
            }
        },
    )?;
    let m = f.middle;
    let off = f.ticks.iter().map(|t| (t[0].at[1] - m[1]).abs()).fold(0.0f32, f32::max);
    let states: Vec<u32> = {
        let mut out: Vec<u32> = Vec::new();
        for t in &f.ticks {
            if out.last() != Some(&t[0].queue.1) {
                out.push(t[0].queue.1);
            }
        }
        out
    };
    println!(
        "states {states:?}, at most {off} m off its way, ends {:?}",
        f.last(0).at
    );
    ensure!(states.contains(&3), "it chased: {states:?}");
    ensure!(off < 280.0, "not past its leash: {off} m");
    ensure!(
        apart(f.last(0).at, [m[0] + 120.0, m[1]]) < 6.0,
        "it went on to its point"
    );
    Ok(())
}

/// Told to shoot at the ground a unit goes within range of the point, stops
/// and shoots at it, whoever stands elsewhere and whatever its stance: a
/// shell hurts the enemy it lands by and digs. With another command behind
/// it, it goes on after a while. The same at 4 workers.
#[test]
fn a_unit_shoots_at_the_ground_it_is_told_to() -> Result<()> {
    let who = [
        Fighter::new("heavy_gun", 0, (-140.0, 0.0)).passive(),
        // By the point, and nearer the shooter.
        Fighter::new("scout_gun", 1, (93.0, 0.0)).passive(),
        Fighter::new("gunner_gun", 1, (30.0, 90.0)).passive(),
    ];
    let run = |workers: usize| {
        let game = Game {
            workers,
            ..Game::new()?
        };
        fight_with(
            game,
            Spot::Level(0.0, 0.0),
            &who,
            false,
            900,
            &mut |seen| match seen.ticks.len() {
                0 => vec![
                    Order::Give(vec![0], spec(ae_bot::GROUND, 0, (90.0, 0.0)), Vec::new()),
                    Order::Give(
                        vec![0],
                        spec(ae_bot::MOVE, ae_bot::options::APPEND, (-140.0, 40.0)),
                        Vec::new(),
                    ),
                ],
                _ => Vec::new(),
            },
        )
    };
    let f = run(1)?;
    let m = f.middle;
    let shots = f.shots(0);
    let at = |k: usize| apart(f.ticks[k][0].at, [m[0] + 90.0, m[1]]);
    println!(
        "{} shots from {:?} m; hurt {:?}; dug {} m; ends {:?}",
        shots.len(),
        shots.iter().map(|s| at(s.0)).collect::<Vec<_>>(),
        f.hurts(1),
        f.dug,
        f.last(0).at
    );
    ensure!(shots.len() >= 3 && shots.iter().all(|s| at(s.0) <= 220.0));
    ensure!(
        shots.iter().all(|s| f.ticks[s.0][0].arms.target[0].0 == 0),
        "at the ground, at nobody"
    );
    ensure!(
        !f.hurts(1).is_empty() && f.hurts(2).is_empty(),
        "the blast hurts who is by it"
    );
    ensure!(f.dug > 0.1, "the shells dig: {} m", f.dug);
    ensure!(
        f.last(0).queue.0 == 0 && apart(f.last(0).at, [m[0] - 140.0, m[1] + 40.0]) < 6.0,
        "then it goes on"
    );
    let f4 = run(4)?;
    ensure!(f.ticks == f4.ticks, "1 and 4 workers differ");
    Ok(())
}

/// Every kind of unit can shoot at the ground, and goes on until it is told
/// otherwise; stopped, it has no target.
#[test]
fn every_gun_shoots_at_the_ground_until_told_to_stop() -> Result<()> {
    let guns = ["scout_gun", "gunner_gun", "heavy_gun", "amphibian_gun"];
    let who: Vec<Fighter> = (guns.iter().enumerate())
        .map(|(k, w)| Fighter::new(w, 0, (-100.0, -30.0 + 20.0 * k as f32)).passive())
        .collect();
    let f = fight_with(
        Game::new()?,
        Spot::Level(0.0, 0.0),
        &who,
        false,
        700,
        &mut |seen| match seen.ticks.len() {
            0 => vec![Order::Give(
                (0..4).collect(),
                spec(ae_bot::GROUND, 0, (40.0, 0.0)),
                Vec::new(),
            )],
            600 => vec![Order::Give(
                (0..4).collect(),
                spec(ae_bot::STOP, 0, (0.0, 0.0)),
                Vec::new(),
            )],
            _ => Vec::new(),
        },
    )?;
    for (k, gun) in guns.iter().enumerate() {
        let shots = f.shots(k);
        let late = shots.iter().filter(|s| (400..600).contains(&s.0)).count();
        let beam = f.ticks[500][k].arms.beam_on(0, f.ticks.len() as u64);
        println!("{gun}: {} shots, {late} late, beam {beam}", shots.len());
        ensure!(late > 0, "{gun} goes on: {shots:?}");
        ensure!(f.ticks[599][k].arms.target_kind[0] == ae_sdk::weapons::target::POINT);
        ensure!(
            f.last(k).arms.target_kind[0] == ae_sdk::weapons::target::NONE,
            "{gun} stops"
        );
        ensure!(f.last(k).queue.0 == 0);
    }
    Ok(())
}

/// A heavy that attacks a scout keeps out of its reach: as the scout closes in
/// it backs off, shooting, and no further than its leash; one that holds its
/// position stands. A scout, which outranges nobody, does not back off.
#[test]
fn a_unit_backs_off_from_what_it_outranges() -> Result<()> {
    let run = |rooted: bool, workers: usize| {
        let big = Fighter::new("heavy_gun", 0, (60.0, 0.0));
        let who = [
            if rooted { big.rooted() } else { big },
            Fighter::new("scout_gun", 1, (-140.0, 0.0)).passive(),
        ];
        let game = Game {
            workers,
            ..Game::with_weapons("kite", |w| {
                w["weapons"]["heavy_gun"]["damage"] = serde_json::json!(4);
                w["weapons"]["heavy_mg"]["range"] = serde_json::json!(0.0);
                // One pushed out of its range it would go after.
                w["weapons"]["heavy_gun"]["explosion"]["impulse"] = serde_json::json!(0.0);
            })?
        };
        fight_with(
            game,
            Spot::Level(0.0, 0.0),
            &who,
            false,
            700,
            &mut |seen| match seen.ticks.len() {
                0 => vec![Order::Target(0, 1, false)],
                // It comes nearer, slowly: a bit at a time.
                100 => vec![Order::Move(1, (-90.0, 0.0))],
                250 => vec![Order::Move(1, (-60.0, 0.0))],
                _ => Vec::new(),
            },
        )
    };
    let f = run(false, 1)?;
    let gap = |f: &Fight, k: usize| apart(f.ticks[k][0].at, f.ticks[k][1].at);
    let gaps: Vec<f32> = (0..700).step_by(50).map(|k| gap(&f, k)).collect();
    let backs: Vec<usize> = (0..700).filter(|&k| f.ticks[k][0].queue.1 == 8).collect();
    let shot = f.shots(0).iter().filter(|s| f.ticks[s.0][0].queue.1 == 8).count();
    println!(
        "gaps {gaps:?}; backing {} ticks, {shot} shots meanwhile; strayed {}",
        backs.len(),
        f.strayed(0, 699)
    );
    ensure!(!backs.is_empty() && shot > 0, "it backs off, shooting");
    ensure!(
        gap(&f, 240) > 165.0,
        "out of the scout's reach again: {} m",
        gap(&f, 240)
    );
    ensure!(f.strayed(0, 699) < 95.0, "on its leash: {} m", f.strayed(0, 699));
    let held = run(true, 1)?;
    ensure!(
        held.strayed(0, 699) < 1.0 && gap(&held, 699) < 130.0,
        "holding its position it stands: strayed {} m, {} m apart; the scout at {:?}",
        held.strayed(0, 699),
        gap(&held, 699),
        (240..700)
            .step_by(20)
            .map(|k| held.ticks[k][1].at[0] - held.middle[0])
            .collect::<Vec<_>>()
    );
    let f4 = run(false, 4)?;
    ensure!(f.ticks == f4.ticks, "1 and 4 workers differ");
    Ok(())
}

/// A fighting unit backs off too, and goes on to its point once the enemy is
/// dead.
#[test]
fn a_fight_backs_off_and_goes_on() -> Result<()> {
    let who = [
        Fighter::new("gunner_gun", 0, (120.0, 0.0)),
        Fighter::new("scout_gun", 1, (-100.0, 0.0)).passive(),
    ];
    let f = fight_with(
        Game::new()?,
        Spot::Level(0.0, 0.0),
        &who,
        false,
        1500,
        &mut |seen| match seen.ticks.len() {
            0 => vec![Order::Attack(0, (-120.0, 0.0)), Order::Move(1, (40.0, 0.0))],
            _ => Vec::new(),
        },
    )?;
    let m = f.middle;
    let dead = f.when(1, |x| x.health == 0);
    let backs = (0..f.ticks.len()).filter(|&k| f.ticks[k][0].queue.1 == 8).count();
    println!("dead {dead:?}, backing {backs} ticks, ends {:?}", f.last(0).at);
    ensure!(backs > 0 && dead.is_some());
    ensure!(apart(f.last(0).at, [m[0] - 120.0, m[1]]) < 6.0, "on to its point");
    Ok(())
}

/// Told to attack one behind a hill a unit goes where its line is clear, not
/// for an enemy in the open; one that holds its position gives up, and shoots
/// once the other steps into the open.
#[test]
fn a_unit_told_to_attack_a_hidden_one_finds_a_place() -> Result<()> {
    let who = [
        Fighter::new("scout_gun", 0, (-65.0, 0.0)),
        Fighter::new("scout_gun", 1, (65.0, 0.0)).passive(),
        Fighter::new("gunner_gun", 1, (-65.0, 90.0)).passive(),
    ];
    let told = |n: usize| (n == 0).then_some(Order::Target(0, 1, false));
    let f = fight_with(
        Game::of_rays()?,
        Spot::Level(9.0, 45.0),
        &who,
        false,
        400,
        &mut |seen| told(seen.ticks.len()).into_iter().collect(),
    )?;
    let to = fired_at(&f);
    let (shots, went) = (f.shots(0), f.when(0, |f| f.seek != 0));
    println!("went at {went:?}, fired at {to:?}, the first {:?}", shots.first());
    let hits = to.iter().take_while(|&&k| k == 1).count();
    ensure!(went.is_some() && hits > 0 && shots[0].1 == outcome::TARGET, "{to:?}");
    ensure!(f.strayed(0, shots[0].0) > 10.0 && f.when(1, |x| x.health == 0).is_some());

    let out = ticks_of(PATIENCE) + 60;
    let who = [who[0].rooted().passive(), who[1], who[2]];
    let f = fight_with(
        Game::of_rays()?,
        Spot::Level(9.0, 45.0),
        &who,
        false,
        out + 300,
        &mut |seen| match seen.ticks.len() {
            n if n == out => vec![Order::Move(1, (40.0, 90.0))],
            n => told(n).into_iter().collect(),
        },
    )?;
    let gave_up = f.when(0, |f| f.arms.given_up_until[0] != 0);
    let (to, shots) = (fired_at(&f), f.shots(0));
    println!("gave up at {gave_up:?}, fired at {to:?} from {:?}", shots.first());
    ensure!(gave_up.is_some_and(|g| g < out), "{gave_up:?}");
    ensure!(!to.is_empty() && to.iter().all(|&k| k == 1), "{to:?}");
    ensure!(
        shots[0].0 > out && shots[0].0 < gave_up.unwrap() + ticks_of(GIVE_UP_FOR) - 60,
        "before its time, in the open: {shots:?}"
    );
    ensure!(f.strayed(0, out + 299) < 2.0, "it holds its position");
    Ok(())
}

/// Of a group told to attack one enemy all get in range, also those whose
/// places in it are not: a wide unit among them spreads them out.
#[test]
fn all_of_a_group_get_at_the_one_it_attacks() -> Result<()> {
    const RANGE: f32 = 14.0;
    let game = Game::with_weapons("told_group", |w| {
        for gun in [
            "scout_gun",
            "heavy_gun",
            "heavy_mg",
            "gunner_gun",
            "amphibian_gun",
            "amphibian_rockets",
        ] {
            let gun = &mut w["weapons"][gun];
            (gun["range"], gun["damage"]) = (serde_json::json!(RANGE), serde_json::json!(1));
            gun["reload"] = serde_json::json!(5.0);
        }
    })?;
    let mut who = vec![
        Fighter::new("gunner_gun", 1, (70.0, 0.0)).passive(),
        Fighter::new("heavy_gun", 0, (-60.0, 0.0)).passive(),
    ];
    for (gun, at) in [
        ("scout_gun", (-80.0, -20.0)),
        ("scout_gun", (-80.0, 20.0)),
        ("gunner_gun", (-100.0, -10.0)),
        ("gunner_gun", (-100.0, 10.0)),
        ("amphibian_gun", (-120.0, 0.0)),
    ] {
        who.push(Fighter::new(gun, 0, at).passive());
    }
    let f = fight_with(game, Spot::Level(0.0, 0.0), &who, false, 900, &mut |seen| {
        let first = seen.ticks.is_empty();
        (1..who.len())
            .filter(|_| first)
            .map(|k| Order::Target(k, 0, false))
            .collect()
    })?;
    let got: Vec<Option<usize>> = (1..who.len())
        .map(|k| f.ticks.iter().position(|t| apart(t[k].at, t[0].at) <= RANGE))
        .collect();
    println!("in range at {got:?}");
    ensure!(f.last(0).health > 0, "it lives on");
    ensure!(got.iter().all(Option::is_some), "{got:?}");
    Ok(())
}

/// Told to attack one out in a lake, out of its gun's reach from the shore,
/// a unit goes as near as it can and then on to the next it was told to.
#[test]
fn an_attack_on_one_it_cannot_get_near_ends() -> Result<()> {
    let game = Game::with_weapons("told_afloat", |w| {
        let gun = &mut w["weapons"]["scout_gun"];
        gun["range"] = serde_json::json!(40.0);
        gun["targets"] = serde_json::json!(["ground", "surface"]);
    })?;
    let who = [
        Fighter::new("scout_gun", 0, (0.0, -30.0)).passive(),
        Fighter::new("amphibian_gun", 1, (0.0, 80.0)).passive(),
        Fighter::new("gunner_gun", 1, (90.0, -30.0)).passive(),
    ];
    let f = fight_with(
        game,
        // (Deep for it, and the other stands out of it.)
        Spot::Lake(0.0, 0.0, 60),
        &who,
        false,
        900,
        &mut |seen| match seen.ticks.len() {
            0 => vec![Order::Target(0, 1, false), Order::Target(0, 2, true)],
            _ => Vec::new(),
        },
    )?;
    let south = f
        .ticks
        .iter()
        .map(|t| t[0].at[1] - f.middle[1])
        .fold(f32::MIN, f32::max);
    let to = fired_at(&f);
    println!("{south} m south, fired at {to:?} from {:?}", f.shots(0).first());
    ensure!(south > 5.0, "it goes to the shore: {south}");
    ensure!(!to.is_empty() && to.iter().all(|&k| k == 2), "then the next: {to:?}");
    Ok(())
}

/// The one a unit is told to attack is shot at again while a shell that would
/// kill it flies, which may miss; with a rocket on its way that cannot miss,
/// the next shot is for another, or, with none by its stance, for it.
#[test]
fn an_ordered_target_is_left_only_to_certain_death() -> Result<()> {
    for (rocket, health, fire, second) in [
        (false, 0, Stance::AT_WILL, 1),
        (true, 0, Stance::AT_WILL, 2),
        (true, 0, Stance::HOLD, 1),
        // One that can be shot down is not certain.
        (true, 20, Stance::AT_WILL, 1),
    ] {
        let name = if rocket { "told_rockets" } else { "told_shells" };
        let game = Game::with_weapons(&format!("{name}_{health}"), |w| {
            match rocket {
                true => rockets(
                    w,
                    serde_json::json!([{"speed": 60.0, "turn_rate": 3.0}]),
                    serde_json::json!({"health": health}),
                ),
                false => shells(w),
            }
            let gun = &mut w["weapons"]["heavy_gun"];
            (gun["damage"], gun["reload"]) = (serde_json::json!(400), serde_json::json!(0.5));
            gun["explosion"]["radius"] = serde_json::json!(0.0);
        })?;
        let who = [
            Fighter {
                fire,
                ..Fighter::new("heavy_gun", 0, (-90.0, 0.0)).rooted()
            },
            Fighter::new("gunner_gun", 1, (70.0, 0.0)).passive(),
            Fighter::new("gunner_gun", 1, (95.0, 20.0)).passive(),
        ];
        let f = fight_with(
            game,
            Spot::Level(0.0, 0.0),
            &who,
            false,
            150,
            &mut |seen| match seen.ticks.len() {
                0 => vec![Order::Target(0, 1, false)],
                _ => Vec::new(),
            },
        )?;
        let (to, dead) = (fired_at(&f), f.when(1, |x| x.health == 0));
        println!(
            "rocket {rocket}, stance {fire}: fired at {to:?} in {:?}, dead {dead:?}",
            f.shots(0)
        );
        ensure!(to.len() >= 2 && to[..2] == [1, second], "{to:?}");
        ensure!(dead.is_some_and(|d| f.shots(0)[1].0 < d), "fired while the first flew");
    }
    Ok(())
}

/// Rockets with `health` are shot down by a gun that picks projectiles, or by
/// a rocket sent to meet them; the same rockets hit where no one does.
#[test]
fn rockets_are_shot_down() -> Result<()> {
    for by in ["nothing", "gun", "rocket", "shell"] {
        let game = Game::with_weapons(&format!("intercept_{by}"), |w| {
            rockets(
                w,
                serde_json::json!([{"speed": 50.0, "turn_rate": 2.0}]),
                serde_json::json!({"damage": 30, "health": 20}),
            );
            let guard = &mut w["weapons"]["amphibian_gun"];
            guard["range"] = serde_json::json!(120.0);
            // (Some make it another family, whose shots have none.)
            guard["trace"] = serde_json::Value::Null;
            match by {
                "gun" => {
                    guard["targets"] = serde_json::json!(["projectile"]);
                    guard["damage"] = serde_json::json!(8);
                    guard["reload"] = serde_json::json!(0.1);
                }
                "rocket" => {
                    guard["targets"] = serde_json::json!(["projectile"]);
                    guard["family"] = serde_json::json!("projectile");
                    guard["damage"] = serde_json::json!(20);
                    guard["reload"] = serde_json::json!(0.5);
                    guard["phases"] = serde_json::json!([{"speed": 90.0, "turn_rate": 6.0, "fuse": 3.0}]);
                    guard["explosion"]["radius"] = serde_json::json!(3.0);
                    guard["explosion"]["edge"] = serde_json::json!(1.0);
                }
                // Straight, at where the rocket will be: it must touch it.
                "shell" => {
                    guard["targets"] = serde_json::json!(["projectile"]);
                    guard["family"] = serde_json::json!("projectile");
                    guard["damage"] = serde_json::json!(20);
                    guard["reload"] = serde_json::json!(0.2);
                    guard["speed"] = serde_json::json!(250.0);
                }
                _ => guard["targets"] = serde_json::json!(["air"]),
            }
        })?
        .with_own_bases();
        // The rockets go across the last one's line of fire.
        let (target, guard) = match by {
            "shell" => ((10.0, 0.0), (30.0, 70.0)),
            _ => ((90.0, 0.0), (80.0, 15.0)),
        };
        let who = [
            Fighter::new("heavy_gun", 0, (-100.0, 0.0)).rooted(),
            Fighter::new("gunner_gun", 1, target).passive(),
            Fighter::new("amphibian_gun", 1, guard).rooted(),
        ];
        let f = fight(game, Spot::Level(0.0, 0.0), &who, false, 300)?;
        let (shots, hurts) = (f.shots(0), f.hurts(1).len() + f.hurts(2).len());
        let ends: Vec<_> = f.flights().iter().map(|f| f.1).collect();
        println!(
            "{by}: {} shots, {hurts} hits, the guard's {:?}; ends {ends:?}",
            shots.len(),
            f.shots(2)
        );
        ensure!(shots.len() >= 8, "{shots:?}");
        match by {
            "nothing" => ensure!(hurts >= 4, "{by}: {hurts} hits"),
            // One in three is by before the gun has turned to it: 2 to 4 of
            // the 10, by centimetres in where the fighters come to stand.
            "shell" => ensure!(hurts <= 4 && !f.shots(2).is_empty(), "{by}: {hurts} hits"),
            _ => ensure!(hurts == 0 && !f.shots(2).is_empty(), "{by}: {hurts} hits"),
        }
    }
    Ok(())
}

/// With the content's own rockets and machine guns: no rocket is gone before
/// the first bolt fired at it can have got there, and it goes off where it
/// was, in the air. (It prints how many get through one gun and two.)
#[test]
fn bolts_take_their_time_to_shoot_a_rocket_down() -> Result<()> {
    let data = |file: &str| -> Result<serde_json::Value> { Ok(serde_json::from_slice(&Game::new()?.vfs.read(file)?)?) };
    let drawn = data("data/effects.json")?["pieces"]["gun_bolt"]["layers"][0]["line"]["speed"].as_f64();
    let flown = data("data/weapons.json")?["weapons"]["heavy_mg"]["intercept"]["speed"].as_f64();
    ensure!(
        flown.is_some() && flown == drawn,
        "a bolt is drawn at {drawn:?} m/s, flies at {flown:?}"
    );
    let bolt = flown.unwrap() as f32;
    for guns in [1, 2] {
        let game = Game::with_weapons(&format!("bolts_{guns}"), |w| {
            for gun in ["heavy_gun", "amphibian_gun"] {
                w["weapons"][gun]["range"] = serde_json::json!(0.0);
            }
            // So that the fight goes on.
            w["weapons"]["amphibian_rockets"]["damage"] = serde_json::json!(1);
            // The second gun: there is one Heavy.
            w["weapons"]["scout_gun"] = w["weapons"]["heavy_mg"].clone();
        })?
        .with_own_bases();
        let mut who = vec![Fighter::new("amphibian_gun", 1, (-110.0, 0.0)).rooted()];
        let armed = [("heavy_gun", -7.0), ("scout_gun", 7.0)];
        who.extend((armed[..guns].iter()).map(|&(gun, y)| Fighter::new(gun, 0, (110.0, y)).rooted()));
        let f = fight(game, Spot::Level(0.0, 0.0), &who, false, 3600)?;
        // Each rocket's last tick aloft and place then, and the first shot at
        // it: the tick, and how far off it was.
        let from = f.start[0].at;
        let mut rockets: BTreeMap<u64, (usize, [f32; 3])> = BTreeMap::new();
        let mut shot_at: BTreeMap<u64, (usize, f32)> = BTreeMap::new();
        for (k, aloft) in f.aloft.iter().enumerate() {
            for (&e, &at) in aloft {
                if rockets.contains_key(&e) || apart([at[0], at[2]], from) < 12.0 {
                    rockets.insert(e, (k, at));
                }
            }
            for gun in 1..=guns {
                let (now, was) = (&f.ticks[k][gun], &f.ticks[k.max(1) - 1][gun]);
                // The Heavy's second.
                let slot = usize::from(gun == 1);
                let e = now.arms.target[slot].0;
                if now.arms.shots[slot] != was.arms.shots[slot]
                    && now.arms.at_shot(slot)
                    && let Some(at) = aloft.get(&e)
                {
                    shot_at.entry(e).or_insert((k, apart([at[0], at[2]], now.at)));
                }
            }
        }
        rockets.retain(|_, (last, _)| *last + 1 < f.aloft.len());
        // One that gets there ends at one of them.
        let got = |at: &[f32; 3]| (1..=guns).any(|g| apart([at[0], at[2]], f.start[g].at) < 9.0);
        let past = rockets.values().filter(|(_, at)| got(at)).count();
        let (mut soonest, mut lowest) = (f32::MAX, f32::MAX);
        for (e, (last, at)) in rockets.iter().filter(|(_, (_, at))| !got(at)) {
            let &(fired, off) = shot_at.get(e).context("a rocket is gone and nothing shot at it")?;
            // (It comes nearer meanwhile, by at most 80 m/s.)
            let least = off / (bolt + 80.0) / TICK_SECONDS;
            let took = (last + 1 - fired) as f32;
            soonest = soonest.min(took - least);
            ensure!(
                took + 1.0 >= least,
                "{off} m off at tick {fired}, gone after {took} ticks at {at:?}: a bolt takes {least}"
            );
            // (It flew on for a tick; the ground is level.)
            let near = |p: &&[f32; 3]| apart([p[0], p[2]], [at[0], at[2]]) < 4.0;
            let air = f.air[last + 1].iter().find(near);
            let up = air.with_context(|| format!("nothing in the air where one was shot down, {at:?}"))?[1];
            lowest = lowest.min(up);
        }
        // Any hit takes 1 off each it reaches.
        let hit: BTreeSet<usize> = (1..=guns).flat_map(|g| f.hurts(g)).map(|h| h.0).collect();
        println!(
            "{guns} guns: {past} of {} rockets end at one, {} hits; the soonest gone {soonest} ticks after a bolt could be there, the lowest {lowest} m up",
            rockets.len(),
            hit.len()
        );
        ensure!(rockets.len() >= 20 && shot_at.len() >= 20, "{} rockets", rockets.len());
        ensure!(lowest > 3.0, "one went off {lowest} m up");
    }
    Ok(())
}

/// A shell hurts those beside the one it meets, less.
#[test]
fn shells_splash() -> Result<()> {
    let who = [
        Fighter::new("heavy_gun", 0, (-60.0, 0.0)).rooted(),
        Fighter::new("gunner_gun", 1, (60.0, -6.0)).passive(),
        Fighter::new("gunner_gun", 1, (60.0, 6.0)).passive(),
    ];
    let game = Game::with_weapons("shells_wide", |w| {
        shells(w);
        w["weapons"]["heavy_gun"]["explosion"]["radius"] = serde_json::json!(30.0);
    })?;
    let f = fight(game, Spot::Level(0.0, 0.0), &who, false, 120)?;
    let (a, b) = (f.hurts(1), f.hurts(2));
    println!("{a:?} {b:?}");
    let Some((a, b)) = a.first().zip(b.first()) else {
        anyhow::bail!("both are hurt: {a:?} {b:?}");
    };
    let (most, least) = (a.1.max(b.1), a.1.min(b.1));
    ensure!(a.0 == b.0 && most == 57 && (1..57).contains(&least), "{a:?} {b:?}");
    Ok(())
}

/// A unit that dies hurts and pushes those near it, its own side's too, once;
/// not one farther off than its blast reaches. A shell pushes what it hits.
#[test]
fn a_death_hurts_and_pushes_those_near() -> Result<()> {
    let who = [
        Fighter::new("heavy_gun", 0, (-60.0, 0.0)).passive(),
        Fighter::new("scout_gun", 1, (60.0, 0.0)).passive().rooted(),
        Fighter::new("gunner_gun", 1, (60.0, 8.0)).passive().rooted(),
        Fighter::new("gunner_gun", 1, (60.0, 40.0)).passive().rooted(),
    ];
    let run = |workers: usize, damage: u32, impulse: f32| -> Result<Fight> {
        let mut game = Game::with_weapons(&format!("death_blast_{workers}_{damage}"), |w| {
            of_rays(w);
            let gun = &mut w["weapons"]["heavy_gun"];
            gun["damage"] = serde_json::json!(damage);
            gun["explosion"]["radius"] = serde_json::json!(0.0);
            gun["explosion"]["impulse"] = serde_json::json!(impulse);
            let death = &mut w["weapons"]["unit_death"];
            death["damage"] = serde_json::json!(42);
            death["explosion"]["radius"] = serde_json::json!(12.0);
            death["explosion"]["edge"] = serde_json::json!(0.5);
            death["explosion"]["impulse"] = serde_json::json!(10.0);
        })?;
        game.workers = workers;
        fight_with(
            game,
            Spot::Level(0.0, 0.0),
            &who,
            false,
            300,
            &mut |f| match f.ticks.is_empty() {
                true => vec![Order::Target(0, 1, false)],
                false => Vec::new(),
            },
        )
    };
    let far = |f: &Fight, k: usize, from: usize| {
        let at = f.ticks[from][k].at;
        (from..(from + 30).min(f.ticks.len()))
            .map(|t| apart(f.ticks[t][k].at, at))
            .fold(0.0, f32::max)
    };

    let f = run(1, 900, 0.0)?;
    let dead = f.when(1, |f| f.health == 0).expect("it dies");
    let hurts = f.hurts(2);
    println!("dead at {dead}: {hurts:?}, pushed {} m", far(&f, 2, dead));
    // Its script blows it up in the tick after the one that killed it; 42 with
    // some lost on the way, less 3 of armour.
    ensure!(
        hurts.len() == 1 && hurts[0].0 == dead + 1,
        "once, right away: {hurts:?}"
    );
    ensure!((19..40).contains(&hurts[0].1), "{hurts:?}");
    ensure!((0.5..8.0).contains(&far(&f, 2, dead)), "pushed {} m", far(&f, 2, dead));
    let (was, now) = (f.ticks[dead][2].at, f.ticks[dead + 8][2].at);
    let from = f.ticks[dead][1].at;
    ensure!(apart(now, from) > apart(was, from), "away from it: {was:?} to {now:?}");
    ensure!(f.hurts(3).is_empty() && far(&f, 3, dead) < 0.1, "out of its reach");
    let g = run(4, 900, 0.0)?;
    ensure!(
        g.hurts(2) == hurts && g.last(2).at == f.last(2).at,
        "the same on 4 workers"
    );

    let f = run(1, 20, 6.0)?;
    let hit = f.hurts(1).first().expect("it is hit").0;
    println!("hit at {hit}, pushed {} m", far(&f, 1, hit));
    ensure!((0.5..8.0).contains(&far(&f, 1, hit)), "pushed {} m", far(&f, 1, hit));
    ensure!(f.ticks[hit + 5][1].at[0] > f.ticks[hit][1].at[0], "away from the gun");
    Ok(())
}

/// The higher over the ground a shell goes off, the less it digs, and none
/// from its blast's radius up.
#[test]
fn a_burst_in_the_air_digs_less() -> Result<()> {
    // They all meet the target's chest, as high every time.
    let who = [
        Fighter::new("heavy_gun", 0, (-60.0, 0.0)).passive(),
        Fighter::new("gunner_gun", 1, (0.0, 0.0)).passive().rooted(),
    ];
    let dug = |radius: f32| -> Result<f32> {
        let game = Game::with_weapons(&format!("air_burst_{radius}"), |w| {
            of_rays(w);
            let gun = &mut w["weapons"]["heavy_gun"];
            (gun["damage"], gun["target_only"]) = (serde_json::json!(4), serde_json::json!(true));
            let x = &mut gun["explosion"];
            (x["radius"], x["impulse"]) = (serde_json::json!(radius), serde_json::json!(0.0));
            x["crater"]["depth"] = serde_json::json!(1.0);
            w["weapons"]["heavy_mg"]["range"] = serde_json::json!(1.0);
        })?;
        let f = fight_with(
            game,
            Spot::Level(0.0, 0.0),
            &who,
            false,
            90,
            &mut |f| match f.ticks.is_empty() {
                true => vec![Order::Target(0, 1, false)],
                false => Vec::new(),
            },
        )?;
        ensure!(!f.hurts(1).is_empty(), "it is hit");
        Ok(f.dug)
    };
    let (none, some, most) = (dug(1.0)?, dug(8.0)?, dug(100.0)?);
    println!("dug {none} m, {some} m, {most} m");
    ensure!(none == 0.0 && 0.0 < some && some < most, "{none} {some} {most}");
    Ok(())
}

/// A shell ends where it comes down, however high its spread sent it: none
/// vanishes in the air.
#[test]
fn shells_fly_till_they_land() -> Result<()> {
    let who = [
        Fighter::new("heavy_gun", 0, (-20.0, 0.0)).rooted(),
        Fighter::new("gunner_gun", 1, (20.0, 0.0)).passive(),
    ];
    let game = Game::with_weapons("shells_up", |w| {
        shells(w);
        w["weapons"]["heavy_gun"]["spread_v"] = serde_json::json!(0.5);
        w["weapons"]["heavy_gun"]["damage"] = serde_json::json!(4);
        w["weapons"]["heavy_gun"]["reload"] = serde_json::json!(0.2);
    })?;
    let f = fight(game, Spot::Level(0.0, 0.0), &who, false, 600)?;
    let mut top = 0.0f32;
    for now in &f.aloft {
        top = now.values().fold(top, |t, at| t.max(at[1]));
    }
    let flights = f.flights();
    println!("{} flights from {} m, up to {top} m", flights.len(), flights[0].0[1]);
    ensure!(
        flights.len() >= 10 && top > flights[0].0[1] + 25.0,
        "some go high: {top} m"
    );
    for (from, to) in flights {
        // A tick's fall at 60 m/s is 2 m.
        ensure!(to[1] < from[1] + 5.0, "from {from:?}, gone at {to:?}");
    }
    Ok(())
}

/// Straight shots of different speeds all get to a target in range.
#[test]
fn slow_straight_shots_reach_their_target() -> Result<()> {
    let who = [
        Fighter::new("heavy_gun", 0, (-90.0, 0.0)).rooted(),
        Fighter::new("gunner_gun", 1, (100.0, 0.0)).passive(),
    ];
    let game = Game::with_weapons("straight", |w| {
        shells(w);
        let gun = &mut w["weapons"]["heavy_gun"];
        gun["gravity"] = serde_json::json!(0.0);
        gun["speed_spread"] = serde_json::json!(0.5);
        gun["damage"] = serde_json::json!(8);
    })?;
    let f = fight(game, Spot::Level(0.0, 0.0), &who, false, 600)?;
    let (shots, hurts) = (f.shots(0), f.hurts(1));
    // The slowest takes 3.8 s.
    let landed = shots.iter().filter(|s| s.0 + 125 < f.ticks.len()).count() as u32;
    // Two may land in one tick.
    let hits = hurts.iter().map(|h| h.1 / 5).sum::<u32>();
    println!("{landed} landed, {hits} hits: {hurts:?}");
    ensure!(landed >= 10 && hits >= landed, "{landed} landed, {hits} hit: {hurts:?}");
    let gaps: BTreeSet<usize> = hurts.windows(2).map(|w| w[1].0 - w[0].0).collect();
    ensure!(gaps.len() >= 4, "their speeds vary: {gaps:?}");
    Ok(())
}

/// A shot slower than its target never meets it: the slot is blocked, and
/// the match goes on.
#[test]
fn shots_slower_than_their_target_are_not_fired() -> Result<()> {
    for (name, gravity) in [("slow_straight", 0.0), ("slow_falling", 0.0005)] {
        let who = [
            Fighter::new("heavy_gun", 0, (-90.0, 0.0)).rooted().passive(),
            Fighter::new("gunner_gun", 1, (0.0, 0.0)).passive(),
        ];
        let game = Game::with_weapons(name, |w| {
            shells(w);
            w["weapons"]["heavy_gun"]["speed"] = serde_json::json!(2.0);
            w["weapons"]["heavy_gun"]["gravity"] = serde_json::json!(gravity);
        })?;
        let f = fight_with(
            game,
            Spot::Level(0.0, 0.0),
            &who,
            false,
            150,
            &mut |seen| match seen.ticks.len() {
                0 => vec![Order::Move(1, (150.0, 0.0))],
                45 => vec![Order::Stance(0, Stance::AT_WILL, Stance::HOLD_POSITION)],
                _ => Vec::new(),
            },
        )?;
        let blocked = f.when(0, |x| x.arms.blocked[0] == blocked::REACH);
        println!("{name}: blocked at {blocked:?}, shots {:?}", f.shots(0));
        ensure!(
            blocked.is_some_and(|b| f.shots(0).iter().all(|s| s.0 > b + 30)),
            "{name}: {blocked:?}, {:?}",
            f.shots(0)
        );
    }
    Ok(())
}

/// A blocked gun of shells that has to keep turning after its target still
/// looks again, and fires soon after the target comes out from behind a hill.
#[test]
fn a_blocked_shell_gun_looks_again_while_it_turns() -> Result<()> {
    let who = [
        Fighter::new("heavy_gun", 0, (-44.0, 0.0)).rooted().passive(),
        Fighter::new("scout_gun", 1, (36.0, -44.0)).passive(),
    ];
    let f = fight_with(
        Game::with_weapons("shells", shells)?.with_own_bases(),
        Spot::Level(20.0, 40.0),
        &who,
        false,
        150,
        &mut |seen| match seen.ticks.len() {
            0 => vec![
                Order::Move(1, (36.0, 150.0)),
                Order::Stance(0, Stance::AT_WILL, Stance::HOLD_POSITION),
            ],
            _ => Vec::new(),
        },
    )?;
    let blocked = f.when(0, |x| x.arms.blocked[0] == blocked::GROUND);
    let fires = f.shots(0).first().map(|s| s.0);
    let at = |k: Option<usize>| k.map(|k| f.ticks[k][1].at[1] - f.middle[1]);
    println!("blocked {blocked:?} {:?}, fires {fires:?} {:?}", at(blocked), at(fires));
    // 27 to 36 m south, by where in its wait the target comes out (seen over
    // ten starts of the target).
    ensure!(
        blocked.is_some_and(|b| b < 30) && at(fires).is_some_and(|y| y < 37.0),
        "blocked {blocked:?}, fires {fires:?} {:?}",
        at(fires)
    );
    Ok(())
}

/// On return fire, a shell whose shooter died while it flew does not take the
/// unit off an attacker that lives.
#[test]
fn a_dead_shooters_shell_does_not_end_return_fire() -> Result<()> {
    let mut who = [
        Fighter::new("heavy_gun", 0, (60.0, 0.0)).rooted(),
        Fighter::new("scout_gun", 1, (100.0, -60.0)).rooted(),
        Fighter::new("heavy_gun", 1, (-80.0, 0.0)).rooted().passive(),
        Fighter::new("gunner_gun", 0, (-80.0, 145.0)).rooted().passive(),
    ];
    who[0].fire = Stance::RETURN;
    let game = Game::with_weapons("shells_return", |w| {
        shells(w);
        for (gun, k, v) in [
            ("heavy_gun", "damage", 4.0),
            ("scout_gun", "damage", 4.0),
            ("scout_gun", "reload", 2.0),
            ("gunner_gun", "damage", 5000.0),
            ("gunner_gun", "range", 200.0),
        ] {
            w["weapons"][gun][k] = match k {
                "damage" => serde_json::json!(v as u32),
                _ => serde_json::json!(v),
            };
        }
    })?;
    // The far one turns and fires at about 110; its killer takes 44 ticks.
    let f = fight_with(
        game,
        Spot::Level(0.0, 0.0),
        &who,
        false,
        300,
        &mut |seen| match seen.ticks.len() {
            60 => vec![Order::Stance(2, Stance::AT_WILL, Stance::HOLD_POSITION)],
            80 => vec![Order::Stance(3, Stance::AT_WILL, Stance::HOLD_POSITION)],
            _ => Vec::new(),
        },
    )?;
    let fired = f.shots(2).first().map(|s| s.0);
    let dead = f.when(2, |x| x.health == 0);
    let on = |k: usize| f.ticks[k][0].arms.target_kind[0] != 0;
    let hits = f.hurts(0);
    println!("fired {fired:?}, dead {dead:?}, hit at {hits:?}");
    let Some(dead) = dead else {
        anyhow::bail!("the far one lives");
    };
    // Its shell takes 1.4 s; the near one hits every 2 s.
    ensure!(
        fired.is_some_and(|s| hits.iter().any(|h| h.0 > dead && h.0 < s + 50)) && on(dead),
        "its shell lands after it died: {fired:?}, {dead}, {hits:?}"
    );
    let off: Vec<usize> = (dead..f.ticks.len()).filter(|&k| !on(k)).collect();
    ensure!(off.is_empty(), "without a target at {off:?}");
    Ok(())
}

/// An attack-moving unit of flat arcs goes where one clears the hill and hits
/// from there (its looks are more rays than one call to the engine takes).
#[test]
fn a_shelling_unit_finds_a_place() -> Result<()> {
    let who = [
        Fighter::new("heavy_gun", 0, (-80.0, 0.0)),
        Fighter::new("gunner_gun", 1, (80.0, 0.0)).passive(),
    ];
    let f = fight(
        Game::with_weapons("shells", shells)?,
        Spot::Level(22.0, 64.0),
        &who,
        true,
        600,
    )?;
    let (shots, hurt) = (f.shots(0), f.when(1, |x| x.health < f.start[1].health));
    println!("went {:?}, shots {shots:?}, hurt at {hurt:?}", f.seeks(0));
    ensure!(
        f.when(0, |f| f.arms.blocked[0] == blocked::GROUND).is_some() && hurt.is_some(),
        "blocked, then on target: {shots:?}, hurt at {hurt:?}"
    );
    // It comes to rest a little off the place, and looks on from there
    // rather than give up.
    ensure!(
        shots[0].0 < ticks_of(2.0 * PATIENCE) && f.ticks.iter().all(|t| t[0].arms.given_up_until[0] == 0),
        "it gives up where it arrives: {shots:?}"
    );
    Ok(())
}

/// The Gunner's shots hit their target whatever is in between, for 1, every
/// 2 s.
fn through_hills(w: &mut serde_json::Value) {
    of_rays(w);
    let gun = &mut w["weapons"]["gunner_gun"];
    gun["target_only"] = serde_json::json!(true);
    gun["damage"] = serde_json::json!(1);
    gun["reload"] = serde_json::json!(2.0);
}

/// A target given up on that hits the unit is taken again at once; given up
/// on again it is left alone for its time, though it goes on hitting.
#[test]
fn a_target_that_hits_the_unit_is_taken_again_once() -> Result<()> {
    let who = [
        Fighter::new("heavy_gun", 0, (-65.0, 0.0)).rooted(),
        Fighter::new("gunner_gun", 1, (65.0, 0.0)).rooted(),
    ];
    let game = Game::with_weapons("through_hills", through_hills)?;
    let f = fight(game, Spot::Level(9.0, 45.0), &who, false, 900)?;
    // When slot 0 takes the enemy, and when it leaves it.
    let mut turns = Vec::new();
    for (k, w) in f.ticks.windows(2).enumerate() {
        let on = |t: &Vec<Frame>| t[0].arms.target_kind[0] != 0;
        if on(&w[0]) != on(&w[1]) {
            turns.push((k + 1, on(&w[1])));
        }
    }
    println!("{turns:?}");
    let up: Vec<usize> = turns.iter().filter(|t| !t.1).map(|t| t.0).collect();
    let on: Vec<usize> = turns.iter().filter(|t| t.1 && t.0 > up[0]).map(|t| t.0).collect();
    ensure!(up.len() >= 2 && on.len() >= 2, "{turns:?}");
    ensure!(
        on[0] <= up[0] + ticks_of(2.0) + 2,
        "the next hit brings it back: {turns:?}"
    );
    ensure!(
        on[1] >= up[1] + ticks_of(GIVE_UP_FOR) - 2,
        "later hits do not: {turns:?}"
    );
    Ok(())
}

/// On return fire, hits from an attacker the unit gave up on do not take it
/// off one it can shoot.
#[test]
fn a_hidden_attacker_does_not_take_return_fire_off_another() -> Result<()> {
    let mut who = [
        Fighter::new("heavy_gun", 0, (-65.0, 0.0)).rooted(),
        // Through the hill, 1 damage every 0.4 s.
        Fighter::new("gunner_gun", 1, (65.0, 0.0)).rooted(),
        Fighter::new("scout_gun", 1, (-65.0, 120.0)).rooted().passive(),
    ];
    who[0].fire = Stance::RETURN;
    let game = Game::with_weapons("through_hills_often", |w| {
        through_hills(w);
        w["weapons"]["gunner_gun"]["reload"] = serde_json::json!(0.4);
        w["weapons"]["scout_gun"]["damage"] = serde_json::json!(1);
        w["weapons"]["scout_gun"]["reload"] = serde_json::json!(2.0);
        w["weapons"]["heavy_gun"]["damage"] = serde_json::json!(5);
    })?;
    // The one in the open joins in once the hidden one is given up on again.
    let open_from = 2 * ticks_of(PATIENCE) + 60;
    let f = fight_with(
        game,
        Spot::Level(9.0, 45.0),
        &who,
        false,
        700,
        &mut |seen| match seen.ticks.len() == open_from {
            true => vec![Order::Stance(2, Stance::AT_WILL, Stance::HOLD_POSITION)],
            false => Vec::new(),
        },
    )?;
    let shots: Vec<usize> = f.shots(0).iter().map(|s| s.0).filter(|&k| k > open_from).collect();
    println!("shots from {open_from}: {shots:?}");
    // It fires on, every second, until the one it can shoot is dead.
    let dead = f.when(2, |f| f.health == 0);
    ensure!(
        shots.len() >= 4
            && shots.windows(2).all(|w| w[1] - w[0] <= 40)
            && dead.zip(shots.last()).is_some_and(|(d, &s)| d <= s + 40),
        "its fire breaks off: {shots:?}, dead at {dead:?}"
    );
    Ok(())
}

/// A block is of a target that lives: once a friend kills the one behind the
/// hill, the next there gets its own time before it is given up on.
#[test]
fn a_dead_target_ends_its_block() -> Result<()> {
    let who = [
        Fighter::new("heavy_gun", 0, (-65.0, 0.0)).rooted().passive(),
        Fighter::new("scout_gun", 1, (65.0, 0.0)).passive(),
        Fighter::new("gunner_gun", 1, (76.0, 0.0)).passive(),
        // Nearer the first than the second.
        Fighter::new("gunner_gun", 0, (40.0, -70.0)).rooted(),
    ];
    let mut told = (false, false);
    let f = fight_with(
        Game::of_rays()?,
        Spot::Level(9.0, 45.0),
        &who,
        false,
        500,
        &mut |seen| {
            let Some(now) = seen.ticks.last() else {
                return Vec::new();
            };
            let mut orders = Vec::new();
            // Half way to its death fighter 0 starts looking.
            if !told.0 && now[1].health < seen.start[1].health {
                told.0 = true;
                orders.push(Order::Stance(0, Stance::AT_WILL, Stance::HOLD_POSITION));
            }
            if !told.1 && now[1].health == 0 {
                told.1 = true;
                orders.push(Order::Stance(3, Stance::HOLD, Stance::HOLD_POSITION));
            }
            orders
        },
    )?;
    let dead = f.when(1, |f| f.health == 0);
    let blocked_at = f.when(0, |f| f.arms.blocked[0] == blocked::GROUND);
    let gave_up = f.when(0, |f| f.arms.given_up_until[0] != 0);
    println!("blocked at {blocked_at:?}, dead at {dead:?}, gave up at {gave_up:?}");
    let (Some(b), Some(d), Some(g)) = (blocked_at, dead, gave_up) else {
        anyhow::bail!("blocked, dead and given up: {blocked_at:?} {dead:?} {gave_up:?}");
    };
    ensure!(b < d, "blocked by the first before it died");
    ensure!(g >= d + ticks_of(PATIENCE), "the second gets its own {PATIENCE} s");
    Ok(())
}

/// An ally stands between a unit and its target on open ground. A weapon
/// whose shots pass allies fires at once from where it stands. One whose
/// shots hit them never fires through the ally: holding its position it
/// gives up; told to attack it steps aside and hits. The ally is never hurt.
#[test]
fn an_ally_is_in_the_way_only_of_shots_that_would_hit_it() -> Result<()> {
    let hits_allies = |w: &mut serde_json::Value| {
        w["weapons"]["scout_gun"]["collide"] = serde_json::json!(["enemy", "ally", "neutral", "ground"]);
    };
    let who = [
        Fighter::new("scout_gun", 0, (-50.0, 0.0)).rooted(),
        Fighter::new("scout_gun", 1, (50.0, 0.0)).passive(),
        Fighter::new("heavy_gun", 0, (-10.0, 0.0)).passive(),
    ];
    let level = || Spot::Level(0.0, 0.0);
    let ally_unhurt = |f: &Fight| -> Result<()> {
        ensure!(
            f.last(2).health == f.start[2].health,
            "the ally is hurt: {:?}",
            f.last(2)
        );
        Ok(())
    };

    let f = fight(Game::of_rays()?, level(), &who, false, 60)?;
    ally_unhurt(&f)?;
    ensure!(
        f.ticks.iter().all(|t| t[0].arms.blocked[0] == blocked::NONE) && f.last(1).health < f.start[1].health,
        "shots that pass allies are not held: {:?}",
        f.last(0)
    );

    let game = Game::with_weapons("hits_allies", hits_allies)?;
    let f = fight(game, level(), &who, false, ticks_of(PATIENCE) + 90)?;
    ally_unhurt(&f)?;
    ensure!(
        f.when(0, |f| f.arms.blocked[0] == blocked::ALLY).is_some()
            && f.when(0, |f| f.arms.given_up_until[0] != 0).is_some()
            && f.shots(0).is_empty(),
        "it holds its fire for the ally, then gives up: {:?}",
        f.last(0)
    );

    let mut who = who;
    who[0].flags = 0;
    let game = Game::with_weapons("hits_allies", hits_allies)?;
    let f = fight(game, level(), &who, true, 300)?;
    ally_unhurt(&f)?;
    let shots = f.shots(0);
    println!(
        "the first shot {:?}, {} m away",
        shots.first(),
        shots.first().map_or(0.0, |s| f.strayed(0, s.0))
    );
    ensure!(
        f.when(0, |f| f.arms.blocked[0] == blocked::ALLY).is_some()
            && !shots.is_empty()
            && shots.iter().all(|s| s.1 == outcome::TARGET)
            && f.last(1).health < f.start[1].health,
        "it steps aside and hits: {shots:?}"
    );
    Ok(())
}

/// A unit on a bank and an amphibian in the lake. Standing out of the water,
/// the amphibian is hit (its chest is under it). With all of it under the
/// surface neither is a target to the other through it: both hold their fire,
/// and the unit stays where it is.
#[test]
fn the_water_stops_shots_both_ways() -> Result<()> {
    let who = [
        Fighter::new("scout_gun", 0, (0.0, 0.0)),
        Fighter::new("amphibian_gun", 1, (0.0, 0.0)),
    ];
    let mut wading = who;
    wading[1] = wading[1].passive();
    let f = fight(Game::of_rays()?, Spot::Bank(88), &wading, false, 120)?;
    println!(
        "wading: {:?} of {}; aimed at {:?}",
        f.last(1).health,
        f.start[1].health,
        f.ticks[30][0].arms.point(0)
    );
    ensure!(
        f.last(1).health < f.start[1].health && f.shots(0).iter().all(|s| s.1 == outcome::TARGET),
        "what is out of the water is hit: {:?}",
        f.shots(0)
    );
    let f = fight(Game::of_rays()?, Spot::Bank(130), &who, false, 150)?;
    for k in 0..2 {
        ensure!(
            f.when(k, |f| f.arms.target_kind[0] != 0).is_none(),
            "fighter {k} has no target: {:?}",
            f.last(k)
        );
        ensure!(
            f.shots(k).is_empty() && f.last(k).health == f.start[k].health,
            "nothing crosses the surface: {:?}",
            f.last(k)
        );
    }
    ensure!(
        f.strayed(0, f.ticks.len() - 1) < 3.0,
        "no place helps, so it looks for none"
    );
    Ok(())
}

/// A wide spread: some shots miss, and those that meet the ground go off
/// there and dig, blast effects and all.
#[test]
fn spread_shots_miss_and_dig() -> Result<()> {
    let game = Game::with_weapons("wide", |w| {
        of_rays(w);
        for k in ["spread_h", "spread_v"] {
            w["weapons"]["heavy_gun"][k] = serde_json::json!(0.15);
        }
    })?;
    let who = [
        Fighter::new("heavy_gun", 0, (-60.0, 0.0)).rooted(),
        Fighter::new("heavy_gun", 1, (60.0, 0.0)).passive(),
    ];
    let f = fight(game, Spot::Level(0.0, 0.0), &who, false, 600)?;
    let shots = f.shots(0);
    let of = |o: u32| shots.iter().filter(|s| s.1 == o).count();
    println!(
        "{} shots: {} on target, {} on the ground, {} lost; dug {} m",
        shots.len(),
        of(outcome::TARGET),
        of(outcome::GROUND),
        of(outcome::LOST),
        f.dug
    );
    // Its reload is a second: a shot every 30 ticks, not 31.
    let gaps: BTreeSet<usize> = shots.windows(2).map(|w| w[1].0 - w[0].0).collect();
    ensure!(gaps.first() == Some(&30), "a shot a reload: {gaps:?}");
    ensure!(
        of(outcome::GROUND) >= 3 && of(outcome::LOST) >= 1 && of(outcome::TARGET) < shots.len() / 2,
        "0.15 rad is 18 m at 120 m: {shots:?}"
    );
    ensure!(f.dug > 0.0, "shells that meet the ground dig");
    Ok(())
}

/// A weapon file with a value out of its range, or a name no list has, stops
/// the match at its first tick, saying what is wrong; the content's does
/// not.
#[test]
fn bad_weapon_files_stop_the_first_tick() -> Result<()> {
    let first_tick = |name: &str, edit: &dyn Fn(&mut serde_json::Value)| -> Result<()> {
        let game = Game::with_weapons(name, edit)?;
        let mut rt = game.runtime(RuntimeConfig::default(), None)?;
        let mut world = rt.world_for(EXTENT << 24 | UNITS << 40, 1)?;
        rt.tick(&mut world, 1)?;
        Ok(())
    };
    let _turn = turn();
    first_tick("good", &|_| {})?;
    for (k, field, value) in [
        (0, "range", serde_json::json!(100_000.0)),
        (1, "range", serde_json::json!(-1.0)),
        (2, "reload", serde_json::json!(-1.0)),
        (3, "spread_h", serde_json::json!(0.6)),
        (4, "avoid", serde_json::json!(["enemy"])),
        (5, "collide", serde_json::json!(["trees"])),
        // What its path says, and what that does not reach.
        (8, "collide", serde_json::json!(["enemy", "water"])),
        (9, "targets", serde_json::json!(["ground", "underwater"])),
        (6, "homing", serde_json::json!(true)),
        // It lasts.
        (7, "trace", serde_json::json!("explosion")),
    ] {
        let got = first_tick(&format!("bad{k}"), &|w| {
            w["weapons"]["scout_gun"][field] = value.clone()
        });
        ensure!(got.is_err(), "`{field}`: {value} is taken");
    }
    for (k, more) in [
        serde_json::json!({ "duration": 0.0 }),
        serde_json::json!({ "sweep": 0.0 }),
        serde_json::json!({ "sweep": 30.0 }),
        serde_json::json!({ "spread_h": 0.1 }),
        serde_json::json!({ "target_only": true }),
        serde_json::json!({ "targets": ["ground", "projectile"] }),
        serde_json::json!({ "collide": ["enemy", "projectile"] }),
        serde_json::json!({ "speed": 100.0 }),
        serde_json::json!({ "family": "instant" }),
    ]
    .into_iter()
    .enumerate()
    {
        let got = first_tick(&format!("bad_beam{k}"), &|w| beam(w, more.clone()));
        ensure!(got.is_err(), "a beam with {more} is taken");
    }
    first_tick("good_beam", &|w| beam(w, serde_json::json!({})))?;
    // How a gun's shots at shots fly.
    let flies = serde_json::json!({ "speed": 350.0, "near": 1.0 });
    for (k, (gun, field, value)) in [
        (
            "heavy_mg",
            "intercept",
            serde_json::json!({ "speed": 0.0, "near": 1.0 }),
        ),
        (
            "heavy_mg",
            "intercept",
            serde_json::json!({ "speed": 3000.0, "near": 1.0 }),
        ),
        (
            "heavy_mg",
            "intercept",
            serde_json::json!({ "speed": 350.0, "near": 0.0 }),
        ),
        (
            "heavy_mg",
            "intercept",
            serde_json::json!({ "speed": 350.0, "near": 65.0 }),
        ),
        ("heavy_mg", "intercept", serde_json::json!({ "speed": 350.0 })),
        ("heavy_mg", "target_only", serde_json::json!(true)),
        // These pick no shots, or are not instant.
        ("scout_gun", "intercept", flies.clone()),
        ("heavy_gun", "intercept", flies),
    ]
    .into_iter()
    .enumerate()
    {
        let got = first_tick(&format!("bad_intercept{k}"), &|w| {
            w["weapons"][gun][field] = value.clone()
        });
        ensure!(got.is_err(), "`{gun}`'s `{field}`: {value} is taken");
    }
    // A projectile's, in the cannon (its range 220 m).
    let shell = serde_json::json!({ "family": "projectile", "speed": 100.0, "gravity": 20.0 });
    let with = |name: &str, more: serde_json::Value| {
        first_tick(name, &|w| {
            let gun = w["weapons"]["heavy_gun"].as_object_mut().unwrap();
            for k in ["speed", "gravity", "arc", "lead"] {
                gun.remove(k);
            }
            for v in [&shell, &more] {
                gun.extend(v.as_object().unwrap().clone());
            }
        })
    };
    with(
        "good_shell",
        serde_json::json!({ "arc": "auto", "lead": 0.5, "speed_spread": 0.1 }),
    )?;
    for (k, more) in [
        serde_json::json!({ "speed": 0.0 }),
        serde_json::json!({ "speed": 3000.0 }),
        serde_json::json!({ "gravity": -1.0 }),
        serde_json::json!({ "lead": 1.5 }),
        serde_json::json!({ "arc": "flat" }),
        serde_json::json!({ "target_only": true }),
        serde_json::json!({ "speed_spread": 0.6 }),
        // 60² / 20 is 180 m.
        serde_json::json!({ "speed": 60.0 }),
        // 204 km up: past what a ray or a shot may reach.
        serde_json::json!({ "speed": 2000.0, "gravity": 9.81, "arc": "high" }),
        serde_json::json!({ "speed": 2000.0, "gravity": 9.81, "arc": "auto" }),
        serde_json::json!({ "family": "instant" }),
    ]
    .into_iter()
    .enumerate()
    {
        ensure!(with(&format!("bad_shell{k}"), more.clone()).is_err(), "{more} is taken");
    }
    // Phases, in place of its speed and gravity.
    let flies = |name: &str, phases: serde_json::Value, more: serde_json::Value| {
        first_tick(name, &|w| rockets(w, phases.clone(), more.clone()))
    };
    let steers = serde_json::json!({"speed": 60.0, "turn_rate": 2.0});
    let none = serde_json::json!({});
    flies(
        "good_rocket",
        serde_json::json!([{"speed": 20.0, "time": 0.2}, steers]),
        none.clone(),
    )?;
    // The one in the format's description (`data`).
    flies(
        "good_sample",
        serde_json::json!([
            { "speed": 25.0, "time": 0.4 },
            { "speed": 80.0, "accel": 60.0, "turn_rate": 2.0, "height": 25.0, "gravity": 20.0 }
        ]),
        serde_json::json!({ "range": 260.0, "health": 20, "retarget": 60.0 }),
    )?;
    for (k, (phases, more)) in [
        (serde_json::json!([]), none.clone()),
        (serde_json::json!([steers]), serde_json::json!({"speed": 5.0})),
        // How long it flies is the range's to say.
        (
            serde_json::json!([{"speed": 20.0, "turn_rate": 2.0, "fuel": 5.0}]),
            none.clone(),
        ),
        (
            serde_json::json!([{"speed": 20.0, "turn_rate": 2.0, "time": 5.0}]),
            none.clone(),
        ),
        (serde_json::json!([{"speed": 20.0, "time": 5.0}]), none.clone()),
        (
            serde_json::json!([{"speed": 20.0, "turn_rate": 2.0, "drag": 0.5}]),
            none.clone(),
        ),
        (serde_json::json!([{"speed": 20.0, "height": 5.0}]), none.clone()),
        (serde_json::json!([{"speed": 20.0, "drag": 0.5}]), none.clone()),
        (serde_json::json!([{"speed": 20.0, "fuse": 7.0}]), none.clone()),
        // Nothing ends the first.
        (serde_json::json!([{"speed": 20.0}, steers]), none.clone()),
        (
            serde_json::json!([{"speed": 20.0}, {"medium": "water", "gravity": 5.0}]),
            serde_json::json!({"targets": ["ground"]}),
        ),
        (serde_json::json!([steers]), serde_json::json!({"targets": ["birds"]})),
        (serde_json::json!([steers]), serde_json::json!({"retarget": -1.0})),
        // It would swim under its target for good.
        (
            serde_json::json!([{"speed": 20.0}, {"medium": "water", "speed": 20.0, "turn_rate": 2.0}]),
            serde_json::json!({"targets": ["surface"]}),
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let got = flies(&format!("bad_rocket{k}"), phases.clone(), more.clone());
        ensure!(got.is_err(), "{phases} with {more} is taken");
    }
    Ok(())
}

/// `Order`s into a unit's `Queue`: a starting unit holds its place
/// until a move, appended commands queue behind it, the head is popped on arrival, and a
/// stop clears the queue.
#[test]
fn unit_commands_queue_and_advance() -> Result<()> {
    let _turn = turn();
    let game = Game::new()?;
    let mut rt = game.runtime(RuntimeConfig::default(), None)?;
    let mut world = rt.world_for(EXTENT << 24 | UNITS << 40, 1)?;
    let stream = rt.schema.components.iter().find(|c| c.name == "Order").unwrap().id;
    for _ in 0..5 {
        rt.tick(&mut world, 1)?;
    }
    // Queue: kind[32], x[32], y[32], units[32], len, state, ...
    let queue = |rt: &Runtime, w: &ae_sim::runtime::World, e: u64| -> Result<(u32, u32, [f32; 4])> {
        let b = rt
            .rows(w, "Queue")?
            .into_iter()
            .find(|r| r.0 == e)
            .map(|r| r.1)
            .unwrap();
        Ok((decode(&b[640..]), decode(&b[644..]), decode(&b[128..])))
    };
    let unit = rt.rows(&world, "Queue")?[0].0;
    let (len, state, _) = queue(&rt, &world, unit)?;
    ensure!(
        len == 0 && state == 1,
        "a starting unit holds its place: len {len}, state {state}"
    );
    let command = |kind: u32, append: bool, x: f32, y: f32| ae_bot::unit_command(0, stream, unit, kind, append, x, y);
    let (bx, by) = ae_bot::bases(&rt, &world)?.unwrap()[0];
    let mut bundle = TickBundle::new(world.tick);
    // (The unit stands at (bx + 40, by): its first point is 40 m south.)
    bundle.commands = vec![
        command(ae_bot::MOVE, false, bx + 40.0, by + 40.0),
        command(ae_bot::MOVE, true, bx + 600.0, by + 600.0),
        command(ae_bot::FIGHT, true, bx, by),
    ];
    rt.tick_with(&mut world, 1, &bundle)?;
    let (len, state, xs) = queue(&rt, &world, unit)?;
    ensure!(
        len == 3 && state == 2 && xs[..3] == [bx + 40.0, bx + 600.0, bx],
        "replaced, then two appended: len {len}, state {state}, x {xs:?}"
    );
    // A stance (held fire, hold position) leaves the queue as it is.
    let mut bundle = TickBundle::new(world.tick);
    bundle.commands = vec![ae_bot::stance_command(0, stream, unit, 2, 4)];
    rt.tick_with(&mut world, 1, &bundle)?;
    let stance = rt
        .rows(&world, "Stance")?
        .into_iter()
        .find(|r| r.0 == unit)
        .map(|r| r.1)
        .unwrap();
    let (fire, flags): (u32, u32) = (decode(&stance[0..]), decode(&stance[4..]));
    let (len, _, _) = queue(&rt, &world, unit)?;
    ensure!(
        (fire, flags, len) == (2, 4, 3),
        "stance set, queue kept: fire {fire}, flags {flags}, len {len}"
    );
    // 40 m away: arrives, and the queue moves on to the far point.
    let mut advanced = false;
    for _ in 0..300 {
        rt.tick(&mut world, 1)?;
        let (len, _, xs) = queue(&rt, &world, unit)?;
        if len == 2 {
            ensure!(xs[0] == bx + 600.0, "the next head is the far point: {xs:?}");
            advanced = true;
            break;
        }
    }
    ensure!(advanced, "the unit never arrived at its first point");
    let mut bundle = TickBundle::new(world.tick);
    bundle.commands = vec![command(ae_bot::STOP, false, 0.0, 0.0)];
    rt.tick_with(&mut world, 1, &bundle)?;
    let (len, state, _) = queue(&rt, &world, unit)?;
    ensure!(len == 0 && state == 1, "stopped: len {len}, state {state}");
    // Told to stop and then to go in one tick, to the point a unit before it
    // goes to (one group of orders): it goes.
    let rows = rt.rows(&world, "Queue")?;
    let mut mine = Vec::new();
    for (e, _) in rows {
        let team = rt.rows(&world, "Team")?.into_iter().find(|r| r.0 == e).unwrap().1;
        if decode::<u32>(&team) == 0 {
            mine.push(e);
        }
    }
    let (first, second) = (mine[0], mine[1]);
    let go = |e: u64| ae_bot::unit_command(0, stream, e, ae_bot::MOVE, false, bx + 40.0, by + 40.0);
    let mut bundle = TickBundle::new(world.tick);
    bundle.commands = vec![
        go(first),
        ae_bot::unit_command(0, stream, second, ae_bot::STOP, false, 0.0, 0.0),
        go(second),
    ];
    rt.tick_with(&mut world, 1, &bundle)?;
    for _ in 0..900 {
        rt.tick(&mut world, 1)?;
    }
    for e in [first, second] {
        let (len, state, _) = queue(&rt, &world, e)?;
        ensure!(len == 0, "{e:#x} arrives: len {len}, state {state}");
    }
    Ok(())
}

/// The gait clip a unit shows: the top of its two gait layers that is
/// playing (Skirmish's crossfade puts the new clip on layer 1 over layer
/// 0, or under it on layer 0 while layer 1 fades out).
fn gait(l: &Layers) -> u16 {
    match l.playing(1) {
        0 => l.playing(0),
        c => c,
    }
}

/// Allyteam 0's units of the many-unit match, and allyteam 1's few that
/// circle them.
const MANY: u64 = 10_000;
const CIRCLING: u64 = 120;
/// The many-unit match's map side for the bases (inside the 2,048 m map,
/// so the circling units start near the disc).
const MANY_SIDE: u64 = 1600;
const MANY_TICKS: u64 = 600;
/// `games/skirmish`'s `LIE_MS` at 30 Hz: a fallen unit's smoke goes up as
/// it starts to lie, and it is removed `ceil(3000 × 30 / 1000)` ticks later.
const LIE_TICKS: u64 = 90;
/// How far an answered aim's head may point off the asked direction, as
/// the sim sees the head (custom bones over rest locals: clips do not
/// move it): the script answers within 2° (`AIM_COS`).
const ANSWERED_AIM_BOUND: f32 = 2.0;

/// What the many-unit match showed.
#[derive(Clone, Debug, Default, PartialEq)]
struct Many {
    digest: u128,
    answered: u64,
    /// Largest and mean error of an answered aim, degrees.
    worst: f32,
    mean: f32,
    flashes: u64,
    killed: u64,
    /// Fallen units removed, and of those, removed exactly `LIE_TICKS`
    /// after their smoke.
    removed: u64,
    lay_right: u64,
    /// The highest entity index.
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
    let model = &*rig.model;
    let mut chain = vec![rig.muzzle];
    while let Some(p) = model.bones[*chain.last().unwrap()].parent {
        chain.push(p as usize);
    }
    let (mut g, mut r) = (math::IDENTITY, math::IDENTITY);
    for &b in chain.iter().rev() {
        let bone = &model.bones[b];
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
    let n = ae_math::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
    let fl = ae_math::sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
    ae_math::acos(((f[0] * dir[0] + f[1] * dir[1] + f[2] * dir[2]) / (n * fl)).clamp(-1.0, 1.0)).to_degrees()
}

/// Ten thousand units standing in their disc while a few enemies circle
/// it on move orders (`Order` every 45 ticks to a point 30° on
/// around the disc, 100 m out): the units in range take them as targets,
/// aim and fire, the circling ones fire back and die. Checked:
/// * every answered aim's head points along the asked direction, within
///   the bound, from the model, the custom bones and the orientation in
///   the world (computed here, not by the game);
/// * every fallen unit lies `LIE_TICKS` from its smoke to its removal (the
///   death script's `sleep(LIE_MS)` in ticks).
#[test]
fn ten_thousand_units_aim_at_circling_enemies() -> Result<()> {
    let _turn = turn();
    // The fallen lie there, as they leave no wreck.
    let game = Game::new()?.leaving(None)?;
    let mut rigs: BTreeMap<u64, Rig> = BTreeMap::new();
    let param = MANY_SIDE << 24 | MANY << 40 | CIRCLING << 56;
    // At one worker count: that the count changes nothing is the golden bot
    // match's to check (its small ranges split every system too).
    let mut run = |workers: usize| -> Result<Many> {
        let cfg = RuntimeConfig {
            max_workers: workers,
            ..RuntimeConfig::default()
        };
        let fx = FxTap::new(&game.vfs)?;
        let mut rt = game.runtime(cfg, Some(&fx))?;
        let stream = rt.schema.components.iter().find(|c| c.name == "Order").unwrap().id;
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
                    let a = ae_math::atan2(body.y - cy, body.x - cx) + 30f32.to_radians();
                    // 100 m outside the disc's edge.
                    let r = 678.0 + 100.0;
                    bundle.commands.push(ae_bot::unit_command(
                        1,
                        stream,
                        e,
                        ae_bot::MOVE,
                        false,
                        cx + r * ae_math::cos(a),
                        cy + r * ae_math::sin(a),
                    ));
                }
            }
            rt.tick_with(&mut world, workers, &bundle)?;
            let tick = world.tick;
            for (effect, from) in fx.take() {
                if effect == "wreck_smoke" {
                    smoked.insert(from, tick);
                } else if ["muzzle_flash", "laser_muzzle", "rocket_launch"].contains(&effect) {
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
    println!("{MANY} units, {CIRCLING} circling: {four:?}");
    ensure!(
        four.answered > 1000 && four.flashes > 500,
        "the units aimed and fired at the circling ones: {four:?}"
    );
    ensure!(
        four.worst < ANSWERED_AIM_BOUND,
        "an answered aim points {:.2}° off the asked direction (bound {ANSWERED_AIM_BOUND}°)",
        four.worst
    );
    ensure!(
        four.removed > 20 && four.lay_right == four.removed,
        "fallen units lie {LIE_TICKS} ticks after their smoke: {four:?}"
    );
    Ok(())
}

/// The effects that scripts hold on (`Fx` rows with `FX_HELD`), by entity:
/// each one's name, its owner and the tick it started at.
fn held(rt: &Runtime, world: &World, fx: &FxTap) -> Result<BTreeMap<u64, (String, u64, u64)>> {
    let u64_at = |b: &[u8], at: usize| u64::from_le_bytes(b[at..at + 8].try_into().unwrap());
    let u32_at = |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
    Ok((rt.rows(world, "Fx")?.into_iter())
        .filter(|(_, b)| u32_at(b, 64) & 32 != 0)
        .map(|(e, b)| {
            let name = fx.names[u32_at(&b, 56) as usize].clone();
            (e, (name, u64_at(&b, 40), u64_at(&b, 0)))
        })
        .collect())
}

/// In a battle at close quarters the machines that are hurt spark, smoke or
/// burn now and then, and the beasts bleed, their wounds open until they die; the smoke and the fire go out in a
/// while, or as the machine dies, and a wreck's as it breaks; and a building that is destroyed
/// goes in a chain of blasts, still there but dying, before its wreck stands in
/// its place.
#[test]
fn the_hurt_and_the_dying_show_it() -> Result<()> {
    let _turn = turn();
    let lives = |rt: &Runtime, world: &World, e: u64| -> Result<bool> {
        Ok(rt.rows(world, "NavAgent")?.iter().any(|r| r.0 == e))
    };
    let run = |workers: usize| -> Result<(BTreeMap<String, usize>, u128)> {
        let game = Game::new()?;
        let fx = FxTap::new(&game.vfs)?;
        let mut rt = game.runtime(match_config(), Some(&fx))?;
        let mut world = rt.world_for(EXTENT << 24 | 40 << 40, workers)?;
        for _ in 0..3 {
            rt.tick(&mut world, workers)?;
        }
        let u32s = |rt: &Runtime, world: &World, name: &str| -> Result<BTreeMap<u64, u32>> {
            Ok((rt.rows(world, name)?.into_iter())
                .map(|(e, b)| (e, u32::from_le_bytes(b[..4].try_into().unwrap())))
                .collect())
        };
        let teams = u32s(&rt, &world, "Team")?;
        let units: Vec<u64> = rt.rows(&world, "NavAgent")?.into_iter().map(|r| r.0).collect();
        for (i, &id) in units.iter().enumerate() {
            let x = 400.0f32 + teams[&id] as f32 * 100.0 + (i % 4) as f32 * 12.0;
            let y = 400.0f32 + (i % 40 / 4) as f32 * 14.0;
            rt.poke(&mut world, id, "Position", "x", x.to_bits())?;
            rt.poke(&mut world, id, "Position", "y", y.to_bits())?;
            // Every second machine is hurt, and the others soon die.
            let hp = match (teams[&id], i % 2) {
                (1, _) => 130,
                (_, 0) => 75,
                _ => 30,
            };
            rt.poke(&mut world, id, "Health", "hp", hp)?;
        }
        // Some of the hurt live on, whatever hits them: their fires go out.
        let kept: Vec<u64> = (units.iter().enumerate())
            .filter(|&(i, id)| teams[id] == 0 && i % 8 == 0)
            .map(|(_, &id)| id)
            .collect();
        ensure!(!kept.is_empty(), "no machine lives on");
        // Allyteam 1's building, nearly gone, in reach of 0's units.
        let factories = rt.rows(&world, "Factory")?;
        let den = factories.iter().map(|r| r.0).find(|e| teams[e] == 1).unwrap();
        rt.poke(&mut world, den, "Position", "x", 480f32.to_bits())?;
        rt.poke(&mut world, den, "Position", "y", 350f32.to_bits())?;
        rt.poke(&mut world, den, "Health", "hp", 30)?;
        let mut shown: BTreeMap<String, usize> = BTreeMap::new();
        let mut on: BTreeMap<u64, (String, u64, u64)> = BTreeMap::new();
        let mut dead = BTreeSet::new();
        let (mut dying, mut gone) = (None, None);
        for _ in 0..900 {
            for &id in &kept {
                rt.poke(&mut world, id, "Health", "hp", 75)?;
            }
            rt.tick(&mut world, workers)?;
            for (name, from) in fx.take() {
                if name.starts_with("damage_") {
                    ensure!(teams.get(&from) == Some(&0), "a beast shows {name}");
                    *shown.entry(name.into()).or_default() += 1;
                }
                if name == "wound_spurt" {
                    ensure!(teams.get(&from) == Some(&1), "a machine bleeds");
                    *shown.entry(name.into()).or_default() += 1;
                }
                if name == "wreck_burst" && dying.is_some() && gone.is_none() {
                    *shown.entry("over the den".into()).or_default() += 1;
                }
            }
            let deaths: BTreeSet<u64> = rt.rows(&world, "Dying")?.into_iter().map(|r| r.0).collect();
            let wrecks: BTreeMap<u64, Vec<u8>> = rt.rows(&world, "Wreck")?.into_iter().collect();
            let now = held(&rt, &world, &fx)?;
            for (e, (name, owner, _)) in &now {
                if on.contains_key(e) {
                    // (A unit is told it dies a tick before its script is.)
                    ensure!(
                        !name.starts_with("damage_") || !dead.contains(owner),
                        "{name} on the dead {owner:#x}"
                    );
                    ensure!(name != "wreck_fire" || wrecks.contains_key(owner), "a fire on no wreck");
                    continue;
                }
                if name.starts_with("damage_") {
                    ensure!(teams.get(owner) == Some(&0), "a beast shows {name}");
                }
                if name.starts_with("wound_") {
                    ensure!(teams.get(owner) == Some(&1), "a machine shows {name}");
                }
                *shown.entry(name.clone()).or_default() += 1;
            }
            for (e, (name, owner, start)) in &on {
                if !now.contains_key(e) && name.starts_with("wound_") {
                    ensure!(
                        deaths.contains(owner) || !lives(&rt, &world, *owner)?,
                        "{name} closed on a living beast"
                    );
                }
                if !now.contains_key(e) && name.starts_with("damage_") {
                    let died = deaths.contains(owner) || !lives(&rt, &world, *owner)?;
                    let lasted = world.tick - start;
                    ensure!(
                        died || (120..=275).contains(&lasted),
                        "{name} went out after {lasted} ticks"
                    );
                    *shown
                        .entry(if died { "out as it died" } else { "out by itself" }.into())
                        .or_default() += 1;
                }
            }
            on = now;
            dead = deaths;
            if dying.is_none() && dead.contains(&den) {
                dying = Some(world.tick);
            }
            if gone.is_none() && !rt.rows(&world, "Factory")?.iter().any(|r| r.0 == den) {
                gone = Some(world.tick);
                let altar = name_id("altar").to_le_bytes();
                ensure!(rt.rows(&world, "Wreck")?.iter().any(|r| r.1[..8] == altar), "its wreck");
            }
        }
        let (Some(dying), Some(gone)) = (dying, gone) else {
            anyhow::bail!("the building stands: {dying:?}, {gone:?}");
        };
        println!(
            "{workers} workers: the building took {} ticks to die; {shown:?}",
            gone - dying
        );
        ensure!((10..=60).contains(&(gone - dying)), "{dying} to {gone}");
        Ok((shown, rt.digest(&world)?.total))
    };
    let one = run(1)?;
    ensure!(one.0.get("over the den").is_some_and(|&n| n >= 3), "{:?}", one.0);
    ensure!(
        [
            "damage_sparks",
            "damage_fire",
            "out as it died",
            "out by itself",
            "wreck_fire",
            "wound_spurt",
            "wound_open",
            "wound_dire"
        ]
        .iter()
        .all(|&k| one.0.contains_key(k)),
        "{:?}",
        one.0
    );
    ensure!(run(4)? == one, "the same on 4 workers");
    Ok(())
}

#[test]
fn snapshot_battle_continues_across_worker_counts() -> Result<()> {
    let _turn = turn();
    let game = Game::new()?;
    let cfg = |max_workers| RuntimeConfig {
        max_workers,
        memory_pages: 256,
        range_rows: 4,
        ..match_config()
    };
    let param = EXTENT << 24 | 32 << 40;
    let mut rt = game.runtime(cfg(1), None)?;
    let mut world = rt.world(param)?;
    rt.tick(&mut world, 1)?;
    // Bring the armies into range, and arrange a catalogue spawn shortly
    // after the cut, without waiting for the normal production delay.
    let teams: BTreeMap<_, _> = rt
        .rows(&world, "Team")?
        .into_iter()
        .map(|(id, b)| (id, decode::<u32>(&b)))
        .collect();
    let agents = rt.rows(&world, "NavAgent")?;
    for (i, (id, _)) in agents.iter().enumerate() {
        let x = 400.0f32 + teams[id] as f32 * 120.0 + (i % 4) as f32 * 10.0;
        let y = 400.0f32 + (i % 32 / 4) as f32 * 12.0;
        rt.poke(&mut world, *id, "Position", "x", x.to_bits())?;
        rt.poke(&mut world, *id, "Position", "y", y.to_bits())?;
    }
    for (id, _) in rt.rows(&world, "Factory")? {
        rt.poke(&mut world, id, "Factory", "start_tick", 14)?;
        rt.poke(&mut world, id, "Factory", "progress", 60)?;
    }
    let stream = rt.schema.components.iter().find(|c| c.name == "Order").unwrap().id;
    let bundle = |tick| {
        let mut b = TickBundle::new(tick);
        if tick == 4 || tick == 13 || tick == 18 {
            for (id, _) in agents.iter().take(8) {
                b.commands.push(ae_bot::unit_command(
                    teams[id],
                    stream,
                    *id,
                    ae_bot::MOVE,
                    false,
                    640.0,
                    470.0,
                ));
            }
        }
        b
    };
    for tick in 1..12 {
        rt.tick_with(&mut world, 1, &bundle(tick))?;
    }
    let _ = streamed(&mut rt, &mut world, 0)?;
    let initial = rt.snapshot(&world)?;
    let mut donor = game.runtime(cfg(2), None)?;
    let mut dw = donor.world(param)?;
    donor.restore(&mut dw, &initial)?;
    for tick in 12..14 {
        donor.tick_with(&mut dw, 2, &bundle(tick))?;
    }
    let visible = streamed(&mut donor, &mut dw, 0)?;
    assert!(!visible.is_empty());
    let saved = donor.snapshot(&dw)?;
    let before = donor.host_digest(&dw, "catalog_spawn");
    let mut expected = Vec::new();
    for tick in 14..54 {
        donor.tick_with(&mut dw, 2, &bundle(tick))?;
        expected.push(donor.digest(&dw)?);
    }
    assert_ne!(before, donor.host_digest(&dw, "catalog_spawn"));
    // Exchange the actual image and the subsequent per-tick digests
    // between test executables built for different hosts.
    let mut saved = saved;
    let totals: Vec<_> = expected.iter().map(|d| d.total).collect();
    if let Some(path) = std::env::var_os("AE_BATTLE_WRITE") {
        std::fs::write(path, postcard::to_allocvec(&(&saved, &totals))?)?;
    }
    if let Some(path) = std::env::var_os("AE_BATTLE_READ") {
        let (other, reference): (Vec<u8>, Vec<u128>) = postcard::from_bytes(&std::fs::read(path)?)?;
        assert_eq!(totals, reference);
        saved = other;
    }
    for workers in [1, 2, 4] {
        let mut dest = game.runtime(cfg(workers.max(2)), None)?;
        let mut w = dest.world_for(param, workers)?;
        dest.restore(&mut w, &saved)?;
        assert_eq!(streamed(&mut dest, &mut w, 0)?, visible);
        for (tick, digest) in (14..54).zip(&expected) {
            dest.tick_with(&mut w, workers, &bundle(tick))?;
            assert_eq!(&dest.digest(&w)?, digest, "{workers} workers at {tick}");
        }
    }
    Ok(())
}

/// Large correctness run. Compare every tick after a cut during active pathing.
#[test]
#[ignore = "20,000 units, run separately in release"]
fn snapshot_large_bot_battle() -> Result<()> {
    let _turn = turn();
    let game = Game::new()?;
    let cfg = RuntimeConfig {
        max_workers: 8,
        range_rows: 512,
        ..match_config()
    };
    let params = EXTENT << 24 | 10_000 << 40;
    if let Some(path) = std::env::var_os("AE_LARGE_READ") {
        let (image, commands, totals): (Vec<u8>, Vec<u8>, Vec<u128>) = postcard::from_bytes(&std::fs::read(path)?)?;
        let mut receiver = game.runtime(RuntimeConfig { max_workers: 12, ..cfg }, None)?;
        let mut restored = receiver.world(params)?;
        receiver.restore(&mut restored, &image)?;
        assert_eq!(restored.tick, 900);
        assert_eq!(totals.len(), 900);
        let mut rest = commands.as_slice();
        for expected in totals {
            let (bundle, n) = TickBundle::decode(rest)?;
            rest = &rest[n..];
            assert_eq!(bundle.tick, restored.tick);
            receiver.tick_with(&mut restored, 12, &bundle)?;
            assert_eq!(receiver.digest(&restored)?.total, expected, "tick {}", restored.tick);
        }
        assert!(rest.is_empty());
        return Ok(());
    }
    let mut rt = game.runtime(cfg, None)?;
    let mut world = rt.world(params)?;
    let bots = SkirmishBot::pair(&rt)?;
    let mut log = Vec::new();
    let mut orders = 0;
    let mut cut = None;
    for tick in 0..1800 {
        let mut bundle = TickBundle::new(tick);
        for bot in &bots {
            bot.commands(&rt, &world, &mut bundle.commands)?;
        }
        orders += bundle.commands.len();
        rt.tick_with(&mut world, 8, &bundle)?;
        if tick == 2 {
            assert!(rt.count(&world, "Team")? >= 20_000);
        }
        if world.tick == 900 {
            assert!(orders > 0);
            cut = Some(rt.snapshot(&world)?);
        } else if world.tick > 900 {
            log.push((bundle, rt.digest(&world)?));
        }
    }
    let image = cut.unwrap();
    if let Some(path) = std::env::var_os("AE_LARGE_WRITE") {
        let mut commands = Vec::new();
        let mut totals = Vec::new();
        for (bundle, digest) in &log {
            bundle.encode(&mut commands);
            totals.push(digest.total);
        }
        std::fs::write(path, postcard::to_allocvec(&(&image, commands, totals))?)?;
    }
    rt.restore(&mut world, &image)?;
    for (bundle, expected) in log {
        rt.tick_with(&mut world, 4, &bundle)?;
        assert_eq!(rt.digest(&world)?, expected, "tick {}", world.tick);
    }
    Ok(())
}

/// Nav's cost of a line move's per-unit goals, against the same units sent
/// to one point: 10,000 a side, each side's every unit ordered at tick 30,
/// with `AE_LINE_COST=point` to a point 300 m ahead of its base, with
/// `AE_LINE_COST=line` along an 800 m line across its way there (each unit
/// its own goal). Prints the order tick's time and nav's time per tick over
/// the 450 ticks after it. A measurement: run one variant per process,
/// with the user's consent. With `AE_LINE_COUNTS=1` it prints counts in
/// place of times, which other work on the machine does not change: the
/// order tick's guest instructions by system, the route contexts nav is
/// asked for, and how many units wait for one, or have arrived.
#[test]
#[ignore = "20,000 units, a measurement: run in release with AE_LINE_COST=point|line"]
fn line_move_nav_cost() -> Result<()> {
    let Some(variant) = std::env::var("AE_LINE_COST").ok() else {
        return Ok(());
    };
    let line = match variant.as_str() {
        "point" => false,
        "line" => true,
        v => anyhow::bail!("AE_LINE_COST={v}: point or line"),
    };
    // `AE_LINE_UNITS=N`: only allyteam 0's first N units are ordered.
    let only: Option<usize> = std::env::var("AE_LINE_UNITS").ok().map(|n| n.parse()).transpose()?;
    let counts = std::env::var_os("AE_LINE_COUNTS").is_some();
    let _turn = turn();
    let game = Game::new()?;
    let cfg = RuntimeConfig {
        max_workers: 8,
        range_rows: 512,
        metering: if counts { Metering::Fuel } else { Metering::None },
        ..match_config()
    };
    let mut rt = game.runtime(cfg, None)?;
    let mut world = rt.world(EXTENT << 24 | 10_000 << 40)?;
    let nav = (0..rt.system_count())
        .find(|&i| rt.is_host_system(i) && rt.system_name(i) == "nav")
        .unwrap();
    const ORDER: u64 = 30;
    const AFTER: u64 = 450;
    let (mut nav_ms, mut tick_ms, mut order_ms) = (Vec::new(), Vec::new(), 0.0);
    let mut order_stats = None;
    for tick in 0..ORDER + 1 + AFTER {
        let mut bundle = TickBundle::new(tick);
        if tick == ORDER {
            let bases = ae_bot::bases(&rt, &world)?.unwrap();
            let teams: Vec<(u64, u32)> = rt
                .rows(&world, "Team")?
                .into_iter()
                .map(|(e, b)| (e, decode(&b)))
                .collect();
            let queues: BTreeSet<u64> = rt.rows(&world, "Queue")?.into_iter().map(|r| r.0).collect();
            for side in 0..if only.is_some() { 1 } else { 2u32 } {
                let mut units: Vec<u64> = (teams.iter())
                    .filter(|(e, a)| *a == side && queues.contains(e))
                    .map(|t| t.0)
                    .collect();
                units.sort_unstable();
                units.truncate(only.unwrap_or(usize::MAX));
                let (from, to) = (bases[side as usize], bases[1 - side as usize]);
                let (dx, dy) = (to.0 - from.0, to.1 - from.1);
                let len = ae_math::sqrt(dx * dx + dy * dy);
                let (ux, uy) = (dx / len, dy / len);
                let c = (from.0 + ux * 300.0, from.1 + uy * 300.0);
                let ends = [
                    (c.0 - uy * 400.0, c.1 + ux * 400.0),
                    (c.0 + uy * 400.0, c.1 - ux * 400.0),
                ];
                println!("{variant}: allyteam {side}: {} units", units.len());
                let options = if line { ae_bot::options::LINE } else { 0 };
                let points: Vec<[f32; 2]> = match line {
                    true => ends.iter().map(|p| [p.0, p.1]).collect(),
                    false => Vec::new(),
                };
                bundle
                    .commands
                    .extend(ae_bot::order(side, 0, spec(ae_bot::MOVE, options, c), &units, &points));
            }
        }
        if counts && tick == ORDER {
            ae_profile::par::reset();
            ae_profile::par::enable(true);
        }
        let t0 = std::time::Instant::now();
        let s = rt.tick_with(&mut world, 8, &bundle)?;
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        if tick == ORDER {
            order_ms = ms;
            order_stats = Some((s.clone(), s.host_system_ns[nav]));
        } else if tick > ORDER {
            tick_ms.push(ms);
            nav_ms.push(s.host_system_ns[nav] as f64 / 1e6);
        }
        if counts && [2, 5, 10, 25, 50, 100, 200, AFTER].contains(&tick.saturating_sub(ORDER)) {
            let mut modes = [0u32; 6];
            for (_, b) in rt.rows(&world, "NavMode")? {
                modes[decode::<u32>(&b) as usize] += 1;
            }
            println!(
                "{variant}: tick +{}: {} wait for a route, {} move, {} arrived, {} unreachable",
                tick - ORDER,
                modes[1],
                modes[2],
                modes[3],
                modes[5]
            );
        }
    }
    if counts {
        let (s, _) = order_stats.unwrap();
        let mut fuel: Vec<(u64, &str)> = (s.fuel.iter().enumerate())
            .map(|(i, &f)| (f, rt.system_name(i)))
            .collect();
        fuel.sort_by(|a, b| b.cmp(a));
        for (f, name) in &fuel[..3] {
            println!("{variant}: order tick: {:.1} M instructions in {name}", *f as f64 / 1e6);
        }
        println!("{}", ae_profile::par::format_gauges(&ae_profile::par::gauges()));
        return Ok(());
    }
    let summary = |v: &mut Vec<f64>| {
        let sum: f64 = v.iter().sum();
        v.sort_by(f64::total_cmp);
        let at = |q: f64| v[((v.len() - 1) as f64 * q) as usize];
        format!(
            "median {:.3} p90 {:.3} max {:.3} sum {:.1} ms",
            at(0.5),
            at(0.9),
            at(1.0),
            sum
        )
    };
    println!("{variant}: order tick {order_ms:.3} ms");
    let mut worst: Vec<(f64, usize)> = nav_ms.iter().enumerate().map(|(i, &ms)| (ms, i + 1)).collect();
    worst.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!(
        "{variant}: nav's worst ticks (ms, ticks after the order): {:.1?}",
        &worst[..5]
    );
    let (s, nav_ns) = order_stats.unwrap();
    let ms = |ns: u64| ns as f64 / 1e6;
    println!(
        "{variant}: order tick parts: systems {:.3} host {:.3} (nav {:.3}) apply {:.3} prepare {:.3} ms; commands in {} dropped {}",
        ms(s.systems_ns),
        ms(s.host_ns),
        ms(nav_ns),
        ms(s.apply_ns),
        ms(s.prepare_ns),
        s.commands_in,
        s.commands_dropped
    );
    let median = |v: &[f64]| {
        let mut v = v.to_vec();
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    println!(
        "{variant}: nav median ticks 1-50 {:.3}, 201-250 {:.3}, 401-450 {:.3} ms",
        median(&nav_ms[..50]),
        median(&nav_ms[200..250]),
        median(&nav_ms[400..450])
    );
    println!("{variant}: nav per tick over {AFTER}: {}", summary(&mut nav_ms));
    println!("{variant}: tick over {AFTER}: {}", summary(&mut tick_ms));
    Ok(())
}

/// The map with water, with a lake as deep as it goes, 600 m in radius, between the
/// bases: a navy can start in it.
fn with_a_lake(mut game: Game) -> Game {
    const CELL: f32 = 8.0;
    let cells = (EXTENT / 8) as i32;
    let plain = NavPlugin::new(Map::WaterCrossing, cells);
    let start = plain.start_terrain();
    let level = start.ground.water_level as i32;
    let mut patch = ae_nav::terrain::TerrainPatch::new();
    for (x, y) in (0..cells).flat_map(|y| (0..cells).map(move |x| (x, y))) {
        let mid = 0.5 * cells as f32;
        let off = (apart([x as f32 + 0.5, y as f32 + 0.5], [mid, mid]) - 600.0 / CELL) as i32;
        patch.push(ae_nav::terrain::CellEdit {
            x,
            y,
            blocked: Some(false),
            height: Some((level + 10 + (50 * off).clamp(-210, 0)) as i16),
            lower: None,
            cost: Some(10),
            material: None,
        });
    }
    patch.finish();
    game.nav = NavPlugin {
        terrain: Some(Arc::new(start.with_patch(patch).0)),
        ..NavPlugin::new(Map::WaterCrossing, cells)
    };
    game
}

/// A side by deep water has its navy: each builds it in a yard on the water,
/// ships are on the surface, submarines at their depth, crawlers on the bed.
/// Told to attack, the fleets meet and fire shells, depth charges (the
/// battleship; nothing that dives comes near enough to the galleon here, see
/// [`depth_charges_hurt_a_submarine`]) and torpedoes; some of them sink. No ship and no
/// submarine backs off, stern first, from what it outranges. The same at 1 and
/// 4 workers.
#[test]
fn navies_start_in_deep_water_and_fight() -> Result<()> {
    let _turn = turn();
    let game = with_a_lake(Game::new()?);
    let run = |workers: usize| -> Result<u128> {
        let cfg = RuntimeConfig {
            max_workers: workers,
            range_rows: 2,
            parallel_min_rows: 1,
            ..RuntimeConfig::default()
        };
        let fx = FxTap::new(&game.vfs)?;
        let mut rt = game.runtime(cfg, Some(&fx))?;
        let mut world = rt.world_for(EXTENT << 24 | UNITS << 40, workers)?;
        for _ in 0..40 {
            rt.tick(&mut world, workers)?;
        }
        let names = [
            "shipyard",
            "battleship",
            "submarine",
            "crawler",
            "wharf",
            "galleon",
            "shark",
            "crab",
        ];
        let of: BTreeMap<u64, &str> = names.iter().map(|n| (def_id(n), *n)).collect();
        let mut navy: BTreeMap<u64, (&str, u32)> = BTreeMap::new();
        for (e, b) in rt.rows(&world, "Def")? {
            if let Some(name) = of.get(&decode::<u64>(&b)) {
                let team = rt.rows(&world, "Team")?.into_iter().find(|r| r.0 == e).unwrap().1;
                navy.insert(e, (name, decode(&team)));
            }
        }
        let count = |n: &str| navy.values().filter(|v| v.0 == n).count();
        ensure!(names.map(count) == [1, 1, 1, 2, 1, 1, 1, 2], "{navy:?}");
        let surface = game.nav.start_terrain().ground.water_level as f32 / 10.0;
        let deep = game.nav.start_terrain().ground.depth(128, 128) as f32 / 10.0;
        let grounds: BTreeMap<u64, Vec<u8>> = rt.rows(&world, "Ground")?.into_iter().collect();
        for (e, (name, _)) in &navy {
            let under = surface - decode::<f32>(&grounds[e]);
            let want = match *name {
                "submarine" | "shark" => 8.0,
                "crawler" | "crab" => deep,
                _ => 0.0,
            };
            ensure!((under - want).abs() < 0.2, "a {name} {under} m under the water");
        }
        // Every one of them to the middle of the lake, fighting.
        let stream = rt.schema.components.iter().find(|c| c.name == "Order").unwrap().id;
        let mid = 0.5 * EXTENT as f32;
        let mut bundle = TickBundle::new(world.tick);
        for (&e, &(name, team)) in &navy {
            if !["shipyard", "wharf"].contains(&name) {
                bundle
                    .commands
                    .push(ae_bot::unit_command(team, stream, e, ae_bot::FIGHT, false, mid, mid));
            }
        }
        rt.tick_with(&mut world, workers, &bundle)?;
        let mut shots: BTreeMap<(&str, usize), u32> = BTreeMap::new();
        let mut last: BTreeMap<u64, u32> = BTreeMap::new();
        let mut log = Vec::new();
        // The ticks each backs off in, facing what it outranges.
        let mut backs: BTreeMap<&str, u32> = BTreeMap::new();
        // What the blasts showed: on a unit, in the air (over the water), else.
        let mut blasts: BTreeMap<(&str, &str), u32> = BTreeMap::new();
        // The wrecks there were: how deep each was, a tick each.
        let mut wrecks: BTreeMap<u64, (&str, Vec<f32>)> = BTreeMap::new();
        for _ in 0..3600 {
            rt.tick(&mut world, workers)?;
            wreck_depths(&rt, &world, &names, surface, &mut wrecks)?;
            for r in fx.channel.take_sent() {
                let word = |at: usize| decode::<u32>(&r[at..]);
                let name = fx.names[word(80) as usize].as_str();
                if ["_hit", "_splash"].iter().any(|e| name.ends_with(e)) && name != "laser_hit" {
                    let place = match word(88) {
                        f if f & 2 != 0 => "on a unit",
                        f if f & 256 != 0 => "over the water",
                        _ => "in the water",
                    };
                    *blasts.entry((name, place)).or_default() += 1;
                }
            }
            for (e, q) in rt.rows(&world, "Queue")? {
                // (kind[32], x[32], y[32], units[32], len, state.)
                if let Some(&(name, _)) = navy.get(&e)
                    && decode::<u32>(&q[644..]) == 8
                {
                    *backs.entry(name).or_default() += 1;
                }
            }
            let health: BTreeMap<u64, u32> = (rt.rows(&world, "Health")?.into_iter())
                .map(|(e, b)| (e, decode(&b)))
                .collect();
            for (e, b) in rt.rows(&world, "Arms")? {
                let Some(&(name, _)) = navy.get(&e) else { continue };
                let a: Arms = decode(&b);
                for s in 0..a.count as usize {
                    let n = shots.entry((name, s)).or_default();
                    *n = (*n).max(a.shots[s]);
                }
            }
            for (&e, &(name, _)) in &navy {
                let now = health.get(&e).copied().unwrap_or(0);
                let was = last.insert(e, now).unwrap_or(now);
                if now < was {
                    log.push((world.tick, name, was - now));
                }
            }
        }
        let left: Vec<_> = navy.iter().map(|(e, v)| (v.0, last[e])).collect();
        println!("{workers}: shots {shots:?}\nleft {left:?}\nhurt {log:?}\nback {backs:?}\nblasts {blasts:?}");
        // What dies leaves its wreck: it starts where the body was, goes down
        // and never up, not at once, and lies on the bed.
        for name in names {
            let sunk = left.iter().filter(|l| *l == &(name, 0)).count();
            let lie: Vec<_> = wrecks.values().filter(|w| w.0 == name).map(|w| &w.1).collect();
            // (The last to die may be on their way still.)
            ensure!(
                lie.len() <= sunk && sunk - lie.len() <= 1,
                "{sunk} of {name}, {} wrecks",
                lie.len()
            );
            for depths in lie {
                goes_down(name, depths, deep)?;
            }
        }
        ensure!(
            wrecks.values().all(|w| w.0 != "another"),
            "{:?}",
            wrecks.values().map(|w| w.0)
        );
        for name in ["battleship", "crawler", "crab"] {
            ensure!(wrecks.values().any(|w| w.0 == name), "no wreck of a {name}");
        }
        // A shell bursts on the ship it strikes, or splashes: never both.
        ensure!(blasts.keys().all(|k| k.1 != "on a unit"), "shown twice: {blasts:?}");
        for shows in [
            ("ship_shell_hit", "over the water"),
            ("ship_shell_splash", "in the water"),
        ] {
            ensure!(blasts.contains_key(&shows), "no {shows:?}: {blasts:?}");
        }
        ensure!(
            !blasts.contains_key(&("ship_shell_splash", "over the water")),
            "{blasts:?}"
        );
        // (They went up from the bed and burst at the surface.)
        ensure!(
            !blasts.contains_key(&("amphibian_splash", "in the water")),
            "a crab on the bed shot its rockets: {blasts:?}"
        );
        for hull in ["battleship", "galleon", "submarine", "shark"] {
            ensure!(!backs.contains_key(hull), "a {hull} went astern: {backs:?}");
        }
        let fired = |n: &str, s: usize| shots.get(&(n, s)).copied().unwrap_or(0) > 0;
        for (n, s) in [
            ("battleship", 0),
            ("battleship", 1),
            ("submarine", 0),
            ("crawler", 1),
            ("galleon", 0),
            ("shark", 0),
            ("crab", 1),
        ] {
            ensure!(fired(n, s), "weapon {s} of the {n} never fired: {shots:?}");
        }
        ensure!(left.iter().any(|l| l.1 == 0), "none was sunk: {left:?}");
        Ok(rt.digest(&world)?.total)
    };
    ensure!(run(1)? == run(4)?, "1 and 4 workers differ");
    Ok(())
}

/// Adds how deep each wreck lies now to `wrecks`, by the names of what left them.
fn wreck_depths<'a>(
    rt: &Runtime,
    world: &World,
    names: &[&'a str],
    surface: f32,
    wrecks: &mut BTreeMap<u64, (&'a str, Vec<f32>)>,
) -> Result<()> {
    let lies = rt.rows(world, "Wreck")?;
    if lies.is_empty() {
        return Ok(());
    }
    let grounds: BTreeMap<u64, Vec<u8>> = rt.rows(world, "Ground")?.into_iter().collect();
    let solid: BTreeSet<u64> = rt.rows(world, "Obstacle")?.into_iter().map(|r| r.0).collect();
    for (e, b) in lies {
        let model = decode::<Wreck>(&b).model;
        let Some(name) = names.iter().find(|n| name_id(n) == model) else {
            continue;
        };
        let of = wrecks.entry(e).or_insert((name, Vec::new()));
        of.1.push(surface - decode::<f32>(&grounds[&e]));
        ensure!(!solid.contains(&e), "a wreck is in the ships' way");
    }
    Ok(())
}

/// Checks a wreck's `depths`, a tick each, in water `deep` m deep: it starts where
/// the body was, its lowest point at the body's; it goes down and never up, not
/// at once, and comes to lie on the bed.
fn goes_down(name: &str, depths: &[f32], deep: f32) -> Result<()> {
    let (first, last) = (depths[0], depths[depths.len() - 1]);
    let down = depths.iter().position(|d| (d - last).abs() < 0.1).unwrap();
    println!(
        "{name}: from {first} m down to {last} m of {deep} in {down} ticks of {}",
        depths.len()
    );
    // (Its depth, and `keel` in `wrecks.json` of its radius.)
    let start = match name {
        "battleship" => 0.64 * 10.0,
        "galleon" => 0.75 * 10.0,
        "submarine" => 8.0 + 0.58 * 8.0,
        "shark" => 8.0 + 1.0 * 4.5,
        "crawler" | "crab" => deep,
        _ => first.min(6.0),
    };
    ensure!(
        (first - start).abs() < 0.5,
        "a {name} started {first} m down, not {start}"
    );
    // (A crater beside it lifts the bed under it a little.)
    let rose = depths.windows(2).map(|d| d[0] - d[1]).fold(0.0, f32::max);
    ensure!(rose < 0.2, "a {name} rose by {rose} m");
    let fastest = depths.windows(2).map(|d| 30.0 * (d[1] - d[0])).fold(0.0, f32::max);
    // (The larger, the faster: a yard is 20 m in radius.)
    ensure!(fastest < 4.0, "a {name} fell at {fastest} m/s through the water");
    ensure!(
        depths.len() < 900 || (last - deep).abs() < 0.5,
        "a {name} hangs {last} m down"
    );
    Ok(())
}

/// Checks the `depths` of a wreck that fell from 15 m over the water: fast through
/// the air, held back by the water, onto the bed.
fn falls_in(name: &str, depths: &[f32], deep: f32) -> Result<()> {
    let speeds: Vec<f32> = depths.windows(2).map(|d| 30.0 * (d[1] - d[0])).collect();
    let fastest = speeds.iter().copied().fold(0.0, f32::max);
    let end = depths
        .iter()
        .position(|d| (d - depths[depths.len() - 1]).abs() < 0.1)
        .unwrap();
    let slow = speeds[end.saturating_sub(5)..end].iter().copied().fold(0.0, f32::max);
    let last = depths[depths.len() - 1];
    println!(
        "{name}: from {} m, {fastest} m/s in the air, {slow} at the bed, {end} ticks",
        depths[0]
    );
    ensure!(
        depths[0] < -14.0 && (last - deep).abs() < 0.5,
        "a {name} from {} to {last}",
        depths[0]
    );
    // (17.1 m/s at the water; a yard, 16 m high, gains a little more as it goes in.)
    ensure!((14.0..19.0).contains(&fastest), "a {name} fell at {fastest} m/s");
    ensure!(slow < 0.6 * fastest, "the water did not hold a {name}: {slow} m/s");
    Ok(())
}

/// What a submarine, a shark and the yards on the water leave goes down to the bed
/// as the ships' wrecks do. The same at 1 and 4 workers.
#[test]
fn what_dives_and_the_yards_sink_as_well() -> Result<()> {
    let _turn = turn();
    let game = with_a_lake(Game::new()?);
    let (ships, victims) = (["battleship", "galleon"], ["submarine", "shark", "shipyard", "wharf"]);
    let run = |workers: usize, dropped: bool| -> Result<u128> {
        let mut rt = game.runtime(match_config(), None)?;
        let mut world = rt.world_for(EXTENT << 24 | UNITS << 40, workers)?;
        for _ in 0..40 {
            rt.tick(&mut world, workers)?;
        }
        let ground = &game.nav.start_terrain().ground;
        let (surface, deep) = (ground.water_level as f32 / 10.0, ground.depth(128, 128) as f32 / 10.0);
        // Those that die, nearly dead, in the middle, and the ships round them.
        let mid = 0.5 * EXTENT as f32;
        for (e, b) in rt.rows(&world, "Def")? {
            let def = decode::<u64>(&b);
            let place = |of: &[&str]| of.iter().position(|n| def_id(n) == def);
            let (x, y) = match (place(&victims), place(&ships)) {
                (Some(k), _) => (mid, mid + 70.0 * (k as f32 - 1.5)),
                (_, Some(k)) => (mid + 90.0 * (2 * k as i32 - 1) as f32, mid),
                _ => continue,
            };
            rt.poke(&mut world, e, "Position", "x", x.to_bits())?;
            rt.poke(&mut world, e, "Position", "y", y.to_bits())?;
            if place(&victims).is_some() {
                rt.poke(&mut world, e, "Health", "hp", 5)?;
            }
        }
        let mut wrecks = BTreeMap::new();
        let mut up = BTreeSet::new();
        for _ in 0..2400 {
            rt.tick(&mut world, workers)?;
            wreck_depths(&rt, &world, &victims, surface, &mut wrecks)?;
            for &e in wrecks.keys().filter(|_| dropped) {
                if up.insert(e) {
                    let y = surface + 15.0;
                    ensure!(rt.poke(&mut world, e, "Sinking", "y", y.to_bits())?, "it sinks");
                }
            }
        }
        for name in victims {
            let mut of = wrecks.values().filter(|w| w.0 == name).peekable();
            ensure!(of.peek().is_some(), "no wreck of a {name}");
            for (_, depths) in of {
                if dropped {
                    falls_in(name, &depths[1..], deep)?;
                    continue;
                }
                goes_down(name, depths, deep)?;
            }
        }
        Ok(rt.digest(&world)?.total)
    };
    ensure!(run(1, false)? == run(4, false)?, "1 and 4 workers differ");
    // From the air it falls into the water.
    run(2, true)?;
    Ok(())
}

/// A ship sunk where others cannot pass over it is in their way once it lies on
/// the bed, not before.
#[test]
fn a_wreck_in_shallow_water_is_in_the_ships_way() -> Result<()> {
    let _turn = turn();
    let game = with_a_lake(Game::new()?);
    let mut rt = game.runtime(match_config(), None)?;
    let mut world = rt.world_for(EXTENT << 24 | UNITS << 40, 2)?;
    for _ in 0..40 {
        rt.tick(&mut world, 2)?;
    }
    // By the shore, 9 m deep, one that dies at the first hit.
    let ground = &game.nav.start_terrain().ground;
    let (x, y) = (1604.0f32, 0.5 * EXTENT as f32);
    let (surface, deep) = (ground.water_level as f32 / 10.0, ground.depth(200, 128) as f32 / 10.0);
    ensure!(deep == 9.0, "{deep} m deep");
    for (e, b) in rt.rows(&world, "Def")? {
        let def = decode::<u64>(&b);
        let x = match () {
            _ if def == def_id("battleship") => x,
            _ if def == def_id("galleon") => x - 120.0,
            _ => continue,
        };
        rt.poke(&mut world, e, "Position", "x", x.to_bits())?;
        rt.poke(&mut world, e, "Position", "y", y.to_bits())?;
        if def == def_id("battleship") {
            rt.poke(&mut world, e, "Health", "hp", 5)?;
        }
    }
    let (mut depths, mut beds, mut start) = (Vec::new(), Vec::new(), 0.0);
    for _ in 0..900 {
        rt.tick(&mut world, 2)?;
        let wreck = (rt.rows(&world, "Wreck")?.into_iter())
            .find(|(_, b)| decode::<Wreck>(b).model == name_id("battleship"))
            .map(|r| r.0);
        let Some(e) = wreck else { continue };
        let of = |name: &str| -> Result<Option<Vec<u8>>> {
            Ok(rt.rows(&world, name)?.into_iter().find(|r| r.0 == e).map(|r| r.1))
        };
        depths.push(surface - decode::<f32>(&of("Ground")?.expect("its height")));
        // (Its height, the metres over the bed, ..)
        let (sinks, solid) = (of("Sinking")?, of("Obstacle")?.is_some());
        let over = sinks.map_or(0.0, |s| decode::<[f32; 4]>(&s)[1]);
        if beds.is_empty() {
            let at = decode::<[f32; 2]>(&of("Position")?.expect("its place"));
            start = surface - ae_ground::sample::height(ground, 8.0, at[0], at[1]);
        }
        beds.push(depths[depths.len() - 1] + over);
        ensure!(solid == (over <= 0.0), "{over} m over the bed, in the way: {solid}");
    }
    ensure!(!depths.is_empty(), "it was not sunk");
    // (Its first tick has the bed from the map as it starts; the shells that sank
    // it have dug there since.)
    ensure!((beds[0] - start).abs() < 0.3, "the bed at {} m, not {start}", beds[0]);
    goes_down("battleship", &depths, deep)
}

/// Both bots send their navies off at the start, though neither army is a wave
/// yet: each to the enemy's shipyard and then on to its base.
#[test]
fn the_bots_navies_leave_for_the_enemys_yard() -> Result<()> {
    let _turn = turn();
    let game = with_a_lake(Game::new()?);
    let mut rt = game.runtime(RuntimeConfig::default(), None)?;
    let mut world = rt.world_for(EXTENT << 24 | UNITS << 40, 2)?;
    let bots = SkirmishBot::pair(&rt)?;
    let run = |rt: &mut Runtime, world: &mut World, ticks: u32| -> Result<()> {
        for _ in 0..ticks {
            let mut bundle = TickBundle::new(world.tick);
            for b in &bots {
                b.commands(rt, world, &mut bundle.commands)?;
            }
            rt.tick_with(world, 2, &bundle)?;
        }
        Ok(())
    };
    // Each naval unit's side and how far it is from the enemy's yard.
    let off = |rt: &Runtime, world: &World| -> Result<BTreeMap<u64, (u32, f32)>> {
        let yards = ae_bot::yards(rt, world)?.map(|y| y.expect("a yard"));
        let teams: BTreeMap<u64, Vec<u8>> = rt.rows(world, "Team")?.into_iter().collect();
        let places: BTreeMap<u64, Vec<u8>> = rt.rows(world, "Position")?.into_iter().collect();
        let mut out = BTreeMap::new();
        for (e, b) in rt.rows(world, "NavAgent")? {
            if ae_bot::NAVY.contains(&decode::<[u32; 2]>(&b)[1]) {
                let ally = decode::<u32>(&teams[&e]);
                let foe = yards[1 - ally as usize];
                out.insert(e, (ally, apart(decode(&places[&e]), foe.into())));
            }
        }
        Ok(out)
    };
    run(&mut rt, &mut world, 60)?;
    let before = off(&rt, &world)?;
    for ally in 0..2 {
        ensure!(before.values().filter(|v| v.0 == ally).count() == 4, "{before:?}");
    }
    run(&mut rt, &mut world, 240)?;
    let after = off(&rt, &world)?;
    for (e, &(ally, was)) in &before {
        let Some(&(_, now)) = after.get(e) else { continue };
        ensure!(
            now < was - 40.0,
            "unit {e} of {ally}: {was} m from the yard, then {now}"
        );
    }
    Ok(())
}

/// Torpedoes get as far as their range says: those of a submarine and of a crawler
/// on the bed hurt a shark near the end of it, each of them. They are not guided:
/// each keeps the way it was fired.
#[test]
fn torpedoes_reach_as_far_as_their_range() -> Result<()> {
    let _turn = turn();
    let game = with_a_lake(Game::new()?);
    for (name, off) in [("submarine", 270.0), ("crawler", 210.0)] {
        let mut rt = game.runtime(RuntimeConfig::default(), None)?;
        let mut world = rt.world_for(EXTENT << 24 | UNITS << 40, 1)?;
        for _ in 0..40 {
            rt.tick(&mut world, 1)?;
        }
        let find = |rt: &Runtime, w: &World, def: &str| -> Result<u64> {
            let rows = rt.rows(w, "Def")?;
            Ok(rows
                .into_iter()
                .find(|r| decode::<u64>(&r.1) == def_id(def))
                .context("a unit")?
                .0)
        };
        let (boat, shark) = (find(&rt, &world, name)?, find(&rt, &world, "shark")?);
        let stream = rt.schema.components.iter().find(|c| c.name == "Order").unwrap().id;
        let mid = 0.5 * EXTENT as f32;
        let tell = |rt: &mut Runtime, w: &mut World, commands: Vec<_>| -> Result<()> {
            let mut bundle = TickBundle::new(w.tick);
            bundle.commands.extend(commands);
            rt.tick_with(w, 1, &bundle).map(drop)
        };
        tell(
            &mut rt,
            &mut world,
            vec![
                ae_bot::stance_command(1, stream, shark, Stance::HOLD, 0),
                ae_bot::stance_command(0, stream, boat, Stance::HOLD, 0),
                ae_bot::unit_command(0, stream, boat, ae_bot::MOVE, false, mid - 0.5 * off, mid),
                ae_bot::unit_command(1, stream, shark, ae_bot::MOVE, false, mid + 0.5 * off, mid),
            ],
        )?;
        for _ in 0..1800 {
            rt.tick(&mut world, 1)?;
        }
        let row = |rt: &Runtime, w: &World, of: &str, e: u64| -> Result<Option<Vec<u8>>> {
            Ok(rt.rows(w, of)?.into_iter().find(|r| r.0 == e).map(|r| r.1))
        };
        let at = |e: u64| -> Result<[f32; 2]> { Ok(decode(&row(&rt, &world, "Position", e)?.context("alive")?)) };
        let apart = apart(at(boat)?, at(shark)?);
        ensure!((apart - off).abs() < 10.0, "the {name} is {apart} m off");
        let go = ae_bot::stance_command(0, stream, boat, Stance::AT_WILL, Stance::HOLD_POSITION);
        tell(&mut rt, &mut world, vec![go])?;
        // Those in the water, those that were, and what they did.
        let (mut wet, mut over, mut hurt, mut was) = (BTreeSet::new(), 0, 0, 700u32);
        let mut ways = BTreeMap::new();
        for _ in 0..1000 {
            rt.tick(&mut world, 1)?;
            for (e, b) in rt.rows(&world, "ShotMotion")? {
                let vel = decode::<[[f32; 3]; 2]>(&b)[1];
                let first = *ways.entry(e).or_insert(vel);
                ensure!(
                    vel == first,
                    "{name}: a torpedo fired along {first:?} turned to {vel:?}"
                );
            }
            let now: BTreeSet<u64> = rt.rows(&world, "Shot")?.into_iter().map(|r| r.0).collect();
            over += wet.difference(&now).count();
            wet = now;
            let Some(b) = row(&rt, &world, "Health", shark)? else {
                break;
            };
            let hp: u32 = decode(&b);
            hurt += usize::from(hp < was);
            was = hp;
            if hp == 0 {
                break;
            }
        }
        println!("{name} at {apart} m: {over} torpedoes over, {hurt} hit, {was} health left");
        ensure!(over >= 3 && hurt == over, "{name}: {over} torpedoes over, {hurt} hit");
    }
    Ok(())
}

/// Each side's ship reaches the other's submarine at its depth with its depth
/// charges, standing or under way.
#[test]
fn depth_charges_hurt_a_submarine() -> Result<()> {
    let _turn = turn();
    let game = with_a_lake(Game::new()?);
    for (team, ship, sub, moves) in [
        (0, "battleship", "shark", false),
        (0, "battleship", "shark", true),
        (1, "galleon", "submarine", false),
        (1, "galleon", "submarine", true),
    ] {
        let (name, foe) = (ship, 1 - team);
        // The side of the middle it comes from.
        let side = if team == 0 { -80.0 } else { 80.0 };
        let mut rt = game.runtime(RuntimeConfig::default(), None)?;
        let mut world = rt.world_for(EXTENT << 24 | UNITS << 40, 1)?;
        for _ in 0..40 {
            rt.tick(&mut world, 1)?;
        }
        let find = |rt: &Runtime, w: &World, def: &str| -> Result<u64> {
            let rows = rt.rows(w, "Def")?;
            Ok(rows
                .into_iter()
                .find(|r| decode::<u64>(&r.1) == def_id(def))
                .context("a unit")?
                .0)
        };
        let (ship, sub) = (find(&rt, &world, ship)?, find(&rt, &world, sub)?);
        let stream = rt.schema.components.iter().find(|c| c.name == "Order").unwrap().id;
        let mid = 0.5 * EXTENT as f32;
        let tell = |rt: &mut Runtime, w: &mut World, commands: Vec<_>| -> Result<()> {
            let mut bundle = TickBundle::new(w.tick);
            bundle.commands.extend(commands);
            rt.tick_with(w, 1, &bundle).map(drop)
        };
        tell(
            &mut rt,
            &mut world,
            vec![
                ae_bot::stance_command(foe, stream, sub, Stance::HOLD, 0),
                ae_bot::stance_command(team, stream, ship, Stance::HOLD, 0),
                ae_bot::unit_command(team, stream, ship, ae_bot::MOVE, false, mid + side, mid),
                ae_bot::unit_command(foe, stream, sub, ae_bot::MOVE, false, mid - side, mid),
            ],
        )?;
        for _ in 0..1800 {
            rt.tick(&mut world, 1)?;
        }
        let mut go = vec![ae_bot::stance_command(
            team,
            stream,
            ship,
            Stance::AT_WILL,
            Stance::HOLD_POSITION,
        )];
        if moves {
            go.push(ae_bot::unit_command(
                foe,
                stream,
                sub,
                ae_bot::MOVE,
                false,
                mid - side,
                mid + 300.0,
            ));
        }
        tell(&mut rt, &mut world, go)?;
        let mut hurt = Vec::new();
        let mut was = 700u32;
        for _ in 0..400 {
            rt.tick(&mut world, 1)?;
            let row = |name: &str, e: u64| {
                rt.rows(&world, name)
                    .unwrap()
                    .into_iter()
                    .find(|r| r.0 == e)
                    .map(|r| r.1)
            };
            let Some(now) = row("Health", sub).map(|b| decode::<u32>(&b)) else {
                break;
            };
            if now < was {
                hurt.push(was - now);
            }
            was = now;
        }
        println!("{name} moves {moves}: hurt {hurt:?}");
        ensure!(hurt.len() >= 3, "{name} moves {moves}: hurt {hurt:?}");
    }
    Ok(())
}
