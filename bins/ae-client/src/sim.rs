//! The sim beside the renderer: Skirmish (`games/skirmish`) with the
//! engine's host systems on the map the terrain shows, ticked at the nav
//! service's rate on its own thread. After every tick the game's stream
//! systems fill the render world the client module reads, for the player's
//! allyteam (`--observer`) or a spectator (everything): the link's writer
//! ([`ae_render::units::RenderLink`]), which each module load replaces. The
//! allyteam's line of sight, radar and explored cells go to the terrain's
//! fog of war from the same tick's `Visibility` (`host(sensors)`).
//!
//! The player's orders are the client module's: it sends the game's command
//! records ([`UiInput::Send`]), which go into the tick bundle as the
//! observer's; the game decides what they may move.
//!
//! In a network game ([`Online`]) the ticks are the relay's bundles and
//! nothing else: the player's orders go to the relay and come back in one,
//! no bot plays the other side, and the observer is the player the relay
//! says this client is.
//!
//! A rematch ([`UiInput::Rematch`]) builds the world again on this thread and
//! has the rest of the client forget the last match ([`RenderLink::restart`],
//! [`GroundOut::restart`], the channels). In a network game the relay says
//! when, once every player has asked.

use ae_ground::out::GroundOut;
use ae_nav::math::TICK_SECONDS;
use ae_net::{DESYNC, DIFFERS, Emulator, IN_SYNC, Invite, REMATCH, REPLACED, Seat, State, Status};
use ae_net_client::{CHECKPOINT_EVERY, Session};
use ae_render::terrain::info::VisionGrid;
use ae_render::terrain::view::{VisionFeed, VisionFrame};
use ae_render::units::{RenderLink, UnitClass};
use ae_replay::Header;
use ae_sdk::vision::{IN_LOS, IN_RADAR, PREV_LOS};
use ae_sensors::{Bits, SensorGrid};
use ae_services::nav::{Map, NavPlugin};
use ae_services::sensors::{SENSOR_CELL, SensorsPlugin, Visibility};
use ae_services::spatial::SpatialPlugin;
use ae_sim::input::{Command, TickBundle};
use ae_sim::runtime::snapshot::Origin;
use ae_sim::runtime::{Runtime, RuntimeConfig, StreamStats, World};
use ae_ui_sdk::{Connection, Player};
use anyhow::{Context, Result};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// One nav agent in [`Sim::census`]: `mode` is `ae_nav::service::UnitMode`
/// as a number.
#[cfg(test)]
#[derive(Clone, Copy, Debug)]
pub struct CensusRow {
    pub entity: u64,
    pub ally: u32,
    pub mode: u32,
    pub x: f32,
    pub y: f32,
}

/// The observer that sees everything (`games/skirmish/src/view.rs`'s).
pub const SPECTATOR: u32 = u32::MAX;

#[derive(Clone, Debug)]
pub struct SimOptions {
    pub map: Map,
    /// Cells across and down ([`NavPlugin::map_cells`]).
    pub map_cells: [i32; 2],
    pub units: u32,
    pub workers: usize,
    /// The crossing game's `quake` tick (1..=255; 0: none): rock squares,
    /// then raised squares a tick later, landing with the nav repairs.
    pub quake: u8,
    /// Allyteams (`NavPlugin::teams`; 0: none).
    pub teams: u32,
    /// Draw the world as this allyteam sees it (needs teams): its view
    /// table and its vision on the terrain. `None`: everything.
    pub observer: Option<u32>,
    /// Skirmish: a bot plays the observer's allyteam too (`--battle`); the
    /// other allyteams always have one.
    pub own_bot: bool,
    /// `games/<game>`: `crossing`, `skirmish` or `scripted`.
    pub game: String,
    /// The game's content: packages and content directories, in mount
    /// order (its catalogue spawns its units).
    pub mounts: ae_vfs::Vfs,
    /// The game parameter, if not the game's default.
    pub param: Option<u64>,
    /// The second game parameter (`--param2`, `--crater-scale`; 0: none).
    pub param2: u64,
    /// The sim module from a package (else `games/<game>` is built).
    pub wasm: Option<Arc<Vec<u8>>>,
    /// A map package's terrain and start points ([`Map::Loaded`]).
    pub loaded_map: Option<(Arc<ae_nav::terrain::Terrain>, Vec<[f32; 2]>)>,
    /// The map's start terrain, made once and shared with the renderer's
    /// source (`NavPlugin::terrain`); `None`: nav generates its own.
    pub terrain: Option<Arc<ae_nav::terrain::Terrain>>,
    /// Start points (world units) in place of the map's own (`--battle2`'s
    /// two sides of the bridge); empty: the map's.
    pub starts: Vec<[f32; 2]>,
    /// `--model`: classes drawn with a model (and the animation service's
    /// models, by name).
    pub models: Vec<crate::models::ClassModel>,
    /// A hash of the models `--model` gave, which the content does not have
    /// (`None`: none were given).
    pub own_models: Option<u128>,
    /// The channels the sim sends on and the client module reads (the
    /// game's effects); the default has none.
    pub channels: ae_store::channel::Channels,
    /// A save's image the first match goes on from (a rematch begins anew).
    pub load: Option<Arc<Vec<u8>>>,
    /// Saves asked for while a match played alone runs.
    pub saves: crate::saves::Jobs,
}

/// `--connect`: a game through `ae-relay`.
#[derive(Clone, Debug)]
pub struct Online {
    pub trust_images: bool,
    pub relay: std::net::SocketAddr,
    pub invite: Invite,
    /// The mounted packages, `name@version` in mount order: every player's
    /// must be the same.
    pub packages: Vec<String>,
    /// A bad network for what this client sends: latency and jitter in ms,
    /// and the part lost (tests).
    pub emulate: (u64, u64, f64),
    /// When after the first tick the network is cut, and for how long (tests).
    pub outage: Option<(Duration, Duration)>,
    /// Where the HUD finds how everyone does.
    pub players: PlayersFeed,
}

/// Everyone in a network game, as last known; empty without a game.
pub type PlayersFeed = Arc<Mutex<Arc<[Player]>>>;

/// What the HUD learns of a seat's status; `me` is this client's.
fn player(s: &Status, me: Option<Seat>) -> Player {
    let ms = |d: Duration| d.as_millis() as u32;
    Player {
        seat: match s.seat {
            Seat::Player(n) => ae_ui_sdk::Seat::Player(n),
            Seat::Spectator(n) => ae_ui_sdk::Seat::Spectator(n),
        },
        you: Some(s.seat) == me,
        connection: match s.state {
            State::Waiting => Connection::Waiting,
            State::Connected => Connection::Connected,
            State::CatchingUp => Connection::CatchingUp,
            State::Silent => Connection::Silent,
            State::Lost => Connection::Lost,
            State::Left => Connection::Left,
            State::Differs => Connection::Differs,
        },
        quiet_ms: ms(s.quiet),
        ping_ms: ms(s.rtt),
        cpu: s.load as f32 / 100.0,
        behind_ms: ms(s.behind),
        rematch: s.rematch,
    }
}

/// A player's action from the window, in world coordinates.
#[derive(Clone, Debug)]
pub enum UiInput {
    /// Cycle through the available allyteam observers.
    NextObserver,
    /// The player wants another match ([`Next::Rematch`]).
    Rematch,
    /// Command records the client module sent for the sim (`guest::send`):
    /// whole records of the game's command stream `stream`, made while
    /// observer epoch `epoch` was shown ([`UiView::epoch`]). Those from
    /// before an observer change, of a stream that is not a command stream
    /// or not a whole number of records, are dropped.
    Send { stream: u64, bytes: Vec<u8>, epoch: u64 },
}

/// What the window hands the sim thread.
pub type UiQueue = Arc<Mutex<Vec<UiInput>>>;

/// Room for the skirmish factories' units beyond the starting ones: two
/// factories make about 30 a minute, so this lasts over four hours.
pub const PRODUCTION_ROOM: u32 = 8192;

/// The slowest the client goes. There is no upper limit: `+` doubles the
/// multiplier, and once the requested tick length is below what a tick
/// costs, the sim thread simply runs flat out.
pub const MIN_SPEED: f32 = 0.25;

/// The sim's tick-rate multiplier, shared by the window (which changes it)
/// and the sim thread (which schedules ticks by it), and whether it is
/// paused.
#[derive(Clone, Debug)]
pub struct SimSpeed {
    speed: Arc<AtomicU32>,
    paused: Arc<AtomicBool>,
    /// An open menu holds the sim, whatever the player's own pause says.
    held: Arc<AtomicBool>,
    /// A network game's: the relay sets the pace, for every player.
    fixed: bool,
}

impl Default for SimSpeed {
    fn default() -> Self {
        Self {
            speed: Arc::new(AtomicU32::new(1.0f32.to_bits())),
            paused: Arc::new(AtomicBool::new(false)),
            held: Arc::new(AtomicBool::new(false)),
            fixed: false,
        }
    }
}

impl SimSpeed {
    pub fn current(&self) -> f32 {
        f32::from_bits(self.speed.load(Ordering::Relaxed))
    }

    /// The relay's pace: neither the speed nor the pause changes.
    pub fn fixed() -> Self {
        Self {
            fixed: true,
            ..Self::default()
        }
    }

    pub fn is_fixed(&self) -> bool {
        self.fixed
    }

    fn set(&self, speed: f32) -> f32 {
        if self.fixed {
            return self.current();
        }
        self.speed.store(speed.to_bits(), Ordering::Relaxed);
        speed
    }

    /// Nothing ticks: the player's pause, or a menu's.
    pub fn paused(&self) -> bool {
        self.paused.load(Ordering::Relaxed) || self.held.load(Ordering::Relaxed)
    }

    pub fn paused_by_player(&self) -> bool {
        self.paused.load(Ordering::Relaxed)
    }

    /// Hold the sim for a menu, or let it go on (if the player did not pause
    /// it). Returns whether it is held: a network game's is not.
    pub fn hold(&self, on: bool) -> bool {
        let held = on && !self.fixed;
        self.held.store(held, Ordering::Relaxed);
        held
    }

    /// Pause if running, resume if paused; returns the new state.
    pub fn toggle_pause(&self) -> bool {
        let paused = !self.paused_by_player() && !self.fixed;
        self.paused.store(paused, Ordering::Relaxed);
        paused
    }

    /// Twice as fast, with no upper limit (the sim becomes compute-bound).
    pub fn faster(&self) -> f32 {
        self.set((self.current() * 2.0).min(f32::MAX))
    }

    /// Start at `speed` (`--sim-speed`; at least [`MIN_SPEED`]).
    pub fn starting_at(speed: f32) -> Self {
        let s = Self::default();
        s.go_at(speed);
        s
    }

    /// Go at `speed` (at least [`MIN_SPEED`]).
    pub fn go_at(&self, speed: f32) {
        self.set(speed.max(MIN_SPEED));
    }

    /// Half as fast (clamped at [`MIN_SPEED`]).
    pub fn slower(&self) -> f32 {
        self.set((self.current() * 0.5).max(MIN_SPEED))
    }

    /// For the title bar: `0.5x`, `1x`, `16x`, `32x`, `64x`.
    pub fn label(&self) -> String {
        let speed = self.current();
        if speed >= 1e9 {
            format!("{speed:.0e}x")
        } else {
            format!("{speed}x")
        }
    }
}

/// The skirmish sides' colours, linear BT.709: the icons' blue and orange-red
/// (`client/skirmish/src/icons.rs`, `SIDES`, there in sRGB).
const SIDES: [[f32; 3]; 2] = [[0.0331, 0.2633, 1.0], [1.0, 0.1066, 0.0137]];

/// Looks of the skirmish game's `Look.class`, in their side's colour, seen by
/// either side: the robots' factory and the four mechs (allyteam 0's), the
/// four monsters and the demons' den (allyteam 1's; `games/skirmish`'s
/// `FACTIONS`), then the aircraft: the robots' two, the monsters' two, and
/// either side's scout; then each side's shipyard, ship, submarine and crawler.
pub const SKIRMISH_LOOKS: [[f32; 3]; 24] = [
    SIDES[0], SIDES[0], SIDES[0], SIDES[0], SIDES[0], SIDES[1], SIDES[1], SIDES[1], SIDES[1], SIDES[1], SIDES[0],
    SIDES[0], SIDES[1], SIDES[1], SIDES[0], SIDES[1], SIDES[0], SIDES[0], SIDES[0], SIDES[0], SIDES[1], SIDES[1],
    SIDES[1], SIDES[1],
];
/// Those of them that are on the water's surface: the shipyards and ships.
const AFLOAT: [usize; 4] = [16, 17, 20, 21];

/// A test guest's enemies are tinted towards it.
const ENEMY_TINT: [f32; 3] = [0.95, 0.15, 0.1];

impl SimOptions {
    /// The models by name: the `--model` ones, then the content's
    /// (`models/*.aemodel`) not named so. The sim's model service and the
    /// render link (the scene module's `ae_model` imports) get the same.
    pub fn models_by_name(&self) -> Result<Vec<(String, Arc<ae_model::Model>)>> {
        let mut out: Vec<(String, Arc<ae_model::Model>)> =
            self.models.iter().map(|m| (m.name.clone(), m.model.clone())).collect();
        for f in self.mounts.list("models", "aemodel")? {
            let name = f.trim_start_matches("models/").trim_end_matches(".aemodel").to_string();
            // The props' (`models/props/`) are the renderer's alone.
            if name.contains('/') {
                continue;
            }
            if !out.iter().any(|(n, _)| *n == name) {
                let model =
                    ae_model::Model::from_bytes(&self.mounts.read(&f)?).with_context(|| format!("model {f}"))?;
                out.push((name, Arc::new(model)));
            }
        }
        Ok(out)
    }

    /// The wrecks of units with a clip (`models/wrecks/*.aemodel`), the
    /// renderer's alone, by the id the module asks about a still class's
    /// model by (`ae_render_abi::module::model::still`): their `Break` clips.
    fn still_models(&self) -> Result<Vec<(u64, Arc<ae_model::Model>)>> {
        let mut out = Vec::new();
        for f in self.mounts.list("models/wrecks", "aemodel")? {
            let name = f.trim_start_matches("models/wrecks/").trim_end_matches(".aemodel");
            let model = ae_model::Model::from_bytes(&self.mounts.read(&f)?).with_context(|| format!("model {f}"))?;
            if !model.clips.is_empty() {
                let id = ae_render_abi::module::model::still(ae_abi::name_id(name));
                out.push((id, Arc::new(model)));
            }
        }
        Ok(out)
    }

    /// The sim module's bytes: the package's, or `games/<game>`'s as it was
    /// last built, read once.
    pub fn module(&mut self) -> Result<Arc<Vec<u8>>> {
        if self.wasm.is_none() {
            self.wasm = Some(Arc::new(ae_sim::build::built_game(&self.game)?));
        }
        Ok(self.wasm.clone().unwrap())
    }

    /// The render world's link, with the sim module's components and the
    /// models (the scene module asks about them: `ae_model` imports).
    pub fn render_link(&mut self) -> Result<Arc<RenderLink>> {
        let schema = ae_sim::schema::Schema::from_module(&self.module()?)?;
        let mut models: std::collections::BTreeMap<_, _> = self
            .models_by_name()?
            .into_iter()
            .map(|(n, m)| (ae_sdk::anim::model_id(&n), m))
            .collect();
        models.extend(self.still_models()?);
        Ok(Arc::new(
            RenderLink::new(schema.render_components()).with_models(models),
        ))
    }

    /// What every player of a network game must have the same, as
    /// `ae-headless` describes its world too.
    pub fn header(&mut self, packages: &[String]) -> Result<Header> {
        anyhow::ensure!(
            self.starts.is_empty(),
            "a network game starts at the map's own start points"
        );
        Header::of(
            ae_version::ENGINE,
            &self.module()?,
            [self.param(), self.param2],
            self.config(packages)?,
            CHECKPOINT_EVERY,
        )
    }

    /// What the world's snapshots say of it, and are checked against: as
    /// `ae-headless` and a network game say it, and what only a game played
    /// alone can have besides.
    pub fn origin(&self) -> Result<Origin> {
        let mut config = self.config(&[])?;
        if !self.starts.is_empty() {
            config.insert("starts".into(), format!("{:?}", self.starts));
        }
        if let Some(hash) = self.own_models {
            config.insert("own_models".into(), format!("{hash:032x}"));
        }
        Ok(ae_replay::origin(ae_version::ENGINE, config))
    }

    /// Whether `image` is a save of this world, and what differs if not.
    pub fn accepts(&mut self, image: &[u8]) -> Result<()> {
        let header = ae_sim::runtime::snapshot::Header::read(image)?;
        let module = self.module()?;
        let here = Header::of(ae_version::ENGINE, &module, [0; 2], BTreeMap::new(), CHECKPOINT_EVERY)?;
        header.check(
            here.module_hash,
            here.schema_hash,
            [self.param(), self.param2],
            &self.origin()?,
        )
    }

    /// The content's and the host plugins' configuration.
    fn config(&self, packages: &[String]) -> Result<BTreeMap<String, String>> {
        let mut config = BTreeMap::new();
        if !self.mounts.is_empty() {
            config = Header::content(self.mounts.content_hash()?, packages);
        }
        config.extend(self.plugin().config());
        Ok(config)
    }

    fn plugin(&self) -> NavPlugin {
        let mut base = match &self.loaded_map {
            Some((terrain, starts)) => NavPlugin::loaded(terrain.clone(), starts.clone()),
            None => NavPlugin::new(self.map, self.map_cells[0]),
        };
        if !self.starts.is_empty() {
            base.starts = self.starts.clone();
        }
        if let Some(terrain) = &self.terrain {
            base.terrain = Some(Arc::clone(terrain));
        }
        NavPlugin {
            teams: if self.skirmish() { 0 } else { self.teams },
            ..base
        }
    }

    /// The loaded map's props (a map with sides of `extent` metres).
    fn props(&self, extent: [f32; 2]) -> Result<Option<ae_map::props::Props>> {
        if self.loaded_map.is_none() {
            return Ok(None);
        }
        ae_map::props::Props::load(&self.mounts, ae_map::props::PROPS_JSON, extent)
    }

    pub fn skirmish(&self) -> bool {
        self.game == "skirmish"
    }

    /// Allyteams the views cover (the skirmish always has two).
    pub fn allies(&self) -> u32 {
        if self.skirmish() { 2 } else { self.teams }
    }

    /// The vision grid of an observer (`host(sensors)`'s sensor grid).
    pub fn vision_grid(&self) -> VisionGrid {
        let [w, h] = self.plugin().extent();
        let g = SensorGrid::new(w, h, SENSOR_CELL);
        VisionGrid {
            width: g.width,
            height: g.height,
            cell_size: g.cell_size,
        }
    }

    /// The game parameter: `--param`, or the game's default (a test guest's:
    /// unit count and quake tick; skirmish: the map's shorter side and `--units`
    /// units a side, at most 65,535).
    pub fn param(&self) -> u64 {
        self.param.unwrap_or(if self.skirmish() {
            (self.map_cells[0].min(self.map_cells[1]) as u64 * 8) << 24 | (self.units as u64).min(0xFFFF) << 40
        } else {
            self.units as u64 | (self.quake as u64) << 24
        })
    }

    /// Units the renderer has room for (`UnitsSetup::capacity`; rows past
    /// it are not drawn). Skirmish: both sides' starting units and aircraft (from
    /// the parameters), the factories, and [`PRODUCTION_ROOM`] for the
    /// factories' units; other games: `units`.
    pub fn unit_capacity(&self) -> u32 {
        if !self.skirmish() {
            return self.units;
        }
        let p = self.param();
        let each = match (p >> 40) & 0xFFFF {
            0 => 6,
            n => n,
        };
        let second = match p >> 56 {
            0 => each,
            n => n,
        };
        let aircraft: u64 = [16, 32, 48].map(|from| (self.param2 >> from) & 0xFFFF).iter().sum();
        (each + second + 2 * aircraft) as u32 + 2 + PRODUCTION_ROOM
    }

    /// One look per movement class of the map: ships and hovercraft float. With an observer, the
    /// same classes again for enemies (tinted red; Skirmish's looks have
    /// their side's colour already), then one for blips (grey; their class is
    /// not known).
    pub fn classes(&self) -> Vec<UnitClass> {
        let own = self.own_classes();
        if self.observer.is_none() {
            return own;
        }
        let tint = |c: [f32; 3]| std::array::from_fn(|k| c[k] * 0.35 + ENEMY_TINT[k] * 0.65);
        let sides = self.skirmish();
        let enemy = own.iter().map(|c| UnitClass {
            color: if sides { c.color } else { tint(c.color) },
            gamut: ae_render::colorspace::Gamut::Bt709,
            floats: c.floats,
        });
        own.iter()
            .copied()
            .chain(enemy)
            .chain([UnitClass {
                gamut: ae_render::colorspace::Gamut::Bt709,
                color: [0.6, 0.6, 0.6],
                floats: false,
            }])
            .collect()
    }

    pub fn own_classes(&self) -> Vec<UnitClass> {
        const COLORS: [[f32; 3]; 5] = [
            [0.95, 0.75, 0.10],
            [0.80, 0.12, 0.08],
            [0.92, 0.92, 0.96],
            [0.10, 0.80, 0.90],
            [0.75, 0.20, 0.85],
        ];
        if self.skirmish() {
            return SKIRMISH_LOOKS
                .iter()
                .enumerate()
                .map(|(look, &color)| UnitClass {
                    gamut: ae_render::colorspace::Gamut::Bt709,
                    color,
                    floats: AFLOAT.contains(&look),
                })
                .collect();
        }
        self.plugin()
            .map_profiles()
            .iter()
            .enumerate()
            .map(|(i, p)| UnitClass {
                color: COLORS[i % COLORS.len()],
                gamut: ae_render::colorspace::Gamut::Bt709,
                floats: p.medium.on_surface(),
            })
            .collect()
    }
}

/// The sim and its world, on the thread that made them.
pub struct Sim {
    /// Before `rt`: fields drop in order, and the world's columns live in
    /// the runtime's memory.
    world: World,
    rt: Runtime,
    workers: usize,
    /// The allyteam streamed for ([`SPECTATOR`]: everything), and how many
    /// there are to cycle through (0: no observer).
    observer: u32,
    allies: u32,
    /// Observer changes so far: a selection names the epoch it was made in.
    epoch: u64,
    /// Where the observer's vision goes.
    vision: Option<Arc<VisionFeed>>,
    /// Skirmish: the bots of the allyteams no player plays.
    bots: Vec<ae_bot::SkirmishBot>,
    /// The last stream's rows and requests.
    pub streamed: StreamStats,
}

impl Sim {
    /// The world; nav's ground versions go to `ground`, if given.
    pub fn new(o: &SimOptions, ground: Option<Arc<GroundOut>>) -> Result<Self> {
        let wasm = match &o.wasm {
            Some(w) => w.to_vec(),
            None => ae_sim::build::built_game(&o.game)?,
        };
        let mut nav = NavPlugin { ground, ..o.plugin() };
        nav.props = o.props(nav.extent())?.map(Arc::new);
        let spatial = SpatialPlugin::new(nav.extent(), 64.0);
        let sensors = SensorsPlugin::new(nav.extent());
        let cfg = RuntimeConfig {
            max_workers: o.workers,
            ..RuntimeConfig::default()
        };
        let mut plugins: Vec<Arc<dyn ae_sim::host::HostPlugin>> =
            vec![Arc::new(nav), Arc::new(spatial), Arc::new(sensors)];
        if !o.mounts.is_empty() {
            let schema = ae_sim::schema::Schema::from_module(&wasm)?;
            let catalog = ae_catalog::Catalog::load(&o.mounts, "defs", &schema).context("the content's catalogue")?;
            plugins.push(Arc::new(ae_services::catalog::CatalogPlugin::new(Arc::new(catalog))));
        }
        let models = o.models_by_name()?;
        plugins.push(Arc::new(ae_services::model::ModelPlugin::shared(models)));
        let mut rt = Runtime::with_hosts(&wasm, cfg, plugins)?;
        // What the game sends to the client module (its effects), read by
        // its stream systems.
        rt.set_channels(o.channels.clone());
        let world = rt.world_with([o.param(), o.param2], o.workers)?;
        let observer = match o.observer {
            Some(ally) => {
                anyhow::ensure!(ally < o.allies(), "observer {ally} of {} allyteams", o.allies());
                ally
            }
            None => SPECTATOR,
        };
        let bots = match o.skirmish() {
            true => ae_bot::SkirmishBot::pair(&rt)?
                .into_iter()
                .filter(|b| o.own_bot || o.observer != Some(b.ally))
                .collect(),
            false => Vec::new(),
        };
        Ok(Self {
            world,
            rt,
            workers: o.workers,
            observer,
            allies: o.observer.map_or(0, |_| o.allies()),
            epoch: 0,
            vision: None,
            bots,
            streamed: StreamStats::default(),
        })
    }

    /// What its world is made of ([`SimOptions::origin`]): for the saves it
    /// makes and loads.
    pub fn set_origin(&mut self, origin: Origin) {
        self.rt.set_origin(origin);
    }

    /// Begin from a save in place of the world, which a refused save leaves
    /// as it is; the save's tick.
    pub fn load(&mut self, image: &[u8]) -> Result<u64> {
        self.rt.join_snapshot(&mut self.world, image)?;
        Ok(self.world.tick)
    }

    /// The world as it is between two ticks, for a save.
    pub fn capture(&self) -> Result<ae_sim::runtime::snapshot::Capture> {
        self.rt.capture(&self.world)
    }

    pub fn tick_now(&self) -> u64 {
        self.world.tick
    }

    /// Publish the observer's vision here (with an observer).
    pub fn with_vision(mut self, feed: Arc<VisionFeed>) -> Self {
        self.set_vision(feed);
        self
    }

    pub fn set_vision(&mut self, feed: Arc<VisionFeed>) {
        self.vision = Some(feed);
    }

    /// The observer the UI shows ([`SPECTATOR`] for a spectator), its
    /// epoch and tick. A spectator has a view too: the HUD learns of each
    /// new tick from it.
    pub fn ui_view(&self) -> Option<UiView> {
        Some(UiView {
            ally: self.observer,
            epoch: self.epoch,
            tick: self.world.tick,
        })
    }

    pub fn tick(&mut self) -> Result<()> {
        self.tick_with(&[])
    }

    /// The bitmap of `flag` (`ae_sdk::vision`) of allyteam `ally` (tests).
    #[cfg(test)]
    pub fn plane(&self, ally: usize, flag: u8) -> Vec<u64> {
        let v = Visibility::of(&self.rt, &self.world).expect("the sim's visibility");
        v.sides[ally].plane(&v.grid, flag).to_vec()
    }

    /// The entities of allyteam `ally` (tests).
    #[cfg(test)]
    pub fn units_of(&self, ally: u32) -> Vec<u64> {
        self.rt
            .rows(&self.world, "Team")
            .unwrap()
            .into_iter()
            .filter(|(_, b)| u32::from_le_bytes(b[..4].try_into().unwrap()) == ally)
            .map(|(e, _)| e)
            .collect()
    }

    /// The skirmish game's bases (tests).
    #[cfg(test)]
    pub fn bases(&self) -> Option<[(f32, f32); 2]> {
        ae_bot::bases(&self.rt, &self.world).unwrap()
    }

    /// Every nav agent's allyteam, nav mode and position (tests).
    #[cfg(test)]
    pub fn census(&self) -> Vec<CensusRow> {
        let rows = |c: &str| -> std::collections::BTreeMap<u64, Vec<u8>> {
            self.rt.rows(&self.world, c).unwrap().into_iter().collect()
        };
        let (team, pos) = (rows("Team"), rows("Position"));
        let u32_at = |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        rows("NavMode")
            .into_iter()
            .filter_map(|(entity, m)| {
                let (t, p) = (team.get(&entity)?, pos.get(&entity)?);
                Some(CensusRow {
                    entity,
                    ally: u32_at(t, 0),
                    mode: u32_at(&m, 0),
                    x: f32::from_bits(u32_at(p, 0)),
                    y: f32::from_bits(u32_at(p, 4)),
                })
            })
            .collect()
    }

    /// The entities of `ids` that are the observer's own units.
    #[cfg(test)]
    pub(crate) fn own(&self, ids: &[u64]) -> Result<Vec<u64>> {
        if self.observer == SPECTATOR || ids.is_empty() {
            return Ok(Vec::new());
        }
        let own: std::collections::BTreeSet<u64> = self
            .rt
            .rows(&self.world, "Team")?
            .into_iter()
            .filter(|(_, bytes)| {
                bytes.len() >= 4 && u32::from_le_bytes(bytes[..4].try_into().unwrap()) == self.observer
            })
            .map(|(e, _)| e)
            .collect();
        Ok(ids.iter().copied().filter(|e| own.contains(e)).collect())
    }

    /// One tick with the player's actions since the last, and the bots'.
    pub fn tick_with(&mut self, inputs: &[UiInput]) -> Result<()> {
        if inputs.iter().any(|input| matches!(input, UiInput::NextObserver)) && self.allies > 0 {
            self.switch_observer((self.observer + 1) % self.allies)?;
        }
        let mut bundle = TickBundle::new(self.world.tick);
        self.orders(inputs, &mut bundle.commands)?;
        self.bot_orders(&mut bundle.commands)?;
        self.run(&bundle)
    }

    /// One tick of `bundle`, as it is.
    pub fn run(&mut self, bundle: &TickBundle) -> Result<()> {
        self.rt.tick_with(&mut self.world, self.workers, bundle)?;
        Ok(())
    }

    /// What the bots here order.
    pub fn bot_orders(&self, commands: &mut Vec<Command>) -> Result<()> {
        for b in &self.bots {
            b.commands(&self.rt, &self.world, commands)?;
        }
        Ok(())
    }

    /// Take this seat of a network game, before its first tick. A player has
    /// the allyteam of its number: see the world as it, with its bot if
    /// `bot`; the others' are not here. A spectator sees all of it.
    pub fn join(&mut self, seat: Seat, bot: bool) -> Result<()> {
        let Seat::Player(player) = seat else {
            self.bots.clear();
            self.watch();
            return Ok(());
        };
        anyhow::ensure!(
            player < self.allies,
            "the relay has more players than the game's {} sides",
            self.allies
        );
        self.bots.retain(|b| bot && b.ally == player);
        self.switch_observer(player)
    }

    pub fn digest(&self) -> Result<ae_sim::runtime::Digest> {
        self.rt.digest(&self.world)
    }

    /// The player's actions as commands: the records the client module sent,
    /// one command each, as the observer's (a spectator gives none).
    pub fn orders(&self, inputs: &[UiInput], commands: &mut Vec<Command>) -> Result<()> {
        if self.observer == SPECTATOR {
            return Ok(());
        }
        for input in inputs {
            let UiInput::Send { stream, bytes, epoch } = input else {
                continue;
            };
            if *epoch != self.epoch {
                continue;
            }
            let size = match self.rt.schema.component(*stream) {
                Some(c) if self.rt.is_command_stream(*stream) && c.size > 0 => c.size as usize,
                _ => {
                    eprintln!("orders: stream {stream:#x} is not a command stream; dropped");
                    continue;
                }
            };
            if bytes.len() % size != 0 {
                eprintln!("orders: {} bytes are not whole records of {size}; dropped", bytes.len());
                continue;
            }
            commands.extend(bytes.chunks_exact(size).map(|record| Command {
                player: self.observer,
                stream: *stream,
                bytes: record.to_vec(),
            }));
        }
        Ok(())
    }

    /// See everything, every cell of the map in sight.
    fn watch(&mut self) {
        self.observer = SPECTATOR;
        self.epoch += 1;
        let Some(feed) = &self.vision else {
            return;
        };
        let mut all = Bits::new(feed.grid.width, feed.grid.height);
        for y in 0..all.height {
            all.set_span(y, 0, all.width - 1);
        }
        feed.publish(Arc::new(VisionFrame {
            tick: self.world.tick,
            radar: vec![0; all.words.len()],
            explored: all.words.clone(),
            los: all.words,
        }));
    }

    pub fn switch_observer(&mut self, ally: u32) -> Result<()> {
        anyhow::ensure!(self.allies > 0, "no observer to switch");
        anyhow::ensure!(ally < self.allies, "unknown observer {ally}");
        if self.observer == ally {
            return Ok(());
        }
        self.observer = ally;
        self.epoch += 1;
        Ok(())
    }

    /// Stream the tick into the module's render world (none before a module
    /// is loaded), interpolated over `period` of wall time (zero: none),
    /// and publish the observer's vision.
    pub fn stream(&mut self, link: &RenderLink, period: Duration) -> Result<()> {
        let (rt, world, observer, workers) = (&mut self.rt, &mut self.world, self.observer, self.workers);
        let stats = link.write(|writer| -> Result<StreamStats> {
            let mut frame = writer.begin();
            let stats = rt.stream(world, observer, workers, &mut frame)?;
            frame.publish_as(world.tick, period, observer);
            Ok(stats)
        });
        if let Some(stats) = stats {
            self.streamed = stats?;
        }
        self.publish_vision();
        Ok(())
    }

    /// The observer's side of the sim's `Visibility` (a spectator has none:
    /// [`Self::watch`] published its).
    fn publish_vision(&self) {
        let Some(feed) = &self.vision else {
            return;
        };
        let Some(visibility) = Visibility::of(&self.rt, &self.world) else {
            return;
        };
        let (grid, Some(side)) = (visibility.grid, visibility.sides.get(self.observer as usize)) else {
            return;
        };
        if (feed.grid.width, feed.grid.height) != (grid.width, grid.height) {
            return;
        }
        let plane = |flag| side.plane(&grid, flag).to_vec();
        feed.publish(Arc::new(VisionFrame {
            tick: self.world.tick,
            los: plane(IN_LOS),
            explored: plane(PREV_LOS),
            radar: plane(IN_RADAR),
        }));
    }
}

#[derive(Clone, Debug, Default)]
pub struct SimStats {
    pub tick: u64,
    /// Rows the last stream wrote.
    pub units: usize,
    /// Mean over the last report interval.
    pub tick_ms: f64,
    pub capture_ms: f64,
    /// Achieved tick rate over the last report interval, as a multiple of
    /// the nav rate (what the machine can actually run).
    pub actual_speed: f32,
    /// Ticks run late (the sim could not keep the tick rate).
    pub late: u64,
    pub ready: bool,
    /// The sim stopped with an error (printed when it happened).
    pub failed: bool,
    /// A network game's state, for the title bar.
    pub online: Option<String>,
}

/// Who the UI shows the world as: the observer's allyteam ([`SPECTATOR`]:
/// everything), its epoch (observer changes so far: a selection names its
/// epoch) and the last streamed tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UiView {
    pub ally: u32,
    pub epoch: u64,
    pub tick: u64,
}

pub type UiViewFeed = Arc<Mutex<Option<UiView>>>;

/// Holds the sim's first tick until it opens: the window's first frame
/// (or the sim's stop).
#[derive(Default)]
struct Gate {
    open: Mutex<bool>,
    opened: Condvar,
}

impl Gate {
    fn open(&self) {
        *self.open.lock().unwrap_or_else(|p| p.into_inner()) = true;
        self.opened.notify_all();
    }

    fn is_open(&self) -> bool {
        *self.open.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn wait(&self) {
        let open = self.open.lock().unwrap_or_else(|p| p.into_inner());
        drop(
            self.opened
                .wait_while(open, |open| !*open)
                .unwrap_or_else(|p| p.into_inner()),
        );
    }
}

/// The sim thread.
pub struct SimThread {
    stop: Arc<AtomicBool>,
    gate: Arc<Gate>,
    stats: Arc<Mutex<SimStats>>,
    handle: Option<JoinHandle<Result<()>>>,
}

impl SimThread {
    /// Build the world and tick it at the nav rate times `speed`, streaming
    /// into `link` and publishing nav's ground versions to `ground`. When
    /// `held`, the first match's first tick (an online game's connection)
    /// waits for [`SimThread::go`]: the window's first frame.
    #[allow(clippy::too_many_arguments)]
    pub fn start(
        held: bool,
        o: SimOptions,
        link: Arc<RenderLink>,
        ground: Arc<GroundOut>,
        vision: Option<Arc<VisionFeed>>,
        ui: UiQueue,
        speed: SimSpeed,
        ui_view: Option<UiViewFeed>,
        online: Option<Online>,
    ) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let gate = Arc::new(Gate::default());
        if !held {
            gate.open();
        }
        let stats = Arc::new(Mutex::new(SimStats::default()));
        let (stop2, gate2, stats2) = (stop.clone(), gate.clone(), stats.clone());
        let handle = std::thread::Builder::new()
            .name("sim".into())
            .spawn(move || {
                ae_threads::place(ae_threads::Role::Sim);
                let result = run(
                    o,
                    &link,
                    ground,
                    vision,
                    ui,
                    speed,
                    ui_view.as_ref(),
                    online,
                    &stop2,
                    &gate2,
                    &stats2,
                );
                if let Err(error) = &result {
                    if let Some(feed) = &ui_view {
                        *feed.lock().unwrap_or_else(|p| p.into_inner()) = None;
                    }
                    eprintln!("sim failed: {error:#} (--units 0 runs without the sim)");
                    stats2.lock().unwrap_or_else(|p| p.into_inner()).failed = true;
                }
                result
            })
            .expect("spawn the sim thread");
        Self {
            stop,
            gate,
            stats,
            handle: Some(handle),
        }
    }

    /// Let the sim tick (once its world is built).
    pub fn go(&self) {
        self.gate.open();
    }

    /// Whether [`SimThread::go`] was called (or the sim was not held).
    pub fn going(&self) -> bool {
        self.gate.is_open()
    }

    pub fn stats(&self) -> SimStats {
        self.stats.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    pub fn stop(mut self) -> Result<SimStats> {
        self.stop.store(true, Ordering::Relaxed);
        self.gate.open();
        if let Some(handle) = self.handle.take() {
            handle
                .join()
                .map_err(|_| anyhow::anyhow!("the sim thread panicked"))??;
        }
        Ok(self.stats())
    }
}

/// Where each tick goes: the module's render world, the HUD's view and the
/// window's numbers.
struct Show<'a> {
    link: &'a RenderLink,
    ui_view: Option<&'a UiViewFeed>,
    stats: &'a Mutex<SimStats>,
    /// Since the last report: ticks, their time and their streams', ms.
    count: u32,
    tick_sum: f64,
    capture_sum: f64,
    since: Instant,
    /// What the player is to know of the world before this one, said
    /// before every state until this world is at the game's present.
    note: Option<String>,
}

impl Show<'_> {
    fn restored(&mut self, sim: &mut Sim, ui: &UiQueue) {
        sim.epoch = sim.epoch.wrapping_add(1);
        sim.streamed = StreamStats::default();
        ui.lock().unwrap_or_else(|p| p.into_inner()).clear();
        if let Some(feed) = self.ui_view {
            *feed.lock().unwrap_or_else(|p| p.into_inner()) = None;
        }
        self.link.restart();
        self.reset();
    }

    /// Forget what is not reported yet.
    fn reset(&mut self) {
        (self.tick_sum, self.capture_sum, self.count) = (0.0, 0.0, 0);
        self.since = Instant::now();
    }

    /// The tick that began at `t0` ran: show it over the next `period`. Its
    /// time and its stream's, ms.
    fn tick(&mut self, sim: &mut Sim, t0: Instant, period: Duration, late: u64) -> Result<(f64, f64)> {
        let t1 = Instant::now();
        sim.stream(self.link, period)?;
        let (tick_ms, stream_ms) = ((t1 - t0).as_secs_f64() * 1e3, t1.elapsed().as_secs_f64() * 1e3);
        if let Some(feed) = self.ui_view {
            *feed.lock().unwrap_or_else(|p| p.into_inner()) = sim.ui_view();
        }
        self.tick_sum += tick_ms;
        self.capture_sum += stream_ms;
        self.count += 1;
        let elapsed = self.since.elapsed().as_secs_f32();
        if self.count == 30 || elapsed >= 0.5 {
            let actual_speed = if elapsed > 0.0 {
                self.count as f32 * TICK_SECONDS / elapsed
            } else {
                0.0
            };
            let mut s = self.stats.lock().unwrap_or_else(|p| p.into_inner());
            *s = SimStats {
                tick: sim.world.tick,
                units: sim.streamed.rows,
                tick_ms: self.tick_sum / self.count as f64,
                capture_ms: self.capture_sum / self.count as f64,
                actual_speed,
                late,
                ready: true,
                failed: false,
                online: s.online.take(),
            };
            drop(s);
            self.reset();
        }
        Ok((tick_ms, stream_ms))
    }

    fn online(&self, state: String) {
        let state = match &self.note {
            Some(note) => format!("{note}; {state}"),
            None => state,
        };
        self.stats.lock().unwrap_or_else(|p| p.into_inner()).online = Some(state);
    }
}

/// What comes after a match.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Next {
    /// Nothing: the window closes, or the network game is over.
    Over,
    /// Another, from the start.
    Rematch,
    /// The same network game again with a new world: the relay sent this
    /// one away, as it differed from the game's.
    Again,
}

#[allow(clippy::too_many_arguments)]
fn run(
    mut o: SimOptions,
    link: &RenderLink,
    ground: Arc<GroundOut>,
    vision: Option<Arc<VisionFeed>>,
    ui: UiQueue,
    speed: SimSpeed,
    ui_view: Option<&UiViewFeed>,
    online: Option<Online>,
    stop: &AtomicBool,
    gate: &Gate,
    stats: &Mutex<SimStats>,
) -> Result<()> {
    let header = online.as_ref().map(|n| o.header(&n.packages)).transpose()?;
    let online = online.zip(header);
    let origin = ae_render::startup::phase("content hashed", || o.origin())?;
    // The map's ground before any match changed it.
    let start = o.terrain.as_ref().map(|t| Arc::clone(&t.ground));
    let mut again = false;
    // The world before this one was sent away: said until this one is live.
    let mut note = None;
    loop {
        let started = Instant::now();
        let mut sim = ae_render::startup::phase("sim world built", || Sim::new(&o, Some(ground.clone())))?;
        sim.set_origin(origin.clone());
        if let Some(feed) = &vision {
            sim = sim.with_vision(feed.clone());
        }
        eprintln!(
            "sim: {} game, {} workers, world built in {:.2} s",
            o.game,
            o.workers,
            started.elapsed().as_secs_f32()
        );
        if !again {
            gate.wait();
            if stop.load(Ordering::Relaxed) {
                return Ok(());
            }
        }
        if again {
            // What was clicked since is about the last match's units.
            ui.lock().unwrap_or_else(|p| p.into_inner()).clear();
        }
        let mut show = Show {
            link,
            ui_view,
            stats,
            count: 0,
            tick_sum: 0.0,
            capture_sum: 0.0,
            since: Instant::now(),
            note: note.take(),
        };
        let next = match &online {
            Some((n, header)) => {
                // Only now: the game starts when every player is there.
                let (latency, jitter, loss) = n.emulate;
                let net = Emulator::new(latency, jitter, loss, 1);
                let mut session = Session::connect(n.relay, n.invite, header.clone(), net)?;
                if n.trust_images {
                    session.trust_images();
                }
                if let Some((after, length)) = n.outage.filter(|_| !again) {
                    session.cut(after, length);
                }
                let played = play_online(&mut sim, session, o.own_bot, &ui, &n.players, &mut show, stop);
                if !matches!(played, Ok(Next::Rematch | Next::Again)) {
                    // No game: nobody in it.
                    *n.players.lock().unwrap_or_else(|p| p.into_inner()) = Arc::default();
                }
                played?
            }
            None => {
                let load = match (o.load.take(), std::env::var_os("AE_LOAD_SNAPSHOT")) {
                    (None, Some(path)) if !again => Some(Arc::new(ae_sim::runtime::snapshot::read_file(path)?)),
                    (load, _) => load,
                };
                if let Some(image) = load {
                    let tick = ae_render::startup::phase("save restored", || sim.load(&image))
                        .context("the save could not be loaded")?;
                    eprintln!("sim: goes on from a save, at tick {tick}");
                    show.restored(&mut sim, &ui);
                    sim.stream(show.link, Duration::from_secs_f32(TICK_SECONDS))?;
                }
                play_alone(&mut sim, &ui, &speed, &o.saves, &mut show, stop)?
            }
        };
        if next == Next::Over {
            return Ok(());
        }
        match next {
            Next::Again => {
                note = Some(format!("was out of sync at tick {}, joined again", sim.world.tick));
                eprintln!(
                    "network game: joining again with a new world (the last was at tick {})",
                    sim.world.tick
                )
            }
            _ => eprintln!("rematch: the match ended at tick {}", sim.world.tick),
        }
        // Nothing of the last match stays: its world, its effects, what the
        // client module and the HUD kept, and its craters.
        drop(sim);
        link.restart();
        o.channels.clear();
        if let Some(feed) = ui_view {
            *feed.lock().unwrap_or_else(|p| p.into_inner()) = None;
        }
        if let Some(start) = &start {
            ground.restart(Arc::clone(start));
        }
        again = true;
    }
}

/// `AE_AUTOSAVE=FILE`: the world goes to FILE every `AE_SNAPSHOT_EVERY`
/// ticks (1,800 unless set; 0: never), alone and in a network game alike.
///
/// Keep one write in flight. Wait for it when the match ends so a rematch
/// cannot race the previous save to the same destination.
struct Autosave {
    path: Option<std::ffi::OsString>,
    every: u64,
    job: Option<std::thread::JoinHandle<()>>,
}
impl Drop for Autosave {
    fn drop(&mut self) {
        if let Some(job) = self.job.take()
            && job.join().is_err()
        {
            eprintln!("autosave worker panicked");
        }
    }
}
impl Autosave {
    fn from_env() -> Result<Self> {
        Ok(Self {
            path: std::env::var_os("AE_AUTOSAVE"),
            every: std::env::var("AE_SNAPSHOT_EVERY").map_or(Ok(1800u64), |s| s.parse())?,
            job: None,
        })
    }

    /// After a tick: save if this one is due. A failure is said, and the
    /// game goes on.
    fn tick(&mut self, sim: &Sim) {
        let Some(path) = self.path.clone() else { return };
        if self.every == 0 || !sim.world.tick.is_multiple_of(self.every) {
            return;
        }
        if let Err(e) = self.submit(sim, path) {
            eprintln!("autosave failed at tick {} ({e:#})", sim.world.tick);
        }
    }

    fn submit(&mut self, sim: &Sim, path: std::ffi::OsString) -> Result<()> {
        if self.job.as_ref().is_some_and(|job| !job.is_finished()) {
            return Ok(());
        }
        if let Some(job) = self.job.take()
            && job.join().is_err()
        {
            eprintln!("autosave worker panicked");
        }
        let capture = sim.rt.capture(&sim.world)?;
        self.job = Some(std::thread::Builder::new().name("autosave".into()).spawn(move || {
            if let Err(e) = capture
                .encode()
                .and_then(|bytes| ae_sim::runtime::snapshot::write_file(path, &bytes))
            {
                eprintln!("autosave failed ({e:#})");
            }
        })?);
        Ok(())
    }
}

/// Tick at the nav rate times `speed`, and make the `saves` asked for.
fn play_alone(
    sim: &mut Sim,
    ui: &UiQueue,
    speed: &SimSpeed,
    saves: &crate::saves::Jobs,
    show: &mut Show,
    stop: &AtomicBool,
) -> Result<Next> {
    let mut writer = crate::saves::Writer::default();
    let mut autosave = Autosave::from_env()?;
    let mut rate = speed.current();
    let mut period = Duration::from_secs_f32(TICK_SECONDS / rate);
    let mut next = Instant::now();
    let mut late = 0;
    let mut par = ParWindow::from_env();
    while !stop.load(Ordering::Relaxed) {
        // (While paused too: a game saves from its menu.)
        writer.poll(sim, saves);
        if speed.paused() {
            // No ticks while paused; on resume, schedule from now and do
            // not let the idle time count against the measured tick rate.
            next = Instant::now();
            show.reset();
            std::thread::sleep(Duration::from_millis(2));
            continue;
        }
        let new_rate = speed.current();
        if new_rate != rate {
            // Schedule from now: the old period no longer applies.
            rate = new_rate;
            period = Duration::from_secs_f32(TICK_SECONDS / rate);
            next = Instant::now();
        }
        if let Some(p) = &mut par {
            p.before(sim.world.tick, late);
        }
        let t0 = Instant::now();
        let inputs = std::mem::take(&mut *ui.lock().unwrap_or_else(|p| p.into_inner()));
        if inputs.iter().any(|i| matches!(i, UiInput::Rematch)) {
            writer.finish(sim, saves);
            return Ok(Next::Rematch);
        }
        sim.tick_with(&inputs)?;
        autosave.tick(sim);
        // Interpolate over the tick length the viewer actually sees.
        let (tick_ms, stream_ms) = show.tick(sim, t0, period, late)?;
        if let Some(p) = &mut par {
            p.after(sim.world.tick, tick_ms, stream_ms, late, sim.streamed.rows);
        }
        if !period.is_zero() {
            next += period;
            let now = Instant::now();
            if now < next {
                std::thread::sleep(next - now);
            } else {
                late += 1;
                if now - next > period * 8 {
                    // Too far behind to catch up: drop the backlog.
                    next = now;
                }
            }
        }
    }
    writer.finish(sim, saves);
    Ok(Next::Over)
}

/// Run the relay's bundles, each when it is due on this client's clock
/// (`ae_net::playout`), until the game or the window closes. After the game
/// the world stays as it was.
///
/// A world behind the game (the connection was lost, or the window opened
/// again) runs as fast as it can and is shown [`SHOW_EVERY`]: the effects of
/// the ticks between are never seen, and the player's orders wait for the
/// present.
fn play_online(
    sim: &mut Sim,
    mut session: Session,
    bot: bool,
    ui: &UiQueue,
    players: &PlayersFeed,
    show: &mut Show,
    stop: &AtomicBool,
) -> Result<Next> {
    let mut joined = None;
    // Ticks whose bundle came after the one before had been shown in full.
    let mut late = 0;
    let mut shown_until: Option<Instant> = None;
    // Since when ticks are run but not shown.
    let mut shown = Instant::now();
    let mut was_connected = false;
    let mut autosave = Autosave::from_env()?;
    show.online("connecting to the relay".into());
    while !stop.load(Ordering::Relaxed) {
        session.poll()?;
        if session.accept_snapshot(&mut sim.rt, &mut sim.world)? {
            show.restored(sim, ui);
            shown_until = None;
        }
        if let Some(closed) = session.closed() {
            if closed.code == Some(REMATCH) {
                show.online("rematch: waiting for the others".into());
                return Ok(Next::Rematch);
            }
            if joined.is_none() && show.note.take().is_some() {
                // This world's seat was sent away, and the relay takes it
                // no more: the game goes on without this client.
                let how = format!("out of the game: {}", closed.reason);
                eprintln!("network game: {how}");
                show.online(how);
                return Ok(Next::Over);
            }
            anyhow::ensure!(joined.is_some(), "no game with the relay: {}", closed.reason);
            if closed.code == Some(DIFFERS) {
                // Whatever made this world differ: the game goes on, and
                // how this client comes back to it is the relay's choice.
                eprintln!(
                    "network game: out of sync, sent away at tick {} ({})",
                    sim.world.tick, closed.reason
                );
                show.online(format!("out of sync at tick {}: joining again", sim.world.tick));
                // The HUD's players panel says so of this player too, until
                // the relay's next word on everyone.
                let mut feed = players.lock().unwrap_or_else(|p| p.into_inner());
                let marked = feed.iter().map(|p| Player {
                    connection: if p.you { Connection::Differs } else { p.connection },
                    ..*p
                });
                *feed = marked.collect();
                return Ok(Next::Again);
            }
            let how = match closed.code {
                Some(IN_SYNC) => "game over".to_string(),
                Some(DESYNC) => format!("game over: the worlds differ ({})", closed.reason),
                Some(REPLACED) => "this player joined from elsewhere".to_string(),
                _ => format!("disconnected: {}", closed.reason),
            };
            eprintln!(
                "network game: {how}, at tick {}; {}",
                sim.world.tick,
                network(&session, late)
            );
            show.online(how);
            return Ok(Next::Over);
        }
        if let Some(seat) = session.seat().filter(|_| joined.is_none()) {
            sim.join(seat, bot)?;
            joined = Some(seat);
            eprintln!("network game: joined as {seat}");
            show.online(format!("{seat}, waiting for the others"));
        }
        if let Some(all) = session.statuses() {
            let all = all.iter().map(|s| player(s, joined)).collect();
            *players.lock().unwrap_or_else(|p| p.into_inner()) = all;
        }
        if joined.is_some() && session.connected() != was_connected {
            was_connected = !was_connected;
            let tick = sim.world.tick;
            match (was_connected, session.behind()) {
                (false, _) => {
                    eprintln!("network game: connection lost at tick {tick}");
                    show.online("connection lost, trying again".into());
                }
                (true, 0) => {}
                (true, behind) => eprintln!("network game: {behind} ticks to catch up from tick {tick}"),
            }
        }
        let inputs = std::mem::take(&mut *ui.lock().unwrap_or_else(|p| p.into_inner()));
        if inputs.iter().any(|i| matches!(i, UiInput::Rematch)) {
            session.rematch()?;
        }
        let mut orders = Vec::new();
        let live = session.live();
        if live {
            sim.orders(&inputs, &mut orders)?;
        }
        let due = session.due();
        if due && live {
            sim.bot_orders(&mut orders)?;
        }
        session.order(orders)?;
        if due && let Some((bundle, period)) = session.take() {
            let t0 = Instant::now();
            sim.run(&bundle)?;
            // The game's present: not a world behind it.
            if session.live() {
                autosave.tick(sim);
            }
            if session.live() {
                late += (live && shown_until.is_some_and(|t| t0 > t + Duration::from_millis(5))) as u64;
                show.tick(sim, t0, period, late)?;
                shown_until = Some(t0 + period);
            } else if shown.elapsed() >= SHOW_EVERY {
                shown = Instant::now();
                show.tick(sim, t0, SHOW_EVERY, late)?;
                if session.connected() {
                    show.online(format!("catching up, {} ticks behind", session.behind()));
                }
            }
            if session.live() && show.note.take().is_some() {
                eprintln!("network game: at the game's present again, tick {}", sim.world.tick);
            }
            if let Some(seat) = joined.filter(|_| session.live() && sim.world.tick.is_multiple_of(15)) {
                show.online(format!("{seat}, {}", network(&session, late)));
            }
        }
        if session.wants_digest() {
            session.report(&sim.digest()?)?;
            session.publish_snapshot(&sim.rt, &sim.world)?;
        }
        session.flush()?;
        if !session.due() {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    eprintln!(
        "network game: left at tick {}; {}",
        sim.world.tick,
        network(&session, late)
    );
    session.leave();
    Ok(Next::Over)
}

/// How often a world that catches up is shown.
const SHOW_EVERY: Duration = Duration::from_millis(33);

/// How the connection does, and what the ticks' delay follows from it.
fn network(session: &Session, late: u64) -> String {
    format!(
        "round trip {:.0} ms, ticks held {:.0} ms, {late} late",
        session.rtt().as_secs_f64() * 1e3,
        session.held().as_secs_f64() * 1e3
    )
}

/// `AE_PAR_STATS=FROM-TO[,EVERY]`: parallel-section statistics and
/// per-thread CPU use (`ae_profile::par`) over sim ticks FROM to TO, printed
/// at TO, or every EVERY ticks (each window on its own). Measurement only.
struct ParWindow {
    /// The current window's first tick, its end, the last window's end.
    from: u64,
    end: u64,
    to: u64,
    every: u64,
    started: Option<(Instant, Vec<ae_profile::par::ThreadSample>, u64)>,
    tick_ms: Vec<f64>,
    stream_ms: Vec<f64>,
}

impl ParWindow {
    fn from_env() -> Option<Self> {
        let v = std::env::var("AE_PAR_STATS").ok()?;
        let (range, every) = match v.split_once(',') {
            Some((r, e)) => (r, e.trim().parse::<u64>().ok().filter(|&e| e > 0)),
            None => (v.as_str(), Some(u64::MAX)),
        };
        let parsed = range
            .split_once('-')
            .and_then(|(a, b)| Some((a.trim().parse::<u64>().ok()?, b.trim().parse::<u64>().ok()?)))
            .filter(|(a, b)| a < b)
            .zip(every);
        let Some(((from, to), every)) = parsed else {
            eprintln!("AE_PAR_STATS={v}: expected FROM-TO[,EVERY] (sim ticks, FROM < TO); ignored");
            return None;
        };
        eprintln!("par stats: ticks {from} to {to}");
        Some(Self {
            from,
            end: to.min(from.saturating_add(every)),
            to,
            every,
            started: None,
            tick_ms: Vec::new(),
            stream_ms: Vec::new(),
        })
    }

    /// Before the tick that makes the world's tick `tick + 1`.
    fn before(&mut self, tick: u64, late: u64) {
        if tick == self.from && self.started.is_none() {
            ae_profile::par::reset();
            ae_profile::par::enable(true);
            self.started = Some((Instant::now(), ae_profile::par::threads(), late));
        }
    }

    fn after(&mut self, tick: u64, tick_ms: f64, stream_ms: f64, late: u64, units: usize) {
        let Some((started, before, late0)) = &self.started else {
            return;
        };
        self.tick_ms.push(tick_ms);
        self.stream_ms.push(stream_ms);
        if tick < self.end {
            return;
        }
        let wall_ns = started.elapsed().as_nanos() as u64;
        ae_profile::par::enable(false);
        let groups = ae_profile::par::thread_groups(before, &ae_profile::par::threads());
        let median = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v.get(v.len() / 2).copied().unwrap_or(0.0)
        };
        let n = self.tick_ms.len();
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
        let (tick_mean, stream_mean) = (mean(&self.tick_ms), mean(&self.stream_ms));
        let (tick_median, stream_median) = (median(&mut self.tick_ms), median(&mut self.stream_ms));
        let rate = n as f64 / (wall_ns as f64 / 1e9);
        let mut out = format!(
            "par stats, ticks {} to {tick} ({n} ticks, {} late, {rate:.1} ticks/s = {:.2}x, {units} units streamed): tick mean {tick_mean:.3} median {tick_median:.3} ms, stream mean {stream_mean:.3} median {stream_median:.3} ms\n",
            self.from,
            late - late0,
            rate * TICK_SECONDS as f64,
        );
        out += "  parallel sections (par: threads busy on average; thr: threads that ran pieces; peak: pieces running at once, every pool):\n";
        out += &ae_profile::par::format_report(&ae_profile::par::report());
        out += &format!(
            "  threads over {:.1} ms (wait: runnable, no CPU free):\n",
            wall_ns as f64 / 1e6
        );
        out += &ae_profile::par::format_thread_groups(&groups, wall_ns);
        let gauges = ae_profile::par::gauges();
        if !gauges.is_empty() {
            out += "  counts, one sample a tick (or a call):\n";
            out += &ae_profile::par::format_gauges(&gauges);
        }
        eprint!("{out}");
        self.tick_ms.clear();
        self.stream_ms.clear();
        self.started = None;
        if tick < self.to {
            // The next window starts with the next tick.
            self.from = tick;
            self.end = self.to.min(tick.saturating_add(self.every));
            self.before(tick, late);
        } else {
            self.from = u64::MAX;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speed_doubles_without_a_ceiling() {
        let speed = SimSpeed::default();
        assert_eq!(speed.current(), 1.0);
        assert_eq!(speed.faster(), 2.0);
        assert_eq!(speed.faster(), 4.0);
        assert_eq!(speed.slower(), 2.0);
        assert_eq!(speed.faster(), 4.0);
        assert_eq!(speed.faster(), 8.0);
        assert_eq!(speed.faster(), 16.0);
        assert_eq!(speed.faster(), 32.0);
        assert_eq!(speed.faster(), 64.0);
        assert_eq!(speed.label(), "64x");
        for _ in 0..20 {
            speed.faster();
        }
        assert_eq!(speed.current(), 64.0 * 2f32.powi(20), "no top step");
        for _ in 0..60 {
            speed.slower();
        }
        assert_eq!(speed.current(), MIN_SPEED, "clamped at the bottom");
        assert_eq!(speed.slower(), MIN_SPEED);
    }

    /// Pausing holds the rate (speed changes still apply on resume) and
    /// reports the new state, so the window can mirror it on the renderer.
    #[test]
    fn pause_toggles_without_changing_the_rate() {
        let speed = SimSpeed::default();
        assert!(!speed.paused());
        assert!(speed.toggle_pause());
        assert!(speed.paused());
        assert_eq!(speed.current(), 1.0);
        assert_eq!(speed.faster(), 2.0);
        assert!(speed.paused(), "a speed change does not resume");
        assert!(!speed.toggle_pause());
        assert!(!speed.paused());
        assert_eq!(speed.current(), 2.0);
    }
}
