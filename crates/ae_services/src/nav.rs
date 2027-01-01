//! The navigation service as host systems.
//!
//! * `nav_spawn` (tick 0): spawns the map's units, each with a `Position`,
//!   a `Body`, a `NavAgent`, a `NavMode` and a `Goal` (the map's destination
//!   for it; the engine does
//!   not act on goals, the game's systems decide when to order units), and
//!   with [`NavPlugin::teams`] set, a `Team` and a `Sensor`.
//! * `nav` (every tick): one `NavService` step over every entity with a
//!   `Position`, a `Body`, a `NavAgent` and a `NavMode`.
//!
//! Each `nav` run:
//! 1. gathers the query's rows and finds each one's unit (a table by entity
//!    index);
//! 2. reconciles the service with them (skipped when nothing joined or
//!    left): units whose entity
//!    is gone are removed (one batch), new entities join in ascending entity
//!    order, taking their start position, radius, speed and profile from the
//!    row;
//! 3. turns the `MoveOrder` and `OrderPoint` events since its last run into
//!    group commands ([`group_orders`]);
//! 4. queues the terrain patch `ground` committed this tick, if any, with
//!    the version that made ([`crate::ground`]): the service's repair
//!    applies only its costs, onto that version. Then adds and removes the
//!    `CostOverlay`s in event order (each its own patch), and gives the
//!    units the `Push`es of theirs;
//! 5. steps the service on the bodies in service order (positions,
//!    velocities and radii from the rows) on the service's own thread pool,
//!    then writes positions, velocities and each agent's mode back;
//! 6. emits a `NavRepaired` for every terrain repair that landed in the
//!    step (a patch lands with its navigation repair, which starts at most
//!    every [`REPAIR_EVERY_MS`] of sim time and lands a fixed delay later;
//!    the patches waiting for a repair land with it, under one event);
//!
//! 7. emits a `Crushed` for every `Obstacle` a unit went through.
//!
//! * `nav_obstacles` (every tick, before `nav`; optional): the rows with a
//!   `Position` and an `Obstacle` as the service's obstacles
//!   ([`crate::obstacles`]).
//! * `map_props` (tick 0): a `MapProp` event per prop of the loaded map
//!   ([`NavPlugin::props`]).
//!
//! * `ground` (every tick, before `nav`; scheduled with it): commits the
//!   `TerrainEdit` and `TerrainCrater` events since its last run to the
//!   world's [`GroundStore`], which [`NavPlugin`]'s `instantiate` builds
//!   from the service's start ground (its pages shared, not copied), and
//!   hands `nav` the patch ([`crate::ground`]). With a [`GroundOut`]
//!   ([`NavPlugin::ground`]) it publishes there each commit that changed
//!   the ground. The ground a player sees follows the edits each tick, not
//!   the repairs. Its digest part is the store's.
//! * `ground_units`, `ground_fixed` (every tick, after `nav`; need
//!   `ground`): each row's `Ground`, the ground under its `Position` on the
//!   store's current version, for rows with a `NavAgent` (by its movement
//!   class: a surface mover on the water) and without one (on the bed).
//!
//! The service's own state (cohorts, slots, fields, jobs) is the system's
//! digest part. Driven by the same plan, it reaches the same state hash as
//! the standalone [`ae_nav::scenario`] run (`tests/crossing.rs`).

use ae_abi::engine::{
    BODY, COST_OVERLAY, CRUSHED, GOAL, MAP_PROP, MAP_START, MOVE_ORDER, NAV_AGENT, NAV_MODE, NAV_REPAIRED, ORDER_POINT,
    POSITION, PUSH, SENSOR, TEAM,
};
use ae_abi::{name_id, query};
use ae_ground::out::GroundOut;
use ae_ground::version::{GroundStore, GroundVersion};
use ae_nav::math::WorldPos;
use ae_nav::nav::{MovementProfile, min_clearance_cells, profiles_for, water_profiles};
use ae_nav::scenario::{self, Plan};
use ae_nav::service::{BodyColumns, CommandKind, CommandPayload, NavConfig, NavService, UnitSpec};
use ae_nav::terrain::Medium;
use ae_nav::terrain::{CellEdit, TerrainPatch};
use ae_sdk::nav::{
    ANY_DEPTH, Body, CELL_SIZE, CLASS_BYTES, CLASS_NAME_MAX, CLASSES_DATA, CostOverlay, Crushed, Goal, Ground, MapProp,
    MapStart, MoveOrder, NavAgent, NavMode, NavRepaired, OrderPoint, Position, Push, Sensor, Team, TerrainCrater,
    TerrainEdit, order, overlay, repaired, terrain,
};
use ae_sdk::{Component, Event};
use ae_sim::host::{HostCtx, HostDecl, HostInit, HostPlugin, HostSystem, bytes_of, expect_component};
use ae_sim::schedule::Cadence;
use ae_sim::schema::Schema;
use ae_store::Access;
use anyhow::{Context, Result, bail, ensure};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

/// Which map and units a world starts with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Map {
    /// [`scenario::water_crossing_plan`]: lakes and a river, all five
    /// movement classes.
    WaterCrossing,
    /// [`scenario::land_crossing_plan`]: pathsim's dry map.
    LandCrossing,
    /// [`scenario::coast_plan`]: the M16 water fixture (a coastline, a
    /// shelf, deep water and a river mouth), all five movement classes.
    Coast,
    /// [`NavPlugin::terrain`], a loaded map (`ae_map`), with the land map's
    /// movement classes; units of the map's own only when asked for.
    Loaded,
}

#[derive(Clone, Debug)]
pub struct NavPlugin {
    pub map: Map,
    /// The map's cells across and down (8 world units each). A generated map
    /// is square; 2560 is pathsim's full one.
    pub map_cells: [i32; 2],
    /// Where the world's ground commits go, each the tick `ground` commits
    /// it (render, tools): the latest ground version and the rects changed
    /// since a reader took it ([`GroundOut`]); `None` publishes none.
    /// One-way: the sim never waits on a reader, and nothing a reader does
    /// reaches the sim.
    pub ground: Option<Arc<GroundOut>>,
    /// Allyteams the map's units are split into (0: none, and no `Team` or
    /// `Sensor` components): see [`NavPlugin::allies`] and
    /// [`NavPlugin::sensor_of`].
    pub teams: u32,
    /// The map's start terrain, made beforehand: [`Map::Loaded`]'s
    /// terrain, or the map kind's own (`scenario::*_terrain` of
    /// `map_cells`) shared with a renderer that shows it, so the map is
    /// generated once. `None` (not for `Loaded`): the plugin generates it.
    pub terrain: Option<Arc<ae_nav::terrain::Terrain>>,
    /// The map's start points (world units), emitted by `map_starts`.
    pub starts: Vec<[f32; 2]>,
    /// The map's props, emitted by `map_props`.
    pub props: Option<Arc<ae_map::props::Props>>,
    /// The map's terrain as it starts (shared by the clones): the nav
    /// service's own when a world is built (`instantiate`), else made on the
    /// first `nav:ground` query. Made there, a generated map took about
    /// 0.9 s of a tick (2,560 cells a side).
    pub start: Arc<std::sync::OnceLock<Arc<ae_nav::terrain::Terrain>>>,
}

/// Line-of-sight radius per movement class of the crossing maps (scout,
/// heavy, ship, hovercraft, amphibious), world units.
pub const CLASS_LOS: [f32; 5] = [650.0, 300.0, 500.0, 450.0, 350.0];
/// One unit in this many carries a radar of [`RADAR_RANGE`].
pub const RADAR_EVERY: usize = 25;
pub const RADAR_RANGE: f32 = 2200.0;

/// Least sim time between two of nav's terrain repairs
/// (`NavConfig::repair_every_ms`). A repair drops nav's destination
/// contexts, so the edits of this long land together: the ground a player
/// sees follows them each tick ([`GroundOut`]), movement once they land.
pub const REPAIR_EVERY_MS: u64 = 2000;

impl Map {
    /// Its name in a replay's or a lockstep game's header.
    pub fn name(self) -> &'static str {
        match self {
            Map::WaterCrossing => "water",
            Map::LandCrossing => "land",
            Map::Coast => "coast",
            Map::Loaded => "package",
        }
    }
}

impl NavPlugin {
    /// What the header of a replay or a lockstep game says about the map.
    /// Start points given in place of the map's own are not in it.
    pub fn config(&self) -> [(String, String); 3] {
        [
            ("map".into(), self.map.name().into()),
            (
                "map_cells".into(),
                match self.map_cells {
                    [w, h] if w == h => w.to_string(),
                    [w, h] => format!("{w}x{h}"),
                },
            ),
            ("teams".into(), self.teams.to_string()),
        ]
    }

    /// A generated map, `map_cells` cells a side.
    pub fn new(map: Map, map_cells: i32) -> Self {
        Self {
            map,
            map_cells: [map_cells; 2],
            ground: None,
            teams: 0,
            terrain: None,
            // The coast fixture's own start points (M16.2): on dry land, so
            // `map_starts` and the skirmish game's bases use them instead
            // of its opposite-corner fallback.
            starts: match map {
                Map::Coast => scenario::coast_starts(map_cells),
                _ => Vec::new(),
            },
            props: None,
            start: Default::default(),
        }
    }

    /// A loaded map's terrain and start points ([`Map::Loaded`]).
    pub fn loaded(terrain: Arc<ae_nav::terrain::Terrain>, starts: Vec<[f32; 2]>) -> Self {
        Self {
            map: Map::Loaded,
            map_cells: [terrain.geom.cells_x, terrain.geom.cells_y],
            ground: None,
            teams: 0,
            terrain: Some(terrain),
            starts,
            props: None,
            start: Default::default(),
        }
    }

    /// The map's terrain as it starts: content (the map kind and size, or
    /// the terrain given), so `nav:ground` is a pure function of it.
    pub fn start_terrain(&self) -> &ae_nav::terrain::Terrain {
        self.start.get_or_init(|| match (&self.terrain, self.map) {
            (Some(t), _) => Arc::clone(t),
            (None, Map::WaterCrossing) => Arc::new(scenario::water_crossing_terrain(self.map_cells[0])),
            (None, Map::LandCrossing) => Arc::new(scenario::land_crossing_terrain(self.map_cells[0])),
            (None, Map::Coast) => Arc::new(scenario::coast_terrain(self.map_cells[0])),
            (None, Map::Loaded) => panic!("Map::Loaded without a terrain"),
        })
    }

    /// The allyteam of each of the map's units from their spawn x: units
    /// ranked by x (ties by plan order) and cut into `teams` equal shares,
    /// so the armies start side by side with a front between them.
    pub fn allies(&self, xs: &[f32]) -> Vec<u32> {
        let teams = self.teams.max(1) as usize;
        let mut order: Vec<usize> = (0..xs.len()).collect();
        order.sort_by(|&a, &b| xs[a].total_cmp(&xs[b]).then(a.cmp(&b)));
        let mut allies = vec![0; xs.len()];
        for (rank, &i) in order.iter().enumerate() {
            allies[i] = (rank * teams / xs.len().max(1)) as u32;
        }
        allies
    }

    /// The sensors of the map's unit `index` (plan order) of movement class
    /// `profile`: line of sight by class ([`CLASS_LOS`]), and every
    /// [`RADAR_EVERY`]th unit a radar.
    pub fn sensor_of(&self, index: usize, profile: u8) -> Sensor {
        let los = CLASS_LOS.get(profile as usize).copied().unwrap_or(400.0);
        let radar = if index.is_multiple_of(RADAR_EVERY) {
            RADAR_RANGE
        } else {
            0.0
        };
        Sensor { los, radar }
    }

    /// The unit count in a game parameter: its low 24 bits (the game owns
    /// the rest).
    pub fn units(param: u64) -> u32 {
        (param & 0xFF_FFFF) as u32
    }

    /// The service (without units) and the plan for `units` units, with
    /// these movement classes (see [`Self::profiles`]).
    pub fn plan(&self, units: u32, workers: usize, profiles: Vec<MovementProfile>) -> (NavService, Plan) {
        // A terrain given is the start (its ground's pages shared, not
        // copied); else the map kind's own is generated.
        let Some(terrain) = &self.terrain else {
            return match self.map {
                Map::WaterCrossing => scenario::water_crossing_plan_with(units, self.map_cells[0], workers, profiles),
                Map::LandCrossing => scenario::land_crossing_plan_with(units, self.map_cells[0], workers, profiles),
                Map::Coast => scenario::coast_plan_with(units, self.map_cells[0], workers, profiles),
                Map::Loaded => panic!("Map::Loaded without a terrain"),
            };
        };
        let terrain = (**terrain).clone();
        match self.map {
            Map::WaterCrossing => scenario::water_crossing_plan_on(units, terrain, workers, profiles),
            Map::LandCrossing => scenario::land_crossing_plan_on(units, terrain, workers, profiles),
            Map::Coast => scenario::coast_plan_on(units, terrain, workers, profiles),
            Map::Loaded => scenario::terrain_plan_with(units, terrain, workers, profiles),
        }
    }

    /// The map's own movement classes.
    pub fn map_profiles(&self) -> Vec<MovementProfile> {
        let cfg = NavConfig::default();
        match self.map {
            Map::WaterCrossing | Map::Coast => water_profiles(cfg.cell_size),
            Map::LandCrossing | Map::Loaded => profiles_for(cfg.cell_size, cfg.radius_scale),
        }
    }

    /// The classes a world uses: the module's ([`classes`]) if it declares
    /// any, else the map's. The map's plan spawns units of its own class
    /// indices, so the module must declare at least as many.
    pub fn profiles(&self, schema: &Schema) -> Result<Vec<MovementProfile>> {
        let map = self.map_profiles();
        let Some(game) = classes(schema)? else { return Ok(map) };
        ensure!(
            game.len() >= map.len(),
            "the module declares {} movement classes; the map's units use {}",
            game.len(),
            map.len()
        );
        Ok(game)
    }

    /// Answers [`query::NAV_FITS`].
    fn fits(&self, input: &[u8], out: &mut [u8]) -> Result<usize> {
        let name = query::NAV_FITS;
        ensure!(
            input.len() == 28 && out.len() >= 4,
            "{name}: {} bytes in, {} out",
            input.len(),
            out.len()
        );
        let word = |k: usize| u32::from_le_bytes(input[4 * k..4 * k + 4].try_into().unwrap());
        let [x, y, clearance, slope, min, max, hover] = [0, 1, 2, 3, 4, 5, 6].map(word);
        let bad = || format!("{name}: clearance {clearance}, slope {slope}, depths {min} to {max}, hover {hover}");
        ensure!(clearance <= 16 && hover <= 1, "{}", bad());
        let class = MovementProfile {
            id: 0,
            name: String::new(),
            clearance_cells: clearance as i32,
            max_slope: i16::try_from(slope).ok().with_context(bad)?,
            unit_radius: 0.0,
            base_speed: 0.0,
            medium: Medium {
                min_depth: depth(min).with_context(bad)?,
                max_depth: depth(max).with_context(bad)?,
                hover: hover == 1,
            },
            crush: 0,
        };
        let fits = class.fits(self.start_terrain(), ae_nav::math::CellPos::new(x as i32, y as i32));
        out[..4].copy_from_slice(&(fits as u32).to_le_bytes());
        Ok(4)
    }

    /// The map's sides in world units, x and y (it starts at the origin).
    pub fn extent(&self) -> [f32; 2] {
        self.map_cells
            .map(|n| n as f32 * ae_nav::service::NavConfig::default().cell_size)
    }
}

impl HostPlugin for NavPlugin {
    fn systems(&self) -> Vec<HostDecl> {
        let mut spawn = HostDecl::new("nav_spawn");
        spawn.creates = vec![POSITION, BODY, NAV_AGENT, NAV_MODE, GOAL];
        if self.teams > 0 {
            spawn.creates.extend([TEAM, SENSOR]);
        }
        spawn.cadence = Cadence::Once;
        let mut nav = HostDecl::new("nav");
        // A dying unit leaves the service's rows: not moved, not colliding.
        nav.query = vec![
            (POSITION, Access::Write),
            (BODY, Access::Write),
            (NAV_AGENT, Access::Read),
            (NAV_MODE, Access::Write),
            (ae_abi::engine::DYING, Access::Without),
        ];
        nav.reads_events = vec![MOVE_ORDER, ORDER_POINT, COST_OVERLAY, PUSH];
        nav.emits = vec![NAV_REPAIRED, CRUSHED];
        // `ground` commits the tick's terrain edits and hands nav the patch.
        nav.after = vec![crate::ground::NAME.into()];
        nav.after_scheduled = vec![crate::obstacles::NAME.into()];
        let mut starts = HostDecl::new("map_starts");
        starts.emits = vec![MAP_START];
        starts.cadence = Cadence::Once;
        let mut props = HostDecl::new("map_props");
        props.emits = vec![MAP_PROP];
        props.cadence = Cadence::Once;
        vec![
            spawn,
            nav,
            starts,
            props,
            crate::obstacles::decl(),
            crate::ground::decl(),
            crate::ground::units_decl(),
            crate::ground::fixed_decl(),
        ]
    }

    fn check(&self, name: &str, schema: &Schema) -> Result<()> {
        expect_component(schema, Position::SCHEMA)?;
        expect_component(schema, Body::SCHEMA)?;
        expect_component(schema, NavAgent::SCHEMA)?;
        expect_component(schema, NavMode::SCHEMA)?;
        match name {
            "map_starts" => expect_component(schema, <MapStart as Event>::SCHEMA).map(drop),
            "map_props" => expect_component(schema, <MapProp as Event>::SCHEMA).map(drop),
            crate::obstacles::NAME => expect_component(schema, ae_sdk::nav::Obstacle::SCHEMA).map(drop),
            crate::ground::NAME => {
                expect_component(schema, <TerrainEdit as Event>::SCHEMA)?;
                expect_component(schema, <TerrainCrater as Event>::SCHEMA).map(drop)
            }
            crate::ground::UNITS | crate::ground::FIXED => expect_component(schema, Ground::SCHEMA).map(drop),
            "nav_spawn" => {
                expect_component(schema, Goal::SCHEMA)?;
                if self.teams > 0 {
                    expect_component(schema, Team::SCHEMA)?;
                    expect_component(schema, Sensor::SCHEMA)?;
                }
                Ok(())
            }
            _ => {
                ensure!(
                    CELL_SIZE == ae_nav::service::NavConfig::default().cell_size,
                    "ae_sdk::nav::CELL_SIZE differs from the nav service's cell size"
                );
                for record in [
                    <MoveOrder as Event>::SCHEMA,
                    <OrderPoint as Event>::SCHEMA,
                    <NavRepaired as Event>::SCHEMA,
                    <CostOverlay as Event>::SCHEMA,
                    <Crushed as Event>::SCHEMA,
                    <Push as Event>::SCHEMA,
                ] {
                    expect_component(schema, record)?;
                }
                self.profiles(schema).map(drop)
            }
        }
    }

    fn queries(&self) -> Vec<u64> {
        vec![
            name_id(query::NAV_GROUND),
            name_id(query::NAV_WATER),
            name_id(query::NAV_FITS),
        ]
    }

    fn query(&self, op: u64, input: &[u8], out: &mut [u8]) -> Result<usize> {
        if op == name_id(query::NAV_FITS) {
            return self.fits(input, out);
        }
        let water = op == name_id(query::NAV_WATER);
        ensure!(water || op == name_id(query::NAV_GROUND), "query {op:#x} is not nav's");
        let name = if water { query::NAV_WATER } else { query::NAV_GROUND };
        ensure!(
            input.len() == 8 && out.len() >= 4,
            "{name}: {} bytes in, {} out",
            input.len(),
            out.len()
        );
        let at = |k: usize| i32::from_le_bytes(input[k..k + 4].try_into().unwrap());
        let t = self.start_terrain();
        let (w, h) = (t.geom.cells_x, t.geom.cells_y);
        // A cell off the map is the nearest on it: a shot may end on the
        // map's far edge, whose cell is one past the last.
        let (x, y) = (at(0).clamp(0, w - 1), at(4).clamp(0, h - 1));
        let value = match water {
            true => t.depth(x, y) as i32,
            false => t.ground.middle(x, y).max(t.water_level() as i32),
        };
        out[..4].copy_from_slice(&value.to_le_bytes());
        Ok(4)
    }

    fn instantiate(&self, init: &HostInit, schema: &Schema, names: &[&str]) -> Result<Vec<Box<dyn HostSystem>>> {
        // `ground` commits the terrain edits and hands them to `nav`: one
        // without the other would drop them.
        ensure!(
            names.contains(&crate::ground::NAME) == names.contains(&"nav"),
            "host systems `ground` and `nav` are scheduled together: `ground` commits the terrain edits `nav` repairs"
        );
        ensure!(
            names.contains(&crate::ground::NAME)
                || !names
                    .iter()
                    .any(|&n| n == crate::ground::UNITS || n == crate::ground::FIXED),
            "host systems `ground_units` and `ground_fixed` sample the ground `ground` commits: schedule `host(ground)` too"
        );
        let profiles = self.profiles(schema)?;
        let surface: Vec<bool> = profiles.iter().map(|p| p.medium.on_surface()).collect();
        let (service, plan) = self.plan(Self::units(init.param), init.workers, profiles);
        // The service's terrain before any edit is the map's start: share it
        // rather than generate it again on the first `nav:ground` query.
        // Edits replace the service's terrain, never change this one.
        if self.terrain.is_none() {
            self.start.get_or_init(|| Arc::clone(&service.terrain));
        }
        // The world's ground: its commits start from the service's start
        // ground, sharing its pages. `nav` and `ground` hold the one store.
        let start_ground = Arc::clone(&service.terrain.ground);
        let store = Arc::new(Mutex::new(GroundStore::new(Arc::clone(&start_ground))));
        let handoff = crate::ground::Handoff::default();
        let obstacles = crate::obstacles::Handoff::default();
        let geom = &service.terrain.geom;
        let (cell_size, cells) = (geom.cell_size, (geom.cells_x, geom.cells_y));
        // The spawner and the stepper are separate systems over one plan.
        let mut service = Some(service);
        let mut plan = Some(plan);
        names
            .iter()
            .map(|&name| -> Result<Box<dyn HostSystem>> {
                Ok(match name {
                    "nav_spawn" => Box::new(Spawner {
                        plan: plan.take().context("nav_spawn listed twice")?,
                        plugin: self.clone(),
                    }),
                    "nav" => {
                        let mut service = service.take().context("nav listed twice")?;
                        service.cfg.repair_every_ms = REPAIR_EVERY_MS;
                        Box::new(Nav::new(service, Arc::clone(&handoff), Arc::clone(&obstacles)))
                    }
                    crate::ground::NAME => Box::new(crate::ground::Ground::new(
                        Arc::clone(&store),
                        cell_size,
                        cells,
                        self.ground.clone(),
                        Arc::clone(&handoff),
                    )),
                    crate::ground::UNITS => Box::new(crate::ground::Sampler::new(
                        Arc::clone(&store),
                        cell_size,
                        Some(surface.clone()),
                        init.workers,
                    )),
                    crate::ground::FIXED => Box::new(crate::ground::Sampler::new(
                        Arc::clone(&store),
                        cell_size,
                        None,
                        init.workers,
                    )),
                    crate::obstacles::NAME => {
                        Box::new(crate::obstacles::Gather::new(self.extent(), Arc::clone(&obstacles)))
                    }
                    "map_props" => Box::new(MapProps {
                        props: self.props.clone(),
                        ground: Arc::clone(&start_ground),
                        cell_size,
                    }),
                    "map_starts" => Box::new(Starts {
                        starts: self.starts.clone(),
                        extent: self.extent(),
                    }),
                    other => bail!("no host system `{other}` in the nav plugin"),
                })
            })
            .collect()
    }
}

/// `map_starts`: one [`MapStart`] per start point, at tick 0.
struct Starts {
    starts: Vec<[f32; 2]>,
    extent: [f32; 2],
}

impl HostSystem for Starts {
    fn save(&self) -> Result<Vec<u8>> {
        Ok(Vec::new())
    }
    fn load(&mut self, bytes: &[u8], _: &mut ae_sim::host::Shared) -> Result<()> {
        anyhow::ensure!(bytes.is_empty(), "unexpected host state");
        Ok(())
    }

    fn run(&mut self, ctx: &mut HostCtx<'_>) -> Result<()> {
        for (index, &[x, y]) in self.starts.iter().enumerate() {
            ctx.emit(
                MAP_START,
                bytes_of(&MapStart {
                    index: index as u32,
                    count: self.starts.len() as u32,
                    x,
                    y,
                    extent_x: self.extent[0],
                    extent_y: self.extent[1],
                }),
            )?;
        }
        Ok(())
    }
}

/// `map_props`: one [`MapProp`] per prop of the map, at tick 0, in order.
struct MapProps {
    props: Option<Arc<ae_map::props::Props>>,
    /// As the map starts.
    ground: Arc<GroundVersion>,
    cell_size: f32,
}

impl MapProps {
    /// Where prop `p` is drawn: its model's origin's height and the level part
    /// of its up. As the client's `loadStill` (`units_common.glsl`).
    fn stands(&self, &ae_map::props::Prop(_, x, y, _, radius, sink, lean): &ae_map::props::Prop) -> [f32; 3] {
        let at = |x: f32, y: f32| ae_ground::sample::height(&self.ground, self.cell_size, x, y);
        let reach = radius.max(0.5 * self.cell_size);
        let sx = (at(x + reach, y) - at(x - reach, y)) / (2.0 * reach) * lean;
        let sz = (at(x, y + reach) - at(x, y - reach)) / (2.0 * reach) * lean;
        let len = ae_math::sqrt(sx * sx + 1.0 + sz * sz);
        [at(x, y) - sink, -sx / len, -sz / len]
    }
}

impl HostSystem for MapProps {
    fn save(&self) -> Result<Vec<u8>> {
        Ok(Vec::new())
    }
    fn load(&mut self, bytes: &[u8], _: &mut ae_sim::host::Shared) -> Result<()> {
        anyhow::ensure!(bytes.is_empty(), "unexpected host state");
        Ok(())
    }

    fn run(&mut self, ctx: &mut HostCtx<'_>) -> Result<()> {
        let Some(props) = &self.props else { return Ok(()) };
        let kinds: Vec<u64> = props.kinds.iter().map(|k| name_id(k)).collect();
        for (index, p) in props.props.iter().enumerate() {
            let [foot, nx, nz] = self.stands(p);
            ctx.emit(
                MAP_PROP,
                bytes_of(&MapProp {
                    kind: kinds[p.0 as usize],
                    index: index as u32,
                    radius: p.4,
                    x: p.1,
                    y: p.2,
                    turn: p.3,
                    foot,
                    nx,
                    nz,
                    sink: p.5,
                    lean: p.6,
                    reserved: 0,
                }),
            )?;
        }
        Ok(())
    }
}

struct Spawner {
    plan: Plan,
    plugin: NavPlugin,
}

impl HostSystem for Spawner {
    fn save(&self) -> Result<Vec<u8>> {
        Ok(Vec::new())
    }
    fn load(&mut self, bytes: &[u8], _: &mut ae_sim::host::Shared) -> Result<()> {
        anyhow::ensure!(bytes.is_empty(), "unexpected host state");
        Ok(())
    }

    fn run(&mut self, ctx: &mut HostCtx<'_>) -> Result<()> {
        let orders = self.plan.order_of();
        let allies = if self.plugin.teams > 0 {
            self.plugin
                .allies(&self.plan.units.iter().map(|u| u.pos.x).collect::<Vec<_>>())
        } else {
            Vec::new()
        };
        for (index, (spec, order)) in self.plan.units.iter().zip(orders).enumerate() {
            let pos = Position {
                x: spec.pos.x,
                y: spec.pos.y,
            };
            let body = Body {
                vx: 0.0,
                vy: 0.0,
                radius: spec.radius,
            };
            let agent = NavAgent {
                max_speed: spec.max_speed,
                profile: spec.profile_id as u32,
            };
            let mode = NavMode::default();
            let (group, to) = order.unwrap_or((0, spec.pos));
            let goal = Goal {
                x: to.x,
                y: to.y,
                group,
            };
            if self.plugin.teams > 0 {
                let (team, sensor) = (
                    Team { ally: allies[index] },
                    self.plugin.sensor_of(index, spec.profile_id),
                );
                ctx.spawn(&[
                    (POSITION, bytes_of(&pos)),
                    (BODY, bytes_of(&body)),
                    (NAV_AGENT, bytes_of(&agent)),
                    (NAV_MODE, bytes_of(&mode)),
                    (GOAL, bytes_of(&goal)),
                    (TEAM, bytes_of(&team)),
                    (SENSOR, bytes_of(&sensor)),
                ])?;
            } else {
                ctx.spawn(&[
                    (POSITION, bytes_of(&pos)),
                    (BODY, bytes_of(&body)),
                    (NAV_AGENT, bytes_of(&agent)),
                    (NAV_MODE, bytes_of(&mode)),
                    (GOAL, bytes_of(&goal)),
                ])?;
            }
        }
        Ok(())
    }
}

/// Row pointers of one entity, valid for one run.
#[derive(Clone, Copy)]
struct Row {
    entity: u64,
    pos: *mut Position,
    body: *mut Body,
    agent: *const NavAgent,
    mode: *mut NavMode,
}

/// The run's rows in service order, for the pool's threads.
struct Rows<'a> {
    rows: &'a [Row],
    order: &'a [u32],
}

// SAFETY: the pointers are the run's columns, which only the nav system
// touches while it runs; its threads each take other units, so other rows.
unsafe impl Send for Rows<'_> {}
unsafe impl Sync for Rows<'_> {}

impl Rows<'_> {
    fn of(&self, unit: usize) -> Row {
        self.rows[self.order[unit] as usize]
    }
}

/// No unit, or no row.
const NONE: u32 = u32::MAX;

/// Where an entity's unit is in [`Scratch::unit_of`].
fn entity_index(entity: u64) -> usize {
    entity as u32 as usize
}

/// Per-tick buffers, kept to reuse their allocations, and which unit is
/// which entity's.
#[derive(Default)]
struct Scratch {
    /// The query's rows, in its order.
    rows: Vec<Row>,
    /// Every unit's entity, in service order.
    entities: Vec<u64>,
    /// The unit (in service order) of each entity index, or [`NONE`]. An
    /// index is used again by a later entity: `entities` tells.
    unit_of: Vec<u32>,
    /// Row (in `rows`) of each unit, in service order.
    order: Vec<u32>,
    px: Vec<f32>,
    py: Vec<f32>,
    vx: Vec<f32>,
    vy: Vec<f32>,
    radius: Vec<f32>,
    modes: Vec<u8>,
}

struct Nav {
    service: NavService,
    used_groups: BTreeSet<u64>,
    scratch: Scratch,
    /// The patch `ground` committed this tick, with its version.
    handoff: crate::ground::Handoff,
    /// The obstacles as `nav_obstacles` found them, when they changed.
    obstacles: crate::obstacles::Handoff,
}

// Raw row pointers live only inside one `run`.
unsafe impl Send for Scratch {}

impl Nav {
    fn new(service: NavService, handoff: crate::ground::Handoff, obstacles: crate::obstacles::Handoff) -> Self {
        Self {
            service,
            used_groups: BTreeSet::new(),
            scratch: Scratch::default(),
            handoff,
            obstacles,
        }
    }
}

impl HostSystem for Nav {
    fn save(&self) -> Result<Vec<u8>> {
        self.freeze()?()
    }
    /// The groups and the service's state that changes, now; its fields
    /// and contexts in the second step (`NavService::freeze`).
    fn freeze(&self) -> Result<ae_sim::host::Frozen> {
        let groups = postcard::to_allocvec(&self.used_groups)?;
        let state = self.service.freeze()?;
        Ok(Box::new(move || state.encode_after(groups)))
    }
    fn load(&mut self, bytes: &[u8], shared: &mut ae_sim::host::Shared) -> Result<()> {
        let (groups, state) = postcard::take_from_bytes::<BTreeSet<u64>>(bytes)?;
        let ground = shared
            .get(&std::any::TypeId::of::<crate::ground::WorldGround>())
            .and_then(|v| v.downcast_ref::<crate::ground::WorldGround>())
            .map(|g| g.current())
            .transpose()?;
        self.service.load_with_ground(state, ground)?;
        self.used_groups = groups;
        for (i, unit) in self.service.units.iter().enumerate() {
            let index = entity_index(unit.entity);
            ensure!(
                index < 16_777_216 && (unit.profile_id as usize) < self.service.profiles.len(),
                "invalid nav entity"
            );
            if index >= self.scratch.unit_of.len() {
                self.scratch.unit_of.resize(index + 1, NONE);
            }
            ensure!(self.scratch.unit_of[index] == NONE, "duplicate nav entity");
            self.scratch.unit_of[index] = i as u32;
            self.scratch.entities.push(unit.entity);
        }
        Ok(())
    }

    fn run(&mut self, ctx: &mut HostCtx<'_>) -> Result<()> {
        let nav = &mut self.service;
        let s = &mut self.scratch;

        // Each step's time while `ae_profile::par` records (one thread:
        // the sections have no pieces).
        let timed = |name: &'static str, items: usize| ae_profile::par::section(name, items, 1, true);

        // 1. Rows, and each one's unit.
        let gather = timed("nav.plugin.gather", 0);
        s.rows.clear();
        s.order.clear();
        s.order.resize(s.entities.len(), NONE);
        // Rows of entities that have no unit yet.
        let mut new: Vec<usize> = Vec::new();
        for chunk in ctx.chunks() {
            let (positions, bodies, agents, modes) = unsafe {
                (
                    chunk.column::<Position>(0),
                    chunk.column::<Body>(1),
                    chunk.column::<NavAgent>(2),
                    chunk.column::<NavMode>(3),
                )
            };
            for (k, &entity) in chunk.entities.iter().enumerate() {
                let row = s.rows.len();
                s.rows.push(Row {
                    entity,
                    pos: &mut positions[k],
                    body: &mut bodies[k],
                    agent: &agents[k],
                    mode: &mut modes[k],
                });
                match s.unit_of.get(entity_index(entity)) {
                    Some(&u) if u != NONE && s.entities[u as usize] == entity => s.order[u as usize] = row as u32,
                    _ => new.push(row),
                }
            }
        }
        drop(gather);

        // 2. Reconcile units with rows, skipped when no unit joined or left
        // (an entity has one row, so equal counts with none new are the same
        // set).
        if !new.is_empty() || s.rows.len() != s.entities.len() {
            let reconcile = timed("nav.plugin.reconcile", s.rows.len().abs_diff(s.entities.len()));
            // In the service only: their entities are gone.
            let gone: Vec<usize> = (0..s.order.len()).filter(|&u| s.order[u] == NONE).collect();
            if !gone.is_empty() {
                let _remove = timed("nav.plugin.remove_units", gone.len());
                let entities: Vec<u64> = gone.iter().map(|&u| s.entities[u]).collect();
                nav.remove_units(&entities);
                // As the service does: the last unit takes the place of each
                // one gone, the highest place first.
                for &u in gone.iter().rev() {
                    s.unit_of[entity_index(s.entities[u])] = NONE;
                    s.entities.swap_remove(u);
                    s.order.swap_remove(u);
                    if let Some(&moved) = s.entities.get(u) {
                        s.unit_of[entity_index(moved)] = u as u32;
                    }
                }
            }
            let add = timed("nav.plugin.add_units", new.len());
            // New units join in ascending entity order.
            new.sort_unstable_by_key(|&k| s.rows[k].entity);
            for &k in &new {
                let r = s.rows[k];
                let (p, b, a) = unsafe { (*r.pos, *r.body, *r.agent) };
                ensure!(
                    (a.profile as usize) < nav.profiles.len(),
                    "entity {:#x}: movement profile {} of {}",
                    r.entity,
                    a.profile,
                    nav.profiles.len()
                );
                ensure!(
                    b.radius > 0.0 && a.max_speed >= 0.0,
                    "entity {:#x}: bad body radius {} or speed {}",
                    r.entity,
                    b.radius,
                    a.max_speed
                );
                // Paths are only as wide as the class's clearance.
                let class = &nav.profiles[a.profile as usize];
                ensure!(
                    min_clearance_cells(b.radius, nav.cfg.cell_size) <= class.clearance_cells,
                    "entity {:#x}: body radius {} needs more than movement class `{}`'s clearance of {} cells",
                    r.entity,
                    b.radius,
                    class.name,
                    class.clearance_cells
                );
                nav.add_unit(
                    r.entity,
                    UnitSpec {
                        pos: WorldPos::new(p.x, p.y),
                        radius: b.radius,
                        max_speed: a.max_speed,
                        profile_id: a.profile as u8,
                    },
                );
            }
            drop(add);
            // They joined at the end, in that order.
            for &k in &new {
                let entity = s.rows[k].entity;
                let at = entity_index(entity);
                if at >= s.unit_of.len() {
                    s.unit_of.resize(at + 1, NONE);
                }
                s.unit_of[at] = s.entities.len() as u32;
                s.entities.push(entity);
                s.order.push(k as u32);
            }
            debug_assert!(
                s.entities.iter().copied().eq(nav.entities()),
                "the unit list matches the service"
            );
            drop(reconcile);
        }
        debug_assert_eq!(s.rows.len(), s.entities.len());

        // 3. Orders, grouped in order of each group's first event.
        let orders_section = timed("nav.plugin.orders", 0);
        let orders: Vec<MoveOrder> = ctx.events(MOVE_ORDER)?;
        let points: Vec<OrderPoint> = ctx.events(ORDER_POINT)?;
        for GroupCommand {
            command,
            facing,
            places,
        } in group_orders(&orders, &points, |e| nav.local_id(e))?
        {
            ensure!(
                self.used_groups.insert(command.id),
                "move order group {} was used before: a group id is a nav command id and must be new",
                command.id
            );
            if command.unit_ids.is_empty() {
                continue;
            }
            match (places, facing) {
                (Some(places), _) => nav.queue_places(command, places),
                (None, Some(toward)) => nav.queue_formation_facing(command, toward),
                (None, None) => nav.queue_command_at(command),
            }
        }

        drop(orders_section);

        // 4. The patch `ground` committed this tick, then cost overlays.
        let edits_section = timed("nav.plugin.edits", 0);
        let committed = self
            .handoff
            .lock()
            .map_err(|_| anyhow::anyhow!("the ground hand-off's lock is poisoned"))?
            .take();
        if let Some((patch, version)) = committed {
            nav.queue_update(patch, version);
        }
        let obstacles = self
            .obstacles
            .lock()
            .map_err(|_| anyhow::anyhow!("the obstacles' hand-off's lock is poisoned"))?
            .take();
        if let Some(obstacles) = obstacles {
            nav.set_obstacles(obstacles);
        }
        // Cost overlays, in event order (each one patch).
        for o in ctx.events::<CostOverlay>(COST_OVERLAY)? {
            match o.op {
                overlay::ADD => {
                    ensure!(
                        (1..=254).contains(&o.cost),
                        "cost overlay {}: cost {} outside 1..=254",
                        o.id,
                        o.cost
                    );
                    ensure!(o.x0 <= o.x1 && o.y0 <= o.y1, "cost overlay {}: empty rectangle", o.id);
                    ensure!(
                        nav.add_cost_overlay(o.id, (o.x0, o.y0, o.x1, o.y1), o.cost as u8),
                        "cost overlay {} added twice",
                        o.id
                    );
                }
                overlay::REMOVE => ensure!(
                    nav.remove_cost_overlay(o.id),
                    "cost overlay {} removed but not in use",
                    o.id
                ),
                op => bail!("cost overlay {}: unknown op {op}", o.id),
            }
        }

        drop(edits_section);

        // Pushes, in event order. (One whose entity has no unit does nothing:
        // it died of the blast that pushed it, or is a building.)
        for p in ctx.events::<Push>(PUSH)? {
            ensure!(
                p.vx.is_finite() && p.vy.is_finite(),
                "entity {:#x} pushed by ({}, {})",
                p.entity.0,
                p.vx,
                p.vy
            );
            nav.push(p.entity.0, WorldPos::new(p.vx, p.vy));
        }

        // 5. Step on the bodies, in service order: unit `i` is row `order[i]`.
        let n = s.rows.len();
        for v in [&mut s.px, &mut s.py, &mut s.vx, &mut s.vy, &mut s.radius] {
            v.resize(n, 0.0);
        }
        s.modes.resize(n, 0);
        let Scratch {
            rows,
            order,
            px,
            py,
            vx,
            vy,
            radius,
            modes,
            ..
        } = s;
        let rows = Rows { rows, order };
        // All of it on the service's pool: one hand-over for the three.
        nav.in_pool(|nav| {
            let par = nav.par();
            let piece = par.piece(n);
            let columns = timed("nav.plugin.columns_in", n);
            let work: Vec<_> = (px.chunks_mut(piece).zip(py.chunks_mut(piece)))
                .zip(vx.chunks_mut(piece).zip(vy.chunks_mut(piece)))
                .zip(radius.chunks_mut(piece))
                .enumerate()
                .collect();
            par.each(n, work, |(c, (((px, py), (vx, vy)), radius))| {
                for k in 0..px.len() {
                    let row = rows.of(c * piece + k);
                    // SAFETY: the run's rows; nothing writes them meanwhile.
                    let (p, b) = unsafe { (*row.pos, *row.body) };
                    (px[k], py[k], vx[k], vy[k], radius[k]) = (p.x, p.y, b.vx, b.vy, b.radius);
                }
            });
            drop(columns);
            {
                ae_profile::zone!("nav_step");
                let _step = timed("nav.plugin.step", n);
                let mut cols = BodyColumns {
                    pos_x: px,
                    pos_y: py,
                    vel_x: vx,
                    vel_y: vy,
                    radius,
                };
                nav.step(&mut cols);
            }
            let _scatter = timed("nav.plugin.scatter", n);
            nav.write_modes(modes);
            par.ranges(n, |from, to| {
                for i in from..to {
                    let row = rows.of(i);
                    // SAFETY: the run's rows, each one unit's: no two pieces
                    // write the same row.
                    unsafe {
                        let (p, b) = (&mut *row.pos, &mut *row.body);
                        (p.x, p.y, b.vx, b.vy) = (px[i], py[i], vx[i], vy[i]);
                        (*row.mode).mode = modes[i] as u32;
                    }
                }
            });
        });
        s.rows.clear();

        // 6. Terrain versions that took effect.
        for c in nav.take_repairs() {
            let (x0, y0, x1, y1) = c.cells;
            let flags = if c.ground { repaired::GROUND } else { 0 };
            ctx.emit(
                NAV_REPAIRED,
                bytes_of(&NavRepaired {
                    version: c.version,
                    x0,
                    y0,
                    x1,
                    y1,
                    flags,
                }),
            )?;
        }

        // 7. Obstacles that gave way.
        for &(obstacle, by) in nav.crushed() {
            let (obstacle, by) = (ae_sdk::Entity(obstacle), ae_sdk::Entity(by));
            ctx.emit(CRUSHED, bytes_of(&Crushed { obstacle, by }))?;
        }
        Ok(())
    }

    fn digest(&self) -> Option<u128> {
        Some(self.service.state_hash() as u128)
    }
}

/// One terrain patch from `edits`, in order, on a map of `cells_x` by
/// `cells_y` cells: each edit's rectangle clipped to the map, a later edit of
/// a cell winning field by field (lowerings add up). Edits with unknown flags or values out of
/// range are errors (a game bug, not something to clamp silently).
pub fn terrain_patch(edits: &[TerrainEdit], cells_x: i32, cells_y: i32) -> Result<TerrainPatch> {
    let mut patch = TerrainPatch::new();
    for e in edits {
        ensure!(
            e.set & !(terrain::BLOCKED | terrain::HEIGHT | terrain::COST | terrain::LOWER) == 0,
            "terrain edit with unknown flags {:#x}",
            e.set
        );
        ensure!(
            e.set & (terrain::HEIGHT | terrain::LOWER) != terrain::HEIGHT | terrain::LOWER,
            "terrain edit: HEIGHT and LOWER together"
        );
        let lower = (e.set & terrain::LOWER != 0).then_some(e.height);
        ensure!(
            lower.is_none_or(|l| (0..=i16::MAX as i32).contains(&l)),
            "terrain edit: lowering {} outside 0..=32767 decimetres",
            e.height
        );
        let blocked = (e.set & terrain::BLOCKED != 0).then_some(e.blocked);
        let height = (e.set & terrain::HEIGHT != 0).then_some(e.height);
        let cost = (e.set & terrain::COST != 0).then_some(e.cost);
        ensure!(
            blocked.is_none_or(|b| b <= 1),
            "terrain edit: blocked must be 0 or 1, not {}",
            e.blocked
        );
        ensure!(
            height.is_none_or(|h| (0..=i16::MAX as i32).contains(&h)),
            "terrain edit: height {} outside 0..=32767 decimetres",
            e.height
        );
        ensure!(
            cost.is_none_or(|c| (1..=255).contains(&c)),
            "terrain edit: cost {} outside 1..=255",
            e.cost
        );
        let (x0, y0, x1, y1) = (e.x0.max(0), e.y0.max(0), e.x1.min(cells_x - 1), e.y1.min(cells_y - 1));
        for y in y0..=y1 {
            for x in x0..=x1 {
                patch.push(CellEdit {
                    x,
                    y,
                    blocked: blocked.map(|b| b == 1),
                    height: height.map(|h| h as i16),
                    lower,
                    cost: cost.map(|c| c as u8),
                    material: None,
                });
            }
        }
    }
    patch.finish();
    Ok(patch)
}

/// A [`TerrainCrater`] in cells, on a map of `cells_x` by `cells_y` cells
/// of `cell_size` world units; `None` when it misses the map. Values out of
/// range or unknown flags are errors.
pub fn crater(c: &TerrainCrater, cell_size: f32, cells_x: i32, cells_y: i32) -> Result<Option<ae_nav::crater::Crater>> {
    use ae_sdk::nav::crater::EXACT;
    let finite = [c.x, c.y, c.radius, c.depth, c.rim, c.ejecta, c.retention]
        .iter()
        .all(|v| v.is_finite());
    ensure!(finite, "terrain crater: a value is not finite: {c:?}");
    ensure!(
        c.radius > 0.0 && c.radius <= 16.0 * cell_size,
        "terrain crater: radius {} outside (0, 16 cells]",
        c.radius
    );
    ensure!(
        (0.0..=240.0).contains(&c.depth),
        "terrain crater: depth {} outside 0..=240 m",
        c.depth
    );
    ensure!(
        (0.0..=240.0).contains(&c.rim),
        "terrain crater: rim {} outside 0..=240 m",
        c.rim
    );
    ensure!(
        (1.0..=8.0).contains(&c.ejecta),
        "terrain crater: ejecta {} outside 1..=8 radii",
        c.ejecta
    );
    ensure!(
        (0.0..=1.0).contains(&c.retention),
        "terrain crater: retention {} outside 0..=1",
        c.retention
    );
    ensure!(
        c.flags & !EXACT == 0,
        "terrain crater with unknown flags {:#x}",
        c.flags
    );
    ensure!(
        (1..=2400).contains(&c.max_step),
        "terrain crater: max_step {} outside 1..=2400 decimetres",
        c.max_step
    );
    let (cx, cy, radius) = (c.x / cell_size, c.y / cell_size, c.radius / cell_size);
    let Some(window) = ae_nav::crater::Crater::window_of(cx, cy, radius, c.ejecta, cells_x, cells_y) else {
        return Ok(None);
    };
    Ok(Some(ae_nav::crater::Crater {
        cx,
        cy,
        radius,
        depth: c.depth * 10.0,
        rim: c.rim * 10.0,
        ejecta: c.ejecta,
        retention: c.retention,
        exact: c.flags & EXACT != 0,
        max_step: c.max_step as i32,
        window,
    }))
}

/// A movement class's depth ([`ANY_DEPTH`]: no limit); `None` out of range.
fn depth(d: u32) -> Option<i16> {
    match d {
        ANY_DEPTH => Some(i16::MAX),
        d => i16::try_from(d).ok().filter(|&d| d < i16::MAX),
    }
}

/// The movement classes a module declares (`ae_sdk::movement_classes!`, the
/// `nav.classes` data record), as nav profiles with ids in declaration
/// order; `None` without the declaration. Checked: 1..=255 classes, unique
/// names, a clearance that fits the nominal radius (at most 16 cells),
/// depths in range and `min_depth <= max_depth`.
pub fn classes(schema: &Schema) -> Result<Option<Vec<MovementProfile>>> {
    let Some(data) = schema.data.get(CLASSES_DATA) else {
        return Ok(None);
    };
    ensure!(
        !data.is_empty() && data.len().is_multiple_of(CLASS_BYTES) && data.len() / CLASS_BYTES <= 255,
        "`{CLASSES_DATA}`: {} bytes is not 1..=255 classes of {CLASS_BYTES}",
        data.len()
    );
    let word = |c: &[u8], at: usize| u32::from_le_bytes(c[at..at + 4].try_into().unwrap());
    let cell_size = NavConfig::default().cell_size;
    let mut out: Vec<MovementProfile> = Vec::new();
    for (id, c) in data.as_chunks::<CLASS_BYTES>().0.iter().enumerate() {
        let name_len = c[..CLASS_NAME_MAX]
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(CLASS_NAME_MAX);
        let name = std::str::from_utf8(&c[..name_len]).context("movement class name is not UTF-8")?;
        ensure!(
            !name.is_empty() && c[name_len..CLASS_NAME_MAX].iter().all(|&b| b == 0),
            "movement class {id}: bad name"
        );
        ensure!(
            !out.iter().any(|p| p.name == name),
            "two movement classes are named `{name}`"
        );
        let [clearance, slope, radius, speed, min_depth, max_depth, hover, crush] =
            [32, 36, 40, 44, 48, 52, 56, 60].map(|at| word(c, at));
        let (radius, speed) = (f32::from_bits(radius), f32::from_bits(speed));
        let depth =
            |d: u32| depth(d).with_context(|| format!("movement class `{name}`: depth {d} decimetres out of range"));
        let medium = Medium {
            min_depth: depth(min_depth)?,
            max_depth: depth(max_depth)?,
            hover: hover == 1,
        };
        ensure!(hover <= 1, "movement class `{name}`: bad flags");
        ensure!(
            medium.min_depth <= medium.max_depth,
            "movement class `{name}`: min depth above max depth"
        );
        ensure!(
            radius.is_finite() && radius > 0.0 && speed.is_finite() && speed >= 0.0,
            "movement class `{name}`: radius {radius}, speed {speed}"
        );
        let clearance = clearance as i32;
        ensure!(
            (min_clearance_cells(radius, cell_size)..=16).contains(&clearance),
            "movement class `{name}`: clearance {clearance} cells does not fit radius {radius} (or exceeds 16)"
        );
        ensure!(
            (1..i16::MAX as u32).contains(&slope),
            "movement class `{name}`: max slope {slope}"
        );
        out.push(MovementProfile {
            id: id as u8,
            name: name.into(),
            clearance_cells: clearance,
            max_slope: slope as i16,
            unit_radius: radius,
            base_speed: speed,
            medium,
            crush,
        });
    }
    Ok(Some(out))
}

/// One group's command ([`group_orders`]).
#[derive(Clone, Debug)]
pub struct GroupCommand {
    pub command: CommandPayload,
    /// A formation's facing.
    pub facing: Option<WorldPos>,
    /// The units' own places, of a group of `PLACE` orders.
    pub places: Option<BTreeMap<u32, WorldPos>>,
}

/// Group commands from one run's orders and guide points: orders with the
/// same `group` form one command whose id is the group, in order of each
/// group's first order (events arrive in key order), with the kind and
/// point of that first order and its units' ids ascending (orders for
/// entities without a unit, gone or not navigable, are dropped). A group's
/// guide points are its `OrderPoint`s by index; a formation's facing (the
/// point its front faces) is its point of index `FACING`. A group of `PLACE`
/// orders is a formation whose units each have the place of their first
/// order. Errors (game
/// bugs): a group 0, an unknown kind, two kinds in one group, points for a
/// group without orders in the same run, for a move or stop, beyond
/// `MAX_POINTS`, with a gap, two copies of one point that differ, or a
/// facing for a route.
pub fn group_orders(
    orders: &[MoveOrder],
    points: &[OrderPoint],
    local_id: impl Fn(u64) -> Option<u32>,
) -> Result<Vec<GroupCommand>> {
    struct Group {
        id: u64,
        kind: u32,
        to: WorldPos,
        units: Vec<u32>,
        places: BTreeMap<u32, WorldPos>,
        points: Vec<Option<WorldPos>>,
        facing: Option<WorldPos>,
    }
    let mut groups: Vec<Group> = Vec::new();
    let mut slot: BTreeMap<u64, usize> = BTreeMap::new();
    for o in orders {
        ensure!(o.group != 0, "move order for {:#x} without a group", o.entity.0);
        ensure!(
            o.kind <= order::PLACE,
            "move order for {:#x}: unknown kind {}",
            o.entity.0,
            o.kind
        );
        let g = *slot.entry(o.group).or_insert_with(|| {
            groups.push(Group {
                id: o.group,
                kind: o.kind,
                to: WorldPos::new(o.x, o.y),
                units: Vec::new(),
                places: BTreeMap::new(),
                points: Vec::new(),
                facing: None,
            });
            groups.len() - 1
        });
        let group = &mut groups[g];
        ensure!(
            group.kind == o.kind,
            "move order group {}: kinds {} and {}",
            o.group,
            group.kind,
            o.kind
        );
        if let Some(id) = local_id(o.entity.0) {
            group.units.push(id);
            if o.kind == order::PLACE {
                group.places.entry(id).or_insert(WorldPos::new(o.x, o.y));
            }
        }
    }
    for p in points {
        let Some(&g) = slot.get(&p.group) else {
            bail!("guide point for group {} without orders in the same tick", p.group)
        };
        let group = &mut groups[g];
        ensure!(
            matches!(group.kind, order::ROUTE | order::FORMATION),
            "guide point for group {}, whose orders are not a route or formation",
            p.group
        );
        let at = WorldPos::new(p.x, p.y);
        let same = |q: WorldPos| [q.x, q.y].map(f32::to_bits) == [at.x, at.y].map(f32::to_bits);
        if p.index == order::FACING {
            ensure!(
                group.kind == order::FORMATION,
                "facing for group {}, which is not a formation",
                p.group
            );
            ensure!(
                group.facing.is_none_or(same),
                "facing of group {}: two different points",
                p.group
            );
            group.facing = Some(at);
            continue;
        }
        ensure!(
            p.index < order::MAX_POINTS,
            "guide point {} of group {}: at most {} points",
            p.index,
            p.group,
            order::MAX_POINTS
        );
        let i = p.index as usize;
        if group.points.len() <= i {
            group.points.resize(i + 1, None);
        }
        match group.points[i] {
            None => group.points[i] = Some(at),
            Some(q) => ensure!(
                [q.x, q.y].map(f32::to_bits) == [at.x, at.y].map(f32::to_bits),
                "guide point {i} of group {}: ({}, {}) and ({}, {})",
                p.group,
                q.x,
                q.y,
                at.x,
                at.y
            ),
        }
    }
    groups
        .into_iter()
        .map(|mut g| {
            let guide_points = g
                .points
                .iter()
                .enumerate()
                .map(|(i, p)| p.with_context(|| format!("group {}: guide point {i} missing", g.id)))
                .collect::<Result<Vec<_>>>()?;
            let kind = match g.kind {
                order::MOVE => CommandKind::MoveTo,
                order::STOP => CommandKind::Stop,
                order::ROUTE => CommandKind::FollowCurve { guide_points },
                _ => CommandKind::CurveFormation { guide_points },
            };
            g.units.sort_unstable();
            g.units.dedup();
            Ok(GroupCommand {
                command: CommandPayload {
                    id: g.id,
                    unit_ids: g.units,
                    kind,
                    requested_point: g.to,
                    corridor_tolerance_world: CORRIDOR_TOLERANCE,
                },
                facing: g.facing,
                places: (g.kind == order::PLACE).then_some(g.places),
            })
        })
        .collect()
}

/// How far (world units) a route may stray from its guide points.
pub const CORRIDOR_TOLERANCE: f32 = 48.0;

#[cfg(test)]
mod tests {
    use super::*;
    use ae_sdk::Entity;

    /// A lowering edit reaches the patch as a lowering (several in a cell
    /// add up); HEIGHT and LOWER together, or a negative lowering, are
    /// errors.
    #[test]
    fn lower_edits_become_lowerings() {
        let edit = |set: u32, height: i32| TerrainEdit {
            x0: 2,
            y0: 3,
            x1: 2,
            y1: 3,
            set,
            blocked: 0,
            height,
            cost: 0,
        };
        let p = terrain_patch(&[edit(terrain::LOWER, 40), edit(terrain::LOWER, 2)], 8, 8).unwrap();
        assert_eq!(p.cells.len(), 1);
        assert_eq!((p.cells[0].height, p.cells[0].lower), (None, Some(42)));
        assert!(terrain_patch(&[edit(terrain::LOWER | terrain::HEIGHT, 4)], 8, 8).is_err());
        assert!(terrain_patch(&[edit(terrain::LOWER, -1)], 8, 8).is_err());
    }

    /// `ground` and `nav` are scheduled together: either alone is an error
    /// naming both (`ground` commits the edits `nav` repairs).
    #[test]
    fn ground_and_nav_go_together() {
        let init = HostInit {
            param: 0,
            param2: 0,
            workers: 1,
            tick_hz: 30,
        };
        let plugin = NavPlugin::new(Map::LandCrossing, 64);
        for alone in ["ground", "nav"] {
            let err = match plugin.instantiate(&init, &Schema::default(), &[alone]) {
                Ok(_) => panic!("`{alone}` alone was accepted"),
                Err(e) => format!("{e:#}"),
            };
            assert!(err.contains("`ground`") && err.contains("`nav`"), "{err}");
        }
    }

    /// A crossing or coast map given its start terrain (generated once and
    /// shared with a renderer) plans the same service, units and orders as
    /// the plugin that generates it, starts `nav:ground` from that terrain,
    /// and shares its ground's pages.
    #[test]
    fn a_shared_start_terrain_plans_the_same_service() {
        for (map, terrain) in [
            (Map::LandCrossing, scenario::land_crossing_terrain(256)),
            (Map::WaterCrossing, scenario::water_crossing_terrain(256)),
            (Map::Coast, scenario::coast_terrain(256)),
        ] {
            let own = NavPlugin::new(map, 256);
            let terrain = Arc::new(terrain);
            let shared = NavPlugin {
                terrain: Some(Arc::clone(&terrain)),
                ..NavPlugin::new(map, 256)
            };
            let (a, pa) = own.plan(300, 1, own.map_profiles());
            let (b, pb) = shared.plan(300, 1, shared.map_profiles());
            assert_eq!(a.state_hash(), b.state_hash(), "{map:?}");
            assert_eq!(a.terrain.digest(), b.terrain.digest(), "{map:?}");
            assert_eq!(format!("{pa:?}"), format!("{pb:?}"), "{map:?}");
            assert!(
                Arc::ptr_eq(&b.terrain.ground, &terrain.ground),
                "{map:?}: the ground is shared"
            );
            assert!(std::ptr::eq(shared.start_terrain(), &*terrain), "{map:?}");
            assert_eq!(own.start_terrain().digest(), terrain.digest(), "{map:?}");
        }
    }

    fn point(group: u64, index: u32, x: f32) -> OrderPoint {
        OrderPoint {
            group,
            index,
            x,
            y: 0.0,
            reserved: 0,
        }
    }

    /// Entity `e` is unit `e` (entities above 100 have no unit).
    fn run(orders: &[MoveOrder], points: &[OrderPoint]) -> Result<Vec<CommandPayload>> {
        Ok(group_orders(orders, points, |e| (e <= 100).then_some(e as u32))?
            .into_iter()
            .map(|g| g.command)
            .collect())
    }

    #[test]
    fn groups_keep_first_order_kind_point_and_sorted_units() -> Result<()> {
        let orders = [
            MoveOrder::route(Entity(5), 10.0, 20.0, 7),
            MoveOrder::stop(Entity(3), 2),
            MoveOrder::route(Entity(1), 99.0, 99.0, 7),
            MoveOrder::route(Entity(500), 0.0, 0.0, 7),
            MoveOrder::route(Entity(5), 10.0, 20.0, 7),
        ];
        // Every unit sends the points; copies agree, any order.
        let points = [point(7, 1, 2.0), point(7, 0, 1.0), point(7, 1, 2.0), point(7, 0, 1.0)];
        let out = run(&orders, &points)?;
        assert_eq!(out.iter().map(|c| c.id).collect::<Vec<_>>(), [7, 2]);
        assert_eq!(out[0].unit_ids, [1, 5]);
        assert_eq!(out[0].requested_point, WorldPos::new(10.0, 20.0));
        let CommandKind::FollowCurve { guide_points } = &out[0].kind else {
            panic!("{:?}", out[0].kind)
        };
        assert_eq!(guide_points, &[WorldPos::new(1.0, 0.0), WorldPos::new(2.0, 0.0)]);
        assert!(matches!(out[1].kind, CommandKind::Stop));
        let formation = run(&[MoveOrder::formation(Entity(1), 0.0, 0.0, 9)], &[])?;
        assert!(matches!(&formation[0].kind, CommandKind::CurveFormation { guide_points } if guide_points.is_empty()));
        // A facing, sent by every unit.
        let orders = [
            MoveOrder::formation(Entity(1), 0.0, 0.0, 9),
            MoveOrder::formation(Entity(2), 0.0, 0.0, 9),
        ];
        let facing = [
            point(9, order::FACING, 5.0),
            point(9, 0, 1.0),
            point(9, order::FACING, 5.0),
        ];
        let out = group_orders(&orders, &facing, |e| Some(e as u32))?;
        assert_eq!(out[0].facing, Some(WorldPos::new(5.0, 0.0)));
        assert!(
            matches!(&out[0].command.kind, CommandKind::CurveFormation { guide_points } if guide_points.len() == 1)
        );
        // Places: each unit's own, its first order's.
        let orders = [
            MoveOrder::place(Entity(2), 5.0, 6.0, 9),
            MoveOrder::place(Entity(1), 3.0, 4.0, 9),
            MoveOrder::place(Entity(2), 7.0, 8.0, 9),
        ];
        let out = group_orders(&orders, &[], |e| Some(e as u32))?;
        assert_eq!((out.len(), &out[0].command.unit_ids[..]), (1, &[1, 2][..]));
        let places = [(1, WorldPos::new(3.0, 4.0)), (2, WorldPos::new(5.0, 6.0))];
        assert_eq!(out[0].places, Some(BTreeMap::from(places)));
        Ok(())
    }

    /// A module schema holding the record `movement_classes!` writes for
    /// two classes (and an empty `schedule!`), parsed as the host does.
    fn schema_with(classes: &[ae_sdk::nav::MovementClass; 2]) -> Schema {
        let mut section = ae_sdk::nav::classes_record::<{ ae_sdk::nav::classes_record_len(2) }>(classes).to_vec();
        for word in [ae_abi::KIND_ORDER, 16, 0, 0] {
            section.extend_from_slice(&word.to_le_bytes());
        }
        Schema::parse(&section).unwrap()
    }

    const TANK: ae_sdk::nav::MovementClass = ae_sdk::nav::MovementClass {
        name: "tank",
        clearance_cells: 1,
        max_slope: 95,
        radius: 4.0,
        speed: 80.0,
        min_depth: 0,
        max_depth: 20,
        hover: false,
        crush: 0,
    };

    #[test]
    fn declared_classes_become_profiles() -> Result<()> {
        let boat = ae_sdk::nav::MovementClass {
            name: "boat",
            clearance_cells: 2,
            min_depth: 30,
            max_depth: ANY_DEPTH,
            ..TANK
        };
        let got = classes(&schema_with(&[TANK, boat]))?.unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!(
            (
                got[1].id,
                got[1].name.as_str(),
                got[1].clearance_cells,
                got[1].max_slope
            ),
            (1, "boat", 2, 95)
        );
        assert_eq!(got[0].medium, Medium::land(20));
        assert_eq!(got[1].medium, Medium::ship(30));
        assert_eq!((got[0].unit_radius, got[0].base_speed), (4.0, 80.0));
        assert!(classes(&Schema::default())?.is_none());
        Ok(())
    }

    #[test]
    fn bad_classes_are_errors() {
        let cases = [
            ([TANK, TANK], "two movement classes"),
            (
                [
                    TANK,
                    ae_sdk::nav::MovementClass {
                        name: "x",
                        clearance_cells: 0,
                        radius: 9.0,
                        ..TANK
                    },
                ],
                "does not fit",
            ),
            (
                [
                    TANK,
                    ae_sdk::nav::MovementClass {
                        name: "x",
                        min_depth: 30,
                        max_depth: 20,
                        ..TANK
                    },
                ],
                "min depth",
            ),
            (
                [
                    TANK,
                    ae_sdk::nav::MovementClass {
                        name: "x",
                        max_depth: 40_000,
                        ..TANK
                    },
                ],
                "out of range",
            ),
            (
                [
                    TANK,
                    ae_sdk::nav::MovementClass {
                        name: "x",
                        max_slope: 0,
                        ..TANK
                    },
                ],
                "max slope",
            ),
            (
                [
                    TANK,
                    ae_sdk::nav::MovementClass {
                        name: "x",
                        radius: f32::NAN,
                        ..TANK
                    },
                ],
                "radius",
            ),
        ];
        for (c, error) in cases {
            let e = classes(&schema_with(&c)).unwrap_err().to_string();
            assert!(e.contains(error), "expected `{error}`, got `{e}`");
        }
    }

    #[test]
    fn game_bugs_are_errors() {
        let route = MoveOrder::route(Entity(1), 0.0, 0.0, 7);
        let formation = MoveOrder::formation(Entity(1), 0.0, 0.0, 7);
        let cases: [(&[MoveOrder], &[OrderPoint], &str); 10] = [
            (&[route], &[point(7, order::FACING, 0.0)], "not a formation"),
            (
                &[formation],
                &[point(7, order::FACING, 0.0), point(7, order::FACING, 1.0)],
                "two different points",
            ),
            (&[MoveOrder::move_to(Entity(1), 0.0, 0.0, 0)], &[], "without a group"),
            (&[MoveOrder { kind: 5, ..route }], &[], "unknown kind"),
            (&[route, MoveOrder::stop(Entity(2), 7)], &[], "kinds"),
            (&[route], &[point(8, 0, 0.0)], "without orders"),
            (
                &[MoveOrder::move_to(Entity(1), 0.0, 0.0, 7)],
                &[point(7, 0, 0.0)],
                "not a route or formation",
            ),
            (&[route], &[point(7, order::MAX_POINTS, 0.0)], "at most"),
            (&[route], &[point(7, 1, 0.0)], "missing"),
            (&[route], &[point(7, 0, 0.0), point(7, 0, 1.0)], "guide point 0"),
        ];
        for (orders, points, error) in cases {
            let e = run(orders, points).unwrap_err().to_string();
            assert!(e.contains(error), "expected `{error}`, got `{e}`");
        }
    }
}
