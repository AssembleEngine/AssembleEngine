//! Components the engine's navigation and spatial services read and write.
//!
//! Their ids are their type names' `name_id`s (mirrored in
//! `ae_abi::engine`), and the host checks a module's layout of each against
//! its own copy, so a game uses these types instead of declaring look-alikes.
//!
//! * [`Position`] and [`Body`]: where a unit is, and its velocity and
//!   radius. The nav service writes position and velocity of every unit
//!   with a [`NavAgent`] each tick; the spatial index is built from every
//!   position.
//! * [`Ground`]: the height and normal of the ground under a body, sampled
//!   by the engine each tick after nav (`host(ground_units)`,
//!   `host(ground_fixed)`).
//! * [`NavAgent`]: a unit the nav service moves. [`NavMode`] is written
//!   back each tick ([`mode`] values); every nav agent needs one.
//! * [`Team`] and [`Sensor`]: who owns a unit and what it sees (line of
//!   sight and radar radii), from which the engine's `host(sensors)` fills
//!   each side's visibility bitmaps (`ae_sdk::vision`).
//!   `nav_spawn` gives them to the map's units when the nav plugin has
//!   teams.
//!
//! Components carry their view class (`#[component(view = ...)]`), one
//! for all their fields, which decides what a stream copies to a player's
//! render world: positions show on radar (degraded by the game), bodies in
//! line of sight, teams always, goals and sensors to the owner only. The nav
//! service's own state (`NavAgent`, `NavMode`) is `never`.
//!
//! * [`Goal`]: where the map or scenario wants the unit to go. The engine
//!   never acts on it; game systems decide when to order the unit there.
//! * [`MoveOrder`]: an event that orders one unit (move, stop, route,
//!   formation or place). Orders with the same `group` emitted in one tick are one
//!   group command (a shared flow field and formation slots); the group id is
//!   the nav command id, so a game never reuses one. [`OrderPoint`] events
//!   give a route's or formation's guide points.
//! * [`Obstacle`]: something that stands in units' way, and [`Crushed`], the
//!   event that a unit went through one.
//! * [`TerrainEdit`] / [`TerrainCrater`] / [`NavRepaired`]: events that edit
//!   the terrain (a cell rectangle; an impact crater), and that report when
//!   navigation and collision took the edits in. [`CostOverlay`]: an event that
//!   adds or removes extra traversal cost on a rectangle.

use crate::{Component, Entity};

/// Where a body is, world units.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Component)]
#[component(view = "radar", interpolated)]
pub struct Position {
    pub x: f32,
    pub y: f32,
}

/// A body's velocity (world units per second) and radius.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Component)]
#[component(view = "los")]
pub struct Body {
    pub vx: f32,
    pub vy: f32,
    pub radius: f32,
}

/// The ground under a body, written each tick by the engine's
/// `host(ground_units)` (rows with a [`NavAgent`]) and `host(ground_fixed)`
/// (rows without one) after nav moves the units: the height `y` (world
/// units) of what the body stands on at its [`Position`], and the
/// horizontal parts of that surface's unit normal along world x (`nx`)
/// and along the position's `y` (`nz`, world z); the normal's up part is
/// `sqrt(1 - nx² - nz²)`.
///
/// The ground is the bed, sampled as the renderer draws it: the heights of
/// the map's corners (one per corner of the cell grid) filtered bilinearly,
/// and the normal of the corners' Sobel slopes (the edge corners repeated
/// past the map) filtered the same way. A surface mover (a ship, a
/// hovercraft; its movement class's medium) over water stands on the water
/// level instead, with the normal straight up: waves are the renderer's.
/// All zero until the first sample.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Component)]
#[component(view = "los", interpolated)]
pub struct Ground {
    pub y: f32,
    pub nx: f32,
    pub nz: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Component)]
pub struct NavAgent {
    /// Top speed on ordinary level ground, world units per second. Read
    /// when the unit joins the service. The terrain's cost and its slope in
    /// the direction of travel change it, by what they cost a path: a unit
    /// goes 10 / cost times as fast (at most 1.25 times, a road's), slower
    /// uphill and no faster downhill. Uphill it also gathers speed more
    /// slowly, and downhill it takes longer to stop.
    pub max_speed: f32,
    /// Movement profile (class) index of the map's profiles.
    pub profile: u32,
}

/// A nav agent's [`mode`] after the last nav tick (written by the nav
/// service; the catalogue service gives one to every def with a
/// [`NavAgent`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Component)]
pub struct NavMode {
    pub mode: u32,
}

/// The allyteam that owns an entity (observers of it see `Own` rows).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Component)]
#[component(view = "always")]
pub struct Team {
    pub ally: u32,
}

/// What an entity sees: line-of-sight and radar radii, world units (0:
/// none). Its owner's client draws the coverage from it.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Component)]
#[component(view = "owner")]
pub struct Sensor {
    pub los: f32,
    pub radar: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Component)]
#[component(view = "owner")]
pub struct Goal {
    pub x: f32,
    pub y: f32,
    /// Group to order the unit with (0: none).
    pub group: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Component)]
#[component(event)]
pub struct MoveOrder {
    pub entity: Entity,
    /// Where the group goes (a route's end, the formation's anchor when it
    /// has no guide points); the group's first order sets it. The unit's own
    /// with [`order::PLACE`]. Ignored by [`order::STOP`].
    pub x: f32,
    pub y: f32,
    pub group: u64,
    /// [`order`] kind; every order of a group has the same.
    pub kind: u32,
    pub reserved: u32,
}

impl MoveOrder {
    /// Go to `(x, y)`; the group shares one flow field and arrival slots.
    pub fn move_to(entity: Entity, x: f32, y: f32, group: u64) -> Self {
        Self {
            entity,
            x,
            y,
            group,
            kind: order::MOVE,
            reserved: 0,
        }
    }

    /// Leave the current command and stand where the unit comes to rest.
    pub fn stop(entity: Entity, group: u64) -> Self {
        Self {
            entity,
            x: 0.0,
            y: 0.0,
            group,
            kind: order::STOP,
            reserved: 0,
        }
    }

    /// Go to `(x, y)` along the group's guide points ([`OrderPoint`]), in
    /// order, gathering at the end.
    pub fn route(entity: Entity, x: f32, y: f32, group: u64) -> Self {
        Self {
            entity,
            x,
            y,
            group,
            kind: order::ROUTE,
            reserved: 0,
        }
    }

    /// Take a slot spread evenly along the polyline of the group's guide
    /// points (or around `(x, y)` without any).
    pub fn formation(entity: Entity, x: f32, y: f32, group: u64) -> Self {
        Self {
            entity,
            x,
            y,
            group,
            kind: order::FORMATION,
            reserved: 0,
        }
    }

    /// Stand at `(x, y)`, the unit's own place, or as near as it can. The
    /// units of a group may have places all over the map: those bound for
    /// the same part share their route. For units each with a place of
    /// their own this costs nav far less than a group each.
    pub fn place(entity: Entity, x: f32, y: f32, group: u64) -> Self {
        Self {
            entity,
            x,
            y,
            group,
            kind: order::PLACE,
            reserved: 0,
        }
    }
}

/// [`MoveOrder::kind`] values.
pub mod order {
    pub const MOVE: u32 = 0;
    pub const STOP: u32 = 1;
    pub const ROUTE: u32 = 2;
    pub const FORMATION: u32 = 3;
    pub const PLACE: u32 = 4;
    /// Most guide points a group may have.
    pub const MAX_POINTS: u32 = 64;
    /// [`OrderPoint::index`] of a formation's facing: the point its front
    /// faces. Rows then stack behind the line, away from it, instead of
    /// alternating on both sides.
    pub const FACING: u32 = u32::MAX;
}

/// Guide point `index` (0, 1, .. without gaps, at most
/// [`order::MAX_POINTS`]) of the route or formation of `group`, emitted in
/// the same tick as the group's orders; or, with index [`order::FACING`],
/// the point a formation faces. A point may be emitted more than
/// once (say, by every unit of the group) if the copies agree.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Component)]
#[component(event)]
pub struct OrderPoint {
    pub group: u64,
    pub index: u32,
    pub x: f32,
    pub y: f32,
    pub reserved: u32,
}

/// Start point `index` of `count` of the loaded map, with the map's side
/// (`extent`, world units). The nav plugin's `map_starts` host system emits
/// them once, at tick 0: a game that schedules `host(map_starts)` before
/// its own start system reads them the same tick. Generated maps have no
/// start points (nothing is emitted).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Component)]
#[component(event)]
pub struct MapStart {
    pub index: u32,
    pub count: u32,
    pub x: f32,
    pub y: f32,
    pub extent: f32,
    pub reserved: u32,
}

/// Prop `index` of the loaded map (its place in `props.json`, which the
/// clients draw it from): a thing of `kind` (the `name_id` of its name) at
/// `(x, y)`, turned `turn` degrees about the vertical and drawn `radius` wide.
/// `foot` is the world height its model's origin is drawn at, sunk into the
/// ground there, and `(nx, nz)` the level part (world x and z) of the unit
/// vector its up is drawn along, leaning with the slope. The nav plugin's
/// `map_props` host system emits them once, at tick 0, in order; what stands
/// there in the sim is the game's to spawn.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Component)]
#[component(event)]
pub struct MapProp {
    pub kind: u64,
    pub index: u32,
    pub radius: f32,
    pub x: f32,
    pub y: f32,
    pub turn: f32,
    pub foot: f32,
    pub nx: f32,
    pub nz: f32,
    /// How deep it is sunk, and how far it leans to the ground's normal (0 to
    /// 1): what `foot` and `(nx, nz)` came of.
    pub sink: f32,
    pub lean: f32,
    pub reserved: u32,
}

/// Something that stands in units' way at its entity's [`Position`]: what is
/// within `radius` of a line of `half` metres to either side of there, along
/// the unit vector `(dx, dy)` (`half` 0: a disc, and the direction is not
/// read).
///
/// It **gives way** to a unit whose class's [`MovementClass::crush`] is higher
/// than `strength`: the unit walks on as if it were not there, and the engine
/// emits a [`Crushed`]. To any other it is **solid**: units are pushed out of
/// it, steer around it, and their routes keep out of where they could not
/// pass. `host(nav_obstacles)` reads the rows each tick; collision and
/// steering go by them at once, the routes after a repair, as for a
/// [`TerrainEdit`]. A `Dying` unit can be one too.
///
/// One that **lets out** (`lets_out` 1: a building units are made in) is solid
/// as any other, but a unit that comes into the world inside it walks out of
/// it as if it were not there, until it is clear of it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Component)]
pub struct Obstacle {
    pub radius: f32,
    pub half: f32,
    pub dx: f32,
    pub dy: f32,
    pub strength: u32,
    pub lets_out: u32,
}

/// An event the nav service emits when a unit goes through an [`Obstacle`]
/// that gives way to it: one a tick for each obstacle, in the order of their
/// entities, with one of the units (`by`). The game takes the obstacle away;
/// one that stays is crushed again the next tick.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Component)]
#[component(event)]
pub struct Crushed {
    pub obstacle: Entity,
    pub by: Entity,
}

/// An event that pushes a unit: the nav service adds `(vx, vy)` (metres a
/// second) to what it has been pushed by so far. That moves it on top of its
/// own velocity (`Body`'s, which stays what it walks at), against walls and
/// other units as its own does, and friction takes it away within a second or
/// so (`ae_nav::service::PUSH_FRICTION`; at most `MOST_PUSH` at once). Its
/// orders stay as they are, and one that stood walks back to its place.
/// Several in a tick add up; one of an entity that
/// nav does not move (a building, a unit that is dying) does nothing.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Component)]
#[component(event)]
pub struct Push {
    pub entity: Entity,
    pub vx: f32,
    pub vy: f32,
}

/// Side of a map cell in world units. Terrain is edited in cells.
pub const CELL_SIZE: f32 = 8.0;

/// An event that edits the terrain in the inclusive cell rectangle
/// `(x0, y0)..=(x1, y1)` (clipped to the map; empty if `x1 < x0` or
/// `y1 < y0`). `set` selects the fields that apply ([`terrain`] flags).
///
/// The nav service takes every edit emitted since its last run as one patch,
/// in event order (a later edit of a cell wins, except that lowerings add
/// up). The ground a player sees changes that tick (the engine's ground
/// feed). Navigation and collision take the patch in with a repair: one
/// starts at most every 2 s of sim time (at once after a quiet spell) and
/// lands a fixed delay later, with every patch made since the last. When a
/// repair lands, units the edits buried are moved to the nearest open cell
/// and the service emits one [`NavRepaired`].
/// Values out of range or unknown `set` flags stop the tick with an error.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Component)]
#[component(event)]
pub struct TerrainEdit {
    pub x0: i32,
    pub y0: i32,
    pub x1: i32,
    pub y1: i32,
    pub set: u32,
    /// 1: solid (also makes the cell rock, cost 255); 0: open.
    pub blocked: u32,
    /// With [`terrain::HEIGHT`]: the height in decimetres (0..=2400) the
    /// corners of the rectangle's cells get, so the rectangle is flat and
    /// the cells around it run up or down to it. With [`terrain::LOWER`]:
    /// decimetres to lower those corners by (0..=32767), from the ground as
    /// the edit lands (several add up; the ground stops at 0). A corner that
    /// cells of different edits share gets the mean of what they ask. The
    /// water surface stays either way.
    pub height: i32,
    /// Traversal cost in tenths (10 = ordinary ground, 1..=255): what the
    /// ground costs a path, and so how fast units go on it
    /// ([`NavAgent::max_speed`]).
    pub cost: u32,
}

/// An event that blows an impact crater into the ground at `(x, y)` (world
/// units): a bowl `depth` deep (metres) and `radius` wide, a rim and an
/// ejecta blanket reaching `ejecta` radii, made of the material the bowl
/// dug out. It lands like a [`TerrainEdit`] (after the tick's terrain
/// edits, in event order, each on the ground the ones before it left) and
/// works on the ground as it stands then.
///
/// The ground is kept walkable: the engine evens out the ground around the
/// crater so that no step between neighbouring corners of the cell grid ends
/// steeper than `max_step` decimetres, unless it was steeper before. Craters on the
/// same spot widen into a basin, as deep as the ground around allows at
/// that slope; a crater that cannot keep the limit even at a quarter of its
/// depth leaves the ground as it was. Give `max_step` below the movement
/// classes' `max_slope`. The corners of blocked cells stay as
/// they are, and the map's hard ground is dug less. Values out of
/// range or unknown `flags` stop the tick with an error.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Component)]
#[component(event)]
pub struct TerrainCrater {
    pub x: f32,
    pub y: f32,
    /// The bowl's radius, world units (0 < radius <= 16 cells).
    pub radius: f32,
    /// The bowl's depth at its centre, metres (0..=240).
    pub depth: f32,
    /// The rim's height above the ground, metres (0..=240): at most this
    /// (the material may not reach), or what [`crater::EXACT`] gives.
    pub rim: f32,
    /// How far the ejecta reach, in radii (1..=8).
    pub ejecta: f32,
    /// The share of the dug material the rim and ejecta take (0..=1); the
    /// rest is gone (dust, vapour).
    pub retention: f32,
    /// [`crater`] flags.
    pub flags: u32,
    /// The steepest step (decimetres) the crater may leave between
    /// neighbouring corners (1..=2400).
    pub max_step: u32,
    pub reserved: u32,
}

/// [`TerrainCrater::flags`].
pub mod crater {
    /// The rim and ejecta take exactly `retention` of the dug material, the
    /// rim's height following (without: at most that share, and the rim at
    /// most `rim` high).
    pub const EXACT: u32 = 1;
}

/// An event the nav service emits when a navigation repair lands: from this
/// tick navigation and collision use its patches ([`TerrainEdit`]s and
/// [`CostOverlay`]s, up to 2 s after they were made). The inclusive cell
/// rectangle covering every cell they edited, and the terrain version after
/// them. Versions count patches, so they skip when one repair carries
/// several.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Component)]
#[component(event)]
pub struct NavRepaired {
    pub version: u32,
    pub x0: i32,
    pub y0: i32,
    pub x1: i32,
    pub y1: i32,
    /// [`repaired`] flags.
    pub flags: u32,
}

/// [`NavRepaired::flags`].
pub mod repaired {
    /// The ground changed (blocked, height or material), so it looks
    /// different; without it only traversal costs did (cost edits,
    /// overlays).
    pub const GROUND: u32 = 1;
}

/// An event that adds ([`overlay::ADD`]) cost overlay `id`, `cost` tenths
/// (1..=254) of extra traversal cost on every open cell of the inclusive
/// cell rectangle `(x0, y0)..=(x1, y1)` (clipped to the map), or removes
/// ([`overlay::REMOVE`], other fields ignored) it. Overlays on a cell add
/// up (an open cell costs at most 254); unlike a [`TerrainEdit`] of the cost,
/// removing one restores what was under it, and it only draws paths away: it
/// slows no unit. Danger zones, player-placed waypoints. An overlay lands like a terrain edit, with its
/// navigation repair, and is reported by a [`NavRepaired`] without
/// [`repaired::GROUND`]. It applies to every movement class. Adding an id in
/// use, or removing one not in use, stops the tick with an error.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Component)]
#[component(event)]
pub struct CostOverlay {
    pub id: u64,
    pub x0: i32,
    pub y0: i32,
    pub x1: i32,
    pub y1: i32,
    pub cost: u32,
    pub op: u32,
}

/// [`CostOverlay::op`] values.
pub mod overlay {
    pub const ADD: u32 = 0;
    pub const REMOVE: u32 = 1;
}

/// [`TerrainEdit::set`] flags.
pub mod terrain {
    pub const BLOCKED: u32 = 1;
    pub const HEIGHT: u32 = 2;
    pub const COST: u32 = 4;
    /// Lower the ground by [`super::TerrainEdit::height`] (not with
    /// `HEIGHT`).
    pub const LOWER: u32 = 8;
}

/// The map's ground height at cell `(x, y)` in decimetres, as the map
/// starts (no [`TerrainEdit`] counts): content, the same on every peer and
/// at any point in a tick. Under water this is the water's surface (the
/// ground there is this less [`start_water`]). A cell off the map is clamped
/// to it; the engine's nav service answers it (`nav:ground`).
pub fn start_ground(x: i32, y: i32) -> i32 {
    let mut input = [0u8; 8];
    input[..4].copy_from_slice(&x.to_le_bytes());
    input[4..].copy_from_slice(&y.to_le_bytes());
    let mut out = [0u8; 4];
    let op = crate::abi::name_id(crate::abi::query::NAV_GROUND);
    let n = unsafe {
        crate::host::ae_query(
            op,
            input.as_ptr() as usize as u32,
            8,
            out.as_mut_ptr() as usize as u32,
            4,
        )
    };
    assert!(n == 4, "the engine has no nav service (`ae_query` {n})");
    i32::from_le_bytes(out)
}

/// The water's depth at cell `(x, y)` in decimetres as the map starts
/// (content, as [`start_ground`], whose height is the water's surface
/// there): 0 on dry ground or a map without water. A cell off the map is
/// clamped to it (`nav:water`).
pub fn start_water(x: i32, y: i32) -> i32 {
    let mut input = [0u8; 8];
    input[..4].copy_from_slice(&x.to_le_bytes());
    input[4..].copy_from_slice(&y.to_le_bytes());
    let mut out = [0u8; 4];
    let op = crate::abi::name_id(crate::abi::query::NAV_WATER);
    let n = unsafe {
        crate::host::ae_query(
            op,
            input.as_ptr() as usize as u32,
            8,
            out.as_mut_ptr() as usize as u32,
            4,
        )
    };
    assert!(n == 4, "the engine has no nav service (`ae_query` {n})");
    i32::from_le_bytes(out)
}

/// A movement class: where units of the class may go. A game declares its
/// classes once with [`movement_classes!`](crate::movement_classes); a
/// unit's [`NavAgent::profile`] is an index into that list. Without the
/// declaration the map's own classes apply.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MovementClass {
    /// At most [`CLASS_NAME_MAX`] bytes, unique.
    pub name: &'static str,
    /// Clearance radius in cells: a path is valid only where the whole
    /// `(2c + 1)²` square around each cell is open. At least
    /// `ceil(radius / CELL_SIZE - 0.5)`, so the nominal body fits.
    pub clearance_cells: u32,
    /// Steepest climb, in decimetres of height per cell.
    pub max_slope: u32,
    /// Nominal body radius and speed (world units, per second): what map
    /// spawners give the class's units. The service moves each unit with
    /// its own `Body::radius` and `NavAgent::max_speed`.
    pub radius: f32,
    pub speed: f32,
    /// Water depths (decimetres) the class may enter: land units
    /// `0..=ford`, ships `draft..=ANY_DEPTH`.
    pub min_depth: u32,
    pub max_depth: u32,
    /// Floats over water of any depth (and still crosses land).
    pub hover: bool,
    /// Its units go through an [`Obstacle`] of a lower strength and around any
    /// other. Routes keep clear of obstacles by the class's `radius`: it must
    /// be no less than any of its units'.
    pub crush: u32,
}

impl MovementClass {
    /// Its units stand on the water's surface (a hovercraft, a ship); the
    /// others on the bed under it (`Ground::y` is either).
    pub const fn on_surface(&self) -> bool {
        self.hover || self.min_depth > 0
    }

    /// Whether its units may stand in cell `(x, y)` as the map starts
    /// (content, as [`start_ground`]) and find a way from it: the square of
    /// its clearance around the cell is on the map, open, of a depth it may
    /// enter and no steeper than it climbs (`nav:fits`). [`Obstacle`]s are the
    /// game's to check.
    pub fn fits(&self, x: i32, y: i32) -> bool {
        let words = [
            x as u32,
            y as u32,
            self.clearance_cells,
            self.max_slope,
            self.min_depth,
            self.max_depth,
            self.hover as u32,
        ];
        let mut input = [0u8; 28];
        for (to, w) in input.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            *to = w.to_le_bytes();
        }
        let mut out = [0u8; 4];
        let op = crate::abi::name_id(crate::abi::query::NAV_FITS);
        let n = unsafe {
            crate::host::ae_query(
                op,
                input.as_ptr() as usize as u32,
                28,
                out.as_mut_ptr() as usize as u32,
                4,
            )
        };
        assert!(n == 4, "the engine has no nav service (`ae_query` {n})");
        out[0] != 0
    }
}

/// [`MovementClass::max_depth`]: no limit.
pub const ANY_DEPTH: u32 = u32::MAX;
pub const CLASS_NAME_MAX: usize = 32;
/// Name of the data record [`movement_classes!`](crate::movement_classes)
/// writes.
pub const CLASSES_DATA: &str = "nav.classes";
/// Bytes per class in that record: name (32, zero-padded), then
/// `clearance_cells, max_slope: u32, radius, speed: f32, min_depth,
/// max_depth, hover, crush: u32`.
pub const CLASS_BYTES: usize = 64;

/// Length of the record of `n` classes.
pub const fn classes_record_len(n: usize) -> usize {
    crate::abi::data_header_len(CLASSES_DATA) + n * CLASS_BYTES
}

/// The record of `classes` (`B` must be [`classes_record_len`]).
pub const fn classes_record<const B: usize>(classes: &[MovementClass]) -> [u8; B] {
    use crate::abi::{put_bytes, put_u32};
    assert!(B == classes_record_len(classes.len()), "record length");
    let mut b = [0u8; B];
    let mut at = crate::abi::put_data_header(&mut b, CLASSES_DATA);
    let mut i = 0;
    while i < classes.len() {
        let c = &classes[i];
        assert!(
            !c.name.is_empty() && c.name.len() <= CLASS_NAME_MAX,
            "a movement class name is 1..=32 bytes"
        );
        put_bytes(&mut b, at, c.name.as_bytes());
        put_u32(&mut b, at + 32, c.clearance_cells);
        put_u32(&mut b, at + 36, c.max_slope);
        put_u32(&mut b, at + 40, c.radius.to_bits());
        put_u32(&mut b, at + 44, c.speed.to_bits());
        put_u32(&mut b, at + 48, c.min_depth);
        put_u32(&mut b, at + 52, c.max_depth);
        put_u32(&mut b, at + 56, c.hover as u32);
        put_u32(&mut b, at + 60, c.crush);
        at += CLASS_BYTES;
        i += 1;
    }
    b
}

/// Declare the game's movement classes (at most one per module), index 0
/// first:
///
/// ```ignore
/// ae_sdk::movement_classes![
///     MovementClass { name: "tank", clearance_cells: 2, max_slope: 95, radius: 4.2, speed: 80.0, min_depth: 0, max_depth: 20, hover: false, crush: 400 },
///     MovementClass { name: "boat", clearance_cells: 2, max_slope: 60, radius: 5.0, speed: 72.0, min_depth: 30, max_depth: ANY_DEPTH, hover: false, crush: 0 },
/// ];
/// ```
#[macro_export]
macro_rules! movement_classes {
    ($($class:expr),+ $(,)?) => {
        const _: () = {
            const CLASSES: &[$crate::nav::MovementClass] = &[$($class),+];
            #[used]
            #[cfg_attr(target_family = "wasm", unsafe(link_section = "ae.schema"))]
            static RECORD: [u8; $crate::nav::classes_record_len(CLASSES.len())] = $crate::nav::classes_record(CLASSES);
        };
    };
}

/// [`NavMode::mode`] values.
pub mod mode {
    pub const IDLE: u32 = 0;
    pub const WAITING: u32 = 1;
    pub const MOVING: u32 = 2;
    pub const ARRIVED: u32 = 3;
    pub const BLOCKED: u32 = 4;
    pub const UNREACHABLE: u32 = 5;
}

const _: () = {
    assert!(<Body as Component>::ID == crate::abi::engine::BODY);
    assert!(<NavAgent as Component>::ID == crate::abi::engine::NAV_AGENT);
    assert!(<Position as Component>::ID == crate::abi::engine::POSITION);
    assert!(<NavMode as Component>::ID == crate::abi::engine::NAV_MODE);
    assert!(<Goal as Component>::ID == crate::abi::engine::GOAL);
    assert!(<MoveOrder as crate::Event>::ID == crate::abi::engine::MOVE_ORDER);
    assert!(<OrderPoint as crate::Event>::ID == crate::abi::engine::ORDER_POINT);
    assert!(<TerrainEdit as crate::Event>::ID == crate::abi::engine::TERRAIN_EDIT);
    assert!(<TerrainCrater as crate::Event>::ID == crate::abi::engine::TERRAIN_CRATER);
    assert!(<NavRepaired as crate::Event>::ID == crate::abi::engine::NAV_REPAIRED);
    assert!(<CostOverlay as crate::Event>::ID == crate::abi::engine::COST_OVERLAY);
    assert!(<MapStart as crate::Event>::ID == crate::abi::engine::MAP_START);
    assert!(<MapProp as crate::Event>::ID == crate::abi::engine::MAP_PROP);
    assert!(<Obstacle as Component>::ID == crate::abi::engine::OBSTACLE);
    assert!(<Crushed as crate::Event>::ID == crate::abi::engine::CRUSHED);
    assert!(<Push as crate::Event>::ID == crate::abi::engine::PUSH);
};

/// Declare every component and event the engine's nav, spatial and view
/// services read or write (see [`crate::declare!`]), for a module that
/// schedules those services without naming all of them in its systems.
#[macro_export]
macro_rules! use_nav {
    () => {
        $crate::declare!(
            $crate::nav::Position,
            $crate::nav::Body,
            $crate::nav::NavAgent,
            $crate::nav::NavMode,
            $crate::nav::Goal,
            $crate::nav::Team,
            $crate::nav::Sensor,
            $crate::nav::MoveOrder,
            $crate::nav::OrderPoint,
            $crate::nav::TerrainEdit,
            $crate::nav::TerrainCrater,
            $crate::nav::NavRepaired,
            $crate::nav::CostOverlay,
            $crate::nav::Obstacle,
            $crate::nav::Crushed,
            $crate::nav::Push,
        );
    };
}
