//! The sim module ABI, shared by the host (`ae_sim`) and the guest SDK
//! (`ae-sdk`). `no_std`, no dependencies, so it builds for every target.
//!
//! # Schema section
//!
//! A sim module describes its components, event streams and systems in a
//! wasm custom section named [`SCHEMA_SECTION`]. The section is a
//! concatenation of self-delimiting records. The linker concatenates them in
//! an order nobody controls, so the host never relies on record order:
//! components are keyed by stable id, systems by name, and system order comes
//! from the one [`KIND_ORDER`] record.
//!
//! Every record starts with `u32 kind, u32 len` (`len` counts the whole
//! record, header included, and is a multiple of 4). All numbers are
//! little-endian. Strings are `u32 len` + bytes padded to 4, except where a
//! record header already carries the length.
//!
//! | Kind | Body after the header |
//! |---|---|
//! | [`KIND_COMPONENT`] | `u64 id, u32 size, u32 align, u32 flags, u32 field_count, u32 name_len, u32 0`, name (pad 4), then per field: `u32 offset, u32 size, u32 kind, u32 flags, u32 name_len, u32 0`, name (pad 4) |
//! | [`KIND_SYSTEM`] | `u32 version, u32 mode, u32 cadence, u32 cadence_n, u32 cadence_phase, u32 terms, u32 emits, u32 reads, u32 gets, u32 after, u32 name_len, u32 0`, name (pad 4), terms `{u64 id, u32 access, u32 0}`, emitted stream ids `u64`, read stream ids `u64`, get component ids `u64`, `after` names as strings |
//! | [`KIND_ORDER`] | `u32 count, u32 0`, system names as strings |
//! | [`KIND_DATA`] | `u32 name_len, u32 0`, name (pad 4), payload (the rest of the record): named data for the engine's services, e.g. `nav.classes` |
//!
//! # Systems
//!
//! A system named `n` is the export `ae_sys_n(desc: u32)`. The host writes a
//! [`RunDesc`] into the calling worker's scratch memory and passes its
//! offset. The call covers one work range: `count` rows of the system's
//! query, columns in term order.

#![no_std]

pub const SCHEMA_SECTION: &str = "ae.schema";
pub const SYSTEM_EXPORT_PREFIX: &str = "ae_sys_";
/// A `schedule!` entry naming a host (native) system rather than one of the
/// module's own: `host:<name>`. The host must provide a system of that name.
pub const HOST_SYSTEM_PREFIX: &str = "host:";

pub const KIND_COMPONENT: u32 = 1;
pub const KIND_SYSTEM: u32 = 2;
pub const KIND_ORDER: u32 = 3;
pub const KIND_DATA: u32 = 4;

/// Component flag: the type is an event stream, not a component.
pub const COMPONENT_EVENT: u32 = 1 << 0;
/// Component flag (events only): players may send events of this stream as
/// commands (`ae_sim::input`); other streams only systems emit.
pub const COMPONENT_COMMAND: u32 = 1 << 1;
/// Component flag (components only): the engine keeps a shadow of it, its
/// value at the end of the previous tick, for the renderer to interpolate
/// from. The shadow is derived (each tick starts by copying the component
/// into it), so digests and saves leave it out.
pub const COMPONENT_INTERPOLATED: u32 = 1 << 2;
/// Component flag: a singleton, one value of the world itself, of no
/// entity. The world has none until a system sets it
/// ([`imports::SET_SINGLE`]). Systems name it with [`ACCESS_SINGLE`] or
/// [`ACCESS_SINGLE_MUT`]. Its view class is [`VIEW_NEVER`] or
/// [`VIEW_ALWAYS`]: it has neither an owner nor a place.
pub const COMPONENT_SINGLETON: u32 = 1 << 3;

/// Component flags bits 8..12: the component's view class, what an observer
/// may see of it, the same for all its fields. 0 is `VIEW_NEVER`. The
/// engine only records it and hands it to stream systems with their
/// archetype's columns ([`stream`]); what it means is the game's (`ae-sdk`'s
/// `view` module). A type whose fields need different classes is split
/// into one component per class.
pub const COMPONENT_VIEW_SHIFT: u32 = 8;
pub const COMPONENT_VIEW_MASK: u32 = 0xF << COMPONENT_VIEW_SHIFT;

/// Field flags.
pub const FIELD_HASHED: u32 = 1 << 0;
pub const FIELD_SYNCED: u32 = 1 << 1;
pub const FIELD_SAVED: u32 = 1 << 2;
/// The number of the player who sent the command: a `u32` every command
/// stream has. The runtime writes it, over whatever the command holds.
pub const FIELD_SENDER: u32 = 1 << 3;
pub const FIELD_DEFAULT: u32 = FIELD_HASHED | FIELD_SYNCED | FIELD_SAVED;

/// View classes ([`COMPONENT_VIEW_MASK`]).
pub const VIEW_NEVER: u32 = 0;
pub const VIEW_ALWAYS: u32 = 1;
pub const VIEW_OWNER_ONLY: u32 = 2;
pub const VIEW_LOS: u32 = 3;
pub const VIEW_RADAR_DEGRADED: u32 = 4;
pub const VIEW_GHOST: u32 = 5;

/// A view class by its attribute name (`#[component(view = "...")]`).
pub fn view_class(name: &str) -> Option<u32> {
    Some(match name {
        "never" => VIEW_NEVER,
        "always" => VIEW_ALWAYS,
        "owner" => VIEW_OWNER_ONLY,
        "los" => VIEW_LOS,
        "radar" => VIEW_RADAR_DEGRADED,
        "ghost" => VIEW_GHOST,
        _ => return None,
    })
}

/// Field value kinds. `KIND_ARRAY` is or-ed onto the element kind.
pub const FIELD_BYTES: u32 = 0;
pub const FIELD_U8: u32 = 1;
pub const FIELD_I8: u32 = 2;
pub const FIELD_U16: u32 = 3;
pub const FIELD_I16: u32 = 4;
pub const FIELD_U32: u32 = 5;
pub const FIELD_I32: u32 = 6;
pub const FIELD_U64: u32 = 7;
pub const FIELD_I64: u32 = 8;
pub const FIELD_F32: u32 = 9;
pub const FIELD_F64: u32 = 10;
pub const FIELD_BOOL: u32 = 11;
pub const FIELD_ENTITY: u32 = 12;
pub const FIELD_ARRAY: u32 = 1 << 8;

pub const ACCESS_READ: u32 = 0;
pub const ACCESS_WRITE: u32 = 1;
/// A query term the rows must not have (a NOT term): no column, and
/// neither a read nor a write for the scheduler.
pub const ACCESS_WITHOUT: u32 = 2;
/// A singleton the system reads, and one it also writes in place: for the
/// scheduler like a component, but no query term. Its address is in the
/// [`RunDesc::columns`] entry past the query's terms where `term_ids` has
/// its id, or 0 while the world has none.
pub const ACCESS_SINGLE: u32 = 3;
pub const ACCESS_SINGLE_MUT: u32 = 4;

pub const MODE_PARALLEL: u32 = 0;
pub const MODE_SERIAL: u32 = 1;
/// A stream system: not in the tick's schedule; the host runs it on
/// request to copy rows into a render world (read terms only, no commands
/// or events). Its work ranges run on several workers.
pub const MODE_STREAM: u32 = 2;
/// A stream system whose ranges run one after another on one worker, after
/// the [`MODE_STREAM`] ones: one that takes a channel's turn ([`channel`])
/// must be.
pub const MODE_STREAM_SERIAL: u32 = 3;

pub const CADENCE_EVERY_TICK: u32 = 0;
pub const CADENCE_EVERY: u32 = 1;
pub const CADENCE_STAGGERED: u32 = 2;
pub const CADENCE_ONCE: u32 = 3;

pub const MAX_TERMS: usize = 16;
pub const MAX_EVENT_READS: usize = 8;
/// Components a system may read of other entities (`get(T, ..)`).
pub const MAX_GETS: usize = 12;

/// Version of a [`KIND_SYSTEM`] record: 2 added the `get` list.
pub const SYSTEM_RECORD_VERSION: u32 = 2;

/// Byte offsets inside a component record.
pub mod component {
    pub const ID: usize = 8;
    pub const SIZE: usize = 16;
    pub const ALIGN: usize = 20;
    pub const FLAGS: usize = 24;
    pub const FIELD_COUNT: usize = 28;
    pub const NAME_LEN: usize = 32;
    pub const NAME: usize = 40;
    /// Field entry header length (name follows, padded to 4).
    pub const FIELD_HEADER: usize = 32;
    pub const FIELD_ID: usize = 0;
    pub const FIELD_OFFSET: usize = 8;
    pub const FIELD_SIZE: usize = 12;
    pub const FIELD_KIND: usize = 16;
    pub const FIELD_FLAGS: usize = 20;
    pub const FIELD_NAME_LEN: usize = 24;
}

/// Byte offsets inside a system record.
pub mod system {
    pub const VERSION: usize = 8;
    pub const MODE: usize = 12;
    pub const CADENCE: usize = 16;
    pub const CADENCE_N: usize = 20;
    pub const CADENCE_PHASE: usize = 24;
    pub const TERMS: usize = 28;
    pub const EMITS: usize = 32;
    pub const READS: usize = 36;
    pub const GETS: usize = 40;
    pub const AFTER: usize = 44;
    pub const NAME_LEN: usize = 48;
    pub const NAME: usize = 56;
    pub const TERM_LEN: usize = 16;
}

pub const fn pad4(n: usize) -> usize {
    (n + 3) & !3
}

/// Encoded length of a string with a `u32` length prefix.
pub const fn string_len(n: usize) -> usize {
    4 + pad4(n)
}

pub const fn put_u32(buf: &mut [u8], at: usize, v: u32) {
    let b = v.to_le_bytes();
    let mut i = 0;
    while i < 4 {
        buf[at + i] = b[i];
        i += 1;
    }
}

pub const fn put_u64(buf: &mut [u8], at: usize, v: u64) {
    put_u32(buf, at, v as u32);
    put_u32(buf, at + 4, (v >> 32) as u32);
}

pub const fn put_bytes(buf: &mut [u8], at: usize, bytes: &[u8]) {
    let mut i = 0;
    while i < bytes.len() {
        buf[at + i] = bytes[i];
        i += 1;
    }
}

/// Bytes of a [`KIND_DATA`] record before its payload.
pub const fn data_header_len(name: &str) -> usize {
    16 + pad4(name.len())
}

/// Write the header of a [`KIND_DATA`] record that fills `buf`; returns
/// the payload's offset.
pub const fn put_data_header(buf: &mut [u8], name: &str) -> usize {
    assert!(buf.len().is_multiple_of(4), "a data record's length is a multiple of 4");
    put_u32(buf, 0, KIND_DATA);
    put_u32(buf, 4, buf.len() as u32);
    put_u32(buf, 8, name.len() as u32);
    put_u32(buf, 12, 0);
    put_bytes(buf, 16, name.as_bytes());
    data_header_len(name)
}

pub const fn get_u32(buf: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([buf[at], buf[at + 1], buf[at + 2], buf[at + 3]])
}

pub const fn get_u64(buf: &[u8], at: usize) -> u64 {
    get_u32(buf, at) as u64 | (get_u32(buf, at + 4) as u64) << 32
}

/// FNV-1a 64: default stable id of a component, stream or field, from its name.
pub const fn name_id(name: &str) -> u64 {
    name_id_from(0xcbf2_9ce4_8422_2325, name)
}

/// FNV-1a 64 of `name` continuing from `h`: `name_id_from(name_id(a), b)`
/// is `name_id` of `a` followed by `b`.
pub const fn name_id_from(h: u64, name: &str) -> u64 {
    let bytes = name.as_bytes();
    let mut h = h;
    let mut i = 0;
    while i < bytes.len() {
        h ^= bytes[i] as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        i += 1;
    }
    h
}

/// Rows of one event stream a system reads this call.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EventSpan {
    pub stream: u64,
    /// Guest offset of the first event; events are packed at the stream's size.
    pub ptr: u32,
    pub count: u32,
}

/// One system call. Written by the host into worker scratch memory.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RunDesc {
    pub tick: u64,
    /// Game parameter set by the host (e.g. initial unit count).
    pub param: u64,
    /// The second game parameter, the game's own (0 when the host sets
    /// none).
    pub param2: u64,
    /// Position of the system in the schedule.
    pub system: u32,
    /// Index of this work range in the system's range list.
    pub range: u32,
    pub count: u32,
    /// Guest offset of `count` entity ids (`u64`).
    pub entities: u32,
    /// Row filter for staggered systems: visit rows whose entity index
    /// (low 32 bits of the id) `% stagger_n == stagger_phase`. 0 = all rows.
    pub stagger_n: u32,
    pub stagger_phase: u32,
    pub term_count: u32,
    pub event_count: u32,
    /// Bit `i` set: term `i` is written.
    pub write_mask: u32,
    /// Stream systems only: guest offset of the range's archetype table
    /// ([`stream::TableHeader`], then its [`stream::Column`]s); 0 otherwise.
    /// One with no query terms gets every singleton the world has instead.
    pub stream_table: u32,
    /// Guest offset of each term's column at the range's first row. Past
    /// `term_count`: a stream system's shadows, then the system's
    /// singletons ([`ACCESS_SINGLE`]).
    pub columns: [u32; MAX_TERMS],
    /// Stable component id of each term, for SDK type checks.
    pub term_ids: [u64; MAX_TERMS],
    pub events: [EventSpan; MAX_EVENT_READS],
}

pub const RUN_DESC_BYTES: usize = 64 + 4 * MAX_TERMS + 8 * MAX_TERMS + 16 * MAX_EVENT_READS;
const _: () = assert!(core::mem::size_of::<RunDesc>() == RUN_DESC_BYTES);
const _: () = assert!(core::mem::align_of::<RunDesc>() == 8);

impl RunDesc {
    pub const fn zeroed() -> Self {
        Self {
            tick: 0,
            param: 0,
            param2: 0,
            system: 0,
            range: 0,
            count: 0,
            entities: 0,
            stagger_n: 0,
            stagger_phase: 0,
            term_count: 0,
            event_count: 0,
            write_mask: 0,
            stream_table: 0,
            columns: [0; MAX_TERMS],
            term_ids: [0; MAX_TERMS],
            events: [EventSpan {
                stream: 0,
                ptr: 0,
                count: 0,
            }; MAX_EVENT_READS],
        }
    }
}

/// A stream system's copies into the render world. The host tells it what
/// its range's archetype holds ([`RunDesc::stream_table`]); the system
/// sends one batch (`ae_stream_submit(record, len)`): reservations of rows
/// in the render world, each for a set of components, and copies from its
/// own memory into those rows. The host only reserves, checks bounds,
/// copies and commits: which rows and components go where is the game's.
/// The system's ranges may run at once; the host takes their batches in
/// range order, so the frame is the same at any worker count.
pub mod stream {
    /// Most columns an archetype table lists.
    pub const MAX_COLUMNS: usize = 64;
    /// A table's bytes at most.
    pub const TABLE_BYTES: usize = 8 + 24 * MAX_COLUMNS;
    /// [`Copy::column`] for the entity ids (8 bytes a row).
    pub const ENTITIES: u32 = u32::MAX;

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct TableHeader {
        /// Columns that follow.
        pub count: u32,
        /// The archetype's index (stable for the world's life).
        pub archetype: u32,
    }

    /// One column of the range's archetype, shadows included.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Column {
        /// Component id (a shadow's is `name_id("<Name>.prev")`).
        pub id: u64,
        /// Guest offset of the column at the range's first row.
        pub offset: u32,
        /// Bytes a row.
        pub size: u32,
        /// The view class the module declared (a shadow: its component's).
        pub view: u32,
        pub reserved: u32,
    }

    /// The batch's header; then `reservations` [`Reservation`]s, `ids`
    /// component ids (`u64`) and `copies` [`Copy`]s.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct SubmitHeader {
        pub reservations: u32,
        pub ids: u32,
        pub copies: u32,
        pub reserved: u32,
    }

    /// `rows` rows in the render archetype of exactly the components
    /// `ids[first_id..first_id + id_count]`.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Reservation {
        pub first_id: u32,
        pub id_count: u32,
        pub rows: u32,
        pub reserved: u32,
    }

    /// `rows` values from guest offset `src` (contiguous) into reservation
    /// `reservation`'s column `column` (an index into its ids, or
    /// [`ENTITIES`]) from row `dst_row`. Every row of every column of a
    /// reservation must be written; the ids must be unique and non-zero.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Copy {
        pub reservation: u32,
        pub column: u32,
        pub dst_row: u32,
        pub rows: u32,
        pub src: u32,
        pub reserved: u32,
    }

    const _: () = assert!(core::mem::size_of::<Column>() == 24);
    const _: () = assert!(core::mem::size_of::<Copy>() == 24);
    const _: () = assert!(core::mem::size_of::<Reservation>() == 16);
}

/// Host imports (module `env`) a sim module may call. Component and stream
/// ids are the stable ids from the schema.
pub mod imports {
    /// `ae_spawn(record: u32, len: u32)`; record layout in `ae_sim::imports`.
    pub const SPAWN: &str = "ae_spawn";
    /// `ae_despawn(entity: u64)`.
    pub const DESPAWN: &str = "ae_despawn";
    /// `ae_add(entity: u64, component: u64, data: u32, len: u32)`.
    pub const ADD: &str = "ae_add";
    /// `ae_remove(entity: u64, component: u64)`.
    pub const REMOVE: &str = "ae_remove";
    /// `ae_set_single(component: u64, data: u32, len: u32)`: give the world
    /// this value of a singleton when the system's layer is done.
    pub const SET_SINGLE: &str = "ae_set_single";
    /// `ae_stream_single(component: u64, data: u32, len: u32)`, from a
    /// stream system: the frame's value of a singleton (once a frame).
    pub const STREAM_SINGLE: &str = "ae_stream_single";
    /// `ae_emit(stream: u64, data: u32, len: u32)`: one or more events of the
    /// stream, packed at `data`; `len` is a multiple of the event's size.
    pub const EMIT: &str = "ae_emit";
    /// `ae_spatial_radius(x: f32, y: f32, r: f32, out: u32, cap: u32) -> u32`:
    /// entities whose centre is within `r` of `(x, y)` in the spatial index
    /// the host rebuilt last; writes up to `cap` entity ids (`u64`) at `out`
    /// and returns the total count.
    pub const SPATIAL_RADIUS: &str = "ae_spatial_radius";
    /// `ae_get(entity: u64, component: u64, out: u32, len: u32) -> u32`: copy
    /// a component of another entity into the calling system's memory (1),
    /// or 0 when the entity is not alive or lacks it. Traps when the
    /// component is not in the system's `get` list or `len` is wrong.
    pub const GET: &str = "ae_get";
}

/// Stable ids of the components engine services read and write (defined in
/// `ae_sdk`; host services check the module's layout against them). Each is
/// [`name_id`](super::name_id) of its type name, as for any component: a game
/// cannot declare a type of the same name (the schema rejects two components
/// with one id).
pub mod engine {
    /// `Body { vx, vy, radius: f32 }`: a moving body's velocity and size.
    pub const BODY: u64 = super::name_id("Body");
    /// `NavAgent { max_speed: f32, profile: u32 }`.
    pub const NAV_AGENT: u64 = super::name_id("NavAgent");
    /// `Position { x, y: f32 }`: where a body is.
    pub const POSITION: u64 = super::name_id("Position");
    /// Singleton `Visibility { grid, sides }` (`ae_sdk::vision`): what each
    /// side sees and has seen.
    pub const VISIBILITY: u64 = super::name_id("Visibility");
    /// `Ground { y, nx, nz: f32 }`: the height and normal of the ground
    /// under a body.
    pub const GROUND: u64 = super::name_id("Ground");
    /// `NavMode { mode: u32 }`: a nav agent's mode after the last nav tick.
    pub const NAV_MODE: u64 = super::name_id("NavMode");
    /// `Goal { x, y: f32, group: u64 }`: a destination the map gave the unit.
    pub const GOAL: u64 = super::name_id("Goal");
    /// Event `MoveOrder { entity, x, y, group, kind, reserved }`.
    pub const MOVE_ORDER: u64 = super::name_id("MoveOrder");
    /// Event `TerrainEdit { x0, y0, x1, y1, set, blocked, height, cost }`: a
    /// game's edit of a cell rectangle.
    pub const TERRAIN_EDIT: u64 = super::name_id("TerrainEdit");
    /// Event `TerrainCrater { x, y, radius, depth, rim, ejecta, retention,
    /// flags, max_step, reserved }`: a game's impact crater.
    pub const TERRAIN_CRATER: u64 = super::name_id("TerrainCrater");
    /// Event `NavRepaired { version, x0, y0, x1, y1, flags }`: a
    /// navigation repair landed; navigation and collision use its terrain
    /// version.
    pub const NAV_REPAIRED: u64 = super::name_id("NavRepaired");
    /// Event `OrderPoint { group, index, x, y, reserved }`: a guide point of
    /// a route or formation order.
    pub const ORDER_POINT: u64 = super::name_id("OrderPoint");
    /// Event `CostOverlay { id, x0, y0, x1, y1, cost, op }`: add or remove a
    /// removable traversal cost overlay.
    pub const COST_OVERLAY: u64 = super::name_id("CostOverlay");
    /// `Team { ally: u32 }`: the allyteam that owns the entity.
    pub const TEAM: u64 = super::name_id("Team");
    /// `Sensor { los, radar: f32 }`: line-of-sight and radar radii.
    pub const SENSOR: u64 = super::name_id("Sensor");
    /// Event `SpawnRequest { def: u64, ally: u32, reserved: u32, x, y: f32 }`:
    /// spawn a catalogue def for an allyteam at a position.
    pub const SPAWN_REQUEST: u64 = super::name_id("SpawnRequest");
    /// `Def { id: u64 }`: the catalogue def an entity was spawned from.
    pub const DEF: u64 = super::name_id("Def");
    /// Event `MapStart { index, count: u32, x, y, extent_x, extent_y: f32 }`:
    /// a start point of the loaded map (the nav plugin's `map_starts`).
    pub const MAP_START: u64 = super::name_id("MapStart");
    /// Event `MapProp { kind: u64, index: u32, radius, x, y, turn, foot, nx,
    /// nz, sink, lean: f32, reserved }`: a prop of the loaded map (the nav
    /// plugin's `map_props`).
    pub const MAP_PROP: u64 = super::name_id("MapProp");
    /// `Obstacle { radius, half, dx, dy: f32, strength: u32 }`: what stands in
    /// units' way at a `Position` (the nav plugin's `nav_obstacles`).
    pub const OBSTACLE: u64 = super::name_id("Obstacle");
    /// Event `Crushed { obstacle, by: u64 }`: a unit went through an obstacle.
    pub const CRUSHED: u64 = super::name_id("Crushed");
    /// Event `Push { entity: u64, vx, vy: f32 }`: a velocity a unit is given
    /// on top of its own.
    pub const PUSH: u64 = super::name_id("Push");
    /// `Script { state, polls: u32, due: u64, ... }`: a unit's coroutine
    /// (M14; the layout is `ae_sdk::script::Script`'s).
    pub const SCRIPT: u64 = super::name_id("Script");
    /// `Callins { pending: u32, reserved: u32 }`: callins posted to a unit's
    /// script, not yet seen (M14; `ae_sdk::script::Callins`).
    pub const CALLINS: u64 = super::name_id("Callins");
    /// `Orientation { rot: [f32; 4] }`: a unit's orientation, a unit
    /// quaternion (x, y, z, w) from its frame (forward +x, up +y, right +z)
    /// to the world's (nav x, up, nav y) (M14; `ae_sdk::aim::Orientation`).
    pub const ORIENTATION: u64 = super::name_id("Orientation");
    /// `Weapons { ... }`: a unit's weapons as aiming sees them: aim-from and
    /// fire-from bones, aim requests and answers (M14;
    /// `ae_sdk::aim::Weapons`).
    pub const WEAPONS: u64 = super::name_id("Weapons");
    /// `Dying { killed_at: u64, cause: u32, flags: u32 }`: a unit killed,
    /// excluded by `without(Dying)` from spatial and nav (M14;
    /// `ae_sdk::life::Dying`).
    pub const DYING: u64 = super::name_id("Dying");
    /// `RotationSnap { sequence: u32 }`: a change skips interpolation into a
    /// unit's current rotation (`ae_sdk::rotation::RotationSnap`).
    pub const ROTATION_SNAP: u64 = super::name_id("RotationSnap");
    /// `Volume { shape: u32, centre, half: [f32; 3] }`: a unit's or
    /// building's solid in its frame, from its ground point; the shapes are
    /// [`super::volume`]'s (`ae_sdk::spatial::Volume`). `host(spatial)`
    /// reads it where a row has one, for [`super::query::SPATIAL_RAYS`].
    pub const VOLUME: u64 = super::name_id("Volume");
    /// `Cover { rot: [f32; 4], centre, half: [f32; 3], foot: f32, shape: u32 }`:
    /// a solid that stands still at a `Position` and stops shots
    /// (`ae_sdk::spatial::Cover`), which `host(cover)` reads.
    pub const COVER: u64 = super::name_id("Cover");
    /// `Shot { owner, target, weapon: u64, .. }`: a shot in flight
    /// (`ae_sdk::shots::Shot`), which `host(shots)` reads.
    pub const SHOT: u64 = super::name_id("Shot");
    /// `ShotMotion { pos, vel: [f32; 3] }`: its place and velocity, which
    /// `host(shots)` steps.
    pub const SHOT_MOTION: u64 = super::name_id("ShotMotion");
    /// Event `ShotImpact { shot, hit: u64, point, vel: [f32; 3], kind,
    /// reserved: u32 }`: a shot's flight ended.
    pub const SHOT_IMPACT: u64 = super::name_id("ShotImpact");
}

/// [`engine::VOLUME`]'s shapes (`Volume::shape`). In the unit's frame (x
/// forward, y up, z right, from its ground point), centred at `centre`.
pub mod volume {
    /// Not fitted yet (the default, all zeros): the game fits it. The
    /// engine takes it as an upright [`CYLINDER`] of the body's radius, as
    /// tall as it is wide, its base on the ground point.
    pub const FIT: u32 = 0;
    /// A ball of radius `half[0]`.
    pub const SPHERE: u32 = 1;
    /// A box of half extents `half`.
    pub const BOX: u32 = 2;
    /// A cylinder about the unit's up: radius `half[0]`, half height
    /// `half[1]`.
    pub const CYLINDER: u32 = 3;
    /// An ellipsoid of semi-axes `half`.
    pub const ELLIPSOID: u32 = 4;
    /// Beside a shape: rays and shots meet the unit while it dies too (an
    /// aircraft that falls). Without it they pass it from then on.
    pub const WHILE_DYING: u32 = 1 << 31;
}

/// What a shot, a ray or an explosion may hit, by how a row stands to its
/// owner (the shooter), and the ground and the water: a weapon's `collide`
/// mask, which [`query::SPATIAL_RAYS`] takes as a ray's flags as it is
/// (`ae_sdk::weapons::collide` re-exports these). One rule for both
/// ([`relation`]), so a ray never stops on a unit of an allyteam that an
/// explosion of the same mask would not hurt. (A row of no allyteam is
/// [`NEUTRAL`](collide::NEUTRAL) to both; whether a game's explosions reach
/// such a row at all is the game's.)
pub mod collide {
    /// Rows of another allyteam than the owner's.
    pub const ENEMY: u32 = 1;
    /// Rows of the owner's allyteam, the owner aside.
    pub const ALLY: u32 = 2;
    /// The owner itself. A ray never hits its `skip` entity (the shooter),
    /// so in a ray's mask this bit matches nothing.
    pub const OWN: u32 = 4;
    /// Rows of no allyteam (without a `Team`), and what stands on the map as
    /// cover ([`engine::COVER`](super::engine::COVER)).
    pub const NEUTRAL: u32 = 8;
    /// The ground (a ray: the ground's surface, or the bed under water).
    pub const GROUND: u32 = 16;
    /// The water's surface (a ray: where it crosses it, into the water or
    /// out of it).
    pub const WATER: u32 = 32;
    /// Other shots: a flying shot (`ae_sdk::shots`) meets the one it was
    /// fired at. A ray's matches nothing.
    pub const PROJECTILE: u32 = 64;
    /// Every unit bit.
    pub const UNITS: u32 = ENEMY | ALLY | OWN | NEUTRAL;
    /// Every bit there is.
    pub const ALL: u32 = UNITS | GROUND | WATER | PROJECTILE;

    /// The bit that decides whether a shot or an explosion of `owner`
    /// (allyteam `owner_ally`) may hit row `row` (allyteam `ally`, `None`
    /// for a row without one): [`OWN`] for the owner itself, [`ALLY`] for
    /// the owner's allyteam, [`NEUTRAL`] for a row of none, else [`ENEMY`].
    pub const fn relation(owner: u64, owner_ally: u32, row: u64, ally: Option<u32>) -> u32 {
        if row == owner {
            OWN
        } else {
            match ally {
                Some(a) if a == owner_ally => ALLY,
                Some(_) => ENEMY,
                None => NEUTRAL,
            }
        }
    }
}

/// The sim's own names (`ae_lookup` scope [`SCOPE`](sim::SCOPE)), the same
/// for every module of a runtime.
pub mod sim {
    /// `name_id("sim")`.
    pub const SCOPE: u64 = super::name_id("sim");
    /// Ticks a second (`name_id("tick_hz")`), chosen once per engine start.
    pub const TICK_HZ: u64 = super::name_id("tick_hz");
}

/// Unit coroutines (M14, `ae_sdk::script`). A module that runs them
/// declares its slot arena in a [`DATA`](script::DATA) record (payload:
/// `u32 slot_bytes, u32 slots, u64 component, u32 offset, u32 reserved`);
/// the host claims it in the shared memory, zeroes it for every new world,
/// and publishes where it is as names in scope [`SCOPE`](script::SCOPE)
/// (`ae_lookup`). It gives out the slots too: in each row of `component` the
/// `u32` at `offset` is the row's slot plus one, [`UNASSIGNED`] until the
/// host gives it one (before the next layer with a system that writes the
/// component), or [`RELEASED`] once the row needs none. A slot is free again
/// when no row holds it.
pub mod script {
    pub const DATA: &str = "script.slots";
    /// The lookup scope: `name_id("script")`.
    pub const SCOPE: u64 = super::name_id("script");
    /// Guest offset of slot 0 (`name_id("base")`).
    pub const BASE: u64 = super::name_id("base");
    /// Bytes per slot, a multiple of 16 (`name_id("slot_bytes")`).
    pub const SLOT_BYTES: u64 = super::name_id("slot_bytes");
    /// Slots (`name_id("slots")`).
    pub const SLOTS: u64 = super::name_id("slots");
    /// Slot alignment.
    pub const SLOT_ALIGN: u32 = 16;
    /// Bytes of the [`DATA`] payload.
    pub const DATA_BYTES: usize = 24;
    /// A row's slot field: it waits for one.
    pub const UNASSIGNED: u32 = 0;
    /// A row's slot field: it needs none (any more).
    pub const RELEASED: u32 = u32::MAX;
}

/// Name lookups (`ae_lookup(scope, name)`): host plugins publish names in
/// scopes, a module asks for them by hashes. The model service's scope is
/// the model's id ([`name_id`] of its name), its names [`name_id_from`]
/// one of these prefixes and the name.
pub mod lookup {
    /// A clip, numbered from 1.
    pub const CLIP: &str = "clip:";
    /// A bone, numbered from 0 (the model's root).
    pub const BONE: &str = "bone:";
    /// What the lookup returns for a name it does not have.
    pub const MISSING: u32 = u32::MAX;
}

/// Channels (`ae_store::channel`): content-blind connections from the sim
/// to render, by name id. The engine never reads what they carry.
///
/// | Import | From | What it does |
/// |---|---|---|
/// | `ae_channel_send(channel: u64, ptr, len)` | a system in the tick | append a record to the channel's outbox (dropped when the process has no such channel); outboxes merge in key order |
/// | `ae_channel_begin(channel: u64) -> u32` | a serial stream system | take the sim's turn (waits for the render side's): the bytes [`ae_channel_read`](READ) hands over, or [`MISSING`] |
/// | `ae_channel_read(out)` | a stream system | the turn's bytes: the outbox's length (`u32`), the outbox (records framed as a `u32` length and the bytes), then the shared buffer |
/// | `ae_channel_commit(ptr, len)` | a stream system | the new shared buffer; drops the outbox records the turn took and ends it |
/// | `ae_channel_release()` | a stream system | ends the turn with the buffer and the outbox unchanged |
///
/// A turn not committed when the system returns (or traps) ends with the
/// buffer unchanged. The client module's side is `ae_render_abi`'s
/// `ae_channel` imports.
pub mod channel {
    pub const SEND: &str = "ae_channel_send";
    pub const BEGIN: &str = "ae_channel_begin";
    pub const READ: &str = "ae_channel_read";
    pub const COMMIT: &str = "ae_channel_commit";
    pub const RELEASE: &str = "ae_channel_release";
    /// What `ae_channel_begin` returns for a channel the process lacks.
    pub const MISSING: u32 = u32::MAX;
    /// The most bytes one send carries.
    pub const MAX_SEND_BYTES: usize = 64 << 10;
}

/// Queries (`ae_query(op, input, input_len, out, out_len) -> u32`): pure
/// functions host plugins answer for module systems (`HostPlugin::query`),
/// by op id (`name_id` of the op's name). The return is the bytes written
/// to `out`; a malformed query traps.
pub mod query {
    /// What `ae_query` returns for an op no plugin answers.
    pub const MISSING: u32 = u32::MAX;
    /// The most bytes a query takes, and the most it writes; more traps.
    pub const MAX_BYTES: usize = 64 << 10;
    /// A model's shape (`ae_services::model`; content, read once at
    /// load). Input: the model id (`u64`). Output: bones (`u32`), clips
    /// (`u32`), the footprint (`f32`, `ae_model::footprint` of the rest
    /// bounds), then the rest bounds' min and max (6 × `f32`), then those of
    /// the pose it stands in (6 × `f32`; the rest bounds again when its rest
    /// pose is one): 60 bytes, as many as fit.
    /// An unknown model writes nothing (0 bytes).
    pub const MODEL_INFO: &str = "model:info";
    /// A clip. Input: the model id (`u64`), the clip (`u32`, from 1).
    /// Output: its duration in seconds (`f32`) and its tracks (`u32`); 0
    /// bytes for no such clip.
    pub const MODEL_CLIP: &str = "model:clip";
    /// A bone's chain to the root. Input: the model id (`u64`), the bone
    /// (`u32`). Output: the bones from it to the root (`u32` count), then
    /// per bone its index (`u32`) and its rest local transform as a 3x4
    /// matrix, rows first (12 × `f32`), as many as fit; 0 bytes for no such
    /// bone.
    pub const MODEL_CHAIN: &str = "model:chain";
    /// A bone's rest local as translation, rotation (xyzw) and scale.
    /// Input: the model id (`u64`), the bone (`u32`). Output: its parent
    /// (`u32`, `u32::MAX` for the root), then 10 × `f32`; 0 bytes for no
    /// such bone. The TRS is approximate where the rest is not one (see
    /// `ae_model::Bone`).
    pub const MODEL_BONE: &str = "model:bone";
    /// A clip's track on a bone. Input: the model id (`u64`), the clip
    /// (`u32`, from 1), the bone (`u32`). Output: its presence bits and key
    /// count (2 × `u32`; 0 and 0 where the clip does not animate the
    /// bone), then as many of its keys as fit (48 bytes each,
    /// `ae_model::Key`).
    pub const MODEL_TRACK: &str = "model:track";
    /// The map's ground height at a cell as the map starts (content: no
    /// `TerrainEdit` counts). Input: the cell's x and y (2 × `i32`);
    /// output: the height in decimetres (`i32`). A cell off the map is
    /// clamped to it.
    pub const NAV_GROUND: &str = "nav:ground";
    /// The water's depth at a cell as the map starts (content, as
    /// [`NAV_GROUND`], whose height is the water's surface there). Input:
    /// the cell's x and y (2 × `i32`); output: the depth in decimetres
    /// (`i32`), 0 on dry ground or a map without water. A cell off the
    /// map is clamped to it.
    pub const NAV_WATER: &str = "nav:water";
    /// Whether units of a movement class may stand in a cell as the map
    /// starts (content, as [`NAV_GROUND`]): the square of the class's
    /// clearance around it is on the map, open, of a depth it may enter and
    /// no steeper than it climbs. Input: the cell's x and y (2 × `i32`), then
    /// the class's clearance (cells, at most 16), steepest climb, least and
    /// most depth (decimetres) and whether it hovers (5 × `u32`, as in the
    /// `nav.classes` record). Output: 1 or 0 (`u32`).
    pub const NAV_FITS: &str = "nav:fits";
    /// A content file's bytes (`ae_services::catalog`: the files under
    /// `data/` the catalogue loaded with its defs; content, so in the
    /// content hash). Input: the byte offset (`u64`), then the path (UTF-8,
    /// such as `data/effects.json`). Output: the file's bytes from the
    /// offset on, as many as fit; fewer than fit: the end. A file the
    /// catalogue does not have traps; [`MISSING`] means no catalogue.
    pub const CONTENT_READ: &str = "content:read";
    /// Whether the catalogue has a content file [`CONTENT_READ`] reads, for
    /// one that may be left out (what a map brings). Input: the path; output:
    /// 1 or 0 (`u32`).
    pub const CONTENT_HAS: &str = "content:has";
    /// The first entity index above every live sim entity's, as the tick
    /// left them (the runtime's answer; stream systems only). Input: none;
    /// output: the index (`u32`). A stream system's made-up rows (rows of
    /// no sim entity) take their ids' indices from it: the render world
    /// holds one row an index.
    pub const STREAM_SPARE: &str = "stream:spare";
    /// Segments against the units' volumes, the ground and the water
    /// (`ae_services::spatial`, built by `host(spatial)` each time it runs:
    /// a system in a later layer of the tick sees this tick's positions,
    /// one before it the last build). World points are `[x, height, y]`:
    /// the nav plane's x, the height, the nav plane's y (the renderer's x,
    /// y, z; `Orientation`'s world).
    ///
    /// Input: rays of [`RAY_BYTES`] each, little-endian: `from` and `to`
    /// (2 × 3 × `f32`), `skip` (`u64`, an entity never hit: the shooter; 0
    /// for none), `flags` (`u32`, a [`super::collide`] mask: what may be
    /// hit, a weapon's `collide` as it is), `ally` (`u32`, the shooter's
    /// allyteam). A unit is hit only when its relation to the shooter
    /// ([`super::collide::relation`], `skip` the owner; a row without a
    /// `Team` is [`super::collide::NEUTRAL`]) is in `flags`:
    /// [`super::collide::OWN`] matches nothing, as `skip` is never hit, and
    /// [`super::collide::PROJECTILE`] nothing yet. Output: per
    /// ray, in order, its first hit in [`HIT_BYTES`]: `entity` (`u64`, the
    /// unit; 0 for the ground, the water or no hit), `toi` (`f32`, where
    /// along the segment, 0..=1), `kind` (`u32`, [`HIT_NONE`],
    /// [`HIT_UNIT`], [`HIT_GROUND`], [`HIT_WATER`] or [`HIT_COVER`]), `point` (3 ×
    /// `f32`, `from + (to - from) * toi`), 4 bytes of padding. Cover
    /// (`host(cover)`, in a module that schedules it) is hit by a ray with
    /// [`super::collide::NEUTRAL`], and `entity` is it; one that the ray starts
    /// inside is passed. The first
    /// hit is the least by (`toi`, `kind`, `entity`). A segment that starts
    /// inside a volume or under the ground hits it at 0; the water is hit
    /// where the segment crosses its surface, from above or from below.
    ///
    /// At most [`MAX_RAYS`] rays a call (the query limit, [`MAX_BYTES`]).
    /// Non-finite or huge coordinates (beyond ±[`RAY_LIMIT`]) and a flag
    /// outside [`super::collide::ALL`] trap, as does asking before
    /// `host(spatial)` has run.
    pub const SPATIAL_RAYS: &str = "spatial:rays";
    pub const RAY_BYTES: usize = 40;
    pub const HIT_BYTES: usize = 32;
    pub const MAX_RAYS: usize = MAX_BYTES / RAY_BYTES;
    /// The largest coordinate a ray may have, world units: 65,536 (2^16;
    /// maps reach about 20 km). The answers are accurate to about 1e-6 of
    /// a ray's length and coordinates (millimetres at map scale), not
    /// beyond.
    pub const RAY_LIMIT: f32 = 65_536.0;
    pub const HIT_NONE: u32 = 0;
    pub const HIT_UNIT: u32 = 1;
    pub const HIT_GROUND: u32 = 2;
    pub const HIT_WATER: u32 = 3;
    /// A flying shot's fuse (`ae_sdk::shots`; never a ray's): a unit came
    /// within it.
    pub const HIT_NEAR: u32 = 4;
    /// Another flying shot, the one it was fired at (never a ray's).
    pub const HIT_SHOT: u32 = 5;
    /// What stands on the map as cover ([`super::engine::COVER`]).
    pub const HIT_COVER: u32 = 6;
}
