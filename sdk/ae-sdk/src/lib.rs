//! Rust SDK for AssembleEngine sim modules.
//!
//! ```ignore
//! use ae_sdk::{Component, Run, system, schedule};
//!
//! #[repr(C)]
//! #[derive(Clone, Copy, Component)]
//! pub struct Position { pub x: f32, pub y: f32 }
//!
//! #[system(write(Position), read(Velocity))]
//! fn integrate(run: &Run) {
//!     let (p, v) = (run.write::<Position>(), run.read::<Velocity>());
//!     for i in run.rows() { p[i].x += v[i].x; }
//! }
//!
//! schedule!(integrate);
//! ```
//!
//! Rules a module must follow (the engine checks what it can):
//! * No sim state outside components: statics and thread-locals are not
//!   saved, hashed or shared between workers.
//! * A system only touches the columns of its own range, and only writes
//!   the terms it declared `write`.
//! * Structural changes and events go through [`despawn`], [`add`],
//!   [`remove`], [`Spawn`] and [`emit`]; they take effect when the system's
//!   layer is done.

pub use ae_abi as abi;
/// The sim's float functions: `math::sin`, `math::sqrt`, … (`ae_math`). Sim
/// code uses these, not std's float methods or `libm`.
pub use ae_math as math;
pub use ae_sdk_macros::{Component, schedule, system};

// The derive names `::ae_sdk`; this lets the SDK use it on its own types.
extern crate self as ae_sdk;

pub mod heap;

#[cfg(feature = "nav")]
pub mod nav;
#[cfg(feature = "water")]
pub mod water;

#[cfg(feature = "rotation-snap")]
pub mod rotation;

#[cfg(feature = "catalog")]
pub mod catalog;

#[cfg(feature = "anim")]
pub mod anim;

#[cfg(feature = "aim")]
pub mod aim;

#[cfg(feature = "fx")]
pub mod fx;

#[cfg(feature = "life")]
pub mod life;

#[cfg(feature = "expire")]
pub mod expire;

#[cfg(feature = "weapons")]
pub mod weapons;

#[cfg(feature = "spatial")]
pub mod spatial;

#[cfg(feature = "shots")]
pub mod shots;

pub mod channel;
pub mod content;

#[cfg(feature = "nav")]
pub mod vision;

#[cfg(feature = "script")]
pub mod script;

pub mod stream;
pub use stream::{Degraded, level};

use abi::RunDesc;

/// Engine entity id.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Entity(pub u64);

impl Entity {
    /// Index part of the id (stable while the entity lives).
    pub fn index(self) -> u32 {
        self.0 as u32
    }
}

/// A component type. Implemented by `#[derive(Component)]`.
///
/// # Safety
/// The type must be `#[repr(C)]`, `Copy`, and its schema record must match
/// its layout. Only the derive should implement it.
pub unsafe trait Component: Copy + 'static {
    const ID: u64;
    const NAME: &'static str;
    const SCHEMA: &'static [u8];
}

/// A singleton type: one value of the world, of no entity (a match's state,
/// a score). Implemented by `#[derive(Component)]` with
/// `#[component(singleton)]`. A system names it with `single(T)` or
/// `single_mut(T)` ([`Run::single`], [`Run::single_mut`]), which order it
/// against other systems as a component's `read` and `write` do.
///
/// # Safety
/// As for [`Component`].
pub unsafe trait Singleton: Copy + 'static {
    const ID: u64;
    const NAME: &'static str;
    const SCHEMA: &'static [u8];
}

/// An event stream type. Implemented by `#[derive(Component)]` with
/// `#[component(event)]`.
///
/// # Safety
/// As for [`Component`].
pub unsafe trait Event: Copy + 'static {
    const ID: u64;
    const NAME: &'static str;
    const SCHEMA: &'static [u8];
}

/// An event that players may send (`#[component(event, command)]`), such as
/// with `ae_ui_sdk::guest::send_command` from a client module.
///
/// # Safety
/// As for [`Component`].
pub unsafe trait Command: Event {}

/// A field value type the schema can describe.
///
/// # Safety
/// `KIND` must describe the type's bytes.
pub unsafe trait Field {
    const KIND: u32;
}

macro_rules! field_kinds {
    ($($t:ty => $k:ident),* $(,)?) => { $(unsafe impl Field for $t { const KIND: u32 = abi::$k; })* };
}
field_kinds!(u8 => FIELD_U8, i8 => FIELD_I8, u16 => FIELD_U16, i16 => FIELD_I16, u32 => FIELD_U32, i32 => FIELD_I32,
    u64 => FIELD_U64, i64 => FIELD_I64, f32 => FIELD_F32, f64 => FIELD_F64, bool => FIELD_BOOL, Entity => FIELD_ENTITY);

unsafe impl<T: Field, const N: usize> Field for [T; N] {
    const KIND: u32 = T::KIND | abi::FIELD_ARRAY;
}

std::thread_local! {
    /// This worker's system calls so far (each instance has its own).
    static CALL: core::cell::Cell<u64> = const { core::cell::Cell::new(0) };
}

/// The current system call on this worker: keys what may be kept for one
/// call only, as reads give the layer's start throughout a call
/// ([`anim::Bones::of`]).
#[cfg(feature = "anim")]
pub(crate) fn call() -> u64 {
    CALL.with(core::cell::Cell::get)
}

/// One system call: a range of rows and the columns of the system's terms.
pub struct Run {
    desc: &'static RunDesc,
}

impl Run {
    /// # Safety
    /// `desc` must be the descriptor offset the host passed to the system export.
    #[doc(hidden)]
    pub unsafe fn from_desc(desc: u32) -> Self {
        CALL.with(|c| c.set(c.get() + 1));
        Self {
            desc: unsafe { &*(desc as usize as *const RunDesc) },
        }
    }

    pub fn tick(&self) -> u64 {
        self.desc.tick
    }

    /// The host's game parameter.
    pub fn param(&self) -> u64 {
        self.desc.param
    }

    /// The host's second game parameter (0 when it sets none).
    pub fn param2(&self) -> u64 {
        self.desc.param2
    }

    /// This range's position in the system's range list (archetype
    /// order, then row order; the same at any worker count).
    pub fn range(&self) -> u32 {
        self.desc.range
    }

    /// Rows in this range.
    pub fn len(&self) -> usize {
        self.desc.count as usize
    }

    pub fn is_empty(&self) -> bool {
        self.desc.count == 0
    }

    pub fn entities(&self) -> &[Entity] {
        if self.desc.count == 0 {
            return &[];
        }
        unsafe { core::slice::from_raw_parts(self.desc.entities as usize as *const Entity, self.len()) }
    }

    /// Row indices this call should visit: every row, or for a staggered
    /// system the rows whose turn it is.
    pub fn rows(&self) -> impl Iterator<Item = usize> + '_ {
        let (n, phase) = (self.desc.stagger_n, self.desc.stagger_phase);
        let entities = self.entities();
        (0..self.len()).filter(move |&i| n == 0 || entities[i].index() % n == phase)
    }

    fn term<T: Component>(&self) -> usize {
        match self.term_slot(T::ID) {
            Some(i) => i,
            None => panic!("system has no query term for {}", T::NAME),
        }
    }

    #[inline]
    fn term_slot(&self, id: u64) -> Option<usize> {
        let terms = &self.desc.term_ids[..self.desc.term_count as usize];
        terms.iter().position(|&t| t == id)
    }

    /// The observer a stream system (`#[system(stream, ..)]`) streams for:
    /// the host's choice, such as a player's allyteam.
    pub fn observer(&self) -> u32 {
        unsafe { host::ae_stream_observer() }
    }

    /// The system has a query term for `T`.
    pub fn has<T: Component>(&self) -> bool {
        self.desc.term_ids[..self.desc.term_count as usize].contains(&T::ID)
    }

    /// The first row of a term's column (`write`: a term declared `write`).
    /// For the SDK's own row access (`script::Unit`).
    #[doc(hidden)]
    pub fn column_ptr<T: Component>(&self, write: bool) -> *mut T {
        let i = self.term::<T>();
        assert!(
            !write || self.desc.write_mask & (1 << i) != 0,
            "{} is a read-only term",
            T::NAME
        );
        self.desc.columns[i] as usize as *mut T
    }

    /// The column of a term declared `read` or `write`.
    pub fn read<T: Component>(&self) -> &[T] {
        let i = self.term::<T>();
        if self.desc.count == 0 {
            return &[];
        }
        unsafe { core::slice::from_raw_parts(self.desc.columns[i] as usize as *const T, self.len()) }
    }

    /// From a stream system: an interpolated `read` term's previous-tick
    /// values (its `<Name>.prev` shadow, which the host appends to a stream
    /// system's query).
    pub fn read_prev<T: Component>(&self) -> &[T] {
        let shadow = abi::name_id_from(abi::name_id(T::NAME), ".prev");
        let n = self.desc.term_count as usize;
        let Some(i) = self.desc.term_ids[n..].iter().position(|&t| t == shadow) else {
            panic!("no previous-tick {}: a stream system's interpolated read term", T::NAME)
        };
        if self.desc.count == 0 {
            return &[];
        }
        unsafe { core::slice::from_raw_parts(self.desc.columns[n + i] as usize as *const T, self.len()) }
    }

    /// The column of a term declared `write`. Call once per term per run:
    /// two calls for the same type alias.
    #[allow(clippy::mut_from_ref)]
    pub fn write<T: Component>(&self) -> &mut [T] {
        let i = self.term::<T>();
        assert!(self.desc.write_mask & (1 << i) != 0, "{} is a read-only term", T::NAME);
        if self.desc.count == 0 {
            return &mut [];
        }
        unsafe { core::slice::from_raw_parts_mut(self.desc.columns[i] as usize as *mut T, self.len()) }
    }

    /// The slot of singleton `T`, past the query's terms.
    fn single_slot<T: Singleton>(&self) -> usize {
        let n = self.desc.term_count as usize;
        match self.desc.term_ids[n..].iter().position(|&t| t == T::ID) {
            Some(i) => n + i,
            None => panic!("system does not declare the singleton {}", T::NAME),
        }
    }

    /// The singleton `T`, which the system declares `single` or
    /// `single_mut`; `None` until a system has set it ([`set_single`]).
    pub fn single<T: Singleton>(&self) -> Option<&T> {
        let at = self.desc.columns[self.single_slot::<T>()] as usize;
        // SAFETY: the host's address of the world's value, which only a
        // system in another layer, or this one through `single_mut`, writes.
        (at != 0).then(|| unsafe { &*(at as *const T) })
    }

    /// The singleton `T` to write in place, which the system declares
    /// `single_mut`; `None` until it is set. Call once per run: two
    /// borrows of it alias.
    #[allow(clippy::mut_from_ref)]
    pub fn single_mut<T: Singleton>(&self) -> Option<&mut T> {
        let i = self.single_slot::<T>();
        assert!(self.desc.write_mask & (1 << i) != 0, "{} is read-only here", T::NAME);
        let at = self.desc.columns[i] as usize;
        // SAFETY: as in `single`; no other system of the layer has it, and
        // this one runs on one worker.
        (at != 0).then(|| unsafe { &mut *(at as *mut T) })
    }

    /// Events of a stream this system declared in `reads_events`: every
    /// event emitted since this system last ran (see `ae_sim::events`).
    pub fn events<E: Event>(&self) -> &[E] {
        let spans = &self.desc.events[..self.desc.event_count as usize];
        let Some(span) = spans.iter().find(|s| s.stream == E::ID) else {
            panic!("system does not read events of {}", E::NAME)
        };
        if span.count == 0 {
            return &[];
        }
        unsafe { core::slice::from_raw_parts(span.ptr as usize as *const E, span.count as usize) }
    }

    /// `T` of another entity, read during this run and copied out: `None`
    /// when it is not alive or does not have `T`. The system declares
    /// `get(T)`; reading a component it writes is rejected at load.
    pub fn get_of<T: Component>(&self, entity: Entity) -> Option<T> {
        let mut out = core::mem::MaybeUninit::<T>::uninit();
        let n = unsafe {
            host::ae_get(
                entity.0,
                T::ID,
                out.as_mut_ptr() as usize as u32,
                core::mem::size_of::<T>() as u32,
            )
        };
        (n != 0).then(|| unsafe { out.assume_init() })
    }
}

#[cfg(target_family = "wasm")]
mod host {
    #[link(wasm_import_module = "env")]
    unsafe extern "C" {
        pub fn ae_spawn(record: u32, len: u32);
        pub fn ae_despawn(entity: u64);
        pub fn ae_add(entity: u64, component: u64, data: u32, len: u32);
        pub fn ae_remove(entity: u64, component: u64);
        pub fn ae_emit(stream: u64, data: u32, len: u32);
        pub fn ae_set_single(component: u64, data: u32, len: u32);
        pub fn ae_stream_single(component: u64, data: u32, len: u32);
        pub fn ae_get(entity: u64, component: u64, out: u32, len: u32) -> u32;
        pub fn ae_spawn_child(parent: u64, record: u32, len: u32);
        pub fn ae_set_parent(child: u64, parent: u64);
        pub fn ae_parent(entity: u64) -> u64;
        pub fn ae_children(entity: u64, out: u32, cap: u32) -> u32;
        pub fn ae_stream_observer() -> u32;
        pub fn ae_stream_submit(record: u32, len: u32);
        pub fn ae_stream_row(record: u32, len: u32);
        pub fn ae_spatial_radius(x: f32, y: f32, r: f32, out: u32, cap: u32) -> u32;
        pub fn ae_lookup(scope: u64, name: u64) -> u32;
        #[allow(dead_code)]
        pub fn ae_query(op: u64, input: u32, input_len: u32, out: u32, out_len: u32) -> u32;
        pub fn ae_channel_send(channel: u64, data: u32, len: u32);
        pub fn ae_channel_begin(channel: u64) -> u32;
        pub fn ae_channel_read(out: u32);
        pub fn ae_channel_commit(data: u32, len: u32);
        pub fn ae_channel_release();
    }
}

#[cfg(not(target_family = "wasm"))]
#[allow(clippy::missing_safety_doc)]
mod host {
    fn native() -> ! {
        panic!("sim module imports exist only inside the engine")
    }
    pub unsafe fn ae_spawn(_: u32, _: u32) {
        native()
    }
    pub unsafe fn ae_despawn(_: u64) {
        native()
    }
    pub unsafe fn ae_add(_: u64, _: u64, _: u32, _: u32) {
        native()
    }
    pub unsafe fn ae_remove(_: u64, _: u64) {
        native()
    }
    pub unsafe fn ae_emit(_: u64, _: u32, _: u32) {
        native()
    }
    pub unsafe fn ae_set_single(_: u64, _: u32, _: u32) {
        native()
    }
    pub unsafe fn ae_stream_single(_: u64, _: u32, _: u32) {
        native()
    }
    pub unsafe fn ae_get(_: u64, _: u64, _: u32, _: u32) -> u32 {
        native()
    }
    pub unsafe fn ae_spawn_child(_: u64, _: u32, _: u32) {
        native()
    }
    pub unsafe fn ae_set_parent(_: u64, _: u64) {
        native()
    }
    pub unsafe fn ae_parent(_: u64) -> u64 {
        native()
    }
    pub unsafe fn ae_children(_: u64, _: u32, _: u32) -> u32 {
        native()
    }
    pub unsafe fn ae_stream_observer() -> u32 {
        native()
    }
    pub unsafe fn ae_stream_submit(_: u32, _: u32) {
        native()
    }
    pub unsafe fn ae_stream_row(_: u32, _: u32) {
        native()
    }
    pub unsafe fn ae_spatial_radius(_: f32, _: f32, _: f32, _: u32, _: u32) -> u32 {
        native()
    }
    pub unsafe fn ae_lookup(_: u64, _: u64) -> u32 {
        native()
    }
    #[allow(dead_code)]
    pub unsafe fn ae_query(_: u64, _: u32, _: u32, _: u32, _: u32) -> u32 {
        native()
    }
    pub unsafe fn ae_channel_send(_: u64, _: u32, _: u32) {
        native()
    }
    pub unsafe fn ae_channel_begin(_: u64) -> u32 {
        native()
    }
    pub unsafe fn ae_channel_read(_: u32) {
        native()
    }
    pub unsafe fn ae_channel_commit(_: u32, _: u32) {
        native()
    }
    pub unsafe fn ae_channel_release() {
        native()
    }
}

fn bytes_of<T: Copy>(value: &T) -> (u32, u32) {
    (value as *const T as usize as u32, size_of::<T>() as u32)
}

/// The sim's frames a second (`ae_abi::sim::TICK_HZ`), the game's choice:
/// game code counts time in milliseconds or seconds and converts with it.
pub fn tick_hz() -> u32 {
    use core::sync::atomic::{AtomicU32, Ordering};
    static HZ: AtomicU32 = AtomicU32::new(0);
    match HZ.load(Ordering::Relaxed) {
        0 => {
            let hz = unsafe { host::ae_lookup(abi::sim::SCOPE, abi::sim::TICK_HZ) };
            assert!(hz != abi::lookup::MISSING && hz > 0, "the host gives no tick rate");
            HZ.store(hz, Ordering::Relaxed);
            hz
        }
        hz => hz,
    }
}

/// Frames of `ms` milliseconds, rounded up: `ceil(ms × rate / 1000)`.
pub fn ms_ticks(ms: u32) -> u64 {
    (ms as u64 * tick_hz() as u64).div_ceil(1000)
}

/// Despawn `entity` and its descendants (its children, theirs, ...) when
/// the system's commands apply.
pub fn despawn(entity: Entity) {
    unsafe { host::ae_despawn(entity.0) }
}

/// Make `child` the last child of `parent` when the system's commands
/// apply (nothing when either is gone, or when `child` is `parent` or one
/// of its ancestors). A despawn takes the children with it.
pub fn set_parent(child: Entity, parent: Entity) {
    unsafe { host::ae_set_parent(child.0, parent.0) }
}

/// Make `child` a root when the system's commands apply.
pub fn remove_parent(child: Entity) {
    unsafe { host::ae_set_parent(child.0, 0) }
}

/// The parent of `entity`, as the system's layer started (links change
/// only where commands apply).
pub fn parent(entity: Entity) -> Option<Entity> {
    match unsafe { host::ae_parent(entity.0) } {
        0 => None,
        p => Some(Entity(p)),
    }
}

/// The children of `entity` in link order, as the system's layer started:
/// the first `out.len()` of them written to `out`, and their count, which
/// may be larger.
pub fn children(entity: Entity, out: &mut [Entity]) -> usize {
    let (ptr, cap) = (out.as_mut_ptr() as usize as u32, out.len() as u32);
    unsafe { host::ae_children(entity.0, ptr, cap) as usize }
}

/// Add `value` to `entity`, or overwrite it.
pub fn add<C: Component>(entity: Entity, value: &C) {
    let (ptr, len) = bytes_of(value);
    unsafe { host::ae_add(entity.0, C::ID, ptr, len) }
}

pub fn remove<C: Component>(entity: Entity) {
    unsafe { host::ae_remove(entity.0, C::ID) }
}

/// Give the world `value` as its singleton `T` when the system's commands
/// apply: the first one, or over the one there. A system that declares
/// `single_mut(T)` can change it in place instead.
pub fn set_single<T: Singleton>(value: &T) {
    let (ptr, len) = bytes_of(value);
    unsafe { host::ae_set_single(T::ID, ptr, len) }
}

pub fn emit<E: Event>(event: &E) {
    emit_all(core::slice::from_ref(event))
}

/// [`emit`] each of `events`, in order, in one host call: a system that
/// emits one for every row collects them and calls this once.
pub fn emit_all<E: Event>(events: &[E]) {
    let (ptr, len) = (events.as_ptr() as usize as u32, core::mem::size_of_val(events) as u32);
    unsafe { host::ae_emit(E::ID, ptr, len) }
}

/// Entities whose centre lies within `r` of `(x, y)`, from the spatial
/// index the host's `spatial` system built last (a module that calls this
/// lists `host(spatial)` in its `schedule!`, and runs `after(spatial)` to see
/// this tick's positions). Fills `out` with up to `out.len()` ids, in the
/// index's fixed order, and returns the total count, which may be larger.
pub fn spatial_radius(x: f32, y: f32, r: f32, out: &mut [Entity]) -> usize {
    let (ptr, cap) = (out.as_mut_ptr() as usize as u32, out.len() as u32);
    unsafe { host::ae_spatial_radius(x, y, r, ptr, cap) as usize }
}

/// Builds a spawn record: `Spawn::new().with(&a).with(&b).submit()`.
pub struct Spawn {
    buf: [u64; Spawn::WORDS],
    len: usize,
    count: u32,
}

impl Spawn {
    const WORDS: usize = 128;

    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        Self {
            buf: [0; Self::WORDS],
            len: 8,
            count: 0,
        }
    }

    fn bytes(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.buf.as_mut_ptr().cast::<u8>(), Self::WORDS * 8) }
    }

    pub fn with<C: Component>(self, value: &C) -> Self {
        let src = unsafe { core::slice::from_raw_parts((value as *const C).cast::<u8>(), size_of::<C>()) };
        self.with_bytes(C::ID, src)
    }

    /// A component by id and value bytes (as [`Self::with`]; the host
    /// checks the size). Always inlined: [`Self::with`]'s size is then
    /// known, and the copy is a few stores, not a `memory.copy` call.
    #[inline(always)]
    pub fn with_bytes(mut self, id: u64, src: &[u8]) -> Self {
        let size = src.len();
        let at = self.len;
        assert!(
            at + 16 + size.next_multiple_of(8) <= Self::WORDS * 8,
            "spawn record too large"
        );
        let b = self.bytes();
        abi::put_u64(b, at, id);
        abi::put_u32(b, at + 8, size as u32);
        b[at + 16..at + 16 + size].copy_from_slice(src);
        self.len = at + 16 + size.next_multiple_of(8);
        self.count += 1;
        self
    }

    pub fn submit(mut self) {
        let count = self.count;
        abi::put_u32(self.bytes(), 0, count);
        let (ptr, len) = (self.buf.as_ptr() as usize as u32, self.len as u32);
        unsafe { host::ae_spawn(ptr, len) }
    }

    /// Spawn it as the last child of `parent` (nothing when `parent` is
    /// gone by the time the commands apply).
    pub fn submit_child(mut self, parent: Entity) {
        let count = self.count;
        abi::put_u32(self.bytes(), 0, count);
        let (ptr, len) = (self.buf.as_ptr() as usize as u32, self.len as u32);
        unsafe { host::ae_spawn_child(parent.0, ptr, len) }
    }
}

/// From a stream system: a row it makes up (a radar blip, a ghost) for the
/// render world, `StreamRow::new(id).with(&a).submit()`. `id` must be
/// non-zero and unique among the frame's rows (a sim entity's id, or one
/// the system chooses).
pub struct StreamRow {
    entity: u64,
    spawn: Spawn,
}

impl StreamRow {
    pub fn new(entity: u64) -> Self {
        Self {
            entity,
            spawn: Spawn::new(),
        }
    }

    pub fn with<C: Component>(self, value: &C) -> Self {
        Self {
            entity: self.entity,
            spawn: self.spawn.with(value),
        }
    }

    /// A component by id and value bytes, such as an interpolated
    /// component's previous-tick shadow (`name_id("<Name>.prev")`).
    pub fn with_bytes(self, id: u64, src: &[u8]) -> Self {
        Self {
            entity: self.entity,
            spawn: self.spawn.with_bytes(id, src),
        }
    }

    pub fn submit(mut self) {
        let count = self.spawn.count;
        abi::put_u32(self.spawn.bytes(), 0, count);
        // The entity id, then the components as a spawn record.
        let mut record = [0u64; Spawn::WORDS + 1];
        record[0] = self.entity;
        record[1..].copy_from_slice(&self.spawn.buf);
        let (ptr, len) = (record.as_ptr() as usize as u32, (8 + self.spawn.len) as u32);
        unsafe { host::ae_stream_row(ptr, len) }
    }
}

/// Declare components or events the module uses without a `#[system]`
/// naming them (e.g. ones only engine services create, like
/// `ae_sdk::catalog::Def`): puts copies of their schema records in this
/// crate, so they are in the module's schema however the linker treats
/// the crates that define them.
#[macro_export]
macro_rules! declare {
    ($($ty:ty),+ $(,)?) => {
        $(
            const _: () = {
                #[used]
                #[cfg_attr(target_family = "wasm", unsafe(link_section = "ae.schema"))]
                static RECORD: [u8; <$ty>::__AE_SCHEMA.len()] = <$ty>::__AE_SCHEMA;
            };
        )+
    };
}
