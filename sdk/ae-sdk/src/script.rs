//! Unit coroutines (M14): each unit's script is a plain Rust `async fn`,
//! its future kept in a slot of a host-owned arena so it can wait across
//! ticks and be resumed on any worker instance.
//!
//! ```ignore
//! use ae_sdk::script::{self, Callins, Script, Unit, callin, on};
//!
//! ae_sdk::script_slots!(16384, unit);
//!
//! async fn unit(u: Unit) {
//!     on! {
//!         callin::HIT => on_hit(u),
//!         callin::STARTED_MOVING => on_start_moving(u),
//!         _ => look_around(u), // while none of the others runs
//!     }
//!     .await;
//! }
//!
//! async fn on_hit(u: Unit) {
//!     u.update(|c: &mut Counter| c.hits += 1);
//!     u.sleep(500).await;
//! }
//!
//! #[system(write(Script, Callins, Counter))]
//! fn scripts(run: &Run) {
//!     script::resume(run, unit);
//! }
//! ```
//!
//! How it holds together:
//! * **Slots.** The module declares the arena ([`script_slots!`]) with its
//!   script functions, so a slot is as large as their largest future: the
//!   host claims it in the shared memory, zeroes it for each new world and
//!   tells the module where it is (`ae_abi::script`). It also gives each
//!   unit its slot ([`Script::slot`]), between layers, the lowest free ones
//!   to the new units in the order of their entities: which slot never
//!   depends on the worker count, only the units with a script take one, and
//!   the future never moves (`Pin` holds). A slot starts with a header (the
//!   owner, the future's type, how to drop it), so a script left by a unit
//!   despawned mid-script is dropped when the slot is next used, and a
//!   unit resumed with another script than it started with traps. A save
//!   would store the arena as a blob; it loads only into the same module
//!   build.
//! * **Resuming.** [`resume`] runs inside an ordinary parallel system over
//!   the units' [`Script`] rows (fixed work ranges, so the result is the
//!   same at any worker count): a new row's future is made, and every row
//!   whose wake tick has come, or that has a callin it waits for, is polled
//!   once. A row the script has finished is dropped from its slot.
//! * **Its unit.** A script reaches its unit only through [`Unit`], which
//!   reads the row being polled (set for each poll, per instance), never
//!   through a pointer kept across an `await`: columns move between ticks.
//!   It writes only its own unit's components (the system's `write` terms);
//!   spawns and events go through the usual commands.
//! * **Waiting.** The engine's futures set the row's wake tick
//!   ([`Unit::sleep`], and the
//!   waits that check every tick: [`Unit::until`] and the animation ones)
//!   or its wait mask ([`Unit::callin`]). A poll that returns `Pending`
//!   having set neither awaited something that is not the engine's and
//!   traps. A unit that waits only for callins is not polled until one
//!   comes.
//! * **Callins** are bits in the unit's [`Callins`] row (the [`callin`]
//!   kinds), posted by any system that writes that row: the one that moves
//!   it, or one applying events (a hit) to their target's row. A callin
//!   reaches the script if it waits for it when [`resume`] sees it, or is
//!   polled that tick anyway; either way it is cleared then, so callins
//!   nobody waits for are dropped (as Recoil's are when no thread listens).
//!   State the script checks later belongs in components, not callins.
//! * **A function for each callin**: [`on!`]. A callin starts its function, and
//!   drops the one that runs (Recoil's `Signal` and `SetSignalMask`).
//! * **Several things at once** without more futures per unit: [`parallel!`]
//!   (all of them) and [`first!`] (the first; the others are dropped).
//! * **Random numbers** ([`Unit::random`], [`Unit::seed`]) follow from the unit,
//!   the tick and how many it has drawn in this poll: the same on every machine,
//!   with nothing to store.
//! * **Every way round a loop waits.** A poll that never returns would stop
//!   the tick for good, so a script that calls its [`Unit`] more than
//!   [`MOST_CALLS`] times in one poll traps, and the message names the unit
//!   and the script's line. A loop that does not touch the unit is caught by
//!   the host only (`ae_sim::watch`: the process ends).
//! * **No heap across an `await`.** While a poll runs, the module's
//!   allocator ([`crate::heap::Heap`], which this crate installs) hands out
//!   memory from its instance's bump arena, reset after every poll. Freeing
//!   a block from an earlier poll traps (`heap_survived_an_await`); with
//!   the `script-checks` feature, the arena is also poisoned on reset, so
//!   such a block reads as garbage. Outside polls it is the module's heap.
//!
//! Not yet: a global wake queue (every `Script` row is visited for its
//! wake); the aim callin's direction (needs a synced facing); queries of
//! other units; effects at joints.

use crate::abi::script as abi_script;
#[cfg(feature = "aim")]
use crate::aim::Weapons;
use crate::{Component, Entity, Run};
use core::cell::Cell;
use core::future::Future;
use core::ops::Range;
use core::pin::Pin;
use core::task::{Context, Poll, Waker};
use std::alloc::Layout;
use std::sync::atomic::{AtomicUsize, Ordering};

/// A unit's coroutine. Spawn a unit with `Script::default()` (and
/// `Callins::default()` if anything posts it callins); [`resume`] does the
/// rest.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Component)]
pub struct Script {
    /// [`state`] values.
    pub state: u32,
    /// Times polled.
    pub polls: u32,
    /// The tick it is next polled at (`u64::MAX`: only a callin wakes it).
    pub due: u64,
    /// `size_of` its future (bytes of its slot in use, past the header).
    pub size: u32,
    /// Polls on another instance than the poll before (a diagnostic: which
    /// instance runs a range is not sim state, so neither hashed, synced
    /// nor saved).
    #[field(unhashed, unsynced, unsaved)]
    pub moved: u32,
    /// The instance of the last poll ([`instance_tag`]).
    #[field(unhashed, unsynced, unsaved)]
    pub last: u32,
    /// The [`callin`] kinds it waits for (any of them wakes it).
    pub waits: u32,
    /// Its slot plus one, given by the host (`ae_abi::script`; 0: none yet;
    /// [`RELEASED`](abi_script::RELEASED): finished). It decides an address
    /// alone, and no result may depend on one, so it is not hashed. Copying
    /// a `Script` to another unit stops the sim: two would share a slot.
    #[field(unhashed, unsynced)]
    pub slot: u32,
    #[field(unhashed, unsynced)]
    pub reserved: u32,
}

const _: () = assert!(<Script as Component>::ID == crate::abi::engine::SCRIPT);

/// [`Script::state`] values.
pub mod state {
    /// Not started: its future is made at the next [`resume`](super::resume).
    pub const NEW: u32 = 0;
    pub const RUNNING: u32 = 1;
    /// Returned; its slot is empty.
    pub const DONE: u32 = 2;
}

/// Callins posted to a unit's script and not yet seen by [`resume`]
/// (which clears them; the resuming system declares `write(Callins)`).
/// Spawn a unit with `Callins::default()`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Component)]
pub struct Callins {
    /// [`callin`] bits.
    pub pending: u32,
    pub reserved: u32,
}

const _: () = assert!(<Callins as Component>::ID == crate::abi::engine::CALLINS);

impl Callins {
    /// Post `kinds` ([`callin`] bits).
    pub fn post(&mut self, kinds: u32) {
        self.pending |= kinds;
    }
}

/// Callin kinds: bits of [`Callins::pending`] and [`Script::waits`]. The
/// engine's (after Recoil's unit script callins) are posted by whatever
/// system does the thing; the bits from [`GAME`] up are the game's own.
pub mod callin {
    pub const STARTED_MOVING: u32 = 1 << 0;
    pub const STOPPED_MOVING: u32 = 1 << 1;
    /// A weapon is asked to aim.
    pub const AIM: u32 = 1 << 2;
    /// A weapon fired.
    pub const FIRED: u32 = 1 << 3;
    /// The unit was hit.
    pub const HIT: u32 = 1 << 4;
    /// The unit was killed.
    pub const KILLED: u32 = 1 << 5;
    /// A command replaced or cancelled an animation record a script waits
    /// for (`ae_sdk::anim`): the waits look again.
    pub const ANIM_FINISHED: u32 = 1 << 6;
    /// The first of the game's own kinds.
    pub const GAME: u32 = 1 << 16;
    pub const ALL: u32 = u32::MAX;
}

/// Bytes of a slot's header, before the future.
pub const HEADER_BYTES: u32 = 16;

/// What a slot holds: whose future, of which type, and how to drop it.
#[repr(C)]
struct Header {
    owner: u64,
    /// [`type_tag`] of the future (0: an empty slot).
    tag: u32,
    /// `drop_future::<Fut>` as a function table index.
    drop: u32,
}

/// Bytes of the [`script_slots!`] record.
pub const RECORD_LEN: usize = crate::abi::data_header_len(abi_script::DATA) + abi_script::DATA_BYTES;

/// The arena record: `slots` slots of `slot_bytes`.
pub const fn slots_record(slot_bytes: u32, slots: u32) -> [u8; RECORD_LEN] {
    assert!(
        slot_bytes > 0 && slot_bytes.is_multiple_of(abi_script::SLOT_ALIGN),
        "slot bytes must be a positive multiple of 16"
    );
    let mut b = [0u8; RECORD_LEN];
    let at = crate::abi::put_data_header(&mut b, abi_script::DATA);
    crate::abi::put_u32(&mut b, at, slot_bytes);
    crate::abi::put_u32(&mut b, at + 4, slots);
    let id = <Script as Component>::ID;
    crate::abi::put_u32(&mut b, at + 8, id as u32);
    crate::abi::put_u32(&mut b, at + 12, (id >> 32) as u32);
    crate::abi::put_u32(&mut b, at + 16, core::mem::offset_of!(Script, slot) as u32);
    b
}

/// `size_of` the future `script` returns (for [`script_slots!`]).
pub const fn future_bytes<F: Fn(Unit) -> Fut, Fut: Future<Output = ()>>(_script: &F) -> u32 {
    assert!(
        align_of::<Fut>() <= abi_script::SLOT_ALIGN as usize,
        "a script future aligned past 16"
    );
    size_of::<Fut>() as u32
}

/// A slot's bytes for futures of `sizes`: the header and the largest.
pub const fn slot_bytes(sizes: &[u32]) -> u32 {
    let (mut k, mut max) = (0, 0);
    while k < sizes.len() {
        if sizes[k] > max {
            max = sizes[k];
        }
        k += 1;
    }
    (HEADER_BYTES + max).next_multiple_of(abi_script::SLOT_ALIGN)
}

/// Declare the module's slot arena: `slots` slots (the most units with an
/// unfinished script at once: one more stops the sim), each large enough for the futures of the script functions listed
/// (every function the module passes to [`resume`]).
#[macro_export]
macro_rules! script_slots {
    // The death composite ([`resume_with_death`]): its slot holds one
    // `with_death` future per unit, or one of the other scripts'.
    ($slots:expr, with_death($life:expr, $death:expr) $(, $script:expr)* $(,)?) => {
        const _: () = {
            #[used]
            #[cfg_attr(target_family = "wasm", unsafe(link_section = "ae.schema"))]
            static RECORD: [u8; $crate::script::RECORD_LEN] = $crate::script::slots_record(
                $crate::script::slot_bytes(&[$crate::script::future_bytes(&(
                    |u: $crate::script::Unit| $crate::script::with_death(u, $life, $death, 0u32)
                )) $(, $crate::script::future_bytes(&$script))*]),
                $slots,
            );
        };
    };
    ($slots:expr, $($script:expr),+ $(,)?) => {
        const _: () = {
            #[used]
            #[cfg_attr(target_family = "wasm", unsafe(link_section = "ae.schema"))]
            static RECORD: [u8; $crate::script::RECORD_LEN] =
                $crate::script::slots_record($crate::script::slot_bytes(&[$($crate::script::future_bytes(&$script)),+]), $slots);
        };
    };
}

/// What the polled row is, for [`Unit`] and the engine's futures.
struct PollCx {
    run: *const Run,
    row: usize,
    tick: u64,
    entity: Entity,
    /// The resuming system writes `Callins`.
    callins: bool,
    /// Callins posted and not yet taken by a [`Unit::callin`] this poll.
    seen: Cell<u32>,
    /// The earliest wake a future asked for (`u64::MAX`: none).
    due: Cell<u64>,
    /// The callins futures wait for.
    waits: Cell<u32>,
    /// Calls the script made to its [`Unit`], up to [`MOST_CALLS`].
    calls: Cell<u32>,
    /// Random numbers it has drawn in this poll ([`Unit::seed`]).
    draws: Cell<u32>,
}

/// The most calls a script makes to its [`Unit`] in one poll (each access of
/// a component, `anim()`, each wait made). A script that makes more is in a
/// loop that never waits, and traps.
pub const MOST_CALLS: u32 = 100_000;

thread_local! {
    static CX: Cell<*const PollCx> = const { Cell::new(core::ptr::null()) };
    static TAG: u8 = const { 0 };
}

fn cx() -> &'static PollCx {
    let p = CX.with(|c| c.get());
    assert!(!p.is_null(), "a script's unit used outside its poll");
    unsafe { &*p }
}

/// [`cx`] for a call the script makes, which counts it.
#[inline]
#[track_caller]
fn called() -> &'static PollCx {
    let c = cx();
    let calls = c.calls.get() + 1;
    c.calls.set(calls);
    if calls > MOST_CALLS {
        never_waits(c);
    }
    c
}

/// Count a wait the script makes (it may be made outside a poll).
#[inline]
#[track_caller]
fn waits() {
    if polling() {
        called();
    }
}

/// The poll of a script that does not come to a wait: a trap (at the same
/// call on every machine) in place of a hang.
#[cold]
#[inline(never)]
#[track_caller]
fn never_waits(c: &PollCx) -> ! {
    panic!(
        "the script of entity {:#x} never waits: {MOST_CALLS} calls to its unit in tick {} without a stop. A loop has a \
         way round without an `.await`, or its awaits are over at once (a `u.until` that is already true, an `on!` \
         whose `_` does not wait)",
        c.entity.0, c.tick
    );
}

/// Whether a script is being polled: what a script's value does as it is
/// dropped may reach its [`Unit`] only then. (A script whose unit is gone is
/// dropped later, outside any poll.)
pub fn polling() -> bool {
    CX.with(|c| !c.get().is_null())
}

/// This instance's tag (the address of a thread-local: one per instance).
pub fn instance_tag() -> u32 {
    TAG.with(|t| t as *const u8 as usize as u32)
}

pub use crate::{ms_ticks, tick_hz};

/// The unit a script runs for: its components in the row being polled.
/// Copy it freely; it holds nothing.
#[derive(Clone, Copy, Debug, Default)]
pub struct Unit {
    _private: (),
}

impl Unit {
    #[track_caller]
    pub fn entity(&self) -> Entity {
        called().entity
    }

    #[track_caller]
    pub fn tick(&self) -> u64 {
        called().tick
    }

    /// The host's game parameter.
    #[track_caller]
    pub fn param(&self) -> u64 {
        unsafe { (*called().run).param() }
    }

    /// The host's second game parameter (0 when it sets none).
    #[track_caller]
    pub fn param2(&self) -> u64 {
        unsafe { (*called().run).param2() }
    }

    #[track_caller]
    fn at<T: Component>(&self, write: bool) -> *mut T {
        let c = called();
        unsafe { (*c.run).column_ptr::<T>(write).add(c.row) }
    }

    /// Its `T` (a term of the resuming system).
    #[track_caller]
    pub fn get<T: Component>(&self) -> T {
        unsafe { *self.at::<T>(false) }
    }

    /// Set its `T` (a `write` term of the resuming system).
    #[track_caller]
    pub fn set<T: Component>(&self, value: T) {
        unsafe { *self.at::<T>(true) = value }
    }

    /// Change its `T` in place (a `write` term). The borrow ends with the
    /// closure, so it cannot be held across an `await`.
    #[track_caller]
    pub fn update<T: Component, R>(&self, f: impl FnOnce(&mut T) -> R) -> R {
        f(unsafe { &mut *self.at::<T>(true) })
    }

    /// `T` of another entity, copied out (nothing borrowed across an
    /// `await`). The resuming system declares `get(T)`.
    #[track_caller]
    pub fn get_of<T: Component>(&self, entity: Entity) -> Option<T> {
        called();
        let mut out = core::mem::MaybeUninit::<T>::uninit();
        let n = unsafe {
            crate::host::ae_get(
                entity.0,
                T::ID,
                out.as_mut_ptr() as usize as u32,
                core::mem::size_of::<T>() as u32,
            )
        };
        (n != 0).then(|| unsafe { out.assume_init() })
    }

    /// Wait `ms` milliseconds, rounded up to whole frames at the game's
    /// frame rate ([`ms_ticks`]), and at least one frame: `sleep(0)` waits
    /// for the next frame. The only sleep: game code counts time in
    /// milliseconds, never in frames (the game picks its frame rate).
    #[track_caller]
    pub fn sleep(&self, ms: u32) -> Sleep {
        waits();
        Sleep {
            ticks: ms_ticks(ms).max(1),
            until: 0,
        }
    }

    /// Wait until `done()` (checked now, then once a tick).
    #[track_caller]
    pub fn until<F: FnMut() -> bool>(&self, done: F) -> Until<F> {
        waits();
        Until { done }
    }

    /// Wait for a callin of `kinds` ([`callin`] bits); its output is the
    /// kinds that came (one poll's), which it takes, so the next wait does
    /// not see them again. Needs `write(Callins)` in the resuming system.
    #[track_caller]
    pub fn callin(&self, kinds: u32) -> CallinWait {
        waits();
        CallinWait { kinds }
    }

    /// A random number, another one at every call: for `effect`'s seeds and
    /// the like. ([`Unit::random`] gives one in a range.)
    #[track_caller]
    pub fn seed(&self) -> u32 {
        let c = called();
        let n = c.draws.get();
        c.draws.set(n + 1);
        draw(c.entity, c.tick, n)
    }

    /// A random number of `range` (its end is not in it), another one at
    /// every call: `u.sleep(u.random(3_000..8_000)).await`.
    #[track_caller]
    pub fn random(&self, range: Range<u32>) -> u32 {
        in_range(self.seed(), range)
    }
}

/// The `n`th random number of `unit`'s poll in `tick`: a hash of the three (a
/// unit is polled at most once a tick, so no two draws share them).
fn draw(unit: Entity, tick: u64, n: u32) -> u32 {
    // splitmix64's finaliser.
    let mix = |mut h: u64| {
        h ^= h >> 30;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^ (h >> 31)
    };
    // (The odd constant keeps it apart from `fx::seed`'s.)
    (mix(mix(mix(unit.0 ^ 0x9e37_79b9_7f4a_7c15) ^ tick) ^ n as u64) >> 32) as u32
}

/// `share` of the 32 bits' whole, as a number of `range`.
#[track_caller]
fn in_range(share: u32, range: Range<u32>) -> u32 {
    assert!(range.start < range.end, "no number is in {range:?}");
    range.start + ((share as u64 * (range.end - range.start) as u64) >> 32) as u32
}

/// What a weapon was asked to do ([`Unit::aim_request`]).
#[cfg(feature = "aim")]
#[derive(Debug)]
pub struct AimRequest {
    /// Where the weapon should point: a direction in the world (unit length).
    pub to: [f32; 3],
    weapon: usize,
    /// Which of the weapon's requests it is (`Weapons::asked`).
    id: u32,
}

#[cfg(feature = "aim")]
impl Unit {
    /// What weapon `w` was last asked to do. For the function of `callin::AIM`,
    /// which turns the bones until the weapon points along `to` and then
    /// answers with [`Unit::aimed`]:
    ///
    /// ```ignore
    /// async fn on_aim(u: Unit) {
    ///     let request = u.aim_request(0);
    ///     while !points_along(u, request.to) {
    ///         // Turn the bones, and wait until they are there.
    ///     }
    ///     u.aimed(request); // it may fire
    /// }
    /// ```
    ///
    /// A weapon is asked over and over, and each request starts the function
    /// again (in an [`on!`]): it should answer at once where the weapon points
    /// along `to` already.
    #[must_use = "a request that is not answered (`Unit::aimed`) keeps the weapon from firing"]
    pub fn aim_request(&self, w: usize) -> AimRequest {
        let weapons = self.get::<Weapons>();
        AimRequest {
            to: weapons.dir(w),
            weapon: w,
            id: weapons.asked[w],
        }
    }

    /// The weapon points where `request` asked: it may fire, unless a newer
    /// request has come meanwhile. Needs `write(Weapons)` in the resuming
    /// system.
    pub fn aimed(&self, request: AimRequest) {
        self.update(|w: &mut Weapons| w.set_aimed(request.weapon, request.id));
    }

    /// A world direction in its frame, by its `Orientation` (a term of the
    /// resuming system): an [`AimRequest`]'s `to`, as `anim::dir_in` takes
    /// it.
    pub fn to_unit(&self, dir: [f32; 3]) -> [f32; 3] {
        self.get::<crate::aim::Orientation>().to_unit(dir)
    }
}

#[cfg(feature = "anim")]
impl Unit {
    /// Its animation commands, issued at this tick (the resuming system
    /// declares `emits(AnimCmd)`).
    #[track_caller]
    pub fn anim(&self) -> crate::anim::Animator {
        crate::anim::Animator::new(self.entity(), self.tick())
    }

    /// Wait for `bone`'s rotation (a turn, or a spin-down after
    /// `stop_spin`) to finish: `true` when it did, `false` when a command
    /// replaced or cancelled it first, or for a spin (it has no end) or a
    /// bone that is not custom. It sleeps until the known end frame (a
    /// command replacing it wakes it early through
    /// `callin::ANIM_FINISHED`). The resuming system declares `get(BoneId,
    /// BoneAnim)`, `emits(AnimCmd)` and `write(Callins)`.
    #[track_caller]
    pub fn turned(&self, bone: u16) -> AnimWait {
        waits();
        AnimWait::new(crate::anim::channel::ROTATION, bone)
    }

    /// Wait for `bone`'s move to arrive (as [`Unit::turned`]).
    #[track_caller]
    pub fn moved(&self, bone: u16) -> AnimWait {
        waits();
        AnimWait::new(crate::anim::channel::TRANSLATION, bone)
    }

    /// Wait for `bone`'s scale to arrive (as [`Unit::turned`]).
    #[track_caller]
    pub fn scaled(&self, bone: u16) -> AnimWait {
        waits();
        AnimWait::new(crate::anim::channel::SCALE, bone)
    }

    /// Wait for `layer`'s clip, played `once`, to reach its end: `true`
    /// then, `false` when the layer was played over or stopped first, or
    /// at once for a looping, ping-pong or held clip. The resuming system
    /// reads `Layers`.
    #[track_caller]
    pub fn ended(&self, layer: usize) -> AnimWait {
        waits();
        AnimWait::new(crate::anim::channel::LAYER, layer as u16)
    }
}

/// [`Unit::turned`], [`Unit::moved`], [`Unit::scaled`], [`Unit::ended`].
#[cfg(feature = "anim")]
#[must_use = "a wait does nothing unless awaited"]
pub struct AnimWait {
    channel: u8,
    /// The bone, or the layer.
    slot: u16,
    /// Its `WAIT` command is out.
    registered: bool,
}

#[cfg(feature = "anim")]
impl AnimWait {
    fn new(channel: u8, slot: u16) -> Self {
        Self {
            channel,
            slot,
            registered: false,
        }
    }
}

#[cfg(feature = "anim")]
impl Future for AnimWait {
    type Output = bool;

    fn poll(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<bool> {
        use crate::anim::{Bones, Layers, channel, clip_duration, frame_seconds, mode, wait_flags};
        let c = cx();
        let anim = crate::anim::Animator::new(c.entity, c.tick);
        let wake = |due: u64| {
            c.due.set(c.due.get().min(due));
            if c.callins {
                c.waits.set(c.waits.get() | callin::ANIM_FINISHED);
            }
        };
        if !self.registered {
            // Its command applies this tick: look from the next.
            anim.wait(self.channel, self.slot);
            self.registered = true;
            wake(c.tick + 1);
            return Poll::Pending;
        }
        let fs = frame_seconds();
        let (flags, end, endless, idle) = if self.channel == channel::LAYER {
            let layers = Unit::default().get::<Layers>();
            let Some(l) = layers.layer.get(self.slot as usize).copied() else {
                return Poll::Ready(false);
            };
            let end = l.end_frame(clip_duration(layers.model, l.clip), fs);
            let endless = l.clip == 0 || l.mode != mode::ONCE || l.speed == 0.0;
            (l.flags, end, endless, false)
        } else {
            let bones = Bones::of(c.entity);
            let Some(i) = bones.find(self.slot) else {
                return Poll::Ready(false);
            };
            let a = &bones.anim[i];
            if a.is_released() {
                return Poll::Ready(false);
            }
            let s = a.channel(self.channel);
            (s.flags, s.end_frame(fs), s.is_endless(), !s.is_active())
        };
        let done = |result: bool| {
            anim.clear(self.channel, self.slot);
            Poll::Ready(result)
        };
        if flags & wait_flags::SUPERSEDED != 0 || endless {
            return done(false);
        }
        if idle || c.tick >= end {
            return done(true);
        }
        wake(end);
        Poll::Pending
    }
}

/// [`Unit::sleep`].
#[must_use = "a sleep does nothing unless awaited"]
pub struct Sleep {
    ticks: u64,
    /// Set at the first poll (0: not polled).
    until: u64,
}

impl Future for Sleep {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<()> {
        let c = cx();
        if self.until == 0 {
            self.until = c.tick + self.ticks;
        }
        if c.tick >= self.until {
            return Poll::Ready(());
        }
        c.due.set(c.due.get().min(self.until));
        Poll::Pending
    }
}

/// [`Unit::until`].
#[must_use = "a wait does nothing unless awaited"]
pub struct Until<F> {
    done: F,
}

impl<F: FnMut() -> bool> Future for Until<F> {
    type Output = ();

    fn poll(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<()> {
        // `F` is never pinned (the closure is only called).
        let this = unsafe { self.get_unchecked_mut() };
        if (this.done)() {
            return Poll::Ready(());
        }
        let c = cx();
        c.due.set(c.due.get().min(c.tick + 1));
        Poll::Pending
    }
}

/// [`Unit::callin`].
#[must_use = "a wait does nothing unless awaited"]
pub struct CallinWait {
    kinds: u32,
}

impl Future for CallinWait {
    type Output = u32;

    fn poll(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<u32> {
        let c = cx();
        assert!(
            c.callins,
            "a script waits for a callin, and the resuming system does not write Callins"
        );
        let got = c.seen.get() & self.kinds;
        if got != 0 {
            c.seen.set(c.seen.get() & !got);
            return Poll::Ready(got);
        }
        c.waits.set(c.waits.get() | self.kinds);
        Poll::Pending
    }
}

/// Take the callins of `kinds` that came (0: none): what [`on!`] looks at
/// between two functions.
#[doc(hidden)]
#[track_caller]
pub fn take_callins(kinds: u32) -> u32 {
    let c = called();
    assert!(
        c.callins,
        "a script waits for a callin, and the resuming system does not write Callins"
    );
    let got = c.seen.get() & kinds;
    c.seen.set(c.seen.get() & !got);
    got
}

/// One function of an [`on!`] as it runs: 0 when it is over, or the arm that
/// `pick` gives for a callin of `kinds`, which ends it.
#[doc(hidden)]
#[must_use = "a wait does nothing unless awaited"]
pub struct Handling<'a, F, P> {
    pub kinds: u32,
    pub run: F,
    pub pick: &'a P,
}

impl<F: Future<Output = ()>, P: Fn(u32) -> u32> Future for Handling<'_, F, P> {
    type Output = u32;

    fn poll(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<u32> {
        // SAFETY: `run` is pinned with `self`: polled in place, never moved.
        let this = unsafe { self.get_unchecked_mut() };
        // First, so that a callin it waits for itself is its own.
        if unsafe { Pin::new_unchecked(&mut this.run) }.poll(context).is_ready() {
            return Poll::Ready(0);
        }
        let got = take_callins(this.kinds);
        if got != 0 {
            let arm = (this.pick)(got);
            if arm != 0 {
                return Poll::Ready(arm);
            }
        }
        let c = cx();
        c.waits.set(c.waits.get() | this.kinds);
        Poll::Pending
    }
}

/// A function for each callin: `on! { .. }.await` waits for callins and runs
/// the `async` function of the one that came. It never ends.
///
/// ```ignore
/// on! {
///     LOST => on_lost(u),
///     callin::AIM => on_aim(u),
///     callin::HIT if !aims(u) => on_hit(u),
///     _ => look_around(u),
/// }
/// .await;
/// ```
///
/// * **One runs at a time.** A callin drops the function that runs, where it
///   waits, and starts its own, from the top (the same one again, too). What
///   should run side by side goes into an `on!` each, in a [`parallel!`].
/// * **`if`**: while it does not hold, the callin is ignored, and what runs goes
///   on.
/// * **`_`** (last, may be left out) runs whenever none of the others does, over
///   and over. Any callin of the list drops it.
/// * **Several in one tick**: the first of the list whose `if` holds is dealt
///   with, the others are lost.
/// * **A function that waits for a callin itself** ([`Unit::callin`]) gets it,
///   and is not dropped by it.
///
/// `A | B => ..` is one function for two callins. The memory it takes is that of
/// the largest function. Needs `write(Callins)` in the resuming system.
#[macro_export]
macro_rules! on {
    ($($($($kind:ident)::+)|+ $(if $guard:expr)? => $run:expr),+ $(, _ => $idle:expr)? $(,)?) => {
        async {
            let kinds: u32 = $(($($($kind)::+)|+))|+;
            // The arm (from 1) for the callins `got`, 0 for none.
            let pick = |got: u32| -> u32 {
                let mut arm = 0u32;
                $(
                    arm += 1;
                    if got & ($($($kind)::+)|+) != 0 $(&& $guard)? {
                        return arm;
                    }
                )+
                let _ = arm;
                0
            };
            let mut next = 0u32;
            loop {
                if next == 0 {
                    next = pick($crate::script::take_callins(kinds));
                }
                let mut arm = 0u32;
                $(
                    arm += 1;
                    if next == arm {
                        next = $crate::script::Handling { kinds, run: $run, pick: &pick }.await;
                        continue;
                    }
                )+
                let _ = arm;
                next = $crate::script::Handling { kinds, run: $crate::on!(@idle $($idle)?), pick: &pick }.await;
            }
        }
    };
    (@idle) => { ::core::future::pending::<()>() };
    (@idle $idle:expr) => { $idle };
}
pub use crate::on;

/// A future run inside [`parallel`]: running, then its output.
enum Branch<F: Future> {
    Running(F),
    Done(F::Output),
    Taken,
}

impl<F: Future> Branch<F> {
    /// Poll it if it runs; true once it is done.
    ///
    /// # Safety
    /// `self` is pinned (the future inside is never moved while running).
    unsafe fn poll(&mut self, cx: &mut Context<'_>) -> bool {
        match self {
            Branch::Running(f) => match unsafe { Pin::new_unchecked(f) }.poll(cx) {
                Poll::Ready(out) => {
                    // Drops the finished future in place.
                    *self = Branch::Done(out);
                    true
                }
                Poll::Pending => false,
            },
            Branch::Done(_) => true,
            Branch::Taken => unreachable!("a finished branch polled"),
        }
    }

    fn take(&mut self) -> F::Output {
        match core::mem::replace(self, Branch::Taken) {
            Branch::Done(out) => out,
            _ => unreachable!("a branch taken before it was done"),
        }
    }
}

/// Run `a` and `b` together; done when both are. For any number of them,
/// [`parallel!`].
pub fn parallel<A: Future, B: Future>(a: A, b: B) -> Parallel<A, B> {
    Parallel {
        a: Branch::Running(a),
        b: Branch::Running(b),
    }
}

/// [`parallel()`].
#[must_use = "a parallel does nothing unless awaited"]
pub struct Parallel<A: Future, B: Future> {
    a: Branch<A>,
    b: Branch<B>,
}

impl<A: Future, B: Future> Future for Parallel<A, B> {
    type Output = (A::Output, B::Output);

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = unsafe { self.get_unchecked_mut() };
        let (a, b) = unsafe { (this.a.poll(cx), this.b.poll(cx)) };
        if a && b {
            Poll::Ready((this.a.take(), this.b.take()))
        } else {
            Poll::Pending
        }
    }
}

/// Run any number of futures together; done when all are:
/// `parallel!(fights(u), smokes(u), looks(u)).await`. Every poll runs them in
/// the order given. It is [`parallel`](fn@crate::script::parallel) in itself, so the
/// results come nested: `(a, (b, c))`.
#[macro_export]
macro_rules! parallel {
    ($a:expr $(,)?) => { $a };
    ($a:expr, $($rest:expr),+ $(,)?) => {
        $crate::script::parallel($a, $crate::parallel!($($rest),+))
    };
}
pub use crate::parallel;

/// Run any number of futures together (up to eight) until one is done; the
/// others are dropped where they wait. The result has a place for each, in
/// the order given: `Some` of what the finished one returned, `None` for the
/// rest.
///
/// ```ignore
/// let (hit, _) = first!(u.callin(callin::HIT), look_around(u)).await;
/// if hit.is_some() { flinch(u).await }
/// ```
///
/// Every poll runs them in that order, and ends with the first that is done.
#[macro_export]
macro_rules! first {
    ($($f:expr),+ $(,)?) => { $crate::script::First(($($f,)+)) };
}
pub use crate::first;

/// [`first!`]: a tuple of futures.
#[must_use = "a first does nothing unless awaited"]
pub struct First<T>(#[doc(hidden)] pub T);

macro_rules! first_of {
    ($($F:ident $k:tt),+) => {
        impl<$($F: Future),+> Future for First<($($F,)+)> {
            type Output = ($(Option<$F::Output>,)+);

            fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
                // SAFETY: the futures are pinned with the tuple: they are
                // polled in place and never moved out.
                let all = unsafe { &mut self.get_unchecked_mut().0 };
                let mut out = ($(None::<$F::Output>,)+);
                $(
                    if let Poll::Ready(v) = unsafe { Pin::new_unchecked(&mut all.$k) }.poll(cx) {
                        out.$k = Some(v);
                        return Poll::Ready(out);
                    }
                )+
                Poll::Pending
            }
        }
    };
}
first_of!(A 0);
first_of!(A 0, B 1);
first_of!(A 0, B 1, C 2);
first_of!(A 0, B 1, C 2, D 3);
first_of!(A 0, B 1, C 2, D 3, E 4);
first_of!(A 0, B 1, C 2, D 3, E 4, F 5);
first_of!(A 0, B 1, C 2, D 3, E 4, F 5, G 6);
first_of!(A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7);

struct Slots {
    base: usize,
    slot_bytes: usize,
    slots: u32,
}

fn slots() -> Slots {
    let look = |name| unsafe { crate::host::ae_lookup(abi_script::SCOPE, name) };
    let (base, slot_bytes, slots) = (
        look(abi_script::BASE),
        look(abi_script::SLOT_BYTES),
        look(abi_script::SLOTS),
    );
    assert!(
        base != crate::abi::lookup::MISSING,
        "the module declares no script slots (script_slots!)"
    );
    Slots {
        base: base as usize,
        slot_bytes: slot_bytes as usize,
        slots,
    }
}

/// A tag for the future type `Fut` (never 0): its name, size and alignment.
fn type_tag<Fut>() -> u32 {
    let mut h: u32 = 0x811C_9DC5;
    let size = (size_of::<Fut>() as u32).to_le_bytes();
    let align = (align_of::<Fut>() as u32).to_le_bytes();
    for &b in core::any::type_name::<Fut>()
        .as_bytes()
        .iter()
        .chain(&size)
        .chain(&align)
    {
        h = (h ^ b as u32).wrapping_mul(0x0100_0193);
    }
    h | 1
}

/// Drop the future at `p` (a slot's, past the header).
unsafe fn drop_future<Fut>(p: *mut u8) {
    unsafe { core::ptr::drop_in_place(p.cast::<Fut>()) }
}

fn drop_index<Fut>() -> u32 {
    drop_future::<Fut> as unsafe fn(*mut u8) as usize as u32
}

/// Drop whatever future the slot at `slot` holds, by its header, and empty it.
unsafe fn clear_slot(slot: usize, slot_bytes: usize) {
    let header = unsafe { &*(slot as *const Header) };
    if header.tag != 0 {
        #[cfg(target_family = "wasm")]
        unsafe {
            let drop: unsafe fn(*mut u8) = core::mem::transmute(header.drop as usize);
            drop((slot + HEADER_BYTES as usize) as *mut u8);
        }
        #[cfg(not(target_family = "wasm"))]
        unreachable!("script slots exist only inside the engine");
    }
    unsafe { core::ptr::write_bytes(slot as *mut u8, 0, slot_bytes) };
}

/// Run the scripts of this range's units: make the futures of new ones
/// (`script(unit)`), and poll each one whose wake tick has come or that has
/// a callin it waits for. Call it from a system with `write(Script)`,
/// `write(Callins)` if anything posts callins, and the terms the script
/// uses; `script` is one of the functions given to [`script_slots!`].
pub fn resume<Fut: Future<Output = ()> + 'static>(run: &Run, script: impl Fn(Unit) -> Fut) {
    let arena = slots();
    assert!(
        HEADER_BYTES as usize + size_of::<Fut>() <= arena.slot_bytes
            && align_of::<Fut>() <= abi_script::SLOT_ALIGN as usize,
        "the script future does not fit a slot (is its function in script_slots!?)"
    );
    let (tag, drop) = (type_tag::<Fut>(), drop_index::<Fut>());
    let rows: *mut Script = run.column_ptr::<Script>(true);
    let posts: Option<*mut Callins> = run.has::<Callins>().then(|| run.column_ptr::<Callins>(true));
    let (ids, tick) = (run.entities(), run.tick());
    let waker = Waker::noop();
    for i in run.rows() {
        let row = unsafe { rows.add(i) };
        let mut s = unsafe { row.read() };
        // Callins are seen by this visit, whether they wake the script or not.
        let pending = match posts {
            Some(p) => unsafe { core::mem::take(&mut (*p.add(i)).pending) },
            None => 0,
        };
        if s.state == state::DONE {
            continue;
        }
        assert!(
            s.slot != abi_script::UNASSIGNED && s.slot <= arena.slots,
            "a script without a slot (a finished one starts again with `Script::default()`)"
        );
        let slot = arena.base + (s.slot - 1) as usize * arena.slot_bytes;
        let header = slot as *mut Header;
        let fut = (slot + HEADER_BYTES as usize) as *mut Fut;
        if s.state == state::NEW {
            // A unit despawned mid-script left its future here, or this one
            // restarts its script.
            unsafe { clear_slot(slot, arena.slot_bytes) };
            unsafe {
                fut.write(script(Unit::default()));
                header.write(Header {
                    owner: ids[i].0,
                    tag,
                    drop,
                });
            }
            s = Script {
                state: state::RUNNING,
                due: tick,
                size: size_of::<Fut>() as u32,
                waits: 0,
                ..s
            };
        } else {
            let h = unsafe { &*header };
            assert!(
                h.owner == ids[i].0 && h.tag == tag,
                "a unit resumed with another script than its slot holds"
            );
        }
        if s.due > tick && pending & s.waits == 0 {
            continue;
        }
        let poll_cx = PollCx {
            run,
            row: i,
            tick,
            entity: ids[i],
            callins: posts.is_some(),
            seen: Cell::new(pending),
            due: Cell::new(u64::MAX),
            waits: Cell::new(0),
            calls: Cell::new(0),
            draws: Cell::new(0),
        };
        CX.with(|c| c.set(&poll_cx));
        bump_enter();
        let done = unsafe { Pin::new_unchecked(&mut *fut) }
            .poll(&mut Context::from_waker(waker))
            .is_ready();
        bump_leave();
        CX.with(|c| c.set(core::ptr::null()));
        // The script may have written its own row; this one is the resumer's.
        let me = instance_tag();
        s.polls += 1;
        s.moved += (s.polls > 1 && s.last != me) as u32;
        s.last = me;
        if done {
            unsafe { clear_slot(slot, arena.slot_bytes) };
            s = Script {
                state: state::DONE,
                due: u64::MAX,
                waits: 0,
                slot: abi_script::RELEASED,
                ..s
            };
        } else {
            let (due, waits) = (poll_cx.due.get(), poll_cx.waits.get());
            assert!(
                due != u64::MAX || waits != 0,
                "a script waits for something that is not the engine's"
            );
            assert!(due > tick, "a script asked to wake in the past");
            s.due = due;
            s.waits = waits;
        }
        unsafe { row.write(s) };
    }
}

/// [`resume`] for a death sequence ([`with_death`]): one composite future a
/// unit. `script_slots!` takes `with_death(life, death)` for its slot.
#[cfg(feature = "life")]
pub fn resume_with_death<LF, DF, L, D>(run: &Run, life: LF, death: DF, cap_ms: u32)
where
    LF: Fn(Unit) -> L + Copy + 'static,
    DF: Fn(Unit) -> D + Copy + 'static,
    L: Future<Output = ()> + 'static,
    D: Future<Output = crate::life::Fate> + 'static,
{
    resume(run, move |u| with_death(u, life, death, cap_ms));
}

/// One unit's death: wait for `KILLED` (its `life` ending on its own still
/// waits for the kill), then run `death(u)`, cut by `cap_ms` (the cap
/// running out means [`Fate::Remove`]); a [`Fate::Remove`] despawns the
/// unit. The `KILLED` arm comes first, so a `life` that waits for
/// `callin::ALL` does not take it.
#[cfg(feature = "life")]
pub async fn with_death<LF, DF, L, D>(u: Unit, life: LF, death: DF, cap_ms: u32)
where
    LF: Fn(Unit) -> L,
    DF: Fn(Unit) -> D,
    L: Future<Output = ()>,
    D: Future<Output = crate::life::Fate>,
{
    let (killed, _) = first!(u.callin(callin::KILLED), life(u)).await;
    if killed.is_none() {
        // Life ended on its own: wait for a kill all the same.
        u.callin(callin::KILLED).await;
    }
    let (fate, _) = first!(death(u), u.sleep(cap_ms)).await;
    // (None: the cap ran out.)
    let fate = fate.unwrap_or(crate::life::Fate::Remove);
    if fate == crate::life::Fate::Remove {
        crate::despawn(u.entity());
    }
}

// ---- The poll-scoped heap -------------------------------------------------

/// Bytes of each instance's bump arena (one poll's allocations), and its
/// alignment: a block's arena is found by masking its address.
const BUMP_BYTES: usize = 1 << 20;
const MAX_ARENAS: usize = 64;
#[cfg(feature = "script-checks")]
const POISON: u8 = 0xA5;

#[derive(Clone, Copy)]
struct Bump {
    base: usize,
    top: usize,
    /// Polls this instance has run; a block's header holds its poll's.
    epoch: u32,
    on: bool,
}

thread_local! {
    static BUMP: Cell<Bump> = const { Cell::new(Bump { base: 0, top: 0, epoch: 0, on: false }) };
}

/// Every instance's arena (allocator bookkeeping, not sim state).
static ARENAS: [AtomicUsize; MAX_ARENAS] = [const { AtomicUsize::new(0) }; MAX_ARENAS];
static ARENA_COUNT: AtomicUsize = AtomicUsize::new(0);

fn arena_of(p: usize) -> Option<usize> {
    let base = p & !(BUMP_BYTES - 1);
    let n = ARENA_COUNT.load(Ordering::Acquire).min(MAX_ARENAS);
    ARENAS[..n]
        .iter()
        .any(|a| a.load(Ordering::Relaxed) == base)
        .then_some(base)
}

fn bump_enter() {
    BUMP.with(|b| {
        let mut v = b.get();
        if v.base == 0 {
            let p = unsafe { crate::heap::alloc(Layout::from_size_align(BUMP_BYTES, BUMP_BYTES).unwrap()) };
            assert!(!p.is_null(), "no memory for a script arena");
            let k = ARENA_COUNT.fetch_add(1, Ordering::AcqRel);
            assert!(k < MAX_ARENAS, "too many script arenas");
            ARENAS[k].store(p as usize, Ordering::Release);
            v.base = p as usize;
        }
        v.top = v.base;
        v.on = true;
        b.set(v);
    });
}

fn bump_leave() {
    BUMP.with(|b| {
        let mut v = b.get();
        #[cfg(feature = "script-checks")]
        unsafe {
            core::ptr::write_bytes(v.base as *mut u8, POISON, v.top - v.base)
        };
        v.top = v.base;
        v.epoch = v.epoch.wrapping_add(1);
        v.on = false;
        b.set(v);
    });
}

/// Run `f` with the poll's arena off: what it allocates comes from the
/// heap and may outlive the poll (a cache kept across calls). It must not
/// free or grow a block of the arena.
#[cfg(feature = "anim")]
pub(crate) fn off_arena<R>(f: impl FnOnce() -> R) -> R {
    let saved = BUMP.with(|b| b.get());
    if !saved.on {
        return f();
    }
    BUMP.with(|b| b.set(Bump { on: false, ..saved }));
    let r = f();
    BUMP.with(|b| b.set(saved));
    r
}

/// A block from an earlier poll was freed or grown: something allocated in
/// a script was kept across an `await`.
#[inline(never)]
#[cold]
fn heap_survived_an_await() -> ! {
    // Distinct bodies, so the linker does not fold the two (the trap's
    // backtrace names the check).
    die(1)
}

#[inline(never)]
#[cold]
fn script_arena_full() -> ! {
    die(2)
}

fn die(why: u32) -> ! {
    // No panics inside the allocator (they allocate).
    core::hint::black_box(why);
    #[cfg(target_family = "wasm")]
    core::arch::wasm32::unreachable();
    #[cfg(not(target_family = "wasm"))]
    std::process::abort();
}

/// The block at `p` (in arena `arena`) is from this instance's current poll.
fn check_live(p: usize, arena: usize) {
    let v = BUMP.with(|b| b.get());
    let epoch = unsafe { ((p - 8) as *const u32).read() };
    if !v.on || arena != v.base || epoch != v.epoch {
        heap_survived_an_await();
    }
}

/// A block of the running poll's bump arena (for [`crate::heap::Heap`]),
/// or `None` outside a poll.
#[inline]
pub(crate) fn bump_alloc(layout: Layout) -> Option<*mut u8> {
    let mut v = BUMP.with(|b| b.get());
    if !v.on {
        return None;
    }
    // An 8-byte header (the poll's epoch) before every block.
    let start = (v.top + 8).next_multiple_of(layout.align().max(8));
    if start + layout.size() > v.base + BUMP_BYTES {
        script_arena_full();
    }
    unsafe { ((start - 8) as *mut u32).write(v.epoch) };
    v.top = start + layout.size();
    BUMP.with(|b| b.set(v));
    Some(start as *mut u8)
}

/// Whether `ptr` is in a bump arena (so freeing it is a no-op); traps when
/// it is from an earlier poll.
#[inline]
pub(crate) fn bump_owns(ptr: *mut u8) -> bool {
    match arena_of(ptr as usize) {
        Some(arena) => {
            check_live(ptr as usize, arena);
            true
        }
        None => false,
    }
}

#[cfg(feature = "snapshot-test")]
#[doc(hidden)]
pub fn snapshot_test_arena(expected: usize) -> usize {
    bump_enter();
    let base = BUMP.with(|b| b.get().base);
    bump_leave();
    assert_eq!(ARENA_COUNT.load(Ordering::Acquire), expected);
    assert_eq!(arena_of(base), Some(base));
    assert_eq!(MAX_ARENAS, 64);
    base
}

#[cfg(test)]
mod tests {
    use super::{draw, in_range};
    use crate::Entity;
    use core::cell::RefCell;
    use core::future::{Future, poll_fn};
    use core::pin::pin;
    use core::task::{Context, Poll, Waker};

    /// `parallel!` polls in the order given, leaves the finished ones alone and
    /// is done with the last of them.
    #[test]
    fn parallel_runs_all_in_order() {
        let log = RefCell::new(Vec::new());
        let after = |name: char, polls: u32| {
            let (log, mut left) = (&log, polls);
            poll_fn(move |_| {
                log.borrow_mut().push(name);
                left -= 1;
                if left == 0 { Poll::Ready(name) } else { Poll::Pending }
            })
        };
        let mut all = pin!(parallel!(after('a', 2), after('b', 1), after('c', 3),));
        let mut cx = Context::from_waker(Waker::noop());
        assert_eq!(all.as_mut().poll(&mut cx), Poll::Pending);
        assert_eq!(all.as_mut().poll(&mut cx), Poll::Pending);
        assert_eq!(all.as_mut().poll(&mut cx), Poll::Ready(('a', ('b', 'c'))));
        assert_eq!(log.borrow().iter().collect::<String>(), "abcacc");
    }

    /// `first!` polls in the order given and ends with the first that is
    /// done, whose place in the result says which it was.
    #[test]
    fn first_ends_with_the_first_done() {
        let log = RefCell::new(Vec::new());
        let after = |name: char, polls: u32| {
            let (log, mut left) = (&log, polls);
            poll_fn(move |_| {
                log.borrow_mut().push(name);
                left -= 1;
                if left == 0 { Poll::Ready(name) } else { Poll::Pending }
            })
        };
        let number = async { 7 };
        let mut cx = Context::from_waker(Waker::noop());
        let mut some = pin!(first!(after('a', 3), after('b', 2), after('c', 2),));
        assert_eq!(some.as_mut().poll(&mut cx), Poll::Pending);
        // `b` and `c` would both be done: the earlier one is.
        assert_eq!(some.as_mut().poll(&mut cx), Poll::Ready((None, Some('b'), None)));
        assert_eq!(log.borrow().iter().collect::<String>(), "abcab");
        // The outputs may be of different types.
        let mut two = pin!(first!(after('d', 9), number));
        assert_eq!(two.as_mut().poll(&mut cx), Poll::Ready((None, Some(7))));
    }

    /// Draws differ by the unit, the tick and their number, stay in their
    /// range, and reach all of it.
    #[test]
    fn draws_differ_and_fill_their_range() {
        let mut all = std::collections::BTreeSet::new();
        let mut seen = [0u32; 5];
        for unit in 1..21 {
            for tick in 0..20 {
                for n in 0..10 {
                    let d = draw(Entity(unit), tick, n);
                    all.insert(d);
                    seen[in_range(d, 10..15) as usize - 10] += 1;
                }
            }
        }
        assert!(all.len() > 3_990, "{} of 4000 differ", all.len());
        assert!(seen.iter().all(|&k| (700..900).contains(&k)), "{seen:?}");
        assert_eq!((in_range(0, 3..9), in_range(u32::MAX, 3..9)), (3, 8));
    }
}
