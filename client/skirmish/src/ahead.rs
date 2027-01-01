//! A tick's work on the units, done before the render thread takes the
//! tick: the rows read from the render world, the feed made of them
//! (`feed.rs`), the HUD's view of them and the movers' hum.
//!
//! The engine runs [`work`] on a thread and an instance of the module of
//! their own (`ae_render_sdk::scene_ahead!`), over the frame the render
//! thread gets next. What it makes waits in [`SHARED`], in the place of the
//! frame's store, which the two never have at once. Without the worker (a
//! capture, a test, the effect editor), and when what it made does not
//! follow what the GPU holds, the render thread makes the same
//! itself: [`take`] is the one way to a tick.
//!
//! **What follows what.** The feed's `at`/`cells` are the pose table's
//! changes since the feed made before it ([`Feed::made`], [`Feed::after`]).
//! The engine drops none of the worker's frames, so each follows the last,
//! but for a table made again or a redeclaration while one is being made.

use crate::feed::{self, BoneRow, Feed, Poser, Row, Shape};
use crate::{View, sound, stage};
use ae_render_sdk::world::{self, STORES};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard};

/// What a tick's work makes.
#[derive(Default)]
pub struct Made {
    pub feed: Feed,
    pub view: View,
    pub movers: Vec<sound::Mover>,
    /// Whether the light offsets are a refraction frame's ([`Feed::rows`]).
    pub refract: bool,
}

/// What it keeps from tick to tick, whichever thread does it.
struct Maker {
    poser: Poser,
    shape: Shape,
    water: Option<f32>,
    /// Feeds made so far.
    made: u64,
    /// Redeclarations so far.
    declared: u64,
}

struct Slot {
    /// The tick, the observer and [`Maker::declared`] it was made for; none
    /// once taken (the buffers stay for the next).
    of: Option<(u64, u32, u64)>,
    made: Made,
}

/// What the two threads share.
struct Shared {
    maker: Mutex<Option<Maker>>,
    /// By the store of the render world the frame is in.
    made: [Mutex<Option<Slot>>; STORES],
}

static SHARED: Shared = Shared::new();
/// The render thread's last frame: it refracts the units; its focus's
/// height (the bits).
static REFRACT: AtomicBool = AtomicBool::new(false);
static FOCUS: AtomicU32 = AtomicU32::new(0);

/// Waits by yielding: should the worker trap with the lock held, the
/// engine's hang guard ends the call (it cannot end a sleep on a futex).
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    loop {
        match m.try_lock() {
            Ok(g) => return g,
            Err(std::sync::TryLockError::Poisoned(p)) => return p.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => std::thread::yield_now(),
        }
    }
}

/// The render thread's frame: whether it refracts the units, the height of
/// the camera's focus.
pub fn frame(refract: bool, focus: f32) {
    REFRACT.store(refract, Relaxed);
    FOCUS.store(focus.to_bits(), Relaxed);
}

/// A frame of the render world, read.
struct Read<'a> {
    tick: u64,
    observer: u32,
    rows: Vec<Row<'a>>,
    bones: Vec<BoneRow<'a>>,
}

impl Read<'static> {
    /// The one this thread has.
    fn now(tick: u64, observer: u32) -> Self {
        let (rows, bones) = feed::read();
        Self {
            tick,
            observer,
            rows,
            bones,
        }
    }
}

impl Maker {
    /// What `read` makes, into `out`; `whole`: every posed cell.
    fn make(&mut self, read: &Read<'_>, whole: bool, out: &mut Made) {
        let (tick, observer, rows) = (read.tick, read.observer, &read.rows[..]);
        let f = &mut out.feed;
        f.shape.clone_from(&self.shape);
        std::mem::swap(&mut f.poser, &mut self.poser);
        f.build(tick, observer, rows, &read.bones, whole);
        std::mem::swap(&mut f.poser, &mut self.poser);
        (f.after, f.made) = (self.made, self.made + 1);
        self.made += 1;
        out.refract = REFRACT.load(Relaxed);
        f.rows(out.refract, self.water);
        out.view = View::of(tick, observer, rows);
        // The rows the feed takes (at most its capacity): a row not drawn
        // does not hum.
        let drawn = &rows[..rows.len().min(self.shape.capacity as usize)];
        let focus = f32::from_bits(FOCUS.load(Relaxed));
        out.movers = sound::movers(drawn, observer, self.shape.tick_hz, self.water, focus);
    }
}

impl Shared {
    const fn new() -> Self {
        Self {
            maker: Mutex::new(None),
            made: [const { Mutex::new(None) }; STORES],
        }
    }

    fn declare(&self, shape: Shape, water: Option<f32>) {
        let mut maker = lock(&self.maker);
        let m = maker.get_or_insert_with(|| Maker {
            poser: Poser::default(),
            shape: Shape::default(),
            water,
            made: 0,
            declared: 0,
        });
        (m.shape, m.water) = (shape, water);
        m.declared += 1;
    }

    fn work<'a>(&self, store: usize, read: impl FnOnce() -> Read<'a>) {
        let mut maker = lock(&self.maker);
        // (Nothing is declared yet: the render thread makes it.)
        let Some(maker) = maker.as_mut() else { return };
        let mut slot = lock(&self.made[store]);
        let slot = slot.get_or_insert_with(|| Slot {
            of: None,
            made: Made::default(),
        });
        let read = read();
        maker.make(&read, false, &mut slot.made);
        slot.of = Some((read.tick, read.observer, maker.declared));
    }

    /// Whether it was the worker's.
    fn take<'a>(
        &self,
        store: usize,
        (tick, observer): (u64, u32),
        fresh: bool,
        anew: bool,
        last: &mut Made,
        read: impl FnOnce() -> Read<'a>,
    ) -> bool {
        // What the worker made of this frame, out of its place whether it
        // is of use or not.
        let mut slot = lock(&self.made[store]);
        let theirs = slot.as_mut().and_then(|s| Some((s.of.take()?, &mut s.made)));
        let theirs = theirs.filter(|(_, made)| !fresh && !anew && made.feed.after == last.feed.made);
        let mut maker = lock(&self.maker);
        let maker = maker.as_mut().expect("declared");
        if let Some((of, made)) = theirs
            && of == (tick, observer, maker.declared)
        {
            std::mem::swap(last, made);
            return true;
        }
        // A feed made and not taken: the GPU's table lacks its changes.
        let lost = maker.made != last.feed.made;
        maker.make(&read(), fresh || lost, last);
        false
    }
}

/// A declaration's shapes: what was made for the last one's is not taken.
pub fn declare(shape: Shape, water: Option<f32>) {
    SHARED.declare(shape, water);
}

/// The worker's call (`ae_render_ahead`). (The effect editor's rows are the
/// render thread's: it runs without a worker.)
pub fn work(tick: u64, observer: u32) {
    SHARED.work(world::store(), || Read::now(tick, observer));
}

/// What the tick acquired last makes, in `last`'s place: the worker's, if
/// it follows `last`, else made here. `fresh`: the pose table was made again
/// (it holds zeros); `anew`: the rows are others than the worker read.
/// Whether it was the worker's.
pub fn take(tick: u64, observer: u32, fresh: bool, anew: bool, last: &mut Made) -> bool {
    SHARED.take(world::store(), (tick, observer), fresh, anew, last, || {
        let mut read = Read::now(tick, observer);
        stage::lay(&mut read.rows);
        read
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::feed::{ATTR_POSE, NO_POSE, POSE_ALWAYS};
    use crate::pose::Cell;
    use ae_sdk::anim::{Layer, Layers};

    fn shape() -> Shape {
        let model = feed::ClassModel {
            palette_offset: 3,
            bones: 10,
            joints: 5,
            posed: 77,
        };
        Shape {
            capacity: 64,
            looks: 1,
            models: vec![Some(model), None, None],
            class_lights: vec![0; 3],
            ranges: 100,
            tick_hz: 30,
        }
    }

    /// The units of `tick`: they come, go and take new commands by a hash.
    fn layers(tick: u64) -> Vec<(u64, Layers)> {
        let hash = |e: u64, t: u64| ((e * 0x9e37_79b9) ^ t.wrapping_mul(0x85eb_ca6b)).wrapping_mul(0xc2b2_ae35) >> 7;
        let on = |e: u64| !hash(e, tick / 5).is_multiple_of(3);
        (1..40)
            .filter(|&e| on(e))
            .map(|e| {
                let mut l = Layers::new(77);
                l.layer[0] = Layer {
                    anchor: hash(e, tick / 3) % 4,
                    clip: 1 + (hash(e, tick / 4) % 2) as u16,
                    speed: 1.0,
                    w_to: 1.0,
                    ..Layer::default()
                };
                (e, l)
            })
            .collect()
    }

    fn read(tick: u64, units: &[(u64, Layers)]) -> Read<'_> {
        let row = |(entity, layers)| Row {
            entity,
            pos: [tick as f32, 1.0],
            prev: [tick as f32 - 1.0, 1.0],
            ally: 0,
            radius: Some(2.0),
            look: Some(0),
            rot: None,
            layers: Some(layers),
            depth: None,
            upright: None,
            ground: None,
            volume: None,
            air: None,
            ghost: false,
            dead: false,
            radar: None,
        };
        Read {
            tick,
            observer: 0,
            rows: units.iter().map(|(e, l)| row((*e, l))).collect(),
            bones: Vec::new(),
        }
    }

    /// Each unit's cells on the GPU are those of its `Layers`, whoever made
    /// each tick, and through tables made again and redeclarations at any
    /// point of a worker's tick.
    #[test]
    fn the_gpus_table_follows_whoever_makes_the_ticks() {
        let shared = Shared::new();
        shared.declare(shape(), None);
        let mut last = Made::default();
        let mut gpu: Vec<Cell> = vec![[0; 4]; shape().table_cells()];
        let (mut theirs, mut ours, mut now) = (0, 0, 0);
        // What the worker holds: the store and its tick.
        let mut ready: Option<(usize, u64)> = None;
        let mut free = [1usize, 2];
        for step in 1..=3000u64 {
            let r = step.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40;
            let (fresh, redeclare) = (r.is_multiple_of(11), r % 13 == 1);
            // The worker makes a tick now and then (never two untaken).
            let work = |ready: &mut Option<(usize, u64)>| {
                if ready.is_none() {
                    let units = layers(step);
                    shared.work(free[0], || read(step, &units));
                    *ready = Some((free[0], step));
                }
            };
            if r % 3 != 0 {
                work(&mut ready);
            }
            if redeclare {
                shared.declare(shape(), None);
            }
            // The render thread's frame takes it, or stays on its tick, or
            // (no worker) finds one nobody made.
            let (store, tick) = match ready {
                Some(t) if r % 5 != 0 => {
                    ready = None;
                    free.swap(0, 1);
                    t
                }
                None if r % 7 == 2 => (0, step),
                _ => (3, now),
            };
            if fresh {
                gpu.fill([0; 4]);
            }
            if tick == now && !fresh {
                continue;
            }
            let units = layers(tick);
            match shared.take(store, (tick, 0), fresh, false, &mut last, || read(tick, &units)) {
                true => theirs += 1,
                false => ours += 1,
            }
            now = tick;
            let f = &last.feed;
            assert_eq!((f.tick, last.view.tick, f.len()), (tick, tick, units.len()));
            for (&at, &cell) in f.at.iter().zip(&f.cells) {
                gpu[at as usize] = cell;
            }
            // The same table, made at once.
            let mut whole = Feed::new(shape());
            whole.build(tick, 0, &read(tick, &units).rows, &[], true);
            let mut want: Vec<Cell> = vec![[0; 4]; shape().table_cells()];
            for (&at, &cell) in whole.at.iter().zip(&whole.cells) {
                want[at as usize] = cell;
            }
            let size = shape().slot_cells();
            for i in 0..f.len() {
                let [got, new] = [f, &whole].map(|f| f.columns[ATTR_POSE][i]);
                assert_ne!(got, NO_POSE);
                let [got, new] = [got, new].map(|p| (p & !POSE_ALWAYS) as usize);
                assert_eq!(gpu[got..got + size], want[new..new + size], "step {step}, row {i}");
            }
        }
        assert!(theirs > 300 && ours > 300, "{theirs} the worker's, {ours} not");
    }
}
