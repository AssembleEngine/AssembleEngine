//! The units as the module reads them: the render world's frame (what the
//! sim's stream systems put there for this player, `ae-render-sdk`'s
//! `world`) turned into the instance rows the GPU passes draw (one per
//! unit, the attributes in [`ATTRIBUTE_COUNT`] columns), the units' poses
//! (two animation records each, written into the animation table), and the
//! models' palette ranges, pose jobs and light offsets.
//!
//! A row of R is a unit (`Position` and its previous tick's, `Team`, and
//! whatever else the observer sees of it: `Body`, `Look`, `Orientation`,
//! `Anim`, each with its previous tick's where interpolated, `Dive`), a
//! blip (no `Look`), or a ghost (`Ghost`). Its state for the observer:
//! own when its allyteam is the observer's ([`SPECTATOR`] owns every
//! row), else a ghost, seen (it shows its `Look`) or a blip. Its class:
//! its look for an own row or a spectator, the seen look after the own
//! looks for a seen row or a ghost, and the blip class after those.
//!
//! **Poses.** A posed unit (its class is drawn with a model and its `Anim`
//! names that model) has a slot in the animation table, the same while it
//! stays posed: two records, each stamped with its tick, which the GPU
//! draws between at the drawn time. Each new tick wants the previous
//! tick's channels at `tick - 1` and this tick's at `tick` (both from R,
//! so a skipped frame changes nothing). When the slot's newer record is
//! the previous tick's already, only the older is written over; when the
//! channels and both records are alike (a unit standing still), nothing
//! is. Only the cells that change are uploaded.
//!
//! The pure part ([`Feed::build`], [`Feed::rows`]) takes the rows as
//! slices, so the module's host tests run it; [`read`] gathers them from R
//! (on the engine only).

use ae_sdk::aim::Orientation;
use ae_sdk::anim::{Anim, LAYERS, MANUAL, manual_flags, manual_kind};
use ae_sdk::nav::Position;

pub const ATTRIBUTE_COUNT: usize = 17;
pub const ATTR_X: usize = 0;
pub const ATTR_Y: usize = 1;
pub const ATTR_PREV_X: usize = 2;
pub const ATTR_PREV_Y: usize = 3;
pub const ATTR_ROT_X: usize = 4;
pub const ATTR_PREV_ROT_X: usize = 8;
pub const ATTR_RADIUS: usize = 12;
pub const ATTR_CLASS: usize = 13;
pub const ATTR_POSE: usize = 14;
pub const ATTR_WATER: usize = 15;
pub const ATTR_VIEW: usize = 16;
/// The highest `view` state whose position is current (own, seen).
pub const VIEW_SEEN: u32 = 1;
pub const NO_POSE: u32 = u32::MAX;
pub const POSE_MANUAL: u32 = 1 << 31;
pub const RECORD_CELLS: usize = 15;
pub const POSE_CELLS: usize = 2 * RECORD_CELLS;
pub const MAX_CLASSES: usize = 16;
/// A blip's radius (it shows no `Body`), metres.
pub const BLIP_RADIUS: f32 = 5.0;
/// The observer that sees every row as its own (`games/skirmish`'s).
pub const SPECTATOR: u32 = u32::MAX;

/// A cell of the animation table: four 32-bit words (a vec4 on the GPU).
pub type Cell = [u32; 4];

/// A row's state for the observer (the `view` attribute).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Shown {
    Own = 0,
    Seen = 1,
    Blip = 2,
    Ghost = 3,
}

/// One row of R.
#[derive(Clone, Copy)]
pub struct Row<'a> {
    pub entity: u64,
    pub pos: [f32; 2],
    pub prev: [f32; 2],
    pub ally: u32,
    /// `Body.radius`.
    pub radius: Option<f32>,
    pub look: Option<u32>,
    /// `Orientation` and its previous tick's.
    pub rot: Option<([f32; 4], [f32; 4])>,
    /// `Anim` and its previous tick's.
    pub anim: Option<(&'a Anim, &'a Anim)>,
    /// `Dive.depth`.
    pub depth: Option<f32>,
    pub ghost: bool,
}

/// A class's model, as the engine's settings give it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClassModel {
    /// Its rest palette (palette entries).
    pub palette_offset: u32,
    pub bones: u32,
    pub joints: u32,
    /// The model id an `Anim` names to be posed with it (0: never posed).
    pub posed: u64,
}

/// The shapes the feed fills: the engine's settings.
#[derive(Clone, Debug, Default)]
pub struct Shape {
    pub capacity: u32,
    /// Own looks (the classes list holds them, the seen ones, the blip).
    pub looks: u32,
    pub models: Vec<Option<ClassModel>>,
    /// Model lights per class.
    pub class_lights: Vec<u32>,
    /// The palette's first unit range and first scratch entry.
    pub ranges: u32,
    pub scratch: u32,
    /// Cells of the animation table.
    pub cells: usize,
}

/// A frame's rows for the GPU.
#[derive(Default)]
pub struct Feed {
    pub shape: Shape,
    poser: Poser,
    /// The tick of the rows (0: none yet).
    pub tick: u64,
    pub observer: u32,
    /// Per row: its entity, what the observer sees.
    pub entities: Vec<u64>,
    pub shown: Vec<Shown>,
    pub columns: [Vec<u32>; ATTRIBUTE_COUNT],
    /// The animation table cells this tick wrote (place, value).
    pub at: Vec<u32>,
    pub cells: Vec<Cell>,
    /// [`Self::rows`]: each row's palette offset, the pose jobs' rows and
    /// scratch (3 × capacity words), each row's first model light.
    pub row_words: Vec<u32>,
    pub light_offsets: Vec<u32>,
    pub jobs: u32,
    pub lights: u32,
    /// Bumped by every [`Self::build`] and [`Self::rows`]: the uploads
    /// of the rows follow it.
    pub revision: u64,
}

/// Default identity quaternion.
const IDENTITY: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

/// What `observer` sees of `row`: own when its allyteam is the observer's
/// ([`SPECTATOR`] owns every row), else a ghost, seen (it shows its
/// `Look`) or a blip.
pub fn shown(observer: u32, row: &Row<'_>) -> Shown {
    if observer == SPECTATOR || row.ally == observer {
        Shown::Own
    } else if row.ghost {
        Shown::Ghost
    } else if row.look.is_some() {
        Shown::Seen
    } else {
        Shown::Blip
    }
}

impl Feed {
    pub fn new(shape: Shape) -> Self {
        Self {
            shape,
            ..Self::default()
        }
    }

    /// The rows of the frame of `tick` streamed for `observer` (`rows`
    /// ascending by entity), at most the capacity. `whole`: the table was
    /// made again (it holds zeros): every posed cell is written.
    pub fn build(&mut self, tick: u64, observer: u32, rows: &[Row<'_>], whole: bool) {
        let rows = &rows[..rows.len().min(self.shape.capacity as usize)];
        let looks = self.shape.looks;
        self.revision += 1;
        self.tick = tick;
        self.observer = observer;
        self.entities.clear();
        self.shown.clear();
        // The columns sized once and written by row (not a push per
        // column and row).
        for c in &mut self.columns {
            c.clear();
            c.resize(rows.len(), 0);
        }
        let mut posed = Vec::new();
        for (i, r) in rows.iter().enumerate() {
            let shown = shown(observer, r);
            let class = match (observer == SPECTATOR, shown, r.look) {
                (true, _, look) | (_, Shown::Own, look) => look.unwrap_or(0),
                (_, Shown::Seen | Shown::Ghost, Some(look)) => looks + look,
                _ => 2 * looks,
            };
            let (rot, prev_rot) = r.rot.unwrap_or((IDENTITY, IDENTITY));
            let radius = r.radius.unwrap_or(BLIP_RADIUS);
            let words: [u32; ATTRIBUTE_COUNT] = [
                r.pos[0].to_bits(),
                r.pos[1].to_bits(),
                r.prev[0].to_bits(),
                r.prev[1].to_bits(),
                rot[0].to_bits(),
                rot[1].to_bits(),
                rot[2].to_bits(),
                rot[3].to_bits(),
                prev_rot[0].to_bits(),
                prev_rot[1].to_bits(),
                prev_rot[2].to_bits(),
                prev_rot[3].to_bits(),
                radius.to_bits(),
                class,
                NO_POSE,
                r.depth.unwrap_or(0.0).to_bits(),
                shown as u32,
            ];
            for (column, word) in self.columns.iter_mut().zip(words) {
                column[i] = word;
            }
            self.entities.push(r.entity);
            self.shown.push(shown);
            let model = self.shape.models.get(class as usize).copied().flatten();
            if let (Some(m), Some((prev, now))) = (model, r.anim)
                && m.bones > 0
                && m.posed != 0
                && now.model == m.posed
            {
                posed.push((
                    i,
                    Unit {
                        key: r.entity,
                        model: m.posed,
                        prev,
                        now,
                    },
                ));
            }
        }
        let units: Vec<Unit<'_>> = posed.iter().map(|p| p.1).collect();
        let mut poses = Vec::new();
        self.poser
            .pose(tick as u32, &units, whole, &mut poses, &mut self.at, &mut self.cells);
        for ((row, _), pose) in posed.iter().zip(poses) {
            self.columns[ATTR_POSE][*row] = pose;
        }
        // Writes past the table are dropped (as the engine's were).
        let cap = self.shape.cells;
        if self.at.iter().any(|&at| at as usize >= cap) {
            let (at, cells): (Vec<u32>, Vec<Cell>) = self
                .at
                .iter()
                .zip(&self.cells)
                .filter(|(at, _)| (**at as usize) < cap)
                .map(|(&a, &c)| (a, c))
                .unzip();
            (self.at, self.cells) = (at, cells);
        }
    }

    pub fn len(&self) -> usize {
        self.entities.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entities.is_empty()
    }

    /// Each row's palette offset (its model's rest palette, or a range of
    /// its own when it has records in the table: a pose job), the pose
    /// jobs, and the model lights' offsets (`refract`: rows neither own
    /// nor seen bring none).
    pub fn rows(&mut self, refract: bool) {
        let capacity = self.shape.capacity as usize;
        let rows = self.len();
        self.revision += 1;
        self.row_words.clear();
        self.row_words.resize(3 * capacity, 0);
        self.light_offsets.clear();
        self.light_offsets.resize(capacity, 0);
        let (mut range, mut scratch, mut jobs, mut lights) = (self.shape.ranges, self.shape.scratch, 0usize, 0u32);
        for r in 0..rows {
            let class = (self.columns[ATTR_CLASS][r] as usize).min(MAX_CLASSES - 1);
            let n = self.shape.class_lights.get(class).copied().unwrap_or(0);
            if n > 0 && (!refract || self.columns[ATTR_VIEW][r] <= VIEW_SEEN) {
                self.light_offsets[r] = lights;
                lights = lights.saturating_add(n);
            }
            let Some(m) = self.shape.models.get(class).copied().flatten() else {
                continue;
            };
            let pose = self.columns[ATTR_POSE][r];
            let fits = pose != NO_POSE && (pose & !POSE_MANUAL) as usize + POSE_CELLS <= self.shape.cells;
            self.row_words[r] = match m.bones > 0 && fits {
                true => {
                    self.row_words[capacity + jobs] = r as u32;
                    self.row_words[2 * capacity + jobs] = scratch;
                    jobs += 1;
                    scratch += m.bones;
                    range += m.joints;
                    range - m.joints
                }
                false => m.palette_offset,
            };
        }
        self.jobs = jobs as u32;
        self.lights = lights;
    }
}

/// A posed unit this tick.
#[derive(Clone, Copy)]
struct Unit<'a> {
    key: u64,
    model: u64,
    prev: &'a Anim,
    now: &'a Anim,
}

/// The animation table as the module wrote it, and whose slot is whose.
#[derive(Default)]
struct Poser {
    /// Units posed at the last tick, ascending by key: (key, model, slot).
    units: Vec<(u64, u64, u32)>,
    slots: usize,
    free: Vec<u32>,
    /// Per slot its two records as written.
    table: Vec<Cell>,
    /// Per slot: either record shows a manual joint.
    manual: Vec<bool>,
}

impl Poser {
    /// Pack `units` (ascending by key) at tick `now`: each one's `pose`
    /// into `poses` (in order), the cells that changed into `at`/`cells`
    /// (cleared first); `whole`: every posed slot's cells.
    fn pose(
        &mut self,
        now: u32,
        units: &[Unit<'_>],
        whole: bool,
        poses: &mut Vec<u32>,
        at: &mut Vec<u32>,
        cells: &mut Vec<Cell>,
    ) {
        at.clear();
        cells.clear();
        poses.clear();
        // Units that stay keep their slots; the others' are freed first.
        let mut kept = vec![None; units.len()];
        let mut i = 0;
        for &(key, model, slot) in &self.units {
            while i < units.len() && units[i].key < key {
                i += 1;
            }
            match units.get(i) {
                Some(u) if u.key == key && u.model == model => kept[i] = Some(slot),
                _ => self.free.push(slot),
            }
        }
        self.units.clear();
        for (u, kept) in units.iter().zip(kept) {
            let (slot, fresh) = match kept {
                Some(slot) => (slot, false),
                None => (self.take_slot(), true),
            };
            self.units.push((u.key, u.model, slot));
            let base = slot as usize * POSE_CELLS;
            let record = &mut self.table[base..base + POSE_CELLS];
            let written = pack_slot(u.prev, u.now, now, record, fresh) | if whole { ALL_CELLS } else { 0 };
            let mut bits = written;
            while bits != 0 {
                let k = bits.trailing_zeros() as usize;
                at.push((base + k) as u32);
                cells.push(record[k]);
                bits &= bits - 1;
            }
            let manual = record[0][1].max(record[RECORD_CELLS][1]) > 0;
            self.manual[slot as usize] = manual;
            poses.push(base as u32 | if manual { POSE_MANUAL } else { 0 });
        }
    }

    fn take_slot(&mut self) -> u32 {
        if let Some(slot) = self.free.pop() {
            return slot;
        }
        self.slots += 1;
        self.table.resize(self.slots * POSE_CELLS, [0; 4]);
        self.manual.resize(self.slots, false);
        (self.slots - 1) as u32
    }
}

const ALL_CELLS: u64 = (1 << POSE_CELLS) - 1;

/// `a` at `tick` as a record: (tick, manual entries shown, their instant
/// bits, 0); per layer (clip | mask << 16, mode | kind << 8, weight,
/// phase); the shown manual entries' bones and values
/// (`shaders/units_pose.comp` reads them).
pub fn record(a: &Anim, tick: u32) -> [Cell; RECORD_CELLS] {
    let mut r = [[0; 4]; RECORD_CELLS];
    for i in 0..LAYERS {
        if a.clip[i] != 0 {
            r[1 + i] = [
                a.clip[i] as u32 | (a.mask[i] as u32) << 16,
                a.mode[i] as u32 | (a.kind[i] as u32) << 8,
                a.weight[i].to_bits(),
                a.phase[i].to_bits(),
            ];
        }
    }
    let mut n = 0;
    let mut instant = 0;
    for k in 0..MANUAL {
        if a.manual_kind[k] != manual_kind::NONE && a.manual_flags[k] & manual_flags::FRESH == 0 {
            r[5 + n / 4][n % 4] = a.bone[k] as u32 | (a.manual_kind[k] as u32) << 16;
            r[7 + n] = a.value[k].map(f32::to_bits);
            if matches!(
                a.manual_kind[k],
                manual_kind::TURN | manual_kind::MOVE | manual_kind::SCALE
            ) && a.top_speed[k] <= 0.0
                && a.manual_flags[k] & manual_flags::PENDING == 0
            {
                instant |= 1 << n;
            }
            n += 1;
        }
    }
    r[0] = [tick, n as u32, instant, 0];
    r
}

/// Two cells alike. Cells and records are compared word by word, never
/// as slices: slice equality calls `memcmp`, which in a WASM module is
/// wasi-libc's byte loop (it was a third of the module's frame at 16,655
/// posed units).
#[inline]
fn same_cell(a: &Cell, b: &Cell) -> bool {
    (a[0] ^ b[0]) | (a[1] ^ b[1]) | (a[2] ^ b[2]) | (a[3] ^ b[3]) == 0
}

/// Two records alike, ticks included.
fn same_record(a: &[Cell], b: &[Cell]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same_cell(a, b))
}

/// Two records' content alike (all but their ticks).
fn same_content(a: &[Cell], b: &[Cell]) -> bool {
    (a[0][1] ^ b[0][1]) | (a[0][2] ^ b[0][2]) | (a[0][3] ^ b[0][3]) == 0 && same_record(&a[1..], &b[1..])
}

/// One unit's tick into its slot's `cells` (two records): the previous
/// tick's channels at `now - 1`, this tick's at `now`; a bit per cell
/// written.
fn pack_slot(prev: &Anim, cur: &Anim, now: u32, cells: &mut [Cell], fresh: bool) -> u64 {
    let then = now.wrapping_sub(1);
    let want_now = record(cur, now);
    if !fresh {
        let (a, b) = cells.split_at_mut(RECORD_CELLS);
        let b_newer = b[0][0].wrapping_sub(a[0][0]) as i32 >= 0;
        let (older, newer, older_at) = match b_newer {
            true => (a, b, 0),
            false => (b, a, RECORD_CELLS),
        };
        // The newer record is the previous tick's already: it was made
        // from the `Anim` this tick's previous one is (the sim snapshots
        // the shadows before anything moves), so `prev`'s record is not
        // made again. Standing still (both records hold this tick's
        // channels): nothing; else this tick's goes over the older.
        if newer[0][0] == then {
            debug_assert!(same_record(newer, &record(prev, then)));
            if same_content(newer, &want_now) && same_content(older, &want_now) {
                return 0;
            }
            return write(older, &want_now, older_at);
        }
        // Standing still since longer ago.
        if same_content(older, &want_now) && same_content(newer, &want_now) && {
            let want_prev = record(prev, then);
            same_content(&want_prev, &want_now)
        } {
            return 0;
        }
    }
    let (a, b) = cells.split_at_mut(RECORD_CELLS);
    write(a, &record(prev, then), 0) | write(b, &want_now, RECORD_CELLS)
}

/// Write `want` over `record` (cells from `at`): a bit per cell changed.
fn write(record: &mut [Cell], want: &[Cell; RECORD_CELLS], at: usize) -> u64 {
    let mut written = 0;
    for (k, (cell, new)) in record.iter_mut().zip(want).enumerate() {
        if !same_cell(cell, new) {
            *cell = *new;
            written |= 1 << (at + k);
        }
    }
    written
}

/// The ids of a component and of its previous tick's shadow.
pub fn ids<C: ae_sdk::Component>() -> (u64, u64) {
    let id = ae_sdk::abi::name_id(C::NAME);
    (C::ID, ae_sdk::abi::name_id_from(id, ".prev"))
}

/// The rows of R as the last [`ae_render_sdk::world::acquire`] left it,
/// ascending by entity. The references stay valid until the next acquire.
pub fn read() -> Vec<Row<'static>> {
    use ae_render_sdk::world::Query;
    use ae_sdk::Component;
    use ae_sdk::nav::{Body, Team};
    use ae_sdk::water::Dive;
    use ae_skirmish_components::{Ghost, Look};

    let (position, position_prev) = ids::<Position>();
    let (orientation, orientation_prev) = ids::<Orientation>();
    let (anim, anim_prev) = ids::<Anim>();
    let mut rows = Vec::new();
    // Each chunk's first row in `rows`, by the address of its entity ids.
    // A chunk is one page of one archetype, and its ids are the same
    // column whichever query finds it, so each optional component's chunks
    // find their rows by it (no per-row search).
    let mut firsts: Vec<(usize, usize)> = Vec::new();
    for chunk in Query::new(&[position, position_prev, Team::ID]).chunks() {
        firsts.push((chunk.entities().as_ptr() as usize, rows.len()));
        // SAFETY: the columns hold these components (the sim's layouts).
        let (pos, prev, team) = unsafe {
            (
                chunk.column::<Position>(0),
                chunk.column::<Position>(1),
                chunk.column::<Team>(2),
            )
        };
        for (k, &entity) in chunk.entities().iter().enumerate() {
            rows.push(Row {
                entity,
                pos: [pos[k].x, pos[k].y],
                prev: [prev[k].x, prev[k].y],
                ally: team[k].ally,
                radius: None,
                look: None,
                rot: None,
                anim: None,
                depth: None,
                ghost: false,
            });
        }
    }
    firsts.sort_unstable();
    let mut each = |ids: &[u64], f: &mut dyn FnMut(&mut Row<'static>, &ae_render_sdk::world::Chunk, usize)| {
        for chunk in Query::new(ids).chunks() {
            let entities = chunk.entities();
            let Ok(i) = firsts.binary_search_by_key(&(entities.as_ptr() as usize), |f| f.0) else {
                continue;
            };
            let first = firsts[i].1;
            for (k, &entity) in entities.iter().enumerate() {
                let row = &mut rows[first + k];
                debug_assert_eq!(row.entity, entity);
                f(row, &chunk, k);
            }
        }
    };
    // SAFETY (each closure): the chunk's columns hold the query's
    // components, which live in R until the next acquire.
    each(&[Body::ID], &mut |r, c, k| {
        r.radius = Some(unsafe { c.column::<Body>(0) }[k].radius)
    });
    each(&[Look::ID], &mut |r, c, k| {
        r.look = Some(unsafe { c.column::<Look>(0) }[k].class)
    });
    each(&[orientation, orientation_prev], &mut |r, c, k| {
        let (now, prev) = unsafe { (c.column::<Orientation>(0), c.column::<Orientation>(1)) };
        r.rot = Some((now[k].rot, prev[k].rot));
    });
    each(&[anim, anim_prev], &mut |r, c, k| {
        let (now, prev): (&'static [Anim], &'static [Anim]) = unsafe {
            (
                std::mem::transmute(c.column::<Anim>(0)),
                std::mem::transmute(c.column::<Anim>(1)),
            )
        };
        r.anim = Some((&prev[k], &now[k]));
    });
    each(&[Dive::ID], &mut |r, c, k| {
        r.depth = Some(unsafe { c.column::<Dive>(0) }[k].depth)
    });
    each(&[Ghost::ID], &mut |r, _, _| r.ghost = true);
    // In entity order: the keys sorted, then the rows gathered (cheaper
    // than sorting the rows themselves).
    let mut order: Vec<(u64, u32)> = rows.iter().enumerate().map(|(i, r)| (r.entity, i as u32)).collect();
    order.sort();
    order.iter().map(|&(_, i)| rows[i as usize]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape() -> Shape {
        let model = ClassModel {
            palette_offset: 3,
            bones: 4,
            joints: 5,
            posed: 77,
        };
        Shape {
            capacity: 8,
            looks: 2,
            models: vec![Some(model), None, Some(model), None, None],
            class_lights: vec![2, 0, 2, 0, 0],
            ranges: 100,
            scratch: 200,
            cells: 8 * POSE_CELLS,
        }
    }

    fn anim(phase: f32) -> Anim {
        let mut a = Anim::new(77);
        a.clip[0] = 1;
        a.weight[0] = 1.0;
        a.phase[0] = phase;
        a
    }

    fn row<'a>(entity: u64, ally: u32, look: Option<u32>, anims: Option<(&'a Anim, &'a Anim)>) -> Row<'a> {
        Row {
            entity,
            pos: [entity as f32, 1.0],
            prev: [entity as f32 - 0.5, 1.0],
            ally,
            radius: look.map(|_| 2.0),
            look,
            rot: None,
            anim: anims,
            depth: None,
            ghost: false,
        }
    }

    #[test]
    fn rows_take_their_state_and_class_from_the_observer() {
        let mut f = Feed::new(shape());
        let rows = [
            row(1, 0, Some(1), None),
            row(2, 1, Some(1), None),
            row(3, 1, None, None),
        ];
        f.build(5, 0, &rows, false);
        assert_eq!(f.shown, [Shown::Own, Shown::Seen, Shown::Blip]);
        assert_eq!(f.columns[ATTR_CLASS], [1, 3, 4], "own look, seen look, blip");
        assert_eq!(f.columns[ATTR_RADIUS][2], BLIP_RADIUS.to_bits());
        assert_eq!(f.columns[ATTR_PREV_X][0], 0.5f32.to_bits());
        f.build(5, SPECTATOR, &rows, false);
        assert_eq!(f.shown, [Shown::Own; 3], "a spectator owns every row");
        assert_eq!(f.columns[ATTR_CLASS], [1, 1, 0]);
    }

    #[test]
    fn poses_write_only_what_changed() {
        let mut f = Feed::new(shape());
        let (a0, a1, a2) = (anim(0.0), anim(0.1), anim(0.2));
        // Tick 10: a new unit gets both records.
        f.build(10, 0, &[row(4, 0, Some(0), Some((&a0, &a1)))], false);
        assert_eq!(f.columns[ATTR_POSE][0], 0, "slot 0");
        assert_eq!(f.at.len(), 4, "the two records' live cells (tick and layer 0)");
        // Tick 11: its newer record is tick 10's: only the older is written.
        f.build(11, 0, &[row(4, 0, Some(0), Some((&a1, &a2)))], false);
        assert!(
            f.at.iter().all(|&at| (at as usize) < RECORD_CELLS),
            "the older record only"
        );
        // Tick 13 (12 skipped): both records.
        let a3 = anim(0.3);
        f.build(13, 0, &[row(4, 0, Some(0), Some((&a2, &a3)))], false);
        assert!(
            f.at.iter().any(|&at| (at as usize) < RECORD_CELLS) && f.at.iter().any(|&at| (at as usize) >= RECORD_CELLS)
        );
        // Standing still: nothing, however many ticks pass.
        f.build(14, 0, &[row(4, 0, Some(0), Some((&a3, &a3)))], false);
        f.build(15, 0, &[row(4, 0, Some(0), Some((&a3, &a3)))], false);
        assert!(f.at.is_empty(), "nothing to write");
        // The table made again: every cell of the slot.
        f.build(16, 0, &[row(4, 0, Some(0), Some((&a3, &a3)))], true);
        assert_eq!(f.at.len(), POSE_CELLS);
        // A unit of a class without a model, or not naming it, is at rest.
        let other = Anim::new(5);
        f.build(
            17,
            0,
            &[
                row(4, 0, Some(1), Some((&a3, &a3))),
                row(6, 0, Some(0), Some((&other, &other))),
            ],
            false,
        );
        assert_eq!(f.columns[ATTR_POSE], [NO_POSE, NO_POSE]);
    }

    #[test]
    fn posed_rows_get_palette_ranges_and_jobs() {
        let mut f = Feed::new(shape());
        let a = anim(0.0);
        let rows = [
            row(1, 0, Some(0), Some((&a, &a))),
            row(2, 0, Some(0), None),
            row(3, 1, None, None),
        ];
        f.build(3, 0, &rows, false);
        f.rows(false);
        assert_eq!(f.jobs, 1);
        assert_eq!(&f.row_words[..3], &[100, 3, 0], "a range, the rest palette, no model");
        assert_eq!((f.row_words[8], f.row_words[16]), (0, 200), "the job's row and scratch");
        assert_eq!(f.lights, 4, "two lights a modelled row");
        assert_eq!(&f.light_offsets[..2], &[0, 2]);
        f.rows(true);
        assert_eq!(f.lights, 4, "own rows keep their lights under refraction");
    }
}
