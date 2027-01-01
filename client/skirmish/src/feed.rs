//! The units as the module reads them: the render world's frame (what the
//! sim's stream systems put there for this player, `ae-render-sdk`'s
//! `world`) turned into the instance rows the GPU passes draw (one per
//! unit, the attributes in [`ATTRIBUTE_COUNT`] columns), the posed units'
//! animation data (written into the animation table, `pose.rs`), and the
//! models' palette ranges and light offsets.
//!
//! A row of R is a unit (`Position` and its previous tick's, `Team`, and
//! whatever else the observer sees of it: `Body`, `Look`, `Orientation`
//! and its previous tick's, `Layers`, `Dive`, `Upright`, `Ground`,
//! `Volume`, `Aloft`), a blip (no `Look`), a ghost
//! (`Ghost`), or a custom bone of a unit (`BoneId`, `BoneAnim`; its parent
//! in R is its unit). Its state for the observer: own when its allyteam is
//! the observer's ([`SPECTATOR`] owns every row), else a ghost, seen (it
//! shows its `Look`) or a blip. Its class: its look for an own row or a
//! spectator, the seen look after the own looks for a seen row or a ghost,
//! and the blip class after those.
//!
//! **Poses.** A unit is posed when its class is drawn with a model, its
//! `Layers` names that model, and a layer has a clip or the unit has custom
//! bones. It has a slot in the animation table, the same while it stays
//! posed: its layers and its bone map; each custom bone has a record in
//! the pool after the slots. Records hold closed forms of time (anchors,
//! speeds, solved speed profiles): the GPU evaluates them at the drawn
//! time, so a unit's cells change only when the sim gives it a command.
//! Only the cells that change are uploaded.
//!
//! The pure part ([`Feed::build`], [`Feed::rows`]) takes the rows as
//! slices, so the module's host tests run it; [`read`] gathers them from R
//! (on the engine only).

use crate::pose::{self, Cell, Channel, NO_RECORD, RECORD_CELLS};
use ae_sdk::aim::Orientation;
use ae_sdk::anim::{BoneAnim, BoneId, LAYERS, Layers, Segment, motion, segment_kind};
use ae_sdk::nav::Position;

pub const ATTRIBUTE_COUNT: usize = 20;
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
/// `Upright.u` (0 without one: a floating hull rides the waves fully).
pub const ATTR_UPRIGHT: usize = 17;
/// The height of an aircraft's middle (`Aloft.height`; 0: it stands on the
/// ground), and a tick ago.
pub const ATTR_ALOFT: usize = 18;
pub const ATTR_PREV_ALOFT: usize = 19;
/// The highest `view` state whose position is current (own, seen).
pub const VIEW_SEEN: u32 = 1;
pub const NO_POSE: u32 = u32::MAX;
/// Set in a posed row's `pose` when its class has model lights: the cull
/// poses it whether or not a view draws it (the lights ride its joints).
pub const POSE_ALWAYS: u32 = 1 << 31;
pub const MAX_CLASSES: usize = 128;
/// A blip's radius (it shows no `Body`), metres.
pub const BLIP_RADIUS: f32 = 5.0;
/// The observer that sees every row as its own (`games/skirmish`'s).
pub const SPECTATOR: u32 = u32::MAX;
/// Custom records in the pool per unit of capacity.
pub const RECORDS_PER_UNIT: u32 = 2;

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
    pub layers: Option<&'a Layers>,
    /// `Dive.depth`.
    pub depth: Option<f32>,
    /// `Upright.u`.
    pub upright: Option<f32>,
    /// `Ground.y`: the height the unit stands at.
    pub ground: Option<f32>,
    pub volume: Option<ae_skirmish_components::Volume>,
    pub air: Option<Air>,
    pub ghost: bool,
    /// Its `Health` is 0: it lies there, dying.
    pub dead: bool,
    /// `Sensor`'s radar radius (own units').
    pub radar: Option<f32>,
}

/// An aircraft in the air (`Aloft`): the height of its middle, a tick ago too,
/// and that of the ground or the water under it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Air {
    pub height: f32,
    pub prev: f32,
    pub under: f32,
    /// How hard its engine pushes, of its most (`Airframe::burn`; 0: it falls).
    pub burn: f32,
}

/// An aircraft that is seen: its row, its model, and how hard its engine pushes
/// ([`Air::burn`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Flier {
    pub row: u32,
    pub model: u64,
    pub burn: f32,
}

/// An own unit with a radar: where it is, how far it reaches.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Radar {
    pub entity: u64,
    pub pos: [f32; 2],
    pub radius: f32,
}

/// A custom bone row of R: its unit (its parent), its bone, its channels.
#[derive(Clone, Copy)]
pub struct BoneRow<'a> {
    pub unit: u64,
    pub bone: u16,
    pub anim: &'a BoneAnim,
}

/// A class's model, as the engine's settings give it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClassModel {
    /// Its rest palette (palette entries).
    pub palette_offset: u32,
    pub bones: u32,
    pub joints: u32,
    /// The model id a `Layers` names to be posed with it (0: never posed).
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
    /// The palette's first unit range.
    pub ranges: u32,
    /// The sim's ticks a second (its frames).
    pub tick_hz: u32,
}

impl Shape {
    /// The most bones of a posed model.
    pub fn max_bones(&self) -> u32 {
        self.models
            .iter()
            .flatten()
            .filter(|m| m.posed != 0)
            .map(|m| m.bones)
            .max()
            .unwrap_or(0)
    }

    /// Cells of a unit's slot (0: nothing is posed).
    pub fn slot_cells(&self) -> usize {
        match self.max_bones() {
            0 => 0,
            n => pose::slot_cells(n),
        }
    }

    /// The pool's first cell (after every slot).
    pub fn pool(&self) -> usize {
        self.capacity as usize * self.slot_cells()
    }

    /// Custom records the pool holds.
    pub fn records(&self) -> usize {
        match self.slot_cells() {
            0 => 0,
            _ => (self.capacity * RECORDS_PER_UNIT).max(16) as usize,
        }
    }

    /// Cells of the animation table.
    pub fn table_cells(&self) -> usize {
        self.pool() + self.records() * RECORD_CELLS
    }

    pub fn frame_seconds(&self) -> f32 {
        1.0 / self.tick_hz.max(1) as f32
    }
}

/// A frame's rows for the GPU.
#[derive(Default)]
pub struct Feed {
    pub shape: Shape,
    /// (`ahead.rs` lends every feed the one it keeps.)
    pub poser: Poser,
    /// Which feed made it is, and the one its `at`/`cells` are the changes
    /// since (`ahead.rs`; 0: none).
    pub made: u64,
    pub after: u64,
    /// The tick of the rows (0: none yet).
    pub tick: u64,
    pub observer: u32,
    /// Per row: its entity (ascending), what the observer sees.
    pub entities: Vec<u64>,
    pub shown: Vec<Shown>,
    /// Per row: its side.
    pub allies: Vec<u32>,
    /// Per row: it is dying.
    pub dying: Vec<bool>,
    /// Per row: the height it stands at (NaN: not sent).
    pub ground: Vec<f32>,
    /// Per row: how high over the ground or the water it flies (0: it does not).
    pub lift: Vec<f32>,
    /// By row.
    pub fliers: Vec<Flier>,
    /// The own units with a radar (every row, not only those drawn).
    pub radars: Vec<Radar>,
    pub columns: [Vec<u32>; ATTRIBUTE_COUNT],
    /// The animation table cells this tick wrote (place, value).
    pub at: Vec<u32>,
    pub cells: Vec<Cell>,
    /// [`Self::rows`]: each row's palette offset, each row's first model
    /// light.
    pub row_words: Vec<u32>,
    pub light_offsets: Vec<u32>,
    /// Posed rows.
    pub jobs: u32,
    pub lights: u32,
    /// [`Self::rows`]: the ghosts, the
    /// only ones a refraction frame's water overlay draws, and rows under
    /// the water (`ATTR_WATER` above 0). Without either, the units' SUB
    /// variants draw what the plain ones do.
    pub overlay_rows: u32,
    pub submerged_rows: u32,
    /// Another after every [`Self::build`] and [`Self::rows`], whichever feed's:
    /// the uploads of the rows follow it.
    pub revision: u64,
}

fn revision() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static LAST: AtomicU64 = AtomicU64::new(0);
    LAST.fetch_add(1, Ordering::Relaxed) + 1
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
    /// ascending by entity; `bones` ascending by unit and bone), at most
    /// the capacity. `whole`: the table was made again (it holds zeros):
    /// every posed cell is written.
    pub fn build(&mut self, tick: u64, observer: u32, rows: &[Row<'_>], bones: &[BoneRow<'_>], whole: bool) {
        self.radars.clear();
        self.radars.extend(rows.iter().filter_map(|r| {
            let radius = r.radar.filter(|&m| m > 0.0 && shown(observer, r) == Shown::Own)?;
            Some(Radar {
                entity: r.entity,
                pos: r.pos,
                radius,
            })
        }));
        let rows = &rows[..rows.len().min(self.shape.capacity as usize)];
        let looks = self.shape.looks;
        self.revision = revision();
        self.tick = tick;
        self.observer = observer;
        self.entities.clear();
        self.shown.clear();
        self.allies.clear();
        self.dying.clear();
        self.ground.clear();
        self.lift.clear();
        self.fliers.clear();
        // The columns sized once and written by row (not a push per
        // column and row).
        for c in &mut self.columns {
            c.clear();
            c.resize(rows.len(), 0);
        }
        let mut posed = Vec::new();
        // Bones are by unit and rows by entity: one cursor walks both.
        let mut b = 0;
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
                r.upright.unwrap_or(0.0).to_bits(),
                r.air.map_or(0.0, |a| a.height).to_bits(),
                r.air.map_or(0.0, |a| a.prev).to_bits(),
            ];
            for (column, word) in self.columns.iter_mut().zip(words) {
                column[i] = word;
            }
            self.entities.push(r.entity);
            self.shown.push(shown);
            self.allies.push(r.ally);
            self.dying.push(r.dead);
            self.ground.push(r.ground.unwrap_or(f32::NAN));
            self.lift.push(r.air.map_or(0.0, |a| (a.height - a.under).max(0.0)));
            if let Shown::Own | Shown::Seen = shown
                && let (Some(air), Some(layers)) = (r.air, r.layers)
            {
                let (row, model, burn) = (i as u32, layers.model, air.burn);
                self.fliers.push(Flier { row, model, burn });
            }
            let model = self.shape.models.get(class as usize).copied().flatten();
            if let (Some(m), Some(layers)) = (model, r.layers)
                && m.bones > 0
                && m.posed != 0
                && layers.model == m.posed
            {
                while b < bones.len() && bones[b].unit < r.entity {
                    b += 1;
                }
                let first = b;
                while b < bones.len() && bones[b].unit == r.entity {
                    b += 1;
                }
                let custom = &bones[first..b];
                if custom.is_empty() && layers.layer.iter().all(|l| l.clip == 0) {
                    continue;
                }
                let lights = self.shape.class_lights.get(class as usize).is_some_and(|&n| n > 0);
                posed.push((
                    i,
                    Unit {
                        key: r.entity,
                        model: m.posed,
                        layers,
                        custom,
                        lights,
                    },
                ));
            }
        }
        let units: Vec<Unit<'_>> = posed.iter().map(|p| p.1).collect();
        let mut poses = Vec::new();
        self.poser
            .pose(&self.shape, &units, whole, &mut poses, &mut self.at, &mut self.cells);
        for ((row, _), pose) in posed.iter().zip(poses) {
            self.columns[ATTR_POSE][*row] = pose;
        }
    }

    /// Whether `entity` has a row and is dying.
    pub fn is_dying(&self, entity: u64) -> bool {
        let row = self.entities.binary_search(&entity);
        row.is_ok_and(|k| self.dying[k])
    }

    pub fn len(&self) -> usize {
        self.entities.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entities.is_empty()
    }

    /// Each row's palette offset (its model's rest palette, or a range of
    /// its own when it is posed) and the model lights' offsets (`refract`:
    /// rows neither own nor seen bring none), and how many rows the water
    /// (`water`, its level) is over.
    pub fn rows(&mut self, refract: bool, water: Option<f32>) {
        let capacity = self.shape.capacity as usize;
        let rows = self.len();
        self.revision = revision();
        self.row_words.clear();
        self.row_words.resize(capacity, 0);
        self.light_offsets.clear();
        self.light_offsets.resize(capacity, 0);
        let (mut range, mut jobs, mut lights) = (self.shape.ranges, 0u32, 0u32);
        (self.overlay_rows, self.submerged_rows) = (0, 0);
        for r in 0..rows {
            if r < capacity {
                self.overlay_rows += u32::from(self.columns[ATTR_VIEW][r] == Shown::Ghost as u32);
                // Under its surface, or on the bed with the water about it.
                // (One afloat stands at the water's level.)
                let wades = water.is_some_and(|level| self.ground.get(r).is_some_and(|&y| y < level - 0.05));
                self.submerged_rows += u32::from(wades || f32::from_bits(self.columns[ATTR_WATER][r]) > 0.0);
            }
            let class = (self.columns[ATTR_CLASS][r] as usize).min(MAX_CLASSES - 1);
            let n = self.shape.class_lights.get(class).copied().unwrap_or(0);
            if n > 0 && (!refract || self.columns[ATTR_VIEW][r] <= VIEW_SEEN) {
                self.light_offsets[r] = lights;
                lights = lights.saturating_add(n);
            }
            let Some(m) = self.shape.models.get(class).copied().flatten() else {
                continue;
            };
            self.row_words[r] = match m.bones > 0 && self.columns[ATTR_POSE][r] != NO_POSE {
                true => {
                    jobs += 1;
                    range += m.joints;
                    range - m.joints
                }
                false => m.palette_offset,
            };
        }
        self.jobs = jobs;
        self.lights = lights;
    }
}

/// A posed unit this tick.
#[derive(Clone, Copy)]
struct Unit<'a> {
    key: u64,
    model: u64,
    layers: &'a Layers,
    /// Its custom bone rows, ascending by bone.
    custom: &'a [BoneRow<'a>],
    lights: bool,
}

/// The animation table as the module wrote it, and whose slot and record
/// is whose.
#[derive(Default)]
pub struct Poser {
    /// The slot size the table was written with.
    slot_cells: usize,
    /// Units posed at the last tick, ascending by key: (key, model, slot).
    units: Vec<(u64, u64, u32)>,
    slots: usize,
    free: Vec<u32>,
    /// The slots' cells as written.
    table: Vec<Cell>,
    /// Per slot: the `Layers` its layer cells were written from, and whether
    /// its bone map names a record.
    layers: Vec<Layers>,
    mapped: Vec<bool>,
    /// Per slot, per record: free when the table was made again, so its
    /// cells there are not those written: the next to take it writes all.
    lost: Vec<bool>,
    lost_records: Vec<bool>,
    /// Custom bones with a record, ascending: ((unit, bone), record).
    records: Vec<((u64, u16), u32)>,
    pool_len: u32,
    pool_free: Vec<u32>,
    /// The records' cells as written, and the `BoneAnim` each was written
    /// from.
    pool: Vec<Cell>,
    anims: Vec<BoneAnim>,
    /// A bone map being made.
    map: Vec<Cell>,
}

impl Poser {
    /// Pack `units` (ascending by key): each one's `pose` into `poses` (in
    /// order), the cells that changed into `at`/`cells` (cleared first);
    /// `whole`: every posed unit's cells.
    fn pose(
        &mut self,
        shape: &Shape,
        units: &[Unit<'_>],
        whole: bool,
        poses: &mut Vec<u32>,
        at: &mut Vec<u32>,
        cells: &mut Vec<Cell>,
    ) {
        at.clear();
        cells.clear();
        poses.clear();
        let size = shape.slot_cells();
        if size != self.slot_cells {
            *self = Poser {
                slot_cells: size,
                ..Poser::default()
            };
        }
        if size == 0 {
            poses.resize(units.len(), NO_POSE);
            return;
        }
        let fs = shape.frame_seconds();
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
        // The custom bones each unit shows: per bone the record
        // `ae_sdk::anim::Bones::find` takes (a live one over a released).
        let mut want: Vec<((u64, u16), &BoneAnim)> = Vec::new();
        for u in units {
            for b in u.custom {
                match want.last_mut() {
                    Some((k, a)) if *k == (u.key, b.bone) => {
                        if a.is_released() && !b.anim.is_released() {
                            *a = b.anim;
                        }
                    }
                    _ => want.push(((u.key, b.bone), b.anim)),
                }
            }
        }
        // Bones that stay keep their records (`taken`: those that do not).
        let mut record = vec![None; want.len()];
        let mut taken = vec![false; want.len()];
        let mut j = 0;
        for &(key, r) in &self.records {
            while j < want.len() && want[j].0 < key {
                j += 1;
            }
            match want.get(j) {
                Some(w) if w.0 == key => record[j] = Some(r),
                _ => self.pool_free.push(r),
            }
        }
        self.records.clear();
        let capacity = shape.records() as u32;
        for ((w, r), taken) in want.iter().zip(&mut record).zip(&mut taken) {
            if r.is_none() {
                *r = self.pool_free.pop().or_else(|| {
                    (self.pool_len < capacity).then(|| {
                        self.pool_len += 1;
                        self.pool_len - 1
                    })
                });
                *taken = true;
            }
            if let Some(r) = *r {
                self.records.push((w.0, r));
            }
        }
        self.pool.resize(self.pool_len as usize * RECORD_CELLS, [0; 4]);
        self.anims.resize(self.pool_len as usize, BoneAnim::default());
        self.lost_records.resize(self.pool_len as usize, false);
        if whole {
            self.lost_records.fill(true);
        }
        let pool_at = shape.pool();
        for (((_, a), r), taken) in want.iter().zip(&record).zip(&taken) {
            let Some(r) = *r else { continue };
            // A bone that keeps its record and its `BoneAnim` keeps its
            // cells (no profile solved again).
            if !whole && !taken && same_words(&self.anims[r as usize], *a) {
                continue;
            }
            self.anims[r as usize] = **a;
            let base = r as usize * RECORD_CELLS;
            let new = record_cells(a, fs);
            let whole = std::mem::take(&mut self.lost_records[r as usize]) || whole;
            write(
                &mut self.pool[base..base + RECORD_CELLS],
                &new,
                pool_at + base,
                whole,
                at,
                cells,
            );
        }
        self.units.clear();
        if whole {
            self.lost.fill(true);
        }
        let map_at = pose::LAYERS * pose::LAYER_CELLS;
        self.map.clear();
        self.map.resize(size - map_at, [0; 4]);
        let mut w = 0;
        for (u, kept) in units.iter().zip(kept) {
            let slot = match kept {
                Some(slot) => slot,
                None => self.take_slot(),
            };
            self.units.push((u.key, u.model, slot));
            let s = slot as usize;
            let base = s * size;
            let whole = std::mem::take(&mut self.lost[s]) || whole;
            // A unit that keeps its slot and its `Layers` keeps its layer
            // cells (most units, most ticks).
            if whole || kept.is_none() || !same_words(&self.layers[s], u.layers) {
                self.layers[s] = *u.layers;
                for (l, layer) in u.layers.layer.iter().enumerate().take(LAYERS) {
                    let c = pose::layer_cells(
                        layer.anchor,
                        layer.w_anchor,
                        layer.start_at,
                        layer.speed,
                        [layer.w_from, layer.w_to, layer.w_seconds],
                        layer.clip,
                        layer.mode,
                        layer.kind,
                    );
                    let at_l = base + pose::LAYER_CELLS * l;
                    write(
                        &mut self.table[at_l..at_l + pose::LAYER_CELLS],
                        &c,
                        at_l,
                        whole,
                        at,
                        cells,
                    );
                }
            }
            // The bone map, when it names a record now or did before (else
            // it stays all NO_RECORD).
            let first = w;
            while w < want.len() && want[w].0.0 == u.key {
                w += 1;
            }
            let named = record[first..w].iter().any(Option::is_some);
            if whole || kept.is_none() || named || self.mapped[s] {
                self.map.fill([NO_RECORD | NO_RECORD << 16; 4]);
                for k in first..w {
                    let bone = want[k].0.1 as usize;
                    if let (Some(r), Some(cell)) = (record[k], self.map.get_mut(bone / 8)) {
                        let word = &mut cell[(bone % 8) / 2];
                        let shift = 16 * (bone % 2);
                        *word = (*word & !(0xffff << shift)) | r << shift;
                    }
                }
                let m = base + map_at;
                write(&mut self.table[m..base + size], &self.map, m, whole, at, cells);
                self.mapped[s] = named;
            }
            poses.push(base as u32 | if u.lights { POSE_ALWAYS } else { 0 });
        }
    }

    fn take_slot(&mut self) -> u32 {
        if let Some(slot) = self.free.pop() {
            return slot;
        }
        self.slots += 1;
        self.table.resize(self.slots * self.slot_cells, [0; 4]);
        self.layers.resize(self.slots, Layers::new(0));
        self.mapped.resize(self.slots, false);
        self.lost.resize(self.slots, false);
        (self.slots - 1) as u32
    }
}

// `Layers` and `BoneAnim` have no implicit padding (their pads are fields),
// so [`same_words`] reads only initialised bytes.
const _: () = assert!(size_of::<Layers>() == 8 + LAYERS * (2 * 8 + 5 * 4 + 2 * 2 + 3 + 5));
const _: () = assert!(size_of::<Segment>() == 8 + 4 * 4 + 3 * 4 + 5 * 4 + 2 + 6);
const _: () = assert!(size_of::<BoneAnim>() == 3 * size_of::<Segment>() + 8 + 4 * 4);

/// Two values alike, word by word (not `memcmp`, see [`same_cell`]). `T`
/// is plain data with no implicit padding and a size a multiple of 4.
#[inline]
fn same_words<T: Copy>(a: &T, b: &T) -> bool {
    const { assert!(size_of::<T>().is_multiple_of(4) && align_of::<T>() >= 4) };
    let n = size_of::<T>() / 4;
    // SAFETY: `T`'s bytes are all initialised (no implicit padding: the
    // asserts above) and it is aligned for u32.
    let (a, b) = unsafe {
        (
            std::slice::from_raw_parts((a as *const T).cast::<u32>(), n),
            std::slice::from_raw_parts((b as *const T).cast::<u32>(), n),
        )
    };
    a.iter().zip(b).fold(0, |d, (x, y)| d | (x ^ y)) == 0
}

/// Two cells alike. Cells are compared word by word, never as slices:
/// slice equality calls `memcmp`, which in a WASM module is wasi-libc's
/// byte loop (it was a third of the module's frame at 16,655 posed units).
#[inline]
fn same_cell(a: &Cell, b: &Cell) -> bool {
    (a[0] ^ b[0]) | (a[1] ^ b[1]) | (a[2] ^ b[2]) | (a[3] ^ b[3]) == 0
}

/// Write `new` over `old` (table cells from `first`), each cell that
/// changed (every one with `whole`) into `at`/`cells`.
fn write(old: &mut [Cell], new: &[Cell], first: usize, whole: bool, at: &mut Vec<u32>, cells: &mut Vec<Cell>) {
    for (k, (cell, new)) in old.iter_mut().zip(new).enumerate() {
        if whole || !same_cell(cell, new) {
            *cell = *new;
            at.push((first + k) as u32);
            cells.push(*new);
        }
    }
}

/// A segment as the GPU reads it, its speed profile solved.
pub fn channel(s: &Segment, frame_seconds: f32) -> Channel {
    let plan = s.profile().plan();
    let endless = s.is_endless();
    let kind = match (s.kind, endless) {
        (segment_kind::NONE, _) => segment_kind::NONE,
        (_, true) => segment_kind::SPIN,
        (segment_kind::SPIN, false) => segment_kind::TURN,
        (k, false) => k,
    };
    let end = match endless || kind == segment_kind::NONE {
        true => u32::MAX,
        false => {
            let end = motion::frame_after(s.anchor, plan.duration(), frame_seconds);
            end.saturating_sub(s.anchor).min(i32::MAX as u64) as u32
        }
    };
    Channel {
        anchor: s.anchor,
        kind,
        end,
        length: s.length,
        start: s.start,
        dir: s.dir,
        v0: plan.v0,
        peak: plan.peak,
        a1: plan.a1,
        t1: plan.t1,
        d1: plan.d1,
        t2: plan.t2,
        d2: plan.d2,
        a3: plan.a3,
        t3: plan.t3,
    }
}

/// A custom bone's record cells.
pub fn record_cells(a: &BoneAnim, frame_seconds: f32) -> [Cell; RECORD_CELLS] {
    let channels = [
        channel(&a.rotation, frame_seconds),
        channel(&a.translation, frame_seconds),
        channel(&a.scale, frame_seconds),
    ];
    pose::record_cells(&channels, a.is_released(), (a.fade_anchor, a.w_from, a.w_to, a.fade))
}

/// The ids of a component and of its previous tick's shadow.
pub fn ids<C: ae_sdk::Component>() -> (u64, u64) {
    let id = ae_sdk::abi::name_id(C::NAME);
    (C::ID, ae_sdk::abi::name_id_from(id, ".prev"))
}

/// The rows of R as the last [`ae_render_sdk::world::acquire`] left it,
/// ascending by entity. The references stay valid until the next acquire.
pub fn read() -> (Vec<Row<'static>>, Vec<BoneRow<'static>>) {
    use ae_render_sdk::world::Query;
    use ae_sdk::Component;
    use ae_sdk::nav::Ground;
    use ae_sdk::nav::{Body, Sensor, Team};
    use ae_sdk::water::Dive;
    use ae_skirmish_components::{Airframe, Aloft, Ghost, Health, Look, Upright, Volume, aloft as state};

    let (position, position_prev) = ids::<Position>();
    let (orientation, orientation_prev) = ids::<Orientation>();
    let (aloft, aloft_prev) = ids::<Aloft>();
    let chunks = Query::new(&[position, position_prev, Team::ID]).chunks();
    // Sized once: pushed one by one, the rows were copied at each growth.
    let mut rows = Vec::with_capacity(chunks.iter().map(|c| c.entities().len()).sum());
    // Each chunk's first row in `rows`, by the address of its entity ids.
    // A chunk is one page of one archetype, and its ids are the same
    // column whichever query finds it, so each optional component's chunks
    // find their rows by it (no per-row search).
    let mut firsts: Vec<(usize, usize)> = Vec::with_capacity(chunks.len());
    for chunk in chunks {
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
                layers: None,
                depth: None,
                upright: None,
                ground: None,
                volume: None,
                air: None,
                ghost: false,
                dead: false,
                radar: None,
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
    each(&[Sensor::ID], &mut |r, c, k| {
        let s = unsafe { c.column::<Sensor>(0) }[k];
        r.radar = Some(s.radar);
    });
    each(&[Look::ID], &mut |r, c, k| {
        r.look = Some(unsafe { c.column::<Look>(0) }[k].class)
    });
    each(&[orientation, orientation_prev], &mut |r, c, k| {
        let (now, prev) = unsafe { (c.column::<Orientation>(0), c.column::<Orientation>(1)) };
        r.rot = Some((now[k].rot, prev[k].rot));
    });
    each(&[Layers::ID], &mut |r, c, k| {
        let layers: &'static [Layers] = unsafe { std::mem::transmute(c.column::<Layers>(0)) };
        r.layers = Some(&layers[k]);
    });
    each(&[Dive::ID], &mut |r, c, k| {
        r.depth = Some(unsafe { c.column::<Dive>(0) }[k].depth)
    });
    each(&[Upright::ID], &mut |r, c, k| {
        r.upright = Some(unsafe { c.column::<Upright>(0) }[k].u)
    });
    each(&[Ground::ID], &mut |r, c, k| {
        r.ground = Some(unsafe { c.column::<Ground>(0) }[k].y)
    });
    each(&[Volume::ID], &mut |r, c, k| {
        r.volume = Some(unsafe { c.column::<Volume>(0) }[k])
    });
    each(&[aloft, aloft_prev], &mut |r, c, k| {
        let (now, prev) = unsafe { (c.column::<Aloft>(0)[k], c.column::<Aloft>(1)[k]) };
        // (One made this tick was nowhere before.)
        r.air = (now.height != 0.0).then_some(Air {
            height: now.height,
            prev: if prev.height != 0.0 { prev.height } else { now.height },
            under: now.ground,
            burn: 0.0,
        });
    });
    each(&[aloft, aloft_prev, Airframe::ID], &mut |r, c, k| {
        let (now, prev) = unsafe { (c.column::<Aloft>(0)[k], c.column::<Aloft>(1)[k]) };
        let frame = unsafe { c.column::<Airframe>(2) }[k];
        if let Some(air) = r.air.as_mut().filter(|_| now.state == state::FLIES) {
            // (Its orientation is read above.)
            let rot = r.rot.map_or(IDENTITY, |(now, _)| now);
            let nose = Orientation { rot }.to_world([1.0, 0.0, 0.0]);
            air.burn = frame.burn(&prev, &now, nose, 1.0 / crate::TICKS_PER_SECOND as f32);
        }
    });
    each(&[Ghost::ID], &mut |r, _, _| r.ghost = true);
    each(&[Health::ID], &mut |r, c, k| {
        r.dead = unsafe { c.column::<Health>(0) }[k].hp == 0
    });
    // In entity order: the keys sorted, then the rows gathered (cheaper
    // than sorting the rows themselves).
    let mut order: Vec<(u64, u32)> = rows.iter().enumerate().map(|(i, r)| (r.entity, i as u32)).collect();
    // Stable: it finds the ascending runs each chunk gives (an unstable
    // sort took about twice as long in a battle).
    order.sort();
    let rows = order.iter().map(|&(_, i)| rows[i as usize]).collect();
    // The custom bones, each with its unit (its parent in R), by unit and
    // bone.
    let mut bones = Vec::new();
    let mut ids = Vec::new();
    for chunk in Query::new(&[BoneId::ID, BoneAnim::ID]).chunks() {
        // SAFETY: the columns hold these components until the next acquire.
        let (id, anim): (&[BoneId], &'static [BoneAnim]) = unsafe {
            (
                chunk.column::<BoneId>(0),
                std::mem::transmute::<&[BoneAnim], &'static [BoneAnim]>(chunk.column::<BoneAnim>(1)),
            )
        };
        ids.extend_from_slice(chunk.entities());
        for k in 0..chunk.rows {
            bones.push(BoneRow {
                unit: 0,
                bone: id[k].bone,
                anim: &anim[k],
            });
        }
    }
    for (b, unit) in bones.iter_mut().zip(ae_render_sdk::world::parents(&ids)) {
        b.unit = unit;
    }
    bones.retain(|b| b.unit != 0);
    // Unstable: a bone's live and released rows merge by value (`pose`).
    bones.sort_unstable_by_key(|b| (b.unit, b.bone));
    (rows, bones)
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use ae_sdk::anim::{Layer, bone_flags};

    fn shape() -> Shape {
        let model = ClassModel {
            palette_offset: 3,
            bones: 10,
            joints: 5,
            posed: 77,
        };
        Shape {
            capacity: 8,
            looks: 2,
            models: vec![Some(model), None, Some(model), None, None],
            class_lights: vec![2, 0, 2, 0, 0],
            ranges: 100,
            tick_hz: 30,
        }
    }

    fn layers(anchor: u64) -> Layers {
        let mut l = Layers::new(77);
        l.layer[0] = Layer {
            anchor,
            clip: 1,
            speed: 1.0,
            w_to: 1.0,
            ..Layer::default()
        };
        l
    }

    fn row(entity: u64, ally: u32, look: Option<u32>, layers: Option<&Layers>) -> Row<'_> {
        Row {
            entity,
            pos: [entity as f32, 1.0],
            prev: [entity as f32 - 0.5, 1.0],
            ally,
            radius: look.map(|_| 2.0),
            look,
            rot: None,
            layers,
            depth: None,
            upright: None,
            ground: None,
            volume: None,
            air: None,
            ghost: false,
            dead: false,
            radar: None,
        }
    }

    /// The feed of one aircraft of `model` 70 m over the origin, its body 5 m
    /// in radius, turned by `rot`, its engine at `burn`.
    pub fn aircraft(model: &str, burn: f32, rot: [f32; 4]) -> Feed {
        let layers = Layers::new(ae_sdk::abi::name_id(model));
        let air = Air {
            height: 70.0,
            prev: 70.0,
            under: 0.0,
            burn,
        };
        let flier = Row {
            pos: [0.0; 2],
            prev: [0.0; 2],
            radius: Some(5.0),
            rot: Some((rot, rot)),
            air: Some(air),
            ..row(7, 0, Some(1), Some(&layers))
        };
        let mut f = Feed::new(shape());
        f.build(5, 0, &[flier], &[], false);
        f
    }

    /// Those in sight, whether they live or fall: no blip, and none where one was
    /// last seen.
    #[test]
    fn the_fliers_are_the_aircraft_in_sight() {
        let f = aircraft("jet", 0.5, IDENTITY);
        let jet = ae_sdk::abi::name_id("jet");
        assert_eq!(
            f.fliers,
            [Flier {
                row: 0,
                model: jet,
                burn: 0.5
            }]
        );
        let layers = Layers::new(jet);
        let air = Air {
            height: 70.0,
            prev: 70.0,
            under: 0.0,
            burn: 0.5,
        };
        let one = |ally, look| Row {
            air: Some(air),
            ..row(7, ally, look, Some(&layers))
        };
        let count = |r: Row<'_>| {
            let mut f = Feed::new(shape());
            f.build(5, 0, &[r], &[], false);
            f.fliers.len()
        };
        assert_eq!(count(one(1, Some(1))), 1, "another side's, seen");
        assert_eq!(count(one(1, None)), 0, "a blip");
        let (dead, ghost) = (one(0, Some(1)), one(1, Some(1)));
        assert_eq!(count(Row { dead: true, ..dead }), 1, "it falls");
        assert_eq!(count(Row { ghost: true, ..ghost }), 0);
    }

    #[test]
    fn rows_take_their_state_and_class_from_the_observer() {
        let mut f = Feed::new(shape());
        let rows = [
            row(1, 0, Some(1), None),
            row(2, 1, Some(1), None),
            row(3, 1, None, None),
        ];
        f.build(5, 0, &rows, &[], false);
        assert_eq!(f.shown, [Shown::Own, Shown::Seen, Shown::Blip]);
        assert_eq!(f.columns[ATTR_CLASS], [1, 3, 4], "own look, seen look, blip");
        assert_eq!(f.columns[ATTR_RADIUS][2], BLIP_RADIUS.to_bits());
        assert_eq!(f.columns[ATTR_PREV_X][0], 0.5f32.to_bits());
        f.rows(true, None);
        assert_eq!(
            (f.overlay_rows, f.submerged_rows),
            (0, 0),
            "the blip is a dot (`radar.rs`)"
        );
        f.columns[ATTR_WATER][0] = 2.5f32.to_bits();
        f.rows(true, None);
        assert_eq!(f.submerged_rows, 1, "a row under the water");
        // Two more on the ground: one on the bed, one on the land.
        (f.ground[1], f.ground[2]) = (4.0, 11.0);
        f.rows(true, Some(10.0));
        assert_eq!(f.submerged_rows, 2, "and one that walks the bed");
        f.build(5, SPECTATOR, &rows, &[], false);
        assert_eq!(f.shown, [Shown::Own; 3], "a spectator owns every row");
        assert_eq!(f.columns[ATTR_CLASS], [1, 1, 0]);
        f.rows(true, None);
        assert_eq!(
            (f.overlay_rows, f.submerged_rows),
            (0, 0),
            "nothing for the SUB variants"
        );
    }

    #[test]
    fn poses_write_only_what_changed() {
        let mut f = Feed::new(shape());
        let size = f.shape.slot_cells() as u32;
        assert_eq!(size, 8 + 2, "four layers and a map of ten bones");
        let a = layers(3);
        // A new unit: its slot's cells that are not zero (as the table
        // holds them): layer 0 and the bone map.
        f.build(10, 0, &[row(4, 0, Some(0), Some(&a))], &[], false);
        assert_eq!(f.columns[ATTR_POSE][0], POSE_ALWAYS, "slot 0; its class has lights");
        assert_eq!(f.at, [0, 1, 8, 9]);
        // Playing on: closed forms of time, nothing to write.
        f.build(11, 0, &[row(4, 0, Some(0), Some(&a))], &[], false);
        assert!(f.at.is_empty(), "nothing to write: {:?}", f.at);
        // A command: the layer's cells only.
        let b = layers(11);
        f.build(12, 0, &[row(4, 0, Some(0), Some(&b))], &[], false);
        assert_eq!(f.at, [0], "layer 0's anchor cell");
        // The table made again: every cell of the slot.
        f.build(13, 0, &[row(4, 0, Some(0), Some(&b))], &[], true);
        assert_eq!(f.at.len(), size as usize);
        // A custom bone: its record in the pool, and the bone map.
        let mut head = BoneAnim::default();
        head.rotation.kind = segment_kind::TURN;
        head.rotation.anchor = 12;
        let bones = [BoneRow {
            unit: 4,
            bone: 9,
            anim: &head,
        }];
        f.build(14, 0, &[row(4, 0, Some(0), Some(&b))], &bones, false);
        let pool = f.shape.pool() as u32;
        assert!(f.at.contains(&(8 + 1)), "the map's cell of bone 9");
        assert!(f.at.iter().any(|&at| at >= pool), "the record");
        assert_eq!(f.poser.table[8 + 1][0] >> 16, 0, "bone 9 takes record 0");
        // A released record and a live one of the same bone: the live one.
        let mut old = head;
        old.flags = bone_flags::RELEASED;
        let mut live = head;
        live.rotation.anchor = 13;
        let both = [
            BoneRow {
                unit: 4,
                bone: 9,
                anim: &old,
            },
            BoneRow {
                unit: 4,
                bone: 9,
                anim: &live,
            },
        ];
        f.build(15, 0, &[row(4, 0, Some(0), Some(&b))], &both, false);
        assert_eq!(f.at, [pool], "the live record over the same slot: its anchor cell");
        // Nothing changed: the bone keeps its record and cells.
        f.build(16, 0, &[row(4, 0, Some(0), Some(&b))], &both, false);
        assert!(f.at.is_empty(), "nothing to write: {:?}", f.at);
        // The bone gone: the map's cell back to no record, then nothing.
        f.build(17, 0, &[row(4, 0, Some(0), Some(&b))], &[], false);
        assert_eq!(f.at, [8 + 1], "the map's cell of bone 9");
        assert_eq!(f.poser.table[8 + 1][0] >> 16, NO_RECORD);
        f.build(18, 0, &[row(4, 0, Some(0), Some(&b))], &[], false);
        assert!(f.at.is_empty(), "nothing to write: {:?}", f.at);
        // A unit of a class without a model, naming another model, or with
        // nothing playing is at rest.
        let other = Layers::new(5);
        let idle = Layers::new(77);
        f.build(
            19,
            0,
            &[
                row(4, 0, Some(1), Some(&b)),
                row(6, 0, Some(0), Some(&other)),
                row(7, 0, Some(0), Some(&idle)),
            ],
            &[],
            false,
        );
        assert_eq!(f.columns[ATTR_POSE], [NO_POSE, NO_POSE, NO_POSE]);
    }

    /// The table as the GPU holds it: `at`/`cells` applied to it.
    fn apply(table: &mut [Cell], f: &Feed) {
        for (&at, &cell) in f.at.iter().zip(&f.cells) {
            table[at as usize] = cell;
        }
    }

    #[test]
    fn a_slot_freed_before_the_table_was_made_again_is_written_when_taken() {
        let mut f = Feed::new(shape());
        let a = layers(3);
        let mut head = BoneAnim::default();
        head.rotation.kind = segment_kind::TURN;
        head.rotation.anchor = 12;
        let bone = |unit| BoneRow {
            unit,
            bone: 9,
            anim: &head,
        };
        let mut gpu = vec![[0; 4]; f.shape.table_cells()];
        f.build(10, 0, &[row(4, 0, Some(0), Some(&a))], &[bone(4)], false);
        apply(&mut gpu, &f);
        let whole = gpu.clone();
        // Unit 4 is gone, and the table is made again (zeros).
        f.build(11, 0, &[], &[], true);
        gpu.fill([0; 4]);
        apply(&mut gpu, &f);
        // Unit 5 takes its slot and record, with the same animation.
        f.build(12, 0, &[row(5, 0, Some(0), Some(&a))], &[bone(5)], false);
        apply(&mut gpu, &f);
        assert!(gpu == whole, "the GPU's table holds unit 5's cells");
    }

    #[test]
    fn posed_rows_get_palette_ranges() {
        let mut f = Feed::new(shape());
        let a = layers(0);
        let rows = [
            row(1, 0, Some(0), Some(&a)),
            row(2, 0, Some(0), None),
            row(3, 1, None, None),
        ];
        f.build(3, 0, &rows, &[], false);
        f.rows(false, None);
        assert_eq!(f.jobs, 1);
        assert_eq!(&f.row_words[..3], &[100, 3, 0], "a range, the rest palette, no model");
        assert_eq!(f.lights, 4, "two lights a modelled row");
        assert_eq!(&f.light_offsets[..2], &[0, 2]);
        f.rows(true, None);
        assert_eq!(f.lights, 4, "own rows keep their lights under refraction");
    }
}
