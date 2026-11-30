//! Units as the engine hands them to the scene module: an instance stream
//! (one row per unit, a fixed set of 4-byte attributes) and the models the
//! classes are drawn with. The module culls, poses and draws them
//! (`render/skirmish/src/units.rs`).
//!
//! * [`InstanceStream`] is the render side's whole view of the units: the
//!   attributes in [`ATTRIBUTES`], column by column. Whoever feeds it maps
//!   its own fields onto them (today the client, from an end-of-tick
//!   capture of the sim's `Body` and `NavAgent` columns), so the renderer
//!   never sees the sim.
//! * [`UnitFeed`] holds the latest stream. The producer swaps in a new one
//!   after each tick; the render thread takes whatever is latest at the
//!   start of a frame, so neither waits for the other. It also keeps the
//!   animation table writes the streams carry ([`AnimWrites`]) until the
//!   renderer takes them, each cell once (its newest value) however many
//!   streams passed; a renderer that missed writes asks the producer for
//!   its whole table.
//! * Positions and rotations are interpolated between the previous and the
//!   latest tick (`prev_x/prev_y` → `x/y`, `prev_rot` → `rot`) by the time
//!   since the stream was published; the module does it on the GPU.

use std::sync::{Arc, Mutex};
use std::time::Instant;

/// The attributes of an instance stream, in column order. Positions are on
/// the ground plane in world units (the nav world's x and y; render world
/// x and z); `rot` is the unit's rotation from its frame (forward +x, up
/// +y, right +z) to the world's, a quaternion (x, y, z, w; need not be
/// normalised, zero: the identity), and `prev_rot` the previous tick's,
/// which the shaders slerp to `rot` by the frame's interpolation alpha;
/// `class` is a `u32` indexing [`UnitsSetup::classes`]. `pose` (a `u32`)
/// is where a unit with a model finds its two animation records in the
/// animation table (what the streams' [`InstanceStream::anim`] wrote; see
/// [`RECORD_CELLS`]), with [`POSE_MANUAL`] set when either record shows a
/// manual joint, or [`NO_POSE`] for the rest pose. `water` is depth in
/// metres below the surface (zero on land or at the surface). `view` is
/// the `u32` observer state: Own=0, Seen=1, Blip=2, Ghost=3. Unfiltered
/// streams use Own. All attributes other than `class`, `pose` and `view`
/// are `f32`.
pub const ATTRIBUTES: [&str; 17] = [
    "x",
    "y",
    "prev_x",
    "prev_y",
    "rot_x",
    "rot_y",
    "rot_z",
    "rot_w",
    "prev_rot_x",
    "prev_rot_y",
    "prev_rot_z",
    "prev_rot_w",
    "radius",
    "class",
    "pose",
    "water",
    "view",
];
pub const ATTRIBUTE_COUNT: usize = ATTRIBUTES.len();
/// The position's columns (`x`, `y`), the previous tick's (`prev_x`,
/// `prev_y`), the rotation's (`rot_x` .. `rot_w`), the previous tick's
/// (`prev_rot_x` .. `prev_rot_w`), and the `radius` column.
pub const ATTR_X: usize = 0;
pub const ATTR_Y: usize = 1;
pub const ATTR_PREV_X: usize = 2;
pub const ATTR_PREV_Y: usize = 3;
pub const ATTR_ROT_X: usize = 4;
pub const ATTR_PREV_ROT_X: usize = 8;
pub const ATTR_RADIUS: usize = 12;
/// The `class` attribute's column.
pub const ATTR_CLASS: usize = 13;
/// The `pose` attribute's column.
pub const ATTR_POSE: usize = 14;
/// The `water` attribute's column.
pub const ATTR_WATER: usize = 15;
/// The `view` attribute's column.
pub const ATTR_VIEW: usize = 16;
/// The highest `view` state whose position is current (Own=0, Seen=1).
/// `units_common.glsl`'s `eligible` accepts the states up to it.
pub const VIEW_SEEN: u32 = 1;
/// The `pose` of a unit drawn at its model's rest pose.
pub const NO_POSE: u32 = u32::MAX;
/// Set in a `pose` other than [`NO_POSE`] when either of the unit's
/// records shows a manual joint: the cull takes the sphere covering any
/// turn (`models::turned_sphere`) from it, not from the table. The rest
/// is the first record's cell ([`pose_cell`]); a table never reaches
/// `1 << 31` cells.
pub const POSE_MANUAL: u32 = 1 << 31;

/// The first record cell of `pose` (not [`NO_POSE`]), without
/// [`POSE_MANUAL`].
pub const fn pose_cell(pose: u32) -> u32 {
    pose & !POSE_MANUAL
}

/// A cell of the animation table: four 32-bit words (a vec4 on the GPU).
pub type Cell = [u32; 4];

/// Cells of one animation record: what a unit's model does at a tick, as
/// the pose needs it (its `ae_model::anim::Channels` less what only moves
/// them on). A posed unit has two from its `pose`, each stamped with its
/// tick; it is drawn between their poses at the drawn tick (`tick - 1 +
/// alpha`; before the older or past the newer, at that one). The cells
/// (`shaders/units_pose.comp` reads them):
/// * 0: (tick, manual entries shown `n`, bit mask of instant manual entries, 0);
/// * 1..=4: per layer (clip `| mask << 16`, mode `| kind << 8`, weight,
///   phase), floats as their bits; clip 0 is an empty layer;
/// * 5, 6: per manual entry `k < n` word `k`: bone `| kind << 16`;
/// * 7..=14: per manual entry `k < n` its value (a quaternion, or xyz).
///
/// The entries are the channels' that show (not empty, not waiting for
/// their start: `Manual::shows`), in order.
pub const RECORD_CELLS: usize = 15;
/// Cells of a posed unit's two records.
pub const POSE_CELLS: usize = 2 * RECORD_CELLS;
/// Classes with their own colour; higher class ids use the last one.
pub const MAX_CLASSES: usize = 16;

/// One snapshot of the units.
#[derive(Clone, Debug)]
pub struct InstanceStream {
    /// The sim tick it shows.
    pub tick: u64,
    /// When it was published: interpolation runs from `prev` to the latest
    /// position over the `tick_seconds` after this.
    pub published: Instant,
    /// Length of a tick in wall time (the sim's tick over its speed); 0
    /// shows the latest positions only.
    pub tick_seconds: f32,
    /// Sim time of a tick, whatever the sim's speed (effects follow it).
    pub sim_seconds: f32,
    /// `columns[attribute][row]`, raw 4-byte words, every column the same
    /// length.
    pub columns: [Vec<u32>; ATTRIBUTE_COUNT],
    /// Writes into the animation table: a posed unit's two records from
    /// its `pose` ([`RECORD_CELLS`]). Every stream is to be published:
    /// each one writes only what changed.
    pub anim: AnimWrites,
}

/// Writes into the animation table: cell `at[i]` becomes `cells[i]`, in
/// order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AnimWrites {
    /// A whole table: every cell a reader needs (what came before is
    /// written over; a table it is applied to is emptied first).
    pub reset: bool,
    pub at: Vec<u32>,
    pub cells: Vec<Cell>,
}

impl AnimWrites {
    pub fn push(&mut self, at: u32, cell: Cell) {
        self.at.push(at);
        self.cells.push(cell);
    }

    pub fn len(&self) -> usize {
        self.at.len()
    }

    pub fn is_empty(&self) -> bool {
        self.at.is_empty()
    }

    /// Onto `table` (grown with zeros as needed).
    pub fn apply(&self, table: &mut Vec<Cell>) {
        if self.reset {
            table.clear();
        }
        for (&at, cell) in self.at.iter().zip(&self.cells) {
            let at = at as usize;
            if at >= table.len() {
                table.resize(at + 1, [0; 4]);
            }
            table[at] = *cell;
        }
    }

    /// The whole of `table`, from empty.
    pub fn whole(table: &[Cell]) -> Self {
        Self {
            reset: true,
            at: (0..table.len() as u32).collect(),
            cells: table.to_vec(),
        }
    }
}

impl InstanceStream {
    pub fn len(&self) -> usize {
        self.columns[0].len()
    }

    pub fn is_empty(&self) -> bool {
        self.columns[0].is_empty()
    }

    /// Interpolation weight of the latest position and rotation at `now`.
    pub fn alpha(&self, now: Instant) -> f32 {
        if self.tick_seconds <= 0.0 {
            return 1.0;
        }
        (now.saturating_duration_since(self.published).as_secs_f32() / self.tick_seconds).clamp(0.0, 1.0)
    }

    /// The sim time drawn at `alpha` (seconds since tick 0; units are
    /// drawn a tick behind, between the previous tick and this one). It
    /// speeds up, slows down and stops with the sim, and never steps back
    /// when the next stream replaces this one.
    pub fn sim_time(&self, alpha: f32) -> f64 {
        (self.tick as f64 - 1.0 + alpha as f64) * self.sim_seconds.max(0.0) as f64
    }
}

/// The latest stream, shared by its producer and the render thread, and
/// the animation table writes its reader (the renderer) has not taken yet.
#[derive(Default)]
pub struct UnitFeed {
    state: Mutex<FeedState>,
}

/// Write batches kept for a reader that does not take them: past this,
/// they are dropped and the producer asked for the whole table.
const MAX_PENDING: usize = 64;

#[derive(Default)]
struct FeedState {
    latest: Option<Arc<InstanceStream>>,
    /// Writes since the last take, in order.
    pending: Vec<AnimWrites>,
    /// Batches taken, for their memory.
    pool: Vec<AnimWrites>,
    /// A bit per cell staged in a take (scratch: the newest write wins).
    marked: Vec<u64>,
    /// Takes so far: a reader whose last take is not the latest one has
    /// missed writes.
    takes: u64,
    /// A reader missed writes and no whole table is pending.
    want_whole: bool,
}

impl FeedState {
    fn push(&mut self, writes: AnimWrites) {
        if writes.reset {
            // Older batches are written over.
            self.pool.append(&mut self.pending);
        } else if writes.is_empty() {
            self.pool.push(writes);
            return;
        }
        self.pending.push(writes);
        if self.pending.len() > MAX_PENDING {
            self.pool.append(&mut self.pending);
            self.want_whole = true;
        }
    }
}

impl UnitFeed {
    /// Publish `stream`; its table writes are kept for the reader, and
    /// memory from batches already taken is handed back for the
    /// producer's next stream (its contents stale; the published stream
    /// has no writes).
    pub fn publish_reusing(&self, mut stream: InstanceStream) -> AnimWrites {
        let writes = std::mem::take(&mut stream.anim);
        let mut s = self.state.lock().unwrap_or_else(|p| p.into_inner());
        s.push(writes);
        s.latest = Some(Arc::new(stream));
        s.pool.pop().unwrap_or_default()
    }

    /// Publish `stream` (its table writes copied for the reader).
    pub fn publish(&self, stream: Arc<InstanceStream>) {
        let mut s = self.state.lock().unwrap_or_else(|p| p.into_inner());
        s.push(stream.anim.clone());
        s.latest = Some(stream);
    }

    pub fn latest(&self) -> Option<Arc<InstanceStream>> {
        self.state.lock().unwrap_or_else(|p| p.into_inner()).latest.clone()
    }

    /// A reader missed table writes since the last whole table: the
    /// producer is to write its whole table next (`AnimWrites::reset`).
    /// Cleared by asking.
    pub fn wants_whole(&self) -> bool {
        std::mem::take(&mut self.state.lock().unwrap_or_else(|p| p.into_inner()).want_whole)
    }

    /// The latest stream, and the table cells its reader lacks: `write(at,
    /// cell)` once for each cell written since the reader's last take
    /// (`seen`, 0 at first), its newest value, in no particular order.
    /// A reader that missed writes (its first take, a frame dropped,
    /// another reader's take between) gets the cells from the last whole
    /// table pending, or none and [`Self::wants_whole`] is set (its table
    /// is stale until the whole one comes). Under the feed's lock, so the
    /// cells are the stream's. One table reader per feed.
    pub fn take(&self, seen: &mut u64, mut write: impl FnMut(u32, &Cell)) -> Option<Arc<InstanceStream>> {
        let mut s = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let s = &mut *s;
        let current = *seen != 0 && *seen == s.takes;
        let from = match current {
            true => Some(0),
            false => s.pending.iter().rposition(|w| w.reset),
        };
        if let Some(from) = from {
            for w in s.pending[from..].iter().rev() {
                for (&at, cell) in w.at.iter().zip(&w.cells).rev() {
                    let i = at as usize;
                    if i / 64 >= s.marked.len() {
                        s.marked.resize(i / 64 + 1, 0);
                    }
                    if s.marked[i / 64] & (1 << (i % 64)) == 0 {
                        s.marked[i / 64] |= 1 << (i % 64);
                        write(at, cell);
                    }
                }
            }
            for w in &s.pending[from..] {
                for &at in &w.at {
                    s.marked[at as usize / 64] = 0;
                }
            }
            s.takes += 1;
            *seen = s.takes;
        } else {
            s.want_whole = true;
            *seen = 0;
        }
        s.pool.append(&mut s.pending);
        s.latest.clone()
    }
}

/// How one class of units looks.
#[derive(Clone, Copy, Debug)]
pub struct UnitClass {
    /// Linear RGB, authored in [`Self::gamut`].
    pub color: [f32; 3],
    /// The gamut the colour is authored in (M13 stage 4): `srgb` (BT.709)
    /// unless a look says otherwise. The renderer converts it into the
    /// scene's working space at upload.
    pub gamut: crate::colorspace::Gamut,
    /// Sits on the water surface where the ground is below it (ships,
    /// hovercraft); otherwise on the ground, under water or not.
    pub floats: bool,
}

/// Units for a [`crate::terrain::app::TerrainApp`].
#[derive(Clone)]
pub struct UnitsSetup {
    pub feed: Arc<UnitFeed>,
    /// Instances per frame; rows beyond it are not drawn.
    pub capacity: u32,
    pub classes: Vec<UnitClass>,
    /// Units smaller than this on screen are drawn this large (pixels,
    /// across), so they stay visible from far away.
    pub min_pixels: f32,
    /// A model per class (`models[class]`, [`crate::models`]); a class
    /// without one (or beyond the list) is drawn as a dart. A model's
    /// class colour is not used. Empty: darts only, and the renderer is
    /// exactly the darts' one.
    pub models: Vec<Option<Arc<ae_model::Model>>>,
    /// The rig each model is posed by (`rigs[class]`: the sim's, with its
    /// masks); none or beyond the list: one made from the model.
    pub rigs: Vec<Option<Arc<ae_model::anim::Rig>>>,
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_attribute_columns_are_named_where_the_layout_has_them() {
        for (column, name) in [
            (ATTR_X, "x"),
            (ATTR_Y, "y"),
            (ATTR_PREV_X, "prev_x"),
            (ATTR_PREV_Y, "prev_y"),
            (ATTR_ROT_X, "rot_x"),
            (ATTR_PREV_ROT_X, "prev_rot_x"),
            (ATTR_RADIUS, "radius"),
            (ATTR_CLASS, "class"),
            (ATTR_POSE, "pose"),
            (ATTR_WATER, "water"),
            (ATTR_VIEW, "view"),
        ] {
            assert_eq!(ATTRIBUTES[column], name);
        }
    }

    use super::*;

    /// The shaders copy the column numbers and the view states by hand:
    /// each `ATTR_*` define and `VIEW_SEEN` must match its Rust constant.
    #[test]
    fn shader_defines_match_the_attribute_columns() {
        let glsl = include_str!("../../../render/skirmish/shaders/units_common.glsl");
        let define = |name: &str| -> u32 {
            let line = glsl
                .lines()
                .find(|l| l.split_whitespace().take(2).eq(["#define", name]))
                .unwrap_or_else(|| panic!("units_common.glsl defines no `{name}`"));
            let value = line.split_whitespace().nth(2).unwrap();
            let value = value.strip_suffix('u').unwrap_or(value);
            match value.strip_prefix("0x") {
                Some(hex) => u32::from_str_radix(hex, 16).unwrap(),
                None => value.parse().unwrap(),
            }
        };
        for (column, name) in ATTRIBUTES.iter().enumerate() {
            assert_eq!(
                define(&format!("ATTR_{}", name.to_uppercase())),
                column as u32,
                "{name}"
            );
        }
        for (column, name) in [
            (ATTR_CLASS, "class"),
            (ATTR_POSE, "pose"),
            (ATTR_WATER, "water"),
            (ATTR_VIEW, "view"),
        ] {
            assert_eq!(ATTRIBUTES[column], name);
        }
        assert_eq!(define("VIEW_SEEN"), VIEW_SEEN);
        assert_eq!(define("NO_POSE"), NO_POSE);
        assert_eq!(define("POSE_MANUAL"), POSE_MANUAL);
    }

    #[test]
    fn sim_time_follows_the_sim() {
        let stream = |tick: u64, tick_seconds: f32| InstanceStream {
            tick,
            published: Instant::now(),
            tick_seconds,
            sim_seconds: 0.1,
            columns: Default::default(),
            anim: AnimWrites::default(),
        };
        let (a, b) = (stream(10, 0.05), stream(11, 0.05));
        assert!(
            (a.sim_time(0.0) - 0.9).abs() < 1e-6 && (a.sim_time(1.0) - 1.0).abs() < 1e-6,
            "a tick behind, by sim seconds"
        );
        assert!(b.sim_time(0.0) >= a.sim_time(1.0), "the next stream never steps back");
        // At 2x (half the wall time per tick) a tick still gains 0.1 s.
        assert_eq!(stream(11, 0.025).sim_time(0.5), stream(11, 0.2).sim_time(0.5));
    }

    /// The feed keeps the streams' table writes for its reader: each cell
    /// once, its newest value, from the last whole table on at first; a
    /// reader that missed writes gets none and the producer is asked for
    /// a whole table.
    #[test]
    fn feed_hands_out_table_writes() {
        let k = |v: u32| [v; 4];
        let stream = |anim: AnimWrites| InstanceStream {
            tick: 1,
            published: Instant::now(),
            tick_seconds: 0.0,
            sim_seconds: 0.1,
            columns: Default::default(),
            anim,
        };
        let writes = |w: &[(u32, u32)]| {
            let mut keys = AnimWrites::default();
            for &(at, v) in w {
                keys.push(at, k(v));
            }
            keys
        };
        let feed = UnitFeed::default();
        let take = |seen: &mut u64| {
            let mut got = Vec::new();
            feed.take(seen, |at, key| got.push((at, key[0])));
            got.sort();
            got
        };
        let (mut a, mut b) = (0, 0);
        feed.publish_reusing(stream(writes(&[(0, 1)])));
        assert_eq!(take(&mut a), [], "no whole table yet");
        assert!(feed.wants_whole() && !feed.wants_whole(), "asked once");
        let mut whole = AnimWrites::whole(&[k(1), k(0), k(20)]);
        whole.reset = true;
        feed.publish_reusing(stream(whole));
        assert_eq!(take(&mut a), [(0, 1), (1, 0), (2, 20)], "from the whole table");
        assert_eq!(take(&mut a), [], "nothing new");
        let spare = feed.publish_reusing(stream(writes(&[(1, 10), (2, 21)])));
        assert!(spare.at.capacity() >= 3, "the taken batch's memory back");
        feed.publish_reusing(stream(writes(&[(1, 11), (4, 40), (1, 12)])));
        assert_eq!(
            take(&mut a),
            [(1, 12), (2, 21), (4, 40)],
            "coalesced, the newest write each"
        );
        feed.publish_reusing(stream(writes(&[(0, 2)])));
        assert_eq!(take(&mut b), [], "another reader missed writes");
        assert!(feed.wants_whole());
        assert_eq!(take(&mut a), [], "a take came between");
        feed.publish_reusing(stream(AnimWrites::whole(&[k(7), k(8)])));
        feed.publish_reusing(stream(writes(&[(1, 9)])));
        assert_eq!(take(&mut a), [(0, 7), (1, 9)], "the whole table and what came after");
        // Too many batches for a reader that does not take: dropped.
        for v in 0..=MAX_PENDING as u32 {
            feed.publish_reusing(stream(writes(&[(0, v)])));
        }
        assert!(feed.wants_whole());
        let mut table = vec![k(9); 6];
        AnimWrites::whole(&[k(7), k(8)]).apply(&mut table);
        assert_eq!(table, [k(7), k(8)]);
    }
}
