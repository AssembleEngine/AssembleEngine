//! The orders drawn over the scene (`orders`): the command queues of the
//! selected units (of every own unit while Shift is held), the line or area
//! being drawn with the places a group will stand in, and a mark where an
//! order was just given. Drawn on the display image after the icons, over
//! everything, as commands are in Recoil's games.
//!
//! One pipeline and one list of items: the segments, each a ribbon that
//! follows the ground, cut into as many pieces as its length needs (one
//! draw for each of [`PIECES`]), its width in pixels; then the markers,
//! each a quad facing the screen. Push word 3 is where a draw's items start
//! in the list, and its pieces (0: markers) in its top 8 bits.
//!
//! A queue's segment is faint at its start (the unit's end) and bright at
//! its end (the command's point), with no rim; the line being drawn, the
//! circles and the marks are even. Units drawn only because Shift is held
//! get thin, fainter lines, one for those standing together with commands
//! close together ([`Bundles`]): with thousands of units their lines would
//! cover the ground (and fill the screen's pixels many times over).
//!
//! Settings:
//! * `orders.demo`: 1 draws every own unit's queue, as Shift does, a third
//!   of them (by place) as selected, and a line drawn ahead of those; 2
//!   draws them with none selected (captures, benchmarks).

use crate::command::{self, Drawing, Given};
use crate::feed::{ATTR_PREV_X, ATTR_PREV_Y, ATTR_RADIUS, ATTR_X, ATTR_Y, Feed, Shown};
use crate::program::{TABLE_WORDS, bytes_of};
use crate::settings::Config;
use ae_render_sdk::abi::module::{DISPLAY_FORMAT, FrameData};
use ae_render_sdk::abi::table::vk as tvk;
use ae_render_sdk::scene::*;
use ae_render_sdk::{spirv, vk};
use ae_skirmish_components::{Queue, command as sc, entry, formation};
use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

/// The pieces a segment's ribbon may be cut into, and the ground a piece
/// covers at the most (metres) where the pieces allow.
const PIECES: [u32; 3] = [2, 8, 32];
const PIECE: f32 = 12.0;
/// Line widths (pixels on a screen 1080 high): the selection's and the
/// orders', and the units' drawn only for Shift.
const WIDE: f32 = 3.0;
const THIN: f32 = 1.25;
/// A segment's `b[1]` when it fades from its start to its end (a queue's
/// leg; the others are even).
const FADE: f32 = 1.0;
/// Side of the squares (metres) by which the queues drawn only for Shift
/// are bundled ([`Bundles`]).
const SQUARE: f32 = 16.0;
/// Most items (segments and markers) a frame.
const CAPACITY: usize = 1 << 15;
/// Seconds an order's mark shows.
const MARK: f32 = 0.6;
/// Segments of an area's circle.
const CIRCLE: usize = 48;
/// The newest marks kept (the scene takes them each frame).
const MARKS: usize = 16;

/// Marker shapes (`orders.frag`).
const DOT: f32 = 0.0;
const RING: f32 = 1.0;

/// One segment (`a`: its ends' x, y; `b`: its width in pixels on a screen
/// 1080 high) or marker (`a`: x, y, its radius in pixels on a screen 1080
/// high, its shape), and its colour (premultiplied by its alpha in the
/// shader).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Item {
    pub a: [f32; 4],
    pub color: [f32; 4],
    pub b: [f32; 4],
}

fn line(a: [f32; 2], b: [f32; 2], color: [f32; 4], width: f32) -> Item {
    Item {
        a: [a[0], a[1], b[0], b[1]],
        color,
        b: [width, 0.0, 0.0, 0.0],
    }
}

fn marker(p: [f32; 2], radius: f32, shape: f32, color: [f32; 4]) -> Item {
    Item {
        a: [p[0], p[1], radius, shape],
        color,
        b: [0.0; 4],
    }
}

/// The pieces segment `it` is cut into.
fn pieces(it: &Item) -> u32 {
    let [ax, ay, bx, by] = it.a;
    let need = ((bx - ax).hypot(by - ay) / PIECE).ceil() as u32;
    PIECES
        .into_iter()
        .find(|&p| p >= need)
        .unwrap_or(PIECES[PIECES.len() - 1])
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Block {
    view_proj: [f32; 16],
    screen: [f32; 4],
    ground: [f32; 4],
    map: [f32; 4],
}

/// The pass's settings.
#[derive(Clone, Copy, Debug, Default)]
pub struct Settings {
    /// `orders.demo`.
    pub demo: Demo,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Demo {
    #[default]
    Off,
    /// Every own unit's queue, a third as selected, a line being drawn.
    Selection,
    /// Every own unit's queue, none selected: Shift alone.
    Shift,
}

impl Settings {
    pub fn new(env: &Env) -> Self {
        Self {
            demo: match env.setting_or("orders.demo", 0u8) {
                0 => Demo::Off,
                2 => Demo::Shift,
                _ => Demo::Selection,
            },
        }
    }
}

/// A command's colour (sRGB), as Recoil's games have them.
fn kind_color(kind: u32) -> [f32; 3] {
    match kind {
        sc::MOVE => [0.42, 0.95, 0.45],
        sc::FIGHT => [0.78, 0.48, 1.0],
        sc::ATTACK | sc::AREA | sc::GROUND => [1.0, 0.36, 0.30],
        sc::PATROL => [0.40, 0.66, 1.0],
        sc::GUARD => [0.45, 0.92, 1.0],
        _ => [0.85, 0.85, 0.85],
    }
}

/// A queue's command as the scene draws it: its kind, point and area radius.
type Step = (u32, [f32; 2], f32);

/// The selected units' command queues: where each unit is, and its steps.
#[derive(Clone, Debug, Default)]
pub struct Ways {
    /// (the unit's place, the end of its steps in `steps`).
    units: Vec<([f32; 2], usize)>,
    steps: Vec<Step>,
}

impl Ways {
    pub fn push(&mut self, at: [f32; 2], steps: impl IntoIterator<Item = Step>) {
        self.steps.extend(steps);
        self.units.push((at, self.steps.len()));
    }

    pub fn iter(&self) -> impl Iterator<Item = ([f32; 2], &[Step])> {
        let mut from = 0;
        self.units.iter().map(move |&(at, end)| {
            let steps = &self.steps[from..end];
            from = end;
            (at, steps)
        })
    }
}

/// A hash of small integer keys (a multiply and a fold a word): thousands
/// are looked up a frame.
#[derive(Default)]
pub struct Mix(u64);

impl Hasher for Mix {
    fn finish(&self) -> u64 {
        self.0 ^ self.0 >> 32
    }

    fn write(&mut self, bytes: &[u8]) {
        bytes.iter().for_each(|&b| self.write_u32(b as u32));
    }

    fn write_u32(&mut self, v: u32) {
        self.0 = (self.0.rotate_left(5) ^ v as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }

    fn write_i32(&mut self, v: i32) {
        self.write_u32(v as u32);
    }

    fn write_usize(&mut self, v: usize) {
        self.write_u32(v as u32);
    }
}

type Mixed = BuildHasherDefault<Mix>;

/// An end of a bundled leg: the middle of the units, or of the commands of
/// one kind, in one square.
#[derive(Clone, Copy, Debug)]
struct Node {
    sum: [f32; 2],
    count: f32,
    /// The commands' kind (0 for units), and the largest area among them.
    kind: u32,
    radius: f32,
}

impl Node {
    fn middle(&self) -> [f32; 2] {
        self.sum.map(|s| s / self.count)
    }
}

/// The queues drawn only because Shift is held, bundled: units in one
/// square of [`SQUARE`] metres with commands of a kind in one square share
/// one leg there, from their middle to the commands' middle, and those
/// commands one marker. A unit by itself has its own exact way; thousands
/// have hundreds of legs in place of thousands.
#[derive(Default)]
pub struct Bundles {
    nodes: Vec<Node>,
    at: HashMap<(u32, i32, i32), usize, Mixed>,
    /// (from, to, a patrol's way back) in nodes, each once, in order.
    legs: Vec<(usize, usize, bool)>,
    seen: HashSet<(usize, usize, bool), Mixed>,
}

impl Bundles {
    fn node(&mut self, kind: u32, p: [f32; 2], radius: f32) -> usize {
        let square = p.map(|v| (v / SQUARE).floor() as i32);
        let k = match self.at.entry((kind, square[0], square[1])) {
            Entry::Occupied(e) => *e.get(),
            Entry::Vacant(e) => {
                self.nodes.push(Node {
                    sum: [0.0; 2],
                    count: 0.0,
                    kind,
                    radius: 0.0,
                });
                *e.insert(self.nodes.len() - 1)
            }
        };
        let n = &mut self.nodes[k];
        n.sum = [n.sum[0] + p[0], n.sum[1] + p[1]];
        n.count += 1.0;
        n.radius = n.radius.max(radius);
        k
    }

    fn leg(&mut self, from: usize, to: usize, back: bool) {
        if from != to && self.seen.insert((from, to, back)) {
            self.legs.push((from, to, back));
        }
    }

    pub fn push(&mut self, at: [f32; 2], steps: impl IntoIterator<Item = Step>) {
        let mut from = self.node(0, at, 0.0);
        let mut patrol = None;
        for (kind, p, radius) in steps {
            let to = self.node(kind, p, radius);
            self.leg(from, to, false);
            if kind == sc::PATROL {
                patrol = Some((patrol.map_or(to, |(first, _)| first), to));
            }
            from = to;
        }
        if let Some((first, last)) = patrol {
            self.leg(last, first, true);
        }
    }
}

/// What a frame draws, before colours: the selected units' ways and the
/// others' for Shift, the drawing, the selection's places and radii, the
/// marks with their ages.
#[derive(Default)]
pub struct Frame<'a> {
    pub ways: Ways,
    pub shift: Bundles,
    pub drawing: Option<&'a Drawing>,
    /// The selected units' places, and the largest radius among them.
    pub selected: &'a [[f32; 2]],
    pub radius: f32,
    pub marks: &'a [(f32, Given)],
}

/// A segment key: the ends to a quarter of a metre, so that the units of a
/// group whose ways share points draw the shared part once.
fn key(a: [f32; 2], b: [f32; 2]) -> [i32; 4] {
    let q = |v: f32| (v * 4.0).round() as i32;
    [q(a[0]), q(a[1]), q(b[0]), q(b[1])]
}

/// The segments and markers of `frame`, colours as `color` makes them
/// (a kind's, an alpha).
pub fn items(frame: &Frame<'_>, color: &dyn Fn(u32, f32) -> [f32; 4]) -> (Vec<Item>, Vec<Item>) {
    let mut lines = Vec::new();
    let mut marks = Vec::new();
    let mut seen: HashSet<[i32; 4], Mixed> = HashSet::default();
    let mut points: HashSet<[i32; 4], Mixed> = HashSet::default();
    let circle = |lines: &mut Vec<Item>, at: [f32; 2], r: f32, c: [f32; 4], width: f32| {
        let p = |k: usize| {
            let t = k as f32 / CIRCLE as f32 * std::f32::consts::TAU;
            [at[0] + r * t.cos(), at[1] + r * t.sin()]
        };
        lines.extend((0..CIRCLE).map(|k| line(p(k), p(k + 1), c, width)));
    };
    if let Some(d) = frame.drawing {
        let c = color(d.kind, 0.95);
        if let Some((at, r)) = d.area {
            circle(&mut lines, at, r.max(1.0), c, WIDE);
        }
        lines.extend(d.line.windows(2).map(|w| line(w[0], w[1], c, WIDE)));
        // The places the group will stand in, as the sim lays them out.
        let n = frame.selected.len();
        if n > 1 && d.line.len() >= 2 && formation::length(&d.line) > 0.0 {
            let k = n as f32;
            let middle = frame
                .selected
                .iter()
                .fold([0.0f32; 2], |m, s| [m[0] + s[0] / k, m[1] + s[1] / k]);
            let spacing = formation::spacing(frame.radius);
            for p in formation::slots(&d.line, n, spacing, middle) {
                marks.push(marker(p, 3.0, DOT, color(d.kind, 0.9)));
            }
        }
    }
    for (age, given) in frame.marks {
        let t = (age / MARK).clamp(0.0, 1.0);
        let alpha = 1.0 - t * t;
        let c = color(given.kind, alpha);
        if given.radius > 0.0 {
            circle(&mut lines, given.points[0], given.radius, c, WIDE);
        }
        let faint = color(given.kind, 0.6 * alpha);
        lines.extend(given.points.windows(2).map(|w| line(w[0], w[1], faint, WIDE)));
        if let Some(&p) = given.points.last() {
            marks.push(marker(p, 11.0 - 5.0 * t, RING, c));
        }
    }
    // The queues last, the selected units' first (a segment they share
    // with the others' is drawn wide): a frame over its capacity drops
    // what is drawn only for Shift first, the line being drawn never.
    let mut segment = |lines: &mut Vec<Item>, a: [f32; 2], b: [f32; 2], c: [f32; 4], width: f32| {
        if a != b && seen.insert(key(a, b)) {
            let mut leg = line(a, b, c, width);
            leg.b[1] = FADE;
            lines.push(leg);
        }
    };
    let mut point = |lines: &mut Vec<Item>, kind: u32, p: [f32; 2], radius: f32, (size, alpha, width)| {
        if points.insert(key(p, p)) {
            marks.push(marker(p, size, DOT, color(kind, alpha)));
            if kind == sc::AREA && radius > 0.0 {
                circle(lines, p, radius, color(kind, 0.75 * alpha), width);
            }
        }
    };
    let look = (4.5, 0.75, WIDE);
    for (at, steps) in frame.ways.iter() {
        let mut from = at;
        let mut patrol: Option<([f32; 2], [f32; 2])> = None;
        for &(kind, p, radius) in steps {
            segment(&mut lines, from, p, color(kind, look.1), WIDE);
            point(&mut lines, kind, p, radius, look);
            if kind == sc::PATROL {
                patrol = Some((patrol.map_or(p, |(first, _)| first), p));
            }
            from = p;
        }
        // A patrol goes round: back from its last point to its first.
        if let Some((first, last)) = patrol {
            segment(&mut lines, last, first, color(sc::PATROL, 0.6 * look.1), WIDE);
        }
    }
    let look = (2.5, 0.4, THIN);
    let Bundles { nodes, legs, .. } = &frame.shift;
    for &(from, to, back) in legs {
        let to = &nodes[to];
        let c = color(to.kind, if back { 0.6 * look.1 } else { look.1 });
        segment(&mut lines, nodes[from].middle(), to.middle(), c, THIN);
    }
    for n in nodes.iter().filter(|n| n.kind != 0) {
        point(&mut lines, n.kind, n.middle(), n.radius, look);
    }
    (lines, marks)
}

/// Keeps `lines` and `marks` within `capacity` items together, each's
/// first: the markers keep up to a quarter of it.
fn fit(lines: &mut Vec<Item>, marks: &mut Vec<Item>, capacity: usize) {
    let room = marks.len().min(capacity / 4);
    lines.truncate(capacity - room);
    marks.truncate(capacity - lines.len());
}

/// A draw: the vertices of each instance, the instances, push word 3.
type Draw = (u32, u32, u32);

/// Sorts `lines` by their pieces: the draws of them, then of `marks`
/// markers after them.
fn draws(lines: &mut [Item], marks: usize) -> Vec<Draw> {
    lines.sort_by_cached_key(pieces);
    let mut out = Vec::new();
    let mut base = 0;
    for p in PIECES {
        let n = lines[base..].iter().take_while(|it| pieces(it) == p).count();
        if n > 0 {
            out.push((2 * (p + 1), n as u32, base as u32 | p << 24));
        }
        base += n;
    }
    if marks > 0 {
        out.push((4, marks as u32, base as u32));
    }
    out
}

pub struct Orders {
    settings: Settings,
    pipeline: PipelineId,
    block: BufferId,
    table: BufferId,
    list: BufferId,
    sampler: SamplerId,
    heights: ImageId,
    size: (u32, u32),
    /// The orders given, with when (`FrameData::time`).
    marks: Vec<(f32, Given)>,
    /// This frame's draws.
    drawn: Vec<Draw>,
}

impl Orders {
    pub fn declare<M: 'static>(
        g: &mut Graph<M>,
        settings: Settings,
        heights: ImageId,
        display: ImageId,
        size: (u32, u32),
        get: impl Fn(&mut M) -> &Orders + Copy + 'static,
    ) -> Self {
        let pipeline = g.pipeline(&Pipeline::Graphics {
            name: "orders",
            vertex: spirv!("orders.vert"),
            fragment: spirv!("orders.frag"),
            topology: tvk::TOPOLOGY_TRIANGLE_STRIP,
            polygon: tvk::POLYGON_FILL,
            cull: tvk::CULL_NONE,
            depth: None,
            colors: vec![ColorTarget::new(DISPLAY_FORMAT, Blend::Premultiplied)],
            flags: 0,
            extra: Extra::default(),
        });
        let block = g.buffer(
            "orders.block",
            size_of::<Block>() as u64,
            vk::BUFFER_UNIFORM,
            Class::Upload,
        );
        let table = g.buffer(
            "orders.table",
            4 * TABLE_WORDS as u64,
            vk::BUFFER_UNIFORM,
            Class::Upload,
        );
        let list = g.buffer(
            "orders.list",
            (CAPACITY * size_of::<Item>()) as u64,
            vk::BUFFER_STORAGE,
            Class::Upload,
        );
        let sampler = g.sampler(&Sampler {
            mag: tvk::FILTER_LINEAR,
            min: tvk::FILTER_LINEAR,
            mipmap: tvk::MIPMAP_NEAREST,
            address: [tvk::ADDRESS_CLAMP_TO_EDGE; 3],
            compare: None,
            anisotropy: 0.0,
            min_lod: 0.0,
            max_lod: 0.0,
            border: tvk::BORDER_FLOAT_TRANSPARENT_BLACK,
        });
        let vs = ShaderStage::Vertex;
        let pass = Pass::raster("orders")
            .color(display, LoadOp::Load)
            .sampled(heights, vs)
            .uniform(block, ShaderStage::Graphics)
            .uniform(table, vs)
            .read(list, vs);
        g.add_pass(pass.executes(move |m: &mut M, r| {
            let s = get(m);
            if s.drawn.is_empty() {
                return;
            }
            r.bind(s.pipeline);
            let mut words = [r.uniform(s.block), r.sampler(s.sampler), r.uniform(s.table), 0];
            for &(vertices, instances, word) in &s.drawn {
                words[3] = word;
                r.push_words(0, &words);
                r.draw(vertices, instances);
            }
        }));
        Self {
            settings,
            pipeline,
            block,
            table,
            list,
            sampler,
            heights,
            size,
            marks: Vec::new(),
            drawn: Vec::new(),
        }
    }

    /// What outlives a redeclaration.
    pub fn carry(&mut self, old: Self) {
        self.marks = old.marks;
    }

    /// This frame's orders.
    pub fn update(&mut self, c: &Config, f: &FrameData, feed: &Feed, ix: &Indices<'_>, up: &mut Uploads) {
        let (given, drawing, shift) = command::with(|i| (std::mem::take(&mut i.given), i.drawing(), i.shift));
        self.marks.extend(given.into_iter().map(|g| (f.time, g)));
        self.marks.retain(|(at, _)| f.time - at < MARK);
        let over = self.marks.len().saturating_sub(MARKS);
        self.marks.drain(..over);
        let marks: Vec<(f32, Given)> = self.marks.iter().map(|(at, g)| (f.time - at, g.clone())).collect();

        if !shift && self.settings.demo == Demo::Off && drawing.is_none() && marks.is_empty() && !crate::any_selected()
        {
            self.drawn.clear();
            return;
        }
        // Each own row's place between its last two ticks, by entity.
        let at = |i: usize| {
            let v = |column: usize| f32::from_bits(feed.columns[column][i]);
            let mid = |prev, now| v(prev) + (v(now) - v(prev)) * f.alpha;
            [mid(ATTR_PREV_X, ATTR_X), mid(ATTR_PREV_Y, ATTR_Y)]
        };
        // (The rows of a query come mostly in the feed's order: the one after
        // the last found is tried first.)
        let next = std::cell::Cell::new(0);
        let place = |entity: u64| {
            let k = match feed.entities.get(next.get()) {
                Some(&e) if e == entity => next.get(),
                _ => feed.entities.binary_search(&entity).ok()?,
            };
            next.set(k + 1);
            Some(at(k))
        };
        let demo = self.settings.demo;
        let mut selected = Vec::new();
        let mut radius = 0.0f32;
        for (i, &e) in feed.entities.iter().enumerate() {
            if feed.shown[i] == Shown::Own && picked(demo, e, at(i)) {
                selected.push(at(i));
                radius = radius.max(f32::from_bits(feed.columns[ATTR_RADIUS][i]));
            }
        }
        let (ways, bundles) = ways(shift || demo != Demo::Off, demo, &place);
        // A capture's: a line drawn 250 m east of the picked units.
        let drawing = match demo == Demo::Selection && !selected.is_empty() {
            true => {
                let n = selected.len() as f32;
                let [x, y] = selected
                    .iter()
                    .fold([0.0; 2], |m, s| [m[0] + s[0] / n, m[1] + s[1] / n]);
                Some(Drawing {
                    kind: sc::MOVE,
                    line: vec![[x + 250.0, y - 160.0], [x + 290.0, y], [x + 250.0, y + 160.0]],
                    ..Drawing::default()
                })
            }
            false => drawing,
        };
        let frame = Frame {
            ways,
            shift: bundles,
            drawing: drawing.as_ref(),
            selected: &selected,
            radius,
            marks: &marks,
        };
        let linear = |v: f32| {
            if v <= 0.04045 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            }
        };
        let colors: Vec<[f32; 3]> = (0..=sc::GROUND)
            .map(|k| c.working.from_709(kind_color(k).map(linear)))
            .collect();
        let color = |kind: u32, alpha: f32| {
            let [r, g, b] = colors.get(kind as usize).copied().unwrap_or([0.7; 3]);
            [r, g, b, alpha]
        };
        let (mut lines, mut marks) = items(&frame, &color);
        fit(&mut lines, &mut marks, CAPACITY);
        self.drawn = draws(&mut lines, marks.len());
        if self.drawn.is_empty() {
            return;
        }
        let (w, h) = self.size;
        let block = Block {
            view_proj: f.view_proj,
            screen: [w as f32, h as f32, h as f32 / 1080.0, f.time],
            ground: [
                c.ground.height_scale,
                c.ground.height_offset,
                1.0 / (c.ground.cells.0 + 1) as f32,
                1.0 / (c.ground.cells.1 + 1) as f32,
            ],
            map: [
                c.ground.cell_size,
                c.ground.water_level.filter(|_| c.water).unwrap_or(f32::MIN),
                0.0,
                0.0,
            ],
        };
        up.write(self.block, 0, bytes_of(&block));
        up.write_pod(self.list, 0, &lines);
        up.write_pod(self.list, (lines.len() * size_of::<Item>()) as u64, &marks);
        let mut table = [ae_render_sdk::abi::table::NO_INDEX; TABLE_WORDS];
        table[0] = ix.sampled(self.heights);
        table[1] = ix.storage_buffer(self.list);
        up.write_pod(self.table, 0, &table);
    }
}

/// The queues to draw, from where `place` has each unit (one it does not
/// have is skipped): the selected units', and with `shift` the other own
/// units'.
fn ways(shift: bool, demo: Demo, place: &dyn Fn(u64) -> Option<[f32; 2]>) -> (Ways, Bundles) {
    use ae_sdk::Component;
    let (mut ways, mut bundles) = (Ways::default(), Bundles::default());
    for chunk in ae_render_sdk::world::Query::new(&[Queue::ID]).chunks() {
        // SAFETY: the column holds this component (the sim's layout).
        let queues = unsafe { chunk.column::<Queue>(0) };
        for (&e, q) in chunk.entities().iter().zip(queues) {
            if q.len == 0 {
                continue;
            }
            let Some(at) = place(e) else {
                continue;
            };
            if picked(demo, e, at) {
                ways.push(at, steps(q, place));
            } else if shift {
                bundles.push(at, steps(q, place));
            }
        }
    }
    (ways, bundles)
}

/// Whether own unit `e` at `at` is drawn as selected: with
/// [`Demo::Selection`] those in every third band of 150 m across x.
fn picked(demo: Demo, e: u64, at: [f32; 2]) -> bool {
    match demo {
        Demo::Off => crate::is_selected(e),
        Demo::Selection => ((at[0] / 150.0).floor() as i64).rem_euclid(3) == 0,
        Demo::Shift => false,
    }
}

/// Queue `q`'s steps: a target `place` does not have is drawn at its
/// command's point.
fn steps<'a>(q: &'a Queue, place: &'a dyn Fn(u64) -> Option<[f32; 2]>) -> impl Iterator<Item = Step> + 'a {
    let n = (q.len as usize).min(q.kind.len());
    (0..n).filter_map(move |k| {
        let kind = entry::kind(q.kind[k]);
        let point = match kind {
            sc::ATTACK | sc::GUARD => place(q.units[k].0).unwrap_or([q.x[k], q.y[k]]),
            _ if sc::has_point(kind) => [q.x[k], q.y[k]],
            _ => return None,
        };
        Some((kind, point, entry::radius(q.kind[k])))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ae_sdk::Entity;

    fn plain(kind: u32, alpha: f32) -> [f32; 4] {
        [kind as f32, 0.0, 0.0, alpha]
    }

    #[test]
    fn a_group_draws_its_shared_way_once() {
        // Two units, each to its own first point, then both to the same
        // two; the second is selected.
        let then = [(sc::MOVE, [50.0, 0.0], 0.0), (sc::FIGHT, [50.0, 50.0], 0.0)];
        let mut frame = Frame::default();
        let first = |y: f32| [(sc::MOVE, [20.0, y], 0.0)].into_iter().chain(then);
        frame.shift.push([0.0, 0.0], first(0.0));
        frame.ways.push([0.0, 40.0], first(40.0));
        let (lines, marks) = items(&frame, &plain);
        // Each unit's own two segments, the shared one once.
        assert_eq!(lines.len(), 5);
        assert_eq!(marks.len(), 4, "a marker a point");
        assert_eq!(lines.iter().filter(|l| l.color[0] == sc::FIGHT as f32).count(), 1);
        // The shared one as the selected unit's.
        let wide = lines.iter().filter(|l| l.b[0] == WIDE).count();
        assert_eq!((wide, lines.len() - wide), (3, 2));
        assert!(
            lines.iter().all(|l| l.b[1] == FADE),
            "a queue's legs fade toward their points"
        );
    }

    #[test]
    fn a_patrol_closes_its_round_and_an_area_shows_its_circle() {
        let steps = [
            (sc::PATROL, [10.0, 0.0], 0.0),
            (sc::PATROL, [10.0, 20.0], 0.0),
            (sc::AREA, [30.0, 40.0], 12.0),
        ];
        let (mut selected, mut shift) = (Frame::default(), Frame::default());
        selected.ways.push([0.0, 0.0], steps);
        shift.shift.push([0.0, 0.0], steps);
        // A unit alone is drawn the same way for Shift, thinner.
        for frame in [selected, shift] {
            let (lines, _) = items(&frame, &plain);
            assert_eq!(lines.len(), 3 + 1 + CIRCLE);
            assert!(
                lines.iter().any(|l| l.a == [10.0, 20.0, 10.0, 0.0]),
                "back to the first"
            );
        }
    }

    #[test]
    fn units_together_share_a_way_for_shift() {
        // 400 units in a block of 40 m, each to its own place in a line of
        // 400 m, and one unit far from them.
        let mut frame = Frame::default();
        for k in 0..400 {
            let at = [(k % 20) as f32 * 2.0, (k / 20) as f32 * 2.0];
            frame.shift.push(at, [(sc::MOVE, [k as f32, 500.0], 0.0)]);
        }
        frame.shift.push(
            [-300.0, 7.0],
            [(sc::MOVE, [-250.0, 9.0], 0.0), (sc::FIGHT, [-200.0, 9.0], 0.0)],
        );
        let (lines, marks) = items(&frame, &plain);
        assert!(lines.len() < 120, "{} legs", lines.len());
        assert_eq!(marks.len(), 25 + 2, "a marker a square of the line");
        assert!(
            lines.iter().any(|l| l.a == [-300.0, 7.0, -250.0, 9.0]),
            "one alone has its exact way"
        );
        // Every leg ends on a marker.
        let ends: Vec<[f32; 2]> = marks.iter().map(|m| [m.a[0], m.a[1]]).collect();
        assert!(lines.iter().all(|l| ends.contains(&[l.a[2], l.a[3]])));
    }

    #[test]
    fn a_drawn_line_shows_where_the_group_will_stand() {
        let selected = [[0.0, -20.0], [5.0, -20.0], [10.0, -20.0]];
        let drawing = Drawing {
            kind: sc::MOVE,
            line: vec![[0.0, 0.0], [20.0, 0.0], [40.0, 0.0]],
            ..Drawing::default()
        };
        let frame = Frame {
            drawing: Some(&drawing),
            selected: &selected,
            radius: 1.0,
            ..Frame::default()
        };
        let (lines, marks) = items(&frame, &plain);
        assert_eq!(lines.len(), 2);
        assert!(
            lines.iter().all(|l| l.b[1] == 0.0),
            "the line being drawn is even, not beaded"
        );
        let slots = formation::slots(&drawing.line, 3, formation::spacing(1.0), [5.0, -20.0]);
        let drawn: Vec<[f32; 2]> = marks.iter().map(|m| [m.a[0], m.a[1]]).collect();
        assert_eq!(drawn, slots);
    }

    #[test]
    fn a_mark_fades_and_shrinks() {
        let given = Given {
            kind: sc::MOVE,
            points: vec![[1.0, 2.0]],
            radius: 0.0,
        };
        let at = |age: f32| {
            let marks = [(age, given.clone())];
            let frame = Frame {
                marks: &marks,
                ..Frame::default()
            };
            items(&frame, &plain).1[0]
        };
        let (new, old) = (at(0.0), at(0.5));
        assert_eq!((new.a[3], new.color[3]), (RING, 1.0));
        assert!(old.a[2] < new.a[2] && old.color[3] < 0.5);
    }

    #[test]
    fn segments_are_drawn_in_as_many_pieces_as_they_need() {
        let mut lines: Vec<Item> = [100.0, 5.0, 1000.0, 20.0, 30.0]
            .iter()
            .map(|&l| line([0.0, 0.0], [l, 0.0], [0.0; 4], WIDE))
            .collect();
        let d = draws(&mut lines, 3);
        assert_eq!(
            d,
            [(6, 2, 2 << 24), (18, 1, 2 | 8 << 24), (66, 2, 3 | 32 << 24), (4, 3, 5)],
            "5 and 20 m in 2, 30 m in 8, 100 m and 1 km in 32, then the markers"
        );
        assert_eq!(lines[4].a[2], 1000.0);
    }

    #[test]
    fn a_full_frame_keeps_the_line_being_drawn() {
        // More queues than the frame holds, a line being drawn by three.
        let mut shift = Bundles::default();
        for k in 0..300 {
            let x = k as f32 * SQUARE;
            shift.push([x, 0.0], [(sc::FIGHT, [x, 100.0], 0.0)]);
        }
        let selected = [[0.0, -20.0], [5.0, -20.0], [10.0, -20.0]];
        let drawing = Drawing {
            kind: sc::MOVE,
            line: vec![[0.0, 50.0], [40.0, 50.0]],
            ..Drawing::default()
        };
        let frame = Frame {
            shift,
            drawing: Some(&drawing),
            selected: &selected,
            radius: 1.0,
            ..Frame::default()
        };
        let (mut lines, mut marks) = items(&frame, &plain);
        fit(&mut lines, &mut marks, 100);
        assert_eq!((lines.len(), marks.len()), (75, 25));
        assert_eq!(lines[0].a, [0.0, 50.0, 40.0, 50.0], "the line drawn");
        assert!(
            marks[..3]
                .iter()
                .all(|m| m.a[1] <= 50.0 && m.color[0] == sc::MOVE as f32),
            "its places"
        );
    }

    #[test]
    fn a_queue_goes_to_its_targets_where_they_are() {
        // SAFETY: a queue is plain data; all zeros is a valid one.
        let mut q: Queue = unsafe { std::mem::zeroed() };
        q.len = 3;
        q.kind[0] = entry::word(sc::MOVE, 0.0);
        q.kind[1] = entry::word(sc::ATTACK, 0.0);
        q.kind[2] = entry::word(sc::AREA, 40.0);
        (q.x[0], q.y[0]) = (5.0, 6.0);
        q.units[1] = Entity(9);
        (q.x[1], q.y[1]) = (1.0, 1.0);
        (q.x[2], q.y[2]) = (7.0, 8.0);
        let place = |e: u64| (e == 9).then_some([70.0, 80.0]);
        assert_eq!(
            steps(&q, &place).collect::<Vec<_>>(),
            [
                (sc::MOVE, [5.0, 6.0], 0.0),
                (sc::ATTACK, [70.0, 80.0], 0.0),
                (sc::AREA, [7.0, 8.0], 40.0)
            ]
        );
    }
}
