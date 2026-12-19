//! The fog of war's looks, and the field they shade by.
//!
//! [`Look::Today`] is the shading straight from the engine's bit planes
//! (`terrain_shading.glsl`'s `visionAt`). The others read the **field**: an
//! RGBA16F image over the map with the signed distances (metres) to the edge
//! of sight, of explored ground and of radar, written each frame by `fog of
//! war` (`vision_field.comp`), two texels a vision cell. The edge comes from
//! ([`Edge`]):
//! * the **grid**: the bit planes, blurred;
//! * **circles**: the units' sensor circles at their drawn positions. Each
//!   has the radius the sim's grid gives it ([`drawn_radius`]); what is in
//!   sight is still the grid's word, so the drawn edge may be off it by
//!   about a cell.
//!
//! **The circles that matter** ([`outline`]): in an army most circles lie
//! inside the others'. Units go into buckets of [`BUCKET`] metres; a bucket
//! whose eight neighbours all hold units is inside the army (whatever the
//! direction, a neighbour has a unit further out), and of the others only the
//! units furthest out in [`DIRECTIONS`] directions stay. The union's edge
//! moves in by a few metres at most.
//! [`Bins`] then lists, per tile of the field, the circles whose edge can
//! pass near it, or that one covers it whole.
//!
//! [`Look::Clouds`] and [`Look::LivingClouds`] draw their bank from a repeating texture of billows, made
//! once (`fog bank bake`, the first frame that shows either).
//!
//! The look and the edge are the player's, switched while the game runs (`K`
//! and `J`, the HUD's panel; `fog.look` and `fog.edge` at the start).

use crate::feed::{Feed, SPECTATOR, Sight};
use crate::frame::sun_direction;
use crate::settings::Config;
use ae_render_sdk::abi::commands::Barrier;
use ae_render_sdk::abi::module::{FRAME_STATE_FRESH, FrameData, debug};
use ae_render_sdk::scene::*;
use ae_render_sdk::{spirv, vk};
use std::cell::Cell;

/// How far from an edge the field measures, metres (`FOG_REACH`).
pub const REACH: f32 = 64.0;
/// Texels a tile's side (`vision_field.comp`'s TILE).
const TILE: u32 = 8;
/// A tile wholly inside a circle.
const FULL: u32 = u32::MAX;
/// Texels a vision cell's side.
const TEXELS_PER_CELL: u32 = 2;
const MAX_SIDE: u32 = 2048;
pub const BUCKET: f32 = 48.0;
const DIRECTIONS: usize = 12;
/// The most circles, and list entries, a frame uploads.
const MAX_CIRCLES: usize = 16 * 1024;
const MAX_ENTRIES: usize = 256 * 1024;
/// Seconds an edge takes to cover 63% of a jump: sight's and radar's, and
/// explored ground's.
const SIGHT_SECONDS: f32 = 0.14;
const SEEN_SECONDS: f32 = 0.5;
const FILL_SECONDS: f32 = 0.2;
/// The cloud bank's texture (`FOG_BANK_PERIOD` by `FOG_BANK_TEXELS`), and
/// its mips down to 8x8.
const BANK_SIDE: u32 = 1024;
const BANK_MIPS: u32 = 8;
/// Seconds the looks' clock runs before it starts again: a whole number of
/// the bank's repeats at each layer's drift, and of the radar's rings.
const CLOCK_WRAP: f32 = 16_000.0;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum Look {
    /// The bit planes, bilinear.
    Today = 0,
    /// A: a soft edge, plain dimming, radar ground a little lighter.
    Soft = 1,
    /// B: a crisp edge, striped where there is neither sight nor radar, and
    /// radar's outline.
    Tactical = 2,
    /// C: a bank of cloud over ground never seen.
    Clouds = 3,
    /// D: C, its billows slowly swelling and sinking.
    #[default]
    LivingClouds = 4,
}

impl Look {
    pub const ALL: [Self; 5] = [
        Self::Today,
        Self::Soft,
        Self::Tactical,
        Self::Clouds,
        Self::LivingClouds,
    ];

    pub fn key(self) -> &'static str {
        ["today", "a", "b", "c", "d"][self as usize]
    }

    pub fn parse(key: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|l| l.key() == key)
    }

    pub fn next(self) -> Self {
        Self::ALL[(self as usize + 1) % Self::ALL.len()]
    }
}

/// Where the edge of sight and radar comes from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Edge {
    /// The look's own: the grid for [`Look::Soft`], else circles.
    #[default]
    Auto,
    Grid,
    Circles,
}

impl Edge {
    pub fn parse(key: &str) -> Option<Self> {
        match key {
            "auto" => Some(Self::Auto),
            "grid" => Some(Self::Grid),
            "circles" => Some(Self::Circles),
            _ => None,
        }
    }

    pub fn circles(self, look: Look) -> bool {
        match self {
            Self::Auto => look != Look::Soft,
            Self::Grid => false,
            Self::Circles => true,
        }
    }

    /// The other source than `look` has now.
    pub fn toggled(self, look: Look) -> Self {
        if self.circles(look) { Self::Grid } else { Self::Circles }
    }
}

thread_local! {
    static CHOICE: Cell<Option<(Look, Edge)>> = const { Cell::new(None) };
}

/// The player's look and edge.
pub fn choice() -> (Look, Edge) {
    CHOICE.get().unwrap_or_default()
}

pub fn choose(look: Look, edge: Edge) {
    CHOICE.set(Some((look, edge)));
}

/// A circle of the field: its centre and radius, and whether it is radar's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Circle {
    pub at: [f32; 2],
    pub radius: f32,
    pub radar: bool,
}

/// The radius the sim's grid gives a sensor of `radius` (whole cells from
/// the unit's cell), to the outer cells' far side. None for no sensor.
pub fn drawn_radius(radius: f32, cell: f32) -> Option<f32> {
    (radius > 0.0).then(|| ((radius / cell).floor() + 0.5) * cell)
}

/// The circles whose edges can be part of the union's edge, on a map of
/// `map` metres.
pub fn outline(circles: &[Circle], map: [f32; 2]) -> Vec<Circle> {
    let dirs: [[f32; 2]; DIRECTIONS] = std::array::from_fn(|k| {
        let (s, c) = (k as f32 * std::f32::consts::TAU / DIRECTIONS as f32).sin_cos();
        [c, s]
    });
    // The buckets, with an empty one round them: a bucket at the map's side
    // is never inside the army, so what is off the map may count there.
    let [w, h] = map.map(|v| (v / BUCKET).ceil().max(1.0) as usize + 2);
    let bucket = |c: &Circle| {
        let at = |v: f32, n: usize| ((v / BUCKET).max(0.0) as usize + 1).min(n - 2);
        at(c.at[1], h) * w + at(c.at[0], w)
    };
    // A handful of kinds: a game's units have few different radii.
    let mut kinds: Vec<(bool, u32)> = Vec::new();
    for c in circles {
        let kind = (c.radar, c.radius.to_bits());
        if !kinds.contains(&kind) {
            kinds.push(kind);
        }
    }
    const EMPTY: u32 = 0;
    const HELD: u32 = 1;
    const INSIDE: u32 = 2;
    // Else the bucket's place in `best`, from here.
    const FIRST: u32 = 3;
    let mut grid = vec![EMPTY; w * h];
    let mut best: Vec<[(f32, u32); DIRECTIONS]> = Vec::new();
    let mut kept = Vec::new();
    for (radar, radius) in kinds {
        let of_kind = || {
            let all = circles.iter().enumerate();
            all.filter(move |(_, c)| c.radar == radar && c.radius.to_bits() == radius)
        };
        grid.fill(EMPTY);
        best.clear();
        for (_, c) in of_kind() {
            grid[bucket(c)] = HELD;
        }
        // A circle smaller than its bucket and the field's reach leaves the
        // inside of the army within the field's range: keep them all.
        let wide = f32::from_bits(radius) > 3.0 * BUCKET + REACH;
        for (i, c) in of_kind() {
            let b = bucket(c);
            if grid[b] == HELD {
                let ring = [b - w - 1, b - w, b - w + 1, b - 1, b + 1, b + w - 1, b + w, b + w + 1];
                grid[b] = if wide && ring.iter().all(|&n| grid[n] != EMPTY) {
                    INSIDE
                } else {
                    best.push([(f32::NEG_INFINITY, 0); DIRECTIONS]);
                    FIRST + best.len() as u32 - 1
                };
            }
            if grid[b] == INSIDE {
                continue;
            }
            for (b, d) in best[(grid[b] - FIRST) as usize].iter_mut().zip(&dirs) {
                let along = c.at[0] * d[0] + c.at[1] * d[1];
                if along > b.0 {
                    *b = (along, i as u32);
                }
            }
        }
        for best in &best {
            let mut of = best.map(|b| b.1);
            of.sort_unstable();
            for (k, &i) in of.iter().enumerate() {
                if k == 0 || of[k - 1] != i {
                    kept.push(circles[i as usize]);
                }
            }
        }
    }
    kept
}

/// Per tile and kind, the circles near it: `list` starts with two words
/// (first, count) per tile and kind, count [`FULL`] for a tile one covers.
#[derive(Default)]
pub struct Bins {
    pub circles: Vec<[f32; 4]>,
    pub list: Vec<u32>,
}

impl Bins {
    /// `tiles` across and down, `side` metres each. None when the buffers
    /// do not hold them (a list cut short would be a hole in the edge).
    pub fn new(circles: &[Circle], tiles: (u32, u32), side: f32) -> Option<Self> {
        if circles.len() > MAX_CIRCLES {
            return None;
        }
        let heads = 4 * (tiles.0 * tiles.1) as usize;
        let mut list = vec![0u32; heads];
        // Each circle's tiles: those its edge, within the reach, crosses.
        let mut near = Vec::new();
        for (i, c) in circles.iter().enumerate() {
            let reach = c.radius + REACH;
            let span = |v: f32, n: u32| {
                let lo = ((v - reach) / side).floor().max(0.0) as u32;
                let hi = ((v + reach) / side).floor().min(n as f32 - 1.0);
                lo..if hi < 0.0 { 0 } else { hi as u32 + 1 }
            };
            for ty in span(c.at[1], tiles.1) {
                for tx in span(c.at[0], tiles.0) {
                    let off = |v: f32, t: u32| {
                        let (lo, hi) = (t as f32 * side - v, (t + 1) as f32 * side - v);
                        (lo.max(-hi).max(0.0), lo.abs().max(hi.abs()))
                    };
                    let ((nx, fx), (ny, fy)) = (off(c.at[0], tx), off(c.at[1], ty));
                    let head = 2 * (2 * (ty * tiles.0 + tx) + u32::from(c.radar)) as usize;
                    if list[head + 1] == FULL || nx.hypot(ny) > reach {
                        continue;
                    }
                    if fx.hypot(fy) <= c.radius - REACH {
                        list[head + 1] = FULL;
                    } else {
                        near.push((head as u32, i as u32));
                    }
                }
            }
        }
        near.retain(|&(head, _)| list[head as usize + 1] != FULL);
        if near.len() > MAX_ENTRIES {
            return None;
        }
        for &(head, _) in &near {
            list[head as usize + 1] += 1;
        }
        let mut first = heads as u32;
        for [at, count] in list[..heads].as_chunks_mut::<2>().0 {
            *at = first;
            if *count != FULL {
                first += std::mem::take(count);
            }
        }
        list.resize(first as usize, 0);
        for &(head, i) in &near {
            let head = head as usize;
            let at = list[head] + list[head + 1];
            list[at as usize] = i;
            list[head + 1] += 1;
        }
        Some(Self {
            circles: circles.iter().map(|c| [c.at[0], c.at[1], c.radius, 0.0]).collect(),
            list,
        })
    }
}

/// The own units' circles at `alpha` between the last two ticks, by kind.
fn circles_of(sights: &[Sight], alpha: f32, cell: f32) -> Vec<Circle> {
    let mut circles = Vec::with_capacity(sights.len());
    for s in sights {
        let at = [0, 1].map(|k| s.prev[k] + (s.pos[k] - s.prev[k]) * alpha);
        for (radius, radar) in [(s.los, false), (s.radar, true)] {
            if let Some(radius) = drawn_radius(radius, cell) {
                circles.push(Circle { at, radius, radar });
            }
        }
    }
    circles
}

/// A step's share of the way after `dt` seconds at `seconds` a 63%.
fn share(dt: f32, seconds: f32) -> f32 {
    1.0 - (-dt.max(0.0) / seconds).exp()
}

pub struct Vision {
    pub field: ImageId,
    /// The cloud bank's billows.
    pub bank: ImageId,
    bank_pipeline: PipelineId,
    /// The bank holds them; it is to make them this frame.
    baked: bool,
    bake: bool,
    planes: BufferId,
    circles: BufferId,
    lists: BufferId,
    pipeline: PipelineId,
    /// Cells wide, high, cell size, u32 words a row.
    grid: [f32; 4],
    size: (u32, u32),
    tiles: (u32, u32),
    /// The field holds last frame's (else the next write starts over).
    live: bool,
    observer: u32,
    push: Option<Push>,
    /// `fog.fill`: radar's fill shows without a radar selected.
    always: bool,
    /// `fog.speed`: how much faster than C's [`Look::LivingClouds`] moves.
    speed: f32,
    /// Radar's fill (0..1) and the radar it goes out from.
    fill: f32,
    pulse: [f32; 4],
}

impl Vision {
    pub fn declare<M: 'static>(
        g: &mut Graph<M>,
        c: &Config,
        grid: [f32; 4],
        planes: BufferId,
        get: fn(&mut M) -> &mut Vision,
    ) -> Self {
        if CHOICE.get().is_none() {
            choose(c.fog_look, c.fog_edge);
        }
        let side = |cells: f32| (cells as u32 * TEXELS_PER_CELL).clamp(1, MAX_SIDE);
        // One texel size both ways.
        let size = (side(grid[0]), side(grid[1]));
        let tiles = (size.0.div_ceil(TILE), size.1.div_ceil(TILE));
        let field = g.image(
            "fog of war",
            ImageSpec::color_2d(
                vk::FORMAT_R16G16B16A16_SFLOAT,
                size.0,
                size.1,
                vk::USAGE_STORAGE | vk::USAGE_SAMPLED,
            ),
            Class::State,
        );
        let circles = g.buffer(
            "fog of war.circles",
            16 * MAX_CIRCLES as u64,
            vk::BUFFER_STORAGE,
            Class::Upload,
        );
        let lists = g.buffer(
            "fog of war.lists",
            4 * (4 * (tiles.0 * tiles.1) as usize + MAX_ENTRIES) as u64,
            vk::BUFFER_STORAGE,
            Class::Upload,
        );
        let pipeline = g.pipeline(&Pipeline::Compute {
            name: "fog of war",
            code: spirv!("vision_field.comp"),
            flags: 0,
            spec: Vec::new(),
        });
        let bank = g.image(
            "fog bank",
            ImageSpec {
                mip_levels: BANK_MIPS,
                ..ImageSpec::color_2d(
                    vk::FORMAT_R8G8_UNORM,
                    BANK_SIDE,
                    BANK_SIDE,
                    vk::USAGE_STORAGE | vk::USAGE_SAMPLED,
                )
            },
            Class::State,
        );
        let bank_pipeline = g.pipeline(&Pipeline::Compute {
            name: "fog bank bake",
            code: spirv!("fog_bank_bake.comp"),
            flags: 0,
            spec: Vec::new(),
        });
        let cs = ShaderStage::Compute;
        g.add_pass(
            Pass::compute("fog bank bake")
                .image_read_write(bank, cs)
                .executes(move |m: &mut M, r| get(m).record_bank(r)),
        );
        g.add_pass(
            Pass::compute("fog of war")
                .image_read_write(field, cs)
                .read(planes, cs)
                .read(circles, cs)
                .read(lists, cs)
                .executes(move |m: &mut M, r| get(m).record(r)),
        );
        Self {
            field,
            bank,
            bank_pipeline,
            baked: false,
            bake: false,
            planes,
            circles,
            lists,
            pipeline,
            grid,
            size,
            tiles,
            live: false,
            observer: 0,
            push: None,
            always: c.fog_fill,
            speed: c.fog_speed,
            fill: 0.0,
            pulse: [0.0; 4],
        }
    }

    /// The field is this frame's ([`Look::Today`] makes none).
    pub fn live(&self) -> bool {
        self.live
    }

    /// The frame block's `fogLook` and `fogPulse`.
    pub fn uniforms(&self, f: &FrameData) -> [[f32; 4]; 2] {
        // The effects' clock; the clouds' runs faster where they live.
        let speed = if choice().0 == Look::LivingClouds {
            self.speed
        } else {
            1.0
        };
        [
            [
                choice().0 as u32 as f32,
                self.fill,
                f.lod[1] % CLOCK_WRAP,
                f.lod[1] * speed % CLOCK_WRAP,
            ],
            self.pulse,
        ]
    }

    /// This frame's field; `selected`: the units the player picked.
    pub fn update(
        &mut self,
        f: &FrameData,
        feed: Option<&Feed>,
        selected: impl Fn(u64) -> bool,
        ix: &Indices<'_>,
        up: &mut Uploads,
    ) {
        self.push = None;
        let (look, edge) = choice();
        self.baked &= f.flags & FRAME_STATE_FRESH == 0;
        self.bake = !self.baked && matches!(look, Look::Clouds | Look::LivingClouds);
        self.baked |= self.bake;
        if look == Look::Today || f.flags & debug::VISION == 0 {
            self.live = false;
            self.fill = 0.0;
            return;
        }
        let cell = self.grid[2];
        let observer = feed.map_or(0, |f| f.observer);
        let sees_all = feed.is_some() && observer == SPECTATOR;
        let fresh = f.flags & FRAME_STATE_FRESH != 0 || !self.live || observer != self.observer;
        // Without a sim (or before its first frame) the grid is all there is.
        let feed = feed.filter(|f| f.tick > 0);
        let circles = edge.circles(look) && feed.is_some();
        (self.live, self.observer) = (true, observer);

        let sights = feed.map_or(&[][..], |f| &f.sights);
        let radar = sights
            .iter()
            .find(|s| s.radar > 0.0 && (self.always || selected(s.entity)));
        if let Some(s) = radar {
            self.pulse = [s.pos[0], s.pos[1], drawn_radius(s.radar, cell).unwrap_or(0.0), 0.0];
        }
        let fill = if radar.is_some() { 1.0 } else { 0.0 };
        self.fill += (fill - self.fill) * share(f.dt, FILL_SECONDS);
        if self.fill < 0.004 {
            self.fill = 0.0;
        }

        let texel = cell / TEXELS_PER_CELL as f32;
        let mut flags = u32::from(fresh);
        // Too many for the buffers: the grid's edge, this frame.
        let bins = circles
            .then(|| {
                outline(
                    &circles_of(sights, f.alpha, cell),
                    [self.grid[0] * cell, self.grid[1] * cell],
                )
            })
            .and_then(|kept| Bins::new(&kept, self.tiles, texel * TILE as f32));
        if let Some(bins) = bins {
            flags |= 2;
            up.write_pod(self.circles, 0, &bins.circles);
            up.write_pod(self.lists, 0, &bins.list);
        }
        if sees_all {
            flags |= 4;
        }
        let mut push = Push {
            words: [
                ix.storage_image(self.field),
                ix.storage_buffer(self.planes),
                ix.storage_buffer(self.circles),
                ix.storage_buffer(self.lists),
            ],
            words2: [
                flags,
                share(f.dt, SIGHT_SECONDS).to_bits(),
                share(f.dt, SEEN_SECONDS).to_bits(),
                0,
            ],
            ..Push::default()
        };
        let [w, h, _, stride] = self.grid;
        for (at, word) in [
            w as u32,
            h as u32,
            stride as u32,
            cell.to_bits(),
            texel.to_bits(),
            self.tiles.0,
        ]
        .into_iter()
        .enumerate()
        {
            push.image(at, word);
        }
        self.push = Some(push);
    }

    fn record_bank(&self, r: &mut Recorder<'_>) {
        if !self.bake {
            return;
        }
        r.bind(self.bank_pipeline);
        let sun = sun_direction();
        let sun = [sun.x, sun.z].map(|v| v / sun.x.hypot(sun.z).max(1e-6));
        let mut push = Push {
            words2: [sun[0].to_bits(), sun[1].to_bits(), 0, 0],
            ..Push::default()
        };
        for mip in 0..BANK_MIPS {
            let side = BANK_SIDE >> mip;
            if mip > 0 {
                r.barrier(Barrier::compute());
            }
            push.words = [
                u32::from(mip > 0),
                side,
                r.storage_image_mip(self.bank, mip),
                r.storage_image_mip(self.bank, mip.saturating_sub(1)),
            ];
            r.push(&push);
            r.dispatch(side.div_ceil(TILE), side.div_ceil(TILE), 1);
        }
    }

    fn record(&self, r: &mut Recorder<'_>) {
        let Some(push) = &self.push else {
            return;
        };
        r.bind(self.pipeline);
        r.push(push);
        r.dispatch(self.size.0.div_ceil(TILE), self.size.1.div_ceil(TILE), 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The union's signed distance at `p`, clamped as the field is.
    fn distance(circles: &[Circle], radar: bool, p: [f32; 2]) -> f32 {
        circles
            .iter()
            .filter(|c| c.radar == radar)
            .map(|c| c.radius - (c.at[0] - p[0]).hypot(c.at[1] - p[1]))
            .fold(-REACH, f32::max)
            .min(REACH)
    }

    /// What the shader reads of the bins at `p`.
    fn binned(b: &Bins, tiles: (u32, u32), side: f32, radar: bool, p: [f32; 2]) -> f32 {
        let tile = (p[1] / side) as u32 * tiles.0 + (p[0] / side) as u32;
        let head = 2 * (2 * tile + u32::from(radar)) as usize;
        let (first, count) = (b.list[head] as usize, b.list[head + 1]);
        if count == FULL {
            return REACH;
        }
        b.list[first..first + count as usize]
            .iter()
            .map(|&i| b.circles[i as usize])
            .map(|c| c[2] - (c[0] - p[0]).hypot(c[1] - p[1]))
            .fold(-REACH, f32::max)
            .min(REACH)
    }

    fn randoms() -> impl FnMut() -> f32 {
        let mut seed = 7u32;
        move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1 << 24) as f32
        }
    }

    /// The circles kept of `units` (and two radars) and binned over the
    /// 8 km map give the union's distance of all of them, within the few
    /// metres the directions allow. How many were kept, and the entries.
    fn check(name: &str, units: impl Iterator<Item = [f32; 2]>) {
        let mut all: Vec<Circle> = units
            .enumerate()
            .map(|(i, at)| Circle {
                at,
                radius: if i % 3 == 0 { 336.0 } else { 400.0 },
                radar: false,
            })
            .collect();
        for at in [[1000.0, 1000.0], [2600.0, 1800.0]] {
            all.push(Circle {
                at,
                radius: 1488.0,
                radar: true,
            });
        }
        let kept = outline(&all, [8192.0; 2]);
        let (tiles, side) = ((64, 64), 128.0);
        let bins = Bins::new(&kept, tiles, side).unwrap_or_else(|| panic!("{name}: {} kept do not fit", kept.len()));
        let mut worst = 0.0f32;
        // Every third texel: 170 x 170 points.
        for y in (0..512).step_by(3) {
            for x in (0..512).step_by(3) {
                let p = [x as f32 * 16.0 + 8.0, y as f32 * 16.0 + 8.0];
                for radar in [false, true] {
                    let (want, got) = (distance(&all, radar, p), binned(&bins, tiles, side, radar, p));
                    assert!(got <= want + 1e-2, "{name}: {p:?}: {got} beyond {want}");
                    worst = worst.max(want - got);
                }
            }
        }
        println!(
            "{name}: {} of {} kept, {} list words, off by {worst:.2} m at most",
            kept.len(),
            all.len(),
            bins.list.len()
        );
        assert!(worst < 6.0, "{name}: off by {worst} m");
    }

    /// A full army of 10,000: in a crowd with stragglers, in columns on the
    /// march, and scattered over the whole map.
    #[test]
    fn the_kept_circles_give_the_unions_edge() {
        let mut r = randoms();
        check(
            "crowd",
            (0..10_000).map(|i| {
                let spread = if i % 100 == 0 { 6000.0 } else { 1600.0 };
                [900.0 + r() * spread, 1100.0 + r() * spread]
            }),
        );
        let mut r = randoms();
        check(
            "columns",
            (0..10_000).map(|i| {
                let lane = (i % 12) as f32;
                [300.0 + (i / 12) as f32 * 9.0, 400.0 + lane * 600.0 + r() * 20.0]
            }),
        );
        let mut r = randoms();
        check("scattered", (0..10_000).map(|_| [r() * 8192.0, r() * 8192.0]));
    }

    /// Circles past what the buffers hold give none, not some of them.
    #[test]
    fn too_many_circles_are_refused_whole() {
        let one = Circle {
            at: [500.0, 500.0],
            radius: 400.0,
            radar: false,
        };
        assert!(Bins::new(&vec![one; MAX_CIRCLES + 1], (64, 64), 128.0).is_none());
        assert!(
            Bins::new(&vec![one; MAX_CIRCLES], (64, 64), 128.0).is_none(),
            "the lists"
        );
        assert!(Bins::new(&[one], (64, 64), 128.0).is_some());
    }

    /// Circles over the map's side and wholly off it, and none at all.
    #[test]
    fn circles_off_the_map_are_clipped() {
        let (tiles, side) = ((4, 4), 128.0);
        let empty = Bins::new(&[], tiles, side).unwrap();
        assert_eq!(binned(&empty, tiles, side, false, [100.0, 100.0]), -REACH);
        let c = |at| Circle {
            at,
            radius: 300.0,
            radar: false,
        };
        let all = [c([-100.0, 250.0]), c([-5000.0, 0.0]), c([5000.0, 5000.0])];
        let bins = Bins::new(&all, tiles, side).unwrap();
        for p in [[8.0, 250.0], [190.0, 250.0], [205.0, 250.0], [500.0, 500.0]] {
            assert!((binned(&bins, tiles, side, false, p) - distance(&all, false, p)).abs() < 1e-3);
        }
    }

    /// The drawn radius is the sim's whole cells, to the last one's side.
    #[test]
    fn the_drawn_radius_is_the_grids() {
        assert_eq!(drawn_radius(400.0, 32.0), Some(400.0));
        assert_eq!(drawn_radius(350.0, 32.0), Some(336.0));
        assert_eq!(drawn_radius(0.0, 32.0), None);
    }
}
