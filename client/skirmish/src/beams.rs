//! The beams that are on, as the player sees them: a glowing line each from
//! its gun to where it burns, composited with the particles, and a
//! light along those closest to the camera target. The instant lasers' flashes (an effect's
//! `line` layer, `fx.rs`) and bolts are drawn with them, each in its colour.
//! A bolt has a plasma (`effects::Plasma`), a volume of it (`bolts.frag`), and
//! so has a beam (`effects::BeamLook`, `rays.frag`; `rays.rs` has its life).
//!
//! The render world has a `BeamLine` row (and its `.prev`) for every beam the
//! observer sees (the sim's `view_beams`). A frame draws both ends between
//! the two, as it draws units.

use crate::effects::{BeamLook, Catalogue, Glow, MOST_BURSTS, MOST_LOOKS, MOST_PLASMAS, MOST_SPARKS, Plasma};
use crate::feed::Feed;
use crate::flares::{self, FlareUbo, Flares, MOST_FLARES, MOST_SPRAYS, Shot, SparkUbo};
use crate::frame::mat;
use crate::fx::Fire;
use crate::lights::Light;
use crate::program::{TABLE_WORDS, bytes_of, slice_bytes};
use crate::rays::{self, Rays, Shown, Tuning, layer};
use crate::settings::Config;
use crate::terrain::Targets;
use crate::{GLOW_FORMAT, SCENE_FORMAT};
use ae_render_sdk::abi::module::{FRAME_STATE_FRESH, FrameData};
use ae_render_sdk::abi::table::vk as tvk;
use ae_render_sdk::scene::*;
use ae_render_sdk::{spirv, vk};
use ae_skirmish_components::BeamLine;
use glam::{Vec2, Vec3};

/// The most beams a frame draws (the nearest).
pub const MOST: usize = 8192;
/// Where the sprays begin in the list: what comes before is written every frame.
const SPRAYS: usize = MOST + MOST_FLARES + MOST_FIRES;
/// The most fires a frame draws (the nearest), and those that light.
pub const MOST_FIRES: usize = 1024;
const FIRE_LIGHTS: usize = 128;
/// As wide as a fire's light is, metres a unit of its scale: about its unit. A
/// narrower one is a bright spot on the armour next to it, with no flame there.
const FIRE_LIGHT_RADIUS: f32 = 2.5;
/// The most of them that light what is round them: a long light reaches many
/// clusters.
pub const MOST_LIGHTS: usize = 512;
/// Half a beam's width, its glow's, metres.
pub const WIDTH: f32 = 0.6;
#[cfg(test)]
pub use crate::effects::LINE_COLOR as HALO;
const HALO_NITS: f32 = 14_000.0;
/// The source radius of a light along a ribbon, metres. Its intensity and
/// its reach are its look's (`effects.json`: a beam's and a plasma's `light`,
/// a shot's exhaust's).
const LIGHT_RADIUS: f32 = 1.0;

/// What a [`Ribbon`] is, `look[2]`; in the order they are drawn.
pub const SHEET: u32 = 0;
pub const RAY: u32 = 1;
pub const BOLT: u32 = 2;
/// A rocket whose model the content lacks (`rockets.vert` has one of its own).
pub const ROCKET: u32 = 3;
/// `flares.rs` has these; their fields are `flares.vert`'s and `sparks.vert`'s.
pub const FLARE: u32 = 4;
pub const SPARK: u32 = 5;
/// Flames on a unit's joint ([`crate::fx::Fire`]), where `fires_place.comp` puts them.
pub const FIRE: u32 = 6;
const KINDS: usize = 7;
/// The sparks' of a spray, a quad each.
const SPRAY_VERTICES: u32 = 6 * flares::SPARKS;

/// A beam's ends, as `beams.glsl` reads them: `from`'s w is how bright it is,
/// `to`'s how wide (1: as a beam that stays on).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ribbon {
    pub from: [f32; 4],
    pub to: [f32; 4],
    /// The glow's colour: BT.709, and exposed in the working space as the
    /// shader has it.
    pub glow: [f32; 4],
    /// A plasma's ([`Ribbon::plasma`]): how long it has flown (seconds), its
    /// whole length, how much of it is past `to` and how much room is behind
    /// `from` (metres).
    pub flight: [f32; 4],
    /// Its plasma or its look, from 1 (0: none), its seed, what it is, and
    /// a rocket's shot of the catalogue, from 1.
    pub look: [u32; 4],
    /// A beam's direction across it, and how spread its sheath is; where a
    /// sheet's old edge is from.
    pub side: [f32; 4],
    /// How much is on of a beam ([`Shown::on`]); where a sheet's old edge goes to.
    pub life: [f32; 4],
}

impl Ribbon {
    pub fn new(from: [f32; 3], to: [f32; 3], bright: f32, wide: f32, [r, g, b]: [f32; 3]) -> Self {
        Self {
            from: Vec3::from(from).extend(bright).to_array(),
            to: Vec3::from(to).extend(wide).to_array(),
            glow: [r, g, b, 0.0],
            flight: [0.0; 4],
            look: [0; 4],
            side: [0.0; 4],
            life: [0.0; 4],
        }
    }

    /// Of the catalogue's plasma `which`, `age` seconds into its flight:
    /// `length` long, of which `ahead` is past its `to` (it went into what it
    /// hit) and the rest of what does not show is still in the gun, `room`
    /// behind its `from`.
    pub fn plasma(mut self, which: u8, seed: u32, age: f32, length: f32, ahead: f32, room: f32) -> Self {
        self.flight = [age, length, ahead.max(0.0), room];
        self.look = [which as u32 + 1, seed, BOLT, 0];
        self
    }

    /// A rocket, the catalogue's shot `shot`: the shader's own, and its
    /// exhaust's light.
    pub fn rocket(mut self, shot: u32) -> Self {
        self.look = [0, 0, ROCKET, shot + 1];
        self
    }

    /// The exhaust's light alone of a rocket that is drawn as a model.
    pub fn unseen(mut self) -> Self {
        self.look[0] = 1;
        self
    }

    fn is_unseen(&self) -> bool {
        self.look[2] == ROCKET && self.look[0] != 0
    }

    /// As a beam of the catalogue's look `which`, `age` seconds on by its
    /// stream's clock; `side` is across it.
    pub fn ray(mut self, which: u8, seed: u32, age: f32, side: Vec3, s: &Shown) -> Self {
        self.flight = [age, s.flash, 0.0, 0.0];
        self.look = [which as u32 + 1, seed, RAY, 0];
        self.side = side.extend(s.spread).to_array();
        self.life = s.on;
        self
    }

    /// As what a beam swept since it was from `from` to `to`; how bright it is
    /// there is this one's width.
    pub fn sheet(mut self, seed: u32, from: [f32; 3], to: [f32; 3], ages: Option<[f32; 2]>) -> Self {
        // Normalized ages at the two edges. Both zero denotes exposure blur.
        if let Some([new, old]) = ages {
            self.flight = [new, old, 0.0, 0.0];
        }
        self.look = [0, seed, SHEET, 0];
        self.side = Vec3::from(from).extend(0.0).to_array();
        self.life = Vec3::from(to).extend(0.0).to_array();
        self
    }

    /// How far `eye` is from it, squared.
    fn apart(&self, eye: Vec3) -> f32 {
        let (from, to) = (Vec3::from_slice(&self.from), Vec3::from_slice(&self.to));
        let d = to - from;
        let k = ((eye - from).dot(d) / d.length_squared().max(1e-6)).clamp(0.0, 1.0);
        (from + d * k).distance_squared(eye)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FrameUbo {
    view_proj: [f32; 16],
    cam_pos: [f32; 4],
    pixel: [f32; 4],
    plasmas: [PlasmaUbo; MOST_PLASMAS],
    looks: [LookUbo; MOST_LOOKS],
    flares: [FlareUbo; MOST_BURSTS],
    flare_parts: [[f32; 4]; 2],
    sparks: [SparkUbo; MOST_SPARKS],
    ground: [f32; 4],
}

/// A [`Plasma`] as `beams.glsl` reads it.
#[repr(C)]
#[derive(Clone, Copy)]
struct PlasmaUbo {
    /// Each glow's own colour, exposed, and its falloff; the filaments', and
    /// how many.
    core: [f32; 4],
    envelope: [f32; 4],
    corona: [f32; 4],
    threads: [f32; 4],
    /// And how much of the bolt's colour joins each.
    tinted: [f32; 4],
    /// The envelope's where it is hot; how much it covers.
    hot: [f32; 4],
    /// `tail` and `nose` of the core and the envelope; of the corona, and the
    /// wake's length and brightness.
    shape: [[f32; 4]; 2],
    /// Waves along and across, the warp, the amount.
    stir: [f32; 4],
    /// The flow, the head's gain and length, the bloom.
    flow: [f32; 4],
    /// The filaments' radius, width, pitch and spin; their breakup, and how bright
    /// the diamonds are and how far apart.
    wind: [f32; 4],
    broken: [f32; 4],
}

impl PlasmaUbo {
    const NONE: Self = Self {
        core: [0.0; 4],
        envelope: [0.0; 4],
        corona: [0.0; 4],
        threads: [0.0; 4],
        tinted: [0.0; 4],
        hot: [0.0; 4],
        shape: [[0.0; 4]; 2],
        stir: [0.0; 4],
        flow: [0.0; 4],
        wind: [0.0; 4],
        broken: [0.0; 4],
    };

    /// `exposed`: a BT.709 colour at so many cd/m² as the scene has it, with
    /// its w.
    fn new(p: &Plasma, exposed: impl Fn([f32; 3], f32, f32) -> [f32; 4]) -> Self {
        // Its own colour, or the bolt's: never both.
        let split = |color: Option<[f32; 3]>, nits: f32, w: f32| match color {
            Some(c) => (exposed(c, nits, w), 0.0),
            None => (exposed([0.0; 3], 0.0, w), nits),
        };
        let glow = |g: &Glow| split(g.color, g.nits, g.falloff);
        let (core, core_tint) = glow(&p.core);
        let (envelope, envelope_tint) = glow(&p.envelope);
        let (corona, corona_tint) = glow(&p.corona);
        let (t, f) = (&p.turbulence, &p.filaments);
        let (threads, threads_tint) = split(f.color, f.nits, f.count as f32);
        Self {
            core,
            envelope,
            corona,
            threads,
            // Of `HALO_NITS`, at which the bolts' colours are exposed.
            tinted: [core_tint, envelope_tint, corona_tint, threads_tint].map(|n| n / HALO_NITS),
            hot: exposed(p.hot, p.hot_nits, p.cover),
            shape: [
                [p.core.tail, p.core.nose, p.envelope.tail, p.envelope.nose],
                [p.corona.tail, p.corona.nose, p.wake, p.wake_bright],
            ],
            stir: [t.along, t.across, t.warp, t.amount],
            flow: [t.flow, p.head, p.head_length, p.bloom],
            wind: [f.radius, f.width, f.pitch, f.spin],
            broken: [f.breakup, p.diamonds.bright, p.diamonds.spacing.max(0.1), 0.0],
        }
    }
}

/// A [`BeamLook`] as `beams.glsl` reads it (its `Look`).
type LookUbo = [[f32; 4]; 15];

/// `on`: what is ([`rays::layer`]).
fn look_ubo(l: &BeamLook, on: u32, exposed: impl Fn([f32; 3], f32, f32) -> [f32; 4]) -> LookUbo {
    let is = |bit: u32| if on & bit != 0 { 1.0 } else { 0.0 };
    let falloff = |radius: f32| 0.5 / (radius * radius);
    let (s, w, p, f, a) = (&l.sheath, &l.waves, &l.packets, &l.filaments, &l.arcs);
    let nits = s.nits * is(layer::SHEATH);
    // Its own colour, or the weapon's, which is exposed at `HALO_NITS`.
    let mid = match s.color {
        Some(c) => exposed(c, nits, 0.0),
        None => [0.0, 0.0, 0.0, nits / HALO_NITS],
    };
    // Nothing is drawn farther out than its widest layer shows.
    let mut reach = 2.6 * s.radius;
    if on & layer::CORONA != 0 {
        reach = reach.max(2.6 * l.corona.radius);
    }
    if on & layer::HALO != 0 && l.halo.nits > 0.0 {
        reach = reach.max(2.6 * l.halo.radius);
    }
    let arcs = a.count as f32 * is(layer::ARCS);
    if arcs > 0.0 {
        reach = reach.max(f.radius + 1.4 * a.reach);
    }
    let threads = exposed(
        f.color.unwrap_or(l.core.color),
        f.nits,
        f.count as f32 * is(layer::FILAMENTS),
    );
    [
        exposed(l.core.color, l.core.nits * is(layer::CORE), falloff(l.core.radius)),
        exposed(s.cold, nits, falloff(s.radius)),
        mid,
        exposed(s.hot, nits, l.cover * is(layer::SHEATH)),
        exposed(
            l.corona.color,
            l.corona.nits * is(layer::CORONA),
            falloff(l.corona.radius),
        ),
        exposed(l.halo.color, l.halo.nits * is(layer::HALO), falloff(l.halo.radius)),
        threads,
        [s.along, s.across, s.warp, s.amount],
        [s.flow, s.warp_waves, l.core.stir, l.corona.torn],
        [
            std::f32::consts::TAU / w.length,
            w.speed,
            w.widen * is(layer::WAVES),
            w.brighten * is(layer::WAVES),
        ],
        [p.spacing, p.length, p.speed, p.bright * is(layer::PACKETS)],
        [f.radius, f.width, f.pitch, f.spin],
        [f.breakup, w.uneven, l.bloom, arcs],
        [a.nits, a.reach, a.life, reach],
        [
            l.ends.muzzle * is(layer::ENDS),
            l.ends.impact * is(layer::ENDS),
            l.ends.length,
            0.0,
        ],
    ]
}

/// The beams of the last frame the sim streamed, a tick ago and now.
#[derive(Default)]
pub struct Rows(Vec<(u64, BeamLine, BeamLine)>);

/// The beams in the render world, ascending by entity.
pub fn read() -> Rows {
    use ae_render_sdk::world::Query;
    let (line, line_prev) = crate::feed::ids::<BeamLine>();
    let mut rows = Vec::new();
    for chunk in Query::new(&[line, line_prev]).chunks() {
        // SAFETY: the columns hold these components (the sim's layouts).
        let (now, prev) = unsafe { (chunk.column::<BeamLine>(0), chunk.column::<BeamLine>(1)) };
        for (k, &entity) in chunk.entities().iter().enumerate() {
            rows.push((entity, prev[k], now[k]));
        }
    }
    rows.sort_unstable_by_key(|r| r.0);
    Rows(rows)
}

impl Rows {
    /// The beams as they are `alpha` of the way from the last tick to this
    /// one, by entity. One that something stopped at its gun in either of them
    /// is as long as it is in the other: it neither shrinks nor grows.
    pub fn at(&self, alpha: f32) -> impl Iterator<Item = (u64, [f32; 3], [f32; 3])> {
        let way = |l: &BeamLine| Vec3::from(l.to) - Vec3::from(l.from);
        self.0.iter().map(move |(e, was, now)| {
            let from = Vec3::from(was.from).lerp(Vec3::from(now.from), alpha);
            let (a, b) = (way(was), way(now));
            let way = match (rays::stopped(a), rays::stopped(b)) {
                (true, false) => b,
                (false, true) => a,
                _ => a.lerp(b, alpha),
            };
            (*e, from.to_array(), (from + way).to_array())
        })
    }
}

/// Nearest first within each kind. Preserve beams and bolts before filling
/// the remaining slots with their optional swept surfaces.
fn nearest(all: &[Ribbon], eye: [f32; 3]) -> Vec<u32> {
    let eye = Vec3::from(eye);
    let mut order: Vec<(f32, u32)> = all.iter().zip(0..).map(|(r, k)| (r.apart(eye), k)).collect();
    order.sort_by(|a, b| a.0.total_cmp(&b.0));
    if order.len() > MOST {
        order.sort_by_key(|&(_, i)| all[i as usize].look[2] == SHEET);
        order.truncate(MOST);
    }
    order.into_iter().map(|r| r.1).collect()
}

/// Rank by distance to the orbit target. Ranking by eye distance starves
/// the far side of a battle as the camera turns around it. `tint` takes a glow's colour to the
/// working space.
fn lights<'a>(
    ribbons: impl Iterator<Item = &'a Ribbon>,
    focus: Vec3,
    cat: &Catalogue,
    t: &Tuning,
    tint: impl Fn([f32; 3]) -> [f32; 3],
) -> Vec<Light> {
    let lit = |r: &&Ribbon| r.look[2] != SHEET && (matches!(r.look[2], BOLT | ROCKET) || t.layers & layer::LIGHT != 0);
    let mut candidates: Vec<_> = ribbons.filter(lit).map(|r| (r.apart(focus), r)).collect();
    candidates.sort_unstable_by(|(a, x), (b, y)| a.total_cmp(b).then(x.look[1].cmp(&y.look[1])));
    let made = candidates.into_iter().filter_map(|(_, r)| {
        let (from, to) = (Vec3::from_slice(&r.from), Vec3::from_slice(&r.to));
        let dir = (to - from).try_normalize()?;
        let (power, range) = match r.look[2] {
            ROCKET => {
                let e = cat.shots.get((r.look[3] as usize).checked_sub(1)?)?.exhaust?;
                (e.light.intensity, e.light.range)
            }
            BOLT => {
                let p = cat.plasmas.get((r.look[0] as usize).checked_sub(1)?)?;
                (p.light.intensity, p.light.range)
            }
            RAY => {
                // Its core's, its flash's and a slow swell's; none of its noise.
                let l = cat.looks.get(r.look[0] as usize - 1)?;
                let on = 0.6 * r.life[0] + 0.4 * r.life[1] + 0.5 * r.flight[1];
                let swell = (r.flight[0] * l.waves.speed / l.waves.length * std::f32::consts::TAU).sin();
                let k = on * (1.0 + l.light.stir * swell);
                (l.light.intensity * k, l.light.range)
            }
            _ => return None,
        };
        (power > 0.0).then(|| {
            let light = Light::beam_raw(
                (from + to) * 0.5,
                dir,
                0.5 * from.distance(to),
                tint([r.glow[0], r.glow[1], r.glow[2]]),
                power * r.from[3],
                range,
                LIGHT_RADIUS,
            );
            if t.line_light && r.look[2] == RAY {
                light.along_line()
            } else {
                light
            }
        })
    });
    made.take(t.lights).collect()
}

/// By what they are, each in `order`. How many of each.
fn parted(all: &[Ribbon], order: &[u32]) -> (Vec<Ribbon>, [u32; KINDS]) {
    let mut counts = [0; KINDS];
    for &k in order {
        counts[all[k as usize].look[2] as usize] += 1;
    }
    let mut out = Vec::with_capacity(order.len());
    for kind in (0..KINDS as u32).filter(|k| counts[*k as usize] > 0) {
        let of = |k: &&u32| all[**k as usize].look[2] == kind;
        out.extend(order.iter().filter(of).map(|&k| all[k as usize]));
    }
    (out, counts)
}

/// A fire as `fires_place.comp` reads it.
#[repr(C)]
#[derive(Clone, Copy)]
struct Asked {
    row: u32,
    bone: u32,
    seed: u32,
    slot: u32,
    offset: [f32; 4],
    near: [f32; 4],
}
/// What it writes of one (`fires.glsl`), and keeps of its gas.
const PLACED_BYTES: usize = 80;
const KEPT_BYTES: usize = 32;

/// The fires' buffers: what is asked for, where each is, and where their gas
/// was.
#[derive(Clone, Copy)]
pub struct Fires {
    pub asked: BufferId,
    pub placed: BufferId,
    pub kept: BufferId,
}

impl Fires {
    pub fn new<M>(g: &mut Graph<M>) -> Self {
        let bytes = |one: usize| (MOST_FIRES * one) as u64;
        let storage = vk::BUFFER_STORAGE;
        Self {
            asked: g.buffer("fires.asked", bytes(size_of::<Asked>()), storage, Class::Upload),
            placed: g.buffer("fires.placed", bytes(PLACED_BYTES), storage, Class::Transient),
            kept: g.buffer("fires.kept", bytes(KEPT_BYTES), storage, Class::State),
        }
    }
}

/// A fragment's in a [`Capture`].
const NODE_BYTES: u64 = 16;

/// How many the pool holds for each of the picture's pixels, on average. In
/// the fight of 400 a side the most asked for was 4.0 close up (30 m) and 6.6
/// as the camera dived among the beams (about 20 m), and from one frame to the
/// next it grows faster than the cut follows (effects_budget.comp): what finds
/// the pool full flashes.
const NODES_PER_PIXEL: u64 = 8;

/// The bits of a node's link (`EFFECT_LINK_BITS` in effects_oit.glsl): nodes
/// count from one.
const LINK_BITS: u32 = 25;

/// Sparse lists shared by the effect draws and full-resolution packet walk.
/// Two counters, the cut, a fragment count per tile, a head per pixel, then a pool
/// of four-word nodes shared across the screen (effects_oit.glsl).
#[derive(Clone, Copy)]
pub struct Capture {
    pub buffer: BufferId,
    header_bytes: u64,
    tile_bytes: u64,
    nodes: u32,
}

impl Capture {
    /// At most `most` bytes: what the device's shaders may bind.
    pub fn new<M>(g: &mut Graph<M>, (w, h): (u32, u32), most: u64) -> Option<Self> {
        let pixels = u64::from(w) * u64::from(h);
        let tiles = u64::from(w.div_ceil(16)) * u64::from(h.div_ceil(16));
        let tile_bytes = 4 * (3 + tiles);
        // Align the four-word records for vector loads and stores.
        let header_bytes = (tile_bytes + 4 * pixels).next_multiple_of(16);
        // At very large extents even the header may not fit, so use the
        // overlay.
        let nodes = (NODES_PER_PIXEL * pixels)
            .min(most.saturating_sub(header_bytes) / NODE_BYTES)
            .min((1 << LINK_BITS) - 1);
        if nodes == 0 {
            return None;
        }
        let buffer = g.buffer(
            "effects.fragments",
            header_bytes + NODE_BYTES * nodes,
            vk::BUFFER_STORAGE | vk::BUFFER_TRANSFER_DST,
            // Only the count and the cut are kept, for the next frame: one
            // copy for all the frames in flight.
            Class::State,
        );
        Some(Self {
            buffer,
            header_bytes,
            tile_bytes,
            nodes: nodes as u32,
        })
    }
}

/// The pass that draws them.
pub struct Beams {
    capture: Option<Capture>,
    pub rows: Rows,
    pub rays: Rays,
    pub flares: Flares,
    /// One a kind, and its vertices.
    pipelines: [(PipelineId, u32); KINDS],
    fires: Fires,
    /// The age of the fire in each slot the last frame drew.
    burnt: Vec<Option<f32>>,
    frame: BufferId,
    table: BufferId,
    list: BufferId,
    sampler: SamplerId,
    noise: Noise,
    depth: ImageId,
    slopes: ImageId,
    exposure: ImageId,
    /// How many of each kind are in the list, and where the sprays are that
    /// fly, after it.
    drawn: [u32; KINDS],
    sprays: Vec<(u32, u32)>,
    /// The beams that the effect editor has on, and the height of the water its
    /// shots meet.
    pub staged: Vec<(u64, [f32; 3], [f32; 3])>,
    pub wet: Option<f32>,
}

// Two independent fields in RG. BA is the same pair one slice ahead:
// a bilinear lookup and a mix give two trilinear samples (plasma_noise.glsl).
const NOISE_SIDE: u32 = 256;

fn plasma_noise() -> Vec<u8> {
    let pair = |x: u32, y: u32| {
        let mut h = x % NOISE_SIDE + (y % NOISE_SIDE) * NOISE_SIDE;
        h ^= h >> 16;
        h = h.wrapping_mul(0x7feb_352d);
        h ^= h >> 15;
        h = h.wrapping_mul(0x846c_a68b);
        h ^= h >> 16;
        [h as u8, (h >> 8) as u8]
    };
    let mut pixels = Vec::with_capacity((4 * NOISE_SIDE * NOISE_SIDE) as usize);
    for y in 0..NOISE_SIDE {
        for x in 0..NOISE_SIDE {
            pixels.extend(pair(x, y));
            pixels.extend(pair(x + 37, y + 17));
        }
    }
    pixels
}

/// The noise's tile and its sampler: the beams' and the particles'.
#[derive(Clone, Copy)]
pub struct Noise {
    pub tile: AssetId,
    pub sampler: SamplerId,
}

impl Noise {
    pub fn declare<M>(g: &mut Graph<M>) -> Self {
        Self {
            tile: g.texels(
                "beams.noise",
                vk::FORMAT_R8G8B8A8_UNORM,
                NOISE_SIDE,
                NOISE_SIDE,
                0,
                &plasma_noise(),
            ),
            sampler: g.sampler(&Sampler {
                mag: tvk::FILTER_LINEAR,
                min: tvk::FILTER_LINEAR,
                mipmap: tvk::MIPMAP_NEAREST,
                address: [tvk::ADDRESS_REPEAT; 3],
                compare: None,
                anisotropy: 0.0,
                min_lod: 0.0,
                max_lod: 0.0,
                border: tvk::BORDER_FLOAT_TRANSPARENT_BLACK,
            }),
        }
    }
}

impl Beams {
    #[allow(clippy::too_many_arguments)]
    pub fn declare<M: 'static>(
        g: &mut Graph<M>,
        targets: Targets,
        slopes: ImageId,
        exposure: ImageId,
        capture: Option<Capture>,
        fires: Fires,
        noise: Noise,
        get: impl Fn(&mut M) -> &Beams + Copy + 'static,
    ) -> Self {
        let mut draws = |name, vertex, fragment, topology, cull| {
            g.pipeline(&Pipeline::Graphics {
                name,
                vertex,
                fragment,
                topology,
                polygon: tvk::POLYGON_FILL,
                cull,
                depth: None,
                colors: vec![
                    ColorTarget::new(SCENE_FORMAT, Blend::Premultiplied),
                    ColorTarget::new(GLOW_FORMAT, Blend::Premultiplied),
                ],
                flags: 0,
                extra: Extra::default(),
            })
        };
        let strip = tvk::TOPOLOGY_TRIANGLE_STRIP;
        let sheets = draws(
            "sweep",
            spirv!("sweep.vert"),
            if capture.is_some() {
                spirv!("sweep_oit.frag")
            } else {
                spirv!("sweep.frag")
            },
            strip,
            tvk::CULL_NONE,
        );
        // A box's far faces alone, so the eye may be in it: each pixel once. (The
        // strip winds so that they are the front ones.)
        let rays = draws(
            "rays",
            spirv!("rays.vert"),
            if capture.is_some() {
                spirv!("rays_oit.frag")
            } else {
                spirv!("rays.frag")
            },
            strip,
            tvk::CULL_BACK,
        );
        let bolts = draws(
            "bolts",
            spirv!("bolts.vert"),
            if capture.is_some() {
                spirv!("bolts_oit.frag")
            } else {
                spirv!("bolts.frag")
            },
            strip,
            tvk::CULL_BACK,
        );
        let rockets = draws(
            "rockets",
            spirv!("rockets.vert"),
            if capture.is_some() {
                spirv!("rockets_oit.frag")
            } else {
                spirv!("rockets.frag")
            },
            tvk::TOPOLOGY_TRIANGLE_LIST,
            tvk::CULL_BACK,
        );
        let flares = draws(
            "flares",
            spirv!("flares.vert"),
            if capture.is_some() {
                spirv!("flares_oit.frag")
            } else {
                spirv!("flares.frag")
            },
            strip,
            tvk::CULL_BACK,
        );
        let sparks = draws(
            "sparks",
            spirv!("sparks.vert"),
            if capture.is_some() {
                spirv!("sparks_oit.frag")
            } else {
                spirv!("sparks.frag")
            },
            tvk::TOPOLOGY_TRIANGLE_LIST,
            tvk::CULL_NONE,
        );
        let flames = draws(
            "fires",
            spirv!("fires.vert"),
            if capture.is_some() {
                spirv!("fires_oit.frag")
            } else {
                spirv!("fires.frag")
            },
            strip,
            tvk::CULL_BACK,
        );
        let uniform = |g: &mut Graph<M>, name: &str, bytes: usize| {
            g.buffer(name, bytes as u64, vk::BUFFER_UNIFORM, Class::Upload)
        };
        let frame = uniform(g, "beams.frame", size_of::<FrameUbo>());
        let table = uniform(g, "beams.handles", 4 * TABLE_WORDS);
        let list = g.buffer(
            "beams.list",
            ((SPRAYS + MOST_SPRAYS) * size_of::<Ribbon>()) as u64,
            vk::BUFFER_STORAGE,
            Class::Upload,
        );
        let sampler = g.sampler(&Sampler {
            mag: tvk::FILTER_NEAREST,
            min: tvk::FILTER_NEAREST,
            mipmap: tvk::MIPMAP_NEAREST,
            address: [tvk::ADDRESS_CLAMP_TO_EDGE; 3],
            compare: None,
            anisotropy: 0.0,
            min_lod: 0.0,
            max_lod: 0.0,
            border: tvk::BORDER_FLOAT_TRANSPARENT_BLACK,
        });
        let mut pass = Pass::raster("beams")
            .color(targets.scene, LoadOp::Load)
            .color(targets.glow, LoadOp::Load)
            .sampled(targets.depth, ShaderStage::Fragment)
            .sampled(slopes, ShaderStage::Vertex)
            .uniform(frame, ShaderStage::Graphics)
            .uniform(table, ShaderStage::Graphics)
            .read(fires.placed, ShaderStage::Vertex)
            .read(list, ShaderStage::Vertex);
        if let Some(c) = capture {
            let budget = g.pipeline(&Pipeline::Compute {
                name: "effects budget",
                code: spirv!("effects_budget.comp"),
                flags: 0,
                spec: Vec::new(),
            });
            g.add_pass(
                Pass::compute("effects budget")
                    .read_write(c.buffer, ShaderStage::Compute)
                    .executes(move |_: &mut M, r| {
                        let push = Push {
                            words: [r.storage_buffer(c.buffer), c.nodes, 0, 0],
                            ..Push::default()
                        };
                        r.bind(budget);
                        r.push(&push);
                        r.dispatch(1, 1, 1);
                    }),
            );
            g.add_pass(
                Pass::transfer("effects clear")
                    .transfer_dst(c.buffer)
                    .executes(move |m: &mut M, r| {
                        // Empty tiles never read pixel heads.
                        let bytes = if get(m).capturing() {
                            c.header_bytes
                        } else {
                            c.tile_bytes
                        };
                        // All but the cut.
                        r.fill(c.buffer, 0, 8, 0);
                        r.fill(c.buffer, 12, bytes - 12, 0);
                    }),
            );
            // It only reads the exposure, the last frame's: as a writer it
            // comes before the metering, which a reader would follow.
            pass = pass
                .read_write(c.buffer, ShaderStage::Fragment)
                .image_read_write(exposure, ShaderStage::Fragment);
        }
        g.add_pass(pass.executes(move |m: &mut M, r| {
            let s = get(m);
            let mut first = 0;
            let mut draws = [(0, 0); KINDS];
            for (draw, count) in draws.iter_mut().zip(s.drawn) {
                *draw = (first, count);
                first += count;
            }
            let kind = |r: &mut Recorder<'_>, k: usize| {
                let ((pipeline, vertices), (first, count)) = (s.pipelines[k], draws[k]);
                if count > 0 {
                    r.bind(pipeline);
                    let words = [r.uniform(s.frame), r.sampler(s.sampler), r.uniform(s.table), first];
                    r.push_words(0, &words);
                    r.draw(vertices, count);
                }
            };
            // Each over those before it; captured, the first are the last to
            // find the pool full, so the wide faint sheets go last.
            if s.capture.is_none() {
                (0..KINDS).for_each(|k| kind(r, k));
            }
            let (pipeline, vertices) = s.pipelines[SPARK as usize];
            for &(at, count) in &s.sprays {
                r.bind(pipeline);
                let words = [
                    r.uniform(s.frame),
                    r.sampler(s.sampler),
                    r.uniform(s.table),
                    SPRAYS as u32 + at,
                ];
                r.push_words(0, &words);
                r.draw(vertices, count);
            }
            if s.capture.is_some() {
                (0..KINDS).rev().for_each(|k| kind(r, k));
            }
        }));
        Self {
            capture,
            rows: Rows::default(),
            rays: Rays::default(),
            flares: Flares::default(),
            pipelines: [
                (sheets, 4),
                (rays, 14),
                (bolts, 14),
                (rockets, 6 * (10 * 5 + 4 * 2)), // five rings and four two-sided fins
                (flares, 14),
                (sparks, SPRAY_VERTICES),
                (flames, 14),
            ],
            fires,
            burnt: vec![None; MOST_FIRES],
            frame,
            table,
            list,
            sampler,
            noise,
            depth: targets.depth,
            slopes,
            exposure,
            drawn: [0; KINDS],
            sprays: Vec::new(),
            staged: Vec::new(),
            wet: None,
        }
    }

    /// Nothing of the beams and the shots there were stays.
    pub fn clear(&mut self) {
        self.rays.clear();
        self.flares.clear();
    }

    /// This frame's beams, `alpha` into its tick as `observer` sees them at
    /// `now`, the settings' with them; what they burn (`burns`), the ends of
    /// the shots that go off (`shots`), the rows of a new tick (`fresh`), and
    /// what all that leaves
    /// ([`Flares::left`]).
    pub fn advance(
        &mut self,
        c: &Config,
        f: &FrameData,
        (now, alpha, observer): (f32, f32, u32),
        burns: &[Vec2],
        shots: &[Shot],
        fresh: Option<&Feed>,
    ) {
        let (cat, t) = (crate::fx::catalogue(), rays::tuning());
        let shown = match c.beams_show {
            0 => Vec::new(),
            n => rays::show(n, Vec3::from_slice(&f.focus), now, c.converge),
        };
        let shown = shown.into_iter().chain(self.staged.iter().copied());
        if self.rays.follow(now, observer, self.rows.at(alpha).chain(shown)) {
            self.flares.clear();
        }
        let tall = mat(&f.view_proj).row(1).truncate().length();
        let eye = Vec3::new(f.eye[0], f.eye[1], f.eye[2]);
        let pixels = 0.5 * tall * f.height.max(1) as f32;
        let water = self.wet.or(c.ground.water_level.filter(|_| c.water));
        self.flares.begin(now, eye, pixels, water);
        for shot in shots {
            self.flares.shot(cat, &t, *shot);
        }
        if let Some(feed) = fresh {
            self.rays.stand(feed);
        }
        self.rays.ends(cat, &t, burns, &mut self.flares);
    }

    /// What it draws of them (after [`Self::advance`]), with the shots' lines
    /// (`flashes`) and the fires, and their lights into `lit`.
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        c: &Config,
        f: &FrameData,
        flashes: &[Ribbon],
        fires: &[Fire],
        ix: &Indices<'_>,
        lit: &mut Vec<Light>,
        up: &mut Uploads,
    ) {
        let (cat, t) = (crate::fx::catalogue(), rays::tuning());
        let mut ribbons = flashes.to_vec();
        self.rays.draw(cat, &mut ribbons);
        let mut order = nearest(&ribbons, [f.eye[0], f.eye[1], f.eye[2]]);
        let near = order.iter().map(|&k| &ribbons[k as usize]);
        let focus = Vec3::from_slice(&f.focus);
        lit.extend(lights(near, focus, cat, &t, |glow| c.working.unit_tint(glow)));
        order.retain(|&k| !ribbons[k as usize].is_unseen());
        // The farthest first, as they cover each other; but the nearest where
        // they are captured and sorted later: what finds the pool full is
        // drawn behind the rest, and then it is behind.
        if self.capture.is_none() {
            order.reverse();
        }
        let (mut ribbons, drawn) = parted(&ribbons, &order);
        self.drawn = drawn;
        let flares = self.flares.draw(cat, &t, focus, |glow| c.working.unit_tint(glow), lit);
        self.drawn[FLARE as usize] = flares.len() as u32;
        ribbons.extend(flares);
        ribbons.extend(self.fires(c, f, fires, lit, up));
        // The sprays are written once, whatever is drawn.
        let fresh = f.flags & FRAME_STATE_FRESH != 0;
        self.flares.sprays.write(f.upload_copies as usize, fresh, |at, run| {
            let at = (SPRAYS + at) * size_of::<Ribbon>();
            up.write(self.list, at as u64, slice_bytes(run));
        });
        self.sprays.clear();
        self.sprays.extend(self.flares.sprays.runs());
        if ribbons.is_empty() && self.sprays.is_empty() {
            return;
        }
        let exposed = |tint: [f32; 3], nits: f32, w: f32| {
            let k = nits * crate::lighting::exposure(c.ev100);
            let [r, g, b] = c.working.from_709(tint);
            [r * k, g * k, b * k, w]
        };
        // The projection's y scale: the view turns, it does not stretch.
        let tall = mat(&f.view_proj).row(1).truncate().length();
        let mut plasmas = [PlasmaUbo::NONE; MOST_PLASMAS];
        for (to, p) in plasmas.iter_mut().zip(&cat.plasmas) {
            *to = PlasmaUbo::new(p, exposed);
        }
        let mut looks = [[[0.0; 4]; 15]; MOST_LOOKS];
        for (to, l) in looks.iter_mut().zip(&cat.looks) {
            *to = look_ubo(l, t.layers, exposed);
        }
        let mut flares = [[[0.0; 4]; 10]; MOST_BURSTS];
        for (to, b) in flares.iter_mut().zip(&cat.bursts) {
            *to = flares::flare_ubo(&b.flare, HALO_NITS, &exposed);
        }
        let mut sparks = [[[0.0; 4]; 6]; MOST_SPARKS];
        for (to, s) in sparks.iter_mut().zip(&cat.sparks) {
            *to = flares::spark_ubo(s, &exposed);
        }
        let ubo = FrameUbo {
            view_proj: f.view_proj,
            cam_pos: [f.eye[0], f.eye[1], f.eye[2], f.clip[0]],
            pixel: [
                2.0 / (tall.max(1e-6) * f.height.max(1) as f32),
                f.lod[1],
                WIDTH,
                c.ev100,
            ],
            plasmas,
            looks,
            flares,
            flare_parts: flares::shown_parts(t.parts),
            sparks,
            ground: [
                c.ground.cell_size,
                1.0 / (c.ground.cells.0 + 1) as f32,
                1.0 / (c.ground.cells.1 + 1) as f32,
                0.0,
            ],
        };
        for r in &mut ribbons {
            if r.look[2] == ROCKET {
                let sun = c.sun_lux * crate::lighting::exposure(c.ev100) / std::f32::consts::PI;
                r.side = crate::frame::sun_direction().extend(sun).to_array();
            }
            r.glow = exposed([r.glow[0], r.glow[1], r.glow[2]], HALO_NITS, r.glow[3]);
        }
        up.write(self.frame, 0, bytes_of(&ubo));
        if !ribbons.is_empty() {
            up.write(self.list, 0, slice_bytes(&ribbons));
        }
        let mut table = [ae_render_sdk::abi::table::NO_INDEX; TABLE_WORDS];
        table[..4].copy_from_slice(&[
            ix.sampled(self.depth),
            ix.uniform(self.frame),
            ix.storage_buffer(self.list),
            ix.sampled(self.slopes),
        ]);
        if let Some(c) = self.capture {
            table[4] = ix.storage_buffer(c.buffer);
            table[5] = c.nodes;
            table[6] = ix.storage_image(self.exposure);
        }
        table[7] = ix.asset(self.noise.tile)[0];
        table[8] = ix.sampler(self.noise.sampler);
        table[9] = ix.storage_buffer(self.fires.placed);
        up.write_pod(self.table, 0, &table);
    }

    /// The nearest of `fires`, in the order they are drawn, and what places
    /// them; the light of the closest to the camera target.
    fn fires(
        &mut self,
        c: &Config,
        f: &FrameData,
        fires: &[Fire],
        lit: &mut Vec<Light>,
        up: &mut Uploads,
    ) -> Vec<Ribbon> {
        let eye = Vec3::new(f.eye[0], f.eye[1], f.eye[2]);
        // (Their ground is about as high as what the camera looks at.)
        let at = |x: &Fire| Vec3::from(x.near) + Vec3::Y * f.focus[1];
        let sorted = |from: Vec3| {
            let mut order: Vec<(f32, u32)> = (0..).zip(fires).map(|(k, x)| (at(x).distance(from), k)).collect();
            order.sort_by(|a, b| a.0.total_cmp(&b.0));
            order
        };
        for (_, k) in sorted(Vec3::from_slice(&f.focus))
            .into_iter()
            .filter(|(_, k)| fires[*k as usize].look.light > 0.0)
            .take(FIRE_LIGHTS)
        {
            let x = &fires[k as usize];
            let beat = x.age * 9.0 + (x.seed & 255) as f32;
            let flicker = 0.8 + 0.12 * beat.sin() + 0.08 * (2.3 * beat).sin();
            let light = x.look.light * x.on * flicker * x.scale;
            let over = Vec3::Y * 0.35 * x.look.height * x.scale;
            let place = Vec3::from(x.near) + over;
            let tint = c.working.unit_tint(x.look.tint);
            let radius = FIRE_LIGHT_RADIUS * x.scale;
            lit.push(Light::point_raw(place, tint, light, x.look.range, radius).on_ground(true));
        }
        let mut order = sorted(eye);
        order.truncate(MOST_FIRES);
        if self.capture.is_none() {
            order.reverse();
        }
        self.drawn[FIRE as usize] = order.len() as u32;
        let (mut asked, mut ribbons) = (Vec::new(), Vec::new());
        let fresh = f.flags & FRAME_STATE_FRESH != 0;
        let burnt = std::mem::replace(&mut self.burnt, vec![None; MOST_FIRES]);
        for (_, k) in order {
            let x = &fires[k as usize];
            let [a, b, d] = x.offset;
            // (A slot's next fire is younger than its last.)
            let since = burnt[x.slot as usize].map_or(-1.0, |age| x.age - age);
            let since = if fresh { -1.0 } else { since };
            self.burnt[x.slot as usize] = Some(x.age);
            asked.push(Asked {
                row: x.row,
                bone: x.bone,
                seed: x.seed,
                slot: x.slot,
                offset: [a, b, d, x.look.height * x.scale],
                near: [x.near[0], x.near[1], x.near[2], since],
            });
            let size = [x.look.width, x.look.height, x.look.wound].map(|m| m * x.scale);
            let mut r = Ribbon::new(x.near, size, x.on, 0.0, [0.0; 3]);
            r.flight[..2].copy_from_slice(&[x.age, x.look.glow]);
            r.look = [0, x.seed, FIRE, x.look.look as u32];
            let [red, green, blue] = x.look.tint;
            r.life = [red, green, blue, 0.0];
            ribbons.push(r);
        }
        if !asked.is_empty() {
            up.write(self.fires.asked, 0, slice_bytes(&asked));
        }
        ribbons
    }

    /// How many fires there are to place.
    pub fn burning(&self) -> u32 {
        self.drawn[FIRE as usize]
    }

    pub fn capturing(&self) -> bool {
        self.capture.is_some() && (self.drawn.iter().any(|&n| n != 0) || !self.sprays.is_empty())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(z: f32, to: f32) -> BeamLine {
        BeamLine {
            from: [0.0, 2.0, z],
            to: [to, 2.0, z],
        }
    }

    #[test]
    fn beams_move_between_ticks_and_the_nearest_come_first() {
        let rows = Rows(vec![
            (3, line(50.0, 100.0), line(50.0, 100.0)),
            (4, line(0.0, 100.0), line(4.0, 80.0)),
        ]);
        let at: Vec<_> = rows.at(0.25).collect();
        assert_eq!(at[1], (4, [0.0, 2.0, 1.0], [95.0, 2.0, 1.0]));
        // Beside the middle of both, not near an end.
        let from = |z: f32| {
            let all: Vec<Ribbon> = at
                .iter()
                .map(|&(_, from, to)| Ribbon::new(from, to, 1.0, 1.0, HALO))
                .collect();
            all[nearest(&all, [50.0, 2.0, z])[0] as usize].from[2]
        };
        assert_eq!((from(-10.0), from(60.0)), (1.0, 50.0));
    }

    #[test]
    fn each_kind_is_together_and_what_covers_the_farthest_first() {
        let at = |z: f32| Ribbon::new([0.0, 0.0, z], [9.0, 0.0, z], 1.0, 1.0, HALO);
        let bolt = |z: f32| at(z).plasma(0, 1, 0.0, 9.0, 0.0, 0.0);
        let ray = |z: f32| {
            at(z).ray(
                0,
                1,
                0.0,
                Vec3::Y,
                &rays::shown(&crate::fx::tests::cat().looks[0].life, 1.0, None),
            )
        };
        let sheet = |z: f32| at(z).sheet(1, [0.0; 3], [9.0; 3], None);
        let mut crowded = vec![sheet(1.0); MOST];
        crowded.push(ray(20.0));
        assert!(nearest(&crowded, [0.0; 3]).contains(&(MOST as u32)));
        let all = [bolt(10.0), ray(20.0), sheet(30.0), bolt(50.0), sheet(5.0), ray(40.0)];
        let mut order = nearest(&all, [0.0; 3]);
        order.reverse();
        let (all, counts) = parted(&all, &order);
        assert_eq!(counts, [2, 2, 2, 0, 0, 0, 0]);
        let order: Vec<f32> = all.iter().map(|r| r.from[2]).collect();
        assert_eq!(order, [30.0, 5.0, 40.0, 20.0, 50.0, 10.0]);
    }

    #[test]
    fn the_nearest_light_what_is_round_them() {
        let (cat, t) = (crate::fx::tests::cat(), Tuning::default());
        let (looks, plasmas) = (&cat.looks, &cat.plasmas);
        let long = |z: f32, to: f32| Ribbon::new([0.0, 2.0, z], [to, 2.0, z], 1.0, 1.0, HALO);
        let lit = |r: &[Ribbon], t: &Tuning| -> Vec<Light> { lights(r.iter(), Vec3::ZERO, cat, t, |_| [1.0; 3]) };
        let ribbons: Vec<Ribbon> = (0..MOST_LIGHTS + 1)
            .map(|k| long(k as f32, 40.0).plasma(0, 1, 0.0, 9.0, 0.0, 0.0))
            .collect();
        let all = lit(&ribbons, &t);
        assert_eq!((ribbons.len(), all.len()), (MOST_LIGHTS + 1, MOST_LIGHTS));
        assert_eq!((all[0].position, all[0].half_length), ([20.0, 2.0, 0.0], 20.0));
        assert_eq!(all[0].direction, [1.0, 0.0, 0.0]);
        // Both views must light the same two beams straddling the target,
        // even with a zero-length bolt right on it.
        let focus = Vec3::new(20.0, 2.0, 49.5);
        let limited = Tuning { lights: 2, ..t };
        let mut field = ribbons.clone();
        field.push(Ribbon::new(focus.into(), focus.into(), 1.0, 1.0, HALO).plasma(0, 2, 0.0, 0.0, 0.0, 0.0));
        for eye in [[0.0; 3], [0.0, 0.0, 100.0]] {
            let order = nearest(&field, eye);
            let near = order.iter().map(|&k| &field[k as usize]);
            let selected = lights(near, focus, cat, &limited, |_| [1.0; 3]);
            let mut depths: Vec<_> = selected.iter().map(|l| l.position[2] as i32).collect();
            depths.sort_unstable();
            assert_eq!(depths, [49, 50]);
        }
        // What a beam swept gives none; nor does one of no length.
        let bolt = long(0.0, 9.0).plasma(0, 1, 0.0, 9.0, 0.0, 0.0);
        assert_eq!(lit(&[bolt], &t)[0].intensity(), plasmas[0].light.intensity);
        assert_eq!(lit(&[bolt], &t)[0].range, plasmas[0].light.range);
        // A rocket's is its exhaust's, seen or not; none with no shot of the catalogue.
        let burns = cat.shots.iter().position(|s| s.name == "rocket").expect("the rocket");
        let exhaust = cat.shots[burns].exhaust.expect("it burns");
        let burns = burns as u32;
        for rocket in [long(0.0, 9.0).rocket(burns), long(0.0, 9.0).rocket(burns).unseen()] {
            let light = lit(&[rocket], &t)[0];
            assert_eq!(
                (light.intensity(), light.range),
                (exhaust.light.intensity, exhaust.light.range)
            );
        }
        assert!(lit(&[long(0.0, 9.0).rocket(99)], &t).is_empty());
        assert!(
            lit(
                &[
                    bolt.sheet(1, [0.0; 3], [9.0; 3], None),
                    long(0.0, 0.0).plasma(0, 1, 0.0, 9.0, 0.0, 0.0)
                ],
                &t
            )
            .is_empty()
        );
        // A beam's goes with it as it goes off, and with its switch.
        let ray = |off: Option<f32>| long(0.0, 9.0).ray(0, 1, 0.0, Vec3::Y, &rays::shown(&looks[0].life, 5.0, off));
        let (on, going) = (lit(&[ray(None)], &t)[0], lit(&[ray(Some(0.03))], &t)[0]);
        assert!(going.intensity() > 0.0 && going.intensity() < 0.3 * on.intensity());
        let dark = Tuning {
            layers: t.layers & !layer::LIGHT,
            ..t
        };
        assert!(lit(&[ray(None)], &dark).is_empty());
    }
}
