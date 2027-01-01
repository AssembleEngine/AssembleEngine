//! The zoomed-out icons: a shape per role in the side's colour over the units, once they are about as
//! small on the screen as it. Units whose icons would overlap share one
//! (`clusters.rs`). Drawn over the tonemapped image, so the colours are the
//! display's own; behind a hill they are fainter, as the radar dots are
//! (`radar.rs`, which is all that shows a radar contact).
//!
//! Settings (`--set KEY=VALUE`):
//! * `icons`: 0 turns them off: every unit is drawn at every distance (1).
//! * `icons.size`: a light unit's icon, pixels on a screen 1080 high (16).
//! * `icons.group`: 1 (default) groups, 0 an icon a unit.
//! * `icons.spacing`: units group within this many icon widths (1: where their
//!   icons would overlap).
//! * `icons.crowd`: an icon with more than this many icons of its side's
//!   other roles around it is left at its units' middle, not moved off them
//!   (8; 0: every icon is moved off those it overlaps).
//! * `icons.few`: with no more icons than this in all, `icons.crowd` leaves
//!   none in place (1000).
//! * `icons.counts`: 1 writes a group's count under it.
//! * `icons.fade_start`, `icons.fade_end`: a unit's icon fades in from where
//!   the unit is `fade_start` times as wide on the screen as its icon (0.5)
//!   to where it is `fade_end` times (0.3); from there only the icon is drawn,
//!   nothing of the unit (no model, shadow, reflection or lights). The fade
//!   is even in the camera's distance.
//! * `icons.hard`: 1 switches at once, at `fade_end`, in place of the fade.
//! * `icons.delay`: seconds the camera's distance is still before a zoom has
//!   ended and the groups change (0.12).
//! * `icons.steps`: 1 changes the groups at every step of a zoom, not once it
//!   has ended.
//! * `icons.white`: 1 fills a selected icon white in place of the rim.
//! * `icons.demo`: 1 shows a third of one's own units as selected (captures).

use crate::clusters::{self, Axes, Clusters, Move, Role, Unit, Zoom};
use crate::feed::{ATTR_CLASS, ATTR_PREV_X, ATTR_PREV_Y, ATTR_RADIUS, ATTR_X, ATTR_Y, Feed, Shown};
use crate::frame::mat;
use crate::options;
use crate::program::{TABLE_WORDS, bytes_of};
use crate::settings::Config;
use crate::terrain::Targets;
use ae_render_sdk::abi::module::{DISPLAY_FORMAT, FrameData};
use ae_render_sdk::abi::table::vk as tvk;
use ae_render_sdk::scene::*;
use ae_render_sdk::{spirv, vk};
use std::cell::RefCell;

/// The sides' colours (sRGB): blue and orange-red, then more that stay
/// apart from them for the colour-blind.
const SIDES: [[f32; 3]; 6] = [
    [0.20, 0.55, 1.00],
    [1.00, 0.36, 0.12],
    [0.98, 0.84, 0.20],
    [0.10, 0.78, 0.60],
    [0.90, 0.55, 0.85],
    [0.92, 0.92, 0.92],
];

/// The roles by `Look.class` (`SKIRMISH_LOOKS`'s order). For the prototype:
/// they belong in the content's definitions.
const ROLES: [Role; 24] = [
    Role::Building,   // the factory
    Role::Light,      // scout
    Role::Heavy,      // heavy
    Role::Amphibious, // amphibian
    Role::Gunner,     // gunner
    Role::Light,      // alien
    Role::Heavy,      // orc
    Role::Amphibious, // frog
    Role::Gunner,     // demon
    Role::Building,   // den
    Role::Jet,        // jet
    Role::Gunship,    // gunship
    Role::Jet,        // dragon
    Role::Gunship,    // drake
    Role::Scout,      // drone
    Role::Scout,      // imp
    Role::Building,   // shipyard
    Role::Ship,       // battleship
    Role::Submarine,  // submarine
    Role::Heavy,      // crawler
    Role::Building,   // wharf
    Role::Ship,       // galleon
    Role::Submarine,  // shark
    Role::Heavy,      // crab
];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// `icons=0`: no icons, no unit dropped for one.
    pub on: bool,
    pub size: f32,
    /// 0: no groups.
    pub spacing: f32,
    /// [`Clusters::crowd`] and [`Clusters::few`].
    pub crowd: u32,
    pub few: u32,
    pub counts: bool,
    pub hard: bool,
    pub steps: bool,
    /// Seconds the camera's distance is still before a zoom has ended.
    pub delay: f32,
    /// The unit's width on the screen, of its icon's, where the fade
    /// starts and where it ends.
    pub fade: [f32; 2],
    pub white: bool,
    pub demo: bool,
}

impl Settings {
    pub fn new(env: &Env) -> Self {
        Self {
            on: env.get(&options::ICONS),
            size: env.get(&options::ICON_SIZE),
            spacing: match env.get(&options::ICON_GROUPS) {
                true => env.get(&options::ICON_SPACING),
                false => 0.0,
            },
            crowd: env.get(&options::ICON_CROWD),
            few: env.get(&options::ICON_FEW),
            counts: env.get(&options::ICON_COUNTS),
            hard: env.get(&options::ICON_HARD),
            steps: env.get(&options::ICON_STEPS),
            delay: env.get(&options::ICON_DELAY),
            fade: {
                let end = env.get(&options::ICON_FADE_END);
                [env.get(&options::ICON_FADE_START).max(end), end]
            },
            white: env.get(&options::ICON_WHITE),
            demo: env.setting_or("icons.demo", 0u8) != 0,
        }
    }
}

/// How much of a unit's icon shows (0 to 1, as `icons.vert` has it): its
/// `role`'s icon `pixels` wide for a unit `wide` pixels wide.
fn shown(fade: [f32; 2], hard: bool, pixels: f32, wide: f32) -> f32 {
    // Doublings of the camera's distance past where the unit is as wide.
    let smaller = (pixels / wide.max(1e-6)).log2();
    let [start, end] = fade.map(f32::log2);
    if hard || start - end < 1e-4 {
        f32::from(smaller >= -end)
    } else {
        ((smaller + start) / (start - end)).clamp(0.0, 1.0)
    }
}

/// Per unit class (`ATTR_CLASS`), the pixels wide under which only its
/// icon is drawn, for a screen `height` pixels high (`units_common.glsl`'s
/// `iconDrop`); 0 for a class with no icon (the blip's, the props'), and
/// for all without icons.
pub fn drop_pixels<const N: usize>(s: &Settings, looks: u32, height: f32) -> [f32; N] {
    let mut out = [0.0; N];
    if !s.on {
        return out;
    }
    let looks = looks.max(1) as usize;
    for (class, px) in out.iter_mut().enumerate().take(2 * looks) {
        let role = ROLES.get(class % looks).copied().unwrap_or(Role::Light);
        *px = s.size * height / 1080.0 * role.scale() * s.fade[1];
    }
    out
}

/// An icon to click, in the order they are drawn.
#[derive(Clone, Copy, Debug)]
pub struct Spot {
    /// On the ground, world (x, y).
    pub at: [f32; 2],
    /// How far over it, metres.
    pub radius: f32,
    /// Half its size, of the screen's height (0: too faint to click).
    pub half: f32,
    group: u32,
}

/// The last frame's icons, for the HUD's clicks.
#[derive(Default)]
struct Hits {
    spots: Vec<Spot>,
    /// Each unit's entity, whether it is one's own, and its group.
    units: Vec<(u64, bool, u32)>,
    water: Option<f32>,
}

thread_local! {
    static HITS: RefCell<Hits> = RefCell::default();
}

/// The units of the icon the player sees at pixel `at`: of the topmost that
/// is one's own (or not: `own`). `place`: where a spot is on the screen,
/// given the water's level, and the screen's height.
pub fn units_at(
    at: [f32; 2],
    own: bool,
    height: f32,
    place: impl Fn(&[Spot], Option<f32>) -> Vec<Option<[f32; 2]>>,
) -> Vec<u64> {
    HITS.with_borrow(|h| {
        let places = place(&h.spots, h.water);
        let Some(group) = topmost(at, height, &h.spots, &places, |group| {
            h.units.iter().any(|u| u.2 == group && u.1 == own)
        }) else {
            return Vec::new();
        };
        let of = h.units.iter().filter(|u| u.2 == group && u.1 == own);
        of.map(|u| u.0).collect()
    })
}

/// Of `live` groups and `leaving` icons, what fits in a list of `capacity`:
/// the live groups to skip, the first in the draw order (the bottom), and
/// the leaving icons to draw. The live go first: they are what a click
/// takes.
fn fit(live: usize, leaving: usize, capacity: usize) -> (usize, usize) {
    let skip = live.saturating_sub(capacity);
    (skip, leaving.min(capacity - (live - skip)))
}

/// The group of the last icon drawn over `at` that `takes` it; a few pixels
/// beside a small one still hit it.
fn topmost(
    at: [f32; 2],
    height: f32,
    spots: &[Spot],
    places: &[Option<[f32; 2]>],
    takes: impl Fn(u32) -> bool,
) -> Option<u32> {
    let over = |(s, p): &(&Spot, &Option<[f32; 2]>)| {
        p.is_some_and(|p| {
            let half = s.half * height;
            half > 0.0 && (p[0] - at[0]).abs().max((p[1] - at[1]).abs()) <= half + 2.0
        })
    };
    let mut hit = spots.iter().zip(places).rev().filter(over).map(|(s, _)| s.group);
    hit.find(|&g| takes(g))
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Block {
    view_proj: [f32; 16],
    eye: [f32; 4],
    screen: [f32; 4],
    ground: [f32; 4],
    map: [f32; 4],
    look: [f32; 4],
    sides: [[f32; 4]; SIDES.len()],
}

/// Steps a metre of an icon's height (`icons.vert`).
const LIFTS: f32 = 16.0;

/// An icon (`icons.vert`'s).
#[repr(C)]
#[derive(Clone, Copy)]
struct Icon {
    at: [f32; 2],
    /// Its size of a light unit's.
    size: f32,
    alpha: f32,
    /// Its units' radius, metres.
    radius: f32,
    /// The role; the side's colour from bit 8; how high they fly from bit 16,
    /// in [`LIFTS`] a metre.
    kind: u32,
    /// The part of its units that is selected.
    selected: f32,
    count: u32,
}

pub struct Icons {
    pub settings: Settings,
    pipeline: PipelineId,
    block: BufferId,
    table: BufferId,
    list: BufferId,
    sampler: SamplerId,
    depth: ImageId,
    heights: ImageId,
    capacity: usize,
    size: (u32, u32),
    groups: Clusters,
    units: Vec<Unit>,
    /// Which of them are one's own.
    own: Vec<bool>,
    zoom: Zoom,
    /// The camera's distance the groups are for.
    level: Option<f32>,
    /// The feed's rows are to be read though no tick is new.
    unread: bool,
    observer: u32,
    drawn: Vec<Icon>,
}

impl Icons {
    #[allow(clippy::too_many_arguments)]
    pub fn declare<M: 'static>(
        g: &mut Graph<M>,
        settings: Settings,
        targets: Targets,
        heights: ImageId,
        display: ImageId,
        capacity: u32,
        size: (u32, u32),
        get: impl Fn(&mut M) -> &Icons + Copy + 'static,
    ) -> Self {
        let pipeline = g.pipeline(&Pipeline::Graphics {
            name: "unit icons",
            vertex: spirv!("icons.vert"),
            fragment: spirv!("icons.frag"),
            topology: tvk::TOPOLOGY_TRIANGLE_STRIP,
            polygon: tvk::POLYGON_FILL,
            cull: tvk::CULL_NONE,
            depth: None,
            colors: vec![ColorTarget::new(DISPLAY_FORMAT, Blend::Premultiplied)],
            flags: 0,
            extra: Extra::default(),
        });
        // As many again for those on their way out.
        let capacity = 2 * capacity.max(1) as usize;
        let block = g.buffer(
            "icons.block",
            size_of::<Block>() as u64,
            vk::BUFFER_UNIFORM,
            Class::Upload,
        );
        let table = g.buffer("icons.table", 4 * TABLE_WORDS as u64, vk::BUFFER_UNIFORM, Class::Upload);
        let list = g.buffer(
            "icons.list",
            (capacity * size_of::<Icon>()) as u64,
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
        let pass = Pass::raster("unit icons")
            .color(display, LoadOp::Load)
            .sampled(targets.depth, vs)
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
            let words = [r.uniform(s.block), r.sampler(s.sampler), r.uniform(s.table), 0];
            r.push_words(0, &words);
            r.draw(4, s.drawn.len() as u32);
        }));
        Self {
            settings,
            pipeline,
            block,
            table,
            list,
            sampler,
            depth: targets.depth,
            heights,
            capacity,
            size,
            groups: Clusters::new(settings.crowd, settings.few),
            units: Vec::new(),
            own: Vec::new(),
            zoom: Zoom::new(settings.delay),
            level: None,
            unread: false,
            observer: 0,
            drawn: Vec::new(),
        }
    }

    /// What outlives a redeclaration.
    pub fn carry(&mut self, old: Self) {
        self.groups = old.groups;
        self.units = old.units;
        self.own = old.own;
        self.zoom = old.zoom;
        self.level = old.level;
        self.unread = old.unread;
        self.observer = old.observer;
    }

    /// The player chose other settings. They show on the next frame, in a
    /// pause too: the groups are made again.
    pub fn configure(&mut self, settings: Settings) {
        if settings == self.settings {
            return;
        }
        if settings.on != self.settings.on {
            self.groups.clear();
            self.units.clear();
            self.own.clear();
            self.unread = true;
        }
        (self.groups.crowd, self.groups.few) = (settings.crowd, settings.few);
        self.zoom.rest = settings.delay;
        self.level = None;
        self.settings = settings;
    }

    /// The feed's rows that have an icon: not radar's, not the dying.
    fn read(&mut self, feed: &Feed) {
        self.units.clear();
        self.own.clear();
        let looks = feed.shape.looks.max(1);
        let at = |column: usize, i: usize| f32::from_bits(feed.columns[column][i]);
        for (i, &entity) in feed.entities.iter().enumerate() {
            if feed.shown[i] == Shown::Blip || feed.dying[i] {
                continue;
            }
            let look = feed.columns[ATTR_CLASS][i] % looks;
            self.units.push(Unit {
                entity,
                side: feed.allies[i],
                role: ROLES.get(look as usize).copied().unwrap_or(Role::Light),
                pos: [at(ATTR_X, i), at(ATTR_Y, i)],
                prev: [at(ATTR_PREV_X, i), at(ATTR_PREV_Y, i)],
                radius: at(ATTR_RADIUS, i),
                lift: feed.lift[i],
            });
            self.own.push(feed.shown[i] == Shown::Own);
        }
    }

    /// This frame's icons. `ticked`: the feed's rows are new.
    pub fn update(&mut self, c: &Config, f: &FrameData, feed: &Feed, ticked: bool, ix: &Indices<'_>, up: &mut Uploads) {
        if !self.settings.on {
            self.drawn.clear();
            HITS.with_borrow_mut(|h| *h = Hits::default());
            return;
        }
        let ticked = ticked | std::mem::take(&mut self.unread);
        let (w, h) = self.size;
        let tall = mat(&f.view_proj).row(1).truncate().length().max(1e-6);
        // Metres a pixel covers a metre away.
        let metres = 2.0 / (tall * h.max(1) as f32);
        let pixels = self.settings.size * h as f32 / 1080.0;
        if feed.observer != self.observer {
            self.groups.clear();
            self.level = None;
            self.observer = feed.observer;
        }
        if ticked {
            self.read(feed);
        }
        let to = self.zoom.update(f.focus[3], f.dt, self.settings.steps);
        if ticked || self.level != Some(to) {
            let v = &f.view;
            let axes = Axes {
                right: [v[0], v[8]],
                up: [v[1], v[9]],
            };
            let icon = pixels * metres * to;
            let spacing = self.settings.spacing;
            // The rows are new to the first step only.
            let mut shown = if ticked { None } else { Some(f.alpha) };
            if let Some(from) = self.level.filter(|&from| from != to) {
                let zoom = if to > from { Move::Out } else { Move::In };
                self.groups.step(&self.units, icon, spacing, zoom, shown, axes);
                shown = Some(shown.unwrap_or(0.0));
            }
            self.groups.step(&self.units, icon, spacing, Move::Stay, shown, axes);
            self.level = Some(to);
        }
        self.groups.advance(f.dt);

        let picked = self.selected();
        self.drawn.clear();
        let kind = |g: &clusters::Cluster| {
            let lift = (g.lift * LIFTS).min(65535.0) as u32;
            g.role as u32 | (g.side % SIDES.len() as u32) << 8 | lift << 16
        };
        let (skip, leaving) = fit(self.groups.list.len(), self.groups.leaving.len(), self.capacity);
        for l in self.groups.leaving.iter().take(leaving) {
            let g = &l.cluster;
            self.drawn.push(Icon {
                at: g.at(f.alpha),
                size: g.role.scale() * g.size,
                alpha: g.alpha.max(0.0),
                radius: g.radius,
                kind: kind(g),
                selected: 0.0,
                count: g.count,
            });
        }
        // The rarer and stronger on top, an enemy over one's own.
        let mut order: Vec<u32> = (0..self.groups.list.len() as u32).collect();
        order.sort_by_key(|&k| {
            let g = &self.groups.list[k as usize];
            (g.role, g.side != feed.observer, g.id)
        });
        let mut spots = Vec::with_capacity(order.len());
        for k in order.into_iter().skip(skip) {
            let g = &self.groups.list[k as usize];
            self.drawn.push(Icon {
                at: g.at(f.alpha),
                size: g.role.scale() * g.size,
                alpha: g.alpha,
                radius: g.radius,
                kind: kind(g),
                selected: picked.get(k as usize).map_or(0.0, |&n| n as f32 / g.count as f32),
                count: g.count,
            });
            spots.push(Spot {
                at: g.at(f.alpha),
                radius: g.radius + g.lift,
                half: self.reach(g, f, metres, pixels) / h.max(1) as f32,
                group: k,
            });
        }
        HITS.with_borrow_mut(|h| {
            h.spots = spots;
            h.water = c.ground.water_level.filter(|_| c.water);
            h.units.clear();
            let units = self.units.iter().zip(&self.own).zip(&self.groups.of);
            h.units.extend(units.map(|((u, &own), &of)| (u.entity, own, of)));
        });
        debug_assert!(self.drawn.len() <= self.capacity);
        if self.drawn.is_empty() {
            return;
        }
        let s = &self.settings;
        let flag = |on: bool, bit: u32| if on { bit } else { 0 };
        let flags = flag(s.counts, 1) | flag(s.hard, 2) | flag(s.white, 4);
        let linear = |v: f32| {
            if v <= 0.04045 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            }
        };
        let block = Block {
            view_proj: f.view_proj,
            eye: [f.eye[0], f.eye[1], f.eye[2], f.clip[0]],
            screen: [w as f32, h as f32, metres, pixels],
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
            look: {
                let [start, end] = self.settings.fade.map(f32::log2);
                [flags as f32, start, end, 0.0]
            },
            sides: SIDES.map(|side| {
                let [r, g, b] = c.working.from_709(side.map(linear));
                [r, g, b, 1.0]
            }),
        };
        up.write(self.block, 0, bytes_of(&block));
        up.write_pod(self.list, 0, &self.drawn);
        let mut table = [ae_render_sdk::abi::table::NO_INDEX; TABLE_WORDS];
        table[0] = ix.sampled(self.depth);
        table[1] = ix.sampled(self.heights);
        table[2] = ix.storage_buffer(self.list);
        up.write_pod(self.table, 0, &table);
    }

    /// Half the size a group's icon is drawn at (pixels), as `icons.vert`
    /// has it; 0 while it is fainter than half.
    fn reach(&self, g: &clusters::Cluster, f: &FrameData, metres: f32, pixels: f32) -> f32 {
        let away = [g.pos[0] - f.eye[0], f.focus[1] + g.lift - f.eye[1], g.pos[1] - f.eye[2]];
        let away = away.iter().map(|v| v * v).sum::<f32>().sqrt();
        let wide = (2.0 * g.radius).max(1e-3) / (metres * away);
        let shown = shown(self.settings.fade, self.settings.hard, pixels * g.role.scale(), wide);
        if shown * g.alpha < 0.5 {
            return 0.0;
        }
        let eased = 1.0 - (1.0 - shown) * (1.0 - shown);
        0.5 * pixels * g.role.scale() * g.size * (0.4 + 0.6 * eased)
    }

    /// Each group's selected units (empty: none anywhere).
    fn selected(&self) -> Vec<u32> {
        let mut n = Vec::new();
        for (k, u) in self.units.iter().enumerate().filter(|(k, _)| self.own[*k]) {
            let picked = match self.settings.demo {
                // By place, so some groups are selected in part.
                true => ((u.pos[0] / 150.0).floor() as i64).rem_euclid(3) == 0,
                false => crate::is_selected(u.entity),
            };
            if picked {
                n.resize(self.groups.list.len(), 0);
                n[self.groups.of[k] as usize] += 1;
            }
        }
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fade_runs_from_start_to_end() {
        let c = [2.0, 1.0];
        assert_eq!(shown(c, false, 16.0, 40.0), 0.0, "past the start");
        assert_eq!(shown(c, false, 16.0, 32.0), 0.0);
        assert!(
            (shown(c, false, 16.0, 16.0 * 2f32.sqrt()) - 0.5).abs() < 1e-5,
            "even in distance"
        );
        assert_eq!(shown(c, false, 16.0, 16.0), 1.0, "solid where the model goes");
        assert_eq!(shown(c, true, 16.0, 17.0), 0.0);
        assert_eq!(shown(c, true, 16.0, 16.0), 1.0, "hard: at the end");
        assert_eq!(shown([1.0, 1.0], false, 16.0, 16.5), 0.0, "no fade: a switch");
    }

    #[test]
    fn a_full_list_keeps_the_live_icons_and_the_top() {
        assert_eq!(fit(3, 2, 8), (0, 2), "all fit");
        assert_eq!(fit(3, 5, 4), (0, 1), "the leaving make room");
        assert_eq!(fit(6, 2, 4), (2, 0), "the bottom live go");
        assert_eq!(fit(4, 0, 4), (0, 0));
    }

    #[test]
    fn a_click_takes_the_topmost_icon_under_it() {
        let spot = |half, group| Spot {
            at: [0.0; 2],
            radius: 2.0,
            half,
            group,
        };
        let spots = [spot(0.01, 0), spot(0.01, 1), spot(0.0, 2), spot(0.01, 3)];
        let places = [Some([100.0, 100.0]), Some([106.0, 100.0]), Some([100.0, 100.0]), None];
        let hit = |x, y, takes: fn(u32) -> bool| topmost([x, y], 1000.0, &spots, &places, takes);
        assert_eq!(hit(103.0, 100.0, |_| true), Some(1), "the later drawn");
        assert_eq!(hit(103.0, 100.0, |g| g != 1), Some(0), "an enemy's over it");
        assert_eq!(hit(92.0, 100.0, |_| true), Some(0), "beside the second");
        assert_eq!(hit(100.0, 120.0, |_| true), None);
    }
}
