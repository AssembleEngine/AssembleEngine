//! The map's props in the sim: rocks, trees and fallen trunks that stand in
//! units' way.
//!
//! Each is an entity of its own: a [`Prop`] (which of the map's `props.json`
//! it is, the one the clients draw), a `Position`, a `Health` and an
//! `Obstacle` (`ae_sdk::nav`), as strong as its health. It has no `Team`,
//! `Body` or `Volume`: no unit targets it and no search for units finds it.
//!
//! A rock is also a `Cover` (`ae_sdk::spatial`): shots and beams end on it,
//! and a unit does not fire while one is in its line of fire
//! ([`stops`](crate::stops)). Shots pass a tree.
//!
//! A prop stands on the ground as it is: where a crater digs, it sinks and leans
//! with it, as the clients draw it, and its cover too ([`settle`]). What
//! should not, the map puts on hard ground (`ae_map`'s `TerrainType::hardness`).
//!
//! [`place_props`] spawns them in the first tick from the map's `MapProp`s.
//! `host(nav_obstacles)` and `host(nav)` hold units off those they may not
//! crush (`MovementClass::crush` against the strength) and say which ones a
//! unit went through (`Crushed`); [`crush`] fells those. [`on_hit_props`] takes
//! the tick's explosions off the health of those they reach, and the strength
//! goes with it: a rock shot half to pieces gives way to a heavy unit. At 0
//! it is felled too. The entity of a felled prop stays with its [`Prop`],
//! `Position` and a [`Felled`], which a player is shown once their side sees
//! the place (`view::view_props`).
//!
//! What a kind is like is content (`content/data/props.json`):
//!
//! ```json
//! "slab": {"health": 45.0, "radius": 0.485, "half": 0.45, "turn": 174, "at": [0.05, -0.05],
//!          "effect": "rock_crushed", "height": 0.73,
//!          "cover": {"at": [-0.01, 0.33, 0.04], "half": [0.54, 0.38, 0.92], "turn": 96}}
//! ```
//!
//! `health` a square metre of the drawn radius squared, so that a rock twice
//! as wide is four times as strong. The rest is where its model stands on the
//! ground, in drawn radii (measured on the models, `ae_services`'
//! `props` test): a capsule `radius` wide about a line of `half` to either side
//! of `at` (the model's x and z), turned `turn` degrees; how high it is; and
//! for one that stops shots the ellipsoid that does, its middle (the model's x,
//! y, z), its half axes and their turn. `effect` is shown where one is
//! felled.

use crate::{Felled, Health, Prop, Stand, WRECK_SMOKE, Wreck, data, effect};
use ae_sdk::abi::name_id;
use ae_sdk::aim::Orientation;
use ae_sdk::expire::Expires;
use ae_sdk::fx;
use ae_sdk::nav::{Body, CELL_SIZE, Crushed, MapProp, Obstacle, Position, TerrainCrater, TerrainEdit};
use ae_sdk::spatial::{Cover, HIT_GROUND, Ray, RayHit, VOLUME_ELLIPSOID, rays};
use ae_sdk::weapons::{Explosion, Reach, collide, tick_share};
use ae_sdk::{Entity, Run, Spawn, add, remove, system};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::sync::OnceLock;

pub const PROPS: &str = "data/props.json";
/// The data format's version this game reads.
const VERSION: u32 = 1;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    version: u32,
    kinds: BTreeMap<String, KindFile>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct KindFile {
    health: f32,
    radius: f32,
    #[serde(default)]
    half: f32,
    #[serde(default)]
    turn: f32,
    #[serde(default)]
    at: [f32; 2],
    effect: String,
    height: f32,
    cover: Option<CoverFile>,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct CoverFile {
    at: [f32; 3],
    half: [f32; 3],
    #[serde(default)]
    turn: f32,
}

/// A kind of prop.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Kind {
    /// Its name's id, as [`MapProp::kind`].
    pub name: u64,
    health: f32,
    radius: f32,
    half: f32,
    /// Degrees.
    turn: f32,
    at: [f32; 2],
    effect: u32,
    height: f32,
    cover: Option<CoverFile>,
}

fn rad(degrees: f32) -> f32 {
    let turns = degrees / 360.0;
    (turns - ae_sdk::math::floor(turns)) * core::f32::consts::TAU
}

impl Kind {
    /// Where one `radius` wide that is turned `turn` degrees at `(x, y)`
    /// stands, and how strong it is.
    pub fn stand(&self, x: f32, y: f32, turn: f32, radius: f32) -> (Position, Obstacle) {
        // The renderer turns a model about +y: its x toward its -z.
        let (cos, sin) = crate::cos_sin(rad(turn));
        let (dx, dy) = crate::cos_sin(rad(self.turn - turn));
        let at = [self.at[0] * radius, self.at[1] * radius];
        let strength = (self.health * radius * radius).max(1.0) as u32;
        (
            Position {
                x: x + at[0] * cos + at[1] * sin,
                y: y - at[0] * sin + at[1] * cos,
            },
            Obstacle {
                radius: self.radius * radius,
                half: self.half * radius,
                dx,
                dy,
                strength,
            },
        )
    }

    /// What of prop `p`, whose foot is at the height `foot` and whose
    /// `Position` is `at`, stops shots, as it is drawn: turned, then leaning
    /// along the slope.
    pub fn cover(&self, p: &Stand, foot: f32, at: Position) -> Option<Cover> {
        let c = self.cover?;
        let up = ae_sdk::math::sqrt((1.0 - p.nx * p.nx - p.nz * p.nz).max(0.0));
        // The shortest arc from +y to its up, after a turn about +y.
        let len = ae_sdk::math::sqrt(p.nz * p.nz + p.nx * p.nx + (1.0 + up) * (1.0 + up));
        let turned = |degrees: f32| {
            let (cos, sin) = crate::cos_sin(0.5 * rad(degrees));
            let (tx, tz, tw) = (p.nz / len, -p.nx / len, (1.0 + up) / len);
            Orientation {
                rot: [tx * cos - tz * sin, tw * sin, tz * cos + tx * sin, tw * cos],
            }
        };
        let middle = turned(p.turn).to_world(c.at.map(|v| v * p.radius));
        let own = turned(p.turn + c.turn);
        Some(Cover {
            rot: own.rot,
            centre: own.to_unit([p.x - at.x + middle[0], middle[1], p.y - at.y + middle[2]]),
            half: c.half.map(|v| v * p.radius),
            foot,
            shape: VOLUME_ELLIPSOID,
        })
    }
}

/// The kinds of `file`, by name; `effect` finds an effect's index.
pub fn parse(file: &[u8], effect: impl Fn(&str) -> Option<u32>) -> Result<Vec<Kind>, String> {
    let file: File = serde_json::from_slice(file).map_err(|e| format!("{PROPS}: {e}"))?;
    if file.version != VERSION {
        return Err(format!("{PROPS}: version {} (this game reads {VERSION})", file.version));
    }
    let kinds = file.kinds.iter().map(|(name, k)| {
        let shape = [k.half, k.turn, k.at[0], k.at[1], k.height];
        if !(k.health > 0.0 && k.radius > 0.0 && k.half >= 0.0 && k.height > 0.0 && shape.iter().all(|v| v.is_finite()))
        {
            return Err(format!(
                "{PROPS}: `{name}`: health {}, radius {}, half {}, height {}",
                k.health, k.radius, k.half, k.height
            ));
        }
        if let Some(c) = k.cover
            && !(c.half.iter().all(|&h| h > 0.0) && c.at.iter().chain(&c.half).chain([&c.turn]).all(|v| v.is_finite()))
        {
            return Err(format!("{PROPS}: `{name}`: its cover {c:?}"));
        }
        let effect = effect(&k.effect).ok_or_else(|| format!("{PROPS}: `{name}`: no effect `{}`", k.effect))?;
        Ok(Kind {
            name: name_id(name),
            health: k.health,
            radius: k.radius,
            half: k.half,
            turn: k.turn,
            at: k.at,
            effect,
            height: k.height,
            cover: k.cover,
        })
    });
    kinds.collect()
}

/// The content's kinds (read at the first call); a [`Prop::kind`] is an index.
fn kinds() -> &'static [Kind] {
    static KINDS: OnceLock<Vec<Kind>> = OnceLock::new();
    KINDS.get_or_init(|| {
        let file = ae_sdk::content::read(PROPS).unwrap_or_else(|| panic!("the content has no {PROPS}"));
        let names = &data::tables().effect_names;
        let effect = |name: &str| names.iter().position(|&n| n == name_id(name)).map(|k| k as u32);
        parse(&file, effect).unwrap_or_else(|e| panic!("{e}"))
    })
}

/// The map's props, spawned in their order (tick 0). One of a kind the content
/// does not have stops the match there.
#[system(reads_events(MapProp))]
pub fn place_props(run: &Run) {
    for p in run.events::<MapProp>() {
        let kind = kinds().iter().position(|k| k.name == p.kind);
        let kind = kind.unwrap_or_else(|| panic!("the map's prop {} is of a kind {PROPS} lacks", p.index));
        let (position, obstacle) = kinds()[kind].stand(p.x, p.y, p.turn, p.radius);
        let stand = Stand {
            x: p.x,
            y: p.y,
            turn: p.turn,
            radius: p.radius,
            sink: p.sink,
            lean: p.lean,
            nx: p.nx,
            nz: p.nz,
        };
        let mut prop = Spawn::new()
            .with(&Prop {
                index: p.index,
                kind: kind as u32,
                foot: p.foot,
                top: p.foot + kinds()[kind].height * p.radius,
            })
            .with(&stand)
            .with(&position)
            .with(&obstacle)
            .with(&Health {
                hp: obstacle.strength,
                max: obstacle.strength,
            });
        if let Some(cover) = kinds()[kind].cover(&stand, p.foot, position) {
            prop = prop.with(&cover);
        }
        prop.submit();
    }
}

/// Side of the squares the map is looked through by for changed ground, metres.
const SQUARE: f32 = 64.0;
/// How far from changed ground a prop may stand on it, metres: its reach, and
/// the corners past a crater's ejecta that are evened out.
const NEAR: f32 = 48.0;
/// What a prop's foot must move by, metres, or its up lean by to be moved: its
/// cover may be this far off, and the index of all is made anew for one.
const SETTLES: f32 = 0.05;

/// The squares near the ground that changed this tick (`host(ground)` took the
/// same events): a flag each, `0` a row of `1`.
struct Changed(Vec<bool>, usize);

impl Changed {
    fn new(run: &Run) -> Self {
        let craters = run.events::<TerrainCrater>().iter();
        let craters = craters.map(|c| (c.x, c.y, c.x, c.y, c.radius * c.ejecta.max(1.0)));
        let cell = |c: i32| c as f32 * CELL_SIZE;
        let edits = run.events::<TerrainEdit>().iter();
        let edits = edits.map(|e| (cell(e.x0), cell(e.y0), cell(e.x1 + 1), cell(e.y1 + 1), 0.0));
        let rects: Vec<[usize; 4]> = (craters.chain(edits))
            .map(|(x0, y0, x1, y1, by)| {
                let by = by + NEAR;
                [x0 - by, y0 - by, x1 + by, y1 + by].map(Self::square)
            })
            .collect();
        let (w, h) = (rects.iter()).fold((0, 0), |(w, h), r| (w.max(r[2] + 1), h.max(r[3] + 1)));
        let mut near = vec![false; w * h];
        for [x0, y0, x1, y1] in rects {
            for y in y0..=y1 {
                near[y * w + x0..=y * w + x1].fill(true);
            }
        }
        Self(near, w)
    }

    /// A place's square along an axis (a map is at most 8,192 cells wide).
    fn square(v: f32) -> usize {
        (v / SQUARE).clamp(0.0, 1023.0) as usize
    }

    fn at(&self, x: f32, y: f32) -> bool {
        let (x, y) = (Self::square(x), Self::square(y));
        x < self.1 && self.0.get(y * self.1 + x).is_some_and(|&c| c)
    }
}

/// The props where the ground changed this tick stand on it as it is now:
/// their foot, their lean and what of them stops shots, as the clients draw them
/// (`loadStill` in `units_common.glsl`). After `host(spatial)`, whose rays meet
/// the ground those events made.
#[system(
    after(spatial),
    read(Position),
    write(Prop, Stand),
    without(Felled),
    reads_events(TerrainCrater, TerrainEdit)
)]
pub fn settle(run: &Run) {
    let changed = Changed::new(run);
    if changed.0.is_empty() {
        return;
    }
    let (props, stands, positions, ids) = (
        run.write::<Prop>(),
        run.write::<Stand>(),
        run.read::<Position>(),
        run.entities(),
    );
    let near: Vec<usize> = run.rows().filter(|&i| changed.at(stands[i].x, stands[i].y)).collect();
    if near.is_empty() {
        return;
    }
    let reach = |s: &Stand| s.radius.max(0.5 * CELL_SIZE);
    let down: Vec<Ray> = (near.iter())
        .flat_map(|&i| {
            let (s, r) = (&stands[i], reach(&stands[i]));
            [(0.0, 0.0), (r, 0.0), (-r, 0.0), (0.0, r), (0.0, -r)].map(|(dx, dy)| Ray {
                from: [s.x + dx, crate::SKY, s.y + dy],
                to: [s.x + dx, -crate::SKY, s.y + dy],
                flags: collide::GROUND,
                ..Ray::default()
            })
        })
        .collect();
    let mut met = vec![RayHit::default(); down.len()];
    rays(&down, &mut met);
    for (&i, met) in near.iter().zip(met.as_chunks::<5>().0) {
        // (At the map's edge there may be no ground to lean along.)
        if met.iter().any(|m| m.kind != HIT_GROUND) {
            continue;
        }
        let by = 2.0 * reach(&stands[i]);
        let s = &mut stands[i];
        let [y, east, west, south, north] = met.map(|m| m.point[1]);
        let (sx, sz) = ((east - west) / by * s.lean, (south - north) / by * s.lean);
        let len = ae_sdk::math::sqrt(sx * sx + 1.0 + sz * sz);
        let (foot, nx, nz) = (y - s.sink, -sx / len, -sz / len);
        let moved = [foot - props[i].foot, nx - s.nx, nz - s.nz];
        if moved.iter().all(|m| m.abs() < SETTLES) {
            continue;
        }
        (s.nx, s.nz) = (nx, nz);
        props[i].top += foot - props[i].foot;
        props[i].foot = foot;
        if let Some(cover) = kinds()[props[i].kind as usize].cover(s, foot, positions[i]) {
            add(ids[i], &cover);
        }
    }
}

/// Prop `e` is gone, pushed along `way` (nav x, y; as long as it likes).
fn fell(tick: u64, e: Entity, prop: &Prop, p: &Position, o: &Obstacle, way: [f32; 2]) {
    let len = ae_sdk::math::sqrt(way[0] * way[0] + way[1] * way[1]);
    let [dx, dy] = match len > 0.1 {
        true => way.map(|v| v / len),
        false => [1.0, 0.0],
    };
    let kind = &kinds()[prop.kind as usize];
    remove::<Obstacle>(e);
    remove::<Health>(e);
    if kind.cover.is_some() {
        remove::<Cover>(e);
    }
    add(e, &Felled { tick, dx, dy });
    let seed = fx::seed(e, tick, kind.effect as u64, 0);
    // As large as it is drawn.
    let scale = o.radius / kind.radius;
    effect::spawn(tick, kind.effect, effect::At::new([p.x, 0.0, p.y], scale, seed));
}

/// The obstacles units went through this tick, felled: the way the unit
/// went. A wreck is trodden into the ground, and one whose unit is still dying
/// does not come (`leaves_wreck`).
#[system(get(Prop, Position, Obstacle, Body, Wreck), reads_events(Crushed))]
pub fn crush(run: &Run) {
    for c in run.events::<Crushed>() {
        let e = c.obstacle;
        if let (Some(prop), Some(p), Some(o)) = (
            run.get_of::<Prop>(e),
            run.get_of::<Position>(e),
            run.get_of::<Obstacle>(e),
        ) {
            let way = run.get_of::<Body>(c.by).map_or([0.0; 2], |b| [b.vx, b.vy]);
            fell(run.tick(), e, &prop, &p, &o, way);
            continue;
        }
        remove::<Obstacle>(e);
        if let (Some(wreck), Some(p)) = (run.get_of::<Wreck>(e), run.get_of::<Position>(e)) {
            let (tick, sinks) = (run.tick(), ae_sdk::ms_ticks(TRODDEN_MS));
            let ends = wreck.ends.min(tick + sinks);
            add(e, &Wreck { ends, sinks, ..wreck });
            add(e, &Expires { at: ends });
            let smoke = data::effect_id(WRECK_SMOKE);
            let seed = fx::seed(e, tick, smoke as u64, 1);
            let at = effect::At::new([p.x, 0.2 * wreck.radius, p.y], wreck.radius, seed);
            effect::spawn(tick, smoke, at);
        }
    }
}

/// How long a wreck that a unit walks over takes to go into the ground.
const TRODDEN_MS: u32 = 400;

/// How far `point` is from a prop: from what stands in units' way, as high as
/// the prop is.
fn off(point: [f32; 3], prop: &Prop, p: &Position, o: &Obstacle) -> f32 {
    let (x, y) = (point[0] - p.x, point[2] - p.y);
    let along = (x * o.dx + y * o.dy).clamp(-o.half, o.half);
    let (x, y) = (x - along * o.dx, y - along * o.dy);
    let side = (ae_sdk::math::sqrt(x * x + y * y) - o.radius).max(0.0);
    let up = (prop.foot - point[1]).max(point[1] - prop.top).max(0.0);
    ae_sdk::math::sqrt(side * side + up * up)
}

/// The tick's explosions off the props they reach: the shots that ended on
/// one in full, the blasts by their falloff, of every weapon that collides
/// with what is nobody's (`collide::NEUTRAL`). One with no health left is
/// felled, away from what hit it hardest.
#[system(read(Prop, Position), write(Health, Obstacle), reads_events(Explosion))]
pub fn on_hit_props(run: &Run) {
    let all = run.events::<Explosion>();
    if all.is_empty() {
        return;
    }
    let (props, positions, ids) = (run.read::<Prop>(), run.read::<Position>(), run.entities());
    let (healths, obstacles) = (run.write::<Health>(), run.write::<Obstacle>());
    let reach = Reach::new(all);
    let mut hits = Vec::new();
    for i in run.rows() {
        let (prop, p, o) = (&props[i], &positions[i], obstacles[i]);
        let centre = [p.x, prop.foot, p.y];
        reach.hits_neutral(ids[i], centre, o.half + o.radius, |at| off(at, prop, p, &o), &mut hits);
        let mut total = 0u32;
        let mut hardest = (0, [0.0; 2]);
        for h in &hits {
            let x = &h.x;
            if x.handled != 0 || x.flags & collide::NEUTRAL == 0 {
                continue;
            }
            let amount = match x.beam {
                0 => h.amount(),
                n => tick_share(h.amount(), n, ae_sdk::tick_hz()),
            };
            total = total.saturating_add(amount);
            if amount > hardest.0 {
                hardest = (amount, [p.x - x.point[0], p.y - x.point[2]]);
            }
        }
        if total == 0 {
            continue;
        }
        let hp = healths[i].hp.saturating_sub(total);
        healths[i].hp = hp;
        obstacles[i].strength = hp;
        if hp == 0 {
            fell(run.tick(), ids[i], prop, p, &o, hardest.1);
        }
    }
}
