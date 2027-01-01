//! The spatial index as a host system: `spatial` rebuilds a uniform grid
//! over every `Position` and `Body` (radius) each time it runs and publishes it to module systems,
//! which query it with `ae_sdk::spatial_radius`. A module system that wants
//! this tick's positions runs `after(spatial)`; one in an earlier layer sees
//! the previous build (deterministically: the index is replaced only in the
//! spatial system's own layer).
//!
//! Items are the bodies in query order (table order, then row order), which
//! is a function of world state, so query hits are too.
//!
//! With the index it builds the answers to `spatial:rays`
//! (`ae_abi::query::SPATIAL_RAYS`, `ae_sdk::spatial::rays`): segments
//! against the bodies' volumes, the ground and the water, the first hit by
//! (toi, kind, entity). Every system that sees the index gets them from the
//! same build:
//!
//! * **Solids**: each body with a `Ground` and a `Volume` (optional
//!   components: a body without either is in the index but never hit), its
//!   volume at its ground point (`Position`, `Ground::y`) turned by its
//!   `Orientation` (none, or a zero one: upright, facing nav +x), on an
//!   [`ae_spatial::solid::Solids`] grid of the plugin's cells. A
//!   `VOLUME_FIT` volume (not fitted yet) is an upright cylinder of the
//!   body's radius, as tall as it is wide, standing on the ground point (as
//!   Skirmish's `fit_volumes` fits a body without a model). A dying body is
//!   none, unless its volume says so (`ae_abi::volume::WHILE_DYING`: what
//!   falls out of the sky is still there to be hit); it is never in the index
//!   itself. Each is read as
//!   the system finds it: `Position` and `Ground` after the tick's `nav` and
//!   `ground_units` (it reads `Ground`, so it runs after its writers), a
//!   unit's `Orientation` and `Volume` as the last tick left them where a
//!   later system of the tick writes them (Skirmish's `face`,
//!   `fit_volumes`). Each solid keeps its row's allyteam (`Team`, an
//!   optional component; a row without one has none): a ray hits a unit
//!   only when the unit's relation to the ray's shooter
//!   (`ae_abi::collide::relation`: the ray's `skip` and `ally`) is in the
//!   ray's flags, so an ally a weapon does not collide with is passed
//!   through as the shooter is.
//! * **Cover**: what stands on the map and stops shots
//!   ([`crate::cover`]'s index, in a module that schedules `host(cover)`),
//!   for a ray with `collide::NEUTRAL`. One that a ray starts inside is
//!   passed.
//! * **Ground and water**: the ground store's current version when the
//!   system runs ([`crate::ground::WorldGround`], which `host(ground)`
//!   shares each time it runs), marched by [`ae_ground::ray::march`].
//!   `spatial` runs after `ground` in a module that schedules both (an
//!   `after_scheduled` edge), so this is the tick's commit, from tick 0. A
//!   ray that asks for the ground in a world without `host(ground)` traps.

use crate::cover::Standing;
use ae_abi::engine::{BODY, DYING, GROUND, ORIENTATION, POSITION, TEAM, VOLUME};
use ae_abi::volume::WHILE_DYING;
use ae_abi::{collide, name_id, query};
use ae_ground::version::GroundVersion;
use ae_nav::par::Par;
use ae_sdk::Component;
use ae_sdk::aim::Orientation;
use ae_sdk::life::Dying;
use ae_sdk::nav::{Body, Ground, Position, Team};
use ae_sdk::spatial::Volume;
use ae_sim::host::{
    HostCtx, HostDecl, HostInit, HostPlugin, HostSystem, SpatialIndex, StreamAnswers, expect_component,
};
use ae_sim::schema::Schema;
use ae_spatial::solid::{Segment3, Shape, Solid, Solids, unit_quat};
use ae_spatial::{Bounds, Grid};
use ae_store::Access;
use anyhow::{Result, bail, ensure};
use std::sync::{Arc, Mutex};

pub const NAME: &str = "spatial";
/// Where a host system finds last tick's values of the interpolated
/// `Position` and `Ground`: the shadow columns the runtime fills as each tick
/// starts.
const POSITION_PREV: u64 = name_id("Position.prev");
const GROUND_PREV: u64 = name_id("Ground.prev");
/// The farthest a solid is taken to have moved in a tick, metres along any
/// axis: one that went farther was put there (a new row, whose last values
/// are not a place) and is swept where it stands.
const MOST_MOVED: f32 = 4.0;
/// A `spatial:rays` call of fewer rays is answered on the calling worker. A
/// ray takes about 5 µs, handing work to the pool a few.
const MIN_POOLED_RAYS: usize = 64;
/// Rays the pool takes at a time.
const RAY_SLICE: usize = 16;

/// The tick's build, from `spatial` to [`crate::shots`], which takes it out
/// (so that `spatial` can build in place the next tick).
pub(crate) type RaysSlot = Arc<Mutex<Option<Arc<Rays>>>>;

#[derive(Clone, Copy, Debug)]
pub struct SpatialPlugin {
    pub bounds: Bounds,
    /// Grid cell side, world units. The rebuild clears and prefix-sums one
    /// counter per cell, so a fine grid on a big map costs time even when
    /// empty: 64 on a 20,480-unit map (102k cells) rebuilds 10k bodies in
    /// about 0.1 ms, 32 (410k cells) in about 0.4 ms. The solids' grid
    /// for `spatial:rays` has the same cells.
    pub cell: f32,
}

impl SpatialPlugin {
    /// A map with sides of `extent` world units, from the origin.
    pub fn new(extent: [f32; 2], cell: f32) -> Self {
        Self {
            bounds: Bounds {
                min_x: 0.0,
                min_y: 0.0,
                max_x: extent[0],
                max_y: extent[1],
            },
            cell,
        }
    }
}

impl HostPlugin for SpatialPlugin {
    fn systems(&self) -> Vec<HostDecl> {
        let mut d = HostDecl::new(NAME);
        d.query = vec![(POSITION, Access::Read), (BODY, Access::Read)];
        // Where a row has them: its solid for `spatial:rays`, and its
        // allyteam for the rays' filter; and how far it came this tick, for
        // the shots. And whether it dies.
        d.optional = vec![GROUND, ORIENTATION, VOLUME, TEAM, POSITION_PREV, GROUND_PREV, DYING];
        // The rays' ground is the version `ground` commits: after it, in a
        // module that schedules it (a module without it has no ground).
        d.after_scheduled = vec![crate::ground::NAME.into(), crate::cover::NAME.into()];
        vec![d, crate::shots::decl(), crate::cover::decl()]
    }

    fn check(&self, name: &str, schema: &Schema) -> Result<()> {
        if name == crate::shots::NAME {
            return crate::shots::check(schema);
        }
        expect_component(schema, Position::SCHEMA)?;
        if name == crate::cover::NAME {
            return expect_component(schema, ae_sdk::spatial::Cover::SCHEMA).map(drop);
        }
        expect_component(schema, Body::SCHEMA)?;
        // The optional ones, where the module declares them.
        for (id, record) in [
            (GROUND, Ground::SCHEMA),
            (ORIENTATION, Orientation::SCHEMA),
            (VOLUME, Volume::SCHEMA),
            (TEAM, Team::SCHEMA),
            (DYING, Dying::SCHEMA),
        ] {
            if schema.component(id).is_some() {
                expect_component(schema, record)?;
            }
        }
        Ok(())
    }

    fn instantiate(&self, init: &HostInit, _: &Schema, names: &[&str]) -> Result<Vec<Box<dyn HostSystem>>> {
        let slot = RaysSlot::default();
        let flies = names.contains(&crate::shots::NAME);
        names
            .iter()
            .map(|&n| -> Result<Box<dyn HostSystem>> {
                if n == crate::shots::NAME {
                    return Ok(Box::new(crate::shots::Shots::new(init, Arc::clone(&slot))));
                }
                if n == crate::cover::NAME {
                    return Ok(Box::new(crate::cover::Gather::new(self.bounds, self.cell)));
                }
                if n != NAME {
                    bail!("no host system `{n}` in the spatial plugin");
                }
                Ok(Box::new(Spatial {
                    plugin: *self,
                    x: Vec::new(),
                    y: Vec::new(),
                    r: Vec::new(),
                    solids: Vec::new(),
                    ids: Vec::new(),
                    allies: Vec::new(),
                    moved: Vec::new(),
                    rays: Arc::new(Rays::new(self.bounds, self.cell, Par::shared(init.workers))),
                    slot: flies.then(|| Arc::clone(&slot)),
                }))
            })
            .collect()
    }

    fn queries(&self) -> Vec<u64> {
        // Answered by the index's build (`SpatialIndex::answers`); asked
        // before `spatial` first runs, it comes here.
        vec![name_id(query::SPATIAL_RAYS)]
    }

    fn query(&self, op: u64, _: &[u8], _: &mut [u8]) -> Result<usize> {
        bail!("query {op:#x} (`spatial:rays`) before `host(spatial)` ran: schedule it before the system that asks")
    }
}

struct Spatial {
    plugin: SpatialPlugin,
    x: Vec<f32>,
    y: Vec<f32>,
    r: Vec<f32>,
    solids: Vec<Solid>,
    ids: Vec<u64>,
    /// Each solid's allyteam (`None`: a row without a `Team`).
    allies: Vec<Option<u32>>,
    /// How far each solid came this tick.
    moved: Vec<[f32; 3]>,
    /// The last build's ray answers (also in the published index); rebuilt
    /// in place when nothing else holds them.
    rays: Arc<Rays>,
    /// Where `shots` takes them from, in a module that schedules it.
    slot: Option<RaysSlot>,
}

impl HostSystem for Spatial {
    fn save(&self) -> Result<Vec<u8>> {
        Ok(Vec::new())
    }
    fn load(&mut self, bytes: &[u8], _: &mut ae_sim::host::Shared) -> Result<()> {
        anyhow::ensure!(bytes.is_empty(), "unexpected host state");
        Ok(())
    }

    fn run(&mut self, ctx: &mut HostCtx<'_>) -> Result<()> {
        // Reuse the last index's allocations when no batch still holds it.
        let mut index = match ctx.take_spatial().map(Arc::try_unwrap) {
            Some(Ok(index)) => index,
            _ => SpatialIndex {
                grid: Grid::new(self.plugin.bounds, self.plugin.cell),
                entities: Vec::new(),
                ops: Vec::new(),
                answers: None,
            },
        };
        index.answers = None;
        index.entities.clear();
        self.x.clear();
        self.y.clear();
        self.r.clear();
        self.solids.clear();
        self.ids.clear();
        self.allies.clear();
        self.moved.clear();
        for chunk in ctx.chunks() {
            let (positions, bodies) = unsafe { (chunk.column::<Position>(0), chunk.column::<Body>(1)) };
            let dying = chunk.optional::<Dying>(DYING).is_some();
            // A dying unit is not targetable: not in the spatial index.
            if !dying {
                index.entities.extend_from_slice(chunk.entities);
                for (p, b) in positions.iter().zip(bodies.iter()) {
                    self.x.push(p.x);
                    self.y.push(p.y);
                    self.r.push(b.radius);
                }
            }
            let (Some(grounds), Some(volumes)) = (chunk.optional::<Ground>(GROUND), chunk.optional::<Volume>(VOLUME))
            else {
                continue;
            };
            let turns = chunk.optional::<Orientation>(ORIENTATION);
            let teams = chunk.optional::<Team>(TEAM);
            let was = chunk
                .optional::<Position>(POSITION_PREV)
                .zip(chunk.optional::<Ground>(GROUND_PREV))
                .filter(|_| self.slot.is_some());
            for k in 0..chunk.len() {
                if dying && volumes[k].shape & WHILE_DYING == 0 {
                    continue;
                }
                let rot = turns.map_or([0.0, 0.0, 0.0, 1.0], |o| unit_quat(o[k].rot));
                if let Some(s) = solid(positions[k], bodies[k].radius, grounds[k].y, rot, volumes[k]) {
                    self.solids.push(s);
                    self.ids.push(chunk.entities[k]);
                    self.allies.push(teams.map(|t| t[k].ally));
                    self.moved.push(was.map_or([0.0; 3], |(p, g)| {
                        let to = positions[k];
                        let d = [to.x - p[k].x, grounds[k].y - g[k].y, to.y - p[k].y];
                        // False for a NaN too.
                        match d.iter().all(|c| c.abs() <= MOST_MOVED) {
                            true => d,
                            false => [0.0; 3],
                        }
                    }));
                }
            }
        }
        index.grid.rebuild(&self.x, &self.y, &self.r);
        if let Some(slot) = &self.slot {
            // Not taken if `shots` did not run: it must not keep the build.
            *slot
                .lock()
                .map_err(|_| anyhow::anyhow!("the ray hand-off's lock is poisoned"))? = None;
        }
        let ground = match ctx.shared::<crate::ground::WorldGround>() {
            Some(g) => Some((g.current()?, g.cell_size)),
            None => None,
        };
        if Arc::get_mut(&mut self.rays).is_none() {
            let par = self.rays.par.clone();
            self.rays = Arc::new(Rays::new(self.plugin.bounds, self.plugin.cell, par));
        }
        let rays = Arc::get_mut(&mut self.rays).expect("no one else holds the ray answers");
        rays.solids.rebuild(&self.solids, &self.ids);
        rays.allies.clone_from(&self.allies);
        rays.moved.clone_from(&self.moved);
        rays.cover = ctx.shared::<Standing>();
        rays.ground = ground;
        index.ops = vec![name_id(query::SPATIAL_RAYS)];
        index.answers = Some(Arc::clone(&self.rays) as Arc<dyn StreamAnswers>);
        if let Some(slot) = &self.slot {
            *slot
                .lock()
                .map_err(|_| anyhow::anyhow!("the ray hand-off's lock is poisoned"))? = Some(Arc::clone(&self.rays));
        }
        ctx.publish_spatial(Arc::new(index));
        Ok(())
    }
}

/// A row's volume placed at its ground point: the [`Solid`] of an
/// `ae_sdk::spatial::Volume` (a `VOLUME_FIT` one, or a shape this engine
/// does not know, an upright cylinder of the body's radius `r`, as tall as
/// it is wide, on the ground point).
///
/// The columns are the module's to write, and a store of a NaN does not
/// trap, so nothing here may reach `ae_math::sqrt` with one (it aborts the
/// engine natively): a `Volume` with a `centre` or `half` value that is not
/// finite or is beyond ±[`query::RAY_LIMIT`] is taken as `VOLUME_FIT`, and
/// halves count by their size (`abs`). A row whose position, ground height
/// or (for the fit) body radius is not finite or beyond the limit is not a
/// solid (`None`).
pub fn solid(p: Position, r: f32, ground_y: f32, rot: [f32; 4], v: Volume) -> Option<Solid> {
    use ae_abi::volume::{BOX, CYLINDER, ELLIPSOID, SPHERE};
    // `abs() <= limit` is false for a NaN too.
    let sane = |c: f32| c.abs() <= query::RAY_LIMIT;
    if !(sane(p.x) && sane(p.y) && sane(ground_y)) {
        return None;
    }
    let h = v.half.map(f32::abs);
    let given = v.centre.iter().chain(&v.half).all(|&c| sane(c));
    let (centre, shape) = match v.shape & !WHILE_DYING {
        SPHERE if given => (v.centre, Shape::Sphere(h[0])),
        BOX if given => (v.centre, Shape::Box(h)),
        CYLINDER if given => (
            v.centre,
            Shape::Cylinder {
                radius: h[0],
                half_height: h[1],
            },
        ),
        ELLIPSOID if given => (v.centre, Shape::Ellipsoid(h)),
        _ => {
            if !sane(r) {
                return None;
            }
            let r = r.abs();
            (
                [0.0, r, 0.0],
                Shape::Cylinder {
                    radius: r,
                    half_height: r,
                },
            )
        }
    };
    Some(Solid {
        ground: [p.x, ground_y, p.y],
        rot,
        centre,
        shape,
    })
}

/// `spatial:rays` on one build: the solids (with each one's allyteam, by
/// item), how far each came this tick, and the ground version (with its
/// cell size).
pub(crate) struct Rays {
    solids: Solids,
    allies: Vec<Option<u32>>,
    moved: Vec<[f32; 3]>,
    cover: Option<Arc<Standing>>,
    ground: Option<(Arc<GroundVersion>, f32)>,
    /// The sim's pool (`Par::shared`), which takes a call's rays
    /// from [`MIN_POOLED_RAYS`] up.
    par: Par,
}

/// A ray's first hit.
pub(crate) struct Hit {
    pub toi: f32,
    pub kind: u32,
    pub entity: u64,
}

impl Rays {
    fn new(bounds: Bounds, cell: f32, par: Par) -> Self {
        Self {
            solids: Solids::new(bounds, cell),
            allies: Vec::new(),
            moved: Vec::new(),
            cover: None,
            ground: None,
            par,
        }
    }

    /// One ray's first hit by (toi, kind, entity), if any: among the units
    /// whose relation to the shooter (`skip`, of allyteam `ally`) is in
    /// `flags`, the cover, the ground and the water (by `flags`). A `flight` takes the
    /// tick from end to end and each unit is where it was meanwhile; else all
    /// stand where the tick left them. With a fuse (`flight`'s metres, above
    /// 0) it also ends where it passes nearest the middle of a unit it comes
    /// that near to (`HIT_NEAR`), in the tick it does. The points must be
    /// finite.
    pub(crate) fn first(
        &self,
        from: [f32; 3],
        to: [f32; 3],
        (skip, ally): (u64, u32),
        flags: u32,
        flight: Option<f32>,
        hits: &mut Vec<(f32, u32)>,
    ) -> Result<Option<Hit>> {
        let mut best: Option<Hit> = None;
        let mut take = |h: Hit| {
            let less = |a: &Hit, b: &Hit| {
                a.toi
                    .total_cmp(&b.toi)
                    .then(a.kind.cmp(&b.kind))
                    .then(a.entity.cmp(&b.entity))
                    .is_lt()
            };
            if best.as_ref().is_none_or(|b| less(&h, b)) {
                best = Some(h);
            }
        };
        // `OWN` alone matches nothing: `skip` is never hit.
        if flags & (collide::ENEMY | collide::ALLY | collide::NEUTRAL) != 0 {
            let q = Segment3 {
                from,
                to,
                skip: (skip != 0).then_some(skip),
            };
            let keep = |item: u32| {
                let row = self.solids.id(item);
                flags & collide::relation(skip, ally, row, self.allies[item as usize]) != 0
            };
            let mut near = false;
            if let Some(fuse) = flight {
                // Across the nav plane, the corner of the cap's square.
                let most = MOST_MOVED * std::f32::consts::SQRT_2;
                let moved = |item: u32| self.moved[item as usize];
                self.solids.segment_moving_where(&q, moved, most, 0.0, true, keep, hits);
                if fuse > 0.0 && hits.is_empty() {
                    self.solids
                        .segment_moving_where(&q, moved, most, fuse, false, keep, hits);
                    // Where each is passed, or left if that comes first: a
                    // long box may be left before its middle is abreast
                    // (none: still coming nearer).
                    hits.retain_mut(|(toi, item)| {
                        let (s, m) = (self.solids.solid(*item), moved(*item));
                        let c = ae_spatial::solid::rotate(s.rot, s.centre);
                        let (mut along, mut len2) = (0.0, 0.0);
                        for k in 0..3 {
                            let a = from[k] + m[k];
                            let d = to[k] - a;
                            along += (s.ground[k] + c[k] - a) * d;
                            len2 += d * d;
                        }
                        if len2 > 0.0 {
                            let a = [from[0] + m[0], from[1] + m[1], from[2] + m[2]];
                            let left = s.grown(fuse).leave(a, to).unwrap_or(*toi);
                            *toi = toi.max((along / len2).min(left));
                        }
                        *toi < 1.0
                    });
                    near = !hits.is_empty();
                    let least = |a: &(f32, u32), b: &(f32, u32)| {
                        let id = |h: &(f32, u32)| self.solids.id(h.1);
                        a.0.total_cmp(&b.0).then(id(a).cmp(&id(b)))
                    };
                    hits.sort_unstable_by(least);
                }
            } else {
                self.solids.segment_one_where(&q, true, keep, hits);
            }
            if let Some(&(toi, item)) = hits.first() {
                take(Hit {
                    toi,
                    kind: if near { query::HIT_NEAR } else { query::HIT_UNIT },
                    entity: self.solids.id(item),
                });
            }
        }
        if let Some(Standing(cover)) = self.cover.as_deref().filter(|_| flags & collide::NEUTRAL != 0) {
            let q = Segment3 { from, to, skip: None };
            // Not one it starts inside.
            let keep = |item: u32| cover.solid(item).enter(from, from).is_none();
            cover.segment_one_where(&q, true, keep, hits);
            if let Some(&(toi, item)) = hits.first() {
                take(Hit {
                    toi,
                    kind: query::HIT_COVER,
                    entity: cover.id(item),
                });
            }
        }
        let (ground, water) = (flags & collide::GROUND != 0, flags & collide::WATER != 0);
        if ground || water {
            let Some((version, cell)) = &self.ground else {
                bail!("`spatial:rays` asks for the ground in a world without `host(ground)`");
            };
            if let Some(h) = ae_ground::ray::march(version, *cell, from, to, ground, water) {
                take(Hit {
                    toi: h.toi,
                    kind: if h.water { query::HIT_WATER } else { query::HIT_GROUND },
                    entity: 0,
                });
            }
        }
        Ok(best)
    }

    /// One ray of a `spatial:rays` call: its hit's bytes (zeros: none).
    fn ray(&self, ray: &[u8; query::RAY_BYTES], hits: &mut Vec<(f32, u32)>) -> Result<[u8; query::HIT_BYTES]> {
        let f32_at = |k: usize| f32::from_le_bytes(ray[k..k + 4].try_into().unwrap());
        let from = [f32_at(0), f32_at(4), f32_at(8)];
        let to = [f32_at(12), f32_at(16), f32_at(20)];
        let skip = u64::from_le_bytes(ray[24..32].try_into().unwrap());
        let flags = u32::from_le_bytes(ray[32..36].try_into().unwrap());
        let ally = u32::from_le_bytes(ray[36..40].try_into().unwrap());
        // `abs() <= limit` is false for a NaN too.
        ensure!(
            from.iter().chain(&to).all(|c| c.abs() <= query::RAY_LIMIT),
            "spatial:rays: a ray from {from:?} to {to:?} (coordinates must be finite and within ±{})",
            query::RAY_LIMIT
        );
        ensure!(flags & !collide::ALL == 0, "spatial:rays: unknown flags {flags:#x}");
        let mut out = [0; query::HIT_BYTES];
        if let Some(h) = self.first(from, to, (skip, ally), flags, None, hits)? {
            let t = h.toi;
            let point = [
                from[0] + (to[0] - from[0]) * t,
                from[1] + (to[1] - from[1]) * t,
                from[2] + (to[2] - from[2]) * t,
            ];
            out[0..8].copy_from_slice(&h.entity.to_le_bytes());
            out[8..12].copy_from_slice(&t.to_le_bytes());
            out[12..16].copy_from_slice(&h.kind.to_le_bytes());
            for (a, v) in point.iter().enumerate() {
                out[16 + 4 * a..20 + 4 * a].copy_from_slice(&v.to_le_bytes());
            }
        }
        Ok(out)
    }
}

impl StreamAnswers for Rays {
    fn ops(&self) -> Vec<u64> {
        vec![name_id(query::SPATIAL_RAYS)]
    }

    fn answer(&self, op: u64, input: &[u8], out: &mut [u8]) -> Result<usize> {
        ensure!(op == name_id(query::SPATIAL_RAYS), "query {op:#x} is not spatial's");
        let n = input.len() / query::RAY_BYTES;
        ensure!(
            input.len().is_multiple_of(query::RAY_BYTES) && n <= query::MAX_RAYS && out.len() >= n * query::HIT_BYTES,
            "spatial:rays: {} bytes in, {} out",
            input.len(),
            out.len()
        );
        let (rays, _) = input.as_chunks::<{ query::RAY_BYTES }>();
        let (outs, _) = out.as_chunks_mut::<{ query::HIT_BYTES }>();
        if n < MIN_POOLED_RAYS {
            let mut hits = Vec::new();
            for (ray, out) in rays.iter().zip(outs) {
                *out = self.ray(ray, &mut hits)?;
            }
        } else {
            // Each ray stands alone, so the split changes no answer.
            let slices: Vec<_> = rays.chunks(RAY_SLICE).collect();
            let answers = self.par.map(&slices, |rays| -> Result<Vec<_>> {
                let mut hits = Vec::new();
                rays.iter().map(|ray| self.ray(ray, &mut hits)).collect()
            });
            for (outs, answers) in outs.chunks_mut(RAY_SLICE).zip(answers) {
                for (out, answer) in outs.iter_mut().zip(answers?) {
                    *out = answer;
                }
            }
        }
        Ok(n * query::HIT_BYTES)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ae_abi::volume::{BOX, CYLINDER, ELLIPSOID, FIT, SPHERE};

    fn fit(r: f32) -> (Shape, [f32; 3]) {
        (
            Shape::Cylinder {
                radius: r,
                half_height: r,
            },
            [0.0, r, 0.0],
        )
    }

    /// Non-finite or huge values a module stored never reach `sqrt`: such
    /// a volume is the fit cylinder, and a row with a bad position, ground
    /// height or (for the fit) radius is not a solid.
    #[test]
    fn a_volume_that_is_not_finite_is_the_fit_and_bad_rows_are_not_solids() {
        let p = Position { x: 100.0, y: 200.0 };
        let up = [0.0, 0.0, 0.0, 1.0];
        let at = |r: f32, y: f32, v: Volume| solid(p, r, y, up, v).map(|s| (s.shape, s.centre));
        let vol = |shape, centre, half| Volume { shape, centre, half };
        // Good values: as given, halves by their size.
        assert_eq!(
            at(2.0, 5.0, vol(BOX, [0.0, 1.0, 0.0], [1.0, -2.0, 3.0])),
            Some((Shape::Box([1.0, 2.0, 3.0]), [0.0, 1.0, 0.0]))
        );
        assert_eq!(
            at(2.0, 5.0, vol(SPHERE, [0.0; 3], [-1.5, 0.0, 0.0])),
            Some((Shape::Sphere(1.5), [0.0; 3]))
        );
        assert_eq!(at(-2.0, 5.0, vol(FIT, [0.0; 3], [0.0; 3])), Some(fit(2.0)));
        // A bad value anywhere in centre or half: the fit.
        for shape in [SPHERE, BOX, CYLINDER, ELLIPSOID] {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e30] {
                for k in 0..6 {
                    let mut v = vol(shape, [0.0, 1.0, 0.0], [1.0, 1.0, 1.0]);
                    if k < 3 {
                        v.centre[k] = bad;
                    } else {
                        v.half[k - 3] = bad;
                    }
                    assert_eq!(at(2.0, 5.0, v), Some(fit(2.0)), "{v:?}");
                    // And every derived value stays finite.
                    let s = solid(p, 2.0, 5.0, up, v).unwrap();
                    assert!(s.bound().is_finite());
                    assert_eq!(s.enter([90.0, 6.0, 200.0], [110.0, 6.0, 200.0]), Some(0.4));
                }
            }
        }
        // Not solids: a bad position, ground height or fit radius.
        for bad in [f32::NAN, f32::INFINITY, 1e30] {
            assert_eq!(at(2.0, bad, vol(BOX, [0.0; 3], [1.0; 3])), None);
            assert_eq!(at(bad, 5.0, vol(FIT, [0.0; 3], [0.0; 3])), None);
            assert_eq!(at(bad, 5.0, vol(SPHERE, [bad; 3], [1.0; 3])), None);
            assert!(solid(Position { x: bad, y: 0.0 }, 2.0, 5.0, up, vol(FIT, [0.0; 3], [0.0; 3])).is_none());
        }
        // A good shape with a bad radius is still that shape.
        assert_eq!(
            at(f32::NAN, 5.0, vol(SPHERE, [0.0; 3], [1.0; 3])),
            Some((Shape::Sphere(1.0), [0.0; 3]))
        );
    }
}
