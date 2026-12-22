//! `host(shots)`: flies the module's shots (`ae_sdk::shots`). Offered by
//! [`crate::spatial::SpatialPlugin`], whose `host(spatial)` it runs after: it
//! takes that build's solids, ground and water.
//!
//! Each tick every row with a `Shot` and a `ShotMotion` is moved one step
//! (`ae_sdk::shots::step`) and the step is swept against what its flags
//! allow, by the rule of `spatial:rays` (the first of the units whose
//! relation to the owner is in them, the cover, the ground and the water), but each
//! unit where it was meanwhile: a unit's end-of-tick place is up to a tick
//! of its speed from where the shot met it. With a fuse it also goes off where
//! it passes nearest a unit it comes that near to (`HIT_NEAR`). One with `collide::PROJECTILE` that was fired at
//! another shot meets that one alone (`HIT_SHOT`), where the two steps are
//! nearest, if that is within its fuse (or `SHOT_RADIUS`).
//!
//! One that meets something stops there; it, one past its last tick, and
//! one whose place or velocity is not a number within `RAY_LIMIT` (the
//! columns are the module's to write) each emit a `ShotImpact`, in row
//! order. Removing the row is the game's part.
//!
//! The rows are cut into fixed slices on the pool, and a shot's flight
//! depends on its row and the build alone, so no result depends on the
//! threads. There is no state between ticks.

use crate::spatial::{Hit, RaysSlot};
use ae_abi::engine::{SHOT, SHOT_IMPACT, SHOT_MOTION};
use ae_abi::{collide, query};
use ae_nav::par::Par;
use ae_sdk::shots::{MOST_FUSE, SHOT_RADIUS, Shot, ShotImpact, ShotMotion, step};
use ae_sdk::{Component, Entity, Event};
use ae_sim::host::{HostCtx, HostDecl, HostInit, HostSystem, bytes_of, expect_component};
use ae_sim::schema::Schema;
use ae_store::Access;
use anyhow::{Context, Result};

pub const NAME: &str = "shots";

/// Shots a job takes.
const SLICE: usize = 64;

pub(crate) fn decl() -> HostDecl {
    let mut d = HostDecl::new(NAME);
    d.query = vec![(SHOT, Access::Read), (SHOT_MOTION, Access::Write)];
    d.emits = vec![SHOT_IMPACT];
    d.after = vec![crate::spatial::NAME.into()];
    d
}

pub(crate) fn check(schema: &Schema) -> Result<()> {
    expect_component(schema, Shot::SCHEMA)?;
    expect_component(schema, ShotMotion::SCHEMA)?;
    expect_component(schema, ShotImpact::SCHEMA)?;
    Ok(())
}

pub(crate) struct Shots {
    rays: RaysSlot,
    /// Seconds a tick.
    h: f32,
    par: Par,
}

impl Shots {
    pub(crate) fn new(init: &HostInit, rays: RaysSlot) -> Self {
        Self {
            rays,
            h: 1.0 / init.tick_hz as f32,
            par: Par::shared(init.workers),
        }
    }
}

/// A number the sweep can take (false for a NaN too).
fn sane(v: &[f32; 3]) -> bool {
    v.iter().all(|c| c.abs() <= query::RAY_LIMIT)
}

/// Where a shot goes this tick: from, to.
type Step = ([f32; 3], [f32; 3]);

/// The share of the tick after which two steps are nearest each other, if
/// they are within `reach` of each other then (not while they still come
/// nearer: the next tick tells).
fn meet(a: Step, b: Step, reach: f32) -> Option<f32> {
    let d = [0, 1, 2].map(|k| b.0[k] - a.0[k]);
    let v = [0, 1, 2].map(|k| (a.1[k] - a.0[k]) - (b.1[k] - b.0[k]));
    let dot = |p: [f32; 3], q: [f32; 3]| p[0] * q[0] + p[1] * q[1] + p[2] * q[2];
    let vv = dot(v, v);
    let t = if vv > 0.0 {
        (dot(d, v) / vv).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let off = [0, 1, 2].map(|k| d[k] - v[k] * t);
    (t < 1.0 && dot(off, off) <= reach * reach).then_some(t)
}

impl HostSystem for Shots {
    fn save(&self) -> Result<Vec<u8>> {
        Ok(Vec::new())
    }
    fn load(&mut self, bytes: &[u8], _: &mut ae_sim::host::Shared) -> Result<()> {
        anyhow::ensure!(bytes.is_empty(), "unexpected host state");
        Ok(())
    }

    fn run(&mut self, ctx: &mut HostCtx<'_>) -> Result<()> {
        let _section = ae_profile::par::section("shots", ctx.rows(), 1, true);
        // Taken, not kept: `spatial` builds in place when no one holds it.
        let rays = self
            .rays
            .lock()
            .map_err(|_| anyhow::anyhow!("the ray hand-off's lock is poisoned"))?
            .take();
        if ctx.rows() == 0 {
            return Ok(());
        }
        let rays = rays.context("`host(shots)` without `host(spatial)`'s build of the tick")?;
        let (tick, h) = (ctx.tick, self.h);
        // The steps of the shots that others were fired at, by entity.
        let mut aimed_at: Vec<(u64, Step)> = Vec::new();
        {
            let chunks: Vec<_> = ctx.chunks().collect();
            let rows = || {
                chunks.iter().flat_map(|c| {
                    // SAFETY: the query's terms in order; only read, and
                    // dropped before the columns are taken to write.
                    let (shots, motions) = unsafe { (&*c.column::<Shot>(0), &*c.column::<ShotMotion>(1)) };
                    c.entities.iter().zip(shots).zip(motions)
                })
            };
            let mut targets: Vec<u64> = rows()
                .filter(|((_, s), _)| s.flags & collide::PROJECTILE != 0 && s.target.0 != 0)
                .map(|((_, s), _)| s.target.0)
                .collect();
            targets.sort_unstable();
            if !targets.is_empty() {
                aimed_at.extend(
                    rows()
                        .filter(|((e, _), _)| targets.binary_search(e).is_ok())
                        .map(|((&e, s), m)| (e, (m.pos, step(m, s.gravity, s.drag, h).pos)))
                        .filter(|(_, (a, b))| sane(a) && sane(b)),
                );
                aimed_at.sort_unstable_by_key(|a| a.0);
            }
        }
        let fly = |entity: u64, shot: &Shot, was: &ShotMotion, hits: &mut Vec<(f32, u32)>| {
            let ended = |m: ShotMotion, kind: u32, hit: u64| -> Result<(ShotMotion, Option<ShotImpact>)> {
                Ok((
                    m,
                    Some(ShotImpact {
                        shot: Entity(entity),
                        hit: Entity(hit),
                        point: m.pos,
                        vel: m.vel,
                        kind,
                        reserved: 0,
                    }),
                ))
            };
            if !(sane(&was.pos) && sane(&was.vel)) {
                return ended(ShotMotion::default(), query::HIT_NONE, 0);
            }
            let next = step(was, shot.gravity, shot.drag, h);
            if !(sane(&next.pos) && sane(&next.vel)) {
                return ended(*was, query::HIT_NONE, 0);
            }
            let flags = shot.flags & collide::ALL;
            // False for a NaN too.
            let fuse = if shot.fuse > 0.0 { shot.fuse.min(MOST_FUSE) } else { 0.0 };
            let mut hit = rays.first(was.pos, next.pos, (shot.owner.0, shot.ally), flags, Some(fuse), hits)?;
            if flags & collide::PROJECTILE != 0
                && let Ok(k) = aimed_at.binary_search_by_key(&shot.target.0, |a| a.0)
                && let Some(toi) = meet((was.pos, next.pos), aimed_at[k].1, fuse.max(SHOT_RADIUS))
                && hit.as_ref().is_none_or(|h| toi < h.toi)
            {
                hit = Some(Hit {
                    toi,
                    kind: query::HIT_SHOT,
                    entity: shot.target.0,
                });
            }
            if let Some(hit) = hit {
                let (a, b) = (was.pos, next.pos);
                let pos = [0, 1, 2].map(|k| a[k] + (b[k] - a[k]) * hit.toi);
                return ended(ShotMotion { pos, vel: next.vel }, hit.kind, hit.entity);
            }
            if tick >= shot.ends {
                return ended(next, query::HIT_NONE, 0);
            }
            Ok((next, None))
        };
        let mut impacts: Vec<ShotImpact> = Vec::new();
        {
            let chunks: Vec<_> = ctx.chunks().collect();
            let mut tables: Vec<(&[u64], &[Shot], &mut [ShotMotion])> = chunks
                .iter()
                // SAFETY: the query's terms in order, each column taken once.
                .map(|c| unsafe { (c.entities, &*c.column::<Shot>(0), c.column::<ShotMotion>(1)) })
                .collect();
            let slices: Vec<(&[u64], &[Shot], &[ShotMotion])> = tables
                .iter()
                .flat_map(|(ids, shots, motions)| {
                    let parts = ids.chunks(SLICE).zip(shots.chunks(SLICE)).zip(motions.chunks(SLICE));
                    parts.map(|((i, s), m)| (i, s, m))
                })
                .collect();
            let flown = self.par.install(|| {
                self.par.map(&slices, |&(ids, shots, motions)| -> Result<Vec<_>> {
                    let mut hits = Vec::new();
                    let rows = ids.iter().zip(shots).zip(motions);
                    rows.map(|((&e, s), m)| fly(e, s, m, &mut hits)).collect()
                })
            });
            drop(slices);
            let columns = tables.iter_mut().flat_map(|(.., motions)| motions.chunks_mut(SLICE));
            for (column, rows) in columns.zip(flown) {
                for (place, (motion, impact)) in column.iter_mut().zip(rows?) {
                    *place = motion;
                    impacts.extend(impact);
                }
            }
        }
        for i in &impacts {
            ctx.emit(SHOT_IMPACT, bytes_of(i))?;
        }
        Ok(())
    }
}
