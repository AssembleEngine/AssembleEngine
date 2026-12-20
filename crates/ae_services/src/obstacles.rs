//! `nav_obstacles`: the world's [`Obstacle`] rows as nav's obstacles
//! (`ae_nav::obstacles`).
//!
//! The rows are what there is: nothing else says where an obstacle stands.
//! Each tick it reads them all and hands `nav` the set when it differs from the
//! last (one came, went, or has another strength). As long as none comes or
//! moves only the strengths are new, and the index over them stays. `nav`
//! runs after it, so a change counts in its tick.

use ae_abi::engine::{DYING, OBSTACLE, POSITION};
use ae_nav::math::WorldPos;
use ae_nav::obstacles::{Obstacles, Shape};
use ae_sdk::nav::{Obstacle, Position};
use ae_sim::host::{Chunk, HostCtx, HostDecl, HostSystem};
use ae_store::Access;
use anyhow::{Result, ensure};
use std::sync::{Arc, Mutex};

/// The system's name in `schedule!` (`host(nav_obstacles)`).
pub const NAME: &str = "nav_obstacles";

/// The largest `Obstacle::radius` and `half`, world units.
const MOST: f32 = 128.0;

/// The obstacles of this tick for `nav` to take, when they changed.
pub type Handoff = Arc<Mutex<Option<Arc<Obstacles>>>>;

pub fn decl() -> HostDecl {
    let mut d = HostDecl::new(NAME);
    d.query = vec![
        (POSITION, Access::Read),
        (OBSTACLE, Access::Read),
        (DYING, Access::Without),
    ];
    d
}

/// No place in the index.
const NONE: u32 = u32::MAX;

pub struct Gather {
    /// The map's side, world units.
    extent: f32,
    handoff: Handoff,
    now: Arc<Obstacles>,
    /// The place in `now`'s index of each entity index, or [`NONE`]. An entity
    /// index is used again by a later entity: the shape's id tells.
    place_of: Vec<u32>,
    /// This tick's strengths, by place; kept for its allocation.
    strengths: Vec<Option<u32>>,
}

impl Gather {
    pub fn new(extent: f32, handoff: Handoff) -> Self {
        Self {
            extent,
            handoff,
            now: Arc::default(),
            place_of: Vec::new(),
            strengths: Vec::new(),
        }
    }

    fn shape(entity: u64, p: &Position, o: &Obstacle) -> Shape {
        Shape {
            id: entity,
            pos: WorldPos::new(p.x, p.y),
            dir: WorldPos::new(o.dx, o.dy),
            half: o.half,
            radius: o.radius,
        }
    }

    /// Fills `place_of` for the index of `of`.
    fn place(&mut self, of: &Obstacles) {
        self.place_of.clear();
        for (k, s) in of.shapes().iter().enumerate() {
            let at = s.id as u32 as usize;
            if at >= self.place_of.len() {
                self.place_of.resize(at + 1, NONE);
            }
            self.place_of[at] = k as u32;
        }
    }

    fn check(&self, entity: u64, p: &Position, o: &Obstacle) -> Result<()> {
        let on_map = (0.0..=self.extent).contains(&p.x) && (0.0..=self.extent).contains(&p.y);
        ensure!(on_map, "obstacle {entity:#x} at {}, {}: off the map", p.x, p.y);
        ensure!(
            o.radius > 0.0 && o.radius <= MOST && (0.0..=MOST).contains(&o.half),
            "obstacle {entity:#x}: radius {}, half {} (at most {MOST})",
            o.radius,
            o.half
        );
        let len = o.dx * o.dx + o.dy * o.dy;
        ensure!(
            o.half == 0.0 || (0.999..1.001).contains(&len),
            "obstacle {entity:#x}: its direction {}, {} is no unit vector",
            o.dx,
            o.dy
        );
        Ok(())
    }
}

impl HostSystem for Gather {
    /// The set `nav` has, so that a restored world hands it over again only
    /// when this one would.
    fn save(&self) -> Result<Vec<u8>> {
        let taken = self.handoff.lock().is_ok_and(|h| h.is_none());
        ensure!(taken, "obstacles' hand-off in progress");
        Ok(postcard::to_allocvec(&*self.now)?)
    }
    fn load(&mut self, bytes: &[u8], _: &mut ae_sim::host::Shared) -> Result<()> {
        let now: Obstacles = postcard::from_bytes(bytes)?;
        self.place(&now);
        self.now = Arc::new(now);
        Ok(())
    }

    fn run(&mut self, ctx: &mut HostCtx<'_>) -> Result<()> {
        let chunks: Vec<Chunk<'_>> = ctx.chunks().collect();
        let rows = || {
            chunks.iter().flat_map(|c| {
                // SAFETY: the query's columns, only read.
                let (p, o) = unsafe { (c.column::<Position>(0), c.column::<Obstacle>(1)) };
                (c.entities.iter().zip(p.iter().zip(o.iter()))).map(|(&e, (p, o))| (e, p, o))
            })
        };
        let shapes = self.now.shapes();
        self.strengths.clear();
        self.strengths.resize(shapes.len(), None);
        let mut same_shapes = true;
        for (e, p, o) in rows() {
            let place = self.place_of.get(e as u32 as usize).copied().unwrap_or(NONE);
            if place == NONE || shapes[place as usize] != Self::shape(e, p, o) {
                same_shapes = false;
                break;
            }
            self.strengths[place as usize] = Some(o.strength);
        }
        let next = if same_shapes {
            if self
                .strengths
                .iter()
                .enumerate()
                .all(|(k, &s)| self.now.strength(k) == s)
            {
                return Ok(());
            }
            self.now.with_strengths(self.strengths.iter().copied())
        } else {
            let mut all = Vec::new();
            for (e, p, o) in rows() {
                self.check(e, p, o)?;
                all.push((Self::shape(e, p, o), o.strength));
            }
            let next = Obstacles::new(all);
            self.place(&next);
            next
        };
        self.now = Arc::new(next);
        *self
            .handoff
            .lock()
            .map_err(|_| anyhow::anyhow!("the obstacles' hand-off's lock is poisoned"))? = Some(Arc::clone(&self.now));
        Ok(())
    }
}
