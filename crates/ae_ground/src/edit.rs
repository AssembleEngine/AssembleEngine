//! Cell edits and how they change the ground. A [`CellEdit`] also carries
//! a traversal cost, which is nav's (`ae_nav::terrain::TerrainPatch` holds
//! the edits and nav applies the costs); [`apply_ground`] ignores it.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::crater::{Crater, GroundCorners};
use crate::page::PageSet;
use crate::version::{CM_PER_DM, GroundVersion};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Material {
    Grass = 0,
    Forest = 1,
    Sand = 2,
    Rock = 3,
    Water = 4,
    Road = 5,
    Mud = 6,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CellEdit {
    pub x: i32,
    pub y: i32,
    pub blocked: Option<bool>,
    /// Set the cell's four corners to this height (decimetres): the cell
    /// is flat, and the ground around it runs up or down to it.
    pub height: Option<i16>,
    /// Then lower the four corners by this much (decimetres), from `height`
    /// or, without it, from the ground as the patch lands; the ground stops
    /// at 0. Several in one patch add up.
    #[serde(default)]
    pub lower: Option<i32>,
    /// The traversal cost: nav's, not the ground's.
    pub cost: Option<u8>,
    pub material: Option<u8>,
}

impl CellEdit {
    /// Whether the edit changes the ground (blocked, height or material),
    /// not only the traversal cost.
    pub fn changes_ground(&self) -> bool {
        self.blocked.is_some() || self.material.is_some() || self.moves_corners()
    }

    /// Whether the edit moves the cell's corners, and with them the ground
    /// of the cells around it.
    pub fn moves_corners(&self) -> bool {
        self.height.is_some() || self.lower.is_some()
    }

    /// The cells the edit may change, inclusive: its own, and where it moves
    /// the corners the ones around it, which share them (off the map for an
    /// edit on its border).
    pub fn cells(&self) -> (i32, i32, i32, i32) {
        let m = self.moves_corners() as i32;
        (self.x - m, self.y - m, self.x + m, self.y + m)
    }
}

/// Corners `(x, y)` that keep their height through a commit: what stands
/// there holds the ground under it.
pub type Held = BTreeSet<(i32, i32)>;

/// Highest ground (decimetres) a height edit sets.
const MAX_GROUND: i16 = 2400;

/// The pages [`apply_ground`] wrote.
pub struct Written {
    /// Of the cells' flags and materials.
    pub cells: PageSet,
    /// Of the corners.
    pub corners: PageSet,
}

/// Apply the ground part of a patch to `v`: its cell edits, then its
/// craters in order, each on the ground the ones before it left; then what
/// derives from the corners. Edits off the map are skipped. Returns the
/// pages written.
///
/// Per cell edit, in order: the blocked state; then the material. Blocking
/// makes the cell rock; unblocking a cell that was blocked before the edit
/// turns its rock into grass.
///
/// The heights of all cell edits land together, on the ground as it was
/// before them: each edited cell asks for a height at its four corners (its
/// `height`, clamped to 0..=2400, or the corner as it is, less `lower`, at
/// least 0), and a corner takes the mean of what the edited cells around it
/// ask for. So a rectangle of equal edits is flat to its border, or lowered
/// by the same everywhere, however many of its cells share a corner.
///
/// The corners in `held` stay as they are: height edits pass them over, and
/// craters slope down from them ([`Crater::apply`]).
pub fn apply_ground(v: &mut GroundVersion, cells: &[CellEdit], craters: &[Crater], held: &Held) -> Written {
    let written = Written {
        cells: PageSet::new(v.page_count()),
        corners: PageSet::new(v.corner_page_count()),
    };
    let mut w = Recording {
        v,
        held,
        written,
        changed: None,
        rects: Vec::new(),
    };
    // Per edited cell, the height set and how far it is lowered.
    let mut heights: BTreeMap<(i32, i32), (Option<i32>, i32)> = BTreeMap::new();
    for e in cells {
        if e.x < 0 || e.y < 0 || e.x >= w.v.cells_x || e.y >= w.v.cells_y {
            continue;
        }
        let (x, y) = (e.x, e.y);
        let was_blocked = w.v.blocked(x, y);
        if let Some(b) = e.blocked {
            w.set_blocked(x, y, b);
        }
        if e.moves_corners() {
            let at = heights.entry((y, x)).or_default();
            if let Some(h) = e.height {
                *at = (Some(h.clamp(0, MAX_GROUND) as i32 * CM_PER_DM), 0);
            }
            at.1 =
                at.1.saturating_add(e.lower.unwrap_or(0).max(0).saturating_mul(CM_PER_DM));
        }
        if let Some(m) = e.material {
            w.set_material(x, y, m);
        }
        if e.blocked == Some(true) {
            w.set_material(x, y, Material::Rock as u8);
        }
        if e.blocked == Some(false) && was_blocked && w.v.material(x, y) == Material::Rock as u8 {
            w.set_material(x, y, Material::Grass as u8);
        }
    }
    // What the edited cells ask of each corner: the sum and their count.
    let mut asked: BTreeMap<(i32, i32), (i32, i32)> = BTreeMap::new();
    for (&(y, x), &(set, lower)) in &heights {
        for (cx, cy) in [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)] {
            let from = set.unwrap_or(w.v.corner(cx, cy) as i32);
            let at = asked.entry((cy, cx)).or_default();
            at.0 += from.saturating_sub(lower).max(0);
            at.1 += 1;
        }
    }
    for (&(cy, cx), &(sum, n)) in &asked {
        if held.contains(&(cx, cy)) {
            continue;
        }
        w.set_height(cx, cy, ((2 * sum + n) / (2 * n)) as i16);
        w.note();
    }
    for c in craters {
        c.apply(&mut w);
        w.note();
    }
    let Recording { v, written, rects, .. } = w;
    for rect in rects {
        v.refresh(rect);
    }
    written
}

type Rect = (i32, i32, i32, i32);

/// A version being edited that notes the pages it writes and the corners
/// it moves.
struct Recording<'a> {
    v: &'a mut GroundVersion,
    held: &'a Held,
    written: Written,
    /// Around the corners moved since the last [`Recording::note`].
    changed: Option<Rect>,
    /// Rects around all corners moved before it.
    rects: Vec<Rect>,
}

impl Recording<'_> {
    fn set_blocked(&mut self, x: i32, y: i32, b: bool) {
        if self.v.blocked_field_mut().set(x, y, b as u8) {
            self.written.cells.insert(self.v.page_of(x, y));
            // The slopes around it leave out its corners, or no longer do.
            self.rects.push((x, y, x + 1, y + 1));
        }
    }
    fn set_material(&mut self, x: i32, y: i32, m: u8) {
        if self.v.material_field_mut().set(x, y, m) {
            self.written.cells.insert(self.v.page_of(x, y));
        }
    }
    /// Keep the rect around the corners moved since the last call, one that
    /// carries a run along a row on joined to it.
    fn note(&mut self) {
        let Some(r) = self.changed.take() else { return };
        match self.rects.last_mut() {
            Some(l) if l.1 == r.1 && l.3 == r.3 && l.2 + 1 == r.0 => l.2 = r.2,
            _ => self.rects.push(r),
        }
    }
}

impl GroundCorners for Recording<'_> {
    fn is_open(&self, x: i32, y: i32) -> bool {
        self.v.corner_open(x, y)
    }
    fn is_held(&self, x: i32, y: i32) -> bool {
        self.held.contains(&(x, y))
    }
    fn height(&self, x: i32, y: i32) -> i16 {
        self.v.corner(x, y)
    }
    fn set_height(&mut self, x: i32, y: i32, cm: i16) {
        if self.v.set_corner(x, y, cm) {
            self.written.corners.insert(self.v.corner_page_of(x, y));
            let r = self.changed.unwrap_or((x, y, x, y));
            self.changed = Some((r.0.min(x), r.1.min(y), r.2.max(x), r.3.max(y)));
        }
    }
}
