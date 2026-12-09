//! Cell edits and how they change the ground. A [`CellEdit`] also carries
//! a traversal cost, which is nav's (`ae_nav::terrain::TerrainPatch` holds
//! the edits and nav applies the costs); [`apply_ground`] ignores it.

use serde::{Deserialize, Serialize};

use crate::crater::{Crater, GroundCells};
use crate::page::PageSet;
use crate::version::GroundVersion;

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
    /// Set the ground to this height (decimetres).
    pub height: Option<i16>,
    /// Then lower the ground by this much (decimetres), from `height` or,
    /// without it, from the ground as the patch lands; the ground stops at
    /// 0. Several in one patch add up.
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
        self.blocked.is_some() || self.height.is_some() || self.lower.is_some() || self.material.is_some()
    }
}

/// Highest ground (decimetres) a height edit sets.
const MAX_GROUND: i16 = 2400;

/// Apply the ground part of a patch to `v`: its cell edits in order, then
/// its craters in order, each on the ground the ones before it left.
/// Every page written goes into `written`. Edits off the map are skipped.
///
/// Per cell edit: the blocked state; then a height (clamped to
/// 0..=2400) or the ground as it is, lowered by `lower` and stopping at
/// 0; then the material. Blocking makes the cell rock; unblocking a cell
/// that was blocked before the edit turns its rock into grass.
pub fn apply_ground(v: &mut GroundVersion, cells: &[CellEdit], craters: &[Crater], written: &mut PageSet) {
    let mut w = Recording { v, written };
    for e in cells {
        if e.x < 0 || e.y < 0 || e.x >= w.v.cells_x || e.y >= w.v.cells_y {
            continue;
        }
        let (x, y) = (e.x, e.y);
        let was_blocked = w.v.blocked(x, y);
        if let Some(b) = e.blocked {
            w.set_blocked(x, y, b);
        }
        if e.height.is_some() || e.lower.is_some() {
            let set = e.height.map_or(w.v.bed(x, y), |h| h.clamp(0, MAX_GROUND));
            w.set_ground(x, y, (set as i32 - e.lower.unwrap_or(0).max(0)).max(0) as i16);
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
    for c in craters {
        c.apply(&mut w);
    }
}

/// A version being edited that notes the pages it writes.
struct Recording<'a> {
    v: &'a mut GroundVersion,
    written: &'a mut PageSet,
}

impl Recording<'_> {
    fn set_blocked(&mut self, x: i32, y: i32, b: bool) {
        if self.v.blocked_field_mut().set(x, y, b as u8) {
            self.written.insert(self.v.page_of(x, y));
        }
    }
    fn set_material(&mut self, x: i32, y: i32, m: u8) {
        if self.v.material_field_mut().set(x, y, m) {
            self.written.insert(self.v.page_of(x, y));
        }
    }
}

impl GroundCells for Recording<'_> {
    fn is_open(&self, x: i32, y: i32) -> bool {
        !self.v.blocked(x, y)
    }
    fn ground_height(&self, x: i32, y: i32) -> i16 {
        self.v.bed(x, y)
    }
    fn set_ground(&mut self, x: i32, y: i32, ground: i16) {
        if self.v.bed_field_mut().set(x, y, ground) {
            self.written.insert(self.v.page_of(x, y));
        }
    }
}
