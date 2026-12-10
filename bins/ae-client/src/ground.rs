//! Terrain edits from the sim to the renderer: the nav service hands every
//! terrain patch to a [`GroundFeed`] the tick it commits it (its nav repair
//! lands later, with the edits of up to `REPAIR_EVERY_MS` together). A
//! thread here applies them to its own copy of the terrain ([`Ground`]),
//! groups the cells whose ground changed by tile and turns those into
//! texture regions with a [`TerrainEditor`], which reads the ground
//! version before and after the patches ([`NavGround`]; off the render
//! and sim threads: an edit that lowers a large pyramid block's worst
//! sample rescans that block), then hands them to the render thread (the
//! scene's `Ground::edits`, `ae_render::scene::ground`).

use ae_ground::version::GroundVersion;
use ae_nav::terrain::{Terrain, TerrainPatch};
use ae_render::terrain::cells::CellGround;
use ae_render::terrain::edit::TerrainEditor;
use ae_render::terrain::info::TerrainUpdate;
use ae_render::terrain::view::{TerrainEdits, TerrainSource};
use ae_services::nav::{Ground, GroundFeed};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// A ground version as the renderer's cells: each cell's ground (the bed
/// under water; the version stores decimetres, render takes 1 world unit =
/// 1 m) times `relief`, and its material.
pub struct NavGround {
    pub ground: Arc<GroundVersion>,
    pub relief: f32,
}

impl CellGround for NavGround {
    fn cells(&self) -> (usize, usize) {
        (self.ground.cells_x as usize, self.ground.cells_y as usize)
    }

    fn height(&self, x: usize, y: usize) -> f32 {
        self.ground.bed(x as i32, y as i32) as f32 * 0.1 * self.relief
    }

    fn material(&self, x: usize, y: usize) -> u8 {
        self.ground.material(x as i32, y as i32)
    }
}

/// `terrain`'s ground as the renderer's cells.
pub fn nav_ground(terrain: &Terrain, relief: f32) -> NavGround {
    NavGround {
        ground: terrain.ground.clone(),
        relief,
    }
}

/// Side of the tiles changes are grouped in (cells).
pub const TILE: i32 = 32;

/// The rectangle around `cells` in each `TILE`-square tile that has any, in
/// row-major tile order.
pub fn tile_rects(cells: &[(i32, i32)]) -> Vec<(i32, i32, i32, i32)> {
    let mut tiles: BTreeMap<(i32, i32), (i32, i32, i32, i32)> = BTreeMap::new();
    for &(x, y) in cells {
        let r = tiles.entry((y / TILE, x / TILE)).or_insert((x, y, x, y));
        *r = (r.0.min(x), r.1.min(y), r.2.max(x), r.3.max(y));
    }
    tiles.into_values().collect()
}

/// The texture regions for `patches`, applied to `ground` (the terrain the
/// textures show), and how many tiles changed.
pub fn edit(
    editor: &mut TerrainEditor,
    ground: &mut Ground,
    patches: Vec<TerrainPatch>,
    relief: f32,
) -> Option<(TerrainUpdate, usize)> {
    let before = nav_ground(&ground.terrain, relief);
    let rects = tile_rects(&ground.apply(patches));
    if rects.is_empty() {
        return None;
    }
    let t = &ground.terrain;
    let result = editor.edit(t.version, &rects, &before, &nav_ground(t, relief));
    result.map(|u| (u, rects.len()))
}

/// An update made slower than this (ms) is reported.
const SLOW_MS: f32 = 10.0;

pub struct GroundThread {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl GroundThread {
    /// `shown`: the terrain `source` was built from.
    pub fn start(
        feed: Arc<GroundFeed>,
        source: Arc<TerrainSource>,
        shown: &Terrain,
        relief: f32,
        edits: Arc<Mutex<TerrainEdits>>,
    ) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        let mut ground = Ground::new(shown.clone());
        let handle = std::thread::Builder::new()
            .name("terrain edits".into())
            .spawn(move || {
                let mut editor = TerrainEditor::new(&source);
                drop(source);
                while !stop2.load(Ordering::Relaxed) {
                    // Every patch since the last turn, as one update.
                    let patches = feed.take();
                    if patches.is_empty() {
                        std::thread::sleep(Duration::from_millis(15));
                        continue;
                    }
                    let started = Instant::now();
                    if let Some((u, tiles)) = edit(&mut editor, &mut ground, patches, relief) {
                        let ms = started.elapsed().as_secs_f32() * 1e3;
                        // Updates come each tick in a battle: only the slow.
                        if ms > SLOW_MS {
                            eprintln!(
                                "terrain version {}: {tiles} changed tiles, {} bytes to upload, made in {ms:.1} ms",
                                u.version,
                                u.bytes()
                            );
                        }
                        edits.lock().unwrap_or_else(|p| p.into_inner()).pending.push(u);
                    }
                }
            })
            .expect("spawn the terrain edit thread");
        Self {
            stop,
            handle: Some(handle),
        }
    }
}

impl Drop for GroundThread {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ae_nav::terrain::CellEdit;

    fn edit(x: i32, y: i32) -> CellEdit {
        CellEdit {
            x,
            y,
            blocked: None,
            height: None,
            lower: Some(30),
            cost: None,
            material: None,
        }
    }

    /// Changed cells come back as one tight rectangle per tile; cost-only
    /// changes and lowerings of ground already at 0 do not count.
    #[test]
    fn changed_cells_are_grouped_tile_by_tile() {
        let mut ground = Ground::new(ae_nav::scenario::land_crossing_terrain(256));
        assert!(!ground.terrain.has_water());
        let mut bottom = TerrainPatch::new();
        bottom.push(CellEdit {
            height: Some(0),
            lower: None,
            ..edit(60, 60)
        });
        bottom.finish();
        ground.terrain.apply_patch(bottom);
        assert_eq!(ground.terrain.ground_height(60, 60), 0);
        let version = ground.terrain.version;
        let mut a = TerrainPatch::new();
        // Two cells in one tile, one across the tile boundary from them,
        // and one already at the bottom.
        for (x, y) in [(40, 40), (45, 50), (64, 50), (60, 60)] {
            a.push(edit(x, y));
        }
        a.finish();
        let mut b = TerrainPatch::new();
        b.push(CellEdit {
            material: Some(ground.terrain.material(100, 70) ^ 1),
            lower: None,
            ..edit(100, 70)
        });
        b.push(CellEdit {
            cost: Some(99),
            lower: None,
            ..edit(10, 10)
        });
        b.finish();
        let cells = ground.apply(vec![a, b]);
        assert_eq!(cells, [(40, 40), (45, 50), (64, 50), (100, 70)]);
        assert_eq!(
            tile_rects(&cells),
            [(40, 40, 45, 50), (64, 50, 64, 50), (100, 70, 100, 70)]
        );
        assert_eq!(ground.terrain.version, version + 2, "a version a patch");
        assert!(ground.apply(Vec::new()).is_empty());
    }
}
