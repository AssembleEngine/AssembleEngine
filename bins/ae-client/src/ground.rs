//! Terrain edits from the sim to the renderer: the sim's `ground` host
//! system publishes each ground version it commits to a [`GroundOut`] the
//! tick it commits it (its nav repair lands later, with the edits of up to `REPAIR_EVERY_MS`
//! together). A thread here takes the latest version and the rects changed
//! since ([`Shown`]): it narrows the rects to the cells whose corners (the
//! bed under water) or material differ from the version shown, skipping
//! the pages both versions share, groups those by tile and turns them
//! into texture regions with a [`TerrainEditor`], which reads the new
//! version ([`VersionGround`]; off the render and sim threads).
//! It hands the regions to the render thread (the scene's `Ground::edits`,
//! `ae_render::scene::ground`) and makes the new version the source's
//! ground, which the camera and the HUD's picks read
//! ([`TerrainSource::height_at`]).

use ae_ground::out::{GroundOut, Rect};
use ae_ground::page::PAGE;
use ae_ground::version::GroundVersion;
use ae_render::terrain::cells::CellGround;
use ae_render::terrain::edit::TerrainEditor;
use ae_render::terrain::info::TerrainUpdate;
use ae_render::terrain::view::{TerrainEdits, TerrainSource};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// A ground version as the renderer's cells: the corners' heights (the bed
/// under water; the version stores centimetres, render takes 1 world unit =
/// 1 m), and each cell's material.
pub struct VersionGround(pub Arc<GroundVersion>);

impl CellGround for VersionGround {
    fn cells(&self) -> (usize, usize) {
        (self.0.cells_x as usize, self.0.cells_y as usize)
    }

    fn corner(&self, x: usize, y: usize) -> f32 {
        self.0.corner(x as i32, y as i32) as f32 * 0.01
    }

    fn material(&self, x: usize, y: usize) -> u8 {
        self.0.material(x as i32, y as i32)
    }
}

/// Side of the tiles changes are grouped in (cells).
pub const TILE: i32 = 32;

/// The rectangle around `cells` in each `TILE`-square tile that has any, in
/// row-major tile order.
pub fn tile_rects(cells: &[(i32, i32)]) -> Vec<Rect> {
    let mut tiles: BTreeMap<(i32, i32), Rect> = BTreeMap::new();
    for &(x, y) in cells {
        let r = tiles.entry((y / TILE, x / TILE)).or_insert((x, y, x, y));
        *r = (r.0.min(x), r.1.min(y), r.2.max(x), r.3.max(y));
    }
    tiles.into_values().collect()
}

/// The cells of `rects` (inclusive, clipped to the map) whose corners or
/// material differ from `shown` to `now`, row-major, each once. A page
/// both versions share is skipped unread; a page copied for a commit is
/// compared cell by cell, so a commit that rewrote cells with the values
/// they had, or changed only their blocking, adds none.
pub fn changed_cells(shown: &GroundVersion, now: &GroundVersion, rects: &[Rect]) -> Vec<(i32, i32)> {
    assert_eq!(
        (shown.cells_x, shown.cells_y),
        (now.cells_x, now.cells_y),
        "versions of one map"
    );
    let cell = |v: &GroundVersion, x, y| (v.cell_corners(x, y), v.material(x, y));
    let mut cells = BTreeSet::new();
    for &(x0, y0, x1, y1) in rects {
        let (x0, y0) = (x0.max(0), y0.max(0));
        let (x1, y1) = (x1.min(now.cells_x - 1), y1.min(now.cells_y - 1));
        if x1 < x0 || y1 < y0 {
            continue;
        }
        for py in y0 / PAGE..=y1 / PAGE {
            for px in x0 / PAGE..=x1 / PAGE {
                if now.same_page(shown, now.page_of(px * PAGE, py * PAGE)) {
                    continue;
                }
                for y in y0.max(py * PAGE)..=y1.min(py * PAGE + PAGE - 1) {
                    for x in x0.max(px * PAGE)..=x1.min(px * PAGE + PAGE - 1) {
                        if cell(now, x, y) != cell(shown, x, y) {
                            cells.insert((y, x));
                        }
                    }
                }
            }
        }
    }
    cells.into_iter().map(|(y, x)| (x, y)).collect()
}

/// The ground version the client shows, the editor of the textures that
/// show it, and the source whose ground the camera and the HUD read.
pub struct Shown {
    pub version: Arc<GroundVersion>,
    editor: TerrainEditor,
    source: Arc<TerrainSource>,
}

impl Shown {
    /// `start`: the version `source` was made from.
    pub fn new(source: Arc<TerrainSource>, start: Arc<GroundVersion>) -> Self {
        Self {
            version: start,
            editor: TerrainEditor::new(&source),
            source,
        }
    }

    /// Show `now`, which changed at most the cells of `rects` since the
    /// version shown: the texture regions that take the textures to it and
    /// how many tiles changed (`None` if no cell's ground or material
    /// did). The source's ground is `now` from here on either way.
    pub fn show(&mut self, now: Arc<GroundVersion>, rects: &[Rect]) -> Option<(TerrainUpdate, usize)> {
        let tiles = tile_rects(&changed_cells(&self.version, &now, rects));
        self.version = Arc::clone(&now);
        let after = Arc::new(VersionGround(now));
        let update = match tiles.is_empty() {
            true => None,
            false => self.editor.edit(after.0.seq, &tiles, &*after).map(|u| (u, tiles.len())),
        };
        self.source.show(after);
        update
    }
}

/// An update made slower than this (ms) is reported.
const SLOW_MS: f32 = 10.0;

pub struct GroundThread {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

impl GroundThread {
    /// `start`: the ground version `source` was made from.
    pub fn start(
        out: Arc<GroundOut>,
        source: Arc<TerrainSource>,
        start: Arc<GroundVersion>,
        edits: Arc<Mutex<TerrainEdits>>,
    ) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        let handle = std::thread::Builder::new()
            .name("terrain edits".into())
            .spawn(move || {
                ae_threads::place(ae_threads::Role::Background);
                let mut shown = Shown::new(source, start);
                while !stop2.load(Ordering::Relaxed) {
                    // The latest version and every rect since the last
                    // turn, as one update.
                    let Some((version, rects)) = out.take() else {
                        std::thread::sleep(Duration::from_millis(15));
                        continue;
                    };
                    let started = Instant::now();
                    if let Some((u, tiles)) = shown.show(version, &rects) {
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
    use ae_ground::edit::{CellEdit, Material};
    use ae_ground::version::GroundStore;
    use glam::Vec2;

    fn lower(x: i32, y: i32) -> CellEdit {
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

    /// Changed cells come back as one tight rectangle per tile: pages the
    /// versions share are skipped, and cost-only or blocking-only changes,
    /// rewrites with the same values and lowerings of ground already at 0
    /// do not count.
    #[test]
    fn changed_cells_are_grouped_tile_by_tile() {
        let terrain = ae_nav::scenario::land_crossing_terrain(256);
        assert!(!terrain.has_water());
        assert!(!terrain.ground.blocked(150, 20));
        let mut store = GroundStore::new(Arc::clone(&terrain.ground));
        // (150, 20) turns to open rock, which blocking leaves rock.
        let bottom = store.commit(
            &[
                CellEdit {
                    height: Some(0),
                    lower: None,
                    ..lower(60, 60)
                },
                CellEdit {
                    material: Some(Material::Rock as u8),
                    lower: None,
                    ..lower(150, 20)
                },
            ],
            &[],
        );
        let shown = bottom.version;
        assert_eq!(shown.bed(60, 60), 0);
        // Two cells in one tile, one across the tile boundary from them,
        // and one already at the bottom.
        let a = store.commit(&[lower(40, 40), lower(45, 50), lower(64, 50), lower(60, 60)], &[]);
        let b = store.commit(
            &[
                CellEdit {
                    material: Some(shown.material(100, 70) ^ 1),
                    lower: None,
                    ..lower(100, 70)
                },
                // Lowered by nothing (not written: its page stays shared)
                // and blocking alone (its page copied, its ground
                // and material the same).
                CellEdit {
                    lower: Some(0),
                    ..lower(200, 200)
                },
                CellEdit {
                    blocked: Some(true),
                    lower: None,
                    ..lower(150, 20)
                },
            ],
            &[],
        );
        // A cost-only patch leaves the ground's version as it was.
        let c = store.commit(
            &[CellEdit {
                cost: Some(99),
                lower: None,
                ..lower(10, 10)
            }],
            &[],
        );
        assert!(c.rects.is_empty() && Arc::ptr_eq(&c.version, &b.version));
        let now = b.version;
        assert_eq!(now.seq, shown.seq + 2, "a version a commit that changed the ground");
        assert!(
            now.same_page(&shown, now.page_of(200, 200)),
            "an equal write copies nothing"
        );
        assert!(
            !now.same_page(&shown, now.page_of(150, 20)),
            "the blocked cell's page was copied"
        );
        let mut rects = a.rects;
        rects.extend(b.rects);
        // A rect over pages the commits never touched (shared, skipped).
        rects.push((130, 130, 190, 190));
        let cells = changed_cells(&shown, &now, &rects);
        // A lowered cell changes the cells around it, which share its
        // corners.
        let around = |x: i32, y: i32| (y - 1..=y + 1).flat_map(move |y| (x - 1..=x + 1).map(move |x| (y, x)));
        let mut want: Vec<(i32, i32)> = [(40, 40), (45, 50), (64, 50)]
            .into_iter()
            .flat_map(|(x, y)| around(x, y))
            .chain([(70, 100)])
            .collect();
        want.sort_unstable();
        assert_eq!(cells, want.iter().map(|&(y, x)| (x, y)).collect::<Vec<_>>());
        assert_eq!(
            tile_rects(&cells),
            [(39, 39, 63, 51), (64, 49, 65, 51), (100, 70, 100, 70)]
        );
        assert!(changed_cells(&now, &now, &rects).is_empty());
    }

    /// The source a version shows, as the client makes it at load
    /// (`nav_source`).
    fn source_of(version: &Arc<GroundVersion>, scale_offset: Option<(f32, f32)>) -> Arc<TerrainSource> {
        let ground = Arc::new(VersionGround(Arc::clone(version)));
        Arc::new(TerrainSource::cells(ground, 8.0, scale_offset, None))
    }

    /// Showing a version edits the textures of the cells it changed and
    /// makes it the ground the camera and the HUD read: `height_at` then
    /// equals a source made from that version with the same scale; a
    /// version that changed only blocking makes no update.
    #[test]
    fn a_shown_version_is_the_ground_the_camera_reads() {
        let terrain = ae_nav::scenario::land_crossing_terrain(256);
        let start = Arc::clone(&terrain.ground);
        let source = source_of(&start, None);
        let mut shown = Shown::new(Arc::clone(&source), Arc::clone(&start));
        let mut store = GroundStore::new(Arc::clone(&start));
        // Open rock, so blocking it later changes only its blocking.
        assert!(!start.blocked(100, 100));
        let dig = |x, y| CellEdit {
            height: Some(start.bed(x, y) - 200),
            material: Some(Material::Rock as u8),
            lower: None,
            ..lower(x, y)
        };
        let commit = store.commit(&[dig(100, 100), dig(101, 100), dig(100, 101), dig(101, 101)], &[]);
        let at = Vec2::new(101.0 * 8.0, 101.0 * 8.0);
        let was = source.height_at(at);
        let (update, tiles) = shown
            .show(Arc::clone(&commit.version), &commit.rects)
            .expect("an update");
        assert_eq!((update.version, tiles), (commit.version.seq, 1));
        assert!(!update.heights.is_empty());
        let fresh = source_of(
            &commit.version,
            Some((source.info.height_scale, source.info.height_offset)),
        );
        let now = source.height_at(at);
        assert!(now < was, "the dug corner is lower: {now} vs {was}");
        for p in [at, Vec2::new(50.0, 70.0), Vec2::new(1000.5, 333.25)] {
            assert_eq!(source.height_at(p).to_bits(), fresh.height_at(p).to_bits(), "at {p}");
        }
        assert!(Arc::ptr_eq(&shown.version, &commit.version));
        // Blocking only: no update, the version shown all the same.
        let block = store.commit(
            &[CellEdit {
                blocked: Some(true),
                lower: None,
                ..lower(100, 100)
            }],
            &[],
        );
        assert!(block.version.blocked(100, 100) && block.version.material(100, 100) == Material::Rock as u8);
        assert!(shown.show(Arc::clone(&block.version), &block.rects).is_none());
        assert!(Arc::ptr_eq(&shown.version, &block.version));
        let ground = source.cell_ground().expect("cells");
        assert!(block.version.bed(100, 100) < start.bed(100, 100));
        assert_eq!(ground.corner(100, 100), block.version.corner(100, 100) as f32 * 0.01);
    }

    /// The sim's `Ground` height (`ae_ground::sample::bed`) is the
    /// height the renderer draws the terrain at and the camera reads
    /// (`TerrainSource::height_at`, corners bilinearly), to the
    /// normalised samples' precision, all over the land crossing map, its
    /// edges included.
    #[test]
    fn the_sims_ground_height_is_the_drawn_one() {
        let terrain = ae_nav::scenario::land_crossing_terrain(256);
        let ground = Arc::clone(&terrain.ground);
        let source = source_of(&ground, None);
        let cell = terrain.geom.cell_size;
        let extent = 256.0 * cell;
        let mut worst = 0.0f32;
        for k in 0..4000u32 {
            // A fixed scatter over the map, then its edges and corners.
            let (x, y) = match k {
                0..3000 => (
                    (k.wrapping_mul(2_654_435_761) % 1_000_000) as f32 / 1e6 * extent,
                    (k.wrapping_mul(40_503) % 1_000_000) as f32 / 1e6 * extent,
                ),
                _ => {
                    let t = (k - 3000) as f32 / 1000.0 * extent;
                    [(t, 0.0), (0.0, t), (t, extent), (extent, t)][(k % 4) as usize]
                }
            };
            let sim = ae_ground::sample::bed(&ground, cell, x, y).y;
            let drawn = source.height_at(Vec2::new(x, y));
            worst = worst.max((sim - drawn).abs());
        }
        let span = source.info.height_scale;
        assert!(worst <= 1e-4 * span.max(1.0), "worst {worst} m over a span of {span} m");
    }

    /// A new match shows the map's own ground again, whatever the last one
    /// dug, and what the new one digs from there.
    #[test]
    fn a_restart_takes_the_craters_back() {
        let terrain = ae_nav::scenario::land_crossing_terrain(256);
        let source = Arc::new(crate::nav_source(&terrain));
        let start = Arc::clone(&terrain.ground);
        let at = Vec2::new(60.5, 60.5) * source.info.cell_size;
        let height = || source.height_at(at);
        let before = height();
        let out = GroundOut::default();
        let mut shown = Shown::new(source.clone(), start.clone());
        let dig = |store: &mut GroundStore, x| out.publish(store.commit(&[lower(x, 60), lower(x + 1, 60)], &[]));
        let mut store = GroundStore::new(start.clone());
        dig(&mut store, 60);
        let (version, rects) = out.take().unwrap();
        assert!(shown.show(version, &rects).is_some());
        assert!(height() < before);
        out.restart(start.clone());
        // The new match is quicker than the reader.
        dig(&mut GroundStore::new(start.clone()), 100);
        let (version, rects) = out.take().unwrap();
        let cells = changed_cells(&shown.version, &version, &rects);
        // A dug cell moves its four corners, so its neighbours change too.
        let around = |x: i32| (x - 1..=x + 2).map(|x| (x, 0));
        let both: Vec<(i32, i32)> = (59..=61)
            .flat_map(|y| around(60).chain(around(100)).map(move |(x, _)| (x, y)))
            .collect();
        assert_eq!(cells, both);
        assert!(shown.show(version, &rects).is_some());
        assert_eq!(height(), before);
    }
}
