//! The terrain LOD's error pyramid: `ground pyramid` builds, from the
//! ground's heights, per block of 2^l x 2^l cells (the map padded to a
//! square of `ground.root` cells) its lowest and highest world height and
//! E_l, the largest deviation of its samples from either diagonal split of
//! its corners (`ground_pyramid.comp`; at least E_0 of its cells, which is
//! how far a cell's bilinear ground is from its two triangles), into two images the terrain's LOD,
//! the units' shadows and the mirror's cull sample:
//!
//! | Image | Format | Mip m |
//! |---|---|---|
//! | `ground pyramid` | RGBA32F, `root/4` a side | level m+2: (min, max, E_l, max E_{l-2} of its 4x4 sub-blocks) |
//! | `ground errors` | RG32F, `root/2` a side | level m+1: (E_l, max E_0 of its cells) |
//!
//! The pass writes each mip through its own storage handle
//! (`Indices::storage_image_mip`). Level 2 (with its level-1 sub-blocks
//! and E_0 of its cells) is scanned a thread a block; from level 3 on a
//! block's min and max come from its 2x2 sub-blocks, and E_l from a scan
//! of its samples whose deviations meet in a scratch word by atomic max
//! (exact: a max in any order), level by level.
//!
//! The build runs on demand, as the hills' shadows and the slopes do: the
//! whole map on the first frame and when the module's state is fresh
//! (the images were made again, so are the engine's heights), then after
//! each terrain edit the blocks of each level that read a changed corner
//! ([`jobs`]), each recomputed whole from the heights. So an edited
//! pyramid has the bits of one built from the edited heights.

use crate::settings::Config;
use crate::terrain::Samplers;
use ae_render_sdk::abi::commands::Barrier;
use ae_render_sdk::abi::module::{FRAME_GROUND_CHANGED, FRAME_STATE_FRESH, FrameData};
use ae_render_sdk::scene::*;
use ae_render_sdk::{spirv, vk};

/// The pyramid's lowest level (blocks of 4x4 cells), at its mip 0
/// (`terrain_common.glsl`'s `PYRAMID_BASE_LEVEL`).
pub const BASE_LEVEL: u32 = 2;
const GROUP: u32 = 8;
/// Samples a side each thread of a scan reads.
const TILE: u32 = 8;
const MODE_BASE: u32 = 0;
const MODE_SCAN: u32 = 1;
const MODE_RESOLVE: u32 = 2;

/// An inclusive rectangle of blocks `[x0, y0, x1, y1]`.
pub type Blocks = [u32; 4];

/// Blocks `b` (of `n`, `s` cells a side, on an axis of `cells` cells)
/// whose stats read a corner in `d0..=d1`: block `b` reads corners
/// `b·s ..= b·s + s`, clamped to the map (corners beyond it are copies of
/// the edge).
fn blocks_reading(d0: u32, d1: u32, cells: u32, n: u32, s: u32) -> Option<(u32, u32)> {
    let reads = |b: u32| (b * s).min(cells) <= d1 && (b * s + s).min(cells) >= d0;
    let first = (0..n).find(|&b| reads(b))?;
    let last = (first..n).take_while(|&b| reads(b)).last()?;
    Some((first, last))
}

fn overlap(a: Blocks, b: Blocks) -> bool {
    a[0] <= b[2] && b[0] <= a[2] && a[1] <= b[3] && b[1] <= a[3]
}

/// Rectangles that overlap become the one around them, until none does
/// (a resolve zeroes its blocks' scratch words, so no block may be in two
/// rectangles of a level).
fn disjoint(mut rects: Vec<Blocks>) -> Vec<Blocks> {
    let mut i = 0;
    while i < rects.len() {
        match (i + 1..rects.len()).find(|&j| overlap(rects[i], rects[j])) {
            Some(j) => {
                let (a, b) = (rects[i], rects.swap_remove(j));
                rects[i] = [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])];
                // The grown rectangle may meet one already passed.
                i = 0;
            }
            None => i += 1,
        }
    }
    rects
}

/// What to build this frame: per level from [`BASE_LEVEL`] to the root's
/// (`root` cells a side, a power of two), the rectangles of blocks to
/// recompute, none overlapping (level 2's also give their level-1
/// sub-blocks), given whether the images hold the map's pyramid, the
/// frame's flags and edits (inclusive corner rectangles; none with the
/// ground changed: everything) on a map of `cells` cells.
pub fn jobs(baked: bool, cells: (u32, u32), root: u32, flags: u32, edits: &[[u32; 4]]) -> Vec<Vec<Blocks>> {
    let levels = BASE_LEVEL..=root.trailing_zeros();
    let all = || {
        levels
            .clone()
            .map(|l| vec![[0, 0, (root >> l) - 1, (root >> l) - 1]])
            .collect()
    };
    if !baked || flags & FRAME_STATE_FRESH != 0 {
        return all();
    }
    if flags & FRAME_GROUND_CHANGED == 0 {
        return Vec::new();
    }
    if edits.is_empty() {
        return all();
    }
    levels
        .clone()
        .map(|l| {
            let (n, s) = (root >> l, 1 << l);
            let rects = edits
                .iter()
                .filter_map(|&[x0, y0, x1, y1]| {
                    let (bx0, bx1) = blocks_reading(x0, x1, cells.0, n, s)?;
                    let (by0, by1) = blocks_reading(y0, y1, cells.1, n, s)?;
                    Some([bx0, by0, bx1, by1])
                })
                .collect();
            disjoint(rects)
        })
        .collect()
}

pub struct Pyramid {
    pub pyramid: ImageId,
    pub errors: ImageId,
    heights: ImageId,
    scratch: BufferId,
    pipeline: PipelineId,
    samplers: Samplers,
    cells: (u32, u32),
    root: u32,
    /// Per level from 3: its first scratch word.
    offsets: Vec<u32>,
    scale: f32,
    offset: f32,
    /// The images hold the map's pyramid.
    pub baked: bool,
    jobs: Vec<Vec<Blocks>>,
}

impl Pyramid {
    /// The images, the scratch words and the `ground pyramid` pass
    /// (before anything samples the images).
    pub fn declare<M: 'static>(
        g: &mut Graph<M>,
        c: &Config,
        heights: ImageId,
        samplers: Samplers,
        get: fn(&mut M) -> &mut Pyramid,
    ) -> Self {
        let root = c.ground.root_cells;
        assert!(
            root.is_power_of_two() && root >= 1 << (BASE_LEVEL + 2),
            "ground.root={root}: a power of two from 16"
        );
        let top = root.trailing_zeros();
        // TRANSFER_SRC for the engine's GPU test, which reads them back.
        let usage = vk::USAGE_STORAGE | vk::USAGE_SAMPLED | vk::USAGE_TRANSFER_SRC;
        let mipped = |format, side, mips| ImageSpec {
            mip_levels: mips,
            ..ImageSpec::color_2d(format, side, side, usage)
        };
        let pyramid = g.image(
            "ground pyramid",
            mipped(vk::FORMAT_R32G32B32A32_SFLOAT, root >> BASE_LEVEL, top - BASE_LEVEL + 1),
            Class::State,
        );
        let errors = g.image(
            "ground errors",
            mipped(vk::FORMAT_R32G32_SFLOAT, root >> 1, top),
            Class::State,
        );
        let mut offsets = Vec::new();
        let mut words = 0;
        for l in BASE_LEVEL + 1..=top {
            offsets.push(words);
            words += (root >> l) * (root >> l);
        }
        let scratch = g.buffer(
            "ground pyramid.scratch",
            u64::from(words.max(1)) * 4,
            vk::BUFFER_STORAGE,
            Class::State,
        );
        let pipeline = g.pipeline(&Pipeline::Compute {
            name: "ground pyramid",
            code: spirv!("ground_pyramid.comp"),
            flags: 0,
            spec: Vec::new(),
        });
        let cs = ShaderStage::Compute;
        g.add_pass(
            Pass::compute("ground pyramid")
                .image_read_write(pyramid, cs)
                .image_read_write(errors, cs)
                .read_write(scratch, cs)
                .sampled(heights, cs)
                .executes(move |m: &mut M, r| get(m).record(r)),
        );
        Self {
            pyramid,
            errors,
            heights,
            scratch,
            pipeline,
            samplers,
            cells: c.ground.cells,
            root,
            offsets,
            scale: c.ground.height_scale,
            offset: c.ground.height_offset,
            baked: false,
            jobs: Vec::new(),
        }
    }

    /// This frame's builds.
    pub fn update(&mut self, f: &FrameData) {
        let count = (f.ground_edit_count as usize).min(f.ground_edits.len());
        self.jobs = jobs(self.baked, self.cells, self.root, f.flags, &f.ground_edits[..count]);
        self.baked = true;
    }

    fn record(&self, r: &mut Recorder<'_>) {
        if self.jobs.is_empty() {
            return;
        }
        let mut push = Push::default();
        push.image(0, r.sampled(self.heights))
            .sampler(0, self.samplers.index(&r.indices(), 0))
            .image(6, self.scale.to_bits())
            .image(7, self.offset.to_bits())
            .image(8, self.root);
        let scratch = r.storage_buffer(self.scratch);
        let pyramid = |r: &Recorder<'_>, l: u32| r.storage_image_mip(self.pyramid, l - BASE_LEVEL);
        let errors = |r: &Recorder<'_>, l: u32| r.storage_image_mip(self.errors, l - 1);
        r.bind(self.pipeline);
        // Level 2, with its level-1 sub-blocks.
        push.image(1, pyramid(r, 2))
            .image(2, errors(r, 1))
            .image(5, errors(r, 2));
        push.words2 = [MODE_BASE, BASE_LEVEL, scratch, 0];
        for &[x0, y0, x1, y1] in &self.jobs[0] {
            push.words = [x0, y0, x1, y1];
            r.push(&push);
            r.dispatch((x1 - x0 + 1).div_ceil(GROUP), (y1 - y0 + 1).div_ceil(GROUP), 1);
        }
        let upper = || (BASE_LEVEL + 1..).zip(&self.jobs[1..]).zip(&self.offsets);
        // Every level's scan at once (each its own scratch words).
        for ((l, rects), &offset) in upper() {
            push.words2 = [MODE_SCAN, l, scratch, offset];
            let per = (1 << l) / TILE + 1;
            for &[x0, y0, x1, y1] in rects {
                push.words = [x0, y0, x1, y1];
                r.push(&push);
                r.dispatch(
                    ((x1 - x0 + 1) * per).div_ceil(GROUP),
                    ((y1 - y0 + 1) * per).div_ceil(GROUP),
                    1,
                );
            }
        }
        // Then the levels in order, each from the one below.
        for ((l, rects), &offset) in upper() {
            r.barrier(Barrier::compute());
            push.image(1, pyramid(r, l))
                .image(2, errors(r, l))
                .image(3, pyramid(r, l - 1))
                .image(4, errors(r, l - 2));
            push.words2 = [MODE_RESOLVE, l, scratch, offset];
            for &[x0, y0, x1, y1] in rects {
                push.words = [x0, y0, x1, y1];
                r.push(&push);
                r.dispatch((x1 - x0 + 1).div_ceil(GROUP), (y1 - y0 + 1).div_ceil(GROUP), 1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether block `(bx, by)` of level `l` reads a corner of `rect`
    /// (inclusive corners), by its corners one at a time.
    fn reads(cells: (u32, u32), l: u32, bx: u32, by: u32, rect: [u32; 4]) -> bool {
        let s = 1 << l;
        let xs = (bx * s..=bx * s + s).map(|x| x.min(cells.0));
        let ys = || (by * s..=by * s + s).map(|y| y.min(cells.1));
        xs.flat_map(|x| ys().map(move |y| (x, y)))
            .any(|(x, y)| (rect[0]..=rect[2]).contains(&x) && (rect[1]..=rect[3]).contains(&y))
    }

    fn inside(rects: &[Blocks], bx: u32, by: u32) -> bool {
        rects
            .iter()
            .any(|r| (r[0]..=r[2]).contains(&bx) && (r[1]..=r[3]).contains(&by))
    }

    /// The first frame, a fresh state and a change with no rectangles
    /// build every block; a frame without a change nothing.
    #[test]
    fn fresh_images_build_everything() {
        let all: Vec<Vec<Blocks>> = vec![
            vec![[0, 0, 15, 15]],
            vec![[0, 0, 7, 7]],
            vec![[0, 0, 3, 3]],
            vec![[0, 0, 1, 1]],
            vec![[0, 0, 0, 0]],
        ];
        let cells = (40, 64);
        assert_eq!(jobs(false, cells, 64, 0, &[]), all);
        assert_eq!(jobs(true, cells, 64, FRAME_STATE_FRESH, &[[1, 1, 2, 2]]), all);
        assert_eq!(jobs(true, cells, 64, FRAME_GROUND_CHANGED, &[]), all);
        assert!(jobs(true, cells, 64, 0, &[[1, 1, 2, 2]]).is_empty());
    }

    /// On a map that is neither square nor a power of two, an edit builds
    /// at each level exactly the blocks that read a corner it changed
    /// (the padded blocks past the last row and column read the edge's
    /// copies), and overlapping edits rectangles that cover theirs, none
    /// overlapping another.
    #[test]
    fn edits_build_the_blocks_that_read_their_corners() {
        let (cells, root) = ((150, 90), 256);
        let one = |rect: [u32; 4]| jobs(true, cells, root, FRAME_GROUND_CHANGED, &[rect]);
        for rect in [
            [10, 10, 15, 13],
            [0, 0, 3, 3],
            [146, 86, 150, 90],
            [150, 0, 150, 90],
            [0, 90, 150, 90],
            [63, 31, 65, 33],
        ] {
            let got = one(rect);
            assert_eq!(got.len(), 7, "levels 2 to 8");
            for (l, rects) in (BASE_LEVEL..).zip(&got) {
                assert_eq!(rects.len(), 1);
                let n = root >> l;
                for by in 0..n {
                    for bx in 0..n {
                        assert_eq!(
                            inside(rects, bx, by),
                            reads(cells, l, bx, by, rect),
                            "{rect:?}: level {l} block ({bx}, {by})"
                        );
                    }
                }
            }
        }
        let edits = [[10, 10, 15, 13], [14, 12, 20, 20], [100, 60, 101, 61], [40, 80, 41, 81]];
        let got = jobs(true, cells, root, FRAME_GROUND_CHANGED, &edits);
        for (l, rects) in (BASE_LEVEL..).zip(&got) {
            let n = root >> l;
            for (i, a) in rects.iter().enumerate() {
                assert!(rects[i + 1..].iter().all(|&b| !overlap(*a, b)), "level {l}: {rects:?}");
            }
            for by in 0..n {
                for bx in 0..n {
                    if edits.iter().any(|&e| reads(cells, l, bx, by, e)) {
                        assert!(inside(rects, bx, by), "level {l} block ({bx}, {by})");
                    }
                }
            }
        }
        assert_eq!(got[0].len(), 3, "level 2: the first two edits meet");
        assert_eq!(got[6], vec![[0, 0, 0, 0]], "the top: one block");
    }

    /// Merged rectangles: a chain that only meets through the merged one.
    #[test]
    fn overlapping_rectangles_merge_until_none_overlap() {
        let r = disjoint(vec![
            [0, 0, 1, 1],
            [5, 5, 6, 6],
            [1, 1, 3, 3],
            [3, 3, 5, 5],
            [9, 0, 9, 0],
        ]);
        assert_eq!(r, vec![[0, 0, 6, 6], [9, 0, 9, 0]]);
    }
}
