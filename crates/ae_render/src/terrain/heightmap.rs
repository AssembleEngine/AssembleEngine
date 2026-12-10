//! Heightmap I/O (16-bit binary PGM), test-terrain generation and the error pyramid
//! used by the GPU LOD criterion.

use glam::Vec2;
use std::io::{BufWriter, Read, Write};
use std::path::Path;

/// Corner heightmap: `width x height` samples (both odd: 2N+1 x 2M+1), row-major,
/// normalised to [0, 1].
#[derive(Clone)]
pub struct Heightmap {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
}

impl Heightmap {
    /// The lowest and highest world height (sample × `scale` + `offset`).
    pub fn world_range(&self, scale: f32, offset: f32) -> [f32; 2] {
        let (lo, hi) = self
            .data
            .iter()
            .fold((f32::MAX, f32::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
        let (a, b) = (lo * scale + offset, hi * scale + offset);
        [a.min(b), a.max(b)]
    }

    pub fn cells(&self) -> (usize, usize) {
        (self.width - 1, self.height - 1)
    }

    #[inline]
    pub fn at(&self, x: isize, y: isize) -> f32 {
        let x = x.clamp(0, self.width as isize - 1) as usize;
        let y = y.clamp(0, self.height as isize - 1) as usize;
        self.data[y * self.width + x]
    }

    /// Bilinear sample at a (fractional) sample coordinate.
    pub fn sample(&self, p: Vec2) -> f32 {
        bilinear(|x, y| self.at(x, y), p)
    }

    /// World height of sample `(x, y)`, clamped to the map (sample ×
    /// `scale` + `offset`): the sampler [`build_pyramid`] and
    /// [`Pyramid::update`] take.
    pub fn sampler(&self, scale: f32, offset: f32) -> impl Fn(usize, usize) -> f32 + Sync + '_ {
        move |x, y| self.at(x as isize, y as isize) * scale + offset
    }

    /// Loads a binary PGM (P5, 8 or 16 bit) and normalises it with its own min/max
    /// to the [0, 1] range.
    pub fn load_pgm(path: &Path) -> Result<Self, String> {
        let mut bytes = Vec::new();
        std::fs::File::open(path)
            .and_then(|mut f| f.read_to_end(&mut bytes))
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let mut pos = 0;
        let mut token = || -> Result<String, String> {
            loop {
                while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                    pos += 1;
                }
                if pos < bytes.len() && bytes[pos] == b'#' {
                    while pos < bytes.len() && bytes[pos] != b'\n' {
                        pos += 1;
                    }
                    continue;
                }
                break;
            }
            let start = pos;
            while pos < bytes.len() && !bytes[pos].is_ascii_whitespace() {
                pos += 1;
            }
            Ok(String::from_utf8_lossy(&bytes[start..pos]).into_owned())
        };
        if token()? != "P5" {
            return Err("only binary PGM (P5) is supported".into());
        }
        let num = |s: String| s.parse::<usize>().map_err(|e| format!("bad PGM header: {e}"));
        let width = num(token()?)?;
        let height = num(token()?)?;
        let maxval = num(token()?)?;
        let body = &bytes[pos + 1..];
        let bpp = if maxval > 255 { 2 } else { 1 };
        if body.len() < width * height * bpp {
            return Err("truncated PGM".into());
        }
        if width % 2 == 0 || height % 2 == 0 || width < 3 || height < 3 {
            return Err(format!("heightmap must be (2N+1)x(2M+1) samples, got {width}x{height}"));
        }
        let raw: Vec<f32> = (0..width * height)
            .map(|i| {
                if bpp == 2 {
                    u16::from_be_bytes([body[2 * i], body[2 * i + 1]]) as f32
                } else {
                    body[i] as f32
                }
            })
            .collect();
        let (lo, hi) = raw.iter().fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
        let scale = if hi > lo { 1.0 / (hi - lo) } else { 0.0 };
        let data = raw.into_iter().map(|v| (v - lo) * scale).collect();
        Ok(Heightmap { width, height, data })
    }

    /// The corner heightmap of a map of `cells` cells whose cell heights
    /// `ground` gives (each corner the mean of the cells around it,
    /// [`Self::corner`]), normalised with `scale_offset`, or with its own
    /// range when `None`; returns it with the scale and offset (world =
    /// sample × scale + offset).
    pub fn from_cells(
        cells: (usize, usize),
        ground: impl Fn(usize, usize) -> f32,
        scale_offset: Option<(f32, f32)>,
    ) -> (Self, f32, f32) {
        let (scale, offset) = scale_offset.unwrap_or_else(|| Self::range_of_cells(cells, &ground));
        let (width, height) = (cells.0 + 1, cells.1 + 1);
        let mut data = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                data.push(Self::corner_normalised(cells, &ground, x, y, scale, offset));
            }
        }
        (Self { width, height, data }, scale, offset)
    }

    /// The scale and offset that normalise the corners of a map of `cells`
    /// cells whose cell heights `ground` gives to [0, 1] (scale at least
    /// 1 mm).
    pub fn range_of_cells(cells: (usize, usize), ground: impl Fn(usize, usize) -> f32) -> (f32, f32) {
        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
        for y in 0..=cells.1 {
            for x in 0..=cells.0 {
                let v = Self::corner(cells, &ground, x, y);
                (lo, hi) = (lo.min(v), hi.max(v));
            }
        }
        ((hi - lo).max(1e-3), lo)
    }

    /// Corner `(x, y)` ([`Self::corner`]) normalised with `scale` and
    /// `offset`: the sample the height texture holds.
    pub fn corner_normalised(
        cells: (usize, usize),
        ground: impl Fn(usize, usize) -> f32,
        x: usize,
        y: usize,
        scale: f32,
        offset: f32,
    ) -> f32 {
        (Self::corner(cells, ground, x, y) - offset) / scale
    }

    /// Height of corner `(x, y)` of a map of `cells` cells whose cell
    /// heights `ground` gives: the mean of the (up to four) cells around it.
    pub fn corner(cells: (usize, usize), ground: impl Fn(usize, usize) -> f32, x: usize, y: usize) -> f32 {
        let (mut sum, mut n) = (0.0, 0.0);
        for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
            if x >= dx && y >= dy && x - dx < cells.0 && y - dy < cells.1 {
                sum += ground(x - dx, y - dy);
                n += 1.0;
            }
        }
        sum / n
    }

    pub fn save_pgm(&self, path: &Path) -> std::io::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let mut w = BufWriter::new(std::fs::File::create(path)?);
        write!(w, "P5\n{} {}\n65535\n", self.width, self.height)?;
        for &v in &self.data {
            w.write_all(&((v.clamp(0.0, 1.0) * 65535.0).round() as u16).to_be_bytes())?;
        }
        w.flush()
    }
}

/// Bilinear interpolation at a (fractional) sample coordinate of the
/// samples `at` gives (it clamps beyond the map).
pub fn bilinear(at: impl Fn(isize, isize) -> f32, p: Vec2) -> f32 {
    let f = p.floor();
    let t = p - f;
    let (x, y) = (f.x as isize, f.y as isize);
    let a = at(x, y) + (at(x + 1, y) - at(x, y)) * t.x;
    let b = at(x, y + 1) + (at(x + 1, y + 1) - at(x, y + 1)) * t.x;
    a + (b - a) * t.y
}

// ---------------------------------------------------------------------------------------
// Test terrain generation
// ---------------------------------------------------------------------------------------

struct Noise {
    perm: [u8; 512],
}

impl Noise {
    fn new(seed: u64) -> Self {
        let mut p: Vec<u8> = (0..=255).collect();
        let mut s = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
        for i in (1..256).rev() {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            p.swap(i, (s % (i as u64 + 1)) as usize);
        }
        let mut perm = [0u8; 512];
        for i in 0..512 {
            perm[i] = p[i & 255];
        }
        Noise { perm }
    }

    /// 2D Perlin gradient noise, roughly in [-1, 1].
    fn perlin(&self, p: Vec2) -> f32 {
        let f = p.floor();
        let (xi, yi) = ((f.x as i32 & 255) as usize, (f.y as i32 & 255) as usize);
        let t = p - f;
        let fade = |t: f32| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
        let grad = |h: u8, x: f32, y: f32| {
            // 0.7071 stays 0.7071, not FRAC_1_SQRT_2: these corner gradients are
            // baked into every generated heightmap, so a more exact constant would
            // move the crossing map, the nav terrain and the frame captures, and
            // with them the digests and goldens that are pinned to them.
            #[allow(clippy::approx_constant)]
            const G: [(f32, f32); 8] = [
                (1.0, 0.0),
                (-1.0, 0.0),
                (0.0, 1.0),
                (0.0, -1.0),
                (0.7071, 0.7071),
                (-0.7071, 0.7071),
                (0.7071, -0.7071),
                (-0.7071, -0.7071),
            ];
            let g = G[(h & 7) as usize];
            g.0 * x + g.1 * y
        };
        let pp = &self.perm;
        let h = |x: usize, y: usize| pp[pp[x] as usize + y];
        let n00 = grad(h(xi, yi), t.x, t.y);
        let n10 = grad(h(xi + 1, yi), t.x - 1.0, t.y);
        let n01 = grad(h(xi, yi + 1), t.x, t.y - 1.0);
        let n11 = grad(h(xi + 1, yi + 1), t.x - 1.0, t.y - 1.0);
        let (u, v) = (fade(t.x), fade(t.y));
        let a = n00 + (n10 - n00) * u;
        let b = n01 + (n11 - n01) * u;
        (a + (b - a) * v) * 1.4
    }

    fn fbm(&self, p: Vec2, octaves: u32) -> f32 {
        let (mut sum, mut amp, mut q) = (0.0, 0.5, p);
        for i in 0..octaves {
            sum += amp * self.perlin(q + Vec2::splat(i as f32 * 17.13));
            q = Vec2::new(q.x * 1.6 - q.y * 1.2, q.x * 1.2 + q.y * 1.6); // rotate + scale x2
            amp *= 0.5;
        }
        sum
    }

    /// Ridged multifractal (Musgrave): sharp crests, smooth valleys, in ~[0, 1].
    fn ridged(&self, p: Vec2, octaves: u32) -> f32 {
        let (mut sum, mut amp, mut q, mut weight) = (0.0, 0.5, p, 1.0f32);
        for i in 0..octaves {
            let n = 1.0 - self.perlin(q + Vec2::splat(i as f32 * 31.7)).abs();
            let n = n * n;
            sum += n * amp * weight;
            weight = (n * 1.8).clamp(0.0, 1.0);
            q = Vec2::new(q.x * 1.62 - q.y * 1.18, q.x * 1.18 + q.y * 1.62);
            amp *= 0.5;
        }
        sum
    }
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

struct Plateau {
    center: Vec2,
    radius: f32,
    height: f32,
}

/// Mountain ranges along all four borders with strongly varying peak heights, a mostly
/// flat central plain and a few steep-sided flat-topped plateau hills.
pub fn generate(width: usize, height: usize, seed: u64) -> Heightmap {
    assert!(width % 2 == 1 && height % 2 == 1);
    let noise = Noise::new(seed);
    let mut rng = seed ^ 0xA5A5_5A5A_1234_5678;
    let mut rand = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng >> 11) as f32 / (1u64 << 53) as f32
    };
    let extent = (width.max(height) - 1) as f32;
    let aspect = Vec2::new((width - 1) as f32 / extent, (height - 1) as f32 / extent);
    let plateaus: Vec<Plateau> = (0..14)
        .map(|_| Plateau {
            center: Vec2::new(0.3 + 0.4 * rand(), 0.3 + 0.4 * rand()) * aspect,
            radius: 0.015 + 0.035 * rand(),
            height: 0.04 + 0.12 * rand(),
        })
        .collect();

    let eval = |x: usize, y: usize| -> f32 {
        let p = Vec2::new(x as f32, y as f32) / extent; // isotropic, [0, 1] on the long side
        let uv = Vec2::new(x as f32 / (width - 1) as f32, y as f32 / (height - 1) as f32);
        let edge = uv.x.min(1.0 - uv.x).min(uv.y).min(1.0 - uv.y);

        let warp = Vec2::new(noise.fbm(p * 3.0 + 11.0, 4), noise.fbm(p * 3.0 + 37.0, 4)) * 0.05;
        let e = edge + noise.fbm(p * 4.0 + 5.0, 4) * 0.07;
        let mask = 1.0 - smoothstep(0.06, 0.27, e);

        // mountains: ridged noise, with the overall range height itself varying a lot
        let q = p + warp;
        let ridges = noise.ridged(q * 7.0, 10);
        let range_height = 0.25 + 1.1 * smoothstep(-0.5, 0.6, noise.fbm(q * 2.2 + 3.0, 3));
        let peaks = ridges.powf(1.6) * range_height + 0.12 * noise.fbm(q * 40.0, 3).abs() * ridges;

        // central plain: gentle undulation + fine grain
        let plain = 0.05 + 0.012 * noise.fbm(p * 5.0, 5) + 0.002 * noise.fbm(p * 60.0, 3);

        let mut plat = 0.0f32;
        for (i, pl) in plateaus.iter().enumerate() {
            let wobble = 1.0 + 0.3 * noise.fbm(p * 14.0 + i as f32 * 7.7, 4);
            let d = (p - pl.center).length() / pl.radius * wobble;
            let s = smoothstep(1.0, 0.82, d);
            let top = pl.height * (1.0 + 0.05 * noise.fbm(p * 50.0 + i as f32, 3));
            plat = plat.max(s * top);
        }

        plain + plat * (1.0 - mask) + mask.powf(1.3) * peaks
    };

    let mut data = vec![0.0f32; width * height];
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
    let rows_per = height.div_ceil(threads);
    std::thread::scope(|s| {
        for (chunk_i, chunk) in data.chunks_mut(rows_per * width).enumerate() {
            let eval = &eval;
            s.spawn(move || {
                for (i, v) in chunk.iter_mut().enumerate() {
                    let y = chunk_i * rows_per + i / width;
                    *v = eval(i % width, y);
                }
            });
        }
    });
    let (lo, hi) = data
        .iter()
        .fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
    for v in &mut data {
        *v = (*v - lo) / (hi - lo);
    }
    Heightmap { width, height, data }
}

// ---------------------------------------------------------------------------------------
// Error pyramid
// ---------------------------------------------------------------------------------------

/// Lowest pyramid level stored on the GPU (level L = blocks of 2^L x 2^L cells).
pub const PYRAMID_BASE_LEVEL: u32 = 2;

/// Per-block statistics over the map padded to a power-of-two square of `root_cells`.
/// Level L block = (min height, max height, E_L, max E_{L-2} over the block), where E_L is
/// the max deviation of the true heights from either triangulation of the block
/// corners, i.e. the geometric error of a mesh with vertex spacing 2^L.
/// `levels[i]` is level `PYRAMID_BASE_LEVEL + i`, `(root_cells >> L)^2` texels.
#[derive(Clone)]
pub struct Pyramid {
    pub root_cells: usize,
    pub levels: Vec<Vec<[f32; 4]>>,
    /// `errors[i]` = E_l for l = i + 1 (blocks of 2^l cells, `(root_cells >> l)^2` values):
    /// the exact error of a mesh with vertex spacing 2^l inside each block. Lets the LOD
    /// test look only at the blocks a triangle actually overlaps.
    pub errors: Vec<Vec<f32>>,
}

/// An inclusive rectangle `(x0, y0, x1, y1)` of samples, texels or cells.
pub type Rect = (usize, usize, usize, usize);

/// The texels [`Pyramid::update`] rewrote: per entry of `levels` and of
/// `errors`, inclusive texel rectangles (they may overlap; empty:
/// unchanged).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PyramidChange {
    pub levels: Vec<Vec<Rect>>,
    pub errors: Vec<Vec<Rect>>,
    /// Blocks scanned whole because the change lowered their worst sample
    /// (their error cannot follow from the changed samples alone).
    pub rescans: usize,
}

/// Blocks `b` (of `n`, `s` cells a side, on an axis of `cells` cells)
/// whose stats read a corner in `d0..=d1`: block `b` reads corners
/// `b·s ..= b·s + s`, clamped to the map (corners beyond it are copies of
/// the edge).
fn blocks_reading(d0: usize, d1: usize, cells: usize, n: usize, s: usize) -> Option<(usize, usize)> {
    let reads = |b: usize| (b * s).min(cells) <= d1 && (b * s + s).min(cells) >= d0;
    let first = (0..n).find(|&b| reads(b))?;
    let last = (first..n).take_while(|&b| reads(b)).last()?;
    Some((first, last))
}

/// Full scans of one level cheaper than this many samples run on the
/// calling thread: below it, starting threads costs more than they save.
const PARALLEL_SAMPLES: usize = 1 << 18;

impl Pyramid {
    /// Recompute every block that reads a corner in any of `corners`
    /// (inclusive rectangles, in samples) after the map of `cells` cells
    /// changed there: `h` gives the world height of any sample after the
    /// change and `before` the height of a sample in `corners` before it
    /// (both clamp beyond the map, as [`Heightmap::sampler`]). The result
    /// equals [`build_pyramid`] of the new heights.
    ///
    /// A block's min and max come from its four sub-blocks (from level 3
    /// on; below it the blocks are scanned). Its error is the largest
    /// deviation of any of its samples from the plane through its corners,
    /// so when the change leaves the corners alone only the changed samples'
    /// deviations move: with the old error `E`, and the largest deviation in
    /// the changed samples before (`a`) and after (`b`) the change, the new
    /// error is `max(E, b)` if `a < E` (the worst sample lies elsewhere) and
    /// `b` if `b >= E`. Only when the change lowered the block's worst
    /// sample (`a == E > b`), or moved a corner, is the block scanned whole.
    /// So an edit costs about its own samples per level, not the map.
    pub fn update(
        &mut self,
        cells: (usize, usize),
        h: impl Fn(usize, usize) -> f32 + Sync,
        before: impl Fn(usize, usize) -> f32,
        corners: &[Rect],
    ) -> PyramidChange {
        let k = self.root_cells.trailing_zeros();
        let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
        let mut change = PyramidChange {
            levels: vec![Vec::new(); self.levels.len()],
            errors: vec![Vec::new(); self.errors.len()],
            rescans: 0,
        };
        let edit = Edit {
            corners,
            before: &before,
            cells,
        };
        for l in 1..=k {
            let (n, s) = (self.root_cells >> l, 1usize << l);
            let mut rects = Vec::new();
            let mut blocks: Vec<(usize, usize)> = Vec::new();
            for &(x0, y0, x1, y1) in corners {
                let (Some((bx0, bx1)), Some((by0, by1))) = (
                    blocks_reading(x0, x1, cells.0, n, s),
                    blocks_reading(y0, y1, cells.1, n, s),
                ) else {
                    continue;
                };
                rects.push((bx0, by0, bx1, by1));
                blocks.extend((by0..=by1).flat_map(|by| (bx0..=bx1).map(move |bx| (by, bx))));
            }
            blocks.sort_unstable();
            blocks.dedup();
            // The error of each block, where the changed samples give it.
            let errors = &self.errors[l as usize - 1];
            let mut error: Vec<Option<f32>> = blocks
                .iter()
                .map(|&(by, bx)| edit.error(&h, l, bx, by, errors[by * n + bx], &mut change.rescans))
                .collect();
            let scan: Vec<(usize, usize)> = blocks
                .iter()
                .zip(&error)
                .filter(|(_, e)| e.is_none())
                .map(|(&b, _)| b)
                .collect();
            let mut scanned = full_stats(&h, cells, l, &scan, threads).into_iter();
            let stats: Vec<[f32; 3]> = blocks
                .iter()
                .zip(&mut error)
                .map(|(&(by, bx), e)| match e {
                    Some(e) => {
                        // Level 3 and up (`Edit::error`): the sub-blocks'
                        // level ran first.
                        let fine = &self.levels[(l - 1 - PYRAMID_BASE_LEVEL) as usize];
                        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
                        for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                            let [a, b, _, _] = fine[(by * 2 + dy) * n * 2 + bx * 2 + dx];
                            (lo, hi) = (lo.min(a), hi.max(b));
                        }
                        [lo, hi, *e]
                    }
                    None => scanned.next().expect("one scan per block without an error"),
                })
                .collect();
            let errors = &mut self.errors[l as usize - 1];
            for (&(by, bx), st) in blocks.iter().zip(&stats) {
                errors[by * n + bx] = st[2];
            }
            if l >= PYRAMID_BASE_LEVEL {
                // E_{l-2} of the sub-blocks is current: their levels ran
                // first (E_0 is not stored, so it is recomputed).
                let level = (l - PYRAMID_BASE_LEVEL) as usize;
                for (&(by, bx), &st) in blocks.iter().zip(&stats) {
                    let fine = |x: usize, y: usize| {
                        if l == 2 {
                            block_stats(&h, cells, 0, x, y)[2]
                        } else {
                            self.errors[l as usize - 3][y * n * 4 + x]
                        }
                    };
                    self.levels[level][by * n + bx] = level_entry(st, fine, n, by * n + bx);
                }
                change.levels[level] = rects.clone();
            }
            change.errors[l as usize - 1] = rects;
        }
        change
    }

    /// The lowest and highest world height of the map (the top block's).
    pub fn world_range(&self) -> [f32; 2] {
        let [lo, hi, _, _] = self.levels.last().expect("the pyramid has a top level")[0];
        [lo, hi]
    }
}

/// The changed samples of a [`Pyramid::update`], with their old values.
struct Edit<'a> {
    corners: &'a [Rect],
    before: &'a dyn Fn(usize, usize) -> f32,
    cells: (usize, usize),
}

impl Edit<'_> {
    /// World height of sample `(x, y)` (clamped to the map) before the
    /// change; `h` gives it after.
    fn before(&self, h: &impl Fn(usize, usize) -> f32, x: usize, y: usize) -> f32 {
        let (x, y) = (x.min(self.cells.0), y.min(self.cells.1));
        if self
            .corners
            .iter()
            .any(|&(x0, y0, x1, y1)| (x0..=x1).contains(&x) && (y0..=y1).contains(&y))
        {
            return (self.before)(x, y);
        }
        h(x, y)
    }

    /// The new error of the level-`l` block `(bx, by)`, whose error was
    /// `was`, from the changed samples alone; `None` if it needs a full
    /// scan (counted in `rescans` when the change lowered its worst
    /// sample). Levels below 3 always scan: their blocks are a few dozen
    /// samples, and their min and max have no stored sub-blocks.
    fn error(
        &self,
        h: &impl Fn(usize, usize) -> f32,
        l: u32,
        bx: usize,
        by: usize,
        was: f32,
        rescans: &mut usize,
    ) -> Option<f32> {
        if l < 3 {
            return None;
        }
        let s = 1usize << l;
        let (x0, y0) = (bx * s, by * s);
        // A block past the map's edge reads clamped copies of the edge
        // samples, which the rectangles below would miss; it is one row or
        // column, so scan it.
        if x0 > self.cells.0 || y0 > self.cells.1 {
            return None;
        }
        let (c, area) = block_frame(h, self.cells, l, bx, by);
        let (c_before, _) = block_frame(&|x, y| self.before(h, x, y), self.cells, l, bx, by);
        if c.map(f32::to_bits) != c_before.map(f32::to_bits) {
            return None;
        }
        let parts: Vec<Rect> = self.corners.iter().filter_map(|&r| intersect(r, area)).collect();
        let size = |(x0, y0, x1, y1): Rect| (x1 - x0 + 1) * (y1 - y0 + 1);
        if 4 * parts.iter().map(|&p| size(p)).sum::<usize>() >= size(area) {
            return None;
        }
        let deviation = |h: &dyn Fn(usize, usize) -> f32| {
            parts
                .iter()
                .map(|&p| scan(&h, c, (x0, y0), s, p)[2])
                .fold(0.0f32, f32::max)
        };
        let after = deviation(h);
        let before = deviation(&|x, y| self.before(h, x, y));
        if before < was {
            Some(was.max(after))
        } else if after >= was {
            Some(after)
        } else {
            *rescans += 1;
            None
        }
    }
}

fn intersect(a: Rect, b: Rect) -> Option<Rect> {
    let r = (a.0.max(b.0), a.1.max(b.1), a.2.min(b.2), a.3.min(b.3));
    (r.0 <= r.2 && r.1 <= r.3).then_some(r)
}

/// `(min, max, E_l)` of each of `blocks` (`(by, bx)`, row-major order) at
/// level `l`, scanned whole. On threads only when there are enough samples,
/// each with its own contiguous rows of the heightmap: a run of
/// neighbouring blocks when there are at least as many blocks as threads,
/// else a band of rows of one block (the bands merge with min and max,
/// which give the same bits in any order).
fn full_stats(
    h: &(impl Fn(usize, usize) -> f32 + Sync),
    cells: (usize, usize),
    l: u32,
    blocks: &[(usize, usize)],
    threads: usize,
) -> Vec<[f32; 3]> {
    let side = (1usize << l) + 1;
    if threads <= 1 || blocks.len() * side * side < PARALLEL_SAMPLES {
        return blocks
            .iter()
            .map(|&(by, bx)| block_stats(h, cells, l, bx, by))
            .collect();
    }
    if blocks.len() >= threads {
        let mut out = vec![[0.0f32; 3]; blocks.len()];
        let per = blocks.len().div_ceil(threads);
        std::thread::scope(|sc| {
            for (out, part) in out.chunks_mut(per).zip(blocks.chunks(per)) {
                sc.spawn(move || {
                    for (o, &(by, bx)) in out.iter_mut().zip(part) {
                        *o = block_stats(h, cells, l, bx, by);
                    }
                });
            }
        });
        return out;
    }
    let bands = threads / blocks.len();
    let s = 1usize << l;
    // (block, its corners, its origin, the band's samples)
    type Band = (usize, [f32; 4], (usize, usize), Rect);
    let jobs: Vec<Band> = blocks
        .iter()
        .enumerate()
        .flat_map(|(i, &(by, bx))| {
            let (c, (x0, y0, x1, y1)) = block_frame(h, cells, l, bx, by);
            let per = (y1 - y0 + 1).div_ceil(bands);
            (y0..=y1)
                .step_by(per)
                .map(move |ya| (i, c, (bx * s, by * s), (x0, ya, x1, (ya + per - 1).min(y1))))
        })
        .collect();
    let mut parts = vec![[0.0f32; 3]; jobs.len()];
    std::thread::scope(|sc| {
        for (o, &(_, c, origin, rows)) in parts.iter_mut().zip(&jobs) {
            sc.spawn(move || *o = scan(h, c, origin, s, rows));
        }
    });
    let mut merged = vec![[f32::MAX, f32::MIN, 0.0f32]; blocks.len()];
    for (&(i, ..), p) in jobs.iter().zip(&parts) {
        let m = &mut merged[i];
        *m = [m[0].min(p[0]), m[1].max(p[1]), m[2].max(p[2])];
    }
    merged
}

/// The corner heights of the level-`l` block `(bx, by)` of a map of
/// `cells` cells (world heights from `h`, which clamps beyond the map) and
/// the samples its stats read: up to its far corners, clamped to the map
/// (nodes beyond it are clamped copies, so they are skipped).
fn block_frame(
    h: &impl Fn(usize, usize) -> f32,
    cells: (usize, usize),
    l: u32,
    bx: usize,
    by: usize,
) -> ([f32; 4], Rect) {
    let (cx, cy) = cells;
    let s = 1usize << l;
    let (x0, y0) = (bx * s, by * s);
    let c = [h(x0, y0), h(x0 + s, y0), h(x0, y0 + s), h(x0 + s, y0 + s)];
    let xe = (x0 + s).min(cx.max(x0));
    let ye = (y0 + s).min(cy.max(y0));
    (c, (x0, y0, xe, ye))
}

/// `(min, max, E_l)` of the level-`l` block `(bx, by)` (2^l cells a side)
/// of a map of `cells` cells, with world heights from `h` (which clamps
/// beyond the map). The one definition both the full build and the
/// incremental update use, so they agree bit for bit.
fn block_stats(h: &impl Fn(usize, usize) -> f32, cells: (usize, usize), l: u32, bx: usize, by: usize) -> [f32; 3] {
    let (c, area) = block_frame(h, cells, l, bx, by);
    scan(h, c, (bx << l, by << l), 1 << l, area)
}

/// `(min, max, largest deviation)` of the samples `rows` (inclusive) of
/// the block at `origin`, `s` cells a side, with corner heights `c`.
fn scan(h: &impl Fn(usize, usize) -> f32, c: [f32; 4], origin: (usize, usize), s: usize, rows: Rect) -> [f32; 3] {
    let (x0, y0) = origin;
    let (mut lo, mut hi, mut err) = (f32::MAX, f32::MIN, 0.0f32);
    for y in rows.1..=rows.3 {
        let ty = (y - y0) as f32 / s as f32;
        for x in rows.0..=rows.2 {
            let tx = (x - x0) as f32 / s as f32;
            let v = h(x, y);
            // The mesh is triangles, not bilinear patches: measure against
            // both diagonal splits of the block (whichever LEB uses), which
            // across sharp features deviates up to ~2x more than bilinear.
            let [c00, c10, c01, c11] = c;
            let diag_a = if tx >= ty {
                c00 + (c10 - c00) * tx + (c11 - c10) * ty
            } else {
                c00 + (c11 - c01) * tx + (c01 - c00) * ty
            };
            let diag_b = if tx + ty <= 1.0 {
                c00 + (c10 - c00) * tx + (c01 - c00) * ty
            } else {
                c11 + (c11 - c01) * (tx - 1.0) + (c11 - c10) * (ty - 1.0)
            };
            err = err.max((v - diag_a).abs()).max((v - diag_b).abs());
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    [lo, hi, err]
}

/// Level-`l` pyramid entry of block `i` (row-major, `n` a side): its own
/// stats and the largest `E_{l-2}` among its 4x4 sub-blocks.
fn level_entry(stats: [f32; 3], fine_error: impl Fn(usize, usize) -> f32, n: usize, i: usize) -> [f32; 4] {
    let (bx, by) = (i % n, i / n);
    let mut e2 = 0.0f32;
    for y in 0..4 {
        for x in 0..4 {
            e2 = e2.max(fine_error(bx * 4 + x, by * 4 + y));
        }
    }
    let [lo, hi, e] = stats;
    [lo, hi, e, e2]
}

/// The pyramid of a map of `cells` cells whose sample `(x, y)` has the
/// world height `h(x, y)` (clamped beyond the map, as
/// [`Heightmap::sampler`]).
pub fn build_pyramid(cells: (usize, usize), h: impl Fn(usize, usize) -> f32 + Sync) -> Pyramid {
    let root_cells = cells
        .0
        .max(cells.1)
        .next_power_of_two()
        .max(1 << (PYRAMID_BASE_LEVEL + 2));
    let k = root_cells.trailing_zeros();
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get());

    // stats[L] for L in 0..=k as (min, max, E_L)
    let mut stats: Vec<Vec<[f32; 3]>> = Vec::new();
    for l in 0..=k {
        let n = root_cells >> l;
        let mut out = vec![[0.0f32; 3]; n * n];
        let rows_per = n.div_ceil(threads);
        let h = &h;
        std::thread::scope(|sc| {
            for (ci, chunk) in out.chunks_mut(rows_per * n).enumerate() {
                sc.spawn(move || {
                    for (i, o) in chunk.iter_mut().enumerate() {
                        *o = block_stats(h, cells, l, i % n, ci * rows_per + i / n);
                    }
                });
            }
        });
        stats.push(out);
    }

    let levels = (PYRAMID_BASE_LEVEL..=k)
        .map(|l| {
            let n = root_cells >> l;
            let fine = &stats[(l - 2) as usize];
            (0..n * n)
                .map(|i| level_entry(stats[l as usize][i], |x, y| fine[y * n * 4 + x][2], n, i))
                .collect()
        })
        .collect();
    let errors = stats[1..].iter().map(|l| l.iter().map(|s| s[2]).collect()).collect();
    Pyramid {
        root_cells,
        levels,
        errors,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bits(p: &Pyramid) -> (Vec<Vec<[u32; 4]>>, Vec<Vec<u32>>) {
        (
            p.levels
                .iter()
                .map(|l| l.iter().map(|v| v.map(f32::to_bits)).collect())
                .collect(),
            p.errors
                .iter()
                .map(|l| l.iter().map(|v| v.to_bits()).collect())
                .collect(),
        )
    }

    fn build(hm: &Heightmap, scale: f32, offset: f32) -> Pyramid {
        build_pyramid(hm.cells(), hm.sampler(scale, offset))
    }

    /// `pyramid` after `hm` changed in `rects` from `old`.
    fn update(
        pyramid: &mut Pyramid,
        hm: &Heightmap,
        old: &Heightmap,
        scale: f32,
        offset: f32,
        rects: &[Rect],
    ) -> PyramidChange {
        pyramid.update(hm.cells(), hm.sampler(scale, offset), old.sampler(scale, offset), rects)
    }

    /// The error of a block follows from the changed samples unless the
    /// change lowers its worst sample: raising a spike above everything,
    /// or editing away from it, scans no large block; flattening it again
    /// rescans the blocks it was the worst of. Every step equals a rebuild.
    #[test]
    fn errors_follow_from_the_changed_samples_unless_the_worst_sample_drops() {
        let mut hm = generate(129, 129, 5);
        let (scale, offset) = (300.0, 10.0);
        let mut pyramid = build(&hm, scale, offset);
        let spike = (41, 70);
        let flat = hm.data[spike.1 * hm.width + spike.0];
        let set = |hm: &mut Heightmap, pyramid: &mut Pyramid, (x, y): (usize, usize), v: f32| {
            let rect = [(x, y, x, y)];
            let old = hm.clone();
            hm.data[y * hm.width + x] = v;
            let change = update(pyramid, hm, &old, scale, offset, &rect);
            let rebuilt = build(hm, scale, offset);
            assert_eq!(bits(pyramid), bits(&rebuilt), "setting {x}, {y} to {v}");
            change.rescans
        };
        assert_eq!(set(&mut hm, &mut pyramid, spike, 5.0), 0, "raising the spike");
        assert_eq!(set(&mut hm, &mut pyramid, (90, 20), 2.0), 0, "an edit away from it");
        let rescans = set(&mut hm, &mut pyramid, spike, flat);
        // Levels 3 to 7 (the top): the spike was the worst sample of each
        // block holding it.
        assert_eq!(rescans, 5, "flattening it");
    }

    /// The full scans on threads (runs of blocks, and bands of rows of one
    /// block) give the same bits as the scan on one thread: a 512-cell map
    /// rewritten whole, then a spike raised and flattened (which rescans the
    /// top block, 513² samples).
    #[test]
    fn threaded_scans_equal_a_rebuild() {
        let mut hm = generate(513, 513, 9);
        let (scale, offset) = (250.0, -4.0);
        let mut pyramid = build(&hm, scale, offset);
        let whole = [(0, 0, 512, 512)];
        let old = hm.clone();
        for (i, v) in hm.data.iter_mut().enumerate() {
            *v = 0.5 * *v + 0.0001 * (i % 97) as f32;
        }
        update(&mut pyramid, &hm, &old, scale, offset, &whole);
        assert_eq!(bits(&pyramid), bits(&build(&hm, scale, offset)), "the whole map");
        let spike = [(301, 222, 301, 222)];
        let flat = hm.clone();
        hm.data[222 * 513 + 301] = 9.0;
        update(&mut pyramid, &hm, &flat, scale, offset, &spike);
        let raised = hm.clone();
        hm.data[222 * 513 + 301] = flat.data[222 * 513 + 301];
        let change = update(&mut pyramid, &hm, &raised, scale, offset, &spike);
        assert_eq!(change.rescans, 7, "levels 3 to 9 rescan");
        assert_eq!(bits(&pyramid), bits(&build(&hm, scale, offset)), "the spike flattened");
    }

    fn inside(rects: &[Rect], n: usize, i: usize) -> bool {
        rects
            .iter()
            .any(|&(x0, y0, x1, y1)| (x0..=x1).contains(&(i % n)) && (y0..=y1).contains(&(i / n)))
    }

    /// Updating the pyramid after edits gives exactly the pyramid built
    /// from scratch, and every texel that changed is in the reported
    /// rectangles: edits at the map's edges and corners, across block
    /// boundaries, one corner, and heights outside the original [0, 1].
    #[test]
    fn pyramid_updates_equal_a_rebuild() {
        // 100 x 70 cells: not square, not a power of two (the pyramid pads
        // to 128 and clamps beyond the map).
        let mut hm = generate(101, 71, 3);
        let (scale, offset) = (420.0, -35.0);
        let mut pyramid = build(&hm, scale, offset);
        // Each update takes one or more rectangles (several at once share
        // the blocks they both reach).
        let edits: [&[(Rect, f32)]; 6] = [
            &[((10, 10, 20, 14), 1.6)],
            &[((0, 0, 3, 2), -0.4), ((95, 60, 100, 70), 0.9)],
            &[((31, 31, 33, 33), 0.0), ((34, 31, 36, 33), 0.5), ((64, 0, 64, 70), 2.5)],
            &[((50, 40, 50, 40), -1.0)],
            &[((0, 66, 100, 70), 0.25)],
            &[
                ((5, 5, 6, 6), 3.0),
                ((90, 5, 91, 6), -3.0),
                ((5, 60, 6, 61), 1.0),
                ((90, 60, 91, 61), 0.1),
            ],
        ];
        for (n, edit) in edits.into_iter().enumerate() {
            let rects: Vec<Rect> = edit.iter().map(|e| e.0).collect();
            let old = hm.clone();
            for &((x0, y0, x1, y1), value) in edit {
                for y in y0..=y1 {
                    for x in x0..=x1 {
                        hm.data[y * hm.width + x] = value + 0.001 * (x * 7 + y * 3) as f32;
                    }
                }
            }
            let before = bits(&pyramid);
            let change = update(&mut pyramid, &hm, &old, scale, offset, &rects);
            let after = bits(&pyramid);
            let rebuilt = build(&hm, scale, offset);
            assert_eq!(after, bits(&rebuilt), "edit {n}: the update equals the rebuild");
            assert_eq!(
                pyramid.world_range(),
                hm.world_range(scale, offset),
                "edit {n}: the height range"
            );
            let mut changed = 0;
            for (l, (old, new)) in before.0.iter().zip(&after.0).enumerate() {
                let side = (old.len() as f64).sqrt() as usize;
                for (i, (a, b)) in old.iter().zip(new).enumerate() {
                    if a != b {
                        changed += 1;
                        assert!(
                            inside(&change.levels[l], side, i),
                            "edit {n}: level {l} texel {i} changed outside {:?}",
                            change.levels[l]
                        );
                    }
                }
            }
            for (l, (old, new)) in before.1.iter().zip(&after.1).enumerate() {
                let side = (old.len() as f64).sqrt() as usize;
                for (i, (a, b)) in old.iter().zip(new).enumerate() {
                    if a != b {
                        assert!(
                            inside(&change.errors[l], side, i),
                            "edit {n}: error level {l} texel {i} changed outside {:?}",
                            change.errors[l]
                        );
                    }
                }
            }
            assert!(changed > 0, "edit {n} changed something");
            // The top level is a single block; it always reads the edit.
            assert!(
                change.levels.last().unwrap().iter().all(|&r| r == (0, 0, 0, 0))
                    && !change.levels.last().unwrap().is_empty()
            );
            assert_eq!(
                change.levels[0].len(),
                rects.len(),
                "one region per rectangle at the finest level"
            );
        }
    }

    #[test]
    fn corners_average_the_cells_around_them() {
        let cells = (3, 2);
        let ground = |x: usize, y: usize| (y * 3 + x) as f32;
        assert_eq!(Heightmap::corner(cells, ground, 0, 0), 0.0);
        assert_eq!(Heightmap::corner(cells, ground, 1, 1), (0.0 + 1.0 + 3.0 + 4.0) / 4.0);
        assert_eq!(Heightmap::corner(cells, ground, 3, 2), 5.0);
        assert_eq!(Heightmap::corner(cells, ground, 3, 1), (2.0 + 5.0) / 2.0);
    }
}
