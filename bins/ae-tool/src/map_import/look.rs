//! A Recoil map's look as a tileset of its own.
//!
//! There a texture covers the whole map, a texel a metre, and up to four
//! tiled detail textures give it relief and grain close up. Here a cell
//! names a material. So the cells are grouped by their colour and by how
//! much of each detail they have (k-means), and each group is a layer: a
//! tile woven from patches of the map's own normals where the group is
//! ([`weave`]), with the details over it at the group's own weights, as
//! Recoil mixes them. Cliffs are of the game's own rock: a texture from above
//! has nothing to show on them. A cell between two groups is of either, by chance and its
//! distance to both, so that what fades on the map fades here.

use super::lua::Table;
use super::picture::{self, Picture};
use super::smf::{Files, Smf};
use super::weave::{PATCH, Texel, weave};
use crate::tileset::{Scan, Spec, SpecLayer};
use ae_model::ktx;
use ae_render::terrain::tileset::{FILE, File, FileLayer, MAX_LAYERS, MaterialLayers, layer_files, no_strata};
use anyhow::{Context, Result, ensure};
use std::path::Path;

/// The cliffs' layer: this one of this set of the game's.
const ROCK: (&str, &str) = ("games/skirmish/content/tilesets/mars", "rock");
/// A cell steeper than this (1 - the normal's y) shows its cliff layer: the
/// middle of [`CLIFF_SLOPE`].
pub const STEEP: f32 = 0.42;
const CLIFF_SLOPE: (f32, f32) = (0.32, 0.52);
/// What a cell is grouped by: its colour (Lab) and its details' shares.
type Point = [f32; 7];
/// The sim shows a cell it blocks as the map's fourth material.
const BLOCKED: usize = 3;
const ROUGHNESS: f32 = 0.85;

/// How much farther than the nearest a cell's group may be from it, and how
/// much of a cell's error goes on to the next ones.
const BLOT: f32 = 10.0;
const KEPT: f32 = 0.7;
/// A layer's tile, metres along its side: one of these, by how well whole
/// repeats of its details fit.
const TILES: [usize; 3] = [48, 64, 96];
/// What a side away from the light painted into the texture has of it, at
/// least: what is darker is nearly black, and has no colour to bring back.
const DARKEST: f32 = 0.4;
/// How much brighter than the ground around it a texel may become by it.
const STANDS_OUT: f32 = 1.15;
/// Patches of the painting a layer is woven from, at most.
const PATCHES: usize = 300;
/// What light falls on flat ground in the game, by channel: its sun's and
/// sky's tints at their shares (`client/skirmish/src/lighting.rs`).
const LIGHT: Colour = [1.02, 1.0, 0.94];

/// Red, green and blue, 0 to 255 in sRGB.
pub type Colour = [f32; 3];
/// A normal's part of a texel: this much is all of it across.
const BENT: f32 = 128.0;

/// A detail texture.
struct Detail {
    name: String,
    /// `None`: no grain.
    picture: Option<Picture>,
    /// Metres a repeat.
    repeat: f64,
}

struct Layer {
    colour: Colour,
    /// How much of each detail it has: their sum is 1 where they hide the
    /// ground's own normal.
    shares: [f32; 4],
    /// What its tile is woven from: patches of the map's own normals.
    patches: Vec<Vec<Texel>>,
}

impl Layer {
    /// The detail it has most of.
    fn detail(&self) -> usize {
        (0..4)
            .max_by(|&a, &b| self.shares[a].total_cmp(&self.shares[b]).then(b.cmp(&a)))
            .unwrap_or(0)
    }
}

pub struct Look {
    details: Vec<Detail>,
    /// The details are normals with the grain in their alpha (`DNTS`), not a
    /// grey picture.
    normals: bool,
    grain: bool,
    /// What the map's own light makes of a colour, by channel.
    light: Colour,
    /// The ground's. The cliffs' is the one after them.
    layers: Vec<Layer>,
    /// The cliffs' mean colour.
    cliff: Colour,
    pub materials: Vec<MaterialLayers>,
    /// A material per cell of the map's own grid.
    pub cells: Vec<u8>,
    /// The light painted into the map's texture ([`painted_light`]).
    sun: [f32; 2],
    /// How strong the layers' grain and relief are: 1 as Recoil's.
    strong: f32,
}

/// SplitMix64: the same map gives the same package.
struct Random(u64);

impl Random {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.0 ^ self.0 >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ z >> 31) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() * n as f64) as usize
    }
}

/// The sRGB value, 0 to 255, of a light.
pub(super) fn srgb(v: f32) -> f32 {
    let v = v.clamp(0.0, 1.0);
    255.0
        * if v <= 0.0031308 {
            v * 12.92
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        }
}

/// The light of an sRGB value, 0 to 255.
pub(super) fn linear(v: f32) -> f32 {
    let v = v.clamp(0.0, 255.0) / 255.0;
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// Recoil knows no linear light: it filters and lights a texture's sRGB values
/// as they are, and from afar its ground is of their mean. Here the mean is
/// the light's, which is more where a texture has contrast. So the texels are
/// scaled until their light is that of their values' mean.
fn to_mean(texels: &mut [Colour]) {
    for c in 0..3 {
        let n = texels.len() as f64;
        let wanted = texels.iter().map(|t| t[c].clamp(0.0, 255.0) as f64).sum::<f64>() / n;
        for _ in 0..4 {
            let mean = texels.iter().map(|t| linear(t[c]) as f64).sum::<f64>() / n;
            let scale = (linear(wanted as f32) as f64 / mean.max(1e-6)).powf(1.0 / 2.2) as f32;
            texels.iter_mut().for_each(|t| t[c] *= scale);
        }
    }
}

fn lab(c: [u8; 3]) -> [f32; 3] {
    let [r, g, b] = c.map(|v| linear(v as f32));
    let f = |v: f32| (v + 1e-4).cbrt();
    let x = f((0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.9505);
    let y = f(0.2126 * r + 0.7152 * g + 0.0722 * b);
    let z = f((0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.089);
    [116.0 * y - 16.0, 500.0 * (x - y), 200.0 * (y - z)]
}

fn grey(c: Colour) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn distance(a: &Point, b: &Point) -> f32 {
    a.iter().zip(b).map(|(a, b)| (a - b) * (a - b)).sum()
}

fn nearest(p: &Point, middles: &[Point]) -> usize {
    (0..middles.len())
        .min_by(|&a, &b| distance(p, &middles[a]).total_cmp(&distance(p, &middles[b])))
        .unwrap_or(0)
}

/// The mean over three by three cells: a material is of a patch of ground.
fn smooth<const N: usize>(points: &[[f32; N]], w: usize) -> Vec<[f32; N]> {
    let h = points.len() / w;
    let pass = |a: &[[f32; N]], step: usize, place: &dyn Fn(usize) -> (usize, usize)| -> Vec<[f32; N]> {
        (0..a.len())
            .map(|i| {
                let (at, n) = place(i);
                let before = if at > 0 { i - step } else { i };
                let after = if at + 1 < n { i + step } else { i };
                std::array::from_fn(|c| (a[before][c] + a[i][c] + a[after][c]) / 3.0)
            })
            .collect()
    };
    let across = pass(points, 1, &|i| (i % w, w));
    pass(&across, w, &|i| (i / w, h))
}

/// The light painted into the map's texture: how much brighter than the mean
/// it is per unit of the ground's normal to the east and to the south. Its
/// sun need not be where the map's own is. `faces`: each cell's normal, those
/// two parts; `slope`: 1 - its third.
fn painted_light(colour: &[[u8; 3]], faces: &[[f32; 2]], slope: &[f32]) -> [f32; 2] {
    // By steepness, as steep ground is of other colours than flat: each to
    // its own mean, and all three alike.
    let (mut xx, mut xy, mut yy, mut xv, mut yv) = (0.0f64, 0.0, 0.0, 0.0, 0.0);
    for (from, to) in [(0.02, 0.15), (0.15, CLIFF_SLOPE.0), (CLIFF_SLOPE.0, 2.0)] {
        let cells: Vec<[f64; 3]> = (0..colour.len())
            .filter(|&i| slope[i] > from && slope[i] <= to)
            .map(|i| {
                [
                    faces[i][0] as f64,
                    faces[i][1] as f64,
                    grey(colour[i].map(|v| v as f32)) as f64,
                ]
            })
            .collect();
        if cells.len() < 50 {
            continue;
        }
        let n = cells.len() as f64;
        let mean: [f64; 3] = std::array::from_fn(|c| cells.iter().map(|v| v[c]).sum::<f64>() / n);
        for v in &cells {
            let (x, y) = (v[0] - mean[0], v[1] - mean[1]);
            let bright = v[2] / mean[2].max(1.0) - 1.0;
            xx += x * x / n;
            xy += x * y / n;
            yy += y * y / n;
            xv += x * bright / n;
            yv += y * bright / n;
        }
    }
    let det = xx * yy - xy * xy;
    if det < 1e-9 {
        return [0.0; 2];
    }
    [((xv * yy - yv * xy) / det) as f32, ((yv * xx - xv * xy) / det) as f32]
}

/// That light on ground with this normal: 1 where it is flat.
fn light_on(sun: [f32; 2], face: [f32; 2]) -> f32 {
    (1.0 + sun[0] * face[0] + sun[1] * face[1]).max(DARKEST)
}

/// What a texel this bright is multiplied with to be without that light. A
/// painter's highlight on an edge that faces away from it is no shade to lift:
/// nothing gets much brighter than the `tone` of the ground around it.
fn cleared(bright: f32, light: f32, tone: f32) -> f32 {
    let most = (tone * STANDS_OUT / bright.max(1.0)).max(1.0);
    (1.0 / light).min(most)
}

/// The colours without that light.
fn unlit(colour: &[[u8; 3]], faces: &[[f32; 2]], sun: [f32; 2]) -> Vec<[u8; 3]> {
    (colour.iter().zip(faces))
        .map(|(c, f)| {
            let light = light_on(sun, *f);
            c.map(|v| (v as f32 / light).round().clamp(0.0, 255.0) as u8)
        })
        .collect()
}

/// At most `k` groups of the points: their middles.
fn group(points: &[Point], k: usize, random: &mut Random) -> Vec<Point> {
    // What covers less of the map counts for more than its cells: a tenth of
    // the cells for about a third of a layer's claim.
    let bin = |p: &Point| p.map(|v| (v / 6.0).round() as i16);
    let mut many: std::collections::HashMap<[i16; 7], u32> = Default::default();
    points.iter().for_each(|p| *many.entry(bin(p)).or_default() += 1);
    let least = (points.len() / 2_000).max(1) as f64;
    let claim: Vec<f64> = (points.iter())
        .map(|p| 1.0 / (many[&bin(p)] as f64).max(least).sqrt())
        .collect();
    let most = claim.iter().copied().fold(0.0, f64::max);
    let mut sample = Vec::with_capacity(20_000);
    for _ in 0..1_000_000 {
        let i = random.below(points.len());
        if random.next() * most < claim[i] {
            sample.push(points[i]);
        }
        if sample.len() == 20_000 {
            break;
        }
    }
    if sample.is_empty() {
        sample.push(points[0]);
    }
    // From points far from those taken before, each the likelier the farther.
    let mut middles = vec![sample[0]];
    let mut far = vec![f32::MAX; sample.len()];
    while middles.len() < k {
        let last = middles[middles.len() - 1];
        far.iter_mut()
            .zip(&sample)
            .for_each(|(d, p)| *d = d.min(distance(p, &last)));
        // (Under one step of Lab apart they look the same.)
        if far.iter().all(|&d| d < 1.0) {
            break;
        }
        let mut left = random.next() * far.iter().map(|&d| d as f64).sum::<f64>();
        let next = far.iter().position(|&d| {
            left -= d as f64;
            left < 0.0
        });
        middles.push(sample[next.unwrap_or(0)]);
    }
    for _ in 0..25 {
        let mut sums = vec![([0.0f64; 7], 0u32); middles.len()];
        for p in &sample {
            let (sum, n) = &mut sums[nearest(p, &middles)];
            sum.iter_mut().zip(p).for_each(|(s, v)| *s += *v as f64);
            *n += 1;
        }
        middles = (sums.iter().filter(|s| s.1 > 0))
            .map(|(sum, n)| sum.map(|s| (s / *n as f64) as f32))
            .collect();
    }
    middles
}

/// A square picture's texel at (u, v) in repeats, smoothly between four.
fn sample<T: Copy, const N: usize>(
    texels: &[T],
    side: usize,
    u: f32,
    v: f32,
    read: impl Fn(T) -> [f32; N],
) -> [f32; N] {
    let n = side as isize;
    let (x, y) = (u * side as f32 - 0.5, v * side as f32 - 0.5);
    let (fx, fy) = (x - x.floor(), y - y.floor());
    let at = |dx: isize, dy: isize| {
        let (x, y) = (
            (x.floor() as isize + dx).rem_euclid(n),
            (y.floor() as isize + dy).rem_euclid(n),
        );
        read(texels[(y * n + x) as usize])
    };
    let (a, b, c, d) = (at(0, 0), at(1, 0), at(0, 1), at(1, 1));
    std::array::from_fn(|i| (a[i] * (1.0 - fx) + b[i] * fx) * (1.0 - fy) + (c[i] * (1.0 - fx) + d[i] * fx) * fy)
}

/// What the map's sun and ambient light make of a flat ground's colour, by
/// channel, at no change of its brightness.
fn light(info: &Table) -> Colour {
    let three = |key: &str, or: f64| -> [f64; 3] {
        std::array::from_fn(|c| info.number(&format!("lighting.{key}.{}", c + 1)).unwrap_or(or))
    };
    let sun = three("sundir", 1.0);
    let up = (sun[1] / sun.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-6)).clamp(0.0, 1.0);
    let (ambient, direct) = (three("groundambientcolor", 0.5), three("grounddiffusecolor", 0.5));
    let light: [f64; 3] = std::array::from_fn(|c| (ambient[c] + direct[c] * up).max(0.0));
    let grey = 0.2126 * light[0] + 0.7152 * light[1] + 0.0722 * light[2];
    match grey > 1e-3 {
        true => light.map(|v| (v / grey) as f32),
        false => [1.0; 3],
    }
}

/// A texture's name for people: `Ground_Grass_1k_dnts` as "ground grass".
fn plain_name(path: &str) -> String {
    let file = path.rsplit('/').next().unwrap_or(path);
    let mut stem = file.rsplit_once('.').map_or(file, |s| s.0);
    while let Some(s) = ["_dnts", "_highpass", "_norm", "_1k"]
        .iter()
        .find_map(|end| stem.strip_suffix(end))
    {
        stem = s;
    }
    stem.replace('_', " ")
}

/// The group of each point: near its own, and such that over a few cells
/// the groups' mean is the points'. What a cell's group lacks of its point
/// goes to the cells after it (error diffusion, Floyd and Steinberg).
fn diffused(points: &[Point], middles: &[Point], w: usize) -> Vec<usize> {
    let mut owed = vec![[0.0f32; 7]; points.len() + w + 1];
    (points.iter().enumerate())
        .map(|(i, p)| {
            let wanted: Point = std::array::from_fn(|c| p[c] + owed[i][c]);
            // (A group far from the cell's own would show as a blot.)
            let reach = distance(p, &middles[nearest(p, middles)]).sqrt() + BLOT;
            let group = (0..middles.len())
                .filter(|&g| distance(p, &middles[g]).sqrt() <= reach)
                .min_by(|&a, &b| distance(&wanted, &middles[a]).total_cmp(&distance(&wanted, &middles[b])))
                .unwrap_or(0);
            let left: Point = std::array::from_fn(|c| wanted[c] - middles[group][c]);
            let long = left.iter().map(|v| v * v).sum::<f32>().sqrt();
            let keep = KEPT * (BLOT / long.max(1e-6)).min(1.0);
            let (x, next) = (i % w, i + w);
            let mut give = |at: usize, share: f32| (0..7).for_each(|c| owed[at][c] += left[c] * keep * share / 16.0);
            if x + 1 < w {
                give(i + 1, 7.0);
                give(next + 1, 1.0);
            }
            if x > 0 {
                give(next - 1, 3.0);
            }
            give(next, 5.0);
            group
        })
        .collect()
}

/// The patches of the map's own normals to weave the cells' tile from.
fn patches(
    smf: &Smf,
    normals: Option<&Picture>,
    cells: &[usize],
    member: &[bool],
    random: &mut Random,
) -> Vec<Vec<Texel>> {
    let span = PATCH / 8;
    let (w, h) = (smf.w, smf.h);
    // How many of a patch's cells are the group's.
    let own = |i: usize| (0..span * span).filter(|k| member[i + k / span * w + k % span]).count();
    let mut places: Vec<(usize, usize)> = (0..PATCHES * 8)
        .map(|_| cells[random.below(cells.len())])
        .filter(|&i| i % w + span <= w && i / w + span <= h)
        .map(|i| (own(i), i))
        .collect();
    places.sort_unstable_by_key(|&(n, i)| (std::cmp::Reverse(n), i));
    places.dedup();
    places.truncate(PATCHES);
    // The map's own normals, across and down, less the patch's mean: the
    // heights have that.
    let bends = |x: usize, y: usize| -> Vec<Texel> {
        let Some(n) = normals else {
            return vec![[0.0; 2]; PATCH * PATCH];
        };
        let mut all: Vec<Texel> = (0..PATCH * PATCH)
            .map(|k| {
                let (x, y) = ((x + k % PATCH) * n.w / (w * 8), (y + k / PATCH) * n.h / (h * 8));
                let t = n.texels[y.min(n.h - 1) * n.w + x.min(n.w - 1)].map(|v| v as f32 / 127.5 - 1.0);
                let share = (t[3] + 1.0) / 2.0 * BENT;
                [t[0] * share, t[1] * share]
            })
            .collect();
        for c in 0..2 {
            let mean = all.iter().map(|b| b[c]).sum::<f32>() / all.len() as f32;
            all.iter_mut().for_each(|b| b[c] -= mean);
        }
        all
    };
    let mut out: Vec<(f32, Vec<Texel>)> = (places.iter())
        .map(|&(_, i)| bends(i % w * 8, i / w * 8))
        .map(|patch| (patch.iter().flatten().map(|v| v * v).sum::<f32>(), patch))
        .collect();
    // The busiest hold what stands out (a metal spot, a path): once on the
    // map, and in every repeat of a tile.
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    out.truncate((out.len() * 4).div_ceil(5));
    out.into_iter().map(|p| p.1).collect()
}

impl Look {
    /// `faces`: each cell's normal to the east and to the south; `slope`:
    /// 1 - its part upwards.
    pub fn new(files: &Files, info: &Table, smf: &Smf, faces: &[[f32; 2]], slope: &[f32], strong: f32) -> Result<Self> {
        let find = |key: &str| info.text(&format!("resources.{key}")).and_then(|name| files.find(name));
        let mut details = Vec::new();
        let mut channels = Vec::new();
        for i in 0..4 {
            let of = |list: &str, or: f64| info.number(&format!("splats.{list}.{}", i + 1)).unwrap_or(or);
            let (scale, strength) = (of("texscales", 0.02), of("texmults", 1.0));
            if let Some((path, bytes)) = find(&format!("splatdetailnormaltex{}", i + 1))
                && scale > 0.0
                && strength > 0.0
            {
                channels.push((i, strength as f32));
                details.push(Detail {
                    name: plain_name(path),
                    picture: Some(picture::read(bytes, path)?),
                    repeat: 1.0 / scale,
                });
            }
        }
        let weights = find("splatdistrtex").filter(|_| !details.is_empty());
        let shares: Vec<[f32; 4]> = match weights {
            Some((path, bytes)) => (picture::read(bytes, path)?.parts(smf.w, smf.h).iter())
                .map(|t| {
                    let mut share = [0.0; 4];
                    for (k, &(c, strength)) in channels.iter().enumerate() {
                        share[k] = t[c] / 255.0 * strength;
                    }
                    share
                })
                .collect(),
            None => {
                let file = find("detailtex");
                println!(
                    "no detail normals in it: the layers have {}",
                    if file.is_some() {
                        "its plain detail texture"
                    } else {
                        "no grain"
                    }
                );
                details = vec![Detail {
                    name: "ground".into(),
                    picture: file.map(|(path, bytes)| picture::read(bytes, path)).transpose()?,
                    repeat: 50.0,
                }];
                vec![[1.0, 0.0, 0.0, 0.0]; smf.w * smf.h]
            }
        };
        // The colours without the light painted into them: the game has its own.
        let sun = painted_light(&smf.colour, faces, slope);
        println!(
            "light painted into its texture: {:.0}% of the brightness, from {:.0} degrees east of south",
            100.0 * sun[0].hypot(sun[1]),
            sun[0].atan2(sun[1]).to_degrees()
        );
        let colour = unlit(&smf.colour, faces, sun);
        // Lightness counts for less than hue: what shadows are in the texture
        // stay in it.
        let points: Vec<Point> = (colour.iter().zip(&shares))
            .map(|(&c, s)| {
                let [l, a, b] = lab(c);
                [l, 1.3 * a, 1.3 * b, 20.0 * s[0], 20.0 * s[1], 20.0 * s[2], 20.0 * s[3]]
            })
            .collect();
        let points = smooth(&points, smf.w);

        let normals = find("detailnormaltex")
            .map(|(path, bytes)| picture::read(bytes, path))
            .transpose()?;
        let mut random = Random(1);
        let steep: Vec<usize> = (0..points.len()).filter(|&i| slope[i] > STEEP).collect();
        let flat: Vec<usize> = (0..points.len()).filter(|&i| slope[i] <= STEEP).collect();
        let mean = |cells: &[usize], v: &dyn Fn(usize) -> f32| {
            (cells.iter().map(|&i| v(i) as f64).sum::<f64>() / cells.len().max(1) as f64) as f32
        };
        let tone = |cells: &[usize]| -> Colour { std::array::from_fn(|c| mean(cells, &|i| colour[i][c] as f32)) };
        let ground: Vec<Point> = flat.iter().map(|&i| points[i]).collect();
        let middles = group(&ground, MAX_LAYERS - 1, &mut random);
        let mut members = vec![Vec::new(); middles.len()];
        (flat.iter()).for_each(|&i| members[nearest(&points[i], &middles)].push(i));
        let mut order: Vec<usize> = (0..middles.len()).filter(|&g| !members[g].is_empty()).collect();
        order.sort_by_key(|&g| std::cmp::Reverse(members[g].len()));
        let mut layers: Vec<Layer> = Vec::new();
        let mut rank = vec![0; middles.len()];
        for &g in &order {
            rank[g] = layers.len();
            let cells = &members[g];
            let mut member = vec![false; points.len()];
            cells.iter().for_each(|&i| member[i] = true);
            layers.push(Layer {
                colour: tone(cells),
                shares: std::array::from_fn(|k| mean(cells, &|i| shares[i][k])),
                patches: patches(smf, normals.as_ref(), cells, &member, &mut random),
            });
        }
        let ground: Vec<usize> = (diffused(&points, &middles, smf.w).into_iter())
            .map(|g| rank[g])
            .collect();

        let mut look = Self {
            details,
            normals: weights.is_some(),
            grain: info.flag("resources.splatdetailnormaldiffusealpha"),
            light: light(info),
            layers,
            cliff: tone(&steep),
            materials: Vec::new(),
            cells: Vec::new(),
            sun,
            strong,
        };
        let rock = look.layers.len() as u8;
        for i in 0..rock {
            look.materials.push(MaterialLayers {
                name: look.name(i as usize),
                ground: i,
                cliff: rock,
            });
        }
        while look.materials.len() < BLOCKED {
            let mut spare = look.materials[0].clone();
            spare.name = format!("{} (spare {})", spare.name, look.materials.len());
            look.materials.push(spare);
        }
        look.materials.insert(
            BLOCKED,
            MaterialLayers {
                name: "blocked".into(),
                ground: rock,
                cliff: rock,
            },
        );
        println!("{rock} layers of ground, and one of cliffs");
        look.cells = ground.iter().map(|&g| (g + (g >= BLOCKED) as usize) as u8).collect();
        Ok(look)
    }

    fn name(&self, layer: usize) -> String {
        let me = &self.layers[layer];
        let before = self.layers[..layer]
            .iter()
            .filter(|l| l.detail() == me.detail())
            .count();
        let mut name = self.details[me.detail()].name.clone();
        // (Two of the four textures may be one file.)
        if self.details[..me.detail()].iter().any(|d| d.name == name) {
            name = format!("{name} {}", ["a", "b", "c", "d"][me.detail()]);
        }
        match before {
            0 => name,
            n => format!("{name} {}", n + 1),
        }
    }

    /// Metres along a layer's tile, and how often each detail repeats in it.
    fn tile(&self, l: &Layer) -> (usize, Vec<usize>) {
        let times = |tile: usize, d: &Detail| ((tile as f64 / d.repeat).round() as usize).max(1);
        let misfit = |tile: usize| {
            (self.details.iter().zip(l.shares))
                .map(|(d, share)| share as f64 * (times(tile, d) as f64 * d.repeat / tile as f64).ln().abs())
                .sum::<f64>()
                // (A small tile is the sharper.)
                + 0.1 * (tile as f64 / TILES[0] as f64).log2()
        };
        let tile = (TILES.into_iter())
            .min_by(|&a, &b| misfit(a).total_cmp(&misfit(b)))
            .unwrap_or(64);
        (tile, self.details.iter().map(|d| times(tile, d)).collect())
    }

    /// A colour of the map's as its own light shows it, for the game's light.
    fn lit(&self, colour: Colour) -> Colour {
        std::array::from_fn(|c| colour[c] * self.light[c] / LIGHT[c].powf(1.0 / 2.2))
    }

    /// The map's own colours ([`tint`]), a texel a metre of the map: the painting
    /// without the light painted into it, as the map's own light shows
    /// it.
    pub fn tint(&self, smf: &Smf, faces: &[[f32; 2]]) -> Vec<Colour> {
        let (w, h) = (smf.w, smf.h);
        let light: Vec<f32> = faces.iter().map(|f| light_on(self.sun, *f)).collect();
        // How bright the ground around a cell is without that light.
        let mut tone: Vec<[f32; 1]> = (unlit(&smf.colour, faces, self.sun).iter())
            .map(|c| [grey(c.map(|v| v as f32))])
            .collect();
        (0..8).for_each(|_| tone = smooth(&tone, w));
        let mut out = smf.whole();
        for (i, c) in out.iter_mut().enumerate() {
            // Between the cells' middles, or the cells would show.
            let place = |i: usize, n: usize| {
                let at = ((i as f32 + 0.5) / 8.0 - 0.5).clamp(0.0, (n - 1) as f32);
                (at as usize, (at as usize + 1).min(n - 1), at.fract())
            };
            let ((x0, x1, fx), (y0, y1, fy)) = (place(i % (w * 8), w), place(i / (w * 8), h));
            let between = |of: &dyn Fn(usize) -> f32| {
                let row = |y: usize| of(y * w + x0) * (1.0 - fx) + of(y * w + x1) * fx;
                row(y0) * (1.0 - fy) + row(y1) * fy
            };
            let gain = cleared(grey(*c), between(&|i| light[i]), between(&|i| tone[i][0]));
            *c = self.lit(c.map(|v| v * gain)).map(|v| v.clamp(0.0, 255.0));
        }
        out
    }

    /// A layer's maps, `side` square.
    fn scan(&self, layer: usize, side: usize) -> Result<Scan> {
        let l = &self.layers[layer];
        let n = side * side;
        let (tile, times) = self.tile(l);
        // The map's own normals, and the details' normal and grain.
        let mut random = Random(layer as u64 + 1);
        let mut woven = weave(tile, &l.patches, |n| random.below(n));
        let mean: Texel = std::array::from_fn(|c| woven.iter().map(|t| t[c]).sum::<f32>() / woven.len() as f32);
        woven.iter_mut().for_each(|t| (0..2).for_each(|c| t[c] -= mean[c]));
        let mut sum = vec![[0.0f32; 4]; n];
        for ((d, &share), &times) in self.details.iter().zip(&l.shares).zip(&times) {
            let Some(p) = d.picture.as_ref().filter(|_| share > 0.01) else {
                continue;
            };
            let p = p.clone().resized(side.div_ceil(times));
            let grey = |t: [f32; 4]| (t[0] + t[1] + t[2]) / 3.0;
            let scale = times as f32 / side as f32;
            for (i, sum) in sum.iter_mut().enumerate() {
                let at = |x: f32, y: f32| {
                    sample(&p.texels, p.w, x * scale, y * scale, |t| {
                        t.map(|v| v as f32 / 127.5 - 1.0)
                    })
                };
                let (x, y) = ((i % side) as f32 + 0.5, (i / side) as f32 + 0.5);
                let t = at(x, y);
                let t = match self.normals {
                    true => [t[0], t[1], t[2], if self.grain && p.alpha { t[3] } else { 0.0 }],
                    // A grey picture: brighter is higher.
                    false => {
                        let rise = |x: f32, y: f32| grey(at(x, y));
                        [
                            rise(x - 1.0, y) - rise(x + 1.0, y),
                            rise(x, y - 1.0) - rise(x, y + 1.0),
                            1.0,
                            grey(t),
                        ]
                    }
                };
                (0..4).for_each(|c| sum[c] += t[c] * share);
            }
        }
        let cover = l.shares.iter().sum::<f32>().min(1.0);
        let byte = |v: f32| v.round().clamp(0.0, 255.0) as u8;
        let mut scan = Scan {
            albedo: Vec::with_capacity(n * 4),
            height: Vec::with_capacity(n * 4),
            normal: Vec::with_capacity(n * 4),
            rough: None,
        };
        let mut colours = Vec::with_capacity(n);
        for (i, sum) in sum.into_iter().enumerate() {
            let (x, y) = ((i % side) as f32 + 0.5, (i / side) as f32 + 0.5);
            let (u, v) = (x / side as f32, y / side as f32);
            let own = sample(&woven, tile, u, v, |t| t.map(|v| v * self.strong));
            // Recoil adds the grain to the texture's sRGB colour.
            let grain = sum[3].clamp(-1.0, 1.0) * 255.0 * self.strong;
            colours.push(self.lit(std::array::from_fn(|c| l.colour[c] + grain)));
            scan.height.extend([byte(128.0 + grain), 0, 0, 255]);
            let unit = |v: [f32; 3]| {
                let long = v.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
                v.map(|v| v / long)
            };
            let bent = unit([sum[0] * self.strong, sum[1] * self.strong, sum[2].max(0.01)]);
            let bent = unit([
                bent[0] * cover + own[0] / BENT,
                bent[1] * cover + own[1] / BENT,
                bent[2] * cover + 1.0 - cover,
            ]);
            // (Their y runs down the picture, a scan's up it.)
            scan.normal
                .extend([bent[0], -bent[1], bent[2]].map(|v| byte(127.5 + 127.5 * v)));
            scan.normal.push(255);
        }
        to_mean(&mut colours);
        scan.albedo
            .extend(colours.iter().flat_map(|c| [byte(c[0]), byte(c[1]), byte(c[2]), 255]));
        Ok(scan)
    }

    /// Bakes the tileset `name`, `side` texels a layer, into `out`, and puts the
    /// cliffs' rock in.
    pub fn bake(&self, name: &str, side: u32, out: &Path) -> Result<()> {
        let layers = (self.layers.iter().enumerate())
            .map(|(i, l)| SpecLayer {
                name: self.name(i),
                source: String::new(),
                tile_size: self.tile(l).0 as f32,
                normal_strength: 1.0,
                height: 0.0,
                roughness: Some(ROUGHNESS),
                specular: Some(0.5),
                triplanar: false,
                directional: false,
                detail: 1.0,
                strata: no_strata(),
                anti_tiling: Some(1.0),
                tint: None,
            })
            .collect();
        let spec = Spec {
            name: name.into(),
            size: side,
            anti_tiling: 1.0,
            cliff_slope: CLIFF_SLOPE,
            blend_depth: 0.6,
            detail_tilt: 0.35,
            warp: (1.0, 40.0),
            // (The map's own colours have both.)
            macro_variation: (0.0, 160.0),
            relief_tint: 0.0,
            // (None has its cliff yet.)
            materials: (self.materials.iter())
                .map(|m| MaterialLayers {
                    name: m.name.clone(),
                    ground: 0,
                    cliff: 0,
                })
                .collect(),
            layers,
        };
        crate::tileset::bake(spec, out, &|i, _| self.scan(i, side as usize)).context("baking the tileset")?;
        let from = ae_sim::build::repo_root().join(ROCK.0);
        let read = |dir: &Path| -> Result<File> {
            let path = dir.join(FILE);
            let bytes = std::fs::read(&path).with_context(|| format!("{}", path.display()))?;
            serde_json::from_slice(&bytes).with_context(|| format!("{}", path.display()))
        };
        let (mut set, game) = (read(out)?, read(&from)?);
        let rock = (game.layers.iter().position(|l| l.name == ROCK.1))
            .with_context(|| format!("{} has no layer {:?}", from.display(), ROCK.1))?;
        // (Its files have every mip: a smaller set takes those of its size.)
        let above = (game.size / side.max(1)).max(1).ilog2();
        ensure!(
            game.size >> above == side,
            "the cliffs' rock is {} texels wide, not {side}",
            game.size
        );
        let (theirs, ours) = (layer_files(rock), layer_files(set.layers.len()));
        for (from_file, to) in [(theirs.0, ours.0), (theirs.1, ours.1)] {
            let mut image = ktx::read(&std::fs::read(from.join(&from_file))?).with_context(|| from_file.clone())?;
            image.levels.drain(..above as usize);
            (image.width, image.height) = (side, side);
            std::fs::write(out.join(to), ktx::write(&image, true)?)?;
        }
        set.layers.push(FileLayer {
            // (The painting has what bands there are.)
            strata: no_strata(),
            ..game.layers[rock].clone()
        });
        set.materials = self.materials.clone();
        std::fs::write(out.join(FILE), serde_json::to_string_pretty(&set)? + "\n")?;
        ae_render::terrain::tileset::load(out).context("the tileset with the cliffs' rock")?;
        Ok(())
    }

    /// The colour a cell shows at its slope, to compare with the map's own.
    pub fn colour(&self, cell: usize, slope: f32) -> [u8; 3] {
        let ground = self.materials[self.cells[cell] as usize].ground as usize;
        let colour = match self.layers.get(ground) {
            Some(l) if slope <= STEEP => l.colour,
            _ => self.cliff,
        };
        colour.map(|c| c as u8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Cells that face every way, half of them steep, half grey and half
    /// brown, under a painted light of this strength from the north-east.
    fn painted(strength: f32) -> (Vec<[u8; 3]>, Vec<[f32; 2]>, Vec<f32>) {
        let (mut colour, mut faces, mut slope) = (Vec::new(), Vec::new(), Vec::new());
        for i in 0..2_000 {
            let (sin, cos) = (i as f32 * 0.37).sin_cos();
            let out: f32 = if i % 2 == 0 { 0.9 } else { 0.4 };
            let face = [out * sin, out * cos];
            let light = 1.0 + strength * (face[0] - face[1]) * 0.5f32.sqrt();
            let rock = if i % 4 < 2 {
                [100.0, 100.0, 100.0]
            } else {
                [120.0, 90.0, 60.0]
            };
            colour.push(rock.map(|v: f32| (v * light).round() as u8));
            faces.push(face);
            slope.push(1.0 - (1.0 - out * out).sqrt());
        }
        (colour, faces, slope)
    }

    #[test]
    fn light_painted_into_the_texture_is_taken_out() {
        let (colour, faces, slope) = painted(0.5);
        let sun = painted_light(&colour, &faces, &slope);
        assert!(
            (sun[0] - 0.354).abs() < 0.02 && (sun[1] + 0.354).abs() < 0.02,
            "{sun:?}"
        );
        let (plain, ..) = painted(0.0);
        for (got, want) in unlit(&colour, &faces, sun).iter().zip(&plain) {
            assert!((0..3).all(|c| got[c].abs_diff(want[c]) <= 5), "{got:?}, not {want:?}");
        }
    }

    #[test]
    fn a_highlight_on_a_side_in_the_shade_is_not_lifted() {
        // Shaded rock is lifted to the tone around it, a highlight stays, and a lit side is dimmed.
        assert_eq!(cleared(40.0, 0.5, 80.0), 2.0);
        assert_eq!(cleared(150.0, 0.5, 80.0), 1.0);
        assert!((cleared(60.0, 0.5, 80.0) - 92.0 / 60.0).abs() < 1e-4);
        assert_eq!(cleared(120.0, 1.25, 80.0), 0.8);
    }

    #[test]
    fn a_contrasty_tile_has_the_paintings_mean_from_afar() {
        let mut texels = [[20.0, 100.0, 0.0], [180.0, 100.0, 0.0]].repeat(8);
        to_mean(&mut texels);
        let mean = |c: usize| texels.iter().map(|t| linear(t[c])).sum::<f32>() / 16.0;
        assert!((mean(0) / linear(100.0) - 1.0).abs() < 0.01, "{}", mean(0));
        assert!((mean(1) / linear(100.0) - 1.0).abs() < 0.01 && mean(2) == 0.0);
    }

    #[test]
    fn a_texture_with_no_light_in_it_stays() {
        let (colour, faces, slope) = painted(0.0);
        let sun = painted_light(&colour, &faces, &slope);
        for (got, want) in unlit(&colour, &faces, sun).iter().zip(&colour) {
            assert!((0..3).all(|c| got[c].abs_diff(want[c]) <= 2), "{got:?}, not {want:?}");
        }
    }
}
