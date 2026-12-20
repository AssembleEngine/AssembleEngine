//! A dead creature's skin, in its vertex colours: what the cuts and the shots
//! did to it, and what the fights before did.
//!
//! - **Fresh stains have a hard edge.** Blood at a cut and in runs under it, or
//!   a beam's black band with a cooked one outside it: the mesh is refined
//!   where a stain's edge runs and cut along it, and each side is painted
//!   apart.
//! - **Old ones fade.** Burnt patches, soot and the black crust run out
//!   softly: with a hard edge they read as camouflage.
//! - A beam also leaves a blistered lip at its cut, and where it only grazed
//!   ([`grazes`]) a burnt trench.

use crate::cut;
use crate::flesh::CHAR;
use crate::mesh::{Mesh, Tri, unit_or};
use crate::paint::{self, SOOT};
use crate::recipe::Recipe;
use crate::refine::{near, refine, smooth};
use crate::rng::{Rng, noise};
use ae_model::Material;
use glam::Vec3;
use std::collections::HashMap;

/// The skin beside a burn, cooked.
const COOKED: Vec3 = Vec3::new(0.3, 0.1, 0.055);
/// An older burn, about its soot.
const SCORCH: Vec3 = Vec3::new(0.19, 0.075, 0.035);
const ASH: Vec3 = Vec3::new(0.16, 0.15, 0.14);
/// How much ash lies on fresh char.
const ASHES: f32 = 0.6;
/// The crust of a body burnt over.
const CRUST: Vec3 = Vec3::new(0.016, 0.014, 0.013);
const DUST: Vec3 = Vec3::new(0.3, 0.25, 0.2);
/// How bright a colour is.
const LUMA: Vec3 = Vec3::new(0.2126, 0.7152, 0.0722);

/// The cell bits the stains' sides are told apart by while they are painted:
/// blood, char, cooked.
const BITS: [u32; 3] = [1 << 30, 1 << 29, 1 << 28];

/// `points` with at most one in each cube of `cell`.
fn thin(points: &[Vec3], cell: f32) -> Vec<Vec3> {
    let mut seen = std::collections::HashSet::new();
    points
        .iter()
        .copied()
        .filter(|p| {
            let k = (*p / cell).floor();
            seen.insert([k.x as i32, k.y as i32, k.z as i32])
        })
        .collect()
}

/// A burnt patch of an older fight: where, how far its burn and its soot reach.
struct Patch {
    at: Vec3,
    burnt: f32,
    sooty: f32,
}

/// Patches over about `share` of the skin, spread out, at most 64.
fn patches(mesh: &Mesh, interior: u32, seed: u64, share: f32, scale: f32) -> Vec<Patch> {
    let mut r = Rng::new(seed, 17);
    let skin: Vec<&Tri> = mesh.tris.iter().filter(|t| t.material != interior).collect();
    let whole: f32 = skin.iter().map(|t| mesh.area(t)).sum();
    let mut out: Vec<Patch> = Vec::new();
    let mut covered = 0.0;
    for k in 0..2000 {
        if covered >= share * whole || out.len() >= 64 {
            break;
        }
        let mut left = r.unit() * whole;
        let Some(t) = skin.iter().find(|t| {
            left -= mesh.area(t);
            left <= 0.0
        }) else {
            continue;
        };
        let [a, b, c] = mesh.corners(t);
        let at = (a + b + c) / 3.0;
        let size = r.range(0.14, 0.36) * scale;
        // Further apart at first, closer as room runs out.
        let room = 0.9 - 0.75 * k as f32 / 2000.0;
        if out
            .iter()
            .any(|p| (p.at - at).length() < room * (p.burnt.max(p.sooty) + size))
        {
            continue;
        }
        // Every third is soot alone.
        let soot_only = out.len() % 3 == 2;
        out.push(Patch {
            at,
            burnt: if soot_only { 0.0 } else { size },
            sooty: if soot_only {
                0.8 * size
            } else {
                r.range(0.6, 0.9) * size
            },
        });
        covered += 2.4 * size * size;
    }
    out
}

/// Per weld, the skin's normal there (zero off the skin).
fn skin_normals(mesh: &Mesh, interior: u32) -> Vec<Vec3> {
    let mut normal = vec![Vec3::ZERO; mesh.welds as usize];
    for t in mesh.tris.iter().filter(|t| t.material != interior) {
        let [a, b, c] = mesh.corners(t);
        let n = (b - a).cross(c - a);
        for &v in &t.v {
            normal[mesh.weld[v as usize] as usize] += n;
        }
    }
    normal.iter().map(|n| unit_or(*n, Vec3::ZERO)).collect()
}

/// Where the blow came from, as `wreck` has it.
fn blow(recipe: &Recipe) -> Vec3 {
    let from = Rng::new(recipe.seed, 7).direction();
    Vec3::new(from.x, from.y.abs().max(0.25), from.z).normalize()
}

/// The lines grazing beams burn into the skin, as points along them: each
/// where a plane crosses the skin that faces the blow, for a stretch.
pub fn grazes(mesh: &Mesh, recipe: &Recipe, interior: u32, scale: f32) -> Vec<Vec3> {
    let mut points = Vec::new();
    if recipe.grazes == 0 {
        return points;
    }
    let (mut lo, mut hi) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
    for t in mesh.tris.iter().filter(|t| t.piece == 0) {
        for p in mesh.corners(t) {
            (lo, hi) = (lo.min(p), hi.max(p));
        }
    }
    let from = blow(recipe);
    let mut rng = Rng::new(recipe.seed, 11);
    for _ in 0..recipe.grazes {
        let normal = rng.direction();
        let normal = unit_or(Vec3::new(normal.x, 0.35 * normal.y, normal.z), Vec3::X);
        let off = Vec3::new(rng.range(-0.3, 0.3), rng.range(-0.2, 0.2), rng.range(-0.3, 0.3));
        let level = normal.dot((lo + hi) / 2.0 + off * (hi - lo));
        let mut segs: Vec<(Vec3, Vec3)> = Vec::new();
        for t in mesh.tris.iter().filter(|t| t.material != interior) {
            let c = mesh.corners(t);
            if unit_or(mesh.facing(t), Vec3::ZERO).dot(from) < 0.15 {
                continue;
            }
            let v = [
                normal.dot(c[0]) - level,
                normal.dot(c[1]) - level,
                normal.dot(c[2]) - level,
            ];
            let mut ends = Vec::new();
            for k in 0..3 {
                let (i, j) = (k, (k + 1) % 3);
                if (v[i] >= 0.0) != (v[j] >= 0.0) {
                    ends.push(c[i] + (c[j] - c[i]) * (v[i] / (v[i] - v[j])));
                }
            }
            if ends.len() == 2 {
                segs.push((ends[0], ends[1]));
            }
        }
        if segs.is_empty() {
            continue;
        }
        let centre = segs[rng.below(segs.len())].0;
        let reach = rng.range(0.3, 0.6) * scale;
        for (a, b) in segs {
            if ((a + b) / 2.0 - centre).length() > reach {
                continue;
            }
            let steps = ((b - a).length() / (0.008 * scale)).ceil().max(1.0) as u32;
            for i in 0..=steps {
                points.push(a + (b - a) * (i as f32 / steps as f32));
            }
        }
    }
    points
}

/// Stains and burns the skin. `cuts`: the points of the cuts; `grazes`: those
/// of the grazing beams' lines; `interior`: the material of the wounds' faces,
/// which take soot alone; `scale`: the footprint.
///
/// A material without a base colour texture gives its base colour to its
/// vertices and is painted over; a textured one can only be darkened
/// ([`crate::paint`]).
pub fn stain(
    mesh: &mut Mesh,
    materials: &mut [Material],
    recipe: &Recipe,
    cuts: &[Vec3],
    grazes: &[Vec3],
    interior: u32,
    scale: f32,
) {
    let cuts = thin(cuts, 0.025 * scale);
    let grazed = !grazes.is_empty();
    let graze = near(grazes, 0.12 * scale);
    // A trench's half width, and how far its burn reaches.
    let trench = 0.03 * scale;
    let lip = recipe.cauterised();
    let shot = recipe.holes > 0;
    let seed = recipe.seed;
    let wave = |k: u64, p: Vec3, per_footprint: f32| noise(seed ^ k, p * (per_footprint / scale));
    // The cuts' points by the cube they are in: a point is asked about
    // only within `reach`.
    let reach = 0.3 * scale;
    let cube = |p: Vec3| {
        let k = (p / reach).floor();
        [k.x as i32, k.y as i32, k.z as i32]
    };
    let mut cubes: HashMap<[i32; 3], Vec<Vec3>> = HashMap::new();
    for c in &cuts {
        cubes.entry(cube(*c)).or_default().push(*c);
    }
    // How far the nearest cut is, and where.
    let nearest_at = |p: Vec3| -> (f32, Vec3) {
        let [x, y, z] = cube(p);
        let mut least = (reach * reach, p);
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(points) = cubes.get(&[x + dx, y + dy, z + dz]) {
                        for c in points {
                            let d = (p - *c).length_squared();
                            if d < least.0 {
                                least = (d, *c);
                            }
                        }
                    }
                }
            }
        }
        (least.0.sqrt(), least.1)
    };
    let nearest = |p: Vec3| nearest_at(p).0;
    // Runs: from some of the cuts' points.
    let mut runs: Vec<(Vec3, f32, f32)> = cuts
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            let mut r = Rng::new(seed ^ 0xD81B, i as u64);
            let many = if shot { 0.12 } else { 0.2 };
            (r.unit() < many * recipe.blood).then(|| (*c, r.range(0.12, 0.5) * scale, r.range(0.02, 0.04) * scale))
        })
        .collect();
    runs.truncate(48);
    let bleeds = recipe.blood > 0.0 && recipe.sear < 0.99;
    let blood_band = 0.055 * scale * recipe.blood;
    let (char_band, cooked_band) = (0.05 * scale * recipe.sear, 0.11 * scale * recipe.sear);
    let patches = patches(mesh, interior, seed, 1.2 * recipe.scorch, scale);
    // How burnt and how sooty by older fights a point is, 0 to 1 each, and
    // the smoke about it: they fade, a hard edge reads as camouflage.
    let burnt = |p: Vec3| -> (f32, f32, f32) {
        let mut most = (0.0f32, 0.0f32, 0.0f32);
        if patches.is_empty() {
            return most;
        }
        let ragged = 0.5 * wave(0xB07, p, 4.0) + 0.2 * wave(0xB08, p, 8.0);
        let eaten = 0.5 * wave(0xB09, p, 4.5) + 0.2 * wave(0xB0A, p, 8.0);
        for q in &patches {
            let d = (p - q.at).length();
            if q.burnt > 0.0 {
                most.0 = most.0.max(smooth(0.0, 0.45, 1.0 + ragged - d / q.burnt));
            }
            most.1 = most.1.max(smooth(0.0, 0.4, 1.0 + eaten - d / q.sooty));
            most.2 = most.2.max(1.0 - d / (1.8 * q.burnt.max(q.sooty)));
        }
        most
    };
    // A black crust over a share of the skin, and the singed fringe about it.
    let crusted = |p: Vec3| -> (f32, f32) {
        if recipe.crust <= 0.0 {
            return (0.0, 0.0);
        }
        let n = 0.5 + 0.5 * (1.3 * wave(0xC57, p, 2.6) + 0.35 * wave(0xC58, p, 7.0));
        let level = 1.15 - 1.3 * recipe.crust;
        (smooth(level, level + 0.16, n), smooth(level - 0.2, level - 0.02, n))
    };
    // The stains at a point: over 0 inside.
    let fields = |p: Vec3| -> [f32; 3] {
        let (d, cut) = nearest_at(p);
        let ragged = 1.0 + 0.6 * wave(0xE1, p, 9.0);
        let blood = if bleeds {
            let edge = 1.0 - d / (blood_band * ragged).max(1e-6);
            let run = runs.iter().fold(-9.0f32, |most, (c, length, width)| {
                let down = c.y - p.y;
                if down < 0.0 || down > *length {
                    return most;
                }
                let aside = Vec3::new(p.x - c.x, 0.0, p.z - c.z).length();
                most.max(1.0 - aside / (width * (1.0 - 0.7 * down / length)))
            });
            let spatter = 4.0 * (wave(0x5A7, p, 5.0) - 0.5 - 0.6 * smooth(0.04 * scale, 0.7 * reach, d));
            if shot { run } else { edge.max(run).max(spatter) }
        } else {
            -9.0
        };
        // Tongues: where the burn ran further onto the skin.
        // By the cut's point, so a tongue runs out from the cut.
        let tongue = wave(0x70E, cut, 11.0).max(0.0);
        let tongue = if lip { 1.0 + 3.0 * tongue * tongue } else { 1.0 };
        let band = |width: f32, tongue: f32| {
            if width > 0.0 && d < 0.9 * reach {
                1.0 - d / (width * ragged * tongue).min(0.8 * reach)
            } else {
                -9.0
            }
        };
        let (mut char, mut cooked) = (band(char_band, 0.5 + 0.5 * tongue), band(cooked_band, tongue));
        if grazed {
            let g = graze(p);
            char = char.max(1.0 - g / (1.3 * trench * (1.0 + 0.2 * wave(0xE1, p, 14.0))));
            if g < 0.1 * scale {
                cooked = cooked.max(1.0 - g / (2.3 * trench * ragged));
            }
        }
        [blood, char, cooked]
    };
    // Finer where an edge of a stain runs; never a wound's own face.
    let fine = if grazed { 0.028 } else { f32::INFINITY };
    for (longest, near) in [(0.08, 0.6), (0.04, 0.25), (f32::INFINITY, 0.0), (f32::INFINITY, 0.0)] {
        let position = mesh.weld_positions();
        let mut skin = vec![false; mesh.welds as usize];
        for t in mesh.tris.iter().filter(|t| t.material != interior) {
            for &v in &t.v {
                skin[mesh.weld[v as usize] as usize] = true;
            }
        }
        let at: Vec<[f32; 3]> = position
            .iter()
            .zip(&skin)
            .map(|(p, skin)| if *skin { fields(*p) } else { [-9.0; 3] })
            .collect();
        let split = |wa: u32, wb: u32, a: Vec3, b: Vec3| {
            if !skin[wa as usize] || !skin[wb as usize] {
                return false;
            }
            // A trench needs the skin fine across it.
            if (b - a).length() > fine * scale && graze((a + b) / 2.0) < 1.9 * trench {
                return true;
            }
            if recipe.crust > 0.0 && (b - a).length() > 0.06 * scale {
                let ((ca, fa), (cb, fb)) = (crusted(a), crusted(b));
                if (ca - cb).abs() + (fa - fb).abs() > 0.5 {
                    return true;
                }
            }
            // And an older burn as fine as its fade.
            if !patches.is_empty() && (b - a).length() > 0.05 * scale && burnt((a + b) / 2.0).2 > 0.2 {
                return true;
            }
            if (b - a).length() <= longest * scale {
                return false;
            }
            let (fa, fb) = (at[wa as usize], at[wb as usize]);
            if (0..3).all(|k| fa[k] < -3.0 && fb[k] < -3.0) {
                return false;
            }
            let fm = fields((a + b) / 2.0);
            (0..3).any(|k| {
                let (lo, hi) = (fa[k].min(fb[k]).min(fm[k]), fa[k].max(fb[k]).max(fm[k]));
                (lo < 0.0 && hi >= 0.0) || fa[k].abs().min(fb[k].abs()).min(fm[k].abs()) < near
            })
        };
        if refine(mesh, split) == 0 {
            break;
        }
    }
    // The relief: a trench where a beam grazed, with a low lip beside it,
    // and a blistered lip at a seared cut's rim.
    if grazed || lip {
        let normal = skin_normals(mesh, interior);
        let from = blow(recipe);
        let mut position = mesh.weld_positions();
        let lip_width = 0.075 * scale * recipe.sear;
        for (p, n) in position.iter_mut().zip(&normal) {
            if *n == Vec3::ZERO {
                continue;
            }
            let at = *p;
            let blister = 0.5 + 0.5 * wave(0xB115, at, 22.0);
            if grazed {
                let g = graze(at);
                if g < trench && n.dot(from) > 0.0 {
                    let x = g / trench;
                    *p -= *n * (0.05 * scale * (1.0 - x * x) * (0.75 + 0.25 * blister));
                } else if g < 2.6 * trench {
                    let x = (g - trench) / (1.6 * trench);
                    *p += *n * (0.011 * scale * 4.0 * x * (1.0 - x) * (0.4 + 0.6 * blister));
                }
            }
            if lip {
                let d = nearest(at);
                if d < lip_width {
                    *p += *n * (0.02 * scale * (1.0 - smooth(0.0, lip_width, d)) * (0.5 + 0.9 * blister));
                }
            }
        }
        mesh.set_weld_positions(&position);
    }
    // Cut along each edge.
    for (k, bit) in BITS.iter().enumerate() {
        let value: Vec<f32> = mesh.weld_positions().iter().map(|p| fields(*p)[k]).collect();
        if !value.iter().any(|v| *v >= 0.0) {
            continue;
        }
        // The wounds' faces too: a point on a rim must be on both sides of it.
        cut::split(mesh, &value, None, *bit, &mut Vec::new());
    }
    let mut of = vec![(u32::MAX, 0u32); mesh.vertices.len()];
    for t in &mut mesh.tris {
        for &v in &t.v {
            of[v as usize] = (t.material, t.cell);
        }
        t.cell &= !(BITS[0] | BITS[1] | BITS[2]);
    }
    let painted: Vec<bool> = materials
        .iter()
        .enumerate()
        .map(|(i, m)| i as u32 != interior && m.base_color_texture.is_none() && m.name != paint::CLASS_COLOUR)
        .collect();
    let blood = Vec3::from(recipe.blood_colour);
    let beamed = lip || grazed;
    let wear = 2.0 * recipe.wear;
    let (mut low, mut high) = (f32::INFINITY, f32::NEG_INFINITY);
    for v in &mesh.vertices {
        (low, high) = (low.min(v.position[1]), high.max(v.position[1]));
    }
    for (i, v) in mesh.vertices.iter_mut().enumerate() {
        let (m, cell) = of[i];
        let Some(material) = materials.get(m as usize) else {
            continue;
        };
        let p = Vec3::from(v.position);
        let grain = 0.5 + 0.5 * wave(0x6A17, p, 14.0);
        let patch = smooth(0.3, 0.7, 0.5 + 0.5 * wave(0x5007, p, 2.5));
        let soot = Vec3::ONE.lerp(SOOT, recipe.char * (0.35 + 0.4 * patch + 0.25 * grain).min(1.0));
        let mut colour = Vec3::new(v.color[0] as f32, v.color[1] as f32, v.color[2] as f32) / 65535.0;
        if m == interior {
            colour *= soot;
        } else {
            let is_painted = painted[m as usize];
            let over = |under: Vec3, c: Vec3, by: f32| under.lerp(if is_painted { c } else { under * c }, by);
            if is_painted {
                let base = material.base_color;
                colour *= Vec3::new(base[0], base[1], base[2]);
                let grey = colour.dot(LUMA);
                colour = colour.lerp(Vec3::splat(grey), recipe.pallor);
            }
            if wear > 0.0 {
                let mottle = 0.6 * wave(0xDEAD, p, 3.0) + 0.4 * wave(0xDEAE, p, 9.0);
                // Dead: greyer, with a sickly cast, darker in blotches.
                let grey = colour.dot(LUMA);
                let dead = Vec3::splat(grey) * Vec3::new(0.92, 0.96, 0.84);
                let mut worn = colour.lerp(dead, (0.33 * wear).min(0.8));
                worn *= 1.0 - wear * (0.06 + 0.22 * mottle.max(0.0));
                // Livid where the blood settled.
                let livid = (0.55 * wear).min(0.95) * smooth(0.1, 0.6, -mottle);
                worn = worn.lerp(worn * Vec3::new(0.55, 0.42, 0.6), livid);
                // Dirt: low on the body, and in patches.
                let down = 1.0 - ((p.y - low) / (high - low).max(1e-6)).clamp(0.0, 1.0);
                let dirt = wear * (0.55 * down * down * down + 0.3 * smooth(0.25, 0.8, wave(0xD127, p, 5.0)));
                let caked = 0.45 + 0.3 * (wear - 1.0).clamp(0.0, 1.0);
                let dust = DUST * (0.7 + 0.3 * grain);
                if is_painted {
                    worn = worn.lerp(dust, dirt.min(caked));
                } else {
                    // A textured skin can only darken.
                    worn = worn.lerp(worn * dust * 2.0, dirt.min(caked)).min(colour);
                }
                colour = worn;
            }
            colour *= soot;
            if !patches.is_empty() {
                let (singed, sooty, smoke) = burnt(p);
                let smoke = 0.7 * smooth(0.0, 0.7, smoke) * (0.6 + 0.4 * patch);
                colour = colour.lerp(colour * 0.3, smoke);
                colour = over(colour, SCORCH * (0.6 + 0.8 * grain), 0.9 * singed);
                // Soot, with ash on it that shows on dark skin too.
                let ash = smooth(0.6, 0.9, 0.5 + 0.5 * wave(0xA6, p, 6.0));
                let c = SOOT * (0.4 + 0.4 * grain) + ASH * (0.3 * ash * ash);
                colour = over(colour, c, 0.96 * sooty);
            }
            if recipe.crust > 0.0 {
                let (crust, fringe) = crusted(p);
                colour = over(colour, SCORCH * (0.6 + 0.8 * grain), 0.85 * fringe);
                colour = over(colour, CRUST * (0.5 + grain), 0.97 * crust);
            }
            if shot {
                // Wet, or burnt, about a shot: dark at the lip, fading out.
                let d = nearest(p) / (scale * (0.11 + 0.05 * wave(0x3A10, p, 8.0)));
                let halo = 1.0 - smooth(0.1, 1.0, d);
                let c = (blood * 0.16).lerp(CHAR, recipe.sear);
                colour = over(colour, c, 0.93 * halo);
            }
            if cell & BITS[2] != 0 {
                // Cooked: browner and darker.
                colour *= Vec3::new(0.5, 0.36, 0.27);
                if beamed && is_painted {
                    // A colour of its own, which shows on dark skin too.
                    colour = colour.lerp(COOKED, 0.6);
                }
            }
            if cell & BITS[1] != 0 {
                let mut c = CHAR * (1.0 + 1.2 * grain);
                if beamed {
                    // Ash on the char.
                    let ash = smooth(0.6 - 0.25 * ASHES, 0.95, 0.5 + 0.5 * wave(0xA5, p, 30.0));
                    c = c.lerp(ASH, ASHES * ash);
                }
                colour = match (is_painted, shot) {
                    // No paler than the crust about it.
                    (true, true) => colour.min(c),
                    (true, false) => c,
                    (false, _) => colour * c,
                };
            }
            if cell & BITS[0] != 0 {
                // Darker where it has dried.
                let wet = if shot { 0.45 } else { 1.0 };
                let c = blood.lerp(blood * 0.5, patch) * wet;
                colour = if is_painted { c } else { colour * c };
            }
        }
        for k in 0..3 {
            v.color[k] = (colour[k].clamp(0.0, 1.0) * 65535.0).round() as u16;
        }
    }
    for (m, painted) in materials.iter_mut().zip(painted) {
        if painted {
            m.base_color[..3].fill(1.0);
        }
    }
}
