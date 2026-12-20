//! A machine's parts mangled, each its own way: torn off whole, torn through,
//! twisted and kinked, dented, gouged down to bare metal, bitten into or burst.
//!
//! - A machine is made of boxes of a few triangles, which have nothing to
//!   bend: a part is refined first, where it will give way, and the budget
//!   takes the triangles back ([`crate::simplify`]).
//! - A torn shell is sheet metal: its edges curl ([`curl`]), and once
//!   simplified it gets an inner side, dark, and an edge of bare metal as
//!   thick as the sheet ([`line`]). Struts and cables hang out of it.

use crate::cut::{self, Seg};
use crate::deform::Before;
use crate::flesh::vertex;
use crate::mesh::{KEEP, Mesh, Tri, unit_or};
use crate::parts::Fate;
use crate::recipe::{Recipe, Way};
use crate::refine::{near, off_segment, refine, smooth};
use crate::rng::{Rng, noise, noise3};
use crate::shot::{Kind, OUTSIDE, Outline};
use glam::{Quat, Vec3};
use std::collections::{HashMap, HashSet};

/// Bare metal, at a torn edge and in a ditch.
const RAW: Vec3 = Vec3::new(0.36, 0.34, 0.31);
/// The inner side of a sheet.
const INSIDE: Vec3 = Vec3::new(0.035, 0.032, 0.03);

/// Tears the shell of `only` apart at a plane: the line jags, as sheet metal
/// tears. `rims` collects the welds along it.
#[allow(clippy::too_many_arguments)]
pub fn rip(
    mesh: &mut Mesh,
    only: &[bool],
    normal: Vec3,
    offset: f32,
    size: f32,
    bit: u32,
    recipe: &Recipe,
    scale: f32,
    interior: u32,
    seed: u64,
    marks: &mut Vec<Vec3>,
    rims: &mut HashSet<u32>,
) {
    let mut inside = vec![false; mesh.welds as usize];
    for (t, _) in mesh.tris.iter().zip(only).filter(|(_, o)| **o) {
        for &v in &t.v {
            inside[mesh.weld[v as usize] as usize] = true;
        }
    }
    let (band, fine) = (0.28 * size, size / 9.0);
    for _ in 0..7 {
        let n = refine(mesh, |a, b, pa, pb| {
            let (da, db) = (normal.dot(pa) - offset, normal.dot(pb) - offset);
            inside[a as usize]
                && inside[b as usize]
                && (pb - pa).length() > fine
                && (da.abs().min(db.abs()) < band || da * db < 0.0)
        });
        // The new points lie between two of the shell's.
        inside.resize(mesh.welds as usize, true);
        if n == 0 {
            break;
        }
    }
    let only: Vec<bool> = mesh
        .tris
        .iter()
        .map(|t| t.v.iter().all(|&v| inside[mesh.weld[v as usize] as usize]))
        .collect();
    let value: Vec<f32> = mesh
        .weld_positions()
        .iter()
        .map(|p| {
            let wander = 0.16 * size * noise(seed, *p * (3.0 / size));
            // Teeth: long and narrow, as a tear runs.
            let teeth = noise(seed ^ 1, *p * (11.0 / size));
            normal.dot(*p) - offset + wander + 0.13 * size * teeth * teeth.abs().max(0.3)
        })
        .collect();
    let segs = cut::split(mesh, &value, Some(&only), bit, marks);
    for side in &segs {
        rims.extend(side.iter().flat_map(|s| [s.from, s.to]));
        if recipe.cables {
            cables(mesh, side, interior, seed, scale);
        }
    }
}

/// What hangs out of a tear: a strut and cables, bent, one lot for each loop
/// of `segs` that is wide enough, and a few loops go without.
fn cables(mesh: &mut Mesh, segs: &[Seg], material: u32, seed: u64, scale: f32) {
    let at = mesh.weld_positions();
    let (rings, _) = cut::rings(segs);
    for ring in rings {
        let points: Vec<Vec3> = ring.iter().map(|&i| at[segs[i].from as usize]).collect();
        let count = points.len();
        if count < 6 || spread(&points) < 0.07 * scale {
            continue;
        }
        let middle = points.iter().fold(Vec3::ZERO, |s, p| s + *p) / count as f32;
        let newell = (0..count).fold(Vec3::ZERO, |n, i| {
            n + (points[i] - middle).cross(points[(i + 1) % count] - middle)
        });
        let n = newell.normalize_or_zero();
        let radius = points.iter().map(|p| (*p - middle).length()).sum::<f32>() / count as f32;
        let narrow = points.iter().fold(f32::INFINITY, |r, p| r.min((*p - middle).length()));
        let mut r = Rng::new(seed ^ 0x6075, segs[ring[0]].from as u64);
        if n == Vec3::ZERO || r.unit() < 0.15 {
            continue;
        }
        let like = segs[ring[0]].like;
        for k in 0..3 + r.below(2) {
            let strut = k == 0;
            let aside = r.direction() * (0.55 * narrow);
            let mut p = middle + aside - n * (0.7 * radius);
            let thick = if strut { 0.17 } else { r.range(0.06, 0.1) } * radius;
            // No thinner than shows.
            let thick = thick.max(if strut { 0.018 } else { 0.009 } * scale);
            let mut way = unit_or(n + r.direction() * 0.25, n);
            let colour = if strut {
                Vec3::new(0.16, 0.14, 0.12)
            } else {
                [
                    Vec3::new(0.3, 0.1, 0.03),
                    Vec3::new(0.02, 0.02, 0.022),
                    Vec3::new(0.22, 0.03, 0.02),
                    Vec3::new(0.2, 0.19, 0.18),
                ][r.below(4)]
            };
            let steps = if strut { 2 } else { 3 };
            let length = radius.max(0.06 * scale) * if strut { r.range(1.2, 1.8) } else { r.range(1.6, 2.6) };
            let base = mesh.vertices.len() as u32;
            let across = unit_or(way.cross(Vec3::new(0.3, 0.5, 0.8)), Vec3::X);
            for s in 0..=steps {
                let side = unit_or(across - way * across.dot(way), Vec3::X);
                for q in 0..3 {
                    let up = way.cross(side);
                    let out = [side, side * -0.5 + up * 0.866, side * -0.5 - up * 0.866][q];
                    mesh.vertices.push(vertex(p + out * thick, out, way, colour));
                    let weld = mesh.new_weld();
                    mesh.weld.push(weld);
                }
                p += way * (length / steps as f32);
                // A cable droops and kinks; a strut is bent once.
                let bent = if strut { if s == 1 { 0.7 } else { 0.1 } } else { 0.55 };
                way = unit_or(
                    way + r.direction() * bent + Vec3::NEG_Y * if strut { 0.0 } else { 0.25 },
                    way,
                );
            }
            let cell = like.cell | KEEP;
            let mut push = |v: [u32; 3]| {
                mesh.tris.push(Tri {
                    v,
                    material,
                    cell,
                    ..like
                })
            };
            for s in 0..steps as u32 {
                for q in 0..3 {
                    let j = (q + 1) % 3;
                    let (a, b) = (base + 3 * s + q, base + 3 * s + j);
                    push([a, b, b + 3]);
                    push([a, b + 3, a + 3]);
                }
            }
            let last = base + 3 * steps as u32;
            push([last, last + 1, last + 2]);
        }
    }
}

/// The mean distance of `points` from their middle.
fn spread(points: &[Vec3]) -> f32 {
    let n = points.len().max(1) as f32;
    let middle = points.iter().fold(Vec3::ZERO, |s, p| s + *p) / n;
    points.iter().map(|p| (*p - middle).length()).sum::<f32>() / n
}

/// A part as a thing with a length.
struct Shape {
    middle: Vec3,
    along: Vec3,
    /// Across, the wider way first.
    wide: Vec3,
    thin: Vec3,
    /// Half its size each way.
    half: Vec3,
}

fn shape(points: &[Vec3]) -> Shape {
    let n = points.len().max(1) as f32;
    let middle = points.iter().fold(Vec3::ZERO, |s, p| s + *p) / n;
    let spread = |away: &[Vec3]| {
        let mut v = Vec3::new(0.577, 0.6, 0.55);
        for _ in 0..24 {
            let mut to = Vec3::ZERO;
            for p in points {
                let mut q = *p - middle;
                for a in away {
                    q -= *a * q.dot(*a);
                }
                to += q * q.dot(v);
            }
            v = unit_or(to, v);
        }
        for a in away {
            v -= *a * v.dot(*a);
        }
        unit_or(v, Vec3::X)
    };
    let along = spread(&[]);
    let wide = spread(&[along]);
    let wide = unit_or(wide - along * wide.dot(along), along.any_orthonormal_vector());
    let thin = along.cross(wide);
    let mut half = Vec3::ZERO;
    let (mut lo, mut hi) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
    for p in points {
        let q = Vec3::new(
            (*p - middle).dot(along),
            (*p - middle).dot(wide),
            (*p - middle).dot(thin),
        );
        (lo, hi) = (lo.min(q), hi.max(q));
    }
    let centre = (lo + hi) / 2.0;
    half += (hi - lo) / 2.0;
    Shape {
        middle: middle + along * centre.x + wide * centre.y + thin * centre.z,
        along,
        wide,
        thin,
        half,
    }
}

/// What happens to one part.
#[derive(Default, Clone, Copy)]
struct Fortune {
    sever: bool,
    tear: bool,
    bite: bool,
    twist: bool,
    bend: bool,
    dents: usize,
    ditch: bool,
}

/// The welds of part `p`, its cables' left out.
fn welds_of(mesh: &Mesh, p: u32) -> Vec<bool> {
    let mut ours = vec![false; mesh.welds as usize];
    for t in mesh.tris.iter().filter(|t| t.part == p && t.cell & KEEP == 0) {
        for &v in &t.v {
            ours[mesh.weld[v as usize] as usize] = true;
        }
    }
    ours
}

/// Where the welds `ours` marks are.
fn points_of(mesh: &Mesh, ours: &[bool]) -> Vec<Vec3> {
    let at = mesh.weld_positions();
    at.iter().zip(ours).filter(|(_, o)| **o).map(|(p, _)| *p).collect()
}

/// How many times as long as wide a part must be to be severed, torn through
/// or twisted: a stubby one shows nothing of it.
const SLENDER: f32 = 1.25;

/// Deals the recipe's ways out to the parts, the largest first, so a wreck has
/// some of each and its largest pieces differ: whole but torn off, dented and
/// torn through in the first hand, the others in the second, and so on.
pub(crate) fn deal(mesh: &Mesh, fates: &[Fate], areas: &[f32], recipe: &Recipe) -> Vec<Option<Way>> {
    let whole: f32 = areas.iter().sum();
    let mut dealt = vec![None; fates.len()];
    let mut order: Vec<usize> = (0..fates.len()).filter(|&p| areas[p] >= 0.004 * whole).collect();
    order.sort_by(|&a, &b| areas[b].total_cmp(&areas[a]).then(a.cmp(&b)));
    let mut r = Rng::new(recipe.seed, 0xFA7E);
    // The pieces and what stayed have a deck each.
    let mut decks: [Vec<Way>; 2] = [Vec::new(), Vec::new()];
    for p in order {
        let loose = fates[p] == Fate::Shredded;
        if r.unit() < 1.0 - recipe.mangle {
            continue;
        }
        let points = points_of(mesh, &welds_of(mesh, p as u32));
        if points.len() < 4 {
            continue;
        }
        let s = shape(&points);
        let long = s.half.x > SLENDER * s.half.y;
        let fits = |w: &Way| long || !matches!(w, Way::Sever | Way::Tear | Way::Twist);
        let deck = &mut decks[loose as usize];
        if !deck.iter().any(fits) {
            for hand in [&Way::ALL[..3], &Way::ALL[3..]] {
                let mut hand: Vec<Way> = hand
                    .iter()
                    .copied()
                    .filter(|w| recipe.ways.contains(w) && (loose || *w != Way::Sever))
                    .collect();
                r.shuffle(&mut hand);
                deck.extend(hand);
            }
        }
        if deck.is_empty() {
            continue;
        }
        dealt[p] = Some(deck.remove(deck.iter().position(fits).unwrap_or(0)));
    }
    dealt
}

/// Tears part `p` off at the end nearest `middle` (a stump), or through: a
/// ragged gap, and the half beyond it knocked askew. Cables hang out of the
/// shells' new ends.
#[allow(clippy::too_many_arguments)]
fn rend(
    mesh: &mut Mesh,
    p: u32,
    f: Fortune,
    middle: Vec3,
    recipe: &Recipe,
    interior: u32,
    scale: f32,
    rims: &mut HashSet<u32>,
) {
    let mut r = Rng::new(recipe.seed ^ 0x7EA2, p as u64);
    let ours = welds_of(mesh, p);
    let points = points_of(mesh, &ours);
    if points.len() < 4 {
        return;
    }
    let s = shape(&points);
    let length = 2.0 * s.half.x;
    // From here on `along` leads away from the body.
    let along = if (s.middle - middle).dot(s.along) < 0.0 {
        -s.along
    } else {
        s.along
    };
    let seed = recipe.seed ^ ((p as u64) << 12);
    // Where the tear is, along the part, and half as wide as the gap.
    let (at, half) = if f.sever {
        (-s.half.x, r.range(0.14, 0.24) * length)
    } else {
        (r.range(-0.2, 0.2) * s.half.x, r.range(0.05, 0.08) * length)
    };
    let teeth = 0.22 * s.half.y.min(0.5 * length);
    // Below 0: torn out.
    let field = |q: Vec3| {
        let x = (q - s.middle).dot(along) - at;
        let wander = noise(seed, q * (1.6 / s.half.y));
        let tooth = noise(seed ^ 1, q * (4.5 / s.half.y));
        // The gap's two sides jag apart.
        let side = if x < 0.0 { -1.0 } else { 1.0 };
        x.abs() - half + teeth * (wander + side * tooth)
    };
    let band = half + 3.0 * teeth;
    let fine = (0.35 * s.half.y).max(0.03 * scale);
    for _ in 0..7 {
        let ours = welds_of(mesh, p);
        let n = refine(mesh, |a, b, pa, pb| {
            let (xa, xb) = ((pa - s.middle).dot(along) - at, (pb - s.middle).dot(along) - at);
            ours[a as usize]
                && ours[b as usize]
                && (pb - pa).length() > fine
                && (xa.abs().min(xb.abs()) < band || xa * xb < 0.0)
        });
        if n == 0 {
            break;
        }
    }
    let value: Vec<f32> = mesh.weld_positions().iter().map(|q| field(*q)).collect();
    let only: Vec<bool> = mesh.tris.iter().map(|t| t.part == p && t.cell & KEEP == 0).collect();
    let mut segs = cut::split(mesh, &value, Some(&only), OUTSIDE, &mut Vec::new());
    let segs = std::mem::take(&mut segs[1]);
    let tris = std::mem::take(&mut mesh.tris);
    mesh.tris = tris
        .into_iter()
        .filter(|t| {
            let [a, b, c] = mesh.corners(t);
            // A cable from an earlier tear goes with what it hung from.
            t.part != p
                || if t.cell & KEEP != 0 {
                    field((a + b + c) / 3.0) >= 0.0
                } else {
                    t.cell & OUTSIDE != 0
                }
        })
        .map(|t| Tri {
            cell: t.cell & !OUTSIDE,
            ..t
        })
        .collect();
    rims.extend(segs.iter().flat_map(|s| [s.from, s.to]));
    if f.tear {
        let before = Before::of(mesh);
        let mut ours = vec![false; mesh.welds as usize];
        for t in mesh.tris.iter().filter(|t| t.part == p) {
            for &v in &t.v {
                ours[mesh.weld[v as usize] as usize] = true;
            }
        }
        let hinge = s.middle + along * at - s.wide * (0.8 * s.half.y);
        let turn = Quat::from_axis_angle(
            unit_or(s.thin + along * r.range(-0.6, 0.6), s.thin),
            r.range(20.0f32, 50.0).to_radians() * if r.unit() < 0.5 { -1.0 } else { 1.0 },
        );
        let aside = s.thin * (r.range(-0.5, 0.5) * s.half.z);
        let mut to = mesh.weld_positions();
        for (q, _) in to.iter_mut().zip(&ours).filter(|(_, o)| **o) {
            if (*q - s.middle).dot(along) > at {
                *q = hinge + turn * (*q - hinge) + aside;
            }
        }
        mesh.set_weld_positions(&to);
        before.turn(mesh);
    }
    if recipe.cables {
        cables(mesh, &segs, interior, seed, scale);
    }
}

/// The skin's normal at each weld (zero off `part`).
fn normals(mesh: &Mesh, part: Option<u32>) -> Vec<Vec3> {
    let mut normal = vec![Vec3::ZERO; mesh.welds as usize];
    for t in mesh.tris.iter().filter(|t| part.is_none_or(|p| t.part == p)) {
        let n = mesh.facing(t);
        for &v in &t.v {
            normal[mesh.weld[v as usize] as usize] += n;
        }
    }
    normal.iter().map(|n| unit_or(*n, Vec3::ZERO)).collect()
}

/// Mangles the parts. `rims`: the welds of the tears so far.
pub fn mangle(
    mesh: &mut Mesh,
    fates: &[Fate],
    recipe: &Recipe,
    interior: u32,
    scale: f32,
    rims: &mut HashSet<u32>,
    marks: &mut Vec<Vec3>,
) {
    let parts = fates.len() as u32;
    let mut areas = vec![0.0f32; parts as usize];
    for t in &mesh.tris {
        areas[t.part as usize] += mesh.area(t);
    }
    let whole: f32 = areas.iter().sum();
    let fortunes: Vec<Fortune> = deal(mesh, fates, &areas, recipe)
        .into_iter()
        .enumerate()
        .map(|(p, way)| {
            let mut r = Rng::new(recipe.seed ^ 0xFA7E, p as u64);
            let mut f = Fortune::default();
            match way {
                None => {}
                Some(Way::Sever) => f.sever = true,
                Some(Way::Tear) => f.tear = true,
                Some(Way::Dent) => f.dents = 3 + r.below(3),
                Some(Way::Ditch) => f.ditch = true,
                Some(Way::Bite) => f.bite = true,
                Some(Way::Twist) => {
                    f.twist = true;
                    f.bend = fates[p] == Fate::Shredded && r.unit() < 0.75;
                }
            }
            f
        })
        .collect();
    let big = |p: usize| areas[p] > 0.012 * whole;

    // 1. What is torn off or through, whole parts at a time.
    let everything = mesh.weld_positions();
    let middle = everything.iter().fold(Vec3::ZERO, |s, p| s + *p) / everything.len().max(1) as f32;
    for p in 0..parts {
        let f = fortunes[p as usize];
        if f.sever || f.tear {
            rend(mesh, p, f, middle, recipe, interior, scale, rims);
        }
    }

    // 2. What is torn out: a bite at an end or a corner, a burst hole.
    for p in 0..parts {
        if !fortunes[p as usize].bite {
            continue;
        }
        let mut r = Rng::new(recipe.seed ^ 0xB17E, p as u64);
        let bite = r.unit() < 0.55 || !big(p as usize);
        // The part's largest shell.
        let shells = mesh.shells();
        let mut sizes: HashMap<u32, f32> = HashMap::new();
        for (t, s) in mesh.tris.iter().zip(&shells) {
            if t.part == p && t.material != interior {
                *sizes.entry(*s).or_default() += mesh.area(t);
            }
        }
        let Some((&shell, _)) = sizes.iter().max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(a.0))) else {
            continue;
        };
        let mut inside = vec![false; mesh.welds as usize];
        let mut points = Vec::new();
        for t in mesh
            .tris
            .iter()
            .zip(&shells)
            .filter(|(_, s)| **s == shell)
            .map(|(t, _)| t)
        {
            for &v in &t.v {
                let w = mesh.weld[v as usize] as usize;
                if !std::mem::replace(&mut inside[w], true) {
                    points.push(mesh.position(v));
                }
            }
        }
        let s = shape(&points);
        let (at, radius, hole) = if bite {
            let end = if r.unit() < 0.5 { 1.0 } else { -1.0 };
            let side = if r.unit() < 0.5 { 1.0 } else { -1.0 };
            let at = s.middle + s.along * (end * s.half.x * r.range(0.45, 1.0)) + s.wide * (side * s.half.y);
            (at, r.range(0.75, 1.1) * s.half.y.max(0.35 * s.half.x), None)
        } else {
            let ours: Vec<Tri> = mesh
                .tris
                .iter()
                .zip(&shells)
                .filter(|(_, s)| **s == shell)
                .map(|(t, _)| *t)
                .collect();
            let all: f32 = ours.iter().map(|t| mesh.area(t)).sum();
            let mut left = r.unit() * all;
            let t = ours
                .iter()
                .find(|t| {
                    left -= mesh.area(t);
                    left <= 0.0
                })
                .unwrap_or(&ours[0]);
            let [a, b, c] = mesh.corners(t);
            let out = unit_or(mesh.facing(t), Vec3::Y);
            let at = (a + b + c) / 3.0;
            let radius = (0.6 * s.half.y).min(0.16 * scale);
            let seed = recipe.seed ^ ((p as u64) << 8);
            (at, radius, Some(Outline::new(at, out, radius, 1.6, Kind::Burst, seed)))
        };
        for _ in 0..7 {
            let n = refine(mesh, |a, b, pa, pb| {
                inside[a as usize]
                    && inside[b as usize]
                    && (pb - pa).length() > 0.3 * radius
                    && off_segment(at, pa, pb) < 1.9 * radius
            });
            inside.resize(mesh.welds as usize, true);
            if n == 0 {
                break;
            }
        }
        let only: Vec<bool> = mesh
            .tris
            .iter()
            .map(|t| t.v.iter().all(|&v| inside[mesh.weld[v as usize] as usize]))
            .collect();
        let seed = recipe.seed ^ ((p as u64) << 16);
        let value: Vec<f32> = mesh
            .weld_positions()
            .iter()
            .map(|q| match &hole {
                Some(hole) => hole.measure(*q).0,
                None => {
                    let jag = 0.45 * noise(seed, *q * (2.0 / radius)) + 0.4 * noise(seed ^ 1, *q * (5.0 / radius));
                    (*q - at).length() - radius * (1.0 + jag)
                }
            })
            .collect();
        let segs = cut::split(mesh, &value, Some(&only), OUTSIDE, marks);
        // `split` leaves what it was not given as it was: mark by value.
        mesh.tris.retain(|t| {
            t.part != p
                || t.cell & OUTSIDE != 0
                || !t.v.iter().all(|&v| {
                    let w = mesh.weld[v as usize] as usize;
                    w >= inside.len() || inside[w]
                })
        });
        for t in &mut mesh.tris {
            t.cell &= !OUTSIDE;
        }
        rims.extend(segs[1].iter().flat_map(|s| [s.from, s.to]));
    }

    // 3. The tears' edges curl.
    if !rims.is_empty() {
        curl(mesh, rims, recipe, scale);
    }

    // 4. Each part bent out of shape.
    for p in 0..parts {
        let f = fortunes[p as usize];
        if f.twist || f.dents > 0 || f.ditch {
            bend(mesh, p, f, recipe, interior, scale);
        }
    }
    let at = mesh.weld_positions();
    let mut rim: Vec<u32> = rims.iter().copied().collect();
    rim.sort_unstable();
    marks.clear();
    marks.extend(rim.iter().map(|w| at[*w as usize]));
}

/// Bends the sheet in flaps, in and out, along the tears.
fn curl(mesh: &mut Mesh, rims: &HashSet<u32>, recipe: &Recipe, scale: f32) {
    let reach = 0.085 * scale;
    let points = |mesh: &Mesh| -> Vec<Vec3> {
        let at = mesh.weld_positions();
        let mut rim: Vec<u32> = rims.iter().copied().collect();
        rim.sort_unstable();
        rim.iter().map(|w| at[*w as usize]).collect()
    };
    for _ in 0..4 {
        let rim = points(mesh);
        let d = near(&rim, reach);
        if refine(mesh, |_, _, a, b| {
            (b - a).length() > 0.06 * scale && d((a + b) / 2.0) < 0.95 * reach
        }) == 0
        {
            break;
        }
    }
    let rim = points(mesh);
    let d = near(&rim, reach);
    let normal = normals(mesh, None);
    let before = Before::of(mesh);
    let mut at = mesh.weld_positions();
    for (p, n) in at.iter_mut().zip(&normal) {
        let x = 1.0 - d(*p) / reach;
        if x > 0.0 {
            let flap = noise(recipe.seed ^ 0xF1A9, *p * (7.0 / scale)) + 0.15;
            let jitter = noise3(recipe.seed ^ 0xF1AA, *p * (9.0 / scale)) * (0.012 * scale * x);
            *p += *n * (x * x * flap * 0.15 * scale) + jitter;
        }
    }
    mesh.set_weld_positions(&at);
    before.turn(mesh);
}

/// Gives the torn shells an inner side and an edge of bare metal where they
/// tore. `rims`: the welds of the tears. After the simplifying: an inner side
/// has as many triangles as the outer.
pub fn line(mesh: &mut Mesh, rims: &HashSet<u32>, interior: u32, scale: f32, seed: u64) -> HashSet<u32> {
    let thick = SHEET * scale;
    let shells = mesh.shells();
    let mut torn: HashSet<u32> = HashSet::new();
    for (t, s) in mesh.tris.iter().zip(&shells) {
        if t.v.iter().any(|&v| rims.contains(&mesh.weld[v as usize])) {
            torn.insert(*s);
        }
    }
    let normal = normals(mesh, None);
    let at = mesh.weld_positions();
    let ours: Vec<Tri> = mesh
        .tris
        .iter()
        .zip(&shells)
        .filter(|(t, s)| torn.contains(s) && t.cell & KEEP == 0)
        .map(|(t, _)| *t)
        .collect();
    let mut edges: HashSet<(u32, u32)> = HashSet::new();
    for t in &ours {
        let w = t.v.map(|v| mesh.weld[v as usize]);
        for k in 0..3 {
            edges.insert((w[k], w[(k + 1) % 3]));
        }
    }
    // Per weld: the inner vertex.
    let mut inner: HashMap<u32, u32> = HashMap::new();
    for t in &ours {
        let w = t.v.map(|v| mesh.weld[v as usize]);
        let v = w.map(|w| {
            *inner.entry(w).or_insert_with(|| {
                let (p, n) = (at[w as usize], normal[w as usize]);
                let shade = 0.7 + 0.6 * noise(seed ^ 0x11, p * (6.0 / scale)).abs();
                mesh.vertices
                    .push(vertex(p - n * thick, -n, n.any_orthonormal_vector(), INSIDE * shade));
                let weld = mesh.new_weld();
                mesh.weld.push(weld);
                mesh.vertices.len() as u32 - 1
            })
        });
        mesh.tris.push(Tri {
            v: [v[0], v[2], v[1]],
            material: interior,
            ..*t
        });
    }
    let inner_weld: HashMap<u32, (u32, Vec3)> = inner
        .iter()
        .map(|(w, v)| (*w, (mesh.weld[*v as usize], mesh.position(*v))))
        .collect();
    // The edge between the two sides: its vertices shared along it, or no
    // simplifier could collapse it.
    let mut rim: HashMap<u32, u32> = HashMap::new();
    let first = mesh.tris.len();
    for t in &ours {
        let w = t.v.map(|v| mesh.weld[v as usize]);
        for k in 0..3 {
            let (a, b) = (w[k], w[(k + 1) % 3]);
            if edges.contains(&(b, a)) {
                continue;
            }
            // Bare where it tore; the model's own openings stay dark.
            let tore = rims.contains(&a) || rims.contains(&b);
            let mut on = |weld: u32, p: Vec3| {
                *rim.entry(weld).or_insert_with(|| {
                    let bright = 0.8 + 0.4 * noise(seed ^ 0x12, p * (5.0 / scale));
                    mesh.vertices
                        .push(vertex(p, Vec3::ZERO, Vec3::X, if tore { RAW * bright } else { INSIDE }));
                    mesh.weld.push(weld);
                    mesh.vertices.len() as u32 - 1
                })
            };
            let (ia, ib) = (inner_weld[&a], inner_weld[&b]);
            let v = [
                on(b, at[b as usize]),
                on(a, at[a as usize]),
                on(ia.0, ia.1),
                on(ib.0, ib.1),
            ];
            for v in [[v[0], v[1], v[2]], [v[0], v[2], v[3]]] {
                mesh.tris.push(Tri {
                    v,
                    material: interior,
                    ..*t
                });
            }
        }
    }
    let mut facing: HashMap<u32, Vec3> = HashMap::new();
    for t in &mesh.tris[first..] {
        for &v in &t.v {
            *facing.entry(v).or_default() += mesh.facing(t);
        }
    }
    for (v, n) in facing {
        mesh.vertices[v as usize].normal = unit_or(n, Vec3::Y).to_array();
    }
    rim.into_values().collect()
}

/// How thick a sheet is, in footprints.
const SHEET: f32 = 0.014;

/// Simplifying joins some of a sheet's edge to its inner side, or makes a wide
/// face of it: such a triangle is the side's, and dark all over. `edge`: the
/// vertices [`line`] returned.
pub fn darken(mesh: &mut Mesh, edge: &HashSet<u32>, interior: u32, scale: f32) {
    for i in 0..mesh.tris.len() {
        let t = mesh.tris[i];
        let on = t.v.map(|v| edge.contains(&v));
        if t.material != interior || t.cell & KEEP != 0 || on == [false; 3] {
            continue;
        }
        let [a, b, c] = mesh.corners(&t);
        let longest = (b - a).length().max((c - b).length()).max((a - c).length());
        if on == [true; 3] && 2.0 * mesh.area(&t) <= 3.5 * SHEET * scale * longest {
            continue;
        }
        let n = unit_or(mesh.facing(&t), Vec3::Y);
        for k in (0..3).filter(|&k| on[k]) {
            let v = t.v[k] as usize;
            mesh.vertices
                .push(vertex(mesh.position(t.v[k]), n, n.any_orthonormal_vector(), INSIDE));
            mesh.weld.push(mesh.weld[v]);
            mesh.tris[i].v[k] = mesh.vertices.len() as u32 - 1;
        }
    }
}

/// Twists, kinks, dents and gouges part `p`.
fn bend(mesh: &mut Mesh, p: u32, f: Fortune, recipe: &Recipe, interior: u32, scale: f32) {
    let mut r = Rng::new(recipe.seed ^ 0xBE4D, p as u64);
    let welds = |mesh: &Mesh| {
        // This part's, and not another's too.
        let (mut ours, mut others) = (vec![false; mesh.welds as usize], vec![false; mesh.welds as usize]);
        for t in &mesh.tris {
            for &v in &t.v {
                let of = if t.part == p { &mut ours } else { &mut others };
                of[mesh.weld[v as usize] as usize] = true;
            }
        }
        (ours, others)
    };
    let (ours, _) = welds(mesh);
    let points: Vec<Vec3> = mesh
        .weld_positions()
        .iter()
        .zip(&ours)
        .filter(|(_, o)| **o)
        .map(|(p, _)| *p)
        .collect();
    if points.len() < 4 {
        return;
    }
    let s = shape(&points);
    let length = 2.0 * s.half.x;
    let hinge = r.range(-0.3, 0.3) * s.half.x;
    let wide = s.half.y.max(0.05 * scale);

    // Where the dents and the ditches are.
    let skin: Vec<Tri> = mesh
        .tris
        .iter()
        .filter(|t| t.part == p && t.material != interior)
        .copied()
        .collect();
    let all: f32 = skin.iter().map(|t| mesh.area(t)).sum();
    let spot = |mesh: &Mesh, r: &mut Rng| -> Option<(Vec3, Vec3)> {
        let mut left = r.unit() * all;
        let t = skin.iter().find(|t| {
            left -= mesh.area(t);
            left <= 0.0
        })?;
        let [a, b, c] = mesh.corners(t);
        let (u, v) = (r.unit(), r.unit());
        let (u, v) = if u + v > 1.0 { (1.0 - u, 1.0 - v) } else { (u, v) };
        Some((a + (b - a) * u + (c - a) * v, unit_or(mesh.facing(t), Vec3::Y)))
    };
    let mut dents: Vec<(Vec3, Vec3, f32)> = Vec::new();
    for k in 0..f.dents {
        if let Some((at, n)) = spot(mesh, &mut r) {
            // One caves the part in, the others are smaller.
            let size = if k == 0 { 1.3 } else { r.range(0.6, 1.0) };
            dents.push((at, n, size * wide.min(0.26 * scale)));
        }
    }
    let groove = (0.2 * wide).clamp(0.03 * scale, 0.06 * scale);
    let mut ditches: Vec<Vec3> = Vec::new();
    let mut facing = Vec3::Y;
    if f.ditch
        && let Some((at, n)) = spot(mesh, &mut r)
    {
        facing = n;
        // Claws: two or three side by side, slanting across the part.
        let way = unit_or(s.along * r.range(0.3, 1.0) + s.wide * r.range(-1.0, 1.0), s.along);
        let way = unit_or(way - n * way.dot(n), n.any_orthonormal_vector());
        let across = n.cross(way);
        let reach = r.range(0.5, 0.9) * s.half.x.max(0.2 * scale);
        for k in 0..2 {
            let level = across.dot(at) + 4.2 * groove * (k as f32 - 0.5);
            let shift = way * (r.range(-0.25, 0.25) * reach);
            for t in &skin {
                let c = mesh.corners(t);
                if unit_or(mesh.facing(t), Vec3::ZERO).dot(n) < 0.25 {
                    continue;
                }
                let v = c.map(|q| across.dot(q) - level);
                let mut ends = Vec::new();
                for i in 0..3 {
                    let j = (i + 1) % 3;
                    if (v[i] >= 0.0) != (v[j] >= 0.0) {
                        ends.push(c[i] + (c[j] - c[i]) * (v[i] / (v[i] - v[j])));
                    }
                }
                if ends.len() == 2 {
                    let steps = ((ends[1] - ends[0]).length() / (0.3 * groove)).ceil().max(1.0) as u32;
                    for i in 0..=steps {
                        let q = ends[0] + (ends[1] - ends[0]) * (i as f32 / steps as f32);
                        if (q - at - shift).length() < reach {
                            ditches.push(q);
                        }
                    }
                }
            }
        }
    }
    let ditch = near(&ditches, 4.0 * groove);

    // Fine enough to bend.
    for _ in 0..8 {
        let (ours, _) = welds(mesh);
        let n = refine(mesh, |a, b, pa, pb| {
            if !ours[a as usize] || !ours[b as usize] {
                return false;
            }
            let long = (pb - pa).length();
            let mid = (pa + pb) / 2.0;
            if f.twist {
                let x = (mid - s.middle).dot(s.along);
                let run = (pb - pa).dot(s.along).abs();
                if run > length / if (x - hinge).abs() < 0.25 * s.half.x { 16.0 } else { 7.0 } {
                    return true;
                }
            }
            dents
                .iter()
                .any(|(at, _, radius)| long > 0.36 * radius && off_segment(*at, pa, pb) < 1.2 * radius)
                || !ditches.is_empty() && long > 1.4 * groove && ditch(mid) < (0.5 * long).max(2.0 * groove)
        });
        if n == 0 {
            break;
        }
    }
    // A ditch is down to bare metal, and so is the floor of a dent, scuffed.
    if !ditches.is_empty() || !dents.is_empty() {
        let wave = |q: Vec3| 1.0 + 0.45 * noise(recipe.seed ^ 0xD17C, q * (12.0 / scale));
        let mut bare: HashMap<u32, u32> = HashMap::new();
        for i in 0..mesh.tris.len() {
            let t = mesh.tris[i];
            if t.part != p || t.material == interior {
                continue;
            }
            let [a, b, c] = mesh.corners(&t);
            let q = (a + b + c) / 3.0;
            let scuffed = dents
                .iter()
                .any(|(at, n, radius)| (q - *at).length() < 0.42 * radius * wave(q) && mesh.facing(&t).dot(*n) > 0.0);
            let gouged = !ditches.is_empty() && ditch(q) / wave(q) < 0.62 * groove && mesh.facing(&t).dot(facing) > 0.0;
            if scuffed || gouged {
                let metal = if gouged { RAW } else { RAW * 0.55 };
                let v = t.v.map(|v| {
                    *bare.entry(v).or_insert_with(|| {
                        let from = mesh.vertices[v as usize];
                        let q = Vec3::from(from.position);
                        let t = Vec3::new(from.tangent[0], from.tangent[1], from.tangent[2]);
                        mesh.vertices.push(vertex(q, Vec3::from(from.normal), t, metal));
                        mesh.weld.push(mesh.weld[v as usize]);
                        mesh.vertices.len() as u32 - 1
                    })
                });
                mesh.tris[i].v = v;
                mesh.tris[i].material = interior;
            }
        }
    }

    let before = Before::of(mesh);
    let normal = normals(mesh, Some(p));
    let (ours, others) = welds(mesh);
    // Soot lies in the hollows, about the scuffed floor.
    for v in &mut mesh.vertices {
        let q = Vec3::from(v.position);
        let hollow = dents.iter().fold(0.0f32, |most, (c, n, radius)| {
            let deep = (q - *c).dot(*n) / radius > -0.55;
            most.max(if deep {
                smooth(0.3, 0.5, (q - *c).length() / radius) - smooth(0.55, 1.0, (q - *c).length() / radius)
            } else {
                0.0
            })
        });
        for k in 0..3 {
            v.color[k] = (v.color[k] as f32 * (1.0 - 0.75 * hollow)) as u16;
        }
    }
    let mut at = mesh.weld_positions();
    let twist = (r.range(50.0f32, 130.0) * if r.unit() < 0.5 { -1.0 } else { 1.0 }).to_radians();
    let kink = r.range(35.0f32, 85.0).to_radians();
    let about = unit_or(s.thin + s.wide * r.range(-0.4, 0.4), s.thin);
    // A stubby part is wrung less.
    let slender = (s.half.x / s.half.y.max(1e-6) / 2.2).min(1.0);
    for (w, q) in at.iter_mut().enumerate() {
        if !ours[w] || others[w] {
            continue;
        }
        let from = *q;
        for (c, n, radius) in &dents {
            let d = (from - *c).length() / radius;
            let depth = (from - *c).dot(*n) / radius;
            if d < 1.35 && depth > -0.55 {
                // A flat floor, steep sides and a raised ring.
                let fall = 1.0 - smooth(0.3, 1.0, d);
                let ring = (1.0 - ((d - 1.1) / 0.25).abs()).max(0.0);
                *q += *n * (radius * (0.1 * ring - 0.6 * fall));
            }
        }
        // A torn part's inner side goes with the outer.
        let n = normal[w] * normal[w].dot(facing).signum();
        if !ditches.is_empty() && n.dot(facing) > 0.1 {
            let d = ditch(from) / groove;
            if d < 1.0 {
                *q -= n * (1.1 * groove * (1.0 - d * d));
            } else if d < 2.2 {
                *q += n * (0.45 * groove * (1.0 - ((d - 1.5) / 0.7).abs()).max(0.0));
            }
        }
        if f.twist {
            let x = (from - s.middle).dot(s.along);
            // Wrung most at the hinge, where it also collapses.
            let turn = twist * slender * (smooth(-0.5, 0.5, (x - hinge) / length) - 0.5);
            let g = 1.0 - smooth(0.0, 0.2 * length, (x - hinge).abs());
            let mut v = *q - s.middle - s.along * x;
            v += s.thin * (v.dot(s.thin) * -0.6 * g) + s.wide * (v.dot(s.wide) * 0.18 * g);
            *q = s.middle + s.along * x + Quat::from_axis_angle(s.along, turn) * v;
            if f.bend {
                let h = s.middle + s.along * hinge;
                let w = smooth(-0.09 * length, 0.09 * length, x - hinge);
                *q = h + Quat::from_axis_angle(about, kink * slender.max(0.4) * w) * (*q - h);
            }
            *q += noise3(recipe.seed ^ 0x3A9, from * (8.0 / scale)) * (0.018 * scale);
        }
    }
    mesh.set_weld_positions(&at);
    before.turn(mesh);
}
