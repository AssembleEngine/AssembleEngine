//! What nothing holds up comes down: the parts of a wreck that no longer
//! stand on the ground, or on something that does, become pieces of their
//! own.
//!
//! Two shells hold together where they touch. Two that a tear parted do not,
//! even where their edges still meet; two that were loose in the model (a
//! pillar on its base) do, unless the pillar's base is gone.

use crate::mesh::{KEEP, Mesh};
use crate::recipe::Recipe;
use glam::Vec3;

/// How near two shells touch, in footprints, and how near a cable must hang
/// to go with one.
const TOUCH: f32 = 0.015;
const HANG: f32 = 0.12;
/// How near the ground a shell stands on it, in footprints.
const STAND: f32 = 0.04;

/// The squared distance of `p` from the triangle `a b c`.
fn off_triangle(p: Vec3, [a, b, c]: [Vec3; 3]) -> f32 {
    let n = (b - a).cross(c - a);
    let inside = [(a, b), (b, c), (c, a)]
        .iter()
        .all(|(s, e)| n.cross(*e - *s).dot(p - *s) >= 0.0);
    if inside && n.length_squared() > 0.0 {
        let d = n.dot(p - a);
        return d * d / n.length_squared();
    }
    [(a, b), (b, c), (c, a)].iter().fold(f32::INFINITY, |least, (s, e)| {
        let along = *e - *s;
        let t = ((p - *s).dot(along) / along.length_squared().max(f32::MIN_POSITIVE)).clamp(0.0, 1.0);
        least.min((*s + along * t - p).length_squared())
    })
}

struct Shell {
    lo: Vec3,
    hi: Vec3,
    points: Vec<Vec3>,
    tris: Vec<[Vec3; 3]>,
    /// The shell it was in the model, and whether it is a cable.
    of: u32,
    cable: bool,
    piece: u32,
    area: f32,
}

/// Whether the segment `p q` passes through the triangle `a b c`.
fn crosses(p: Vec3, q: Vec3, [a, b, c]: [Vec3; 3]) -> bool {
    let (along, e1, e2) = (q - p, b - a, c - a);
    let h = along.cross(e2);
    let det = e1.dot(h);
    if det.abs() <= f32::MIN_POSITIVE {
        return false;
    }
    let s = p - a;
    let u = s.dot(h) / det;
    let k = s.cross(e1);
    let v = along.dot(k) / det;
    let t = e2.dot(k) / det;
    (0.0..=1.0).contains(&u) && v >= 0.0 && u + v <= 1.0 && (0.0..=1.0).contains(&t)
}

/// Two shells touch where one comes within `reach` of the other, where they
/// pass through each other (a machine's boxes are set into one another at
/// its joints), or where one lies in the other's box (a bolt inside a
/// housing).
fn touch(a: &Shell, b: &Shell, reach: f32) -> bool {
    if (a.lo - b.hi).max(b.lo - a.hi).max_element() > reach {
        return false;
    }
    let inside = |from: &Shell, to: &Shell| from.lo.cmpge(to.lo).all() && from.hi.cmple(to.hi).all();
    let near = |from: &Shell, to: &Shell| {
        from.points
            .iter()
            .any(|p| to.tris.iter().any(|t| off_triangle(*p, *t) <= reach * reach))
    };
    let through = |from: &Shell, to: &Shell| {
        from.tris.iter().any(|&[p, q, r]| {
            [(p, q), (q, r), (r, p)]
                .iter()
                .any(|&(s, e)| to.tris.iter().any(|t| crosses(s, e, *t)))
        })
    };
    inside(a, b) || inside(b, a) || near(a, b) || near(b, a) || through(a, b) || through(b, a)
}

/// Renumbers the triangles' pieces: what hangs together keeps one piece, and
/// what neither stands on the ground `floor` nor on something that does
/// leaves the body (piece 0) for a piece of its own. `count`: the pieces so
/// far. Returns how many there are now.
pub fn fall(mesh: &mut Mesh, recipe: &Recipe, floor: f32, scale: f32, count: u32) -> u32 {
    let of = mesh.shells();
    let mut shells: Vec<Shell> = Vec::new();
    for (t, &s) in mesh.tris.iter().zip(&of) {
        if s as usize == shells.len() {
            shells.push(Shell {
                lo: Vec3::splat(f32::INFINITY),
                hi: Vec3::splat(f32::NEG_INFINITY),
                points: Vec::new(),
                tris: Vec::new(),
                of: t.shell,
                cable: t.cell & KEEP != 0,
                piece: t.piece,
                area: 0.0,
            });
        }
        let corners = mesh.corners(t);
        let shell = &mut shells[s as usize];
        for p in corners {
            (shell.lo, shell.hi) = (shell.lo.min(p), shell.hi.max(p));
        }
        shell.points.extend(corners);
        shell.tris.push(corners);
        shell.area += mesh.area(t);
    }
    // What a tear parts falls apart; what is only marked off does not.
    let parted = recipe.rip || recipe.cap;
    let (touching, hanging) = (TOUCH * scale, HANG * scale);
    let n = shells.len();
    let mut holds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        for j in i + 1..n {
            let (a, b) = (&shells[i], &shells[j]);
            if a.piece == b.piece && !a.cable && !b.cable && !(parted && a.of == b.of) && touch(a, b, touching) {
                holds[i].push(j);
                holds[j].push(i);
            }
        }
    }
    // The clusters, the largest shell first. In the body, all that stand are
    // one.
    let mut order: Vec<usize> = (0..n).filter(|&i| !shells[i].cable).collect();
    order.sort_by(|&a, &b| shells[b].area.total_cmp(&shells[a].area).then(a.cmp(&b)));
    let stands = |s: &Shell| s.piece == 0 && s.lo.y <= floor + STAND * scale;
    let mut to: Vec<Option<u32>> = vec![None; n];
    let flood = |start: usize, piece: u32, to: &mut Vec<Option<u32>>| {
        let mut queue = vec![start];
        while let Some(i) = queue.pop() {
            if to[i].is_none() {
                to[i] = Some(piece);
                queue.extend(holds[i].iter().copied());
            }
        }
    };
    for &i in order.iter().filter(|&&i| stands(&shells[i])) {
        flood(i, 0, &mut to);
    }
    let mut count = count;
    let mut first = vec![true; count as usize];
    for &i in &order {
        if to[i].is_some() {
            continue;
        }
        let piece = shells[i].piece;
        // The largest of what was a piece stays that piece.
        if piece > 0 && std::mem::replace(&mut first[piece as usize], false) {
            flood(i, piece, &mut to);
        } else {
            flood(i, count, &mut to);
            count += 1;
        }
    }
    // A cable goes with the shell it hangs out of; one left over is gone.
    for i in (0..n).filter(|&i| shells[i].cable) {
        to[i] = order
            .iter()
            .find(|&&j| shells[j].piece == shells[i].piece && touch(&shells[i], &shells[j], hanging))
            .and_then(|&j| to[j]);
    }
    let mut s = of.iter();
    mesh.tris.retain_mut(|t| {
        let Some(piece) = to[*s.next().unwrap() as usize] else {
            return false;
        };
        t.piece = piece;
        true
    });
    count
}
