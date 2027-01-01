//! Levels of detail ([`ae_model::Lod`]), generated with meshoptimizer after
//! the primitives are merged: a geometric ladder of triangle counts from
//! the full mesh's down to [`T_FLOOR`], each rung simplified from the full
//! triangle list by three candidates, the closest one kept; each level then
//! gets vertices of its own ([`transfer`]).
//!
//! * Positions are taken at the rest pose (skinned by the rest palette), so
//!   the error is in model units as the renderer fits the model.
//! * The error is measured ([`deviation`]): the farthest a point of either
//!   surface (sampled on every triangle, by its size) lies from the other.
//!   meshopt's own estimate is not used: it is too small where thin parts
//!   collapse (the Fox's coarsest level: 3.70 against a measured 19.7, its
//!   legs and tail tip).
//! * The ladder ([`ladder`]): `n` rungs, `target_k = T0^(1-k/n) * 40^(k/n)`,
//!   with as many roughly-halving steps as fit, at most [`MAX_RUNGS`] and no
//!   step above [`KEEP`]: every model ends near [`T_FLOOR`] triangles.
//! * Candidates per rung ([`Method`]), in order: meshopt's simplifier
//!   (`ErrorAbsolute | Permissive`) over all the primitives at once, the
//!   positions two of them share protected as a seam ([`Merged`]), with the
//!   UV folds protected; the same without them protected; the first with
//!   `Prune` (drops disconnected parts the simplifier cannot collapse); and
//!   `simplify_sloppy`, per primitive, the shared positions locked. The first whose triangles are
//!   within [`WINDOW`] of the target and at most [`KEEP`] of the level
//!   before is kept, unless the candidate across the folds also fits and
//!   strays less by more than [`FOLD_COST`]; a rung none passes is
//!   skipped. A result above its target ran out: what the simplifier can take
//!   away is gone, large plain parts first, and what it cannot is left. The
//!   battleship's guns and house kept 515 triangles where 478 were asked for and
//!   its decks had none, 41% of what is seen from above, while no point of
//!   them is far from the hull: the deviation does not tell. Such a level is not
//!   kept, nor a pruned or sloppy one in its place (pruning begins where the
//!   simplifier ends), and the level before is the coarsest. The first, not the closest: on
//!   the mechs (2026-12-05) pruned and sloppy levels sometimes measured a
//!   smaller deviation, but they drop whole parts and most of their corners
//!   find no wedge (38–70%), so they drew pale, thinned units; the plain
//!   simplifier reached about 40 triangles on all four.
//! * `Permissive`: collapses may cross attribute seams. A flat-shaded mesh
//!   (such as the Khronos Fox: three vertices per triangle) has a seam at
//!   every edge and would not simplify otherwise.
//! * UV folds ([`Folds`]): where a texture is mirrored, the two halves meet
//!   at vertices of equal position and UV, but their faces' UV areas have
//!   opposite signs. No affine UV map spans such a fold, so a level
//!   triangle across it draws a smear: George's mirrored panels collapsed to
//!   one column of texels, dark stripes from level 1 on. The fold's
//!   vertices are split by side and tagged `Protect`, so the simplifier
//!   treats the fold as a seam it may collapse along but not across. That
//!   leaves the simplifier fewer cheap collapses: on George's 818-triangle
//!   rung it took the antenna (1.17 from the full mesh, 0.23 across the
//!   folds), so a protected level that strays more than [`FOLD_COST`] times
//!   as far gives way to the one across the folds.
//! * Each corner of a level keeps the position and skin of the vertex the
//!   simplifier kept, and takes the attributes of one of the full mesh's
//!   own wedges at that position: the one of the face around it nearest a
//!   point a little inside the level triangle, among faces turned within
//!   60° of it ([`transfer`]). Corners on the same side share a vertex.
//!   Where no face qualifies, the full mesh's attributes at the nearest
//!   point (unshared).
//! * One texture island a triangle: a coarse triangle can span parts of
//!   the surface that lie in different islands of the texture atlas (the
//!   full mesh's faces joined by vertices of equal position and UV), and
//!   UVs interpolated between islands sweep across the atlas. So each
//!   triangle takes the island of the full mesh's face nearest its centre,
//!   and a corner whose wedge lies in another island takes its UVs from
//!   that island's nearest point instead (unshared).
//! * The error never shrinks from one level to the next (a later level
//!   reports at least the error before it).

use ae_model::{Lod, LodPrimitive, Model, Vertex};
use glam::{Mat3, Mat4, Vec2, Vec3, Vec4};
use meshopt::{SimplifyOptions, SimplifyVertex, VertexDataAdapter};
use rayon::prelude::*;
use std::collections::HashMap;

/// The coarsest level's triangles, whatever the model.
pub const T_FLOOR: f64 = 40.0;
/// At most this many levels past the full one.
pub const MAX_RUNGS: usize = 7;
/// A level must have at most this fraction of the triangles of the level
/// before it.
const KEEP: f32 = 0.75;
/// A candidate's triangles must lie within these fractions of its rung's
/// target (a sloppy candidate far under it left a near-duplicate rung, or
/// a floor of 20 triangles).
const WINDOW: (f64, f64) = (0.8, 1.25);
/// [`WINDOW`] for a pile of loose parts ([`generate_debris`]): pruning drops
/// whole parts there, and lands well under a rung's target or not at all.
const DEBRIS_WINDOW: (f64, f64) = (0.4, 1.25);
/// A level keeps the UV folds unless that strays more than this many times
/// as far from the full mesh as the simplifier across them.
const FOLD_COST: f32 = 1.25;
/// The sampling step is the rest box's diagonal over this.
const STEP_DIVISOR: f32 = 128.0;
/// Points sampled per triangle edge, at least and at most (a barycentric
/// grid of `(n + 1)(n + 2) / 2` points, the corners included).
const SAMPLES: (usize, usize) = (6, 64);

/// How a level's triangles were chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// meshopt's simplifier, the UV folds protected ([`Folds`]).
    Simplify,
    /// The same, the UV folds not protected.
    AcrossFolds,
    /// [`Method::Simplify`] with `Prune`.
    Prune,
    /// `simplify_sloppy`.
    Sloppy,
}

/// One candidate of a rung.
#[derive(Clone, Debug)]
pub struct Candidate {
    pub method: Method,
    pub triangles: usize,
    /// The measured deviation from the full mesh; `None` outside the
    /// window (not measured).
    pub deviation: Option<f32>,
    /// The same triangles as an earlier candidate.
    pub duplicate: bool,
}

/// Distances between two surfaces, sampled by area: the farthest sample
/// either way, and root mean squares.
#[derive(Clone, Copy, Debug, Default)]
pub struct Distances {
    pub max: f32,
    /// `a`'s samples to `b` (for a level against the full mesh: parts the
    /// level lost).
    pub rms_ab: f32,
    /// `b`'s samples to `a` (parts the level bridged).
    pub rms_ba: f32,
    /// `sqrt((rms_ab² + rms_ba²) / 2)`.
    pub rms: f32,
}

/// A kept level's measurements.
#[derive(Clone, Debug)]
pub struct LevelReport {
    pub triangles: usize,
    pub vertices: usize,
    pub method: Method,
    /// The stored error (the running max).
    pub error: f32,
    /// Against the full mesh.
    pub full: Distances,
    /// Against the level before (the full mesh for level 1).
    pub previous: Distances,
    pub corners: usize,
    /// Corners that found no wedge and took the nearest point's attributes.
    pub fallback: usize,
    /// Corners whose attributes lay in another texture island than their
    /// triangle's and that took that island's nearest UVs.
    pub off_island: usize,
}

/// One rung of the ladder: its target, its candidates and the level kept
/// (none: skipped).
#[derive(Clone, Debug)]
pub struct Rung {
    pub target: usize,
    pub candidates: Vec<Candidate>,
    pub level: Option<LevelReport>,
}

/// The ladder's targets for a mesh of `t0` triangles, at most `max_rungs`.
pub fn ladder(t0: usize, max_rungs: usize) -> Vec<usize> {
    let t0 = t0 as f64;
    if t0 * (KEEP as f64) < T_FLOOR {
        return Vec::new();
    }
    let mut n = (libm::ceil(libm::log2(t0 / T_FLOOR)).max(0.0) as usize).min(max_rungs);
    while n > 0 && libm::pow(T_FLOOR / t0, 1.0 / n as f64) > KEEP as f64 {
        n -= 1;
    }
    (1..=n)
        .map(|k| {
            let f = k as f64 / n as f64;
            libm::round(libm::pow(t0, 1.0 - f) * libm::pow(T_FLOOR, f)) as usize
        })
        .collect()
}

/// Fills `model.lods` (replacing any); deterministic. Returns what each
/// rung measured.
pub fn generate(model: &mut Model) -> Vec<Rung> {
    generate_with(model, MAX_RUNGS)
}

/// [`generate`] with at most `max_rungs` levels past the full one.
pub fn generate_with(model: &mut Model, max_rungs: usize) -> Vec<Rung> {
    generate_in(model, max_rungs, false)
}

/// [`generate`] for a wreck: a pile of loose parts, whose levels may fall
/// further short of their rungs, and lose parts when the simplifier runs out.
pub fn generate_debris(model: &mut Model) -> Vec<Rung> {
    generate_in(model, MAX_RUNGS, true)
}

fn generate_in(model: &mut Model, max_rungs: usize, debris: bool) -> Vec<Rung> {
    let window = if debris { DEBRIS_WINDOW } else { WINDOW };
    model.lods.clear();
    let palette = ae_model::pose::rest_palette(model);
    // Per primitive: rest positions and the full triangle list.
    let sources: Vec<Source> = model
        .primitives
        .iter()
        .map(|p| {
            let vertices = &model.vertices[p.first_vertex as usize..(p.first_vertex + p.vertex_count) as usize];
            let positions: Vec<Vec3> = vertices.iter().map(|v| ae_model::pose::skin(v, &palette)).collect();
            let indices = model.indices[p.first_index as usize..(p.first_index + p.index_count) as usize].to_vec();
            Source {
                folds: Folds::new(vertices, &positions, &indices),
                vertices: vertices.to_vec(),
                positions,
                indices,
            }
        })
        .collect();
    let triangles_of = |lists: &[&[u32]]| -> Vec<[Vec3; 3]> {
        sources
            .iter()
            .zip(lists)
            .flat_map(|(s, list)| list.chunks(3).map(|t| [0, 1, 2].map(|k| s.positions[t[k] as usize])))
            .collect()
    };
    let full_lists: Vec<&[u32]> = sources.iter().map(|s| s.indices.as_slice()).collect();
    let full = triangles_of(&full_lists);
    let surface = Surface::new(&palette, &sources, &full);
    let mut base = 0;
    let wedges: Vec<Wedges> = sources
        .iter()
        .map(|s| {
            let w = Wedges::new(s, base);
            base += s.indices.len() / 3;
            w
        })
        .collect();
    let step = {
        let (lo, hi) = bounds(full.iter().flatten());
        (hi - lo).length() / STEP_DIVISOR
    };
    let merged = Merged::new(&sources);
    let t0 = full.len();
    let mut rungs = Vec::new();
    let (mut previous, mut last_error) = (t0, 0.0f32);
    let mut previous_triangles = full.clone();
    for target in ladder(t0, max_rungs) {
        // Each primitive's share of the target, in proportion to its
        // triangles (the sloppy candidate's, per primitive).
        let shares: Vec<usize> = sources
            .iter()
            .map(|s| {
                let t = s.indices.len() / 3;
                if t == 0 {
                    0
                } else {
                    ((target as f64 * t as f64 / t0 as f64).round() as usize).max(1)
                }
            })
            .collect();
        let mut candidates = Vec::new();
        let mut best: Option<Best> = None;
        let mut tried: Vec<(Method, Vec<Vec<u32>>, Option<f32>)> = Vec::new();
        // The simplifier stops at its target: above it, it ran out.
        let mut ran_out = false;
        for method in [Method::Simplify, Method::AcrossFolds, Method::Prune, Method::Sloppy] {
            // Once a candidate fits, only the one across the folds is still
            // measured, against it.
            if best.is_some() && method != Method::AcrossFolds {
                continue;
            }
            let lists: Vec<Vec<u32>> = match method {
                Method::Sloppy => merged.sloppy(&sources, &shares),
                _ => merged.simplify(&sources, target, method),
            };
            let triangles: usize = lists.iter().map(|l| l.len() / 3).sum();
            if matches!(method, Method::Simplify | Method::AcrossFolds) {
                ran_out = !debris && triangles > target;
            }
            let duplicate = tried.iter().find(|(_, l, _)| *l == lists);
            let fits = !ran_out
                && triangles > 0
                && triangles as f64 >= window.0 * target as f64
                && triangles as f64 <= window.1 * target as f64
                && triangles as f32 <= KEEP * previous as f32;
            let (deviation, is_duplicate) = match duplicate {
                Some((_, _, d)) => (*d, true),
                None if fits => {
                    let refs: Vec<&[u32]> = lists.iter().map(Vec::as_slice).collect();
                    let tris = triangles_of(&refs);
                    let d = distances(&full, &tris, step);
                    if best.as_ref().is_none_or(|b| b.0 > FOLD_COST * d.max) {
                        best = Some((d.max, method, lists.clone(), d, tris));
                    }
                    (Some(d.max), false)
                }
                None => (None, false),
            };
            candidates.push(Candidate {
                method,
                triangles,
                deviation,
                duplicate: is_duplicate,
            });
            tried.push((method, lists, deviation));
        }
        let Some((deviation, method, lists, full_distances, tris)) = best else {
            rungs.push(Rung {
                target,
                candidates,
                level: None,
            });
            continue;
        };
        let error = last_error.max(deviation);
        let previous_distances = if model.lods.is_empty() {
            full_distances
        } else {
            distances(&previous_triangles, &tris, step)
        };
        let mut stats = TransferStats::default();
        let mut primitives = Vec::new();
        for ((source, w), list) in sources.iter().zip(&wedges).zip(&lists) {
            let (vertices, indices) = transfer(source, w, list, &surface, &palette, &mut stats);
            primitives.push(LodPrimitive {
                first_vertex: model.vertices.len() as u32,
                vertex_count: vertices.len() as u32,
                first_index: model.indices.len() as u32,
                index_count: indices.len() as u32,
            });
            model.vertices.extend(vertices);
            model.indices.extend(indices);
        }
        let triangles: usize = lists.iter().map(|l| l.len() / 3).sum();
        let vertices: usize = primitives.iter().map(|p| p.vertex_count as usize).sum();
        model.lods.push(Lod { error, primitives });
        rungs.push(Rung {
            target,
            candidates,
            level: Some(LevelReport {
                triangles,
                vertices,
                method,
                error,
                full: full_distances,
                previous: previous_distances,
                corners: stats.corners,
                fallback: stats.fallback,
                off_island: stats.off_island,
            }),
        });
        (previous, last_error, previous_triangles) = (triangles, error, tris);
    }
    rungs
}

/// A rung's best candidate so far: its deviation, method, lists (per
/// primitive), distances to the full mesh and triangles.
type Best = (f32, Method, Vec<Vec<u32>>, Distances, Vec<[Vec3; 3]>);

/// A shared level vertex: the wedge, and the kept vertex's position bits,
/// joints and weights.
type WedgeKey = (u32, [u32; 3], [u16; 4], [u16; 4]);

/// A primitive at the rest pose.
struct Source {
    vertices: Vec<Vertex>,
    positions: Vec<Vec3>,
    indices: Vec<u32>,
    folds: Folds,
}

/// A primitive's triangle list for the simplifier with its UV folds split:
/// at a position and UV (`uv0`) where faces of both UV orientations meet,
/// the vertices both orientations use give the negative faces a copy, and
/// every vertex there is tagged `Protect`.
struct Folds {
    indices: Vec<u32>,
    /// Per simplifier vertex: the primitive's vertex it copies.
    origin: Vec<u32>,
    positions: Vec<Vec3>,
    lock: Vec<SimplifyVertex>,
}

impl Folds {
    fn new(vertices: &[Vertex], positions: &[Vec3], indices: &[u32]) -> Self {
        // A face's UV orientation: the sign of its UV area, 0 when the area
        // is too small to tell.
        let sign: Vec<i8> = indices
            .chunks(3)
            .map(|t| {
                let [a, b, c] = [0, 1, 2].map(|k| Vec2::from(vertices[t[k] as usize].uv0));
                let area = (b - a).perp_dot(c - a);
                let scale = (b - a).length_squared().max((c - a).length_squared());
                if area.abs() <= 1e-6 * scale || !area.is_finite() {
                    0
                } else if area > 0.0 {
                    1
                } else {
                    -1
                }
            })
            .collect();
        // Per (position, UV): the orientations of the faces around it.
        let key = |v: u32| {
            let v = v as usize;
            (
                positions[v].to_array().map(f32::to_bits),
                vertices[v].uv0.map(f32::to_bits),
            )
        };
        let mut seen: HashMap<([u32; 3], [u32; 2]), (bool, bool)> = HashMap::new();
        for (t, &s) in indices.chunks(3).zip(&sign) {
            for &v in t {
                let e = seen.entry(key(v)).or_default();
                e.0 |= s > 0;
                e.1 |= s < 0;
            }
        }
        let fold = |v: u32| seen.get(&key(v)) == Some(&(true, true));
        // Per vertex: whether positive faces use it and negative ones do.
        let mut used = vec![(false, false); vertices.len()];
        for (t, &s) in indices.chunks(3).zip(&sign) {
            for &v in t {
                used[v as usize].0 |= s > 0;
                used[v as usize].1 |= s < 0;
            }
        }
        let mut origin: Vec<u32> = (0..vertices.len() as u32).collect();
        let mut lock = vec![SimplifyVertex::empty(); vertices.len()];
        let mut copy: HashMap<u32, u32> = HashMap::new();
        let mut split = Vec::with_capacity(indices.len());
        for (t, &s) in indices.chunks(3).zip(&sign) {
            for &v in t {
                if !fold(v) {
                    split.push(v);
                    continue;
                }
                lock[v as usize] = SimplifyVertex::Protect;
                // A vertex only one side uses is already that side's own
                // (copying it would leave the original unused, a third
                // index at the position, which meshopt locks).
                if s < 0 && used[v as usize] == (true, true) {
                    let c = *copy.entry(v).or_insert_with(|| {
                        origin.push(v);
                        lock.push(SimplifyVertex::Protect);
                        origin.len() as u32 - 1
                    });
                    split.push(c);
                } else {
                    split.push(v);
                }
            }
        }
        Self {
            positions: origin.iter().map(|&v| positions[v as usize]).collect(),
            indices: split,
            origin,
            lock,
        }
    }
}

/// A primitive's wedges by position: each vertex's position class (bit-equal
/// rest positions) and, per class, the full mesh's faces around it with the
/// face's vertex at that position.
struct Wedges {
    /// The primitive's faces in [`Surface`]'s numbering.
    faces: std::ops::Range<usize>,
    class: Vec<u32>,
    /// Per class: (face, in [`Surface`]'s numbering; wedge, a vertex of the
    /// primitive).
    ring: Vec<Vec<(u32, u32)>>,
}

impl Wedges {
    /// `base`: the primitive's first face in [`Surface`]'s numbering.
    fn new(source: &Source, base: usize) -> Self {
        let mut ids: HashMap<[u32; 3], u32> = HashMap::new();
        let class: Vec<u32> = source
            .positions
            .iter()
            .map(|p| {
                let n = ids.len() as u32;
                *ids.entry(p.to_array().map(f32::to_bits)).or_insert(n)
            })
            .collect();
        let mut ring = vec![Vec::new(); ids.len()];
        for (f, t) in source.indices.chunks(3).enumerate() {
            for &v in t {
                ring[class[v as usize] as usize].push(((base + f) as u32, v));
            }
        }
        Self {
            faces: base..base + source.indices.len() / 3,
            class,
            ring,
        }
    }
}

/// What [`transfer`] did, over a level.
#[derive(Default)]
struct TransferStats {
    corners: usize,
    fallback: usize,
    off_island: usize,
}

/// Vertex `v`'s skinning matrix at the rest pose.
fn skin_matrix(v: &Vertex, palette: &[Mat4]) -> Mat4 {
    (0..4).fold(Mat4::ZERO, |m, k| {
        m + palette[v.joints[k] as usize] * (v.weights[k] as f32 / 65535.0)
    })
}

/// A vertex's attributes in model space at the rest pose, to interpolate
/// across a face.
#[derive(Clone, Copy)]
struct Attributes {
    normal: Vec3,
    tangent: Vec4,
    uv0: Vec2,
    uv1: Vec2,
    color: Vec4,
}

impl Attributes {
    fn of(v: &Vertex, palette: &[Mat4]) -> Self {
        let m = Mat3::from_mat4(skin_matrix(v, palette));
        let normal = m.inverse().transpose() * Vec3::from(v.normal);
        let t = Vec4::from(v.tangent);
        Self {
            normal: normal.normalize_or_zero(),
            tangent: (m * t.truncate()).normalize_or_zero().extend(t.w),
            uv0: Vec2::from(v.uv0),
            uv1: Vec2::from(v.uv1),
            color: Vec4::from(v.color.map(|c| c as f32)),
        }
    }

    /// The face's attributes at barycentric `b`; the tangent's sign from the
    /// nearest corner.
    fn blend(c: [&Attributes; 3], b: Vec3) -> Self {
        let at = |f: fn(&Attributes) -> Vec4| f(c[0]) * b.x + f(c[1]) * b.y + f(c[2]) * b.z;
        let near = if b.x >= b.y && b.x >= b.z {
            0
        } else if b.y >= b.z {
            1
        } else {
            2
        };
        Self {
            normal: at(|a| a.normal.extend(0.0)).truncate().normalize_or_zero(),
            tangent: at(|a| a.tangent.truncate().extend(0.0))
                .truncate()
                .normalize_or_zero()
                .extend(c[near].tangent.w),
            uv0: at(|a| a.uv0.extend(0.0).extend(0.0)).truncate().truncate(),
            uv1: at(|a| a.uv1.extend(0.0).extend(0.0)).truncate().truncate(),
            color: at(|a| a.color),
        }
    }
}

/// The full mesh at the rest pose: every primitive's triangles, their
/// faces' normals and their corners' attributes, bucketed for nearest
/// point queries.
struct Surface<'a> {
    grid: Grid<'a>,
    faces: Vec<Vec3>,
    corners: Vec<[Attributes; 3]>,
    /// Each face's texture island: faces joined through vertices of equal
    /// rest position and UV (`uv0`), named by one of its faces.
    island: Vec<u32>,
}

impl<'a> Surface<'a> {
    fn new(palette: &[Mat4], sources: &[Source], triangles: &'a [[Vec3; 3]]) -> Self {
        let corners = sources
            .iter()
            .flat_map(|s| {
                s.indices
                    .chunks(3)
                    .map(|t| [0, 1, 2].map(|k| Attributes::of(&s.vertices[t[k] as usize], palette)))
            })
            .collect();
        let faces = triangles
            .iter()
            .map(|[a, b, c]| (*b - *a).cross(*c - *a).normalize_or_zero())
            .collect();
        let mut island: Vec<u32> = (0..triangles.len() as u32).collect();
        let mut base = 0;
        for s in sources {
            let mut first: HashMap<([u32; 3], [u32; 2]), u32> = HashMap::new();
            for (f, t) in s.indices.chunks(3).enumerate() {
                let f = (base + f) as u32;
                for &v in t {
                    let key = (
                        s.positions[v as usize].to_array().map(f32::to_bits),
                        s.vertices[v as usize].uv0.map(f32::to_bits),
                    );
                    let g = *first.entry(key).or_insert(f);
                    let (a, b) = (root(&mut island, f), root(&mut island, g));
                    island[a as usize] = b;
                }
            }
            base += s.indices.len() / 3;
        }
        for f in 0..island.len() as u32 {
            island[f as usize] = root(&mut island, f);
        }
        let (lo, hi) = bounds(triangles.iter().flatten());
        Self {
            grid: Grid::new(triangles, lo, hi),
            faces,
            corners,
            island,
        }
    }

    /// The UVs at the point nearest `p` of the faces in `island`, turned
    /// within 60° of `facing` (any of the island's if none is).
    fn island_uv(&self, p: Vec3, facing: Vec3, island: u32) -> (Vec2, Vec2) {
        let of = |t: usize| self.island[t] == island;
        let found = self
            .grid
            .nearest_where(p, |t| of(t) && self.faces[t].dot(facing) >= 0.5)
            .or_else(|| self.grid.nearest_where(p, of));
        let (t, b) = found.expect("an island has faces");
        let c = &self.corners[t];
        let a = Attributes::blend([&c[0], &c[1], &c[2]], b);
        (a.uv0, a.uv1)
    }

    /// The attributes at the point of the full mesh nearest `p`, among the
    /// faces turned within 60° of `facing` (any face if none is).
    fn at(&self, p: Vec3, facing: Vec3) -> Attributes {
        let found = self
            .grid
            .nearest_where(p, |t| self.faces[t].dot(facing) >= 0.5)
            .or_else(|| self.grid.nearest_where(p, |_| true));
        let (t, b) = found.expect("a surface with triangles");
        let c = &self.corners[t];
        Attributes::blend([&c[0], &c[1], &c[2]], b)
    }
}

/// The root of `i` in the union-find forest `parent`, halving the path.
pub(crate) fn root(parent: &mut [u32], mut i: u32) -> u32 {
    while parent[i as usize] != i {
        let up = parent[parent[i as usize] as usize];
        parent[i as usize] = up;
        i = up;
    }
    i
}

/// A level's triangles (`list`, over `source`'s vertices) with vertices of
/// their own: each corner the kept vertex's position and skin, with the
/// attributes of the full mesh's wedge at that position on the side its
/// triangle faces ([`Wedges`]: of the faces around the position turned
/// within 60° of the triangle, the one nearest a point a little inside the
/// triangle), in the kept vertex's space; corners with the same wedge and
/// kept vertex share one vertex. A corner with no such face takes the full
/// mesh's attributes at the nearest point. The triangle's texture island is
/// that of the primitive's face nearest its centre (turned within 60° of
/// it if one is); wedges in it come first, and a corner with none takes
/// the UVs of the island's nearest point. Then the triangles and vertices
/// are put in cache and fetch order.
fn transfer(
    source: &Source,
    wedges: &Wedges,
    list: &[u32],
    surface: &Surface<'_>,
    palette: &[Mat4],
    stats: &mut TransferStats,
) -> (Vec<Vertex>, Vec<u32>) {
    let mut vertices: Vec<Vertex> = Vec::new();
    let mut indices = Vec::with_capacity(list.len());
    let mut shared: HashMap<WedgeKey, u32> = HashMap::new();
    let mut seen: HashMap<[u32; 20], u32> = HashMap::new();
    for t in list.chunks(3) {
        let c = [0, 1, 2].map(|k| source.positions[t[k] as usize]);
        let facing = (c[1] - c[0]).cross(c[2] - c[0]).normalize_or_zero();
        let centre = (c[0] + c[1] + c[2]) / 3.0;
        let mine = |f: usize| wedges.faces.contains(&f);
        let island = surface
            .grid
            .nearest_where(centre, |f| mine(f) && surface.faces[f].dot(facing) >= 0.5)
            .or_else(|| surface.grid.nearest_where(centre, mine))
            .map(|(f, _)| surface.island[f]);
        for k in 0..3 {
            stats.corners += 1;
            let kept = source.vertices[t[k] as usize];
            let q = c[k].lerp(centre, 0.02);
            // The nearest wedge in the triangle's island, else the nearest.
            let mut wedge: Option<(bool, f32, u32)> = None;
            for &(f, w) in &wedges.ring[wedges.class[t[k] as usize] as usize] {
                if surface.faces[f as usize].dot(facing) < 0.5 {
                    continue;
                }
                let [a, b, cc] = surface.grid.triangles[f as usize];
                let (d, _) = point_triangle(q, a, b, cc);
                let inside = island.is_none_or(|i| surface.island[f as usize] == i);
                if wedge.is_none_or(|(best_in, best, _)| (inside, -d) > (best_in, -best)) {
                    wedge = Some((inside, d, w));
                }
            }
            let index = match wedge {
                Some((false, _, w)) => {
                    // Another island's wedge: its attributes, the
                    // triangle's island's UVs.
                    stats.off_island += 1;
                    let from = source.vertices[w as usize];
                    let mut v = express(&kept, &Attributes::of(&from, palette), palette);
                    let (uv0, uv1) = surface.island_uv(q, facing, island.expect("an island"));
                    (v.uv0, v.uv1) = (uv0.to_array(), uv1.to_array());
                    *seen.entry(words(&v)).or_insert_with(|| {
                        vertices.push(v);
                        vertices.len() as u32 - 1
                    })
                }
                Some((true, _, w)) => {
                    let key = (w, kept.position.map(f32::to_bits), kept.joints, kept.weights);
                    *shared.entry(key).or_insert_with(|| {
                        let from = source.vertices[w as usize];
                        let v = if from.joints == kept.joints && from.weights == kept.weights {
                            Vertex {
                                position: kept.position,
                                ..from
                            }
                        } else {
                            express(&kept, &Attributes::of(&from, palette), palette)
                        };
                        vertices.push(v);
                        vertices.len() as u32 - 1
                    })
                }
                None => {
                    stats.fallback += 1;
                    let mut v = express(&kept, &surface.at(q, facing), palette);
                    if let Some(i) = island {
                        let (uv0, uv1) = surface.island_uv(q, facing, i);
                        (v.uv0, v.uv1) = (uv0.to_array(), uv1.to_array());
                    }
                    *seen.entry(words(&v)).or_insert_with(|| {
                        vertices.push(v);
                        vertices.len() as u32 - 1
                    })
                }
            };
            indices.push(index);
        }
    }
    meshopt::optimize_vertex_cache_in_place(&mut indices, vertices.len());
    let vertices = meshopt::optimize_vertex_fetch(&mut indices, &vertices);
    (vertices, indices)
}

/// `kept` (its position and skin) with attributes `a` (model space at the
/// rest pose) in its space.
fn express(kept: &Vertex, a: &Attributes, palette: &[Mat4]) -> Vertex {
    let m = Mat3::from_mat4(skin_matrix(kept, palette));
    let mut v = *kept;
    if m.determinant().abs() > 1e-12 {
        // Model space back to the kept vertex's: normals by the transpose
        // (the inverse of the inverse transpose), tangents by the inverse.
        v.normal = (m.transpose() * a.normal).normalize_or_zero().to_array();
        let t = (m.inverse() * a.tangent.truncate()).normalize_or_zero();
        v.tangent = t.extend(a.tangent.w).to_array();
    }
    v.uv0 = a.uv0.to_array();
    v.uv1 = a.uv1.to_array();
    v.color = a.color.to_array().map(|x| x.round().clamp(0.0, 65535.0) as u16);
    v
}

/// A vertex's bytes as words (to merge equal vertices).
fn words(v: &Vertex) -> [u32; 20] {
    // SAFETY: Vertex is repr(C), 80 bytes, no padding, plain numbers
    // (ae_model::VERTEX_BYTES).
    unsafe { std::mem::transmute::<Vertex, [u32; 20]>(*v) }
}

/// The box around `points`.
fn bounds<'a>(points: impl Iterator<Item = &'a Vec3>) -> (Vec3, Vec3) {
    points.fold((Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)), |(lo, hi), p| {
        (lo.min(*p), hi.max(*p))
    })
}

/// Every primitive's simplifier input in one buffer, so a level spends its
/// triangles where the whole model affords them and the primitives stay
/// joined: a position two primitives share (bit-equal at the rest pose, as
/// [`Wedges`] takes them) is a seam between their vertices there, tagged
/// `Protect`, so the simplifier moves both sides together, along the seam
/// but not across it. Locking every open edge instead (`LockBorder`, until
/// 2026-12-09) held the simplifier at about the open edges' count (alien
/// 258 triangles, demon 394, frog 444, orc 814); the creatures' coarsest
/// levels came from the sloppy candidate, which cracked between them.
struct Merged {
    /// Per primitive, its first vertex in [`Merged::folded`] and in
    /// [`Merged::plain`].
    folded_base: Vec<u32>,
    plain_base: Vec<u32>,
    /// The primitives' [`Folds`] buffers, their fold and seam tags.
    folded: Buffer,
    /// Their own vertices, only the seams tagged.
    plain: Buffer,
}

/// A simplifier input.
#[derive(Default)]
struct Buffer {
    positions: Vec<Vec3>,
    indices: Vec<u32>,
    lock: Vec<SimplifyVertex>,
}

impl Buffer {
    fn push(&mut self, positions: &[Vec3], indices: &[u32], lock: impl Iterator<Item = SimplifyVertex>) -> u32 {
        let base = self.positions.len() as u32;
        self.positions.extend_from_slice(positions);
        self.indices.extend(indices.iter().map(|&i| base + i));
        self.lock.extend(lock);
        base
    }

    /// Simplified toward `target` triangles.
    fn simplify(&self, target: usize, options: SimplifyOptions, locks: bool) -> Vec<u32> {
        if self.indices.is_empty() || target == 0 {
            return Vec::new();
        }
        let bytes = meshopt::typed_to_bytes(&self.positions);
        let adapter = VertexDataAdapter::new(bytes, 12, 0).expect("positions are 12-byte vertices");
        if locks {
            meshopt::simplify_with_locks(&self.indices, &adapter, &self.lock, target * 3, f32::MAX, options, None)
        } else {
            meshopt::simplify(&self.indices, &adapter, target * 3, f32::MAX, options, None)
        }
    }
}

impl Merged {
    fn new(sources: &[Source]) -> Self {
        // Per position: the one primitive using it, or `u32::MAX` for several.
        // Keyed as meshopt welds positions: by bits, but -0 as 0.
        let key = |p: &Vec3| (*p + Vec3::ZERO).to_array().map(f32::to_bits);
        let mut owner: HashMap<[u32; 3], u32> = HashMap::new();
        for (i, s) in sources.iter().enumerate() {
            for &v in &s.indices {
                let o = owner.entry(key(&s.positions[v as usize])).or_insert(i as u32);
                if *o != i as u32 {
                    *o = u32::MAX;
                }
            }
        }
        let seam = |p: &Vec3| {
            if owner.get(&key(p)) == Some(&u32::MAX) {
                SimplifyVertex::Protect
            } else {
                SimplifyVertex::empty()
            }
        };
        let (mut folded, mut plain) = (Buffer::default(), Buffer::default());
        let (mut folded_base, mut plain_base) = (Vec::new(), Vec::new());
        for s in sources {
            let f = &s.folds;
            folded_base.push(folded.push(
                &f.positions,
                &f.indices,
                f.lock.iter().zip(&f.positions).map(|(&l, p)| l | seam(p)),
            ));
            plain_base.push(plain.push(&s.positions, &s.indices, s.positions.iter().map(seam)));
        }
        Self {
            folded_base,
            plain_base,
            folded,
            plain,
        }
    }

    /// The model's triangles simplified by `method` (not sloppy) toward
    /// `target`, per primitive over its own vertices, each in vertex cache
    /// order. Panics if a triangle took vertices of two primitives: meshopt
    /// moves a seam's two sides each to a target of its own side, and every
    /// position two primitives share is a protected seam (or locked), never
    /// a complex vertex whose wedges could all go to one target.
    fn simplify(&self, sources: &[Source], target: usize, method: Method) -> Vec<Vec<u32>> {
        let options = SimplifyOptions::ErrorAbsolute | SimplifyOptions::Permissive;
        let (base, list) = match method {
            Method::Simplify => (&self.folded_base, self.folded.simplify(target, options, true)),
            Method::Prune => (
                &self.folded_base,
                self.folded.simplify(target, options | SimplifyOptions::Prune, true),
            ),
            // With no seam to tag (one primitive), the plain call.
            Method::AcrossFolds => (
                &self.plain_base,
                self.plain
                    .simplify(target, options, self.plain.lock.iter().any(|l| !l.is_empty())),
            ),
            Method::Sloppy => unreachable!("sloppy is per primitive"),
        };
        let mut lists = vec![Vec::new(); sources.len()];
        for t in list.chunks(3) {
            let p = base.partition_point(|&b| b <= t[0]) - 1;
            let end = base.get(p + 1).copied().unwrap_or(u32::MAX);
            assert!(
                t.iter().all(|&v| v >= base[p] && v < end),
                "{method:?}: a level triangle {t:?} across primitives (bases {base:?})"
            );
            lists[p].extend(t.iter().map(|&v| {
                let local = v - base[p];
                match method {
                    Method::AcrossFolds => local,
                    _ => sources[p].folds.origin[local as usize],
                }
            }));
        }
        for (list, s) in lists.iter_mut().zip(sources) {
            if !list.is_empty() {
                meshopt::optimize_vertex_cache_in_place(list, s.positions.len());
            }
        }
        lists
    }

    /// Each primitive's triangles simplified by `simplify_sloppy` toward its
    /// share, in vertex cache order. Per primitive (its triangles would not
    /// say whose they are), so the positions it shares with another are
    /// locked: each call grids its own extent, and two sides snapped apart
    /// would crack.
    fn sloppy(&self, sources: &[Source], shares: &[usize]) -> Vec<Vec<u32>> {
        sources
            .iter()
            .zip(shares)
            .zip(&self.plain_base)
            .map(|((s, &target), &base)| {
                if s.indices.is_empty() || target == 0 {
                    return Vec::new();
                }
                let bytes = meshopt::typed_to_bytes(&s.positions);
                let adapter = VertexDataAdapter::new(bytes, 12, 0).expect("positions are 12-byte vertices");
                let seams = &self.plain.lock[base as usize..base as usize + s.positions.len()];
                let mut list = if seams.iter().any(|l| !l.is_empty()) {
                    let lock: Vec<bool> = seams.iter().map(|l| !l.is_empty()).collect();
                    meshopt::simplify_sloppy_with_locks(&s.indices, &adapter, &lock, target * 3, f32::MAX, None)
                } else {
                    meshopt::simplify_sloppy(&s.indices, &adapter, target * 3, f32::MAX, None)
                };
                if !list.is_empty() {
                    meshopt::optimize_vertex_cache_in_place(&mut list, s.positions.len());
                }
                list
            })
            .collect()
    }
}

/// The two-sided distance between surfaces `a` and `b`: the farthest a
/// point sampled on either lies from the other (a sampled Hausdorff
/// distance), with about `step` between samples.
pub fn deviation(a: &[[Vec3; 3]], b: &[[Vec3; 3]], step: f32) -> f32 {
    distances(a, b, step).max
}

/// [`deviation`] and the area-weighted root mean square distances.
pub fn distances(a: &[[Vec3; 3]], b: &[[Vec3; 3]], step: f32) -> Distances {
    if a.is_empty() || b.is_empty() {
        return Distances::default();
    }
    let (lo, hi) = bounds(a.iter().chain(b).flatten());
    let (max_ab, sq_ab, w_ab) = one_way(a, &Grid::new(b, lo, hi), step);
    let (max_ba, sq_ba, w_ba) = one_way(b, &Grid::new(a, lo, hi), step);
    let rms = |sq: f64, w: f64| if w > 0.0 { (sq / w).sqrt() as f32 } else { 0.0 };
    let (rms_ab, rms_ba) = (rms(sq_ab, w_ab), rms(sq_ba, w_ba));
    Distances {
        max: max_ab.max(max_ba),
        rms_ab,
        rms_ba,
        rms: ((rms_ab * rms_ab + rms_ba * rms_ba) / 2.0).sqrt(),
    }
}

/// Points sampled per edge of triangle `t`: one per `step` of its longest
/// edge, within [`SAMPLES`].
pub(crate) fn samples(t: &[Vec3; 3], step: f32) -> usize {
    let longest = (t[1] - t[0])
        .length()
        .max((t[2] - t[1]).length())
        .max((t[0] - t[2]).length());
    if step > 0.0 && longest.is_finite() {
        ((longest / step).ceil() as usize).clamp(SAMPLES.0, SAMPLES.1)
    } else {
        SAMPLES.0
    }
}

/// Over points sampled on `from`: the farthest from `to`, and the sums of
/// weighted squared distances and of weights (each point weighs its
/// triangle's area over its points).
fn one_way(from: &[[Vec3; 3]], to: &Grid<'_>, step: f32) -> (f32, f64, f64) {
    // The distances on every core, then the sums in the triangles' order: the
    // same to the bit on any machine.
    let near = |t: &[Vec3; 3]| -> Vec<f32> {
        let [p, q, r] = *t;
        let n = samples(t, step);
        let at = |i: usize, j: usize| {
            let (u, v) = (i as f32 / n as f32, j as f32 / n as f32);
            to.nearest(p + (q - p) * u + (r - p) * v)
        };
        (0..=n)
            .flat_map(|i| (0..=n - i).map(move |j| (i, j)))
            .map(|(i, j)| at(i, j))
            .collect()
    };
    let all: Vec<Vec<f32>> = from.par_iter().with_min_len(8).map(near).collect();
    let (mut worst, mut sq, mut weight) = (0.0f32, 0.0f64, 0.0f64);
    for (t, near) in from.iter().zip(all) {
        let [p, q, r] = *t;
        let w = 0.5 * (q - p).cross(r - p).length() as f64 / near.len() as f64;
        for d in near {
            worst = worst.max(d);
            sq += w * (d as f64) * (d as f64);
            weight += w;
        }
    }
    (worst, sq, weight)
}

/// Triangles bucketed by a uniform grid over the bounds of both surfaces,
/// for nearest-distance queries.
pub(crate) struct Grid<'a> {
    triangles: &'a [[Vec3; 3]],
    lo: Vec3,
    cell: f32,
    dims: [usize; 3],
    cells: Vec<Vec<u32>>,
}

impl<'a> Grid<'a> {
    pub(crate) fn new(triangles: &'a [[Vec3; 3]], lo: Vec3, hi: Vec3) -> Self {
        let extent = (hi - lo).max(Vec3::splat(1e-6));
        // About one triangle per cell, at most 64 cells a side.
        let cell =
            libm::cbrtf(extent.x * extent.y * extent.z / triangles.len() as f32).max(extent.max_element() / 64.0);
        let dims = [extent.x, extent.y, extent.z].map(|e| ((e / cell) as usize + 1).min(64));
        let mut cells = vec![Vec::new(); dims[0] * dims[1] * dims[2]];
        let at = |p: Vec3, dims: [usize; 3]| -> [usize; 3] {
            let c = (p - lo) / cell;
            [0, 1, 2].map(|k| (c[k].max(0.0) as usize).min(dims[k] - 1))
        };
        for (t, tri) in triangles.iter().enumerate() {
            let (tlo, thi) = (tri[0].min(tri[1]).min(tri[2]), tri[0].max(tri[1]).max(tri[2]));
            let (a, b) = (at(tlo, dims), at(thi, dims));
            for z in a[2]..=b[2] {
                for y in a[1]..=b[1] {
                    for x in a[0]..=b[0] {
                        cells[(z * dims[1] + y) * dims[0] + x].push(t as u32);
                    }
                }
            }
        }
        Self {
            triangles,
            lo,
            cell,
            dims,
            cells,
        }
    }

    /// The distance from `p` to the nearest triangle.
    fn nearest(&self, p: Vec3) -> f32 {
        self.nearest_where(p, |_| true).map_or(f32::MAX, |(t, b)| {
            let [x, y, z] = self.triangles[t];
            (p - (x * b.x + y * b.y + z * b.z)).length()
        })
    }

    /// The nearest triangle to `p` that `keep` keeps, and the barycentric
    /// of its point nearest `p`: rings of cells outward from `p`'s (clamped
    /// to the grid) until no farther ring can hold a nearer one.
    pub(crate) fn nearest_where(&self, p: Vec3, keep: impl Fn(usize) -> bool) -> Option<(usize, Vec3)> {
        let c = (p - self.lo) / self.cell;
        let home = [0, 1, 2].map(|k| (c[k].max(0.0) as usize).min(self.dims[k] - 1) as isize);
        // How far `p` lies outside the grid: rings must reach that much
        // further.
        let hi = self.lo + Vec3::new(self.dims[0] as f32, self.dims[1] as f32, self.dims[2] as f32) * self.cell;
        let outside = (self.lo - p).max(p - hi).max(Vec3::ZERO).length();
        let mut best: Option<(f32, usize, Vec3)> = None;
        let rings = self.dims.iter().max().copied().unwrap_or(1) as isize;
        for ring in 0..=rings {
            // The ring's cells inside the grid, in z, y, x order: a whole row
            // where z or y is on the ring, else the row's two ends.
            let span = |k: usize| (home[k] - ring).max(0)..=(home[k] + ring).min(self.dims[k] as isize - 1);
            for z in span(2) {
                for y in span(1) {
                    let row = (z - home[2]).abs() == ring || (y - home[1]).abs() == ring;
                    let xs = if row { span(0) } else { home[0] - ring..=home[0] + ring };
                    let step = if row { 1 } else { 2 * ring as usize };
                    for x in xs.step_by(step).filter(|&x| x >= 0 && x < self.dims[0] as isize) {
                        let cell = &self.cells[(z as usize * self.dims[1] + y as usize) * self.dims[0] + x as usize];
                        for &t in cell {
                            let t = t as usize;
                            if !keep(t) {
                                continue;
                            }
                            let [a, b, c] = self.triangles[t];
                            let (dist, bary) = point_triangle(p, a, b, c);
                            if best.is_none_or(|(d, ..)| dist < d) {
                                best = Some((dist, t, bary));
                            }
                        }
                    }
                }
            }
            // A cell `ring + 1` away is at least `ring` cells from `p`'s.
            if best.is_some_and(|(d, ..)| d <= ring as f32 * self.cell + outside) {
                break;
            }
        }
        best.map(|(_, t, b)| (t, b))
    }
}

/// The distance from `p` to triangle `abc` and the barycentric of the
/// triangle's point nearest it (Ericson, Real-Time Collision Detection
/// 5.1.5).
fn point_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (f32, Vec3) {
    let at = |v: f32, w: f32| {
        let q = a + (b - a) * v + (c - a) * w;
        ((p - q).length(), Vec3::new(1.0 - v - w, v, w))
    };
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return at(0.0, 0.0);
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return at(1.0, 0.0);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return at(d1 / (d1 - d3), 0.0);
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return at(0.0, 1.0);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return at(0.0, d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return at(1.0 - w, w);
    }
    let denom = 1.0 / (va + vb + vc);
    at(vb * denom, vc * denom)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ae_model::{Bone, Joint, Layout, Material, Primitive, Vertex};

    /// A flat-shaded `side` x `side` height field (three vertices per
    /// triangle, as the Fox is), rigid on the root.
    fn field(side: u32) -> Model {
        let height = |x: u32, z: u32| ((x * 7 + z * 13) % 5) as f32 * 0.05;
        let mut vertices = Vec::new();
        for z in 0..side {
            for x in 0..side {
                let c = [(x, z), (x, z + 1), (x + 1, z), (x + 1, z), (x, z + 1), (x + 1, z + 1)];
                for (cx, cz) in c {
                    vertices.push(Vertex {
                        position: [cx as f32, height(cx, cz), cz as f32],
                        normal: [0.0, 1.0, 0.0],
                        tangent: [1.0, 0.0, 0.0, 1.0],
                        color: [65535; 4],
                        weights: [65535, 0, 0, 0],
                        ..Vertex::default()
                    });
                }
            }
        }
        let n = vertices.len() as u32;
        Model {
            bones: vec![Bone {
                name: "root".into(),
                parent: None,
                rest: glam::Mat4::IDENTITY.to_cols_array(),
                translation: [0.0; 3],
                rotation: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0; 3],
            }],
            joints: vec![Joint {
                bone: 0,
                inverse_bind: glam::Mat4::IDENTITY.to_cols_array(),
            }],
            primitives: vec![Primitive {
                material: 0,
                layout: Layout::Rigid,
                first_vertex: 0,
                vertex_count: n,
                first_index: 0,
                index_count: n,
            }],
            materials: vec![Material::default()],
            indices: (0..n).collect(),
            vertices,
            ..Model::default()
        }
    }

    /// [`field`] smooth-shaded: one vertex per grid point, shared by the
    /// triangles around it.
    fn smooth_field(side: u32) -> Model {
        let mut m = field(side);
        let height = |x: u32, z: u32| ((x * 7 + z * 13) % 5) as f32 * 0.05;
        let row = side + 1;
        m.vertices = (0..row * row)
            .map(|i| {
                let (x, z) = (i % row, i / row);
                Vertex {
                    position: [x as f32, height(x, z), z as f32],
                    normal: [0.0, 1.0, 0.0],
                    tangent: [1.0, 0.0, 0.0, 1.0],
                    uv0: [x as f32 / side as f32, z as f32 / side as f32],
                    color: [65535; 4],
                    weights: [65535, 0, 0, 0],
                    ..Vertex::default()
                }
            })
            .collect();
        m.indices = (0..side * side)
            .flat_map(|i| {
                let (x, z) = (i % side, i / side);
                let v = |x: u32, z: u32| z * row + x;
                [
                    v(x, z),
                    v(x, z + 1),
                    v(x + 1, z),
                    v(x + 1, z),
                    v(x, z + 1),
                    v(x + 1, z + 1),
                ]
            })
            .collect();
        m.primitives[0].vertex_count = m.vertices.len() as u32;
        m.primitives[0].index_count = m.indices.len() as u32;
        m
    }

    #[test]
    fn the_ladder_is_geometric_down_to_the_floor() {
        // The design's figures: the Fox and the field.
        assert_eq!(ladder(576, MAX_RUNGS), [296, 152, 78, 40]);
        assert_eq!(ladder(512, MAX_RUNGS), [271, 143, 76, 40]);
        // Capped: fewer, longer steps, still ending at the floor.
        assert_eq!(*ladder(6062, 4).last().unwrap(), 40);
        assert_eq!(ladder(6062, 4).len(), 4);
        assert_eq!(ladder(6062, MAX_RUNGS).len(), MAX_RUNGS);
        // Too small for one step of at most KEEP.
        assert!(ladder(50, MAX_RUNGS).is_empty());
        assert_eq!(ladder(54, MAX_RUNGS), [40]);
        assert!(ladder(2, MAX_RUNGS).is_empty());
    }

    #[test]
    fn levels_step_down_to_the_floor_and_their_error_grows() {
        let mut m = field(16);
        let rungs = generate_with(&mut m, MAX_RUNGS);
        m.validate().unwrap();
        let triangles: Vec<usize> = (0..m.levels()).map(|l| m.level_indices(l, 0).len() / 3).collect();
        assert_eq!(triangles[0], 512);
        assert!(m.levels() >= 4, "{triangles:?} {rungs:#?}");
        for w in triangles.windows(2) {
            assert!(w[1] as f32 <= KEEP * w[0] as f32, "{triangles:?}");
        }
        // The last rung is the floor's, within its window.
        let last = *triangles.last().unwrap() as f64;
        assert!(
            last >= WINDOW.0 * T_FLOOR && last <= WINDOW.1 * T_FLOOR,
            "{triangles:?}"
        );
        assert!(m.lods.windows(2).all(|w| w[0].error <= w[1].error));
        // In model units: every level stays within an eighth of the
        // field's 16-unit side.
        assert!(m.lods.iter().all(|l| l.error > 0.0 && l.error < 2.0), "{:?}", m.lods);
        eprintln!(
            "field(16): {triangles:?}, errors {:?}",
            m.lods.iter().map(|l| l.error).collect::<Vec<_>>()
        );
        // The same input, the same levels.
        let mut again = field(16);
        generate_with(&mut again, MAX_RUNGS);
        assert_eq!(again, m);
    }

    #[test]
    fn smooth_levels_share_vertices() {
        let mut m = smooth_field(16);
        let rungs = generate_with(&mut m, MAX_RUNGS);
        m.validate().unwrap();
        assert!(m.levels() >= 4);
        for l in 1..m.levels() {
            let p = m.level_primitive(l, 0);
            let per = p.vertex_count as f32 / (p.index_count / 3) as f32;
            // Unshared corners would be 3 per triangle.
            assert!(per < 1.5, "level {l}: {per} vertices per triangle; {rungs:#?}");
        }
        // Nearly every corner finds its wedge (a few on folds at the
        // unlocked border do not).
        for r in &rungs {
            let level = r.level.as_ref().unwrap();
            assert!(level.fallback * 20 < level.corners, "{r:#?}");
        }
    }

    #[test]
    fn a_level_triangle_takes_its_uvs_from_one_texture_island() {
        // [`smooth_field`] in two texture islands: the left half's UVs
        // near 0, the right half's moved 2 to the right, the seam's
        // vertices split. A triangle across the seam would span 2 in u.
        let side = 16;
        let mut m = smooth_field(side);
        let row = side + 1;
        let mut vertices = m.vertices.clone();
        let mut moved = HashMap::new();
        for t in m.indices.chunks_mut(3) {
            let right = t.iter().any(|&v| v % row > side / 2);
            if !right {
                continue;
            }
            for v in t {
                *v = *moved.entry(*v).or_insert_with(|| {
                    let mut x = vertices[*v as usize];
                    x.uv0[0] += 2.0;
                    vertices.push(x);
                    vertices.len() as u32 - 1
                });
            }
        }
        m.vertices = vertices;
        m.primitives[0].vertex_count = m.vertices.len() as u32;
        let rungs = generate_with(&mut m, MAX_RUNGS);
        m.validate().unwrap();
        assert!(m.levels() >= 4);
        assert!(
            rungs.iter().any(|r| r.level.as_ref().unwrap().off_island > 0),
            "{rungs:#?}"
        );
        for l in 1..m.levels() {
            let p = m.level_primitive(l, 0);
            for t in m.level_indices(l, 0).as_chunks::<3>().0 {
                let u = t.map(|i| m.vertices[(p.first_vertex + i) as usize].uv0[0]);
                let span = u.iter().fold(f32::MIN, |a, &b| a.max(b)) - u.iter().fold(f32::MAX, |a, &b| a.min(b));
                assert!(span < 1.0, "level {l}: a triangle's u from {u:?}");
            }
        }
    }

    #[test]
    fn no_level_triangle_crosses_a_uv_fold() {
        // [`smooth_field`] with its texture mirrored about x = side / 2:
        // the two halves share their UVs and meet at the fold's vertices.
        // A triangle across the fold would take one u at both ends (a
        // smear); only the fold's own vertices may lie on it.
        let side = 16;
        let mut m = smooth_field(side);
        let half = side as f32 / 2.0;
        for v in &mut m.vertices {
            v.uv0[0] = (v.position[0] - half).abs() / side as f32;
        }
        generate_with(&mut m, MAX_RUNGS);
        m.validate().unwrap();
        assert!(m.levels() >= 4, "{} levels", m.levels());
        for l in 1..m.levels() {
            let p = m.level_primitive(l, 0);
            for t in m.level_indices(l, 0).as_chunks::<3>().0 {
                let x = t.map(|i| m.vertices[(p.first_vertex + i) as usize].position[0] - half);
                assert!(
                    x.iter().all(|&x| x <= 0.0) || x.iter().all(|&x| x >= 0.0),
                    "level {l}: a triangle across the fold, x - {half} = {x:?}"
                );
            }
        }
    }

    #[test]
    fn several_primitives_reach_the_floor_without_cracking() {
        // [`smooth_field`] in two primitives: the left half's triangles and
        // the right half's, which take copies of their vertices (a seam at
        // x = side / 2, as between two materials). Every open edge locked,
        // the ladder stopped near the field's 64 border edges.
        let side = 16;
        let m0 = smooth_field(side);
        let half = side as f32 / 2.0;
        let (mut left, mut right) = (Vec::new(), Vec::new());
        for t in m0.indices.chunks(3) {
            let east = t.iter().any(|&v| m0.vertices[v as usize].position[0] > half);
            if east { &mut right } else { &mut left }.extend_from_slice(t);
        }
        let mut copy: HashMap<u32, u32> = HashMap::new();
        let mut vertices = m0.vertices.clone();
        let base = vertices.len() as u32;
        let right: Vec<u32> = right
            .iter()
            .map(|&v| {
                *copy.entry(v).or_insert_with(|| {
                    vertices.push(m0.vertices[v as usize]);
                    vertices.len() as u32 - 1 - base
                })
            })
            .collect();
        let mut m = m0.clone();
        m.materials.push(Material::default());
        m.primitives = vec![
            Primitive {
                vertex_count: base,
                index_count: left.len() as u32,
                ..m0.primitives[0]
            },
            Primitive {
                material: 1,
                first_vertex: base,
                vertex_count: vertices.len() as u32 - base,
                first_index: left.len() as u32,
                index_count: right.len() as u32,
                ..m0.primitives[0]
            },
        ];
        m.indices = left.into_iter().chain(right).collect();
        m.vertices = vertices;
        m.validate().unwrap();
        let rungs = generate_with(&mut m, MAX_RUNGS);
        m.validate().unwrap();
        let triangles = |l: usize| (0..2).map(|p| m.level_indices(l, p).len() / 3).sum::<usize>();
        let last = triangles(m.levels() - 1) as f64;
        assert!(
            last <= WINDOW.1 * T_FLOOR,
            "{} levels, {last} triangles at the last; {rungs:#?}",
            m.levels()
        );
        // No crack: over both primitives' triangles, joined by position,
        // every open edge lies on the field's outer square.
        let outer = |q: [f32; 3]| q[0] == 0.0 || q[2] == 0.0 || q[0] == side as f32 || q[2] == side as f32;
        for l in 1..m.levels() {
            let mut edges: HashMap<([u32; 3], [u32; 3]), i32> = HashMap::new();
            for p in 0..2 {
                let r = m.level_primitive(l, p);
                for t in m.level_indices(l, p).as_chunks::<3>().0 {
                    let q = t.map(|i| m.vertices[(r.first_vertex + i) as usize].position);
                    for k in 0..3 {
                        let (a, b) = (q[k].map(f32::to_bits), q[(k + 1) % 3].map(f32::to_bits));
                        *edges.entry((a.min(b), a.max(b))).or_default() += 1;
                    }
                }
            }
            for ((a, b), n) in edges {
                let (a, b) = (a.map(f32::from_bits), b.map(f32::from_bits));
                assert!(
                    n != 1 || (outer(a) && outer(b)),
                    "level {l}: an open edge {a:?}-{b:?} inside the field"
                );
            }
        }
        // Both sides keep the same seam: the positions on x = side / 2 that
        // one primitive's level draws, the other's draws too.
        for l in 1..m.levels() {
            let seam = |p: usize| -> std::collections::BTreeSet<[u32; 3]> {
                let r = m.level_primitive(l, p);
                m.level_indices(l, p)
                    .iter()
                    .map(|&i| m.vertices[(r.first_vertex + i) as usize].position)
                    .filter(|q| q[0] == half)
                    .map(|q| q.map(f32::to_bits))
                    .collect()
            };
            assert_eq!(seam(0), seam(1), "level {l}: the halves crack apart");
            assert!(!seam(0).is_empty(), "level {l}");
        }
    }

    /// Two triangles over the square [0, side]² in the plane y = `y`.
    fn square(side: f32, y: f32) -> Vec<[Vec3; 3]> {
        let p = |x: f32, z: f32| Vec3::new(x * side, y, z * side);
        vec![
            [p(0.0, 0.0), p(0.0, 1.0), p(1.0, 0.0)],
            [p(1.0, 0.0), p(0.0, 1.0), p(1.0, 1.0)],
        ]
    }

    #[test]
    fn deviation_is_the_farthest_sampled_distance_either_way() {
        // Parallel squares: their gap.
        assert!((deviation(&square(1.0, 0.0), &square(1.0, 0.5), 0.01) - 0.5).abs() < 1e-5);
        // A square and its lower-left quarter: the far corner from the
        // quarter's (one way only), the same in both orders.
        let far = libm::hypotf(0.5, 0.5);
        assert!((deviation(&square(1.0, 0.0), &square(0.5, 0.0), 0.01) - far).abs() < 1e-5);
        assert!((deviation(&square(0.5, 0.0), &square(1.0, 0.0), 0.01) - far).abs() < 1e-5);
        assert!(deviation(&square(1.0, 0.0), &square(1.0, 0.0), 0.01) < 1e-6);
    }

    #[test]
    fn a_mesh_too_small_to_simplify_keeps_one_level() {
        let mut m = field(1);
        generate_with(&mut m, MAX_RUNGS);
        m.validate().unwrap();
        assert_eq!(m.levels(), 1);
    }
}
