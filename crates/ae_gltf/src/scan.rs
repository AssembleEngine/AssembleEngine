//! Levels of detail for a scan ([`crate::Options::scan`]): a still model of
//! a hundred thousand triangles, its every point with a texel of its own.
//!
//! [`crate::lod`] is made for units: a level keeps some of the mesh's
//! vertices with their normals, and only the shape is measured. On a scan
//! that fails. Its normals turn at every crack, so a kept vertex's normal,
//! spread over a triangle a hundred times the size, draws a dark smudge the
//! rock never had, another one at every level (the rocks of 2026-12-19,
//! their full level of 3,000 triangles out of 65,000 among them). So here:
//!
//! * **The shading is the texture's alone.** The scan's normal map is
//!   baked from its tangents' space to the model's, at rest, with the
//!   scan's own vertex normals in it ([`Atlas`]); the material says so
//!   (`Material::object_normals`). Every level reads the same normal at the
//!   same texel, however few triangles carry it. The vertices keep smooth
//!   normals of their own level, for the shadows' offset alone.
//! * **The texture stays where it is.** Every level is simplified from the
//!   whole scan, by two candidates of which the one with the smaller error
//!   is kept: with the UVs in the collapses' cost, in model units, and never
//!   across the edge of a texture island; and, as a scan in many islands
//!   stops well short of a coarse level that way, by the positions alone.
//!   A triangle whose texture then lies off its place (one over two
//!   islands) takes a place inside one of them ([`Scan::wrap`]).
//! * **The error counts the texture.** [`Slide`]: how far the surface's
//!   texels moved, against where the scan has them. A level's error is the
//!   larger of the shape's farthest point and the slide of
//!   [`SLIDE_SHARE`] of its surface, so the renderer's pixels bound both.
//! * The texels no triangle covers take the nearest covered one's value, in
//!   every texture: neither a mip nor a level's chord reads the atlas's
//!   background.

use crate::lod::{self, Distances};
use ae_model::{Layout, Lod, LodPrimitive, Model, Vertex};
use anyhow::{Result, ensure};
use glam::{Mat3, Mat4, Vec2, Vec3, Vec4};
use meshopt::{SimplifyOptions, SimplifyVertex, VertexDataAdapter};
use std::collections::HashMap;

/// The share of a level's surface whose texels moved at most its error.
pub const SLIDE_SHARE: f64 = 0.995;
/// The positions' table is this many texels a side.
const ATLAS: usize = 1024;
/// A sampled point a texel or so of the scan's box's diagonal over this.
const STEP_DIVISOR: f32 = 256.0;
/// What [`Scan::wrap`] tries: so many islands, and their UVs drawn together
/// to these shares of their spread.
const ISLANDS: usize = 3;
const SHRINK: [f32; 4] = [1.0, 0.8, 0.6, 0.3];
/// The candidate across the islands shares few vertices, so it is kept only
/// where it lies this many times closer.
const ACROSS_COST: f32 = 1.25;
/// A level's triangles are at most this many times its target.
const OVER: f64 = 1.25;

/// An RGBA8 image.
#[derive(Clone)]
pub struct Pixels {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
}

/// How far a level's texels moved: over points of its surface, the distance
/// from the point to where the scan has the point's texel.
#[derive(Clone, Copy, Debug, Default)]
pub struct Slide {
    pub rms: f32,
    /// [`SLIDE_SHARE`] of the surface moved at most this far.
    pub most: f32,
    pub max: f32,
}

/// A level's measurements, against the scan.
#[derive(Clone, Debug)]
pub struct Level {
    pub target: usize,
    pub triangles: usize,
    pub vertices: usize,
    /// The candidate by the positions alone.
    pub across: bool,
    /// Triangles that took another place of the texture ([`Scan::wrap`]).
    pub wrapped: usize,
    pub shape: Distances,
    pub slide: Slide,
    pub error: f32,
}

#[derive(Clone, Debug)]
pub struct Report {
    /// The scan's triangles.
    pub triangles: usize,
    /// The share of the covered texels that two faces far apart share.
    pub overlap: f64,
    /// Level 0 first.
    pub levels: Vec<Level>,
}

/// Replaces `model`'s mesh by one of about `triangles` triangles and its
/// ladder of levels, and the pixels of its normal map by normals of the
/// model's space. `images`: the textures' pixels, which the model's own are
/// to be encoded from.
pub fn convert(model: &mut Model, triangles: usize, images: &mut HashMap<u32, Pixels>) -> Result<Report> {
    ensure!(model.clips.is_empty(), "a scan stands still; this model has clips");
    ensure!(
        model.primitives.len() == 1 && model.primitives[0].layout == Layout::Rigid,
        "a scan is one rigid mesh of one material"
    );
    let m = &model.materials[model.primitives[0].material as usize];
    let normal = m.normal_texture.filter(|t| t.uv == 0 && t.transform.is_none());
    let normal = normal.ok_or_else(|| anyhow::anyhow!("a scan needs a normal map, on TEXCOORD_0 as it is"))?;
    let scale = m.normal_scale;
    let mesh = Mesh::new(model);
    let atlas = Atlas::new(&mesh, ATLAS, ATLAS);

    let source = images.get(&normal.texture).expect("the normal map's pixels").clone();
    for (&t, image) in images.iter_mut() {
        let of = Atlas::new(&mesh, image.width, image.height);
        if t == normal.texture {
            *image = of.normals(&mesh, &source, scale);
        }
        of.fill(&mut image.rgba, 4);
    }

    let full = mesh.triangles(&mesh.indices);
    let scan = Scan::new(&mesh, &atlas, &full);
    let mut targets = vec![triangles.min(full.len())];
    targets.extend(lod::ladder(targets[0], lod::MAX_RUNGS));
    let (mut vertices, mut indices) = (Vec::new(), Vec::new());
    let mut levels: Vec<Level> = Vec::new();
    let mut lods: Vec<LodPrimitive> = Vec::new();
    let scan = &scan;
    let made: Vec<_> = std::thread::scope(|s| {
        let made: Vec<_> = targets.iter().map(|&t| s.spawn(move || scan.level(t))).collect();
        made.into_iter().map(|m| m.join().expect("a level")).collect()
    });
    for made in made {
        let Some((corners, mut level)) = made else {
            break;
        };
        let (vs, is) = mesh.level(&corners);
        lods.push(LodPrimitive {
            first_vertex: vertices.len() as u32,
            vertex_count: vs.len() as u32,
            first_index: indices.len() as u32,
            index_count: is.len() as u32,
        });
        level.vertices = vs.len();
        level.error = level.error.max(levels.last().map_or(0.0, |l| l.error));
        levels.push(level);
        vertices.extend(vs);
        indices.extend(is);
    }
    ensure!(!levels.is_empty(), "the scan does not reduce to {triangles} triangles");
    let p = &mut model.primitives[0];
    (p.first_vertex, p.vertex_count) = (lods[0].first_vertex, lods[0].vertex_count);
    (p.first_index, p.index_count) = (lods[0].first_index, lods[0].index_count);
    (model.vertices, model.indices) = (vertices, indices);
    model.lods = lods[1..]
        .iter()
        .zip(&levels[1..])
        .map(|(&p, l)| Lod {
            error: l.error,
            primitives: vec![p],
        })
        .collect();
    let m = &mut model.materials[model.primitives[0].material as usize];
    (m.object_normals, m.normal_scale) = (true, 1.0);
    Ok(Report {
        triangles: full.len(),
        overlap: atlas.overlap,
        levels,
    })
}

/// The scan at rest, in model space, its vertices joined by position and UV.
struct Mesh {
    /// Vertex 0's, for the joint and the colour.
    like: Vertex,
    to_model: Mat4,
    positions: Vec<Vec3>,
    uvs: Vec<Vec2>,
    indices: Vec<u32>,
    /// Per corner of `indices`: the shading frame (normal; tangent, w the
    /// bitangent's sign).
    frames: Vec<(Vec3, Vec4)>,
}

impl Mesh {
    fn new(model: &Model) -> Self {
        let palette = ae_model::pose::rest_palette(model);
        let p = &model.primitives[0];
        let vs = &model.vertices[p.first_vertex as usize..(p.first_vertex + p.vertex_count) as usize];
        let is = &model.indices[p.first_index as usize..(p.first_index + p.index_count) as usize];
        let mut ids: HashMap<[u32; 5], u32> = HashMap::new();
        let (mut positions, mut uvs) = (Vec::new(), Vec::new());
        let of: Vec<u32> = vs
            .iter()
            .map(|v| {
                let ([x, y, z], [s, t]) = (v.position, v.uv0);
                *ids.entry([x, y, z, s, t].map(f32::to_bits)).or_insert_with(|| {
                    positions.push(palette[v.joints[0] as usize].transform_point3(Vec3::from(v.position)));
                    uvs.push(Vec2::from(v.uv0));
                    positions.len() as u32 - 1
                })
            })
            .collect();
        let frame = |v: &Vertex| {
            let m = Mat3::from_mat4(palette[v.joints[0] as usize]);
            let t = Vec4::from(v.tangent);
            (
                (m.inverse().transpose() * Vec3::from(v.normal)).normalize_or_zero(),
                (m * t.truncate()).normalize_or_zero().extend(t.w),
            )
        };
        let (mut indices, mut frames) = (Vec::new(), Vec::new());
        for t in is.as_chunks::<3>().0 {
            let q = t.map(|i| of[i as usize]);
            if q[0] != q[1] && q[1] != q[2] && q[2] != q[0] {
                indices.extend(q);
                frames.extend(t.map(|i| frame(&vs[i as usize])));
            }
        }
        Self {
            like: vs[0],
            to_model: palette[vs[0].joints[0] as usize],
            positions,
            uvs,
            indices,
            frames,
        }
    }

    fn triangles(&self, list: &[u32]) -> Vec<[Vec3; 3]> {
        let at = |t: &[u32; 3]| t.map(|i| self.positions[i as usize]);
        list.as_chunks::<3>().0.iter().map(at).collect()
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        let grow = |(lo, hi): (Vec3, Vec3), p: &Vec3| (lo.min(*p), hi.max(*p));
        self.positions.iter().fold((Vec3::INFINITY, Vec3::NEG_INFINITY), grow)
    }

    /// Model units a unit of UV spans, over the whole surface.
    fn per_uv(&self) -> f32 {
        let (mut area, mut uv) = (0.0f64, 0.0f64);
        for t in self.indices.as_chunks::<3>().0 {
            let [a, b, c] = t.map(|i| self.positions[i as usize]);
            let [s, u, v] = t.map(|i| self.uvs[i as usize]);
            area += (b - a).cross(c - a).length() as f64;
            uv += (u - s).perp_dot(v - s).abs() as f64;
        }
        (area / uv.max(1e-12)).sqrt() as f32
    }

    /// The vertices and triangles of a level of triangles `corners`: smooth
    /// normals of its own triangles, weighed by area, joined across the
    /// islands' edges.
    fn level(&self, corners: &[[Corner; 3]]) -> (Vec<Vertex>, Vec<u32>) {
        let mut normals: HashMap<[u32; 3], Vec3> = HashMap::new();
        for t in corners {
            let [a, b, c] = t.map(|c| c.0);
            let n = (b - a).cross(c - a);
            for c in t {
                *normals.entry(bits(c.0)).or_default() += n;
            }
        }
        let back = self.to_model.inverse();
        let turn = Mat3::from_mat4(self.to_model).transpose();
        let mut ids: HashMap<([u32; 3], [u32; 2]), u32> = HashMap::new();
        let mut vertices = Vec::new();
        let mut indices: Vec<u32> = corners
            .iter()
            .flatten()
            .map(|&(p, uv)| {
                *ids.entry((bits(p), uv.to_array().map(f32::to_bits)))
                    .or_insert_with(|| {
                        vertices.push(Vertex {
                            position: back.transform_point3(p).to_array(),
                            normal: (turn * normals[&bits(p)]).try_normalize().unwrap_or(Vec3::Y).to_array(),
                            tangent: [1.0, 0.0, 0.0, 1.0],
                            uv0: uv.to_array(),
                            uv1: [0.0; 2],
                            ..self.like
                        });
                        vertices.len() as u32 - 1
                    })
            })
            .collect();
        meshopt::optimize_vertex_cache_in_place(&mut indices, vertices.len());
        let vertices = meshopt::optimize_vertex_fetch(&mut indices, &vertices);
        (vertices, indices)
    }
}

/// A level triangle's corner: its position and UV.
type Corner = (Vec3, Vec2);

/// A position's bits, -0 as 0 (as the simplifier joins them).
fn bits(p: Vec3) -> [u32; 3] {
    (p + Vec3::ZERO).to_array().map(f32::to_bits)
}

/// The scan with what its levels are made and measured by.
struct Scan<'a> {
    mesh: &'a Mesh,
    atlas: &'a Atlas,
    full: &'a [[Vec3; 3]],
    grid: lod::Grid<'a>,
    /// Per face its unit normal and its texture island (faces joined through
    /// vertices of equal position and UV), named by one of its faces.
    normals: Vec<Vec3>,
    islands: Vec<u32>,
    /// The vertices' positions, each once, and the faces over them.
    places: Vec<Vec3>,
    joined: Vec<u32>,
    /// The UVs' weight: model units a unit of UV, over the box's longest
    /// side (the simplifier's unit).
    weight: f32,
    /// Between the points the measurements sample.
    step: f32,
}

impl<'a> Scan<'a> {
    fn new(mesh: &'a Mesh, atlas: &'a Atlas, full: &'a [[Vec3; 3]]) -> Self {
        let (lo, hi) = mesh.bounds();
        let mut of_vertex = vec![u32::MAX; mesh.positions.len()];
        let mut islands: Vec<u32> = (0..full.len() as u32).collect();
        for (f, t) in mesh.indices.as_chunks::<3>().0.iter().enumerate() {
            for &i in t {
                let first = &mut of_vertex[i as usize];
                if *first == u32::MAX {
                    *first = f as u32;
                } else {
                    let (a, b) = (lod::root(&mut islands, f as u32), lod::root(&mut islands, *first));
                    islands[a as usize] = b;
                }
            }
        }
        let islands = (0..full.len() as u32).map(|f| lod::root(&mut islands, f)).collect();
        let mut ids: HashMap<[u32; 3], u32> = HashMap::new();
        let mut places = Vec::new();
        let place: Vec<u32> = mesh
            .positions
            .iter()
            .map(|&p| {
                *ids.entry(bits(p)).or_insert_with(|| {
                    places.push(p);
                    places.len() as u32 - 1
                })
            })
            .collect();
        Self {
            mesh,
            atlas,
            full,
            grid: lod::Grid::new(full, lo, hi),
            normals: full.iter().map(|t| facing(*t)).collect(),
            islands,
            places,
            joined: mesh.indices.iter().map(|&i| place[i as usize]).collect(),
            weight: mesh.per_uv() / (hi - lo).max_element(),
            step: (hi - lo).length() / STEP_DIVISOR,
        }
    }

    /// The scan at about `target` triangles: the candidate with the smaller
    /// error (its vertices not counted yet). `None`: none is that small.
    fn level(&self, target: usize) -> Option<(Vec<[Corner; 3]>, Level)> {
        let within = self.simplify(target, false);
        let across = self.simplify(target, true);
        let mut best: Option<(Vec<[Corner; 3]>, Level)> = None;
        for (list, across) in [(within, false), (across, true)] {
            let triangles = list.len() / 3;
            if triangles == 0 || triangles as f64 > target as f64 * OVER {
                continue;
            }
            let mut corners: Vec<[Corner; 3]> = (list.as_chunks::<3>().0.iter())
                .map(|t| {
                    t.map(|i| match across {
                        // Placed by `wrap`.
                        true => (self.places[i as usize], Vec2::NAN),
                        false => (self.mesh.positions[i as usize], self.mesh.uvs[i as usize]),
                    })
                })
                .collect();
            let shape = lod::distances(
                self.full,
                &corners.iter().map(|t| t.map(|c| c.0)).collect::<Vec<_>>(),
                self.step,
            );
            let mut wrapped = 0;
            let mut moved = Vec::new();
            for t in &mut corners {
                let mut m = self.atlas.moved(t, self.step);
                // (NaN, a corner without a UV, is too far.)
                #[allow(clippy::neg_cmp_op_on_partial_ord)]
                if !(farthest(&m) <= shape.max) {
                    let (other, n) = self.wrap(*t);
                    if across || farthest(&n) < farthest(&m) {
                        (*t, m) = (other, n);
                        wrapped += 1;
                    }
                }
                moved.extend(m);
            }
            let slide = Slide::of(moved);
            let error = shape.max.max(slide.most);
            if best.as_ref().is_none_or(|(_, b)| error * ACROSS_COST < b.error) {
                let level = Level {
                    target,
                    triangles,
                    vertices: 0,
                    across,
                    wrapped,
                    shape,
                    slide,
                    error,
                };
                best = Some((corners, level));
            }
        }
        best
    }

    /// The triangle with UVs of one texture island, and how far its texture
    /// then lies off ([`Atlas::moved`]): of the [`ISLANDS`] islands most of
    /// it lies in, each corner's at the island's point nearest it; and, as
    /// the UVs between the corners may still leave an island that is not
    /// convex, drawn together toward the island's point nearest the centre
    /// by each of [`SHRINK`]; the placement whose farthest texel lies
    /// nearest.
    fn wrap(&self, t: [Corner; 3]) -> ([Corner; 3], Vec<(f32, f64)>) {
        let p = t.map(|c| c.0);
        let n = facing(p);
        let near = |q: Vec3, of: &dyn Fn(usize) -> bool| {
            self.grid
                .nearest_where(q, |f| of(f) && self.normals[f].dot(n) >= 0.5)
                .or_else(|| self.grid.nearest_where(q, of))
        };
        let mut votes: Vec<(u32, u32)> = Vec::new();
        const VOTES: usize = 8;
        for i in 0..VOTES {
            for j in 0..VOTES - i {
                let (u, v) = (
                    (i as f32 + 1.0 / 3.0) / VOTES as f32,
                    (j as f32 + 1.0 / 3.0) / VOTES as f32,
                );
                let q = p[0] + (p[1] - p[0]) * u + (p[2] - p[0]) * v;
                let island = self.islands[near(q, &|_| true).expect("a scan has faces").0];
                match votes.iter_mut().find(|v| v.0 == island) {
                    Some(v) => v.1 += 1,
                    None => votes.push((island, 1)),
                }
            }
        }
        votes.sort_by_key(|v| std::cmp::Reverse(v.1));
        let centre = (p[0] + p[1] + p[2]) / 3.0;
        // (The corners, how far each point moved and its weight.)
        #[allow(clippy::type_complexity)]
        let mut best: Option<([Corner; 3], Vec<(f32, f64)>)> = None;
        for &(island, _) in votes.iter().take(ISLANDS) {
            let uv_at = |q: Vec3| {
                let (f, b) = near(q, &|f| self.islands[f] == island).expect("an island has faces");
                let uv = [0, 1, 2].map(|k| self.mesh.uvs[self.mesh.indices[3 * f + k] as usize]);
                uv[0] * b.x + uv[1] * b.y + uv[2] * b.z
            };
            // From a little inside, for the side of a fold it is on.
            let uv = p.map(|q| uv_at(q.lerp(centre, 0.02)));
            let middle = uv_at(centre);
            for s in SHRINK {
                let t = [0, 1, 2].map(|k| (p[k], uv[k].lerp(middle, 1.0 - s)));
                let moved = self.atlas.moved(&t, self.step);
                if best.as_ref().is_none_or(|b| farthest(&moved) < farthest(&b.1)) {
                    best = Some((t, moved));
                }
            }
        }
        best.expect("an island voted for")
    }

    /// About `target` triangles, over `places` (`across`) or the mesh's
    /// vertices.
    fn simplify(&self, target: usize, across: bool) -> Vec<u32> {
        let points = if across { &self.places } else { &self.mesh.positions };
        let bytes = meshopt::typed_to_bytes(points);
        let positions = VertexDataAdapter::new(bytes, 12, 0).expect("positions are 12-byte vertices");
        let options = SimplifyOptions::ErrorAbsolute;
        if across {
            return meshopt::simplify(&self.joined, &positions, target * 3, f32::MAX, options, None);
        }
        let uvs: Vec<f32> = self.mesh.uvs.iter().flat_map(|u| u.to_array()).collect();
        meshopt::simplify_with_attributes_and_locks(
            &self.mesh.indices,
            &positions,
            &uvs,
            &[self.weight; 2],
            8,
            &vec![SimplifyVertex::empty(); points.len()],
            target * 3,
            f32::MAX,
            options,
            None,
        )
    }
}

/// The triangle's unit normal.
fn facing([a, b, c]: [Vec3; 3]) -> Vec3 {
    (b - a).cross(c - a).normalize_or_zero()
}

fn farthest(moved: &[(f32, f64)]) -> f32 {
    // A NaN (a corner without a UV) is the farthest.
    moved.iter().fold(0.0, |a, m| if m.0 <= a { a } else { m.0 })
}

/// Which point of the scan each texel of a texture shows.
struct Atlas {
    width: usize,
    height: usize,
    /// Per texel: the face (`u32::MAX`: none) and the barycentric of its
    /// centre.
    texels: Vec<(u32, Vec3)>,
    /// Per texel: the covered one nearest (itself, if covered).
    nearest: Vec<u32>,
    /// The scan's points of `texels`, filled.
    points: Vec<Vec3>,
    overlap: f64,
}

impl Atlas {
    fn new(mesh: &Mesh, width: usize, height: usize) -> Self {
        let size = Vec2::new(width as f32, height as f32);
        let mut texels = vec![(u32::MAX, Vec3::ZERO); width * height];
        let point = |f: u32, b: Vec3| {
            let t = &mesh.indices[3 * f as usize..][..3];
            let [x, y, z] = [0, 1, 2].map(|k| mesh.positions[t[k] as usize]);
            x * b.x + y * b.y + z * b.z
        };
        let (lo, hi) = mesh.bounds();
        let far = (hi - lo).length() * 0.02;
        let mut twice = 0usize;
        for (f, t) in mesh.indices.as_chunks::<3>().0.iter().enumerate() {
            // Texel centres at whole numbers.
            let [a, b, c] = t.map(|i| mesh.uvs[i as usize] * size - 0.5);
            let area = (b - a).perp_dot(c - a);
            if area == 0.0 {
                continue;
            }
            let (from, to) = (a.min(b).min(c).ceil(), a.max(b).max(c).floor());
            for y in from.y as i64..=to.y as i64 {
                for x in from.x as i64..=to.x as i64 {
                    let p = Vec2::new(x as f32, y as f32);
                    let v = (p - a).perp_dot(c - a) / area;
                    let w = (b - a).perp_dot(p - a) / area;
                    let bary = Vec3::new(1.0 - v - w, v, w);
                    if bary.min_element() < -1e-5 {
                        continue;
                    }
                    let (x, y) = (
                        x.rem_euclid(width as i64) as usize,
                        y.rem_euclid(height as i64) as usize,
                    );
                    let texel = &mut texels[y * width + x];
                    if texel.0 == u32::MAX {
                        *texel = (f as u32, bary);
                    } else if point(texel.0, texel.1).distance(point(f as u32, bary)) > far {
                        twice += 1;
                    }
                }
            }
        }
        // Outward from the covered texels, a ring at a time.
        let mut nearest: Vec<u32> = (0..texels.len() as u32)
            .map(|i| if texels[i as usize].0 == u32::MAX { u32::MAX } else { i })
            .collect();
        let mut ring: Vec<u32> = nearest.iter().copied().filter(|&i| i != u32::MAX).collect();
        let covered = ring.len();
        while !ring.is_empty() {
            let mut next = Vec::new();
            for &i in &ring {
                let (x, y) = (i as usize % width, i as usize / width);
                for (dx, dy) in [(1, 0), (width - 1, 0), (0, 1), (0, height - 1)] {
                    let j = (y + dy) % height * width + (x + dx) % width;
                    if nearest[j] == u32::MAX {
                        nearest[j] = nearest[i as usize];
                        next.push(j as u32);
                    }
                }
            }
            ring = next;
        }
        let points = if covered == 0 {
            vec![Vec3::ZERO; texels.len()]
        } else {
            nearest
                .iter()
                .map(|&n| point(texels[n as usize].0, texels[n as usize].1))
                .collect()
        };
        Self {
            width,
            height,
            texels,
            nearest,
            points,
            overlap: twice as f64 / covered.max(1) as f64,
        }
    }

    /// Gives every uncovered texel (`n` bytes each) the nearest covered one's.
    fn fill(&self, bytes: &mut [u8], n: usize) {
        for (i, &from) in self.nearest.iter().enumerate() {
            if from != u32::MAX && from as usize != i {
                bytes.copy_within(from as usize * n..(from as usize + 1) * n, i * n);
            }
        }
    }

    /// The scan's shading normals in the model's space: the normal map
    /// `from` (its x and y times `scale`) in the frame of the face each
    /// texel shows, as the shader builds it.
    fn normals(&self, mesh: &Mesh, from: &Pixels, scale: f32) -> Pixels {
        let mut rgba = vec![255; from.rgba.len()];
        for (i, &(f, b)) in self.texels.iter().enumerate() {
            if f == u32::MAX {
                continue;
            }
            let c = &mesh.frames[3 * f as usize..][..3];
            let n = (c[0].0 * b.x + c[1].0 * b.y + c[2].0 * b.z).normalize_or_zero();
            let t = c[0].1.truncate() * b.x + c[1].1.truncate() * b.y + c[2].1.truncate() * b.z;
            let t = (t - n * n.dot(t)).normalize_or_zero();
            let texel = [0, 1, 2].map(|k| from.rgba[4 * i + k] as f32 / 255.0 * 2.0 - 1.0);
            let bitangent = n.cross(t) * c[0].1.w;
            let d = (t * texel[0] * scale + bitangent * texel[1] * scale + n * texel[2]).normalize_or_zero();
            for (k, v) in d.to_array().into_iter().enumerate() {
                rgba[4 * i + k] = ((v * 0.5 + 0.5) * 255.0).round() as u8;
            }
        }
        Pixels { rgba, ..*from }
    }

    /// Over points of the triangle about `step` apart: how far each lies
    /// from where the scan has its texel, and its weight (its share of the
    /// triangle's area).
    fn moved(&self, t: &[Corner; 3], step: f32) -> Vec<(f32, f64)> {
        let [p, q, r] = t.map(|c| c.0);
        let uv = t.map(|c| c.1);
        let n = lod::samples(&[p, q, r], step);
        let w = (q - p).cross(r - p).length() as f64 / ((n + 1) * (n + 2) / 2) as f64;
        let mut moved = Vec::new();
        for i in 0..=n {
            for j in 0..=n - i {
                let (u, v) = (i as f32 / n as f32, j as f32 / n as f32);
                let at = p + (q - p) * u + (r - p) * v;
                let texel = uv[0] + (uv[1] - uv[0]) * u + (uv[2] - uv[0]) * v;
                if texel.is_nan() {
                    return vec![(f32::INFINITY, w)];
                }
                let x = (texel.x * self.width as f32).floor() as i64;
                let y = (texel.y * self.height as f32).floor() as i64;
                let x = x.rem_euclid(self.width as i64) as usize;
                let y = y.rem_euclid(self.height as i64) as usize;
                moved.push((at.distance(self.points[y * self.width + x]), w));
            }
        }
        moved
    }
}

impl Slide {
    /// Of points' distances and weights.
    fn of(mut moved: Vec<(f32, f64)>) -> Self {
        moved.sort_by(|a, b| a.0.total_cmp(&b.0));
        let whole: f64 = moved.iter().map(|m| m.1).sum();
        let mut sum = 0.0;
        let most = moved.iter().find(|m| {
            sum += m.1;
            sum >= whole * SLIDE_SHARE
        });
        let sq: f64 = moved.iter().map(|m| m.1 * (m.0 as f64 * m.0 as f64)).sum();
        Slide {
            rms: (sq / whole.max(1e-30)).sqrt() as f32,
            most: most.map_or(0.0, |m| m.0),
            max: moved.last().map_or(0.0, |m| m.0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ae_model::{Bone, Joint, Material, Primitive, Sampler, TextureRef};

    const SIDE: u32 = 48;

    /// A dome of `SIDE` x `SIDE` quads over the unit square in two texture
    /// islands (split at x = 1/2, a gap between them), its vertices' normals
    /// turned about at random as a scan's are in its cracks, on a root bone
    /// turned a quarter about y; a flat normal map.
    fn scan() -> (Model, HashMap<u32, Pixels>) {
        let arch = |t: f32| 1.0 - (2.0 * t - 1.0) * (2.0 * t - 1.0);
        let height = |x: f32, z: f32| 0.3 * arch(x) * arch(z);
        let (mut vertices, mut indices) = (Vec::new(), Vec::new());
        for half in 0..2 {
            let base = vertices.len() as u32;
            let columns = SIDE / 2 + 1;
            for j in 0..=SIDE {
                for i in 0..columns {
                    let x = (i + half * SIDE / 2) as f32 / SIDE as f32;
                    let z = j as f32 / SIDE as f32;
                    let r = ((i * 31 + j * 17 + half * 7) % 13) as f32 / 13.0 * std::f32::consts::TAU;
                    let n = Vec3::new(0.8 * libm::cosf(r), 0.6, 0.8 * libm::sinf(r)).normalize();
                    vertices.push(Vertex {
                        position: [x, height(x, z), z],
                        normal: n.to_array(),
                        tangent: n.cross(Vec3::Z).normalize().extend(1.0).to_array(),
                        uv0: [0.9 * x + 0.02 + 0.06 * half as f32, 0.9 * z + 0.05],
                        color: [65535; 4],
                        weights: [65535, 0, 0, 0],
                        ..Vertex::default()
                    });
                }
            }
            for j in 0..SIDE {
                for i in 0..columns - 1 {
                    let v = base + j * columns + i;
                    indices.extend([v, v + columns, v + 1, v + 1, v + columns, v + columns + 1]);
                }
            }
        }
        let rest = Mat4::from_rotation_y(std::f32::consts::FRAC_PI_2);
        let model = Model {
            bones: vec![Bone {
                name: "root".into(),
                parent: None,
                rest: rest.to_cols_array(),
                translation: [0.0; 3],
                rotation: rest.to_scale_rotation_translation().1.to_array(),
                scale: [1.0; 3],
            }],
            joints: vec![Joint {
                bone: 0,
                inverse_bind: Mat4::IDENTITY.to_cols_array(),
            }],
            primitives: vec![Primitive {
                material: 0,
                layout: Layout::Rigid,
                first_vertex: 0,
                vertex_count: vertices.len() as u32,
                first_index: 0,
                index_count: indices.len() as u32,
            }],
            materials: vec![Material {
                normal_texture: Some(TextureRef {
                    texture: 0,
                    uv: 0,
                    sampler: Sampler::default(),
                    transform: None,
                }),
                ..Material::default()
            }],
            vertices,
            indices,
            ..Model::default()
        };
        let flat = Pixels {
            width: 256,
            height: 256,
            rgba: [128, 128, 255, 255].repeat(256 * 256),
        };
        (model, HashMap::from([(0, flat)]))
    }

    /// The baked normal at `uv`.
    fn baked(image: &Pixels, uv: Vec2) -> Vec3 {
        let x = (uv.x * image.width as f32) as usize;
        let y = (uv.y * image.height as f32) as usize;
        let p = &image.rgba[4 * (y * image.width + x)..];
        (Vec3::new(p[0] as f32, p[1] as f32, p[2] as f32) / 255.0 * 2.0 - 1.0).normalize()
    }

    #[test]
    fn the_scans_normals_move_to_the_texture_in_the_models_space() {
        let (mut model, mut images) = scan();
        let before = model.clone();
        convert(&mut model, 400, &mut images).unwrap();
        assert!(model.materials[0].object_normals);
        let turn = Mat3::from_mat4(Mat4::from_cols_array(&before.bones[0].rest));
        // At every vertex off the islands' edges, the scan's own normal.
        for v in &before.vertices {
            let [x, _, z] = v.position;
            if (x * 2.0).fract() == 0.0 || z.fract() == 0.0 {
                continue;
            }
            let want = turn * Vec3::from(v.normal);
            let got = baked(&images[&0], v.uv0.into());
            // A texel is a fifth of a triangle: its centre lies off the vertex.
            assert!(got.dot(want) > 0.8, "{:?}: {got:?}, not {want:?}", v.position);
        }
    }

    #[test]
    fn every_level_keeps_its_texture_where_the_scan_has_it() {
        let (mut model, mut images) = scan();
        let report = convert(&mut model, 400, &mut images).unwrap();
        assert_eq!(report.triangles, (2 * SIDE * SIDE) as usize);
        assert_eq!(report.overlap, 0.0);
        assert!(model.levels() >= 4, "{report:#?}");
        for (l, r) in report.levels.iter().enumerate() {
            let p = model.level_primitive(l, 0);
            for t in model.level_indices(l, 0).as_chunks::<3>().0 {
                // No triangle in both islands.
                let v = t.map(|i| model.vertices[(p.first_vertex + i) as usize]);
                let left = v.map(|v| v.uv0[0] < 0.5);
                assert!(left[0] == left[1] && left[1] == left[2], "level {l}: {v:?}");
                // Its own smooth normals, not the scan's.
                assert!(v.iter().all(|v| v.normal[1] > 0.5), "level {l}: {v:?}");
            }
            // In model units: the dome is 1 wide and 0.3 high.
            assert!(r.error < 0.15 && r.slide.most <= r.error, "level {l}: {r:?}");
            assert!(l == 0 || model.lods[l - 1].error == r.error);
        }
        // Every texel has a normal, also between and around the islands.
        assert!(images[&0].rgba.chunks(4).all(|p| p != [128, 128, 255, 255]));
    }

    #[test]
    fn a_texture_moved_counts_against_a_level() {
        // The scan against itself: nothing moves. With its UVs turned over:
        // nearly the whole width.
        let (model, _) = scan();
        let mesh = Mesh::new(&model);
        let atlas = Atlas::new(&mesh, ATLAS, ATLAS);
        let slide = |uv: &dyn Fn(Vec2) -> Vec2| {
            let corner = |&i: &u32| (mesh.positions[i as usize], uv(mesh.uvs[i as usize]));
            let faces = mesh.indices.as_chunks::<3>().0.iter();
            Slide::of(
                faces
                    .flat_map(|t| atlas.moved(&t.each_ref().map(corner), 0.01))
                    .collect(),
            )
        };
        let still = slide(&|uv| uv);
        assert!(still.max < 0.01, "{still:?}");
        let moved = slide(&|uv| Vec2::new(uv.x, 1.0 - uv.y));
        assert!(moved.most > 0.8, "{moved:?}");
    }
}
