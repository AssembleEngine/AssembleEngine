//! A model's wreck, made from the model: a dead unit's corpse, a machine's
//! hulk, a rock's rubble, a felled tree.
//!
//! [`wreck`] takes a model and a [`Recipe`] and returns a model that stands
//! still: the same format, drawn at the same size (its footprint is the
//! source's), with no clips or lights. The stages, in order:
//!
//! 1. **Pose.** The model is skinned into one space in the pose it died in
//!    (a clip's last key, some bones bent further), so the wreck does not
//!    pop out of the death animation.
//! 2. **Cut.** Planes cut it ([`cut`]): a level cut and slashes through
//!    everything, then each of the others through the largest shell there
//!    is, so the largest keeps breaking up. A cut through a closed surface
//!    is closed with an interior material.
//! 3. **Divide.** It is divided into parts ([`Split`]), and the recipe's
//!    shares of the surface pick the parts to deform and the parts to break
//!    off ([`parts`]).
//! 4. **Deform.** The picked parts are dented and crumpled; the whole sags
//!    ([`deform`]).
//! 5. **Break.** Each broken part becomes a piece. Where it shared a skin
//!    with its neighbours it is cut free, and both faces of the cut are
//!    closed: flat, or torn ([`Wound`]). Where no cut frees it, it parts
//!    along its edges and the hole and its own open end are closed. Shots
//!    punch holes into the side that took the blow.
//! 6. **Stain.** Soot, bruises and blood go into the vertex colours, and
//!    the materials lose their finish and their lights ([`paint`]).
//! 7. **Settle.** Every piece is laid on the ground, and what is left
//!    standing comes down to it ([`settle`]).
//! 8. **Simplify.** Within the recipe's limit, all that is drawn counted
//!    ([`simplify::fit`]).
//!
//! The result has its full level only: the caller makes the levels of detail
//! (`ae_gltf::lod::generate`, as `ae-tool model wreck` does). The same model,
//! recipe and seed give the same bytes.

use ae_model::pose::{self, Pose};
use ae_model::{
    AlphaMode, Bone, Bounds, Clip, Joint, Key, Layout, Material, Model, Primitive, Track, Vertex, presence,
};
use anyhow::{Result, ensure};
use glam::{Mat4, Quat, Vec3};
use std::collections::{HashMap, HashSet};

pub mod chip;
pub mod cut;
pub mod deform;
pub mod fall;
pub mod flesh;
pub mod mangle;
pub mod mesh;
pub mod paint;
pub mod parts;
pub mod preview;
pub mod recipe;
pub mod refine;
pub mod rng;
pub mod rubble;
pub mod settle;
pub mod shot;
pub mod simplify;
pub mod skin;

pub use cut::Closed;
pub use recipe::{Bones, Interior, Recipe, SUBJECTS, Split, WORKFLOWS, Way, Wound};

use cut::{Cap, Face, Seg};
use flesh::Flesh;
use mesh::{Mesh, unit_or};
use parts::Fate;
use rng::Rng;
use settle::Placement;
use simplify::Care;

/// What [`wreck`] did.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Report {
    /// The clip whose last key was the pose; `None`: the rest pose.
    pub posed: Option<String>,
    /// Bones bent out of it.
    pub bent: u32,
    /// Cut-out shells removed.
    pub stripped: u32,
    pub parts: u32,
    pub deformed: u32,
    /// Parts broken off.
    pub pieces: u32,
    /// The shares of the surface (before the cuts' faces) deformed and
    /// broken off.
    pub deformed_share: f32,
    pub shredded_share: f32,
    pub closed: Closed,
    /// Holes punched, the ways out counted too.
    pub holes: u32,
    /// Chips broken off the edges.
    pub chips: u32,
    /// The full level's triangles, source and wreck.
    pub triangles: (u32, u32),
    /// What the wreck had before it was simplified.
    pub unsimplified: u32,
    pub bones: u32,
    /// How far under its origin the body reaches in the pose, in footprints.
    pub keel: f32,
}

/// The largest share of the surface a bone may carry, with all below it,
/// and still be bent: a limb, not the trunk.
const BEND_MOST: f32 = 0.35;

/// Bends `recipe.bend` of the bones that carry a limb. Returns how many.
fn bend(model: &Model, pose: &mut Pose, recipe: &Recipe) -> u32 {
    if recipe.bend <= 0.0 || recipe.bend_degrees <= 0.0 {
        return 0;
    }
    // Each bone's share of the surface, with its subtree's.
    let palette = pose::palette(model, &pose::globals(model, &pose.locals(model)));
    let mesh = Mesh::bake(model, &palette);
    let mut below = vec![0.0f32; model.bones.len()];
    for t in &mesh.tris {
        below[model.joints[t.joint as usize].bone as usize] += mesh.area(t);
    }
    for b in (1..model.bones.len()).rev() {
        let parent = model.bones[b].parent.unwrap() as usize;
        below[parent] += below[b];
    }
    let mut limbs: Vec<usize> = (1..model.bones.len())
        .filter(|&b| below[b] > 0.0 && below[b] <= BEND_MOST * below[0])
        .collect();
    let mut rng = Rng::new(recipe.seed, 1);
    rng.shuffle(&mut limbs);
    let count = (recipe.bend * limbs.len() as f32).round() as usize;
    for &b in &limbs[..count] {
        let turn = Quat::from_axis_angle(
            rng.direction(),
            (recipe.bend_degrees * rng.range(0.4, 1.0)).to_radians(),
        );
        pose.rotation[b] = (pose.rotation[b] * turn).normalize();
        pose.animated[b] = true;
    }
    count as u32
}

/// Removes `recipe.strip` of the shells whose every triangle is cut out
/// (alpha-masked or blended). Returns how many.
fn strip(mesh: &mut Mesh, materials: &[Material], recipe: &Recipe) -> u32 {
    if recipe.strip <= 0.0 {
        return 0;
    }
    let shells = mesh.shells();
    let count = shells.iter().max().map_or(0, |m| *m as usize + 1);
    let mut cut_out = vec![true; count];
    for (t, &s) in mesh.tris.iter().zip(&shells) {
        if materials[t.material as usize].alpha == AlphaMode::Opaque {
            cut_out[s as usize] = false;
        }
    }
    let mut rng = Rng::new(recipe.seed, 2);
    let gone: Vec<bool> = cut_out.iter().map(|&c| rng.unit() < recipe.strip && c).collect();
    let mut shell = shells.iter();
    mesh.tris.retain(|_| !gone[*shell.next().unwrap() as usize]);
    gone.iter().filter(|g| **g).count() as u32
}

/// The box of the mesh's triangles.
fn extent(mesh: &Mesh) -> (Vec3, Vec3) {
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    for t in &mesh.tris {
        for p in mesh.corners(t) {
            (lo, hi) = (lo.min(p), hi.max(p));
        }
    }
    (lo, hi)
}

/// The edges no other triangle shares, to close.
fn openings(mesh: &Mesh) -> Vec<Seg> {
    let weld = |v: u32| mesh.weld[v as usize];
    let ends = |t: &mesh::Tri| [0, 1, 2].map(|k| (weld(t.v[k]), weld(t.v[(k + 1) % 3])));
    let edges: HashSet<(u32, u32)> = mesh.tris.iter().flat_map(ends).collect();
    mesh.tris
        .iter()
        .flat_map(|t| ends(t).map(|e| (e, *t)))
        .filter(|((a, b), _)| !edges.contains(&(*b, *a)))
        .map(|((a, b), like)| Seg { from: b, to: a, like })
        .collect()
}

/// Gives every piece its own vertices and welds where it shared them with
/// another, and returns the edges that opens: on each side, the reverse of
/// every edge whose neighbour went to another piece.
fn separate(mesh: &mut Mesh) -> Vec<Seg> {
    let before = mesh.weld.clone();
    let mut edges: HashMap<(u32, u32), u32> = HashMap::new();
    for t in &mesh.tris {
        let w = t.v.map(|v| before[v as usize]);
        for k in 0..3 {
            edges.entry((w[k], w[(k + 1) % 3])).or_insert(t.piece);
        }
    }
    let mut weld_owner: Vec<Option<u32>> = vec![None; mesh.welds as usize];
    let mut vertex_owner: Vec<Option<u32>> = vec![None; mesh.vertices.len()];
    let mut welds: HashMap<(u32, u32), u32> = HashMap::new();
    let mut vertices: HashMap<(u32, u32), u32> = HashMap::new();
    let mut segs = Vec::new();
    for i in 0..mesh.tris.len() {
        let t = mesh.tris[i];
        let old = t.v.map(|v| before[v as usize]);
        let (mut v, mut w) = (t.v, old);
        for k in 0..3 {
            w[k] = match *weld_owner[old[k] as usize].get_or_insert(t.piece) {
                p if p == t.piece => old[k],
                _ => *welds.entry((old[k], t.piece)).or_insert_with(|| mesh.new_weld()),
            };
            v[k] = match *vertex_owner[t.v[k] as usize].get_or_insert(t.piece) {
                p if p == t.piece => t.v[k],
                _ => *vertices.entry((t.v[k], t.piece)).or_insert_with(|| {
                    let copy = mesh.vertices[t.v[k] as usize];
                    mesh.vertices.push(copy);
                    mesh.weld.push(0);
                    mesh.vertices.len() as u32 - 1
                }),
            };
            mesh.weld[v[k] as usize] = w[k];
        }
        mesh.tris[i].v = v;
        for k in 0..3 {
            let next = (k + 1) % 3;
            if edges.get(&(old[next], old[k])).is_some_and(|&p| p != t.piece) {
                segs.push(Seg {
                    from: w[next],
                    to: w[k],
                    like: mesh.tris[i],
                });
            }
        }
    }
    segs
}

/// How far from a ring's middle a severing cut may run, in the ring's
/// radii.
const SEVER_REACH: f32 = 2.5;
/// How far a part must stand off its ring, in the ring's radii, to come
/// off: less, and it is a patch of the skin, which would come off as a flat
/// flake.
const SEVER_FLAT: f32 = 0.8;
/// The largest share of a part that may be left on the far side of its
/// severing cuts and still be given up to the body.
const SEVER_REST: f32 = 0.3;

/// Cuts each part that is to be broken off free of the skin it shares with
/// its neighbours, with a plane (strayed from, when the wound is torn): a
/// limb comes off at a face of its own, not along the line where one
/// joint's triangles meet the next's.
///
/// The line where the part's triangles meet another part's forms rings. Each
/// ring gives a plane (through its middle, facing as the ring lies), and the
/// plane cuts the skin along the line it draws across it from the ring; a
/// line that runs further than [`SEVER_REACH`] is left uncut. What then
/// hangs together with most of the part is the part; the strip of it left on
/// the body's side becomes the body's. A part the cuts did not free (a ring
/// too bent for one plane) keeps its triangles, and [`separate`] parts it
/// along their edges.
fn sever(mesh: &mut Mesh, fates: &mut [Fate], recipe: &Recipe, cap: Option<Cap>, marks: &mut Vec<Vec3>) -> Closed {
    let mut closed = Closed::default();
    for part in 0..fates.len() as u32 {
        if fates[part as usize] != Fate::Shredded {
            continue;
        }
        let weld = |mesh: &Mesh, t: &mesh::Tri, k: usize| mesh.weld[t.v[k % 3] as usize];
        let mut owner: HashMap<(u32, u32), u32> = HashMap::new();
        for t in &mesh.tris {
            for k in 0..3 {
                owner.entry((weld(mesh, t, k), weld(mesh, t, k + 1))).or_insert(t.part);
            }
        }
        let mut segs = Vec::new();
        for t in mesh.tris.iter().filter(|t| t.part == part) {
            for k in 0..3 {
                let (a, b) = (weld(mesh, t, k), weld(mesh, t, k + 1));
                if owner.get(&(b, a)).is_some_and(|&other| other != part) {
                    segs.push(Seg {
                        from: a,
                        to: b,
                        like: *t,
                    });
                }
            }
        }
        let (rings, _) = cut::rings(&segs);
        // Each ring's plane: its middle, the way it faces, its radius.
        let at = mesh.weld_positions();
        let planes: Vec<Option<(Vec3, Vec3, f32)>> = rings
            .iter()
            .map(|ring| {
                let points: Vec<Vec3> = ring.iter().map(|&i| at[segs[i].from as usize]).collect();
                let middle = points.iter().fold(Vec3::ZERO, |s, p| s + *p) / points.len() as f32;
                let newell = (0..points.len()).fold(Vec3::ZERO, |n, i| {
                    n + (points[i] - middle).cross(points[(i + 1) % points.len()] - middle)
                });
                let normal = newell.normalize_or_zero();
                let radius = points.iter().fold(0.0f32, |r, p| r.max((*p - middle).length()));
                (ring.len() >= 3 && normal != Vec3::ZERO).then_some((middle, normal, radius))
            })
            .collect();
        // A patch of skin is no limb: a part that stands less far off its
        // widest ring than [`SEVER_FLAT`] of the ring's radius stays on.
        let widest = planes.iter().flatten().max_by(|a, b| a.2.total_cmp(&b.2));
        if let Some(&(middle, normal, radius)) = widest {
            let depth = mesh.tris.iter().filter(|t| t.part == part).fold(0.0f32, |d, t| {
                mesh.corners(t)
                    .iter()
                    .fold(d, |d, p| d.max(normal.dot(*p - middle).abs()))
            });
            if depth < SEVER_FLAT * radius {
                fates[part as usize] = Fate::Kept;
                continue;
            }
        }
        let mut cuts = 0u64;
        for (ring, plane) in rings.iter().zip(&planes) {
            let Some((middle, normal, radius)) = *plane else {
                continue;
            };
            let reach = SEVER_REACH * radius;
            // The triangles to cut: the plane's line across the skin,
            // followed from the ring through every edge it crosses. A
            // triangle is cut with all that share its crossed edges, or the
            // cut would end at an edge its neighbour still has whole.
            // A torn cut strays from the plane by a third of the ring's
            // radius, wandering over about that radius.
            let seed = recipe.seed ^ ((part as u64) << 20) ^ cuts;
            let (rough, face) = match recipe.wound {
                Wound::Cut => (None, Face::Flat),
                Wound::Torn => (Some((0.3 * radius, radius, seed)), Face::Torn(seed)),
            };
            let value = cut::plane_values(mesh, normal, normal.dot(middle), rough);
            let positive: Vec<bool> = value.iter().map(|v| *v >= 0.0).collect();
            let crossed = |mesh: &Mesh, t: &mesh::Tri, k: usize| {
                positive[weld(mesh, t, k) as usize] != positive[weld(mesh, t, k + 1) as usize]
            };
            let pair = |a: u32, b: u32| (a.min(b), a.max(b));
            let mut sharing: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
            let mut on_ring = vec![false; mesh.welds as usize];
            for &i in ring {
                on_ring[segs[i].from as usize] = true;
            }
            let mut queue = Vec::new();
            let mut only = vec![false; mesh.tris.len()];
            for (i, t) in mesh.tris.iter().enumerate() {
                let mut crosses = false;
                for k in 0..3 {
                    sharing
                        .entry(pair(weld(mesh, t, k), weld(mesh, t, k + 1)))
                        .or_default()
                        .push(i as u32);
                    crosses |= crossed(mesh, t, k);
                }
                if crosses && (0..3).any(|k| on_ring[weld(mesh, t, k) as usize]) {
                    only[i] = true;
                    queue.push(i as u32);
                }
            }
            let mut near = true;
            while let Some(i) = queue.pop() {
                let t = mesh.tris[i as usize];
                let [a, b, c] = mesh.corners(&t);
                near &= ((a + b + c) / 3.0 - middle).length() <= reach;
                for k in (0..3).filter(|&k| crossed(mesh, &t, k)) {
                    for &n in &sharing[&pair(weld(mesh, &t, k), weld(mesh, &t, k + 1))] {
                        if !std::mem::replace(&mut only[n as usize], true) {
                            queue.push(n);
                        }
                    }
                }
            }
            // A line that wanders off the ring is not this limb's alone.
            if !near {
                continue;
            }
            closed += cut::slice(mesh, &value, Some(&only), 0, cap, face, marks);
            cuts += 1;
        }
        if cuts == 0 {
            continue;
        }
        // What hangs together now: a shell that is mostly the part's is the
        // part; the part's strip in another shell goes to that shell's
        // largest part.
        let shells = mesh.shells();
        let count = shells.iter().max().map_or(0, |m| *m as usize + 1);
        let (mut all, mut ours) = (vec![0.0f32; count], vec![0.0f32; count]);
        let mut others: Vec<HashMap<u32, f32>> = vec![HashMap::new(); count];
        for (t, &s) in mesh.tris.iter().zip(&shells) {
            let area = mesh.area(t);
            all[s as usize] += area;
            if t.part == part {
                ours[s as usize] += area;
            } else {
                *others[s as usize].entry(t.part).or_default() += area;
            }
        }
        let whole: f32 = ours.iter().sum();
        let host: Vec<Option<u32>> = others
            .iter()
            .map(|o| {
                let mut o: Vec<(u32, f32)> = o.iter().map(|(p, a)| (*p, *a)).collect();
                o.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                o.first().map(|x| x.0)
            })
            .collect();
        for (i, &s) in shells.iter().enumerate() {
            let s = s as usize;
            if ours[s] > 0.5 * all[s] {
                mesh.tris[i].part = part;
            } else if mesh.tris[i].part == part && ours[s] < SEVER_REST * whole {
                mesh.tris[i].part = host[s].unwrap_or(part);
            }
        }
    }
    closed
}

/// The share of the limit on a wreck's triangles that its cables may take.
const CABLES: f32 = 0.12;

const IDENTITY: [f32; 16] = [
    1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
];

/// A piece's bone at rest where its `foot` is (the middle of the piece where
/// it lies, at its lowest point), and its joint's inverse bind, which takes
/// the piece's vertices from the pose to the foot's frame: at rest each lies
/// as `at` lays it, and a client that moves the bone moves the piece about
/// its foot (Skirmish fits each to the ground under it).
fn foot_bone(name: &str, at: &Placement, foot: Vec3) -> (Bone, [f32; 16]) {
    let bone = Bone {
        name: name.into(),
        parent: Some(0),
        rest: Mat4::from_translation(foot).to_cols_array(),
        translation: foot.to_array(),
        rotation: Quat::IDENTITY.to_array(),
        scale: [1.0; 3],
    };
    (bone, (Mat4::from_translation(-foot) * at.matrix()).to_cols_array())
}

fn bone(name: &str, parent: Option<u32>, at: &Placement) -> Bone {
    Bone {
        name: name.into(),
        parent,
        rest: at.matrix().to_cols_array(),
        translation: at.translation.to_array(),
        rotation: at.rotation.to_array(),
        scale: [1.0; 3],
    }
}

/// The box of the model's vertices at its rest pose.
pub fn rest_bounds(model: &Model) -> Bounds {
    let palette = pose::rest_palette(model);
    let (mut min, mut max) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
    for v in &model.vertices {
        let p = pose::skin(v, &palette);
        (min, max) = (min.min(p), max.max(p));
    }
    Bounds {
        min: min.to_array(),
        max: max.to_array(),
    }
}

/// How many keys a `Break` track has.
const BREAK_KEYS: usize = 12;
/// How high a piece of the `Break` is thrown over its flight's own arc, in
/// footprints, at least and at most (each piece its own).
const BREAK_THROW: [f32; 2] = [0.5, 1.1];
/// How high the body jolts in the `Break`, in footprints.
const BREAK_JOLT: f32 = 0.12;

/// The `Break` clip: every bone from where the pose had it to where it
/// lies, thrown. A piece's centre flies a high arc (higher than its flight
/// needs) while the piece tumbles a whole turn about its own axis on top of
/// the turn it lies by; the body jolts up and comes down. `places`: a bone,
/// its piece's placement, centre and foot (where the bone rests,
/// [`foot_bone`]); `size` the model's footprint. A gentle one (`throw` under a
/// half, [`Recipe::break_throw`]) slows down as it lands, and no piece
/// tumbles. It starts `lift` over the pose.
fn break_clip(
    model: &mut Model,
    places: &[(u32, Placement, Vec3, Vec3)],
    (seconds, hard, lift): (f32, f32, f32),
    size: f32,
) {
    let gentle = hard < 0.5;
    let mut tracks = Vec::new();
    for &(bone, at, centre, foot) in places {
        // The piece's vertices are the pose's; its bone's is the foot's.
        let from_bone = at.matrix().inverse() * Mat4::from_translation(foot);
        let offset = model.keys.len() as u64;
        // The short way round.
        let turn = if at.rotation.w < 0.0 { -at.rotation } else { at.rotation };
        let lands = at.apply(centre);
        let flight = Vec3::new(lands.x - centre.x, 0.0, lands.z - centre.z).length();
        // Each piece its own throw and axis, from its bone.
        let share = ((bone as f32 * 0.618_034).fract() + 0.5).fract();
        let (arc, tumbles) = if bone == 1 {
            (BREAK_JOLT * hard * size, false)
        } else {
            let throw = BREAK_THROW[0] + (BREAK_THROW[1] - BREAK_THROW[0]) * share;
            ((0.5 * flight + throw * size) * hard, !gentle)
        };
        let angle = bone as f32 * 2.399_963;
        let axis = Vec3::new(libm::cosf(angle), 0.35, libm::sinf(angle)).normalize();
        for k in 0..BREAK_KEYS {
            let at_time = k as f32 / (BREAK_KEYS - 1) as f32;
            let s = if gentle {
                1.0 - (1.0 - at_time) * (1.0 - at_time)
            } else {
                at_time
            };
            // A whole turn: it ends where it lies.
            let spin = if tumbles {
                Quat::from_axis_angle(axis, std::f32::consts::TAU * s)
            } else {
                Quat::IDENTITY
            };
            let rotation = Quat::IDENTITY.slerp(turn, s) * spin;
            let flown = centre.lerp(lands, s) + Vec3::Y * (arc * 4.0 * s * (1.0 - s) + lift * (1.0 - s));
            let moved = Mat4::from_rotation_translation(rotation, flown - rotation * centre) * from_bone;
            let (_, rotation, position) = moved.to_scale_rotation_translation();
            model.keys.push(Key {
                position: position.to_array(),
                time: seconds * at_time,
                rotation: rotation.normalize().to_array(),
                scale: [1.0; 3],
                flags: 0,
            });
        }
        tracks.push(Track {
            bone,
            presence: presence::T | presence::R,
            keys: ae_model::Range {
                offset,
                len: BREAK_KEYS as u64,
            },
        });
    }
    model.clips.push(Clip {
        name: "Break".into(),
        duration: seconds,
        tracks,
    });
}

/// The wreck as a model: one rigid primitive per material.
fn emit(
    source: &Model,
    mesh: &Mesh,
    materials: Vec<Material>,
    placements: &[Placement],
    areas: &[f32],
    centres: &[Vec3],
    recipe: &Recipe,
) -> Model {
    let mut model = Model {
        bones: vec![bone("wreck", None, &Placement::STAY)],
        joints: vec![Joint {
            bone: 0,
            inverse_bind: IDENTITY,
        }],
        footprint: Some(source.footprint()),
        ..Model::default()
    };
    // Per piece: its joint, and what its vertices are moved by.
    let mut pieces: Vec<(u16, Mat4)> = placements.iter().map(|p| (0, p.matrix())).collect();
    if recipe.bones == Bones::Pieces {
        // The largest pieces get the bones.
        let mut order: Vec<usize> = (1..placements.len()).collect();
        order.sort_by(|&a, &b| areas[b].total_cmp(&areas[a]).then(a.cmp(&b)));
        let mut boned = vec![false; placements.len()];
        boned[0] = true;
        for &p in order.iter().take(recipe.max_pieces as usize) {
            boned[p] = true;
        }
        let body = placements[0].matrix().inverse();
        let low = lowest(mesh, placements);
        let mut places = Vec::new();
        for (p, at) in placements.iter().enumerate() {
            if !boned[p] {
                pieces[p] = (1, body * at.matrix());
                continue;
            }
            let index = model.bones.len() as u32;
            let name = if p == 0 { "body".into() } else { format!("piece.{p}") };
            let middle = at.apply(centres[p]);
            let foot = Vec3::new(middle.x, if low[p].is_finite() { low[p] } else { middle.y }, middle.z);
            let (bone, inverse_bind) = foot_bone(&name, at, foot);
            model.bones.push(bone);
            model.joints.push(Joint {
                bone: index,
                inverse_bind,
            });
            pieces[p] = (index as u16, Mat4::IDENTITY);
            places.push((index, *at, centres[p], foot));
        }
        if recipe.break_seconds > 0.0 {
            let lift = if recipe.afloat { keel(mesh) } else { 0.0 };
            let how = (recipe.break_seconds, recipe.break_throw, lift);
            break_clip(&mut model, &places, how, source.footprint());
        }
    }

    // The materials in use, and their textures.
    let mut material_ids: Vec<Option<u32>> = vec![None; materials.len()];
    let mut used: Vec<u32> = mesh
        .tris
        .iter()
        .filter(|t| mesh.facing(t).length_squared() > 0.0)
        .map(|t| t.material)
        .collect();
    used.sort_unstable();
    used.dedup();
    let mut texture_ids: Vec<Option<u32>> = vec![None; source.textures.len()];
    for &m in &used {
        material_ids[m as usize] = Some(model.materials.len() as u32);
        let mut material = materials[m as usize].clone();
        let slots = [
            &mut material.base_color_texture,
            &mut material.metallic_roughness_texture,
            &mut material.normal_texture,
            &mut material.occlusion_texture,
            &mut material.emissive_texture,
        ];
        for r in slots.into_iter().flatten() {
            let next = model.textures.len() as u32;
            let id = *texture_ids[r.texture as usize].get_or_insert_with(|| {
                model.textures.push(source.textures[r.texture as usize].clone());
                model
                    .texture_names
                    .push(source.texture_names[r.texture as usize].clone());
                next
            });
            r.texture = id;
        }
        model.materials.push(material);
    }

    for &m in &used {
        let (first_vertex, first_index) = (model.vertices.len() as u32, model.indices.len() as u32);
        let mut ids: HashMap<u32, u32> = HashMap::new();
        // A triangle without an area is not drawn: it only held a cut's
        // faces together.
        let drawn = |t: &&mesh::Tri| t.material == m && mesh.facing(t).length_squared() > 0.0;
        for t in mesh.tris.iter().filter(drawn) {
            let (joint, by) = pieces[t.piece as usize];
            for &v in &t.v {
                let next = ids.len() as u32;
                let id = *ids.entry(v).or_insert(next);
                if id == next {
                    let from = &mesh.vertices[v as usize];
                    let tangent = Vec3::new(from.tangent[0], from.tangent[1], from.tangent[2]);
                    let normal = unit_or(by.transform_vector3(Vec3::from(from.normal)), Vec3::Y);
                    let turned = unit_or(by.transform_vector3(tangent), Vec3::X);
                    model.vertices.push(Vertex {
                        position: by.transform_point3(Vec3::from(from.position)).to_array(),
                        normal: normal.to_array(),
                        tangent: [turned.x, turned.y, turned.z, from.tangent[3]],
                        joints: [joint, 0, 0, 0],
                        weights: [65535, 0, 0, 0],
                        ..*from
                    });
                }
                model.indices.push(id);
            }
        }
        model.primitives.push(Primitive {
            material: material_ids[m as usize].unwrap(),
            layout: Layout::Rigid,
            first_vertex,
            vertex_count: model.vertices.len() as u32 - first_vertex,
            first_index,
            index_count: model.indices.len() as u32 - first_index,
        });
    }
    model.bounds = rest_bounds(&model);
    model
}

/// Each triangle's middle once everything has come down.
fn settled(mesh: &Mesh, placements: &[Placement]) -> Vec<Vec3> {
    let middle = |t: &mesh::Tri| mesh.corners(t).iter().fold(Vec3::ZERO, |s, p| s + *p) / 3.0;
    mesh.tris
        .iter()
        .map(|t| placements[t.piece as usize].apply(middle(t)))
        .collect()
}

/// Each piece's lowest point where it lies.
fn lowest(mesh: &Mesh, placements: &[Placement]) -> Vec<f32> {
    let mut low = vec![f32::INFINITY; placements.len()];
    for t in &mesh.tris {
        for p in mesh.corners(t) {
            let low = &mut low[t.piece as usize];
            *low = low.min(placements[t.piece as usize].apply(p).y);
        }
    }
    low
}

/// How far under its origin the body reaches in the pose, in the model's units.
fn keel(mesh: &Mesh) -> f32 {
    let low = mesh.tris.iter().flat_map(|t| mesh.corners(t)).map(|p| p.y);
    (-low.fold(0.0, f32::min)).max(0.0)
}

/// Moves a wreck so that its surface's middle is over the origin, and says where
/// that was (x and z, in footprints): a unit does not die where it stood. Of
/// a wreck of one bone (`Bones::Collapse`).
pub fn centre(model: &mut Model) -> Result<[f32; 2]> {
    ensure!(
        model.clips.is_empty() || model.bones.len() > 1,
        "a wreck of one bone with a clip is not centred"
    );
    let palette = pose::rest_palette(model);
    let (mut sum, mut whole) = (Vec3::ZERO, 0.0f32);
    for p in &model.primitives {
        let of = &model.indices[p.first_index as usize..][..p.index_count as usize];
        for t in of.as_chunks::<3>().0 {
            let [a, b, c] = t.map(|i| pose::skin(&model.vertices[(p.first_vertex + i) as usize], &palette));
            let area = (b - a).cross(c - a).length();
            sum += (a + b + c) / 3.0 * area;
            whole += area;
        }
    }
    let middle = sum / whole.max(f32::MIN_POSITIVE);
    if model.bones.len() == 1 {
        for v in &mut model.vertices {
            v.position[0] -= middle.x;
            v.position[2] -= middle.z;
        }
    } else {
        // The pieces' bones (the root's children) rest at their feet.
        for b in model.bones.iter_mut().filter(|b| b.parent.is_some()) {
            b.translation[0] -= middle.x;
            b.translation[2] -= middle.z;
            b.rest = Mat4::from_translation(Vec3::from(b.translation)).to_cols_array();
        }
        // Their keys (the `Break` clip's) move with them: a key is the bone's
        // local in its parent's frame, as its rest is.
        let moved: Vec<ae_model::Range> = (model.clips.iter())
            .flat_map(|c| &c.tracks)
            .filter(|t| t.bone != 0)
            .map(|t| t.keys)
            .collect();
        for r in moved {
            for k in &mut model.keys[r.offset as usize..][..r.len as usize] {
                k.position[0] -= middle.x;
                k.position[2] -= middle.z;
            }
        }
    }
    model.bounds = rest_bounds(model);
    Ok([middle.x, middle.z].map(|v| v / model.footprint()))
}

/// `source`'s wreck by `recipe`.
pub fn wreck(source: &Model, recipe: &Recipe) -> Result<(Model, Report)> {
    recipe.check()?;
    source.validate()?;
    let mut source = source.clone();
    // A scan's normal map holds the model's normals as it stood. A piece that
    // was turned would be lit from the wrong side, so its own normals shade it.
    for m in source.materials.iter_mut().filter(|m| m.object_normals) {
        (m.object_normals, m.normal_texture) = (false, None);
    }
    source.merge_primitives();
    ensure!(!source.indices.is_empty(), "the model has no triangles");
    let scale = source.footprint();
    let mut report = Report::default();

    // 1. The pose.
    let mut pose = Pose::rest(&source);
    if let Some(clip) = source.clip(&recipe.pose) {
        pose.sample(&source, clip, f32::INFINITY);
        report.posed = Some(recipe.pose.clone());
    }
    report.bent = bend(&source, &mut pose, recipe);
    let palette = pose::palette(&source, &pose::globals(&source, &pose.locals(&source)));
    let mut mesh = Mesh::bake(&source, &palette);
    report.triangles.0 = mesh.tris.len() as u32;
    // What the budget and the limit are shares of.
    let living = match recipe.living {
        0 => report.triangles.0,
        n => n,
    };
    report.stripped = strip(&mut mesh, &source.materials, recipe);
    ensure!(!mesh.tris.is_empty(), "nothing is left of the model");

    let shells = mesh.shells();
    for (t, s) in mesh.tris.iter_mut().zip(shells) {
        t.shell = s;
    }

    // 2. The cuts.
    let mut materials = paint::materials(&source, recipe);
    let interior = materials.len() as u32 - 1;
    let flesh = recipe.interior == Interior::Flesh;
    let cap = recipe.cap.then(|| Cap {
        material: interior,
        flesh: flesh.then(|| Flesh::new(recipe, scale)),
    });
    // A solid thing that falls apart shows its underside: what the model left
    // open is closed first.
    if let Some(cap) = cap.filter(|_| recipe.fall) {
        let open = openings(&mesh);
        report.closed += cut::close(&mut mesh, &open, &cap, &mut Vec::new());
    }
    // The welds of the tears.
    let mut rims = HashSet::new();
    let (lo, hi) = extent(&mesh);
    let middle = (lo + hi) / 2.0;
    let surface = mesh.surface();
    let mut marks = Vec::new();
    let mut rng = Rng::new(recipe.seed, 0);
    let mut bit = 1u32;
    if recipe.chop > 0.0 {
        let normal = (Vec3::Y + rng.heading() * 0.08).normalize();
        let through = Vec3::new(middle.x, lo.y + recipe.chop * (hi.y - lo.y), middle.z);
        report.closed += cut::plane(&mut mesh, normal, normal.dot(through), None, bit, cap, &mut marks);
        bit <<= 1;
    }
    for _ in 0..recipe.slash {
        // Nearer upright than level: a level cut would peel a lying body.
        let normal = rng.direction();
        let normal = unit_or(Vec3::new(normal.x, 0.35 * normal.y, normal.z), Vec3::X);
        let off = Vec3::new(rng.range(-0.2, 0.2), rng.range(-0.2, 0.2), rng.range(-0.2, 0.2));
        let through = middle + off * (hi - lo);
        let seed = recipe.seed ^ ((bit as u64) << 40);
        let size = (hi - lo).max_element();
        let (rough, face) = match recipe.wound {
            Wound::Cut => (None, Face::Flat),
            Wound::Torn => (Some((size / 14.0, size / 3.0, seed)), Face::Torn(seed)),
        };
        let value = cut::plane_values(&mesh, normal, normal.dot(through), rough);
        report.closed += cut::slice(&mut mesh, &value, None, bit, cap, face, &mut marks);
        bit <<= 1;
    }
    for _ in 0..recipe.fracture {
        // The largest shell, cut across its length, near its middle.
        let shells = mesh.shells();
        let mut areas = vec![0.0f32; shells.iter().max().map_or(0, |m| *m as usize + 1)];
        for (t, &s) in mesh.tris.iter().zip(&shells) {
            areas[s as usize] += mesh.area(t);
        }
        let largest = (0..areas.len()).fold(0, |best, s| if areas[s] > areas[best] { s } else { best }) as u32;
        let only: Vec<bool> = shells.iter().map(|&s| s == largest).collect();
        let (mut lo, mut hi) = (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY));
        let mut centre = Vec3::ZERO;
        for t in mesh.tris.iter().zip(&only).filter(|(_, o)| **o).map(|(t, _)| t) {
            let [a, b, c] = mesh.corners(t);
            (lo, hi) = (lo.min(a).min(b).min(c), hi.max(a).max(b).max(c));
            centre += (a + b + c) / 3.0 * mesh.area(t);
        }
        let size = hi - lo;
        let mut along = Vec3::ZERO;
        along[(0..3).fold(0, |best, k| if size[k] > size[best] { k } else { best })] = 1.0;
        let normal = unit_or(along + rng.direction() * 0.7, along);
        let off = Vec3::new(rng.range(-0.15, 0.15), rng.range(-0.15, 0.15), rng.range(-0.15, 0.15));
        let through = centre / areas[largest as usize].max(f32::MIN_POSITIVE) + off * size;
        // A torn cut strays by a fourteenth of the shell's length.
        let seed = recipe.seed ^ ((bit as u64) << 40);
        let (rough, face) = match recipe.wound {
            Wound::Cut => (None, Face::Flat),
            Wound::Torn => (
                Some((size.max_element() / 14.0, size.max_element() / 3.0, seed)),
                Face::Torn(seed),
            ),
        };
        if recipe.rip {
            let size = size.max_element();
            let offset = normal.dot(through);
            mangle::rip(
                &mut mesh, &only, normal, offset, size, bit, recipe, scale, interior, seed, &mut marks, &mut rims,
            );
            bit <<= 1;
            continue;
        }
        let value = cut::plane_values(&mesh, normal, normal.dot(through), rough);
        report.closed += cut::slice(&mut mesh, &value, Some(&only), bit, cap, face, &mut marks);
        bit <<= 1;
    }

    // 3. The parts and their fates.
    let parts = parts::divide(&mut mesh, &source, recipe);
    // Where the blow came from: the parts nearest go first, and the shots
    // come in from there.
    let radius = (hi - lo).length() / 2.0;
    // From above the ground: a blow from under it would mark the side the
    // wreck lies on.
    let from = Rng::new(recipe.seed, 7).direction();
    let impact = middle + Vec3::new(from.x, from.y.abs().max(0.25), from.z).normalize() * radius;
    let mut fates = parts::fates(&parts, recipe, radius, impact);
    // A part to break off comes free of a skin at a cut of its own.
    report.closed += sever(&mut mesh, &mut fates, recipe, cap, &mut marks);
    let (shots, shut) = shot::holes(&mut mesh, recipe, impact, scale, cap, &mut marks);
    report.holes = shots;
    report.closed += shut;
    if let Some(cap) = cap.filter(|_| !flesh) {
        let (chips, shut) = chip::chips(&mut mesh, recipe, impact, scale, &cap, &mut marks);
        report.chips = chips;
        report.closed += shut;
    }
    report.parts = parts.len() as u32;
    for (p, f) in parts.iter().zip(&fates) {
        match f {
            Fate::Deformed => {
                report.deformed += 1;
                report.deformed_share += p.area;
            }
            Fate::Shredded => {
                report.pieces += 1;
                report.shredded_share += p.area;
            }
            Fate::Kept => {}
        }
    }
    let whole: f32 = parts.iter().map(|p| p.area).sum();
    report.deformed_share /= whole.max(surface * 1e-9);
    report.shredded_share /= whole.max(surface * 1e-9);

    if recipe.rip || recipe.mangle > 0.0 {
        mangle::mangle(&mut mesh, &fates, recipe, interior, scale, &mut rims, &mut marks);
    }

    // 4. The deformation.
    let before = deform::Before::of(&mesh);
    deform::batter(&mut mesh, recipe, scale);
    let dents = deform::dent(&mut mesh, &fates, recipe, scale);
    deform::warp(&mut mesh, recipe, lo, hi, scale);
    deform::sag(&mut mesh, recipe, middle);
    before.turn(&mut mesh);

    // 5. The pieces: the body is piece 0.
    let mut piece_of = vec![0u32; parts.len()];
    let mut count = 1u32;
    for (p, f) in fates.iter().enumerate() {
        if *f == Fate::Shredded {
            piece_of[p] = count;
            count += 1;
        }
    }
    for t in &mut mesh.tris {
        t.piece = piece_of[t.part as usize];
    }
    if recipe.fall {
        count = fall::fall(&mut mesh, recipe, lo.y, scale, count);
    }
    let open = separate(&mut mesh);
    if let Some(cap) = &cap {
        report.closed += cut::close(&mut mesh, &open, cap, &mut marks);
    }

    // 6. The stains.
    if flesh {
        let grazes = skin::grazes(&mesh, recipe, interior, scale);
        skin::stain(&mut mesh, &mut materials, recipe, &marks, &grazes, interior, scale);
    } else {
        paint::stain(&mut mesh, &mut materials, recipe, &dents, &marks, interior, scale);
    }

    // The budget: what the cuts and the stains cost is taken back.
    report.unsimplified = mesh.tris.len() as u32;
    if recipe.budget > 0.0 {
        let target = (recipe.budget * living as f32) as usize;
        // A torn sheet's inner side and edge come after and take their part.
        let target = if rims.is_empty() { target } else { target * 11 / 20 };
        let care = if flesh {
            Care::Colours {
                wounds: (recipe.holes > 0).then_some(interior),
            }
        } else {
            Care::Texture {
                // Split for its stains: they are to outlive the simplifying.
                stains: if recipe.grain > 0.0 {
                    0.7 * paint::lightest(recipe)
                } else {
                    0.5
                },
            }
        };
        let cards: Vec<bool> = materials.iter().map(|m| m.alpha != AlphaMode::Opaque).collect();
        simplify::simplify(&mut mesh, target, recipe.slack * scale, care, &cards);
    }
    let edge = if rims.is_empty() {
        HashSet::new()
    } else {
        mangle::line(&mut mesh, &rims, interior, scale, recipe.seed)
    };
    // 7. Where everything lies.
    let at = mesh.weld_positions();
    let mut points: Vec<Vec<Vec3>> = vec![Vec::new(); count as usize];
    let mut seen = vec![false; mesh.welds as usize];
    let mut areas = vec![0.0f32; count as usize];
    let mut centres = vec![Vec3::ZERO; count as usize];
    for t in &mesh.tris {
        let area = mesh.area(t);
        let [a, b, c] = mesh.corners(t);
        areas[t.piece as usize] += area;
        centres[t.piece as usize] += (a + b + c) / 3.0 * area;
        for &v in &t.v {
            let w = mesh.weld[v as usize] as usize;
            if !std::mem::replace(&mut seen[w], true) {
                points[t.piece as usize].push(at[w]);
            }
        }
    }
    let mut rng = Rng::new(recipe.seed, 5);
    for p in 0..count as usize {
        centres[p] = if areas[p] > 0.0 { centres[p] / areas[p] } else { middle };
    }
    let mut placements = vec![settle::body(&points[0], recipe, &mut rng)];
    for p in 1..count as usize {
        placements.push(settle::piece(&points[p], centres[p], middle, recipe, scale, &mut rng));
    }

    // The limit. Where the pieces lie is settled, so a simpler one lies as it
    // did before.
    let mut rubble = recipe.rubble as usize;
    if recipe.most > 0.0 {
        // Everything drawn counts: the cables, the sheets' inner sides and
        // the rubble, which comes last.
        let most = (recipe.most * living as f32) as usize;
        simplify::thin(&mut mesh, (CABLES * most as f32) as usize);
        let cards: Vec<bool> = materials.iter().map(|m| m.alpha != AlphaMode::Opaque).collect();
        let care = Care::Texture { stains: 0.3 };
        let before = lowest(&mesh, &placements);
        let shells = most.saturating_sub(rubble * rubble::TRIANGLES);
        let error = simplify::fit(&mut mesh, shells, 0.5 * scale, care, &cards);
        if error > 0.0 {
            mangle::darken(&mut mesh, &edge, interior, scale);
            // A foot may be gone.
            let after = lowest(&mesh, &placements);
            for ((at, was), is) in placements.iter_mut().zip(before).zip(after) {
                if is > was && is.is_finite() {
                    at.translation.y -= is - was;
                }
            }
        }
        // What the shells could not be brought down to, the rubble gives.
        rubble = rubble.min(most.saturating_sub(mesh.tris.len()) / rubble::TRIANGLES);
    }

    if rubble > 0 {
        // A piece of its own, which lies where it is made.
        let at = settled(&mesh, &placements);
        rubble::strew(&mut mesh, recipe, rubble, &at, middle, interior, count, scale);
        placements.push(Placement::STAY);
        areas.push(0.0);
        centres.push(middle);
    }

    let model = emit(&source, &mesh, materials, &placements, &areas, &centres, recipe);
    model.validate()?;
    report.triangles.1 = (model.indices.len() / 3) as u32;
    report.bones = model.bones.len() as u32;
    report.keel = keel(&mesh) / source.footprint();
    Ok((model, report))
}

#[cfg(test)]
mod tests;
