//! The engine's model format (M11).
//!
//! glTF 2.0 is converted offline (`ae_gltf`, `ae-tool model convert`) to a
//! [`Model`]; the runtime reads it with [`Model::from_bytes`] (from the VFS,
//! `ae_vfs::Vfs::read`).
//!
//! * **Bones** are the glTF nodes of the scene, parents before children,
//!   under one synthetic root (bone 0) that turns glTF's axes into the
//!   engine's ([`GLTF_TO_ENGINE`]). Each has its rest transform as a full
//!   matrix (non-uniform scale and all) and as TRS for clips to override.
//! * **Joints** are the skinning palette: a bone and an inverse bind matrix.
//!   A skinned glTF mesh references its skin's joints; a mesh hanging on a
//!   node (a "piece") references one joint, the node with the identity, at
//!   weight 1. Moving a bone moves both kinds.
//! * **Primitives** are triangle lists, one material each, in the one shared
//!   vertex and index buffer. Each has a [`Layout`]: rigid (one joint per
//!   vertex: pieces, merged per material by [`Model::merge_primitives`]) or
//!   skinned (four joints and weights). The vertices are f32 here and in
//!   the file; [`gpu`] packs them for the GPU (f16 positions, octahedral
//!   directions, unorm uvs, colours and weights), one stream per
//!   attribute. A renderer that culls back faces splits each primitive
//!   with [`Model::sided_indices`]: double-sided materials keep their open
//!   pieces two-sided ([`faces`]).
//! * **Levels of detail** ([`Lod`]) are simplified primitives (`ae_gltf`
//!   generates them): per primitive a vertex and an index range of its
//!   own, in the primitive's layout and material, skinned to the same
//!   joints.
//! * **Textures** are KTX2 files in a GPU format ([`ktx`]).
//! * **Clips** are glTF's animations cooked into [`Track`]s, one per clip
//!   and animated bone: [`Key`]s whose translation, rotation and scale
//!   share their times, sampled linearly, with [`presence`] bits for the
//!   channels the clip animates (`ae_gltf` does the cook; [`pose`] samples
//!   them on the CPU for tests and tools).
//! * **Lights** are glTF's punctual lights (`KHR_lights_punctual`): each
//!   rides the joint of the node that carries it and shines along that
//!   node's local -Z (glTF's convention). Their colour is already in the
//!   engine's light units; the renderer appends one light per unit and
//!   model light to the frame's light list.
//!
//! Engine model space: +X forward, +Y up, +Z right (a unit's heading turns
//! +X onto it), metres.
//!
//! File layout (little-endian): magic `AEMODEL\0`, version (u32), header
//! length (u32), the header (JSON, padded to 16 bytes), then the blob; the
//! header's [`Range`]s are byte ranges in the blob, 16-byte aligned.

pub mod api;
pub mod faces;
pub mod gpu;
pub mod ktx;
pub mod pose;

use anyhow::{Context as _, Result, bail, ensure};
use glam::{Mat4, Quat, Vec3};
use serde::{Deserialize, Serialize};

// Vertices are written and uploaded as their in-memory bytes.
#[cfg(target_endian = "big")]
compile_error!("ae_model assumes a little-endian host");

pub const MAGIC: [u8; 8] = *b"AEMODEL\0";
pub const VERSION: u32 = 7;
/// Influences per vertex.
pub const MAX_INFLUENCES: usize = 4;

/// The source radius given to a glTF light that has no range (glTF carries
/// none): the regularisation radius of its near field, in metres.
pub const DEFAULT_SOURCE_RADIUS: f32 = 0.25;

/// glTF (+Y up, front +Z, +X left) to the engine (+X forward, +Y up, +Z
/// right): a quarter turn about +Y, so glTF +Z goes to +X and +X to -Z.
pub const GLTF_TO_ENGINE: Quat = Quat::from_xyzw(
    0.0,
    std::f32::consts::FRAC_1_SQRT_2,
    0.0,
    std::f32::consts::FRAC_1_SQRT_2,
);

/// One vertex; 80 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    /// xyz tangent, w the bitangent's sign (glTF's convention); (1, 0, 0, 1)
    /// where the primitive has no normal map.
    pub tangent: [f32; 4],
    pub uv0: [f32; 2],
    pub uv1: [f32; 2],
    /// Linear RGBA, unorm16; white where the glTF has no COLOR_0.
    pub color: [u16; 4],
    /// Indices into [`Model::joints`].
    pub joints: [u16; 4],
    /// Unorm16, summing to 65535.
    pub weights: [u16; 4],
}

pub const VERTEX_BYTES: usize = std::mem::size_of::<Vertex>();
const _: () = assert!(VERTEX_BYTES == 80);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Range {
    pub offset: u64,
    pub len: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Bone {
    pub name: String,
    /// Always lower than the bone's own index; `None` for the root only.
    pub parent: Option<u32>,
    /// Rest transform relative to the parent, column-major.
    pub rest: [f32; 16],
    /// The same as translation, rotation (xyzw) and scale; clips override
    /// these. Approximate where `rest` is not a TRS (a sheared glTF matrix,
    /// which glTF forbids on animated nodes).
    pub translation: [f32; 3],
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Joint {
    pub bone: u32,
    /// Column-major.
    pub inverse_bind: [f32; 16],
}

/// A glTF punctual light (`KHR_lights_punctual`) that rides a bone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LightKind {
    Point,
    Spot,
}

/// A light of the model, carried by a node: the renderer appends one light
/// per unit and model light to the frame's light list.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelLight {
    pub name: String,
    /// The joint of the node carrying it (index into [`Model::joints`]):
    /// its palette matrix, with the node's pose, gives the light's position
    /// and its direction (the node's local -Z, glTF's convention).
    pub joint: u32,
    pub kind: LightKind,
    /// The linear tint (as glTF authored it; not renormalised to unit
    /// luminance); [`Self::intensity`] scales it.
    pub color: [f32; 3],
    /// Luminous intensity in candela (glTF's `intensity`).
    pub intensity: f32,
    /// The authored cutoff in metres; 0 when the glTF has none (the
    /// renderer derives a cull radius from the intensity and exposure).
    pub range: f32,
    /// A spot's half-angles from its axis (radians). 0 for a point.
    pub inner_angle: f32,
    pub outer_angle: f32,
    /// The source (regularisation) radius in metres.
    pub size: f32,
}

/// How a primitive's vertices are skinned on the GPU ([`gpu`] packs
/// them, one stream per attribute).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Layout {
    /// One joint per vertex at weight 1 (pieces): a u16 joint, no weights.
    Rigid,
    /// Four joints and weights.
    Skinned,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Primitive {
    pub material: u32,
    /// Rigid: every vertex has weights `[65535, 0, 0, 0]`.
    pub layout: Layout,
    /// Vertices of this primitive (indices are relative to `first_vertex`).
    pub first_vertex: u32,
    pub vertex_count: u32,
    pub first_index: u32,
    pub index_count: u32,
}

/// One primitive at one [`Lod`]: its vertices (ranges of
/// [`Model::vertices`] and [`Model::indices`], indices relative to
/// `first_vertex`), in the primitive's material and layout.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LodPrimitive {
    pub first_vertex: u32,
    pub vertex_count: u32,
    pub first_index: u32,
    pub index_count: u32,
}

/// Levels of detail a model may have, the full one included.
pub const MAX_LEVELS: usize = 8;

/// A simplified level of detail: every primitive with fewer triangles.
/// Level 0 is the primitives themselves; [`Model::lods`] holds levels 1
/// and up, coarsest last.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Lod {
    /// How far the simplified surface strays from the full one at the rest
    /// pose, in model units: the farthest a point sampled on either lies
    /// from the other (`ae_gltf::lod::deviation`), over every primitive.
    pub error: f32,
    /// Per primitive, in [`Model::primitives`]' order.
    pub primitives: Vec<LodPrimitive>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Filter {
    Nearest,
    Linear,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Wrap {
    Repeat,
    MirroredRepeat,
    ClampToEdge,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sampler {
    pub mag: Filter,
    pub min: Filter,
    /// `None`: no mipmapping (glTF's NEAREST / LINEAR minification).
    pub mip: Option<Filter>,
    pub wrap_s: Wrap,
    pub wrap_t: Wrap,
}

impl Default for Sampler {
    fn default() -> Self {
        Sampler {
            mag: Filter::Linear,
            min: Filter::Linear,
            mip: Some(Filter::Linear),
            wrap_s: Wrap::Repeat,
            wrap_t: Wrap::Repeat,
        }
    }
}

/// `KHR_texture_transform`: uv' = T(offset) R(rotation) S(scale) uv.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct UvTransform {
    pub offset: [f32; 2],
    pub rotation: f32,
    pub scale: [f32; 2],
}

impl UvTransform {
    /// The 3x2 matrix (columns) the shader applies: `m[0] * u + m[1] * v + m[2]`.
    pub fn matrix(&self) -> [[f32; 2]; 3] {
        let (s, c) = self.rotation.sin_cos();
        [
            [c * self.scale[0], -s * self.scale[0]],
            [s * self.scale[1], c * self.scale[1]],
            self.offset,
        ]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TextureRef {
    pub texture: u32,
    /// 0 or 1: which UV set.
    pub uv: u32,
    pub sampler: Sampler,
    pub transform: Option<UvTransform>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum AlphaMode {
    Opaque,
    Mask { cutoff: f32 },
    Blend,
}

/// glTF's metallic-roughness material.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Material {
    pub name: String,
    /// Linear RGBA.
    pub base_color: [f32; 4],
    pub base_color_texture: Option<TextureRef>,
    pub metallic: f32,
    pub roughness: f32,
    /// Roughness in G, metalness in B.
    pub metallic_roughness_texture: Option<TextureRef>,
    pub normal_texture: Option<TextureRef>,
    pub normal_scale: f32,
    /// The normal map holds normals of the model's space at rest, not of
    /// the tangents': the shading is the same on every level of detail,
    /// whatever its vertices (`ae_gltf::scan`; a model that stands still).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub object_normals: bool,
    pub occlusion_texture: Option<TextureRef>,
    pub occlusion_strength: f32,
    /// Linear RGB, `KHR_materials_emissive_strength` multiplied in.
    pub emissive: [f32; 3],
    pub emissive_texture: Option<TextureRef>,
    pub alpha: AlphaMode,
    pub double_sided: bool,
    /// How much of the sunlight on the far side shines through, 0 to 1
    /// (`KHR_materials_diffuse_transmission`): above 0 the material is
    /// leaves, whose normals are the plant's and hold from both sides.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub transmission: f32,
}

fn is_zero(x: &f32) -> bool {
    *x == 0.0
}

impl Default for Material {
    fn default() -> Self {
        Material {
            name: String::new(),
            base_color: [1.0; 4],
            base_color_texture: None,
            metallic: 1.0,
            roughness: 1.0,
            metallic_roughness_texture: None,
            normal_texture: None,
            normal_scale: 1.0,
            object_normals: false,
            occlusion_texture: None,
            occlusion_strength: 1.0,
            emissive: [0.0; 3],
            emissive_texture: None,
            alpha: AlphaMode::Opaque,
            double_sided: false,
            transmission: 0.0,
        }
    }
}

/// A KTX2 file in the blob ([`ktx`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Texture {
    pub name: String,
    pub ktx2: Range,
}

/// One key of a [`Track`]: the bone's local translation, rotation and
/// scale at `time`. 48 bytes, three `vec4`s on the GPU.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Key {
    pub position: [f32; 3],
    /// Seconds from the clip's start.
    pub time: f32,
    /// A unit quaternion, xyzw; on the hemisphere of the key before.
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
    /// Reserved (0).
    pub flags: u32,
}

pub const KEY_BYTES: usize = std::mem::size_of::<Key>();
const _: () = assert!(KEY_BYTES == 48);

/// [`Track::presence`] bits: the channels a clip animates on its bone. A
/// channel without its bit holds the bone's rest value in every key and
/// must not be applied over the layers below.
pub mod presence {
    pub const T: u8 = 1;
    pub const R: u8 = 2;
    pub const S: u8 = 4;
}

/// One clip on one bone: keys whose translation, rotation and scale share
/// their times, increasing, sampled linearly (lerp, and slerp or nlerp for
/// the rotation) between keys and held before the first and after the
/// last. A bone the clip does not animate has no track.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Track {
    pub bone: u32,
    /// [`presence`] bits, never 0.
    pub presence: u8,
    /// Its keys: in the file, a byte range of the blob; in memory, a range
    /// of [`Model::keys`] in keys.
    pub keys: Range,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Clip {
    pub name: String,
    /// The last key time over all tracks, seconds.
    pub duration: f32,
    /// By ascending bone, one per animated bone.
    pub tracks: Vec<Track>,
}

/// The footprint radius of box `b`: how far it reaches across the ground
/// plane (x, z) from the origin. A unit of radius `r` draws its model
/// scaled by `r / footprint` (the renderer's fit, the sim's
/// `anim:bone_world`) of the model's [`Model::footprint`].
pub fn footprint(b: &Bounds) -> f32 {
    let f = [b.min[0], b.max[0], b.min[2], b.max[2]]
        .iter()
        .fold(0.0f32, |a, v| a.max(v.abs()));
    if f > 1e-6 {
        f
    } else {
        let d = [b.max[0] - b.min[0], b.max[1] - b.min[1], b.max[2] - b.min[2]];
        ae_math::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).max(1e-3)
    }
}

/// Axis-aligned box in model space.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Bounds {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

/// The header: everything but the bulk data.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Header {
    bones: Vec<Bone>,
    joints: Vec<Joint>,
    lights: Vec<ModelLight>,
    primitives: Vec<Primitive>,
    lods: Vec<Lod>,
    materials: Vec<Material>,
    textures: Vec<Texture>,
    clips: Vec<Clip>,
    bounds: Bounds,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    stance: Option<Bounds>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    footprint: Option<f32>,
    vertices: Range,
    indices: Range,
}

/// A model in memory.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Model {
    pub bones: Vec<Bone>,
    pub joints: Vec<Joint>,
    pub lights: Vec<ModelLight>,
    pub primitives: Vec<Primitive>,
    /// Levels of detail 1 and up (none: the primitives alone).
    pub lods: Vec<Lod>,
    pub materials: Vec<Material>,
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    /// One per [`Model::textures`] entry. Of one that is kept in another model's
    /// file, where: `file#index` ([`Model::borrow_textures`]).
    pub texture_names: Vec<String>,
    /// KTX2 files; an empty one is in another model's file.
    pub textures: Vec<Vec<u8>>,
    /// Tracks' `keys` are ranges of `keys`, in keys (not bytes), while in
    /// memory.
    pub clips: Vec<Clip>,
    pub keys: Vec<Key>,
    /// At the rest pose.
    pub bounds: Bounds,
    /// In the pose the model stands in, when its rest pose is not one (a
    /// T-pose's arms would set its footprint): a clip's first frame
    /// (`ae-tool model convert --stance CLIP`). None: the rest pose.
    pub stance: Option<Bounds>,
    /// The footprint radius a unit's radius is fitted to, when given at
    /// convert (`ae-tool model convert --footprint F`, for a model whose
    /// box is wider than the size it is meant to be drawn at: arms or a
    /// held weapon reaching out). None: the stance's or rest box's.
    pub footprint: Option<f32>,
}

fn align16(n: usize) -> usize {
    n.div_ceil(16) * 16
}

impl Model {
    /// A track's keys.
    pub fn track_keys(&self, t: &Track) -> &[Key] {
        &self.keys[t.keys.offset as usize..(t.keys.offset + t.keys.len) as usize]
    }

    /// The footprint radius a unit's radius is fitted to: the one given at
    /// convert if any, else of the stance's box if it has one, else of the
    /// rest box.
    pub fn footprint(&self) -> f32 {
        self.footprint
            .unwrap_or_else(|| footprint(self.stance.as_ref().unwrap_or(&self.bounds)))
    }

    /// The clip named `name`.
    pub fn clip(&self, name: &str) -> Option<usize> {
        self.clips.iter().position(|c| c.name == name)
    }

    /// The bone named `name`.
    pub fn bone(&self, name: &str) -> Option<usize> {
        self.bones.iter().position(|b| b.name == name)
    }

    /// `clip`'s track on `bone`, if it animates it.
    pub fn track(&self, clip: usize, bone: u32) -> Option<&Track> {
        let tracks = &self.clips.get(clip)?.tracks;
        tracks.binary_search_by_key(&bone, |t| t.bone).ok().map(|i| &tracks[i])
    }

    /// Levels of detail, the full one included.
    pub fn levels(&self) -> usize {
        1 + self.lods.len()
    }

    /// Primitive `p` at level `level` (0: itself): its material and layout
    /// with the level's ranges.
    pub fn level_primitive(&self, level: usize, p: usize) -> Primitive {
        let full = self.primitives[p].clone();
        match level {
            0 => full,
            l => {
                let r = self.lods[l - 1].primitives[p];
                Primitive {
                    first_vertex: r.first_vertex,
                    vertex_count: r.vertex_count,
                    first_index: r.first_index,
                    index_count: r.index_count,
                    ..full
                }
            }
        }
    }

    /// Primitive `p`'s indices at level `level` (0: its own), relative to
    /// that level's first vertex.
    pub fn level_indices(&self, level: usize, p: usize) -> &[u32] {
        let r = self.level_primitive(level, p);
        &self.indices[r.first_index as usize..(r.first_index + r.index_count) as usize]
    }

    /// Leaves out the levels finer than `level`, which is the full one from
    /// now on. The coarser ones' errors stay as they were measured.
    pub fn start_at(&mut self, level: usize) {
        if level == 0 {
            return;
        }
        let ranges: Vec<Vec<Primitive>> = (level..self.levels())
            .map(|l| (0..self.primitives.len()).map(|p| self.level_primitive(l, p)).collect())
            .collect();
        let (old_vertices, old_indices) = (std::mem::take(&mut self.vertices), std::mem::take(&mut self.indices));
        let mut moved = ranges.into_iter().map(|level| {
            let one = |mut p: Primitive| {
                let (v, i) = (p.first_vertex as usize, p.first_index as usize);
                (p.first_vertex, p.first_index) = (self.vertices.len() as u32, self.indices.len() as u32);
                self.vertices
                    .extend_from_slice(&old_vertices[v..v + p.vertex_count as usize]);
                self.indices
                    .extend_from_slice(&old_indices[i..i + p.index_count as usize]);
                p
            };
            level.into_iter().map(one).collect::<Vec<_>>()
        });
        self.primitives = moved.next().expect("a level of the model");
        self.lods.drain(..level);
        for (lod, primitives) in self.lods.iter_mut().zip(moved) {
            let range = |p: Primitive| LodPrimitive {
                first_vertex: p.first_vertex,
                vertex_count: p.vertex_count,
                first_index: p.first_index,
                index_count: p.index_count,
            };
            lod.primitives = primitives.into_iter().map(range).collect();
        }
    }

    /// The vertices as bytes (for upload).
    pub fn vertex_bytes(&self) -> &[u8] {
        // SAFETY: Vertex is repr(C), 80 bytes, no padding, plain numbers.
        unsafe { std::slice::from_raw_parts(self.vertices.as_ptr().cast(), self.vertices.len() * VERTEX_BYTES) }
    }

    /// Gives each primitive the cheapest layout its vertices allow (rigid
    /// when every vertex has one joint at weight 1), then merges the
    /// primitives of one material and layout into one (a piece model
    /// draws once per material: the per-vertex joint picks the piece).
    /// Order: by first appearance. Drops the levels of detail (they index
    /// the primitives as they were).
    pub fn merge_primitives(&mut self) {
        self.lods.clear();
        for p in &mut self.primitives {
            let vs = &self.vertices[p.first_vertex as usize..(p.first_vertex + p.vertex_count) as usize];
            p.layout = if vs.iter().all(|v| v.weights == [65535, 0, 0, 0]) {
                Layout::Rigid
            } else {
                Layout::Skinned
            };
        }
        let mut groups: Vec<((u32, Layout), Vec<usize>)> = Vec::new();
        for (i, p) in self.primitives.iter().enumerate() {
            match groups.iter_mut().find(|(k, _)| *k == (p.material, p.layout)) {
                Some((_, members)) => members.push(i),
                None => groups.push(((p.material, p.layout), vec![i])),
            }
        }
        let (mut vertices, mut indices, mut primitives) = (Vec::new(), Vec::new(), Vec::new());
        for ((material, layout), members) in groups {
            let (first_vertex, first_index) = (vertices.len() as u32, indices.len() as u32);
            for i in members {
                let p = &self.primitives[i];
                let base = vertices.len() as u32 - first_vertex;
                let mut vs =
                    self.vertices[p.first_vertex as usize..(p.first_vertex + p.vertex_count) as usize].to_vec();
                if layout == Layout::Rigid {
                    for v in &mut vs {
                        v.joints = [v.joints[0], 0, 0, 0];
                    }
                }
                vertices.extend(vs);
                indices.extend(
                    self.indices[p.first_index as usize..(p.first_index + p.index_count) as usize]
                        .iter()
                        .map(|x| x + base),
                );
            }
            primitives.push(Primitive {
                material,
                layout,
                first_vertex,
                vertex_count: vertices.len() as u32 - first_vertex,
                first_index,
                index_count: indices.len() as u32 - first_index,
            });
        }
        (self.vertices, self.indices, self.primitives) = (vertices, indices, primitives);
    }

    /// Leaves to the model `of`, which is in `file` of the content, the
    /// textures that it has too: a wreck's are its living model's. How many.
    pub fn borrow_textures(&mut self, of: &Model, file: &str) -> usize {
        let mut borrowed = 0;
        for (texture, name) in self.textures.iter_mut().zip(&mut self.texture_names) {
            let same = of.textures.iter().position(|t| t == texture);
            if let Some(k) = same.filter(|_| !texture.is_empty()) {
                // What it borrowed itself stays where that is.
                *name = format!("{file}#{k}");
                texture.clear();
                borrowed += 1;
            }
        }
        borrowed
    }

    /// Fetches the textures that are in other models' files
    /// ([`Model::borrow_textures`]); `read` reads one of the content's.
    pub fn fetch_textures<B: AsRef<[u8]>>(&mut self, mut read: impl FnMut(&str) -> Result<B>) -> Result<()> {
        let mut last: Option<(String, Model)> = None;
        for (texture, name) in self.textures.iter_mut().zip(&self.texture_names) {
            if !texture.is_empty() {
                continue;
            }
            let (file, index) = name
                .rsplit_once('#')
                .with_context(|| format!("texture {name} is empty"))?;
            if last.as_ref().is_none_or(|l| l.0 != file) {
                let model = Model::from_bytes(read(file)?.as_ref()).with_context(|| file.to_string())?;
                last = Some((file.to_string(), model));
            }
            let from = &last.as_ref().expect("read above").1.textures;
            let found = index.parse::<usize>().ok().and_then(|k| from.get(k));
            *texture = (found.filter(|t| !t.is_empty()))
                .with_context(|| format!("no texture {name}"))?
                .clone();
        }
        Ok(())
    }

    /// Checks the references between the parts.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            !self.bones.is_empty() && self.bones[0].parent.is_none(),
            "bone 0 must be the root"
        );
        for (i, b) in self.bones.iter().enumerate().skip(1) {
            let p = b
                .parent
                .with_context(|| format!("bone {i} ({}) has no parent", b.name))?;
            ensure!((p as usize) < i, "bone {i} ({}): parent {p} not before it", b.name);
        }
        for (i, j) in self.joints.iter().enumerate() {
            ensure!(
                (j.bone as usize) < self.bones.len(),
                "joint {i}: bone {} out of range",
                j.bone
            );
        }
        for (i, l) in self.lights.iter().enumerate() {
            ensure!(
                (l.joint as usize) < self.joints.len(),
                "light {i} ({}): joint {} out of range",
                l.name,
                l.joint
            );
            ensure!(
                l.range.is_finite() && l.range >= 0.0,
                "light {i} ({}): range {}",
                l.name,
                l.range
            );
            ensure!(
                l.intensity.is_finite() && l.intensity >= 0.0,
                "light {i} ({}): intensity {}",
                l.name,
                l.intensity
            );
            ensure!(
                l.size.is_finite() && l.size > 0.0,
                "light {i} ({}): size {}",
                l.name,
                l.size
            );
            ensure!(
                l.inner_angle.is_finite()
                    && l.outer_angle.is_finite()
                    && 0.0 <= l.inner_angle
                    && l.inner_angle <= l.outer_angle
                    && l.outer_angle <= std::f32::consts::FRAC_PI_2,
                "light {i} ({}): angles {}..{} rad",
                l.name,
                l.inner_angle,
                l.outer_angle
            );
        }
        ensure!(
            self.texture_names.len() == self.textures.len(),
            "texture names and data differ in count"
        );
        // [`footprint`] takes the root of a box's diagonal.
        for b in std::iter::once(&self.bounds).chain(&self.stance) {
            ensure!(
                (0..3).all(|k| !(b.max[k] - b.min[k]).is_nan()),
                "a box without extents: {b:?}"
            );
        }
        let tex_ok = |t: &Option<TextureRef>| t.is_none_or(|t| (t.texture as usize) < self.textures.len() && t.uv < 2);
        for (i, m) in self.materials.iter().enumerate() {
            ensure!(
                tex_ok(&m.base_color_texture)
                    && tex_ok(&m.metallic_roughness_texture)
                    && tex_ok(&m.normal_texture)
                    && tex_ok(&m.occlusion_texture)
                    && tex_ok(&m.emissive_texture),
                "material {i} ({}): texture reference out of range",
                m.name
            );
        }
        // A primitive's ranges, triangles, indices, joints and layout.
        let check = |what: &str, p: &Primitive| -> Result<()> {
            ensure!(
                (p.material as usize) < self.materials.len(),
                "{what}: material out of range"
            );
            ensure!(
                p.index_count.is_multiple_of(3),
                "{what}: {} indices, not triangles",
                p.index_count
            );
            let v_end = p.first_vertex as u64 + p.vertex_count as u64;
            let i_end = p.first_index as u64 + p.index_count as u64;
            ensure!(
                v_end <= self.vertices.len() as u64 && i_end <= self.indices.len() as u64,
                "{what}: range out of bounds"
            );
            ensure!(
                self.indices[p.first_index as usize..i_end as usize]
                    .iter()
                    .all(|&x| x < p.vertex_count),
                "{what}: index out of range"
            );
            for v in &self.vertices[p.first_vertex as usize..v_end as usize] {
                ensure!(
                    v.joints.iter().all(|&j| (j as usize) < self.joints.len()),
                    "{what}: joint out of range"
                );
                ensure!(
                    p.layout == Layout::Skinned || v.weights == [65535, 0, 0, 0],
                    "{what}: rigid with a vertex of several influences"
                );
            }
            Ok(())
        };
        for (i, p) in self.primitives.iter().enumerate() {
            check(&format!("primitive {i}"), p)?;
        }
        ensure!(
            self.lods.len() < MAX_LEVELS,
            "{} levels of detail past the full one, at most {}",
            self.lods.len(),
            MAX_LEVELS - 1
        );
        let mut last_error = 0.0f32;
        for (l, lod) in self.lods.iter().enumerate() {
            let level = l + 1;
            ensure!(
                lod.error.is_finite() && lod.error >= last_error,
                "level {level}: error {} (finite, not below the level before)",
                lod.error
            );
            last_error = lod.error;
            ensure!(
                lod.primitives.len() == self.primitives.len(),
                "level {level}: {} primitives, the model has {}",
                lod.primitives.len(),
                self.primitives.len()
            );
            for i in 0..self.primitives.len() {
                check(
                    &format!("level {level}, primitive {i}"),
                    &self.level_primitive(level, i),
                )?;
            }
        }
        for c in &self.clips {
            ensure!(
                c.tracks.windows(2).all(|w| w[0].bone < w[1].bone),
                "clip {}: tracks not by ascending bone",
                c.name
            );
            for t in &c.tracks {
                ensure!(
                    (t.bone as usize) < self.bones.len(),
                    "clip {}: bone out of range",
                    c.name
                );
                ensure!(
                    t.presence != 0 && t.presence & !(presence::T | presence::R | presence::S) == 0,
                    "clip {}: bone {} has presence bits {:#x}",
                    c.name,
                    t.bone,
                    t.presence
                );
                ensure!(
                    t.keys.len > 0 && t.keys.offset + t.keys.len <= self.keys.len() as u64,
                    "clip {}: bone {}'s keys out of range",
                    c.name,
                    t.bone
                );
                let keys = self.track_keys(t);
                ensure!(
                    keys.windows(2).all(|w| w[0].time < w[1].time) && keys.iter().all(|k| k.time >= 0.0),
                    "clip {}: bone {}'s key times not increasing",
                    c.name,
                    t.bone
                );
                ensure!(
                    keys.last().is_some_and(|k| k.time <= c.duration),
                    "clip {}: bone {} has keys past the clip's end",
                    c.name,
                    t.bone
                );
            }
        }
        Ok(())
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut blob: Vec<u8> = Vec::new();
        let mut put = |bytes: &[u8]| -> Range {
            blob.resize(align16(blob.len()), 0);
            let r = Range {
                offset: blob.len() as u64,
                len: bytes.len() as u64,
            };
            blob.extend_from_slice(bytes);
            r
        };
        let vertices = put(self.vertex_bytes());
        let index_bytes: Vec<u8> = self.indices.iter().flat_map(|i| i.to_le_bytes()).collect();
        let indices = put(&index_bytes);
        let textures = self
            .textures
            .iter()
            .zip(&self.texture_names)
            .map(|(t, name)| Texture {
                name: name.clone(),
                ktx2: put(t),
            })
            .collect();
        let key_bytes: Vec<u8> = self
            .keys
            .iter()
            .flat_map(|k| {
                let words = [
                    k.position[0].to_bits(),
                    k.position[1].to_bits(),
                    k.position[2].to_bits(),
                    k.time.to_bits(),
                    k.rotation[0].to_bits(),
                    k.rotation[1].to_bits(),
                    k.rotation[2].to_bits(),
                    k.rotation[3].to_bits(),
                    k.scale[0].to_bits(),
                    k.scale[1].to_bits(),
                    k.scale[2].to_bits(),
                    k.flags,
                ];
                words.into_iter().flat_map(u32::to_le_bytes)
            })
            .collect();
        let key_base = put(&key_bytes).offset;
        let clips = self
            .clips
            .iter()
            .map(|c| Clip {
                tracks: c
                    .tracks
                    .iter()
                    .map(|t| Track {
                        keys: Range {
                            offset: key_base + t.keys.offset * KEY_BYTES as u64,
                            len: t.keys.len * KEY_BYTES as u64,
                        },
                        ..t.clone()
                    })
                    .collect(),
                ..c.clone()
            })
            .collect();
        let header = Header {
            bones: self.bones.clone(),
            joints: self.joints.clone(),
            lights: self.lights.clone(),
            primitives: self.primitives.clone(),
            lods: self.lods.clone(),
            materials: self.materials.clone(),
            textures,
            clips,
            bounds: self.bounds,
            stance: self.stance,
            footprint: self.footprint,
            vertices,
            indices,
        };
        let mut json = serde_json::to_vec(&header).expect("model header serialises");
        json.resize(align16(json.len() + 16) - 16, b' ');
        let mut out = Vec::with_capacity(16 + json.len() + blob.len());
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&(json.len() as u32).to_le_bytes());
        out.extend_from_slice(&json);
        out.extend_from_slice(&blob);
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Model> {
        ensure!(
            bytes.len() >= 16 && bytes[..8] == MAGIC,
            "not an engine model (no AEMODEL magic)"
        );
        let version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if version != VERSION {
            bail!("model version {version}, this build reads {VERSION} (convert it again)");
        }
        let header_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        ensure!(16 + header_len <= bytes.len(), "model header truncated");
        let header: Header = serde_json::from_slice(&bytes[16..16 + header_len]).context("model header")?;
        let blob = &bytes[16 + header_len..];
        let slice = |r: Range, what: &str| -> Result<&[u8]> {
            let end = r
                .offset
                .checked_add(r.len)
                .filter(|&e| e <= blob.len() as u64)
                .with_context(|| format!("model {what} out of the file"))?;
            Ok(&blob[r.offset as usize..end as usize])
        };
        let vb = slice(header.vertices, "vertices")?;
        ensure!(vb.len() % VERTEX_BYTES == 0, "vertex data not whole vertices");
        let vertices = vb
            .as_chunks::<VERTEX_BYTES>()
            .0
            .iter()
            .map(|c| vertex_from_le(c))
            .collect();
        let ib = slice(header.indices, "indices")?;
        ensure!(ib.len() % 4 == 0, "index data not whole u32s");
        let indices = ib.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect();
        let mut textures = Vec::new();
        let mut texture_names = Vec::new();
        for t in &header.textures {
            textures.push(slice(t.ktx2, "texture")?.to_vec());
            texture_names.push(t.name.clone());
        }
        // Keys: every track's range, rebased onto one vector of keys.
        let mut keys = Vec::new();
        let mut clips = Vec::new();
        for c in &header.clips {
            let mut tracks = Vec::new();
            for t in &c.tracks {
                let b = slice(t.keys, "keys")?;
                ensure!(b.len() % KEY_BYTES == 0, "clip {}: key data not whole keys", c.name);
                let start = keys.len() as u64;
                keys.extend(b.as_chunks::<KEY_BYTES>().0.iter().map(|c| key_from_le(c)));
                tracks.push(Track {
                    keys: Range {
                        offset: start,
                        len: (b.len() / KEY_BYTES) as u64,
                    },
                    ..t.clone()
                });
            }
            clips.push(Clip { tracks, ..c.clone() });
        }
        let model = Model {
            bones: header.bones,
            joints: header.joints,
            lights: header.lights,
            primitives: header.primitives,
            lods: header.lods,
            materials: header.materials,
            vertices,
            indices,
            texture_names,
            textures,
            clips,
            keys,
            bounds: header.bounds,
            stance: header.stance,
            footprint: header.footprint,
        };
        model.validate()?;
        Ok(model)
    }
}

fn vertex_from_le(b: &[u8]) -> Vertex {
    let f = |i: usize| f32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap());
    let h = |i: usize| u16::from_le_bytes(b[i * 2..i * 2 + 2].try_into().unwrap());
    Vertex {
        position: [f(0), f(1), f(2)],
        normal: [f(3), f(4), f(5)],
        tangent: [f(6), f(7), f(8), f(9)],
        uv0: [f(10), f(11)],
        uv1: [f(12), f(13)],
        color: [h(28), h(29), h(30), h(31)],
        joints: [h(32), h(33), h(34), h(35)],
        weights: [h(36), h(37), h(38), h(39)],
    }
}

fn key_from_le(b: &[u8]) -> Key {
    let f = |i: usize| f32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap());
    Key {
        position: [f(0), f(1), f(2)],
        time: f(3),
        rotation: [f(4), f(5), f(6), f(7)],
        scale: [f(8), f(9), f(10)],
        flags: u32::from_le_bytes(b[44..48].try_into().unwrap()),
    }
}

/// TRS to a matrix.
pub fn trs(t: [f32; 3], r: [f32; 4], s: [f32; 3]) -> Mat4 {
    Mat4::from_scale_rotation_translation(Vec3::from(s), Quat::from_array(r), Vec3::from(t))
}

#[cfg(test)]
mod tests;
