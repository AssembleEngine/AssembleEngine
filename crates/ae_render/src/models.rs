//! Engine models (`ae_model`, M11) on the GPU, for the units: the static
//! part of a units renderer whose classes have models. GPU-driven and
//! bindless: one multi-draw per pipeline draws every model.
//!
//! * One geometry buffer holds every model's vertices, packed per
//!   primitive and level by `ae_model::gpu`: one stream per attribute (f16
//!   positions, octahedral normals and tangents, unorm16 uvs, RGBA8
//!   colours, u16 joints and unorm8 weights; rigid or skinned,
//!   `ae_model::Layout`), read by vertex pulling in the scene module's
//!   `units_models.glsl`; then every index.
//! * Materials are one table; textures one partially bound descriptor
//!   array the materials index.
//! * Each (class, level of detail, primitive) is one
//!   `VkDrawIndexedIndirectCommand` with a draw record (material, class,
//!   level, where the primitive's vertex streams start and their uv
//!   ranges, the level's region of the visible list) that the shaders find by `gl_DrawID`. A level is a vertex and an
//!   index range per primitive (`ae_model::Lod`), skinned by the same
//!   palette; the class
//!   table gives each level's error, and the scene module's cull picks
//!   the level of each unit.
//!   Each (class, level, primitive) has two commands: its triangles drawn
//!   with back faces culled, and its open pieces drawn two-sided (a
//!   double-sided material's; `ae_model::Model::sided_indices`). Commands
//!   are grouped by pipeline ([`ModelSet::groups`]): opaque culled, opaque
//!   two-sided, alpha-masked culled, alpha-masked two-sided (a pipeline
//!   that discards loses early depth), so the camera draws with four
//!   multi-draws.
//! * Poses: the palette (`units.palette`) holds 3x4 matrices (rows). Its
//!   head is each model's rest palette, written once; a unit at rest
//!   points at it. A posed unit gets a range of its own, which the scene
//!   module's pose pass fills (docs/animation.md §9, §12). The engine's
//!   part is the bone and joint table ([`animation`]: the rest locals and
//!   parents, the inverse binds); the clips reach the module through the
//!   model API (`ae_render_abi::module::model`), which packs them in its
//!   own layout. A model with clips is culled with a sphere that covers
//!   every clip frame.
//! * A model is fitted to the unit: its footprint radius (the largest
//!   distance of its rest bounds from the origin along x or z) is drawn at
//!   the unit's drawn size (its body radius). Model space is the
//!   engine's (+X forward, +Y up, +Z right).
//!
//! Materials (step 2 of M11): base colour (factor × vertex colour ×
//! texture), alpha mask, normal map, occlusion and emissive; the units'
//! lighting (sun, sky, shadows, fog). glTF's metallic-roughness factors and
//! texture feed the speculars (M12 step 3); blended materials are drawn as
//! masks at 0.5.

use crate::bindless::Bindless;
use crate::device::GpuDevice;
use crate::memory::{OwnedBuffer, OwnedImage};
use crate::pipeline;
use crate::upload;
use ae_model::{AlphaMode, Filter, Model, Sampler, TextureRef, Wrap, ktx};
use anyhow::{Context as _, Result, ensure};
use ash::vk;
use glam::Mat4;
use std::collections::HashMap;
use std::sync::Arc;

/// The material name whose base colour the unit's class colour
/// multiplies, by as much as the base colour's alpha says (in the working
/// space; the placeholder's, and any model's part that shows the unit's side).
pub const CLASS_COLOUR: &str = "ae.class_colour";

/// The units' placeholder model, for a class without a model of its own:
/// a flat-shaded tetrahedron nose forward (`assets/models/placeholder/
/// dart.glb`, `tools/placeholder_dart.py`), white in [`CLASS_COLOUR`],
/// converted at build time (`build.rs`).
pub fn placeholder() -> Arc<Model> {
    static MODEL: std::sync::OnceLock<Arc<Model>> = std::sync::OnceLock::new();
    MODEL
        .get_or_init(|| {
            let bytes = include_bytes!(concat!(env!("OUT_DIR"), "/placeholder.aemodel"));
            Arc::new(Model::from_bytes(bytes).expect("the placeholder model"))
        })
        .clone()
}

/// Bytes of one `VkDrawIndexedIndirectCommand`.
pub const COMMAND_BYTES: u64 = 20;
/// The shadow cascades whose copies of the commands the unit lists carry
/// (the layout the scene module's culls and casters read:
/// `ae_render_abi::module::SHADOW_CASCADES`).
pub const CASCADES: u32 = ae_render_abi::module::SHADOW_CASCADES;

/// Levels of detail a class draws at most, the full one included (the
/// class table's `lod_error` holds levels 1 to 7, `lod_triangles` levels 0
/// to 6): the model format's limit.
pub const MAX_LEVELS: usize = ae_model::MAX_LEVELS;

/// Where the water overlay's commands start in the units' indirect buffer
/// with `commands` model commands: after the camera's model commands and
/// each shadow cascade's copy (units_common.glsl `overlayWord`). The
/// overlay's commands follow in the camera's layout.
pub const fn overlay_offset(commands: u32) -> u64 {
    COMMAND_BYTES * commands as u64 * (1 + CASCADES as u64)
}
/// Bytes of a palette matrix: 3x4, the rows of an affine transform.
pub const PALETTE_ENTRY_BYTES: u64 = 48;
/// The cull sphere of a model with clips covers its clips' frames and this
/// much more (motion between frames).
const ANIMATED_MARGIN: f32 = 1.05;

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuMaterial {
    base_color: [f32; 4],
    /// rgb; w: alpha cutoff (negative: opaque).
    emissive: [f32; 4],
    /// Normal scale, occlusion strength, double-sided, unused.
    params: [f32; 4],
    /// Metallic factor, roughness factor, the normal map in the model's
    /// space (`Material::object_normals`), the light let through
    /// (`Material::transmission`).
    pbr: [f32; 4],
    /// Texture slots: base colour, normal, occlusion, emissive (0: none).
    tex: [u32; 4],
    /// UV set of each.
    uv: [u32; 4],
    /// x: the metallic-roughness texture (0: none).
    tex2: [u32; 4],
    /// x: its UV set.
    uv2: [u32; 4],
    /// Per texture two vec4: the 2x2 matrix (columns), the offset.
    xform: [[f32; 4]; 8],
    /// The same for the metallic-roughness texture.
    xform2: [[f32; 4]; 2],
    /// Global sampler index for each of `tex`.
    tex_sampler: [u32; 4],
    /// Global sampler index for the metallic-roughness texture.
    tex2_sampler: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GpuClass {
    /// Bounding sphere (at rest, or over its clips), in fitted units
    /// (centre, radius).
    sphere: [f32; 4],
    /// First entry in the class-commands list, commands per level (one
    /// per primitive; 0: no model, not drawn), rest palette offset, joints.
    /// The list holds the levels' commands in turn, the full level first.
    cmd: [u32; 4],
    /// x: 1 / footprint radius.
    fit: [f32; 4],
    /// In the animation table (vec4s): the first bone, bones, the first
    /// joint, 0.
    pose: [u32; 4],
    /// x: levels of detail (1: the full one alone); y: the entries of each
    /// of its regions of the visible list; 0, 0.
    levels: [u32; 4],
    /// The error of levels 1 to 7 (`ae_model::Lod::error`, measured at
    /// the rest pose) in fitted units, as the sphere: level k at
    /// `[(k - 1) / 4][(k - 1) % 4]`.
    lod_error: [[f32; 4]; 2],
    /// The triangles of levels 0 to 6 (all primitives): level k at
    /// `[k / 4][k % 4]` (the triangle budget's test).
    lod_triangles: [[u32; 4]; 2],
}

/// All scalars, so std430 lays it out as `repr(C)` does.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GpuDraw {
    material: u32,
    class: u32,
    visible_base: u32,
    /// The level of detail it draws.
    level: u32,
    /// Where the primitive's streams start in the geometry buffer, in
    /// words (`ae_model::gpu`; `gpu::NONE`: left out): positions, the
    /// frame (normal and tangent), uv0, uv1, colours, joints, weights
    /// (none: rigid).
    position: u32,
    frame: u32,
    uv: [u32; 2],
    color: u32,
    joints: u32,
    weights: u32,
    /// Every vertex's colour when the colour stream is left out (RGBA8).
    color_const: u32,
    /// Per uv set: the min (x, y), then the extent (x, y).
    uv_range: [[f32; 4]; 2],
}

impl GpuDraw {
    /// The record's vertex part: a block's streams placed at word `base`.
    fn streams(&mut self, s: &ae_model::gpu::Streams, base: u32) {
        let at = |w: u32| if w == ae_model::gpu::NONE { w } else { base + w };
        self.position = at(s.position);
        self.frame = at(s.frame);
        self.uv = s.uv.map(at);
        self.color = at(s.color);
        self.joints = at(s.joints);
        self.weights = at(s.weights);
        self.color_const = s.color_const;
        self.uv_range = s.uv_range.map(|r| [r.min[0], r.min[1], r.extent[0], r.extent[1]]);
    }
}

/// One command: a primitive of a class's model at one level of detail.
#[derive(Clone, Copy, Debug)]
pub struct Draw {
    pub class: u32,
    pub level: u32,
    pub index_count: u32,
    pub first_index: u32,
}

/// A model light as `units_lights.glsl` reads it (48 bytes): the colour and
/// range, the spot's cosines/source size/joint/kind, and its intensity.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GpuModelLight {
    /// rgb: the linear tint; w: the range (metres; 0: none).
    color: [f32; 4],
    /// x, y: a spot's inner and outer cosines; z: the source radius.
    params: [f32; 3],
    /// The joint (low 16 bits) and the kind (1 point, 2 spot) above it.
    meta: u32,
    /// x: the intensity (candela); y, z, w: 0.
    energy: [f32; 4],
}

/// A unit class drawn with a model.
#[derive(Clone, Debug)]
pub struct ModelClass {
    pub class: u32,
    /// Its model's rest palette (palette entries).
    pub palette_offset: u32,
    pub joints: u32,
    pub bones: u32,
    /// Its levels of detail, the full one included.
    pub levels: u32,
    /// Its full level's region of the visible list; level `l`'s is
    /// `l * REGIONS * rows` entries further.
    pub visible_base: u32,
    /// The most rows it is drawn for at once: a region's entries.
    pub rows: u32,
    /// Its commands (indices into [`ModelSet::draws`]), level by level,
    /// each level's in its model's primitive order.
    pub commands: Vec<u32>,
}

pub struct ModelSet {
    /// Vertex words, then the indices from [`Self::index_offset`].
    pub geometry: OwnedBuffer,
    pub index_offset: u64,
    pub materials: OwnedBuffer,
    /// Per triangle of the indices its slot in its class's commands
    /// ([`ModelClass::commands`]; the same in every class drawn with its
    /// model), two u16 a word: the visibility buffer names a triangle, and
    /// the scene module's resolve finds its draw record through this.
    pub triangle_table: OwnedBuffer,
    pub class_table: OwnedBuffer,
    pub draw_table: OwnedBuffer,
    pub class_commands: OwnedBuffer,
    /// The animation table, vec4s: per model its bones, joints, clips,
    /// masks and rest transforms ([`animation`]).
    pub anim: OwnedBuffer,
    /// How many lights the classes have (`units_lights.comp` appends them).
    pub light_count: u32,
    /// Per unit class, the range of its model's lights in the table
    /// (first, count); the host's light offsets use it.
    pub class_lights: Vec<[u32; 2]>,
    /// `class_lights` and `model_lights` as the models' set binds them.
    pub class_light_table: OwnedBuffer,
    pub model_light_table: OwnedBuffer,
    images: Vec<OwnedImage>,
    pub classes: Vec<ModelClass>,
    /// Every command, in its pipeline group's order.
    pub draws: Vec<Draw>,
    /// Commands a pipeline draws, in order: opaque with back faces culled,
    /// opaque two-sided, alpha-masked culled, alpha-masked two-sided.
    pub groups: [u32; 4],
    /// The models' rest palettes: palette entries before the units' ranges.
    pub rest_len: u32,
    /// The most joints of a model with joints (each posed unit needs that
    /// many palette entries).
    pub max_joints: u32,
    /// The rest palettes, 12 floats per entry.
    rest: Vec<f32>,
    /// The indirect buffer's initial contents: the models' commands
    /// (instance counts 0), then again for each shadow cascade, then for
    /// the water overlay (at [`overlay_offset`]).
    pub template: Vec<u8>,
    /// Model class (index into `classes`) of each unit class.
    pub class_model: Vec<Option<usize>>,
}

/// glTF's sampler as Vulkan's.
fn sampler_info(s: &Sampler) -> vk::SamplerCreateInfo<'static> {
    let filter = |f: Filter| match f {
        Filter::Nearest => vk::Filter::NEAREST,
        Filter::Linear => vk::Filter::LINEAR,
    };
    let wrap = |w: Wrap| match w {
        Wrap::Repeat => vk::SamplerAddressMode::REPEAT,
        Wrap::MirroredRepeat => vk::SamplerAddressMode::MIRRORED_REPEAT,
        Wrap::ClampToEdge => vk::SamplerAddressMode::CLAMP_TO_EDGE,
    };
    vk::SamplerCreateInfo::default()
        .mag_filter(filter(s.mag))
        .min_filter(filter(s.min))
        .mipmap_mode(match s.mip {
            Some(Filter::Linear) => vk::SamplerMipmapMode::LINEAR,
            _ => vk::SamplerMipmapMode::NEAREST,
        })
        .address_mode_u(wrap(s.wrap_s))
        .address_mode_v(wrap(s.wrap_t))
        .address_mode_w(vk::SamplerAddressMode::REPEAT)
        // No mipmapping: the base level only.
        .max_lod(if s.mip.is_some() { vk::LOD_CLAMP_NONE } else { 0.0 })
}

/// Footprint radius and bounding sphere (centre, radius) of `model` at
/// rest, in model units.
pub fn fit(model: &Model) -> (f32, [f32; 4]) {
    let (min, max) = (glam::Vec3::from(model.bounds.min), glam::Vec3::from(model.bounds.max));
    let footprint = model.footprint();
    let centre = (min + max) * 0.5;
    let radius = (max - min).length() * 0.5;
    (footprint, [centre.x, centre.y, centre.z, radius])
}

/// The rows of an affine matrix (its last row dropped): a palette entry.
pub fn rows(m: Mat4) -> [f32; 12] {
    let mut out = [0.0; 12];
    for i in 0..3 {
        out[i * 4..i * 4 + 4].copy_from_slice(&m.row(i).to_array());
    }
    out
}

/// Append `model`'s bones and joints to the animation table; its
/// `GpuClass::pose`. The layout (vec4s; `shaders/units_models.glsl`):
/// * bones: rest matrix rows 0..2, then (parent, depth below the root, 0,
///   0), as bits;
/// * joints: inverse bind rows 0..2, then (bone, 0, 0, 0).
///
/// The clips are not here: the scene module packs them from the model API
/// (`ae_render_abi` model imports) in its own layout.
pub fn animation(model: &Model, anim: &mut Vec<[f32; 4]>) -> [u32; 4] {
    let word = |u: u32| f32::from_bits(u);
    let bone_base = anim.len() as u32;
    // Parents come before children (`Model::validate`).
    let mut depth = Vec::with_capacity(model.bones.len());
    for b in &model.bones {
        let r = rows(Mat4::from_cols_array(&b.rest));
        let d = b.parent.map_or(0, |p| depth[p as usize] + 1);
        depth.push(d);
        anim.extend([
            [r[0], r[1], r[2], r[3]],
            [r[4], r[5], r[6], r[7]],
            [r[8], r[9], r[10], r[11]],
            [word(b.parent.unwrap_or(u32::MAX)), word(d), 0.0, 0.0],
        ]);
    }
    let joint_base = anim.len() as u32;
    for j in &model.joints {
        let r = rows(Mat4::from_cols_array(&j.inverse_bind));
        anim.extend([
            [r[0], r[1], r[2], r[3]],
            [r[4], r[5], r[6], r[7]],
            [r[8], r[9], r[10], r[11]],
            [word(j.bone), 0.0, 0.0, 0.0],
        ]);
    }
    [bone_base, model.bones.len() as u32, joint_base, 0]
}

/// Images made so far, destroyed if building fails. Samplers are the
/// registry's: it deduplicates them by their settings (M15).
struct Textures<'a> {
    gpu: &'a GpuDevice,
    bindless: &'a mut Bindless,
    images: Vec<OwnedImage>,
    /// The global sampled index of each image.
    image_indices: Vec<u32>,
    /// (unique model, texture) → image.
    image_of: Vec<(usize, u32, usize)>,
    /// KTX2 file → image: models with a texture in common (a wreck and the
    /// model it was) share its image.
    image_by: HashMap<Vec<u8>, usize>,
}

impl Textures<'_> {
    fn sampler(&mut self, s: &Sampler) -> Result<u32> {
        Ok(self.bindless.sampler(&sampler_info(s))?.index)
    }

    /// The descriptor slot (from 1) of `r`, the UV set and the transform.
    fn slot(&mut self, model: &Model, m: usize, r: &Option<TextureRef>) -> Result<(u32, u32, u32, [[f32; 4]; 2])> {
        let Some(r) = r else {
            // The global white fallback and the linear sampler.
            return Ok((0, 0, 0, [[1.0, 0.0, 0.0, 1.0], [0.0; 4]]));
        };
        let image = match self.image_of.iter().find(|&&(mm, t, _)| mm == m && t == r.texture) {
            Some(&(_, _, i)) => i,
            None => {
                let bytes = model.textures.get(r.texture as usize).context("texture index")?;
                if let Some(&i) = self.image_by.get(bytes) {
                    self.image_of.push((m, r.texture, i));
                    return self.sampled(i, r);
                }
                let tex = ktx::read(bytes).with_context(|| format!("texture {}", r.texture))?;
                let compressed = tex.format.block().is_some_and(|(w, _)| w > 1);
                ensure!(
                    !compressed || self.gpu.texture_compression_bc,
                    "texture {} is block-compressed and the device has no textureCompressionBC",
                    r.texture
                );
                let levels: Vec<&[u8]> = tex.levels.iter().map(Vec::as_slice).collect();
                let format = vk::Format::from_raw(tex.format.0 as i32);
                // An uncompressed texture with level 0 alone (a model built by
                // hand: ae_gltf encodes PNG and JPEG to BC7 with their mips)
                // gets its mips on the GPU; others bring theirs.
                let image = if levels.len() == 1 && !compressed && tex.width.max(tex.height) > 1 {
                    upload::image_mipped(
                        self.gpu,
                        format,
                        tex.width,
                        tex.height,
                        &levels,
                        upload::MipFilter::Average,
                        vk::ImageViewType::TYPE_2D,
                        "model texture",
                    )?
                } else {
                    upload::image(self.gpu, format, tex.width, tex.height, &levels, "model texture")?
                };
                let image_index = self
                    .bindless
                    .sampled_2d(image.view, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)?
                    .0
                    .index;
                self.images.push(image);
                self.image_indices.push(image_index);
                self.image_of.push((m, r.texture, self.images.len() - 1));
                self.image_by.insert(bytes.clone(), self.images.len() - 1);
                self.images.len() - 1
            }
        };
        self.sampled(image, r)
    }

    /// `image` as `r` samples it.
    fn sampled(&mut self, image: usize, r: &TextureRef) -> Result<(u32, u32, u32, [[f32; 4]; 2])> {
        let sampler = self.sampler(&r.sampler)?;
        let t = r.transform.map_or([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], |t| t.matrix());
        Ok((
            self.image_indices[image],
            sampler,
            r.uv,
            [[t[0][0], t[0][1], t[1][0], t[1][1]], [t[2][0], t[2][1], 0.0, 0.0]],
        ))
    }

    fn destroy(&mut self) {
        for image in &mut self.images {
            image.destroy(self.gpu);
        }
    }
}

fn gpu_material(mat: &ae_model::Material, tex: &mut Textures<'_>, model: &Model, m: usize) -> Result<GpuMaterial> {
    let mut g = GpuMaterial {
        base_color: mat.base_color,
        emissive: [mat.emissive[0], mat.emissive[1], mat.emissive[2], -1.0],
        params: [
            mat.normal_scale,
            mat.occlusion_strength,
            mat.double_sided as u32 as f32,
            (mat.name == CLASS_COLOUR) as u32 as f32,
        ],
        pbr: [
            mat.metallic,
            mat.roughness,
            mat.object_normals as u32 as f32,
            mat.transmission,
        ],
        tex: [0; 4],
        uv: [0; 4],
        tex2: [0; 4],
        uv2: [0; 4],
        xform: [[0.0; 4]; 8],
        xform2: [[0.0; 4]; 2],
        tex_sampler: [0; 4],
        tex2_sampler: [0; 4],
    };
    let refs = [
        &mat.base_color_texture,
        &mat.normal_texture,
        &mat.occlusion_texture,
        &mat.emissive_texture,
    ];
    for (k, r) in refs.into_iter().enumerate() {
        let (image, sampler, uv, x) = tex.slot(model, m, r)?;
        g.tex[k] = image;
        g.tex_sampler[k] = sampler;
        g.uv[k] = uv;
        g.xform[2 * k] = x[0];
        g.xform[2 * k + 1] = x[1];
    }
    let (image, sampler, uv, x) = tex.slot(model, m, &mat.metallic_roughness_texture)?;
    g.tex2[0] = image;
    g.tex2_sampler[0] = sampler;
    g.uv2[0] = uv;
    g.xform2 = x;
    match mat.alpha {
        AlphaMode::Opaque => {}
        AlphaMode::Mask { cutoff } => g.emissive[3] = cutoff,
        AlphaMode::Blend => {
            eprintln!(
                "[models] material `{}` blends: drawn as a mask at 0.5 (blending is not drawn yet)",
                mat.name
            );
            g.emissive[3] = 0.5;
        }
    }
    Ok(g)
}

impl ModelSet {
    /// Regions of the visible list per model class and level of detail:
    /// the camera's, then one per shadow cascade, each of its class's rows.
    pub const REGIONS: u32 = 1 + CASCADES;

    /// Entries of the visible list: each model class's levels' regions.
    pub fn visible_len(&self) -> u64 {
        let entries: u64 = self.classes.iter().map(|c| c.levels as u64 * c.rows as u64).sum();
        Self::REGIONS as u64 * entries
    }

    /// `models[class]` for each unit class (`None`: not drawn; the scene's
    /// units give every class one, the placeholder by default); `most[class]`
    /// rows per visible-list region of the class.
    pub fn new(
        gpu: &GpuDevice,
        bindless: &mut Bindless,
        models: &[Option<Arc<Model>>],
        most: &[u32],
        max_classes: usize,
    ) -> Result<Self> {
        ensure!(
            gpu.gpu_driven,
            "the units' models need multiDrawIndirect and shaderDrawParameters"
        );
        let mut tex = Textures {
            gpu,
            bindless,
            images: Vec::new(),
            image_indices: Vec::new(),
            image_of: Vec::new(),
            image_by: HashMap::new(),
        };
        match Self::build(gpu, models, most, max_classes, &mut tex) {
            Ok(set) => Ok(set),
            Err(err) => {
                tex.destroy();
                Err(err)
            }
        }
    }

    fn build(
        gpu: &GpuDevice,
        models: &[Option<Arc<Model>>],
        most: &[u32],
        max_classes: usize,
        tex: &mut Textures<'_>,
    ) -> Result<Self> {
        // Unique models: their vertex words, indices and materials.
        let mut unique: Vec<Arc<Model>> = Vec::new();
        let mut words: Vec<u32> = Vec::new();
        let mut indices: Vec<u32> = Vec::new();
        // Per triangle of `indices` its slot in its class's commands (the
        // same for every class drawn with its model): level by level, two a
        // primitive (culled, two-sided).
        let mut slots: Vec<u16> = Vec::new();
        let mut materials: Vec<GpuMaterial> = Vec::new();
        // Per unique model: per level and primitive (its streams placed in
        // the buffer; first index and index count of its culled and its
        // two-sided triangles); the base material.
        type Level = Vec<(GpuDraw, [(u32, u32); 2])>;
        let mut placed: Vec<(Vec<Level>, u32)> = Vec::new();
        // Per unique model: its rest palette offset, its animation table
        // entry (`GpuClass::pose`), its cull sphere, its lights.
        struct Posed {
            rest_offset: u32,
            pose: [u32; 4],
            sphere: [f32; 4],
            lights: Vec<GpuModelLight>,
        }
        let mut posed: Vec<Posed> = Vec::new();
        let mut anim: Vec<[f32; 4]> = Vec::new();
        let mut rest: Vec<f32> = Vec::new();
        let mut max_joints = 0u32;
        for model in models.iter().take(max_classes) {
            let Some(model) = model else { continue };
            if unique.iter().any(|u| Arc::ptr_eq(u, model)) {
                continue;
            }
            let m = unique.len();
            model.validate().context("model")?;
            ensure!(!model.primitives.is_empty(), "a unit model without triangles");
            // Each level's primitives: their own vertices and indices.
            ensure!(
                model.levels() <= MAX_LEVELS,
                "a unit model with {} levels of detail, at most {MAX_LEVELS}",
                model.levels()
            );
            let per_level = 2 * model.primitives.len();
            ensure!(
                model.levels() * per_level <= 1 << 16,
                "a unit model with {} levels of {} primitives: the triangles' slots are u16",
                model.levels(),
                model.primitives.len()
            );
            let levels: Vec<Level> = (0..model.levels())
                .map(|level| {
                    (0..model.primitives.len())
                        .map(|p| {
                            let base = words.len() as u32;
                            let block = model
                                .gpu_block(&model.level_primitive(level, p))
                                .with_context(|| format!("level {level}, primitive {p}"))?;
                            // Blocks end on 16 bytes, so each starts on them.
                            ensure!(
                                (base as usize).is_multiple_of(ae_model::gpu::ALIGN_WORDS),
                                "a vertex block off 16 bytes"
                            );
                            words.extend_from_slice(&block.words);
                            let mut record = GpuDraw::default();
                            record.streams(&block.streams, base);
                            // Culled, and two-sided (a double-sided
                            // material's open pieces).
                            let (lists, _) = model.sided_indices(level, p);
                            let mut side = 0usize;
                            let parts = lists.map(|list| {
                                let first = indices.len() as u32;
                                indices.extend_from_slice(&list);
                                let slot = (level * per_level + 2 * p + side) as u16;
                                slots.resize(indices.len() / 3, slot);
                                side += 1;
                                (first, list.len() as u32)
                            });
                            Ok((record, parts))
                        })
                        .collect::<Result<_>>()
                })
                .collect::<Result<_>>()?;
            placed.push((levels, materials.len() as u32));
            for mat in &model.materials {
                materials.push(gpu_material(mat, tex, model, m)?);
            }
            let rest_offset = (rest.len() / 12) as u32;
            rest.extend(ae_model::pose::rest_palette(model).iter().flat_map(|p| rows(*p)));
            let pose = animation(model, &mut anim);
            let (footprint, mut sphere) = fit(model);
            if !model.clips.is_empty() {
                let reach = ae_model::pose::animated_radius(model, glam::Vec3::new(sphere[0], sphere[1], sphere[2]));
                sphere[3] = sphere[3].max(reach * ANIMATED_MARGIN);
            }
            if !model.joints.is_empty() {
                max_joints = max_joints.max(model.joints.len() as u32);
            }
            let sphere = sphere.map(|v| v / footprint);
            let lights = model
                .lights
                .iter()
                .map(|l| GpuModelLight {
                    color: [l.color[0], l.color[1], l.color[2], l.range],
                    params: [
                        if l.kind == ae_model::LightKind::Spot {
                            l.inner_angle.cos()
                        } else {
                            1.0
                        },
                        if l.kind == ae_model::LightKind::Spot {
                            l.outer_angle.cos()
                        } else {
                            1.0
                        },
                        l.size.max(1e-3),
                    ],
                    meta: l.joint | ((if l.kind == ae_model::LightKind::Spot { 2 } else { 1 }) << 16),
                    energy: [l.intensity, 0.0, 0.0, 0.0],
                })
                .collect();
            posed.push(Posed {
                rest_offset,
                pose,
                sphere,
                lights,
            });
            unique.push(model.clone());
        }

        // Classes, palette ranges, commands (opaque first) and records.
        let mut classes: Vec<ModelClass> = Vec::new();
        let mut table = vec![GpuClass::default(); max_classes];
        let mut class_model = vec![None; max_classes];
        let mut class_lights = vec![[0u32; 2]; max_classes];
        let mut model_lights: Vec<GpuModelLight> = Vec::new();
        // (pipeline group, model class, level, command in the level, draw
        // record, command)
        let mut pending: Vec<(usize, usize, usize, usize, GpuDraw, Draw)> = Vec::new();
        // Entries of the visible list given out so far.
        let mut entries = 0u32;
        for (c, model) in models.iter().take(max_classes).enumerate() {
            let Some(model) = model else { continue };
            let m = unique.iter().position(|u| Arc::ptr_eq(u, model)).unwrap();
            let (levels, base_material) = &placed[m];
            // Per model class and level the camera's region and one per
            // shadow cascade.
            let rows = most[c];
            let visible_base = entries;
            for (level, prims) in levels.iter().enumerate() {
                let level_base = visible_base + level as u32 * Self::REGIONS * rows;
                for (k, (p, &(streams, parts))) in model.primitives.iter().zip(prims).enumerate() {
                    let masked = !matches!(model.materials[p.material as usize].alpha, AlphaMode::Opaque);
                    let record = GpuDraw {
                        material: base_material + p.material,
                        class: c as u32,
                        visible_base: level_base,
                        level: level as u32,
                        ..streams
                    };
                    // Culled, then two-sided (possibly empty: every level
                    // has two commands a primitive).
                    for (side, (first_index, index_count)) in parts.into_iter().enumerate() {
                        pending.push((
                            2 * usize::from(masked) + side,
                            classes.len(),
                            level,
                            2 * k + side,
                            record,
                            Draw {
                                class: c as u32,
                                level: level as u32,
                                index_count,
                                first_index,
                            },
                        ));
                    }
                }
            }
            entries += levels.len() as u32 * Self::REGIONS * rows;
            let (mut lod_error, mut lod_triangles) = ([[0.0; 4]; 2], [[0u32; 4]; 2]);
            let (footprint, _) = fit(model);
            for (k, lod) in model.lods.iter().enumerate() {
                lod_error[k / 4][k % 4] = lod.error / footprint;
            }
            for (k, level) in levels.iter().enumerate().take(MAX_LEVELS - 1) {
                lod_triangles[k / 4][k % 4] = level.iter().map(|&(_, [a, b])| (a.1 + b.1) / 3).sum();
            }
            let Posed {
                rest_offset,
                pose,
                sphere,
                lights,
            } = &posed[m];
            let joints = model.joints.len() as u32;
            table[c] = GpuClass {
                sphere: *sphere,
                cmd: [0, 2 * model.primitives.len() as u32, *rest_offset, joints],
                fit: [1.0 / footprint, 0.0, 0.0, 0.0],
                pose: *pose,
                levels: [levels.len() as u32, rows, 0, 0],
                lod_error,
                lod_triangles,
            };
            if !lights.is_empty() {
                class_lights[c] = [model_lights.len() as u32, lights.len() as u32];
                model_lights.extend_from_slice(lights);
            }
            class_model[c] = Some(classes.len());
            classes.push(ModelClass {
                class: c as u32,
                palette_offset: *rest_offset,
                joints,
                bones: model.bones.len() as u32,
                levels: levels.len() as u32,
                visible_base,
                rows,
                commands: vec![u32::MAX; levels.len() * 2 * model.primitives.len()],
            });
        }
        // Stable: within each pipeline, classes and primitives in order.
        pending.sort_by_key(|&(group, ..)| group);
        let mut groups = [0u32; 4];
        for &(group, ..) in &pending {
            groups[group] += 1;
        }
        let mut template: Vec<u8> = Vec::new();
        let (mut records, mut draws) = (Vec::new(), Vec::new());
        for (k, (_, mc, level, primitive, record, draw)) in pending.into_iter().enumerate() {
            let per_level = classes[mc].commands.len() / classes[mc].levels as usize;
            classes[mc].commands[level * per_level + primitive] = k as u32;
            for w in [draw.index_count, 0, draw.first_index, 0, 0] {
                template.extend_from_slice(&w.to_le_bytes());
            }
            records.push(record);
            draws.push(draw);
        }
        // Each cascade's copy of the commands (counted by the cull, drawn by
        // the shadow caster), then the water overlay's (refraction frames:
        // blips and ghosts, drawn after the water).
        let camera = template.clone();
        for _ in 0..CASCADES {
            template.extend_from_slice(&camera);
        }
        debug_assert_eq!(template.len() as u64, overlay_offset(draws.len() as u32));
        template.extend_from_slice(&camera);
        debug_assert!(classes.iter().all(|c| !c.commands.contains(&u32::MAX)));
        // Every triangle's slot leads back to its own command in every
        // class drawn with its model (the visibility buffer's resolve finds
        // the draw record this way).
        debug_assert!(classes.iter().all(|mc| {
            mc.commands.iter().enumerate().all(|(slot, &k)| {
                let d = draws[k as usize];
                (d.first_index / 3..(d.first_index + d.index_count) / 3).all(|t| usize::from(slots[t as usize]) == slot)
            })
        }));
        let mut class_commands = Vec::new();
        for mc in &classes {
            table[mc.class as usize].cmd[0] = class_commands.len() as u32;
            class_commands.extend_from_slice(&mc.commands);
        }

        // The geometry: vertex words, then the indices (16-byte aligned).
        let mut geometry: Vec<u8> = pipeline::slice_bytes(&words).to_vec();
        geometry.resize(geometry.len().next_multiple_of(16), 0);
        let index_offset = geometry.len() as u64;
        geometry.extend_from_slice(pipeline::slice_bytes(&indices));
        debug_assert_eq!(slots.len() * 3, indices.len());
        // The slots two a word (a u32 storage buffer, at least one).
        let mut triangle_slots: Vec<u32> = slots
            .chunks(2)
            .map(|p| u32::from(p[0]) | (u32::from(p.get(1).copied().unwrap_or(0)) << 16))
            .collect();
        if triangle_slots.is_empty() {
            triangle_slots.push(0);
        }
        let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let mut made: Vec<OwnedBuffer> = Vec::new();
        let result = (|| -> Result<()> {
            made.push(upload::buffer(
                gpu,
                &geometry,
                storage | vk::BufferUsageFlags::INDEX_BUFFER,
                "model geometry",
            )?);
            made.push(upload::buffer(
                gpu,
                pipeline::slice_bytes(&materials),
                storage,
                "model materials",
            )?);
            made.push(upload::buffer(
                gpu,
                pipeline::slice_bytes(&triangle_slots),
                storage,
                "model triangles",
            )?);
            made.push(upload::buffer(
                gpu,
                pipeline::slice_bytes(&table),
                storage,
                "model classes",
            )?);
            made.push(upload::buffer(
                gpu,
                pipeline::slice_bytes(&records),
                storage,
                "model draws",
            )?);
            made.push(upload::buffer(
                gpu,
                pipeline::slice_bytes(&class_commands),
                storage,
                "model class commands",
            )?);
            made.push(upload::buffer(
                gpu,
                pipeline::slice_bytes(&anim),
                storage,
                "model animation",
            )?);
            made.push(upload::buffer(
                gpu,
                pipeline::slice_bytes(&class_lights),
                storage,
                "model class lights",
            )?);
            made.push(upload::buffer(
                gpu,
                pipeline::slice_bytes(&model_lights),
                storage,
                "model lights",
            )?);
            Ok(())
        })();
        if let Err(err) = result {
            for b in &mut made {
                b.destroy(gpu);
            }
            return Err(err);
        }
        let [
            geometry,
            materials,
            triangle_table,
            class_table,
            draw_table,
            class_commands,
            anim,
            class_light_table,
            model_light_table,
        ]: [OwnedBuffer; 9] = made.try_into().ok().unwrap();
        Ok(Self {
            geometry,
            index_offset,
            materials,
            triangle_table,
            class_table,
            draw_table,
            class_commands,
            anim,
            light_count: model_lights.len() as u32,
            class_lights,
            class_light_table,
            model_light_table,
            images: std::mem::take(&mut tex.images),
            classes,
            draws,
            groups,
            rest_len: (rest.len() / 12) as u32,
            max_joints,
            rest,
            template,
            class_model,
        })
    }

    /// The camera's model commands.
    pub fn commands(&self) -> u32 {
        self.draws.len() as u32
    }

    /// The palette buffer's head: each model's rest palette (written once;
    /// units at rest point at it).
    pub fn rest_palettes(&self) -> &[u8] {
        pipeline::slice_bytes(&self.rest)
    }

    /// The palette's layout for `capacity` units: the first entry of the
    /// units' ranges, and the entries in all.
    pub fn palette_layout(&self, capacity: u32) -> (u64, u64) {
        let ranges = self.rest_len as u64;
        (ranges, ranges + capacity as u64 * self.max_joints as u64)
    }

    pub fn destroy(&mut self, gpu: &GpuDevice) {
        for image in &mut self.images {
            image.destroy(gpu);
        }
        for b in [
            &mut self.geometry,
            &mut self.materials,
            &mut self.triangle_table,
            &mut self.class_table,
            &mut self.draw_table,
            &mut self.class_commands,
            &mut self.anim,
            &mut self.class_light_table,
            &mut self.model_light_table,
        ] {
            b.destroy(gpu);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_lights_match_the_shader_layout() {
        // std430 in units_lights.glsl: vec4, vec3 + uint, vec4.
        assert_eq!(std::mem::size_of::<GpuModelLight>(), 48);
        assert_eq!(std::mem::offset_of!(GpuModelLight, color), 0);
        assert_eq!(std::mem::offset_of!(GpuModelLight, params), 16);
        assert_eq!(std::mem::offset_of!(GpuModelLight, meta), 28);
        assert_eq!(std::mem::offset_of!(GpuModelLight, energy), 32);
    }

    #[test]
    fn classes_and_draws_match_the_shader_layout() {
        // std430 in units_models.glsl: ModelClass is nine vec4s (the
        // sphere, cmd, fit, pose, levels, lodError[2], lodTriangles[2]);
        // DrawRecord 20 scalars.
        assert_eq!(std::mem::size_of::<GpuClass>(), 144);
        assert_eq!(std::mem::offset_of!(GpuClass, sphere), 0);
        assert_eq!(std::mem::offset_of!(GpuClass, cmd), 16);
        assert_eq!(std::mem::offset_of!(GpuClass, fit), 32);
        assert_eq!(std::mem::offset_of!(GpuClass, pose), 48);
        assert_eq!(std::mem::offset_of!(GpuClass, levels), 64);
        assert_eq!(std::mem::offset_of!(GpuClass, lod_error), 80);
        assert_eq!(std::mem::offset_of!(GpuClass, lod_triangles), 112);
        assert_eq!(std::mem::size_of::<GpuDraw>(), 80);
        assert_eq!(std::mem::offset_of!(GpuDraw, level), 12);
        assert_eq!(std::mem::offset_of!(GpuDraw, position), 16);
        assert_eq!(std::mem::offset_of!(GpuDraw, uv), 24);
        assert_eq!(std::mem::offset_of!(GpuDraw, color_const), 44);
        assert_eq!(std::mem::offset_of!(GpuDraw, uv_range), 48);
    }

    #[test]
    fn materials_match_the_shader_layout() {
        // std430 in units_models.glsl: six vec4s, the arrays, then the
        // global sampler indices.
        assert_eq!(std::mem::size_of::<GpuMaterial>(), 320);
        assert_eq!(std::mem::offset_of!(GpuMaterial, base_color), 0);
        assert_eq!(std::mem::offset_of!(GpuMaterial, emissive), 16);
        assert_eq!(std::mem::offset_of!(GpuMaterial, params), 32);
        assert_eq!(std::mem::offset_of!(GpuMaterial, pbr), 48);
        assert_eq!(std::mem::offset_of!(GpuMaterial, tex), 64);
        assert_eq!(std::mem::offset_of!(GpuMaterial, uv), 80);
        assert_eq!(std::mem::offset_of!(GpuMaterial, tex2), 96);
        assert_eq!(std::mem::offset_of!(GpuMaterial, uv2), 112);
        assert_eq!(std::mem::offset_of!(GpuMaterial, xform), 128);
        assert_eq!(std::mem::offset_of!(GpuMaterial, xform2), 256);
        assert_eq!(std::mem::offset_of!(GpuMaterial, tex_sampler), 288);
        assert_eq!(std::mem::offset_of!(GpuMaterial, tex2_sampler), 304);
    }
}
