//! The decals' content, as engine inputs: the atlas the client loaded
//! (Recoil's scars, or the generated scorch mark), its surface and tangent
//! normals, the relief's cone maps (baked on the GPU and cached), and each
//! layer's material. The scene module places, lists and draws the decals.
//!
//! | input | what |
//! | --- | --- |
//! | `engine.decals.atlas` | RGBA8 sRGB array, one layer per decal image, mipped by coverage |
//! | `engine.decals.surface` | RGBA8 array: height, roughness, glow, coverage-weighted |
//! | `engine.decals.normals` | RG16 SNORM array: tangent normals |
//! | `engine.decals.cones` | RGBA32F array: the relief's cone maps |
//! | `engine.decals.materials` | per layer `[metallic, ?, height lo, height hi]` (`vec4`) |
//!
//! Settings: `decals=CAPACITY`, `decals.layers=N`, `decals.scars=LAYER:BLEND,...`
//! (the layers explosions scar with, `0` replace, `1` modulate).

use super::inputs::{InputSet, Sampled};
use crate::bindless::Bindless;
use crate::decals::{Blend, DecalAtlas};
use crate::device::GpuDevice;
use crate::memory::{OwnedBuffer, OwnedImage};
use crate::pipeline::slice_bytes;
use crate::upload::{self, MipFilter};
use anyhow::Result;
use ash::vk;
use std::sync::Arc;

struct Images {
    atlas: OwnedImage,
    surface: OwnedImage,
    normals: OwnedImage,
    cones: OwnedImage,
    materials: OwnedBuffer,
}

/// The decal atlas and the scars' layers.
pub struct Decals {
    atlas: Arc<DecalAtlas>,
    /// The layers explosions scar with, and how each blends.
    pub scars: Vec<(u32, Blend)>,
    /// Most decals at once.
    pub capacity: u32,
    images: Option<Images>,
}

impl Decals {
    /// `atlas`: `None` is the generated atlas (128², the scorch mark).
    pub fn new(atlas: Option<Arc<DecalAtlas>>, scars: Vec<(u32, Blend)>, capacity: u32) -> Self {
        Self {
            atlas: atlas.unwrap_or_else(|| Arc::new(crate::decals::default_atlas(128))),
            scars,
            capacity,
            images: None,
        }
    }

    /// Upload the atlas (master's terrain renderer did this) and register
    /// the inputs.
    pub fn create(&mut self, gpu: &GpuDevice, bindless: &mut Bindless, set: &mut InputSet) -> Result<()> {
        self.destroy(gpu);
        let atlas = &*self.atlas;
        atlas.validate().map_err(anyhow::Error::msg)?;
        // Mip 0 of each layer; the mips are made on the GPU.
        let colour: Vec<&[u8]> = atlas.colour.iter().map(|l| l.as_flattened()).collect();
        let layers: Vec<_> = atlas.gpu_surfaces().collect();
        let surface: Vec<&[u8]> = layers.iter().map(|l| l.material.as_flattened()).collect();
        let normals: Vec<&[u8]> = layers.iter().map(|l| l.normals.as_flattened()).collect();
        let array = vk::ImageViewType::TYPE_2D_ARRAY;
        let size = atlas.size;
        let mipped = |format, texels: &[&[u8]], filter, name| {
            upload::image_mipped(gpu, format, size, size, texels, filter, array, name)
        };
        let mut materials = atlas.gpu_materials();
        for &layer in &atlas.height_layers {
            let (lo, hi) = atlas.surface[layer as usize]
                .iter()
                .fold((128u8, 128u8), |(lo, hi), t| (lo.min(t[0]), hi.max(t[0])));
            materials[layer as usize][2] = f32::from(lo) / 255.0;
            materials[layer as usize][3] = f32::from(hi) / 255.0;
        }
        let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let images = Images {
            atlas: mipped(vk::Format::R8G8B8A8_SRGB, &colour, MipFilter::Coverage, "decal atlas")?,
            surface: mipped(
                vk::Format::R8G8B8A8_UNORM,
                &surface,
                MipFilter::Average,
                "decal surface",
            )?,
            normals: mipped(
                vk::Format::R16G16_SNORM,
                &normals,
                MipFilter::NormalSigned,
                "decal tangent normals",
            )?,
            cones: crate::decals_relief::upload_cones(gpu, atlas, &layers)?,
            materials: upload::buffer(gpu, slice_bytes(&materials), storage, "decal materials")?,
        };
        set.image(bindless, "engine.decals.atlas", &images.atlas, Sampled::Array)?;
        set.image(bindless, "engine.decals.surface", &images.surface, Sampled::Array)?;
        set.image(bindless, "engine.decals.normals", &images.normals, Sampled::Array)?;
        set.image(bindless, "engine.decals.cones", &images.cones, Sampled::Array)?;
        let m = &images.materials;
        set.buffer(bindless, "engine.decals.materials", &[(m.buffer, m.size)], storage)?;
        self.images = Some(images);
        Ok(())
    }

    /// The module's settings: the capacity, the layers, the scars' layers.
    pub fn settings(&self) -> String {
        let scars: Vec<String> = self
            .scars
            .iter()
            .map(|(layer, blend)| format!("{layer}:{}", u8::from(*blend == Blend::Modulate)))
            .collect();
        format!(
            "decals={}\ndecals.layers={}\ndecals.scars={}\n",
            self.capacity,
            self.atlas.colour.len(),
            scars.join(",")
        )
    }

    pub fn destroy(&mut self, gpu: &GpuDevice) {
        if let Some(mut i) = self.images.take() {
            for image in [&mut i.atlas, &mut i.surface, &mut i.normals, &mut i.cones] {
                image.destroy(gpu);
            }
            i.materials.destroy(gpu);
        }
    }
}
