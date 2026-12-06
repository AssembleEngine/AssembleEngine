//! The ground as engine inputs: what the engine computes from the map on
//! the CPU (heights, the LOD's bound pyramid and errors, materials) and
//! the tileset it generated, as images a scene module samples. Terrain
//! edits land here (with the GPU idle), and the module hears of them
//! through [`ae_render_abi::module::FRAME_GROUND_CHANGED`], with the
//! corners they changed and the map's height range in its frame block
//! ([`Ground::frame_edits`]): bakes over the ground (the hills' shadows)
//! rerun where they can differ.
//!
//! | Input | Image |
//! |---|---|
//! | `engine.ground.heights` | R32F, one texel per corner: the normalised height |
//! | `engine.ground.pyramid` | RGBA32F with mips: the LOD's min/max bounds |
//! | `engine.ground.errors` | R32F with mips: the LOD's errors |
//! | `engine.ground.materials` | R8_UINT, one per cell (1×1 without) |
//! | `engine.tileset.albedo`, `engine.tileset.normals` | sRGB and RG8 arrays with mips (1×1 without) |
//! | `engine.tileset.noise` | R8 with mips: the anti-tiling noise (1×1 without) |
//! | `engine.tileset.table` | the tileset's uniform block (`TilesetUbo`) |
//!
//! [`Ground::settings`] tells the module the map's shape: `ground.cells`,
//! `ground.root`, `ground.cell`, `ground.height` (scale, offset),
//! `ground.water` (a level or `none`), `ground.materials`, `ground.shadows`,
//! `tileset`, and the sun's angular diameter in degrees, `sun.angle` (the
//! module's hills' and units' penumbrae take it; `ground.shadows` says the
//! hills cast shadows at all).

use super::inputs::{InputSet, Sampled};
use crate::bindless::Bindless;
use crate::device::GpuDevice;
use crate::memory::{OwnedBuffer, OwnedImage};
use crate::terrain::info::TerrainUpdate;
use crate::terrain::tileset::{TILESET_UBO_BYTES, Tileset, TilesetUbo};
use crate::terrain::view::{TerrainEdits, TerrainSource};
use crate::upload::{self, MipFilter};
use ae_render_abi::module::MAX_GROUND_EDITS;
use anyhow::{Context as _, Result};
use ash::vk;
use std::fmt::Write as _;
use std::sync::{Arc, Mutex};

/// The pyramid's base level (`terrain_common.glsl`'s `PYRAMID_BASE_LEVEL`).
const PYRAMID_BASE_LEVEL: u32 = 2;

fn slice_bytes<T: Copy>(values: &[T]) -> &[u8] {
    // Safety: plain-old-data (integers and floats) only.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values)) }
}

struct Images {
    heights: OwnedImage,
    pyramid: OwnedImage,
    errors: OwnedImage,
    materials: OwnedImage,
    albedo: OwnedImage,
    normals: OwnedImage,
    noise: OwnedImage,
    table: OwnedBuffer,
    /// On a map with water: the seabed's layers, the caustic web, and the
    /// surface's detail (static map, ripple frames, foam).
    water: Option<[OwnedImage; 5]>,
}

pub struct Ground {
    pub source: Arc<TerrainSource>,
    tileset: Option<Arc<Tileset>>,
    /// The hills cast shadows.
    shadows: bool,
    pub edits: Arc<Mutex<TerrainEdits>>,
    images: Option<Images>,
    /// Bumped by every applied edit.
    pub revision: u32,
    /// The map's lowest and highest world height now (the last edit's).
    range: [f32; 2],
    /// The corners the edits applied since the last frame block changed
    /// (inclusive rectangles).
    changed: Vec<[u32; 4]>,
}

impl Ground {
    pub fn new(source: Arc<TerrainSource>, tileset: Option<Arc<Tileset>>, shadows: bool) -> Self {
        Self {
            tileset,
            shadows,
            edits: Arc::new(Mutex::new(TerrainEdits::default())),
            images: None,
            revision: 0,
            range: source
                .heightmap
                .world_range(source.info.height_scale, source.info.height_offset),
            changed: Vec::new(),
            source,
        }
    }

    /// The map's height range, and the corners changed since the last call
    /// (at most [`MAX_GROUND_EDITS`] rectangles: more become the one
    /// around them all), for the frame block.
    pub fn frame_edits(&mut self) -> ([f32; 2], Vec<[u32; 4]>) {
        let mut changed = std::mem::take(&mut self.changed);
        if changed.len() > MAX_GROUND_EDITS {
            let all = changed.iter().fold([u32::MAX, u32::MAX, 0, 0], |a, r| {
                [a[0].min(r[0]), a[1].min(r[1]), a[2].max(r[2]), a[3].max(r[3])]
            });
            changed = vec![all];
        }
        (self.range, changed)
    }

    /// The map's shape for the module's declaration.
    pub fn settings(&self) -> String {
        let i = &self.source.info;
        let mut s = String::new();
        let _ = writeln!(s, "ground.cells={},{}", i.cells.0, i.cells.1);
        let _ = writeln!(s, "ground.root={}", i.root_cells);
        let _ = writeln!(s, "ground.cell={}", i.cell_size);
        let _ = writeln!(s, "ground.height={},{}", i.height_scale, i.height_offset);
        match i.water_level {
            Some(level) => _ = writeln!(s, "ground.water={level}"),
            None => _ = writeln!(s, "ground.water=none"),
        }
        let _ = writeln!(s, "ground.materials={}", u8::from(self.source.materials.is_some()));
        let _ = writeln!(s, "ground.shadows={}", u8::from(self.shadows));
        let _ = writeln!(s, "sun.angle={}", self.source.info.sun_angle.to_degrees());
        let _ = writeln!(s, "tileset={}", u8::from(self.tileset.is_some()));
        if let Some(t) = &self.tileset {
            let _ = writeln!(s, "tileset.anti_tiling={}", t.anti_tiling);
        }
        s
    }

    /// Make the images and register them (device idle).
    pub fn create(&mut self, gpu: &GpuDevice, bindless: &mut Bindless, set: &mut InputSet) -> Result<()> {
        if let Some(mut old) = self.images.take() {
            destroy(gpu, &mut old);
        }
        let s = &self.source;
        let hm = &s.heightmap;
        let heights = upload::image(
            gpu,
            vk::Format::R32_SFLOAT,
            hm.width as u32,
            hm.height as u32,
            &[slice_bytes(&hm.data)],
            "ground heights",
        )?;
        let mips: Vec<&[u8]> = s.pyramid.levels.iter().map(|l| slice_bytes(l.as_slice())).collect();
        let base = (s.pyramid.root_cells >> PYRAMID_BASE_LEVEL) as u32;
        let pyramid = upload::image(
            gpu,
            vk::Format::R32G32B32A32_SFLOAT,
            base,
            base,
            &mips,
            "ground pyramid",
        )?;
        let error_mips: Vec<&[u8]> = s.pyramid.errors.iter().map(|l| slice_bytes(l.as_slice())).collect();
        let half = (s.pyramid.root_cells >> 1) as u32;
        let errors = upload::image(gpu, vk::Format::R32_SFLOAT, half, half, &error_mips, "ground errors")?;
        let materials = match &s.materials {
            Some(m) => {
                anyhow::ensure!(
                    m.len() == (s.info.cells.0 * s.info.cells.1) as usize,
                    "one material per cell"
                );
                upload::image(
                    gpu,
                    vk::Format::R8_UINT,
                    s.info.cells.0,
                    s.info.cells.1,
                    &[m],
                    "ground materials",
                )?
            }
            None => upload::image(gpu, vk::Format::R8_UINT, 1, 1, &[&[0]], "ground materials")?,
        };
        let array = vk::ImageViewType::TYPE_2D_ARRAY;
        let (albedo, normals, table) = match self.tileset.as_deref() {
            Some(t) => {
                t.validate().map_err(anyhow::Error::msg)?;
                // Mip 0 of each layer; the mips are made on the GPU.
                let albedo: Vec<&[u8]> = t.layers.iter().map(|l| l.albedo.as_slice()).collect();
                let normal: Vec<&[u8]> = t.layers.iter().map(|l| l.normal.as_slice()).collect();
                (
                    upload::image_mipped(
                        gpu,
                        vk::Format::R8G8B8A8_SRGB,
                        t.size,
                        t.size,
                        &albedo,
                        MipFilter::Average,
                        array,
                        "tileset albedo",
                    )?,
                    upload::image_mipped(
                        gpu,
                        vk::Format::R8G8_UNORM,
                        t.size,
                        t.size,
                        &normal,
                        MipFilter::Normal,
                        array,
                        "tileset normals",
                    )?,
                    t.ubo(),
                )
            }
            None => (
                upload::image_layers(
                    gpu,
                    vk::Format::R8G8B8A8_SRGB,
                    1,
                    1,
                    &[vec![&[0u8; 4][..]]],
                    array,
                    "tileset albedo",
                )?,
                upload::image_layers(
                    gpu,
                    vk::Format::R8G8_UNORM,
                    1,
                    1,
                    &[vec![&[128u8, 128][..]]],
                    array,
                    "tileset normals",
                )?,
                TilesetUbo::default(),
            ),
        };
        let noise = match self.tileset.as_deref() {
            Some(t) if t.anti_tiling > 0.0 => {
                let noise = crate::terrain::tileset::anti_tiling_noise();
                let size = crate::terrain::tileset::NOISE_SIZE;
                upload::image_mipped(
                    gpu,
                    vk::Format::R8_UNORM,
                    size,
                    size,
                    &[&noise],
                    MipFilter::Average,
                    vk::ImageViewType::TYPE_2D,
                    "anti-tiling noise",
                )?
            }
            _ => upload::image(gpu, vk::Format::R8_UNORM, 1, 1, &[&[128u8][..]], "anti-tiling noise")?,
        };
        let table = upload::buffer(
            gpu,
            &crate::pipeline::push_bytes(&table)[..TILESET_UBO_BYTES],
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            "tileset table",
        )?;
        set.image(bindless, "engine.ground.heights", &heights, Sampled::Float)?;
        set.image(bindless, "engine.ground.pyramid", &pyramid, Sampled::Float)?;
        set.image(bindless, "engine.ground.errors", &errors, Sampled::Float)?;
        set.image(bindless, "engine.ground.materials", &materials, Sampled::Uint)?;
        set.image(bindless, "engine.tileset.albedo", &albedo, Sampled::Array)?;
        set.image(bindless, "engine.tileset.normals", &normals, Sampled::Array)?;
        set.image(bindless, "engine.tileset.noise", &noise, Sampled::Float)?;
        // The water's CPU-made textures: the seabed's material layers and
        // the tileable caustic web, with their mips.
        let water = match s.info.water_level {
            Some(_) => {
                let layers = crate::terrain::tileset::seabed_layers();
                let size = crate::terrain::tileset::SEABED_SIZE;
                let seabed = upload::image_mipped(
                    gpu,
                    vk::Format::R8G8B8A8_SRGB,
                    size,
                    size,
                    &layers.each_ref().map(Vec::as_slice),
                    MipFilter::Average,
                    vk::ImageViewType::TYPE_2D_ARRAY,
                    "seabed layers",
                )?;
                let c = crate::water::caustics::SIZE;
                let web = crate::water::caustics::base(c);
                let caustics = upload::image_mipped(
                    gpu,
                    crate::water::caustics::FORMAT,
                    c,
                    c,
                    &[&web],
                    MipFilter::Average,
                    vk::ImageViewType::TYPE_2D,
                    "water caustics",
                )?;
                use crate::water::detail;
                let t = detail::texels();
                let mipped = |size: u32, layers: &[&[u8]], view, name: &str| {
                    upload::image_mipped(gpu, detail::FORMAT, size, size, layers, MipFilter::Average, view, name)
                };
                let still = mipped(
                    detail::STATIC_SIZE,
                    &[&t.static_map],
                    vk::ImageViewType::TYPE_2D,
                    "water static map",
                )?;
                let frames: Vec<&[u8]> = t.ripples.iter().map(Vec::as_slice).collect();
                let ripples = mipped(
                    detail::RIPPLE_SIZE,
                    &frames,
                    vk::ImageViewType::TYPE_2D_ARRAY,
                    "water ripples",
                )?;
                let foam = mipped(detail::FOAM_SIZE, &[&t.foam], vk::ImageViewType::TYPE_2D, "water foam")?;
                set.image(bindless, "engine.water.seabed", &seabed, Sampled::Array)?;
                set.image(bindless, "engine.water.caustics", &caustics, Sampled::Float)?;
                set.image(bindless, "engine.water.static", &still, Sampled::Float)?;
                set.image(bindless, "engine.water.ripples", &ripples, Sampled::Array)?;
                set.image(bindless, "engine.water.foam", &foam, Sampled::Float)?;
                Some([seabed, caustics, still, ripples, foam])
            }
            None => None,
        };
        set.buffer(
            bindless,
            "engine.tileset.table",
            &[(table.buffer, table.size)],
            vk::BufferUsageFlags::UNIFORM_BUFFER,
        )?;
        self.images = Some(Images {
            heights,
            pyramid,
            errors,
            materials,
            albedo,
            normals,
            noise,
            table,
            water,
        });
        Ok(())
    }

    /// Apply the edits handed over since the last frame; whether any was.
    /// Waits for the GPU to go idle first.
    pub fn apply_edits(&mut self, gpu: &GpuDevice) -> Result<bool> {
        let pending = std::mem::take(&mut self.edits.lock().unwrap_or_else(|p| p.into_inner()).pending);
        if pending.is_empty() {
            return Ok(false);
        }
        let started = std::time::Instant::now();
        unsafe { gpu.device.device_wait_idle() }.context("wait for the device before a terrain edit")?;
        let images = self.images.as_ref().context("ground images not created")?;
        for update in &pending {
            let materials: &[upload::Region] = if self.source.materials.is_some() {
                &update.materials
            } else {
                &[]
            };
            upload::update_images(
                gpu,
                &[
                    (&images.heights, &update.heights),
                    (&images.pyramid, &update.pyramid),
                    (&images.errors, &update.errors),
                    (&images.materials, materials),
                ],
            )
            .context("terrain edit upload")?;
            self.changed.extend(
                update
                    .heights
                    .iter()
                    .map(|r| [r.x, r.y, r.x + r.width - 1, r.y + r.height - 1]),
            );
            self.range = update.range;
        }
        self.revision += pending.len() as u32;
        let mut edits = self.edits.lock().unwrap_or_else(|p| p.into_inner());
        edits.applied += pending.len() as u32;
        edits.version = pending.last().map_or(edits.version, |u| u.version);
        edits.last_bytes = pending.iter().map(TerrainUpdate::bytes).sum();
        edits.last_ms = started.elapsed().as_secs_f32() * 1e3;
        Ok(true)
    }

    pub fn destroy(&mut self, gpu: &GpuDevice) {
        if let Some(mut images) = self.images.take() {
            destroy(gpu, &mut images);
        }
    }
}

fn destroy(gpu: &GpuDevice, i: &mut Images) {
    for image in [
        &mut i.heights,
        &mut i.pyramid,
        &mut i.errors,
        &mut i.materials,
        &mut i.albedo,
        &mut i.normals,
        &mut i.noise,
    ] {
        image.destroy(gpu);
    }
    i.table.destroy(gpu);
    for mut image in i.water.take().into_iter().flatten() {
        image.destroy(gpu);
    }
}
