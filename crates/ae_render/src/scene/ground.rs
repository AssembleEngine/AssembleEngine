//! The ground as engine inputs: what the engine computes from the map on
//! the CPU (heights, materials) and the tileset it generated, as images a
//! scene module samples. Terrain edits land here before the frame's passes, and
//! the module hears of them through
//! [`ae_render_abi::module::FRAME_GROUND_CHANGED`], with the corners they
//! changed and the map's height range in its frame block
//! ([`Ground::frame_edits`]): what the module builds from the heights (the
//! LOD's error pyramid, the hills' shadows, the slopes) reruns where it can
//! differ. When the inputs are made again the module's state is fresh
//! ([`ae_render_abi::module::FRAME_STATE_FRESH`]): it rebuilds all of it.
//!
//! | Input | Image |
//! |---|---|
//! | `engine.ground.heights` | R32F, one texel per corner: the normalised height |
//! | `engine.ground.materials` | R8_UINT, one per cell (1×1 without) |
//! | `engine.tileset.albedo`, `engine.tileset.normals` | sRGB and RG8 arrays with mips (1×1 without) |
//! | `engine.tileset.noise` | R8 with mips: the anti-tiling noise (1×1 without) |
//! | `engine.tileset.table` | the tileset's uniform block (`TilesetUbo`) |
//! | `engine.ground.tint` | BC1 or BC7 sRGB with mips over the whole map: the ground's colour ([`load_tint`]; only with `ground.tint`) |
//!
//! [`Ground::settings`] tells the module the map's shape: `ground.cells`,
//! `ground.root`, `ground.cell`, `ground.height` (scale, offset),
//! `ground.water` (a level or `none`), `ground.materials`, `ground.tint` (the map
//! has its own colours), `ground.shadows`,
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
use ae_model::ktx;
use ae_render_abi::module::MAX_GROUND_EDITS;
use anyhow::{Context as _, Result};
use ash::vk;
use std::fmt::Write as _;
use std::sync::{Arc, Mutex};

fn slice_bytes<T: Copy>(values: &[T]) -> &[u8] {
    // Safety: plain-old-data (integers and floats) only.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values)) }
}

/// A map's own colours from their file: one sRGB texture with every
/// mip over the whole map (x east, y south), in BC1 or, twice as large and
/// finer in its colours, BC7.
pub fn load_tint(bytes: &[u8]) -> Result<ktx::Image> {
    let image = ktx::read(bytes)?;
    anyhow::ensure!(
        matches!(image.format, ktx::Format::BC1_SRGB | ktx::Format::BC7_SRGB),
        "VkFormat {}, not BC1 or BC7 sRGB",
        image.format.0
    );
    let levels = upload::mip_levels(image.width, image.height) as usize;
    anyhow::ensure!(
        image.levels.len() == levels,
        "{} levels of {}x{}, not {levels}",
        image.levels.len(),
        image.width,
        image.height
    );
    Ok(image)
}

struct Images {
    heights: OwnedImage,
    materials: OwnedImage,
    albedo: OwnedImage,
    normals: OwnedImage,
    noise: OwnedImage,
    table: OwnedBuffer,
    tint: Option<OwnedImage>,
    /// On a map with water: the seabed's layers, the caustic web, and the
    /// surface's detail (static map, ripple frames, foam).
    water: Option<[OwnedImage; 5]>,
}

/// The shore flood uses only the strict water test in water_shore.comp.
/// Track what actually reached the R32F image, including overlapping uploads.
struct WaterMask {
    level: f32,
    stride: usize,
    bits: Vec<u64>,
}

impl WaterMask {
    fn new(level: f32, stride: usize, samples: &[f32]) -> Self {
        let mut bits = vec![0; samples.len().div_ceil(64)];
        for (i, &h) in samples.iter().enumerate() {
            bits[i / 64] |= u64::from(h < level) << (i % 64);
        }
        Self { level, stride, bits }
    }

    fn update(&mut self, r: &upload::Region) -> bool {
        let mut changed = false;
        for (dy, row) in r.bytes.chunks_exact(r.width as usize * 4).enumerate() {
            let start = (r.y as usize + dy) * self.stride + r.x as usize;
            for (dx, bytes) in row.as_chunks::<4>().0.iter().enumerate() {
                let water = f32::from_ne_bytes(*bytes) < self.level;
                let i = start + dx;
                let word = &mut self.bits[i / 64];
                let mask = 1u64 << (i % 64);
                if (*word & mask != 0) != water {
                    *word ^= mask;
                    changed = true;
                }
            }
        }
        changed
    }
}

pub struct Ground {
    pub source: Arc<TerrainSource>,
    tileset: Option<Arc<Tileset>>,
    /// The map's own colours ([`load_tint`]).
    tint: Option<Arc<ktx::Image>>,
    /// The hills cast shadows.
    shadows: bool,
    pub edits: Arc<Mutex<TerrainEdits>>,
    images: Option<Images>,
    /// Bumped by every applied edit.
    pub revision: u32,
    /// The map's lowest and highest world height now: the heights'
    /// uploaded by the last [`Self::create`], then the last edit's.
    range: [f32; 2],
    /// The corners the edits applied since the last frame block changed
    /// (inclusive rectangles).
    changed: Vec<[u32; 4]>,
    water: Option<WaterMask>,
    water_changed: bool,
    /// The edits taken for a frame and not staged into its slot yet.
    taken: Vec<TerrainUpdate>,
}

impl Ground {
    pub fn new(source: Arc<TerrainSource>, tileset: Option<Arc<Tileset>>, shadows: bool) -> Self {
        Self {
            tileset,
            tint: None,
            shadows,
            edits: Arc::new(Mutex::new(TerrainEdits::default())),
            images: None,
            revision: 0,
            range: source.range.range(),
            changed: Vec::new(),
            water: None,
            water_changed: false,
            taken: Vec::new(),
            source,
        }
    }

    /// Colour the ground by the map's own texture ([`load_tint`]), if it has
    /// one: the tileset's layers then give only what each texel differs from its layer's
    /// mean.
    pub fn with_tint(mut self, tint: Option<Arc<ktx::Image>>) -> Self {
        self.tint = tint;
        self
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

    pub fn take_water_changed(&mut self) -> bool {
        std::mem::take(&mut self.water_changed)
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
        let _ = writeln!(s, "ground.materials={}", u8::from(self.source.has_materials()));
        let _ = writeln!(s, "ground.tint={}", u8::from(self.tint.is_some()));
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
        // The corners of the ground shown now, made for the upload and
        // dropped after it; the height range is theirs (the edits pending
        // carry their own), whatever the source was made from.
        let (w, h) = s.corners_size();
        let samples = s.corner_samples();
        self.range = s.range_of_samples(&samples);
        let heights = upload::image(
            gpu,
            vk::Format::R32_SFLOAT,
            w as u32,
            h as u32,
            &[slice_bytes(&samples)],
            "ground heights",
        )?;
        self.water = s.info.water_level.map(|level| {
            let normalized = (level - s.info.height_offset) / s.info.height_scale.max(1e-6);
            WaterMask::new(normalized, w, &samples)
        });
        drop(samples);
        let materials = match &s.materials() {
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
                if let Some(b) = &t.baked {
                    // Block-compressed, every level baked.
                    fn levels(t: &[Vec<Vec<u8>>]) -> Vec<Vec<&[u8]>> {
                        t.iter().map(|l| l.iter().map(Vec::as_slice).collect()).collect()
                    }
                    (
                        upload::image_layers(
                            gpu,
                            vk::Format::BC7_SRGB_BLOCK,
                            t.size,
                            t.size,
                            &levels(&b.albedo),
                            array,
                            "tileset albedo",
                        )?,
                        upload::image_layers(
                            gpu,
                            vk::Format::BC7_UNORM_BLOCK,
                            t.size,
                            t.size,
                            &levels(&b.normal),
                            array,
                            "tileset normals",
                        )?,
                        t.ubo(),
                    )
                } else {
                    // Mip 0 of each layer; the mips are made on the GPU.
                    let albedo: Vec<&[u8]> = t.layers.iter().map(|l| l.albedo.as_slice()).collect();
                    // Average both moments in the existing mip chain. Renormalising
                    // each mip would lose the spread of normals in its footprint.
                    let moments: Vec<Vec<u8>> = t.layers.iter().map(|l| normal_moments(&l.normal)).collect();
                    let normal: Vec<&[u8]> = moments.iter().map(Vec::as_slice).collect();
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
                            vk::Format::R8G8B8A8_UNORM,
                            t.size,
                            t.size,
                            &normal,
                            MipFilter::Average,
                            array,
                            "tileset normals",
                        )?,
                        t.ubo(),
                    )
                }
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
                    vk::Format::R8G8B8A8_UNORM,
                    1,
                    1,
                    &[vec![&[128u8, 128, 0, 0][..]]],
                    array,
                    "tileset normals",
                )?,
                TilesetUbo::default(),
            ),
        };
        let noise = match self.tileset.as_deref() {
            // Strategic ground colour also uses this field when layer rotations are off.
            Some(_) => {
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
        set.image(bindless, "engine.ground.materials", &materials, Sampled::Uint)?;
        set.image(bindless, "engine.tileset.albedo", &albedo, Sampled::Array)?;
        set.image(bindless, "engine.tileset.normals", &normals, Sampled::Array)?;
        set.image(bindless, "engine.tileset.noise", &noise, Sampled::Float)?;
        let tint = match self.tint.as_deref() {
            Some(t) => {
                let levels: Vec<&[u8]> = t.levels.iter().map(Vec::as_slice).collect();
                let format = vk::Format::from_raw(t.format.0 as i32);
                let image = upload::image(gpu, format, t.width, t.height, &levels, "ground tint")?;
                set.image(bindless, "engine.ground.tint", &image, Sampled::Float)?;
                Some(image)
            }
            None => None,
        };
        // The water's CPU-made textures: the seabed's material layers and
        // the tileable caustic web, with their mips.
        let water = match s.info.water_level {
            Some(_) => {
                let layers = crate::water::seabed::layers();
                let size = crate::water::seabed::SIZE;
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
            materials,
            albedo,
            normals,
            noise,
            table,
            tint,
            water,
        });
        Ok(())
    }

    /// Take all pending edits for the next frame, in tick order: what they
    /// change is known from here (the frame block's), and
    /// [`Self::stage_taken`] stages them once the frame's slot is free.
    /// Whether there were any.
    pub(super) fn take_edits(&mut self) -> bool {
        let pending = std::mem::take(&mut self.edits.lock().unwrap_or_else(|p| p.into_inner()).pending);
        if pending.is_empty() {
            return false;
        }
        for update in &pending {
            if let Some(water) = &mut self.water {
                for r in &update.heights {
                    self.water_changed |= water.update(r);
                }
            }
            self.changed.extend(
                update
                    .heights
                    .iter()
                    .map(|r| [r.x, r.y, r.x + r.width - 1, r.y + r.height - 1]),
            );
            self.range = update.range;
        }
        self.revision += pending.len() as u32;
        self.taken.extend(pending);
        true
    }

    /// Stage the edits [`Self::take_edits`] took into a slot's `uploads`
    /// (the slot's last submission has completed).
    pub(super) fn stage_taken(&mut self, gpu: &GpuDevice, uploads: &mut upload::ImageUpdates) -> Result<()> {
        uploads.clear();
        let pending = std::mem::take(&mut self.taken);
        if pending.is_empty() {
            return Ok(());
        }
        let started = std::time::Instant::now();
        let images = self.images.as_ref().context("ground images not created")?;
        for update in &pending {
            let materials: &[upload::Region] = if self.source.has_materials() {
                &update.materials
            } else {
                &[]
            };
            uploads.push(&images.heights, &update.heights);
            uploads.push(&images.materials, materials);
        }
        uploads.stage(gpu)?;
        let mut edits = self.edits.lock().unwrap_or_else(|p| p.into_inner());
        edits.applied += pending.len() as u32;
        edits.version = pending.last().map_or(edits.version, |u| u.version);
        edits.last_bytes = pending.iter().map(TerrainUpdate::bytes).sum();
        edits.last_ms = started.elapsed().as_secs_f32() * 1e3;
        Ok(())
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
        &mut i.materials,
        &mut i.albedo,
        &mut i.normals,
        &mut i.noise,
    ] {
        image.destroy(gpu);
    }
    i.table.destroy(gpu);
    for mut image in i.tint.take().into_iter().chain(i.water.take().into_iter().flatten()) {
        image.destroy(gpu);
    }
}

/// RG retains the original tangent XY. B stores their squared length.
fn normal_moments(rg: &[u8]) -> Vec<u8> {
    rg.as_chunks::<2>()
        .0
        .iter()
        .flat_map(|p| {
            let x = 2 * i32::from(p[0]) - 255;
            let y = 2 * i32::from(p[1]) - 255;
            [p[0], p[1], ((x * x + y * y + 127) / 255).min(255) as u8, 0]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn opposing_normals_keep_their_second_moment() {
        assert_eq!(
            normal_moments(&[0, 128, 255, 128, 128, 128]),
            [0, 128, 255, 0, 255, 128, 255, 0, 128, 128, 0, 0]
        );
    }

    #[test]
    fn water_mask_tracks_overlapping_rectangles_and_exact_water_level() {
        let mut samples = [0.75; 132];
        samples[63] = 0.1;
        let mut mask = WaterMask::new(0.5, 66, &samples);
        let edit = |values: [f32; 4]| upload::Region {
            mip: 0,
            x: 63,
            y: 0,
            width: 2,
            height: 2,
            bytes: slice_bytes(&values).to_vec(),
        };
        assert!(!mask.update(&edit([0.3, 0.5, 0.6, 0.7])));
        let crossed = edit([0.5, 0.4, 0.3, 0.2]);
        assert!(mask.update(&crossed));
        assert!(!mask.update(&crossed));
        assert!(mask.update(&edit([0.1, 0.5, 0.5, 0.5])));
    }
}
