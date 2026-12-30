//! Material tilesets: reusable terrain surface layers (MrBob's proposal,
//! `docs/tilesets.md`). A tileset is a few tileable layers, each an albedo
//! with a height channel and a matching normal map, plus a table from the
//! map's gameplay materials to layers. The terrain shader projects the
//! layers by surface orientation and blends them in two levels (broad
//! masks from the geometry and the material cells, broken up per pixel by
//! the layers' heights and normals), so a map supplies only its heights
//! and material ids, and the same tileset works on any map.
//!
//! A game's layers are baked from scanned textures by `ae-tool tileset bake`
//! into a directory [`load`] reads ([`Baked`]: BC7 with its mips, nothing for
//! the GPU to make). Layers can also hold their texels uncompressed
//! ([`Layer`]), which the tests use.
//!
//! GPU layout (see [`Tileset::ubo`] and `shaders/terrain.frag`):
//! - albedo: `R8G8B8A8_SRGB` 2D array, one layer per tileset layer, full
//!   mip chain (made on the GPU from mip 0, `upload::image_mipped`); RGB =
//!   albedo, A = height (linear in an sRGB format);
//! - normals: `R8G8B8A8_UNORM` (B = squared XY length) 2D array, same shape; tangent-space x, y (z is
//!   reconstructed), y along the texture's v axis.

use crate::terrain::noise::{gradient, srgb_decode};

pub const MAX_LAYERS: usize = 12;
/// Most materials of a map: the ids the uniform table covers.
pub const MATERIAL_SLOTS: usize = 12;

/// How a layer is projected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Projection {
    /// Planar (from above) when it covers ground, duoplanar (from the two
    /// horizontal axes) when it covers a cliff.
    ByOrientation = 0,
    /// Triplanar wherever it is used (rough materials on mixed slopes).
    Triplanar = 1,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LayerSettings {
    pub name: String,
    /// World units one repeat of the texture covers.
    pub tile_size: f32,
    /// Scale of the detail normal (0: flat, 1: as generated).
    pub normal_strength: f32,
    /// Metres between the height map's 0 and 1: how far the layer's relief
    /// shades itself from the sun. 0: it does not.
    pub height: f32,
    /// GGX roughness of the layer's speculars (0 mirror, 1 fully rough).
    pub roughness: f32,
    /// The strength of the speculars, 0..=1 (glTF's `specularFactor`): what
    /// they do not reflect goes to the diffuse light. 1: a solid
    /// dielectric's; loose, dusty ground has less.
    pub specular: f32,
    pub projection: Projection,
    /// The texture has a direction anti-tiling must keep (strata, ripples):
    /// its copies are shifted, not rotated.
    pub directional: bool,
    /// Close-up detail, 0..=1: how much of the texture's own second octave
    /// is added while a pixel resolves it. 0: none.
    pub detail: f32,
    /// On cliffs, level bands of lighter and darker rock: their share of the
    /// albedo (0..=1, 0: none) and a band's height in world units.
    pub strata: (f32, f32),
    /// This layer's share of the tileset's anti-tiling degree, 0..=1. A
    /// texture whose features are as large as the patches anti-tiling
    /// cuts it into (a rock face's fractures) takes less.
    pub anti_tiling: f32,
}

/// One layer's textures: mip 0, `size` square, tightly packed (the GPU
/// makes the mips).
#[derive(Clone, Debug)]
pub struct Layer {
    pub settings: LayerSettings,
    /// `R8G8B8A8_SRGB` texels (A = height).
    pub albedo: Vec<u8>,
    /// `R8G8_UNORM` texels (tangent-space normal x, y).
    pub normal: Vec<u8>,
}

impl Layer {
    /// The mean albedo (linear light) and height over mip 0.
    pub fn mean(&self) -> [f32; 4] {
        let texels = self.albedo.len() / 4;
        if texels == 0 {
            return [0.0; 4];
        }
        let mut sum = [0.0f64; 4];
        for t in self.albedo.as_chunks::<4>().0 {
            for c in 0..3 {
                sum[c] += srgb_decode(t[c]) as f64;
            }
            sum[3] += t[3] as f64 / 255.0;
        }
        sum.map(|c| (c / texels as f64) as f32)
    }
}

/// A material: what a map's cell can be drawn as.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MaterialLayers {
    pub name: String,
    /// The layer on flat ground.
    pub ground: u8,
    /// The layer on slopes past the cliff threshold.
    pub cliff: u8,
}

/// A baked tileset's textures: per layer every level, largest first,
/// `size` square at level 0 down to 1x1. The layers' own `albedo` and
/// `normal` are empty.
#[derive(Clone, Debug, Default)]
pub struct Baked {
    /// `BC7_SRGB` blocks (RGB albedo, A height).
    pub albedo: Vec<Vec<Vec<u8>>>,
    /// `BC7_UNORM` blocks (RG tangent-space x, y; B their squared length,
    /// each level the average of the one above).
    pub normal: Vec<Vec<Vec<u8>>>,
    /// Per layer: the mean albedo (linear) and height over level 0.
    pub means: Vec<[f32; 4]>,
}

/// A set of layers and the materials made of them. A cell is drawn with
/// its material's two layers and nothing else: every effect over them is a
/// number here, and 0 is none of it.
#[derive(Clone, Debug)]
pub struct Tileset {
    pub name: String,
    /// The layers' textures when they were baked; `None`: in the layers,
    /// uncompressed.
    pub baked: Option<Baked>,
    /// Side of mip 0 in texels (a power of two).
    pub size: u32,
    pub layers: Vec<Layer>,
    /// By the map's material ids (at most [`MATERIAL_SLOTS`] are drawn;
    /// [`Tileset::for_map`] picks and orders a map's).
    pub materials: Vec<MaterialLayers>,
    /// Anti-tiling degree, 0..=1 (`docs/antitiling.md`): 0 samples each
    /// layer once, 1 uses the most versions of its texture. The shader
    /// always carries the path, so the degree alone sets the look and the
    /// cost.
    pub anti_tiling: f32,
    /// Geometric slope (1 − normal.y) where cliffs start and where they are
    /// complete.
    pub cliff_slope: (f32, f32),
    /// Height-blend transition depth: smaller gives sharper, more
    /// irregular boundaries between layers (in layer height units, 0..1).
    pub blend_depth: f32,
    /// How much the ground layer's detail normal moves the cliff mask
    /// (the second level of blending on slopes).
    pub detail_tilt: f32,
    /// Material boundaries: the cell lookup is displaced by up to `.0`
    /// cells by a smooth noise with features of `.1` world units, so
    /// boundaries meander instead of following the cell grid.
    pub warp: (f32, f32),
    /// Anti-tiling: albedo brightness varies by up to ± this fraction with
    /// a smooth noise of features `.1` world units, so a layer's repeats do
    /// not line up into a visible grid at a distance.
    pub macro_variation: (f32, f32),
    /// Lighter ridges and rims, darker hollows and feet of slopes, 0..=1:
    /// the ground's curvature in the albedo. 0: none.
    pub relief_tint: f32,
}

/// The tileset's uniform block (`TilesetUBO` in `terrain.frag`),
/// std140 with only 16-byte members.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TilesetUbo {
    /// Per material id of the map: x = ground layer, y = cliff layer.
    pub materials: [[u32; 4]; MATERIAL_SLOTS],
    /// Per layer: x = repeats per world unit, y = normal strength,
    /// z = projection (bit 0: 0 by orientation, 1 triplanar) and bit 1
    /// directional (anti-tiling shifts instead of rotating); w the layer's
    /// share of the anti-tiling degree.
    pub layers: [[f32; 4]; MAX_LAYERS],
    /// Per layer: the mean albedo (linear) and height, which the
    /// anti-tiling blend keeps its contrast around.
    pub means: [[f32; 4]; MAX_LAYERS],
    /// Per layer: x = GGX roughness, y = close-up detail, z = strata,
    /// w = 1 / the strata's band height (world units).
    pub roughness: [[f32; 4]; MAX_LAYERS],
    /// Per layer: x = the speculars' strength, y = the height map's metres.
    pub specular: [[f32; 4]; MAX_LAYERS],
    /// x, y: cliff slope start and end; z: blend depth; w: detail tilt.
    pub params: [f32; 4],
    /// x: boundary warp (cells); y: 1 / its feature size (world units);
    /// z: macro variation; w: 1 / its feature size.
    pub warp: [f32; 4],
    /// x: anti-tiling degree (0..1); y: relief tint.
    pub anti_tiling: [f32; 4],
}

pub const TILESET_UBO_BYTES: usize = 1008;
const _: () = assert!(size_of::<TilesetUbo>() == TILESET_UBO_BYTES);

/// Finite and above zero (NaN is not).
fn positive(x: f32) -> bool {
    x.is_finite() && x > 0.0
}

impl Tileset {
    /// Whether the textures and table are consistent.
    pub fn validate(&self) -> Result<(), String> {
        if !self.size.is_power_of_two() || self.size < 4 {
            return Err(format!(
                "tileset `{}`: size {} is not a power of two of at least 4",
                self.name, self.size
            ));
        }
        if self.layers.is_empty() || self.layers.len() > MAX_LAYERS {
            return Err(format!(
                "tileset `{}`: {} layers (1..={MAX_LAYERS})",
                self.name,
                self.layers.len()
            ));
        }
        let side = self.size as usize;
        if let Some(b) = &self.baked {
            let levels = crate::upload::mip_levels(self.size, self.size) as usize;
            let whole = |t: &Vec<Vec<Vec<u8>>>| {
                t.len() == self.layers.len()
                    && t.iter().all(|l| {
                        l.len() == levels
                            && l.iter().enumerate().all(|(i, d)| {
                                let s = (self.size >> i).max(1).div_ceil(4) as usize;
                                d.len() == s * s * 16
                            })
                    })
            };
            if !self.size.is_power_of_two()
                || !whole(&b.albedo)
                || !whole(&b.normal)
                || b.means.len() != self.layers.len()
            {
                return Err(format!(
                    "tileset `{}`: baked layers are not {side}² BC7 with {levels} levels each",
                    self.name
                ));
            }
        }
        let share = |x: f32| (0.0..=1.0).contains(&x);
        for l in &self.layers {
            let s = &l.settings;
            if !share(s.detail) || !share(s.strata.0) || !positive(s.strata.1) {
                return Err(format!(
                    "layer `{}`: detail {} or strata {:?} out of range",
                    s.name, s.detail, s.strata
                ));
            }
            if self.baked.is_none() && (l.albedo.len() != side * side * 4 || l.normal.len() != side * side * 2) {
                return Err(format!(
                    "layer `{}`: {} albedo and {} normal bytes, not {side}² texels",
                    s.name,
                    l.albedo.len(),
                    l.normal.len()
                ));
            }
            if !(0.0..=10.0).contains(&s.height) {
                return Err(format!("layer `{}`: height {} m out of range", s.name, s.height));
            }
            if !share(s.specular) {
                return Err(format!("layer `{}`: specular {} out of range", s.name, s.specular));
            }
            if !positive(s.tile_size)
                || !(0.0..=4.0).contains(&s.normal_strength)
                || !(0.0..=1.0).contains(&s.anti_tiling)
                || !(0.0..=1.0).contains(&s.roughness)
            {
                return Err(format!(
                    "layer `{}`: tile size {}, normal strength {}, anti-tiling {} or roughness {} out of range",
                    s.name, s.tile_size, s.normal_strength, s.anti_tiling, s.roughness
                ));
            }
        }
        if self.materials.is_empty() {
            return Err(format!("tileset `{}`: no materials", self.name));
        }
        for (id, m) in self.materials.iter().enumerate() {
            if self.materials[..id].iter().any(|o| o.name == m.name) {
                return Err(format!("tileset `{}`: two materials `{}`", self.name, m.name));
            }
            if m.ground as usize >= self.layers.len() || m.cliff as usize >= self.layers.len() {
                return Err(format!(
                    "tileset `{}`: material `{}` uses layer {} / {} of {}",
                    self.name,
                    m.name,
                    m.ground,
                    m.cliff,
                    self.layers.len()
                ));
            }
        }
        let (a, b) = self.cliff_slope;
        if !(0.0..=4.0).contains(&self.warp.0)
            || !positive(self.warp.1)
            || !(0.0..=0.9).contains(&self.macro_variation.0)
            || !positive(self.macro_variation.1)
        {
            return Err(format!("tileset `{}`: warp {:?} out of range", self.name, self.warp));
        }
        if !(0.0..=1.0).contains(&self.anti_tiling) {
            return Err(format!(
                "tileset `{}`: anti-tiling degree {} out of range",
                self.name, self.anti_tiling
            ));
        }
        if !(0.0 <= a && a < b && b <= 1.0) || !positive(self.blend_depth) {
            return Err(format!(
                "tileset `{}`: cliff slope {a}..{b} or blend depth {} out of range",
                self.name, self.blend_depth
            ));
        }
        if !share(self.relief_tint) {
            return Err(format!(
                "tileset `{}`: relief tint {} out of range",
                self.name, self.relief_tint
            ));
        }
        Ok(())
    }

    /// The set for a map whose material ids are these `names`: its materials
    /// in that order. A name the set does not have is drawn as the set's
    /// first material, and returned.
    pub fn for_map<S: AsRef<str>>(mut self, names: &[S]) -> (Self, Vec<String>) {
        let mut missing = Vec::new();
        self.materials = names
            .iter()
            .map(|name| {
                let name = name.as_ref();
                let found = self.materials.iter().find(|m| m.name == name);
                if found.is_none() {
                    missing.push(name.to_string());
                }
                MaterialLayers {
                    name: name.to_string(),
                    ..found.unwrap_or(&self.materials[0]).clone()
                }
            })
            .collect();
        (self, missing)
    }

    pub fn ubo(&self) -> TilesetUbo {
        let mut u = TilesetUbo::default();
        for (id, slot) in u.materials.iter_mut().enumerate() {
            // An id past the map's materials draws as the first.
            let m = self.materials.get(id).unwrap_or(&self.materials[0]);
            *slot = [m.ground as u32, m.cliff as u32, 0, 0];
        }
        for (slot, l) in u.layers.iter_mut().zip(&self.layers) {
            let s = &l.settings;
            let flags = s.projection as u32 | u32::from(s.directional) << 1;
            *slot = [1.0 / s.tile_size, s.normal_strength, flags as f32, s.anti_tiling];
        }
        match &self.baked {
            Some(b) => u.means.iter_mut().zip(&b.means).for_each(|(slot, m)| *slot = *m),
            None => u
                .means
                .iter_mut()
                .zip(&self.layers)
                .for_each(|(slot, l)| *slot = l.mean()),
        }
        for (slot, l) in u.roughness.iter_mut().zip(&self.layers) {
            let s = &l.settings;
            *slot = [s.roughness, s.detail, s.strata.0, 1.0 / s.strata.1];
        }
        for (slot, l) in u.specular.iter_mut().zip(&self.layers) {
            slot[0] = l.settings.specular;
            slot[1] = l.settings.height;
        }
        u.params = [
            self.cliff_slope.0,
            self.cliff_slope.1,
            self.blend_depth,
            self.detail_tilt,
        ];
        u.warp = [
            self.warp.0,
            1.0 / self.warp.1,
            self.macro_variation.0,
            1.0 / self.macro_variation.1,
        ];
        u.anti_tiling = [self.anti_tiling, self.relief_tint, 0.0, 0.0];
        u
    }

    /// Texture bytes on the GPU (both arrays, every mip: a third more than
    /// mip 0).
    pub fn bytes(&self) -> usize {
        match &self.baked {
            Some(b) => b.albedo.iter().chain(&b.normal).flatten().map(Vec::len).sum(),
            None => self
                .layers
                .iter()
                .map(|l| (l.albedo.len() + 2 * l.normal.len()) * 4 / 3)
                .sum(),
        }
    }
}

/// A baked tileset's description, `tileset.json` in its directory
/// ([`FILE`]), beside each layer's two KTX2 files ([`layer_files`]).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct File {
    pub name: String,
    /// Texels along a layer's side at level 0.
    pub size: u32,
    pub anti_tiling: f32,
    pub cliff_slope: (f32, f32),
    pub blend_depth: f32,
    pub detail_tilt: f32,
    pub warp: (f32, f32),
    pub macro_variation: (f32, f32),
    #[serde(default)]
    pub relief_tint: f32,
    /// The materials a map's cells may name.
    pub materials: Vec<MaterialLayers>,
    pub layers: Vec<FileLayer>,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileLayer {
    pub name: String,
    pub tile_size: f32,
    pub normal_strength: f32,
    /// Metres between the height map's 0 and 1: how far the layer's relief
    /// shades itself from the sun. 0: it does not.
    #[serde(default)]
    pub height: f32,
    pub roughness: f32,
    /// The speculars' strength.
    #[serde(default = "one")]
    pub specular: f32,
    #[serde(default)]
    pub triplanar: bool,
    #[serde(default)]
    pub directional: bool,
    #[serde(default)]
    pub detail: f32,
    /// The bands' share of the albedo and a band's height (world units).
    #[serde(default = "no_strata")]
    pub strata: (f32, f32),
    /// The layer's share of the tileset's anti-tiling degree.
    #[serde(default = "one")]
    pub anti_tiling: f32,
    /// The mean albedo (linear) and height over level 0.
    pub mean: [f32; 4],
}

fn one() -> f32 {
    1.0
}

/// A layer without strata (the band height is then of no use).
pub fn no_strata() -> (f32, f32) {
    (0.0, 1.0)
}

/// A baked tileset's description in its directory.
pub const FILE: &str = "tileset.json";

/// Layer `index`'s albedo and normal files in a baked tileset's directory.
pub fn layer_files(index: usize) -> (String, String) {
    (format!("{index}.albedo.ktx2"), format!("{index}.normal.ktx2"))
}

/// Reads a baked tileset from its directory.
pub fn load(dir: &std::path::Path) -> anyhow::Result<Tileset> {
    use anyhow::Context as _;
    load_with(&|name| {
        let path = dir.join(name);
        std::fs::read(&path).with_context(|| format!("{}", path.display()))
    })
}

/// Reads a baked tileset through `read`, which gives a file of its
/// directory by name (a game's content may be an archive).
pub fn load_with<B: AsRef<[u8]>>(read: &dyn Fn(&str) -> anyhow::Result<B>) -> anyhow::Result<Tileset> {
    use ae_model::ktx;
    use anyhow::{Context as _, ensure};
    let file: File = serde_json::from_slice(read(FILE)?.as_ref()).context(FILE)?;
    let mut baked = Baked::default();
    let mut layers = Vec::new();
    for (i, l) in file.layers.iter().enumerate() {
        let (albedo, normal) = layer_files(i);
        for (name, format, into) in [
            (albedo, ktx::Format::BC7_SRGB, &mut baked.albedo),
            (normal, ktx::Format::BC7_UNORM, &mut baked.normal),
        ] {
            let image = ktx::read(read(&name)?.as_ref()).with_context(|| name.clone())?;
            ensure!(
                image.format == format && image.width == file.size && image.height == file.size,
                "{name}: {}x{} in VkFormat {}, not {}² in {}",
                image.width,
                image.height,
                image.format.0,
                file.size,
                format.0
            );
            into.push(image.levels);
        }
        baked.means.push(l.mean);
        layers.push(Layer {
            settings: LayerSettings {
                name: l.name.clone(),
                tile_size: l.tile_size,
                normal_strength: l.normal_strength,
                height: l.height,
                roughness: l.roughness,
                specular: l.specular,
                projection: if l.triplanar {
                    Projection::Triplanar
                } else {
                    Projection::ByOrientation
                },
                directional: l.directional,
                detail: l.detail,
                strata: l.strata,
                anti_tiling: l.anti_tiling,
            },
            albedo: Vec::new(),
            normal: Vec::new(),
        });
    }
    let t = Tileset {
        name: file.name,
        baked: Some(baked),
        size: file.size,
        layers,
        materials: file.materials,
        anti_tiling: file.anti_tiling,
        cliff_slope: file.cliff_slope,
        blend_depth: file.blend_depth,
        detail_tilt: file.detail_tilt,
        warp: file.warp,
        macro_variation: file.macro_variation,
        relief_tint: file.relief_tint,
    };
    t.validate().map_err(anyhow::Error::msg)?;
    Ok(t)
}

/// Side of the anti-tiling index noise ([`anti_tiling_noise`]).
pub const NOISE_SIZE: u32 = 256;

/// The anti-tiling index: a smooth noise that tiles, `R8_UNORM`, mip 0
/// ([`NOISE_SIZE`] square; the GPU makes the mips), 16 features across. Its values are
/// equalised (ranked onto 0..1), so each of a layer's versions covers about
/// the same share of the ground. The octaves of the gradient noise are
/// offset from one another by fractions of a cell: gradient noise is 0 at
/// its lattice points, and with aligned octaves the sum would be too, a
/// regular grid of one version.
pub fn anti_tiling_noise() -> Vec<u8> {
    let n = NOISE_SIZE as usize;
    let mut v: Vec<(f32, usize)> = (0..n * n)
        .map(|i| {
            let (x, y) = ((i % n) as f32 / n as f32, (i / n) as f32 / n as f32);
            let (mut sum, mut amp, mut p) = (0.0, 1.0, 16);
            for o in 0..3u32 {
                let (ox, oy) = (0.37 + 0.29 * o as f32, 0.61 + 0.17 * o as f32);
                sum += amp * gradient(x * p as f32 + ox, y * p as f32 + oy, p, 0xa71 + o * 977);
                amp *= 0.5;
                p *= 2;
            }
            (sum, i)
        })
        .collect();
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut mip = vec![0u8; n * n];
    for (rank, &(_, i)) in v.iter().enumerate() {
        mip[i] = ((rank as f32 + 0.5) / (n * n) as f32 * 255.0).round() as u8;
    }
    mip
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sand, stone and a triplanar, directional rock, 4² and uncompressed.
    fn small() -> Tileset {
        let layer = |name: &str, tile_size, red| Layer {
            settings: LayerSettings {
                name: name.into(),
                tile_size,
                normal_strength: 1.0,
                height: 0.0,
                roughness: 0.9,
                specular: 1.0,
                projection: Projection::ByOrientation,
                directional: false,
                detail: 0.0,
                strata: no_strata(),
                anti_tiling: 1.0,
            },
            albedo: [red, 120, 120, 128, 255 - red, 90, 60, 10].repeat(8),
            normal: [128, 128].repeat(16),
        };
        let mut rock = layer("rock", 30.0, 90);
        rock.settings.projection = Projection::Triplanar;
        rock.settings.directional = true;
        let material = |name: &str, ground| MaterialLayers {
            name: name.into(),
            ground,
            cliff: 2,
        };
        Tileset {
            name: "small".into(),
            baked: None,
            size: 4,
            layers: vec![layer("sand", 24.0, 200), layer("stone", 8.0, 150), rock],
            materials: vec![material("sand", 0), material("stone", 1), material("rock", 2)],
            anti_tiling: 1.0,
            cliff_slope: (0.18, 0.42),
            blend_depth: 0.22,
            detail_tilt: 0.35,
            warp: (2.0, 40.0),
            macro_variation: (0.25, 120.0),
            relief_tint: 0.0,
        }
    }

    #[test]
    fn broken_tilesets_are_rejected() {
        assert_eq!(small().validate(), Ok(()));
        let broken = |change: fn(&mut Tileset)| {
            let mut t = small();
            change(&mut t);
            t.validate().unwrap_err()
        };
        assert!(broken(|t| t.materials[1].cliff = 9).contains("material `stone`"));
        assert!(broken(|t| t.layers[0].normal.truncate(3)).contains("normal bytes"));
        assert!(broken(|t| t.cliff_slope = (0.5, 0.2)).contains("cliff slope"));
        assert!(broken(|t| t.layers[0].settings.roughness = 1.5).contains("roughness"));
        assert!(broken(|t| t.layers[0].settings.specular = 1.5).contains("specular"));
        assert!(broken(|t| t.layers[0].settings.height = -0.1).contains("height"));
        assert!(broken(|t| t.relief_tint = 2.0).contains("relief tint"));
        assert!(broken(|t| t.materials[2].name = "sand".into()).contains("two materials"));
        for bad in [-0.1, 1.1, f32::NAN] {
            let mut t = small();
            t.anti_tiling = bad;
            assert!(t.validate().unwrap_err().contains("anti-tiling"), "{bad:?}");
        }
    }

    /// A map names its materials, in its own order; the table follows it. A
    /// name the set does not have is its first material, and is told.
    #[test]
    fn a_maps_materials_pick_the_layers_by_name() {
        let (t, missing) = small().for_map(&["stone", "lava", "rock"]);
        assert_eq!(t.validate(), Ok(()));
        assert_eq!(missing, ["lava"]);
        let ground = t.ubo().materials.map(|m| m[0]);
        assert_eq!(
            ground,
            [1, 0, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            "past the map's: its first"
        );
    }

    /// The uniform table: the layers' scale, flags and surface, nothing
    /// that was not declared, the tileset's degree of anti-tiling, and the
    /// means over mip 0.
    #[test]
    fn the_table_carries_the_declared_numbers() {
        let mut t = small();
        let u = t.ubo();
        assert_eq!(u.materials[1], [1, 2, 0, 0]);
        assert_eq!(u.materials[7], u.materials[0], "an id without a material");
        assert_eq!(u.layers[0][0], 1.0 / 24.0);
        assert_eq!(
            [u.layers[0][2], u.layers[2][2]],
            [0.0, 3.0],
            "triplanar and directional"
        );
        assert_eq!(u.roughness[0], [0.9, 0.0, 0.0, 1.0], "no detail, no strata");
        assert_eq!(u.anti_tiling, [1.0, 0.0, 0.0, 0.0], "no relief tint");
        (t.anti_tiling, t.relief_tint) = (0.5, 0.25);
        t.layers[0].settings.strata = (0.4, 5.0);
        t.layers[0].settings.specular = 0.25;
        t.layers[1].settings.height = 0.5;
        let u = t.ubo();
        assert_eq!(u.anti_tiling, [0.5, 0.25, 0.0, 0.0]);
        assert_eq!(u.roughness[0], [0.9, 0.0, 0.4, 0.2]);
        assert_eq!([u.specular[0][0], u.specular[1][0]], [0.25, 1.0]);
        assert_eq!([u.specular[0][1], u.specular[1][1]], [0.0, 0.5]);
        // The mean over mip 0, colour in linear light.
        let red = (srgb_decode(200) + srgb_decode(55)) / 2.0;
        assert!((u.means[0][0] - red).abs() < 1e-4, "{} vs {red}", u.means[0][0]);
    }
}
