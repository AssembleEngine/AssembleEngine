//! Map packages (`.aemap`: a package of kind `map`, a directory or a zip).
//!
//! A map is three content files at the package root:
//! * `map.json` ([`MapInfo`]): the side in cells, the terrain seed, the
//!   water level (decimetres; absent on a dry map), the terrain-type table,
//!   start points (world units) and a description.
//! * `height.png`: 16-bit greyscale, one pixel per corner of the cell grid
//!   (`cells + 1` a side, row 0 = the map's first edge), the ground's height,
//!   under any water: 0 to 65535 over `map.json`'s `heights`, the lowest and
//!   the highest in metres; without that field, centimetres.
//! * `types.png`: 8-bit greyscale, one pixel per cell: an index into the
//!   type table. A type is what gameplay needs of a cell (traversal cost in
//!   tenths, whether it is solid, how hard it is) and the material it shows.
//!
//! A fourth, `props.json` ([`props::Props`]), is optional: what stands on
//! the map.
//!
//! Colour and normal detail are not in the map: render takes them from the
//! shared material tilesets by material and slope. A map may bring its ground's
//! colours all the same ([`TINT_KTX2`]); the tileset's layers then give their
//! grain and normals under them.
//!
//! [`GameMap::to_terrain`] gives the nav terrain (water put over the ground
//! last, as the generators do); [`GameMap::from_terrain`] goes the other way
//! (one type per distinct cost / solid / material triple), so a generated
//! map can be exported and loads back bit-identical. Files are written
//! deterministically ([`GameMap::files`]): `map.json` with sorted keys,
//! PNGs with fixed settings.

pub mod props;

use ae_ground::version::{GroundVersion, MAX_GROUND, centimetres, metres};
use ae_nav::math::WorldGeometry;
use ae_nav::service::NavConfig;
use ae_nav::terrain::{NO_WATER, Terrain};
use ae_vfs::Vfs;
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const MAP_JSON: &str = "map.json";
pub const HEIGHT_PNG: &str = "height.png";
pub const TYPES_PNG: &str = "types.png";
/// The ground's own colours, if the map has them: a BC1 or BC7 sRGB texture with
/// its mips over the whole map, x east and y south. Only drawn: [`GameMap`]
/// does not read it.
pub const TINT_KTX2: &str = "tint.ktx2";
/// The `map.json` version.
pub const VERSION: u32 = 2;
/// Material names by id (`ae_nav::terrain::Material`), of a map that does
/// not name its own ([`MapInfo::materials`]).
pub const MATERIALS: [&str; 7] = ["grass", "forest", "sand", "rock", "water", "road", "mud"];

/// One terrain type: what a cell of it is.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TerrainType {
    pub name: String,
    /// Traversal cost in tenths (10 = ordinary ground, 1..=255).
    pub cost: u8,
    #[serde(default)]
    pub solid: bool,
    /// How many times as hard to dig as ordinary ground it is (1 to 255;
    /// without the field 1): a crater is as much shallower there
    /// ([`GroundVersion::with_hardness`]). (A solid cell's corners stay for
    /// craters anyway.)
    #[serde(default = "ordinary", skip_serializing_if = "is_ordinary")]
    pub hardness: u8,
    /// One of the map's [`MapInfo::materials`].
    pub material: String,
}

/// A map's water look (M16.4, `map.json`'s optional `water`): the settings
/// the water stack reads instead of its own constants.
///
/// Every field defaults to the value the M7 shaders and the renderer use
/// (milky water, a 48 m swell). A map without the field gets the client's
/// look instead, the prototype's sea ([`WaterLook::prototype`]); an empty
/// object, or the fields it leaves out, take these defaults. The values
/// are the shaders' units: absorption and the caustic scale are inverse
/// metres, the colours are the water body's in-scattered radiance in cd/m²
/// (the scene's working space), and the swell is metres.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WaterLook {
    /// Absorption per channel, inverse metres (`terrain.frag`'s tint uses
    /// 0.08 per metre; the M7 path broadcasts it).
    pub absorption: [f32; 3],
    /// The water body's in-scattered radiance, shallow and deep (cd/m²),
    /// from `terrain.frag`.
    pub shallow: [f32; 3],
    pub deep: [f32; 3],
    /// The wind's direction in the ground plane (x, z; normalised here) and
    /// its speed in m/s.
    pub wind: [f32; 2],
    pub wind_speed: f32,
    /// The dominant swell: amplitude and wavelength in metres
    /// (`water.frag`'s first train).
    pub swell_amplitude: f32,
    pub swell_length: f32,
    /// Shore and impact foam, 0..1 (`water.frag` clamps it at 0.9).
    pub foam: f32,
    /// The caustic web's scale, inverse metres (`terrain.frag` uses 0.12).
    pub caustics: f32,
    /// A submerged unit is tinted as if seen through `sub_tint` times the
    /// water above it, at most `sub_tint_max` metres, keeping `sub_keep` of
    /// its brightness. `outline` adds the soft hull outline aid.
    pub sub_tint: f32,
    pub sub_keep: f32,
    pub sub_tint_max: f32,
    pub outline: bool,
}

impl WaterLook {
    /// The M7 frame's look, field for field (see each field's source).
    pub fn defaults() -> Self {
        Self {
            absorption: [0.08; 3],
            shallow: [3146.0, 7471.0, 8258.0],
            deep: [786.0, 3146.0, 4719.0],
            // The first wave train: direction 0.55 rad, 48 m, steepness
            // 0.05; its deep-water phase speed.
            wind: [0.55f32.cos(), 0.55f32.sin()],
            wind_speed: (9.81 * std::f32::consts::TAU / 48.0).sqrt(),
            swell_amplitude: 0.05 * 48.0 / std::f32::consts::TAU,
            swell_length: 48.0,
            foam: 0.9,
            caustics: 0.12,
            // A unit is seen through the water over it, but keeps this much
            // of its paint however deep it is.
            sub_tint: 1.0,
            sub_keep: 0.4,
            sub_tint_max: 24.0,
            outline: false,
        }
    }
}

impl WaterLook {
    /// The RedAlert-graphics prototype's sea (`~/RedAlert-graphics`,
    /// `shaders/common.glsl` and `ocean_waves.glsl`): clear, green-
    /// transmitting water that loses red first (its `WATER_ABSORB`), a dark
    /// teal-blue in-scatter a few percent of sunlit sand (its underwater
    /// `scatter`), its default swell (0.55 m on a 105 m train, the first
    /// train's direction) and its 14 m caustic tile. The client's look for
    /// a map without its own; the M7 surface ignores it.
    pub fn prototype() -> Self {
        Self {
            absorption: [0.42, 0.15, 0.13],
            shallow: [300.0, 700.0, 640.0],
            deep: [150.0, 470.0, 450.0],
            wind: [0.274_721_13, -0.961_523_95],
            wind_speed: (9.81 * std::f32::consts::TAU / 105.0).sqrt(),
            swell_amplitude: 0.4,
            swell_length: 105.0,
            caustics: 1.0 / 14.0,
            ..Self::defaults()
        }
    }
}

impl Default for WaterLook {
    fn default() -> Self {
        Self::defaults()
    }
}

/// [`MapInfo::cells`] in the file.
mod sides {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    #[serde(untagged)]
    enum Sides {
        Square(i32),
        Both([i32; 2]),
    }

    pub fn serialize<S: Serializer>(&[w, h]: &[i32; 2], s: S) -> Result<S::Ok, S::Error> {
        if w == h { Sides::Square(w) } else { Sides::Both([w, h]) }.serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[i32; 2], D::Error> {
        Ok(match Sides::deserialize(d)? {
            Sides::Square(n) => [n; 2],
            Sides::Both(both) => both,
        })
    }
}

/// Most materials a map has (what the ground's shader blends between).
pub const MAX_MATERIALS: usize = 12;

/// `map.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MapInfo {
    pub version: u32,
    /// Cells across and down, 8 world units each (16 to 8192); in the file one
    /// number for a square map, `[across, down]` for another.
    #[serde(with = "sides")]
    pub cells: [i32; 2],
    #[serde(default)]
    pub seed: u64,
    /// Water surface in decimetres; `None`: a dry map.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub water_level: Option<i16>,
    /// The heights (metres) of `height.png`'s 0 and 65535, within
    /// 0..=[`MAX_GROUND`]; `None` (and no field in the file): its values are
    /// centimetres.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heights: Option<[f32; 2]>,
    pub types: Vec<TerrainType>,
    /// The materials the types show, by name, at most [`MAX_MATERIALS`]:
    /// the tileset has a material of each name, and a cell is drawn as its
    /// own, nothing else. The sim knows two by their place: it shows a cell it
    /// blocks as the fourth (`Material::Rock`) and one it opens again as the
    /// first. Without the field, [`MATERIALS`].
    #[serde(default = "standard", skip_serializing_if = "is_standard")]
    pub materials: Vec<String>,
    /// Start points, world units.
    #[serde(default)]
    pub starts: Vec<[f32; 2]>,
    #[serde(default)]
    pub description: String,
    /// The material tileset the map is drawn with, by name: one of the
    /// content's `tilesets/` or a procedural one; `None` (and no field in the
    /// file) leaves it to the client. Only drawn: the sim never reads it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tileset: Option<String>,
    /// The water stack's settings ([`WaterLook`]); `None` (and no field in
    /// the file) leaves the look to the client (`ae-client`: the
    /// prototype's sea), and older archives round-trip byte for byte.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub water: Option<WaterLook>,
}

fn ordinary() -> u8 {
    1
}

fn is_ordinary(hardness: &u8) -> bool {
    *hardness == 1
}

fn standard() -> Vec<String> {
    MATERIALS.map(String::from).to_vec()
}

fn is_standard(names: &Vec<String>) -> bool {
    *names == MATERIALS
}

impl MapInfo {
    /// The map's sides in world units, x and y.
    pub fn extent(&self) -> [f32; 2] {
        self.cells.map(|n| n as f32 * NavConfig::default().cell_size)
    }
}

/// A loaded map: its info, the ground's height at each corner of the cells
/// (one more than cells each way, as `height.png` has it: [`GameMap::heights`]) and the
/// cells' type indices.
#[derive(Clone, Debug, PartialEq)]
pub struct GameMap {
    pub info: MapInfo,
    pub corners: Vec<u16>,
    pub types: Vec<u8>,
}

/// The samples of a greyscale PNG that must be `w` by `h`.
fn decode_png(bytes: &[u8], name: &str, [w, h]: [i32; 2], depth: png::BitDepth) -> Result<Vec<u8>> {
    let mut d = png::Decoder::new(bytes);
    d.set_transformations(png::Transformations::IDENTITY);
    let mut r = d.read_info().with_context(|| format!("{name}: not a PNG"))?;
    let info = r.info();
    ensure!(
        info.width == w as u32 && info.height == h as u32,
        "{name} is {}x{}; the map needs {w}x{h}",
        info.width,
        info.height
    );
    ensure!(
        info.color_type == png::ColorType::Grayscale && info.bit_depth == depth,
        "{name} must be {}-bit greyscale (is {:?} {:?})",
        depth as u8,
        info.color_type,
        info.bit_depth
    );
    let mut buf = vec![0; r.output_buffer_size()];
    let f = r
        .next_frame(&mut buf)
        .with_context(|| format!("{name}: bad PNG data"))?;
    buf.truncate(f.buffer_size());
    Ok(buf)
}

fn encode_png(data: &[u8], [w, h]: [i32; 2], depth: png::BitDepth) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut e = png::Encoder::new(&mut out, w as u32, h as u32);
    e.set_color(png::ColorType::Grayscale);
    e.set_depth(depth);
    e.set_compression(png::Compression::Default);
    e.set_filter(png::FilterType::Paeth);
    e.set_adaptive_filter(png::AdaptiveFilterType::NonAdaptive);
    let mut w = e.write_header()?;
    w.write_image_data(data)?;
    w.finish()?;
    Ok(out)
}

impl GameMap {
    /// The map at the root of `vfs` (the map package mounted, possibly
    /// under others).
    pub fn load(vfs: &Vfs) -> Result<Self> {
        let info: MapInfo = serde_json::from_slice(&vfs.read(MAP_JSON)?).context(MAP_JSON)?;
        ensure!(
            info.version == VERSION,
            "{MAP_JSON} version {} (this engine reads {VERSION})",
            info.version
        );
        ensure!(
            info.cells.iter().all(|n| (16..=8192).contains(n)),
            "{MAP_JSON}: {} by {} cells (16..=8192 each way)",
            info.cells[0],
            info.cells[1]
        );
        ensure!(
            !info.types.is_empty() && info.types.len() <= 256,
            "{MAP_JSON}: {} terrain types (1..=256)",
            info.types.len()
        );
        let names = &info.materials;
        ensure!(
            (1..=MAX_MATERIALS).contains(&names.len()),
            "{MAP_JSON}: {} materials (1..={MAX_MATERIALS})",
            names.len()
        );
        for t in &info.types {
            ensure!(t.cost >= 1, "terrain type {}: cost 0 (1..=255)", t.name);
            ensure!(t.hardness >= 1, "terrain type {}: hardness 0 (1..=255)", t.name);
            ensure!(
                names.contains(&t.material),
                "terrain type {}: material {:?} (one of {names:?})",
                t.name,
                t.material
            );
        }
        if let Some(w) = info.water_level {
            ensure!(w >= 0, "{MAP_JSON}: water level {w} (0..={})", i16::MAX);
        }
        if let Some([low, high]) = info.heights {
            ensure!(
                0.0 <= low && low <= high && high <= MAX_GROUND,
                "{MAP_JSON}: heights {low} to {high} (0 to {MAX_GROUND} m, the lowest first)"
            );
        }
        let extent = info.extent();
        for s in &info.starts {
            ensure!(
                s.iter().zip(extent).all(|(v, side)| (0.0..side).contains(v)),
                "start {s:?} outside the map ({} by {})",
                extent[0],
                extent[1]
            );
        }
        let corners = info.cells.map(|n| n + 1);
        let raw = decode_png(&vfs.read(HEIGHT_PNG)?, HEIGHT_PNG, corners, png::BitDepth::Sixteen)?;
        let corners = raw.as_chunks::<2>().0.iter().map(|b| u16::from_be_bytes(*b)).collect();
        let types = decode_png(&vfs.read(TYPES_PNG)?, TYPES_PNG, info.cells, png::BitDepth::Eight)?;
        if let Some(i) = types.iter().position(|&t| t as usize >= info.types.len()) {
            bail!(
                "{TYPES_PNG}: cell ({}, {}) has type {}; the table has {}",
                i as i32 % info.cells[0],
                i as i32 / info.cells[0],
                types[i],
                info.types.len()
            );
        }
        Ok(Self { info, corners, types })
    }

    /// Each corner's height, metres.
    pub fn heights(&self) -> Vec<f32> {
        let of = |&h: &u16| match self.info.heights {
            None => metres(h as i32),
            Some([low, high]) => {
                let (low, high) = (low as f64, high as f64);
                (low + (high - low) * (h as f64 / u16::MAX as f64)) as f32
            }
        };
        self.corners.iter().map(of).collect()
    }

    /// `heights` (metres) as `height.png` has them over the range from the
    /// lowest to the highest: that range and the values. On whole centimetres
    /// under 656 m they stay as they are, and there is no range.
    pub fn pack(heights: &[f32]) -> Result<(Option<[f32; 2]>, Vec<u16>)> {
        if let Some(i) = heights.iter().position(|h| !(0.0..=MAX_GROUND).contains(h)) {
            bail!("corner {i}: ground {} m (0 to {MAX_GROUND})", heights[i]);
        }
        let whole = |h: f32| u16::try_from(centimetres(h)).ok().filter(|&cm| metres(cm as i32) == h);
        if let Some(cm) = heights.iter().map(|&h| whole(h)).collect() {
            return Ok((None, cm));
        }
        let low = heights.iter().copied().fold(f32::MAX, f32::min);
        let high = heights.iter().copied().fold(f32::MIN, f32::max);
        let span = (high as f64 - low as f64).max(f64::MIN_POSITIVE);
        let of = |&h: &f32| ((h as f64 - low as f64) / span * u16::MAX as f64).round() as u16;
        Ok((Some([low, high]), heights.iter().map(of).collect()))
    }

    /// Its sides in world units, x and y.
    pub fn extent(&self) -> [f32; 2] {
        self.info.extent()
    }

    /// The nav terrain (the engine's cell size and sectors).
    pub fn to_terrain(&self) -> Terrain {
        let (cfg, [w, h]) = (NavConfig::default(), self.info.cells);
        let g = WorldGeometry::new(w, h, cfg.cell_size, cfg.sector_cells);
        let material: Vec<u8> = self
            .info
            .types
            .iter()
            .map(|t| self.info.materials.iter().position(|m| *m == t.material).unwrap() as u8)
            .collect();
        let of_type = |f: &dyn Fn(usize) -> u8| -> Vec<u8> { self.types.iter().map(|&k| f(k as usize)).collect() };
        let ground = GroundVersion::from_corners(
            g.cells_x,
            g.cells_y,
            &self.heights(),
            &of_type(&|k| self.info.types[k].solid as u8),
            &of_type(&|k| material[k]),
            self.info.water_level.unwrap_or(NO_WATER),
            self.info.water_level.is_some(),
        );
        let cell = |x: i32, y: i32| self.types[(y * g.cells_x + x) as usize] as usize;
        let ground = ground.with_hardness(|x, y| self.info.types[cell(x, y)].hardness);
        Terrain::new(g, self.info.seed, ground, of_type(&|k| self.info.types[k].cost))
    }

    /// The map of a terrain (without overlays): one type per
    /// distinct (cost, solid, material, hardness), in that order.
    pub fn from_terrain(t: &Terrain, starts: Vec<[f32; 2]>, description: &str) -> Result<Self> {
        ensure!(t.overlay.is_empty(), "a terrain with cost overlays");
        let n = t.len();
        let cell = |i: usize| ((i as i32) % t.geom.cells_x, (i as i32) / t.geom.cells_x);
        let key = |i: usize| {
            let (x, y) = cell(i);
            (
                t.move_cost[i],
                t.blocked_xy(x, y) as u8,
                t.material(x, y),
                t.ground.cell_hardness(x, y),
            )
        };
        let mut keys: Vec<(u8, u8, u8, u8)> = (0..n).map(key).collect();
        keys.sort_unstable();
        keys.dedup();
        ensure!(keys.len() <= 256, "{} distinct terrain types (at most 256)", keys.len());
        let (heights, corners) = Self::pack(&t.ground.corners_flat())?;
        let types = (0..n).map(|i| keys.binary_search(&key(i)).unwrap() as u8).collect();
        let types_table = keys
            .iter()
            .map(|&(cost, solid, m, hardness)| {
                let material = MATERIALS.get(m as usize).with_context(|| format!("material id {m}"))?;
                Ok(TerrainType {
                    name: format!(
                        "{material}-{cost}{}{}",
                        if solid != 0 { "-solid" } else { "" },
                        if hardness > 1 {
                            format!("-hard{hardness}")
                        } else {
                            String::new()
                        }
                    ),
                    cost,
                    solid: solid != 0,
                    hardness,
                    material: material.to_string(),
                })
            })
            .collect::<Result<_>>()?;
        let water_level = (t.water_level() != NO_WATER).then_some(t.water_level());
        Ok(Self {
            info: MapInfo {
                version: VERSION,
                cells: [t.geom.cells_x, t.geom.cells_y],
                seed: t.seed,
                water_level,
                heights,
                types: types_table,
                materials: standard(),
                starts,
                description: description.into(),
                tileset: None,
                water: None,
            },
            corners,
            types,
        })
    }

    /// `map.json`, `height.png` and `types.png`, deterministic.
    pub fn files(&self) -> Result<BTreeMap<String, Vec<u8>>> {
        let mut f = BTreeMap::new();
        // serde_json::Value objects keep keys sorted.
        let mut json = serde_json::to_string_pretty(&serde_json::to_value(&self.info)?)?;
        json.push('\n');
        f.insert(MAP_JSON.into(), json.into_bytes());
        let be: Vec<u8> = self.corners.iter().flat_map(|h| h.to_be_bytes()).collect();
        f.insert(
            HEIGHT_PNG.into(),
            encode_png(&be, self.info.cells.map(|n| n + 1), png::BitDepth::Sixteen)?,
        );
        f.insert(
            TYPES_PNG.into(),
            encode_png(&self.types, self.info.cells, png::BitDepth::Eight)?,
        );
        Ok(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn same(a: &Terrain, b: &Terrain) {
        assert_eq!(
            (a.geom.cells_x, a.geom.cell_size, a.geom.sector_cells, a.seed, a.version),
            (b.geom.cells_x, b.geom.cell_size, b.geom.sector_cells, b.seed, b.version)
        );
        assert_eq!(a.move_cost, b.move_cost);
        let cells = |t: &Terrain| {
            (0..t.geom.cells_y)
                .flat_map(|y| (0..t.geom.cells_x).map(move |x| (x, y)))
                .map(|(x, y)| (t.surface(x, y), t.blocked_xy(x, y), t.material(x, y), t.depth(x, y)))
                .collect::<Vec<_>>()
        };
        assert!(cells(a) == cells(b));
        assert!(a.water_level() == b.water_level() && a.has_water() == b.has_water());
        assert_eq!(a.digest(), b.digest());
    }

    fn mount(files: &BTreeMap<String, Vec<u8>>, name: &str) -> Vfs {
        let mut all = files.clone();
        all.insert(
            ae_vfs::MANIFEST.into(),
            format!("{{\"name\": \"{name}\", \"version\": \"1\", \"kind\": \"map\"}}").into_bytes(),
        );
        let mut v = Vfs::new();
        v.mount_opened(ae_vfs::Archive::parse(ae_vfs::zip::write(&all).unwrap()).unwrap());
        v
    }

    /// Both crossing maps and the M16 coast map survive export, an archive
    /// and loading, bit for bit (nav digests and start points included), and
    /// the files are deterministic. The coast's own starts are on dry land.
    /// The client's default map (`tools/maps/mesas.py`): it names its
    /// tileset, has two starts on open ground, and a half turn maps it onto
    /// itself, so both sides play the same ground.
    #[test]
    fn the_mesas_are_the_same_for_both_sides() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../games/skirmish/maps/mesas");
        let mut vfs = Vfs::new();
        vfs.mount(dir).unwrap();
        let map = GameMap::load(&vfs).unwrap();
        assert_eq!(map.info.tileset.as_deref(), Some("mars"));
        assert_eq!(map.info.materials[1], "rippled sand");
        // The walls' feet and rims are hard, and the bases' ground is not.
        let ground = Arc::clone(&map.to_terrain().ground);
        let [cells, _] = map.info.cells;
        for (x, y) in (1..cells - 1).flat_map(|y| (1..cells - 1).map(move |x| (x, y))) {
            let by_wall = (-1..=1).any(|j| (-1..=1).any(|i| ground.blocked(x + i, y + j)));
            let open = !ground.blocked(x, y);
            assert!(!(open && by_wall) || ground.cell_hardness(x, y) > 10, "({x}, {y})");
        }
        let start = map.info.starts[0].map(|v| (v / 8.0) as i32);
        assert_eq!(ground.cell_hardness(start[0], start[1]), 1);
        let shown = map.to_terrain().material(0, 0) as usize;
        let type_ = &map.info.types[map.types[0] as usize];
        assert_eq!(map.info.materials[shown], type_.material, "by the map's own names");
        assert!(map.corners.iter().eq(map.corners.iter().rev()));
        assert!(map.types.iter().eq(map.types.iter().rev()));
        let [a, b] = map.info.starts[..] else {
            panic!("{} starts", map.info.starts.len())
        };
        assert_eq!(map.extent(), [8192.0; 2]);
        assert_eq!(a.map(|v| 8192.0 - v), b);
        let cell = a.map(|v| (v / NavConfig::default().cell_size) as i32);
        assert!(!map.to_terrain().blocked_xy(cell[0], cell[1]));
        // The name survives a round trip, as the rest does.
        let json = map.files().unwrap()[MAP_JSON].clone();
        assert_eq!(serde_json::from_slice::<MapInfo>(&json).unwrap(), map.info);
    }

    #[test]
    fn generated_maps_round_trip_through_a_package() {
        for (name, t, starts) in [
            (
                "land",
                ae_nav::scenario::land_crossing_terrain(256),
                vec![[300.0, 1800.0], [1800.0, 300.0]],
            ),
            (
                "water",
                ae_nav::scenario::water_crossing_terrain(256),
                vec![[300.0, 1800.0], [1800.0, 300.0]],
            ),
            (
                "coast",
                ae_nav::scenario::coast_terrain(256),
                ae_nav::scenario::coast_starts(256),
            ),
        ] {
            let m = GameMap::from_terrain(&t, starts.clone(), name).unwrap();
            let files = m.files().unwrap();
            assert_eq!(files, m.files().unwrap(), "deterministic");
            let vfs = mount(&files, name);
            let back = GameMap::load(&vfs).unwrap();
            assert_eq!(back, m);
            assert_eq!(back.info.starts, starts, "{name}: the archive keeps the start points");
            let laid = back.to_terrain();
            same(&laid, &t);
            assert_eq!(back.info.water_level.is_some(), name != "land");
            if name == "coast" {
                for start in &back.info.starts {
                    let c = laid.geom.world_to_cell(ae_nav::math::WorldPos::new(start[0], start[1]));
                    assert_eq!(laid.depth(c.x, c.y), 0, "coast start {start:?} is under water");
                    assert!(!laid.blocked_xy(c.x, c.y), "coast start {start:?} is blocked");
                }
            }
        }
    }

    /// A map wider than high, and one higher than wide: every cell and corner
    /// keeps its place, and a start may lie past the shorter side.
    #[test]
    fn maps_need_not_be_square() {
        for (w, h, start, off) in [
            (128, 64, [1000.0, 500.0], [500.0, 1000.0]),
            (64, 128, [500.0, 1000.0], [1000.0, 500.0]),
        ] {
            let geom = WorldGeometry::new(w, h, 8.0, 64);
            let mut cells = ae_nav::terrain::TerrainCells::new(geom, 7);
            for i in 0..(w * h) as usize {
                let (x, y) = (i as i32 % w, i as i32 / w);
                cells.height[i] = (2 * x + 3 * y) as i16;
                cells.move_cost[i] = 10 + (x / 32 + 4 * (y / 32)) as u8;
            }
            let t = cells.finish();
            let m = GameMap::from_terrain(&t, vec![start], "").unwrap();
            assert_eq!((m.info.cells, m.extent()), ([w, h], [w as f32 * 8.0, h as f32 * 8.0]));
            let files = m.files().unwrap();
            let json: serde_json::Value = serde_json::from_slice(&files[MAP_JSON]).unwrap();
            assert_eq!(json["cells"], serde_json::json!([w, h]));
            let back = GameMap::load(&mount(&files, "oblong")).unwrap();
            assert_eq!(back, m);
            same(&back.to_terrain(), &t);
            let mut wrong = m.clone();
            wrong.info.starts = vec![off];
            let e = GameMap::load(&mount(&wrong.files().unwrap(), "off")).unwrap_err();
            assert!(format!("{e:#}").contains("outside the map"), "{e:#}");
        }
        let square = GameMap::from_terrain(&ae_nav::scenario::land_crossing_terrain(64), vec![], "").unwrap();
        let json: serde_json::Value = serde_json::from_slice(&square.files().unwrap()[MAP_JSON]).unwrap();
        assert_eq!(json["cells"], 64, "a square map's file is as it was");
    }

    /// The optional water settings (M16.4): an archive without them loads
    /// and re-exports byte for byte; one with them round-trips; a partial
    /// object takes the defaults for the rest; an unknown field is refused.
    #[test]
    fn water_settings_are_optional_and_round_trip() {
        let t = ae_nav::scenario::water_crossing_terrain(256);
        let plain = GameMap::from_terrain(&t, vec![], "plain").unwrap();
        assert!(plain.info.water.is_none(), "a generated map has no settings by default");
        let plain_files = plain.files().unwrap();
        let files = plain_files.clone();
        assert!(
            !String::from_utf8(files[MAP_JSON].clone())
                .unwrap()
                .contains("\"water\":"),
            "no water-settings field is written when there are none"
        );
        let vfs = mount(&files, "plain");
        let back = GameMap::load(&vfs).unwrap();
        assert_eq!(back, plain);
        assert_eq!(back.info.water, None);
        assert_eq!(
            back.files().unwrap(),
            files,
            "an archive without the field re-exports the same bytes"
        );

        let mut set = plain.clone();
        set.info.water = Some(WaterLook {
            foam: 0.25,
            absorption: [0.2, 0.06, 0.05],
            outline: true,
            ..WaterLook::default()
        });
        let files = set.files().unwrap();
        assert_eq!(files, set.files().unwrap(), "deterministic");
        let json = String::from_utf8(files[MAP_JSON].clone()).unwrap();
        assert!(json.contains("\"water\""), "the field is written: {json}");
        let vfs = mount(&files, "set");
        let back = GameMap::load(&vfs).unwrap();
        assert_eq!(back, set);
        assert_eq!(back.info.water, set.info.water);

        // A partial object: the fields it names, the defaults for the rest.
        let with = |water: serde_json::Value| {
            let mut value: serde_json::Value = serde_json::from_slice(&plain_files[MAP_JSON]).unwrap();
            value["water"] = water;
            let mut edited = plain_files.clone();
            edited.insert(MAP_JSON.into(), serde_json::to_vec_pretty(&value).unwrap());
            edited
        };
        let edited = with(serde_json::json!({"foam": 0.5}));
        let vfs = mount(&edited, "partial");
        let loaded = GameMap::load(&vfs).unwrap();
        let water = loaded.info.water.expect("the partial object is read");
        assert_eq!(water.foam, 0.5);
        assert_eq!(water.absorption, WaterLook::default().absorption, "the rest default");
        assert_eq!(water.swell_length, 48.0);

        // An unknown field inside the object is refused, naming it.
        let edited = with(serde_json::json!({"unused": 0}));
        let vfs = mount(&edited, "bad");
        let error = format!("{:#}", GameMap::load(&vfs).unwrap_err());
        assert!(error.contains("unknown field `unused`"), "{error}");
    }

    /// Heights between two in metres, as an importer writes them: the ends come
    /// back exactly and the rest to half a step; whole centimetres need no range.
    #[test]
    fn heights_are_read_over_their_range() {
        let m = GameMap::from_terrain(&ae_nav::scenario::land_crossing_terrain(64), vec![], "").unwrap();
        assert_eq!(m.info.heights, None);
        assert!(
            !String::from_utf8(m.files().unwrap()[MAP_JSON].clone())
                .unwrap()
                .contains("heights")
        );
        let (low, high) = (5.0, 4217.33);
        let slope: Vec<f32> = (0..65 * 65)
            .map(|i| low + (high - low) * (i as f32 / (65.0 * 65.0 - 1.0)))
            .collect();
        let mut tall = m.clone();
        (tall.info.heights, tall.corners) = GameMap::pack(&slope).unwrap();
        assert_eq!(tall.info.heights, Some([low, high]));
        let back = GameMap::load(&mount(&tall.files().unwrap(), "tall")).unwrap();
        assert_eq!(back, tall);
        let ground = Arc::clone(&back.to_terrain().ground);
        assert_eq!((ground.corner(0, 0), ground.corner(64, 64)), (low, high));
        let step = (high - low) / 65535.0;
        let off = slope
            .iter()
            .zip(back.heights())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(off <= 0.51 * step, "{off} m with steps of {step}");
        assert!(GameMap::pack(&[0.0, MAX_GROUND + 1.0]).is_err() && GameMap::pack(&[f32::NAN]).is_err());
    }

    type Edit<'a> = &'a dyn Fn(&mut BTreeMap<String, Vec<u8>>);

    #[test]
    fn bad_maps_are_named() {
        let m = GameMap::from_terrain(&ae_nav::scenario::land_crossing_terrain(64), vec![], "").unwrap();
        let check = |edit: Edit, want: &str| {
            let mut f = m.files().unwrap();
            edit(&mut f);
            let vfs = mount(&f, "bad");
            let e = format!("{:#}", GameMap::load(&vfs).unwrap_err());
            assert!(e.contains(want), "{want:?} in {e}");
        };
        let mut wrong = m.clone();
        wrong.types[5] = 250;
        let types = wrong.files().unwrap().remove(TYPES_PNG).unwrap();
        check(&|f| drop(f.insert(TYPES_PNG.into(), types.clone())), "has type 250");
        let mut small = m.clone();
        small.info.cells = [32; 2];
        small.corners.truncate(33 * 33);
        small.types.truncate(32 * 32);
        let h = small.files().unwrap().remove(HEIGHT_PNG).unwrap();
        check(
            &|f| drop(f.insert(HEIGHT_PNG.into(), h.clone())),
            "height.png is 33x33; the map needs 65x65",
        );
        let t8 = encode_png(&[0; 65 * 65], [65; 2], png::BitDepth::Eight).unwrap();
        check(&|f| drop(f.insert(HEIGHT_PNG.into(), t8.clone())), "16-bit greyscale");
        check(&|f| drop(f.remove(TYPES_PNG)), "types.png");
        check(
            &|f| {
                drop(
                    f.insert(
                        MAP_JSON.into(),
                        String::from_utf8(f[MAP_JSON].clone())
                            .unwrap()
                            .replace("\"road\"", "\"lava\"")
                            .into_bytes(),
                    ),
                )
            },
            "material \"lava\"",
        );
        check(
            &|f| {
                let json = String::from_utf8(f[MAP_JSON].clone()).unwrap();
                let other = json.replace("\"version\": 2", "\"version\": 99");
                drop(f.insert(MAP_JSON.into(), other.into_bytes()))
            },
            "version 99 (this engine reads 2)",
        );
        for range in ["[9, 3]", "[-1, 3]", "[0, 90000]"] {
            check(
                &|f| {
                    let json = String::from_utf8(f[MAP_JSON].clone()).unwrap();
                    let other = json.replace("\"version\": 2", &format!("\"version\": 2, \"heights\": {range}"));
                    drop(f.insert(MAP_JSON.into(), other.into_bytes()))
                },
                "the lowest first",
            );
        }
        check(
            &|f| {
                drop(
                    f.insert(
                        MAP_JSON.into(),
                        String::from_utf8(f[MAP_JSON].clone())
                            .unwrap()
                            .replace("\"version\": 2", "\"version\": 2, \"colour\": 3")
                            .into_bytes(),
                    ),
                )
            },
            "unknown field",
        );
    }
}
