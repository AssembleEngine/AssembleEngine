//! A Recoil map's own files: the archive they come in, and the `.smf` with
//! its `.smt` tiles (Spring's map format, little endian; the format is
//! described in RecoilEngine's `rts/Map/SMF/SMFFormat.h`).

use super::lua::Table;
use super::picture::{blocks, dxt1};
use anyhow::{Context, Result, bail, ensure};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;

/// Most bytes that are unpacked of an archive.
const MOST: u64 = 4 << 30;
/// A tile in a `.smt`: 32 by 32 texels of DXT1 with four levels.
const TILE: usize = 680;
/// A tile's first level.
const PAINT: usize = 512;

/// A map's files by their paths, in lower case: Recoil's are found without
/// regard to it.
pub struct Files(BTreeMap<String, Vec<u8>>);

/// What of an archive is of use here: a model only as its first bytes.
fn wanted(path: &str) -> Option<usize> {
    let end = path.rsplit_once('.')?.1;
    match end {
        "lua" | "smf" | "smt" => Some(usize::MAX),
        "dds" | "tga" | "png" | "bmp" | "jpg" | "jpeg" if path.starts_with("maps/") => Some(usize::MAX),
        "s3o" => Some(24),
        _ => None,
    }
}

impl Files {
    /// From an archive (`.sd7`: 7z, `.sdz`: zip) or a directory.
    pub fn open(source: &Path) -> Result<Self> {
        let mut files = BTreeMap::new();
        let mut total = 0;
        let mut keep = |path: &str, from: &mut dyn Read| -> std::io::Result<()> {
            let path = path.replace('\\', "/").to_lowercase();
            if let Some(most) = wanted(&path) {
                let mut bytes = Vec::new();
                from.take((most as u64).min(MOST - total + 1)).read_to_end(&mut bytes)?;
                total += bytes.len() as u64;
                if total > MOST {
                    return Err(std::io::Error::other("more than 4 GB unpacked"));
                }
                files.insert(path, bytes);
            }
            Ok(())
        };
        if source.is_dir() {
            let mut dirs = vec![source.to_path_buf()];
            while let Some(dir) = dirs.pop() {
                for entry in std::fs::read_dir(&dir).with_context(|| format!("{}", dir.display()))? {
                    let (path, kind) = (entry.as_ref().unwrap().path(), entry?.file_type()?);
                    if kind.is_dir() {
                        dirs.push(path);
                    } else if kind.is_file() {
                        let name = path.strip_prefix(source)?.to_string_lossy().into_owned();
                        keep(&name, &mut std::fs::File::open(&path)?).with_context(|| name.clone())?;
                    }
                }
            }
        } else if source.extension().is_some_and(|e| e.eq_ignore_ascii_case("sdz")) {
            let zip = ae_vfs::Archive::open(source)?;
            for path in zip.paths().map(String::from).collect::<Vec<_>>() {
                if wanted(&path.to_lowercase()).is_some() {
                    keep(&path, &mut &*zip.read(&path).unwrap()?)?;
                }
            }
        } else {
            let mut archive = sevenz_rust2::ArchiveReader::open(source, sevenz_rust2::Password::empty())
                .with_context(|| format!("{}: not a 7z archive that can be read", source.display()))?;
            archive
                .for_each_entries(|entry, from| {
                    if !entry.is_directory() {
                        keep(entry.name(), from)?;
                    }
                    Ok(true)
                })
                .with_context(|| format!("unpacking {}", source.display()))?;
        }
        Ok(Self(files))
    }

    /// The file `name` names, from the root or from `maps/`, and its path.
    pub fn find(&self, name: &str) -> Option<(&str, &[u8])> {
        let name = name.replace('\\', "/").to_lowercase();
        let (path, bytes) = (self.0.get_key_value(&name)).or_else(|| self.0.get_key_value(&format!("maps/{name}")))?;
        Some((path, bytes))
    }

    /// The files whose paths end so.
    pub fn ending<'a>(&'a self, end: &'a str) -> impl Iterator<Item = (&'a str, &'a [u8])> {
        (self.0.iter())
            .filter(move |(path, _)| path.ends_with(end))
            .map(|(path, bytes)| (&path[..], &bytes[..]))
    }
}

/// Something that stands on a map.
#[derive(Clone, Debug, PartialEq)]
pub struct Feature {
    /// In lower case.
    pub name: String,
    pub x: f64,
    pub z: f64,
    /// Its heading, 65,536 to a turn.
    pub heading: f64,
}

pub struct Smf {
    /// Cells across and down.
    pub w: usize,
    pub h: usize,
    /// Ground heights at the cells' corners, metres; water is at 0.
    pub heights: Vec<f32>,
    /// A terrain type per two by two cells.
    pub types: Vec<u8>,
    /// The ground texture's mean colour in each cell (sRGB).
    pub colour: Vec<[u8; 3]>,
    /// The texture's tiles, 32 texels square and a texel a metre, and the
    /// one in each four by four cells.
    tiles: Vec<[u8; PAINT]>,
    index: Vec<u32>,
    /// 1,024 square.
    pub minimap: Vec<[u8; 3]>,
    pub features: Vec<Feature>,
}

/// Little-endian reads that fail past the end.
struct Bytes<'a>(&'a [u8]);

impl<'a> Bytes<'a> {
    fn part(&self, at: usize, n: usize) -> Result<&'a [u8]> {
        (at.checked_add(n).and_then(|end| self.0.get(at..end))).context("the map file is cut short")
    }
    fn int(&self, at: usize) -> Result<i32> {
        Ok(i32::from_le_bytes(self.part(at, 4)?.try_into()?))
    }
    fn size(&self, at: usize) -> Result<usize> {
        usize::try_from(self.int(at)?).context("a size or a place below 0")
    }
    fn float(&self, at: usize) -> Result<f64> {
        Ok(f32::from_le_bytes(self.part(at, 4)?.try_into()?) as f64)
    }
    /// The text at `at` and where its end is.
    fn text(&self, at: usize) -> Result<(String, usize)> {
        let rest = self.0.get(at..).context("the map file is cut short")?;
        let n = rest.iter().position(|&b| b == 0).context("a name without an end")?;
        Ok((rest[..n].iter().map(|&b| b as char).collect(), at + n + 1))
    }
}

impl Smf {
    /// The map in `files`, with what its `mapinfo.lua` says instead.
    pub fn read(files: &Files, info: &Table) -> Result<Self> {
        let named = info.text("mapfile").and_then(|name| files.find(name));
        let (path, bytes) =
            (named.or_else(|| files.ending(".smf").next())).context("no .smf in it: not a Recoil map")?;
        Self::parse(bytes, files, info).with_context(|| path.to_string())
    }

    fn parse(bytes: &[u8], files: &Files, info: &Table) -> Result<Self> {
        let b = Bytes(bytes);
        ensure!(bytes.starts_with(b"spring map file\0"), "not a Spring map file");
        let (w, h) = (b.size(24)?, b.size(28)?);
        ensure!(
            (b.int(32)?, b.int(36)?, b.int(40)?) == (8, 8, 32),
            "squares, texels or tiles of another size than 8, 8 and 32"
        );
        ensure!(
            (1..=8192).contains(&w) && (1..=8192).contains(&h) && w % 4 == 0 && h % 4 == 0,
            "{w} by {h} cells"
        );
        let low = info.number("smf.minheight").map_or_else(|| b.float(44), Ok)?;
        let high = info.number("smf.maxheight").map_or_else(|| b.float(48), Ok)?;
        let heights = (b.part(b.size(52)?, (w + 1) * (h + 1) * 2)?.as_chunks::<2>().0.iter())
            .map(|v| (u16::from_le_bytes(*v) as f64 / 65536.0 * (high - low) + low) as f32)
            .collect();
        let types = b.part(b.size(56)?, w * h / 4)?.to_vec();
        let rgb = |p: super::picture::Picture| p.texels.iter().map(|t| [t[0], t[1], t[2]]).collect();
        let minimap = b.part(b.size(64)?, 1024 * 1024 / 2)?.as_chunks::<8>().0;
        let minimap = rgb(blocks(1024, 1024, false, |i| dxt1(&minimap[i], false)));

        // A tile covers four by four cells, so its fourth level, one block,
        // has a texel a cell.
        let tiles = b.size(60)?;
        let mut at = tiles + 8;
        let mut small: Vec<[u8; 8]> = Vec::new();
        let mut paint: Vec<[u8; PAINT]> = Vec::new();
        for i in 0..b.size(tiles)? {
            let count = b.size(at)?;
            let (name, next) = b.text(at + 4)?;
            at = next;
            let name = info.text(&format!("smf.smtfilename{i}")).unwrap_or(&name);
            let file = name.rsplit(['/', '\\']).next().unwrap_or(name);
            let (_, smt) = (files.find(name).or_else(|| files.find(file)))
                .with_context(|| format!("the tiles {name} are not in it"))?;
            ensure!(smt.starts_with(b"spring tilefile\0"), "{name}: not a Spring tile file");
            let smt = Bytes(smt)
                .part(32, count.saturating_mul(TILE))
                .context(name.to_string())?;
            for t in smt.as_chunks::<TILE>().0 {
                small.push(t[TILE - 8..].try_into()?);
                paint.push(t[..PAINT].try_into()?);
            }
        }
        let index: Vec<u32> = (b.part(at, w * h / 16 * 4)?.as_chunks::<4>().0.iter())
            .map(|i| u32::from_le_bytes(*i))
            .collect();
        if let Some(i) = index.iter().find(|i| **i as usize >= small.len()) {
            bail!("tile {i} of {}", small.len());
        }
        let colour = rgb(blocks(w, h, false, |i| dxt1(&small[index[i] as usize], false)));

        let features = b.size(72)?;
        let (kinds, count) = (b.size(features)?, b.size(features + 4)?);
        let mut at = features + 8;
        let mut names = Vec::new();
        for _ in 0..kinds {
            let (name, next) = b.text(at)?;
            names.push(name.to_lowercase());
            at = next;
        }
        let features = (0..count)
            .map(|i| {
                let at = at + 24 * i;
                let kind = b.size(at)?;
                Ok(Feature {
                    name: names
                        .get(kind)
                        .with_context(|| format!("feature {i} of no kind"))?
                        .clone(),
                    x: b.float(at + 4)?,
                    z: b.float(at + 12)?,
                    heading: b.float(at + 16)?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            w,
            h,
            heights,
            types,
            colour,
            tiles: paint,
            index,
            minimap,
            features,
        })
    }

    /// A block of the ground texture, 4 texels square: the `i`th by rows.
    fn block(&self, i: usize) -> &[u8; 8] {
        let (bx, by) = (i % (self.w * 2), i / (self.w * 2));
        let tile = &self.tiles[self.index[by / 8 * (self.w / 4) + bx / 8] as usize];
        &tile.as_chunks::<8>().0[by % 8 * 8 + bx % 8]
    }

    /// The bits that say which of its block's four colours each texel has;
    /// `None`: the block is of the kind with three.
    pub fn bits(&self, i: usize) -> Option<u32> {
        let b = self.block(i);
        let end = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
        (end(0) > end(2)).then(|| u32::from_le_bytes([b[4], b[5], b[6], b[7]]))
    }

    /// The whole ground texture, a texel a metre, `w * 8` across.
    pub fn whole(&self) -> Vec<[f32; 3]> {
        let across = self.w * 8;
        let mut out = vec![[0.0; 3]; across * self.h * 8];
        for i in 0..self.w * 2 * self.h * 2 {
            let (x, y) = (i % (self.w * 2) * 4, i / (self.w * 2) * 4);
            for (k, t) in dxt1(self.block(i), false).into_iter().enumerate() {
                out[(y + k / 4) * across + x + k % 4] = [t[0] as f32, t[1] as f32, t[2] as f32];
            }
        }
        out
    }
}
