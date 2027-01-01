//! `ae-tool map-import MAP.sd7|DIR OUT_DIR`: a Recoil (Spring, Beyond All
//! Reason) map as a map package (`ae_map`) for Skirmish.
//!
//! - **The ground** is the map's own, corner for corner: both engines have
//!   square cells 8 units a side and a height per corner. Water is at 0
//!   there and at `water_level` here. Cells steeper than 45 degrees are
//!   solid, as on the Mesas.
//! - **The look** is a tileset of the map's own, in the package ([`look`]),
//!   under the map's own colours ([`tint`]).
//! - **Water** keeps its shore, and a ford stays one: the 20 m that Beyond All
//!   Reason's land units wade are 1.9 m here, where land units wade 2. The
//!   bed under it is as much higher.
//! - **What stands on it:** a feature whose model the map has is a prop of
//!   the map's own ([`own`]). A tree whose model it has not is one of the
//!   engine's firs, which are Recoil's standard trees ([`FIRS`]); a bare tree's or a rock's
//!   stand-in is Skirmish's, and crystals are made here. Other features are counted and left out.
//! - **Start points:** the bases come first: the two farthest apart of the
//!   land with most starts, or of all when no land has two. One that is not on
//!   open ground is moved there, and said.
//!
//! The map's Lua is read and never run ([`lua`]). A converted map holds its
//! authors' work: its licence is theirs.

mod look;
mod lua;
mod own;
mod picture;
mod s3o;
mod smf;
mod tint;
mod weave;

use ae_ground::version::{CM_PER_DM, centimetres};
use ae_map::props::{DECOR_JSON, PROPS_JSON, Props};
use ae_map::{GameMap, MapInfo, TerrainType};
use anyhow::{Context, Result, bail, ensure};
use look::Look;
use lua::{Table, Value};
use smf::{Feature, Files, Smf};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

const USAGE: &str = "usage: ae-tool map-import MAP.sd7|DIR OUT_DIR [--name NAME] [--scale S] [--grain G] [--props S] [--trees S] [--gltf DIR] [--sheet FILE.png]";

const CELL: f64 = 8.0;
/// A map's side is a multiple of this many cells (`NavConfig::sector_cells`).
const SECTOR: usize = 64;
/// How large a rock is here against Recoil's, whose units are larger.
const PROPS: f32 = 0.25;
/// The same of trees and other plants: theirs are 40 to 210 m high.
const PLANTS: f32 = 0.15;
/// The engine's package with its standard trees (`packages/standard`): a map they stand on
/// depends on it.
const STANDARD: &str = "ae-standard@1";
/// What Recoil draws for a map's `treetype0` to `treetype15`, in turn: the model, and how much
/// larger than it is (`features/treetype.lua` in Recoil's `springcontent.sdz`).
const FIRS: [(&str, f32); 4] = [
    ("standard_fir_tree_a", 1.0),
    ("standard_fir_tree_b", 1.0),
    ("standard_fir_tree_a", 1.3),
    ("standard_fir_tree_c", 1.0),
];
/// The lowest ground's height, metres: what craters have below them.
const BED: f64 = 5.0;
/// How deep Beyond All Reason's land units wade, and what that is here.
const FORD: f64 = 20.0;
const WADED: f64 = 1.9;
/// A solid cell's rise over its corners, centimetres.
const STEEP: i32 = 800;
/// What stops a heavy unit: a rise and a depth (centimetres), and the cells
/// it needs free around it.
const HEAVY: i32 = 950;
const WADE: i32 = 200;
const CLEAR: usize = 2;

pub struct Options {
    pub source: PathBuf,
    pub out: PathBuf,
    pub name: Option<String>,
    pub scale: f64,
    /// Where to draw the map's texture beside its materials' colours.
    pub sheet: Option<PathBuf>,
    /// Texels along a tileset layer's side.
    pub texels: u32,
    /// How strong the tileset's grain and relief are: 1 as Recoil's.
    pub grain: f32,
    /// How large the models the map brings are drawn against Recoil's.
    pub props: f32,
    /// The same of plants.
    pub trees: f32,
    /// Where to keep the glTF files that those models are converted from.
    pub gltf: Option<PathBuf>,
}

pub fn run(args: &[String]) -> Result<()> {
    let (mut paths, mut name, mut scale, mut sheet) = (Vec::new(), None, 1.0, None);
    let (mut grain, mut props, mut trees, mut gltf) = (1.0, PROPS, PLANTS, None);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = || it.next().with_context(|| format!("{a} needs a value\n{USAGE}"));
        match a.as_str() {
            "--name" => name = Some(value()?.clone()),
            "--scale" => scale = value()?.parse().context("--scale")?,
            "--grain" => grain = value()?.parse().context("--grain")?,
            "--props" => props = value()?.parse().context("--props")?,
            "--trees" => trees = value()?.parse().context("--trees")?,
            "--gltf" => gltf = Some(value()?.into()),
            "--sheet" => sheet = Some(value()?.into()),
            _ if a.starts_with("--") => bail!("unknown option {a}\n{USAGE}"),
            _ => paths.push(PathBuf::from(a)),
        }
    }
    let Ok([source, out]) = <[PathBuf; 2]>::try_from(paths) else {
        bail!("{USAGE}")
    };
    import(&Options {
        source,
        out,
        name,
        scale,
        sheet,
        texels: 1024,
        grain,
        props,
        trees,
        gltf,
    })
}

/// A name for a package: lower case, with dashes.
fn slug(title: &str) -> String {
    let words: Vec<String> = (title.to_lowercase().split(|c: char| !c.is_ascii_alphanumeric()))
        .filter(|w| !w.is_empty())
        .map(String::from)
        .collect();
    words.join("-")
}

pub fn import(o: &Options) -> Result<()> {
    ensure!(
        o.scale > 0.0 && o.scale <= 4.0,
        "--scale {} (above 0, at most 4)",
        o.scale
    );
    ensure!((0.0..=8.0).contains(&o.grain), "--grain {} (0 to 8)", o.grain);
    for (what, size) in [("--props", o.props), ("--trees", o.trees)] {
        ensure!((0.01..=4.0).contains(&size), "{what} {size} (0.01 to 4)");
    }
    if o.out.exists() {
        let empty = std::fs::read_dir(&o.out)
            .with_context(|| format!("{}", o.out.display()))?
            .next()
            .is_none();
        ensure!(
            empty || o.out.join(ae_map::MAP_JSON).is_file(),
            "{} holds something that is not a map: nothing written",
            o.out.display()
        );
    }
    let files = Files::open(&o.source)?;
    let info = (files.find("mapinfo.lua"))
        .and_then(|(_, text)| lua::read(text, "mapinfo"))
        .unwrap_or_default();
    let smf = Smf::read(&files, &info)?;
    let stem = o.source.file_stem().unwrap_or_default().to_string_lossy().into_owned();
    let title = info.text("name").map_or(stem, String::from);
    let name = o.name.clone().unwrap_or_else(|| format!("bar-{}", slug(&title)));
    ensure!(
        slug(&name) == name,
        "--name {name}: lower case letters, digits and dashes"
    );
    let (cells, scale) = scaled([smf.w, smf.h], o.scale);
    let [w, h] = cells;
    if (scale - o.scale).abs() > 1e-9 {
        println!("--scale {}: {scale:.4}, for whole sectors both ways", o.scale);
    }
    let wet = smf.heights.iter().any(|&h| h < 0.0) && !info.flag("voidwater");
    let (heights, water) = ground(&smf.heights, [smf.w, smf.h], cells, wet);
    let (range, corners) = GameMap::pack(&heights).with_context(|| title.clone())?;
    // Each cell's rise over its corners and its deepest corner under water, centimetres.
    let (rise, depth): (Vec<i32>, Vec<i32>) = (0..w * h)
        .map(|i| {
            let i = i / w * (w + 1) + i % w;
            let q = [i, i + 1, i + w + 1, i + w + 2].map(|i| centimetres(heights[i]));
            let low = *q.iter().min().unwrap();
            (
                q.iter().max().unwrap() - low,
                water.map_or(0, |w| w as i32 * CM_PER_DM - low),
            )
        })
        .unzip();

    // The map's own cells' normals and slopes, for its look.
    let at = |x: usize, y: usize| smf.heights[y * (smf.w + 1) + x];
    let (faces, slope): (Vec<[f32; 2]>, Vec<f32>) = (0..smf.w * smf.h)
        .map(|i| {
            let (x, y) = (i % smf.w, i / smf.w);
            let (a, b, c, d) = (at(x, y), at(x + 1, y), at(x, y + 1), at(x + 1, y + 1));
            let (gx, gy) = ((b + d - a - c) / 16.0, (c + d - a - b) / 16.0);
            let up = 1.0 / (1.0 + gx * gx + gy * gy).sqrt();
            ([-gx * up, -gy * up], 1.0 - up)
        })
        .unzip();
    let look = Look::new(&files, &info, &smf, &faces, &slope, o.grain)?;
    let (types, table) = types(&info, &smf, cells, &rise, &look)?;
    let solid: Vec<bool> = types.iter().map(|&t| table[t as usize].solid).collect();

    // Where a heavy unit can go on foot.
    let stops: Vec<bool> = (0..w * h)
        .map(|i| solid[i] || rise[i] > HEAVY || depth[i] > WADE)
        .collect();
    let land = lands(&widen(&stops, cells), cells);
    let starts = starts(&info, scale, &land, cells);
    let land_at = |p: &[f32; 2]| land[(p[1] as f64 / CELL) as usize * w + (p[0] as f64 / CELL) as usize];
    let share = |n: usize| 100.0 * n as f64 / (w * h) as f64;
    println!(
        "{title}: {w} by {h} cells ({:.1} by {:.1} km), ground {:.0} to {:.0} m, {}; solid {:.1}%, open to heavy units {:.0}%",
        w as f64 * CELL / 1000.0,
        h as f64 * CELL / 1000.0,
        heights.iter().copied().fold(f32::MAX, f32::min),
        heights.iter().copied().fold(f32::MIN, f32::max),
        match water {
            Some(w) => format!(
                "water at {:.1} m over {:.0}%",
                w as f64 / 10.0,
                share(depth.iter().filter(|&&d| d > 0).count())
            ),
            None => "dry".into(),
        },
        share(solid.iter().filter(|&&s| s).count()),
        share(land.iter().filter(|&&l| l > 0).count()),
    );
    match &starts[..] {
        [a, b, ..] => println!(
            "{} starts; on foot, the bases are {}",
            starts.len(),
            if land_at(a) == land_at(b) {
                "connected"
            } else {
                "NOT connected"
            }
        ),
        _ => println!("{} starts: Skirmish needs two", starts.len()),
    }

    let by = info.text("author").map_or(String::new(), |a| format!(", by {a}"));
    let map = GameMap {
        info: MapInfo {
            version: ae_map::VERSION,
            cells: cells.map(|n| n as i32),
            seed: 1,
            water_level: water,
            heights: range,
            types: table,
            materials: look.materials.iter().map(|m| m.name.clone()).collect(),
            starts,
            description: format!("{}{by} (from {title})", info.text("description").unwrap_or(&title)),
            tileset: Some(name.clone()),
            water: None,
        },
        corners,
        types,
    };
    let (stands, depends) = props(&files, &smf, (scale, o), |x, z| {
        depth[(z / CELL) as usize * w + (x / CELL) as usize] <= 0
    })?;
    let mut package = map.files()?;
    let manifest = ae_vfs::Manifest {
        name: name.clone(),
        version: "1".into(),
        kind: "map".into(),
        depends,
        client_module: None,
        menu_module: None,
        engine: None,
    };
    package.insert(
        ae_vfs::MANIFEST.into(),
        format!("{}\n", serde_json::to_string_pretty(&manifest)?).into_bytes(),
    );
    package.extend(stands);
    package.insert("ui/preview.png".into(), preview(&smf)?);
    // (What an earlier import wrote and this one does not.)
    let mut before: Vec<String> = [PROPS_JSON, DECOR_JSON, own::KINDS_JSON].map(String::from).into();
    if o.out.exists() {
        let mut vfs = ae_vfs::Vfs::new();
        vfs.mount(&o.out)?;
        before.extend(vfs.list("models/props", "aemodel")?);
    }
    for old in before {
        if o.out.join(&old).is_file() && !package.contains_key(&old) {
            std::fs::remove_file(o.out.join(old))?;
        }
    }
    for (path, bytes) in &package {
        let path = o.out.join(path);
        std::fs::create_dir_all(path.parent().unwrap())?;
        std::fs::write(&path, bytes).with_context(|| format!("{}", path.display()))?;
    }
    look.bake(&name, o.texels, &o.out.join("tilesets").join(&name))?;
    let tint = tint::encode(look.tint(&smf, &faces), smf.w * 8, &|i| smf.bits(i))?;
    std::fs::write(o.out.join(ae_map::TINT_KTX2), tint)?;
    if let Some(sheet) = &o.sheet {
        write_sheet(sheet, &smf, &look, &slope)?;
    }

    // What the engine will say to it.
    let whole = ae_vfs::with_dependencies(
        &[] as &[PathBuf],
        &ae_sim::build::engine_packages(),
        ae_vfs::Package::open(&o.out)?,
    )?;
    let mut vfs = ae_vfs::Vfs::new();
    vfs.mount_packages(&whole);
    let back = GameMap::load(&vfs)?;
    for kind in Props::load(&vfs, PROPS_JSON, back.extent())?
        .iter()
        .flat_map(|p| &p.kinds)
    {
        ensure!(
            KINDS.contains(&&kind[..]) || vfs.exists(&own::model_path(kind)),
            "no model for the prop {kind}"
        );
    }
    ensure!(back == map, "the package does not read back as it was written");
    println!("{}: map {name}", o.out.display());
    Ok(())
}

/// The cells across and down of a map `from` cells large made `scale` times as
/// large, and its scale then: the nearest that makes both sides whole sectors.
/// (Recoil's sides are multiples of 128 cells.)
fn scaled(from: [usize; 2], scale: f64) -> ([usize; 2], f64) {
    let (mut shared, mut rest) = (from[0], from[1]);
    while rest > 0 {
        (shared, rest) = (rest, shared % rest);
    }
    let to = ((shared as f64 * scale / SECTOR as f64).round() as usize).max(1) * SECTOR;
    (from.map(|n| n / shared * to), to as f64 / shared as f64)
}

/// The heights in metres of the corners of `cells`, from those of a map `from`
/// cells large, and the water's level in decimetres.
fn ground(corners: &[f32], from: [usize; 2], cells: [usize; 2], wet: bool) -> (Vec<f32>, Option<i16>) {
    let scale = cells[0] as f64 / from[0] as f64;
    let heights: Vec<f64> = (resized(corners, from, cells).into_iter())
        .map(|h| {
            let (h, ford) = (h as f64 * scale, FORD * scale);
            match () {
                _ if !wet || h >= 0.0 => h,
                _ if h >= -ford => h * WADED / ford,
                _ => h + ford - WADED,
            }
        })
        .collect();
    let low = heights.iter().copied().fold(f64::MAX, f64::min);
    // Whole decimetres, so that the shore is where it was.
    let lift = ((BED - low) * 10.0).floor() / 10.0;
    let heights = heights.iter().map(|h| (h + lift) as f32).collect();
    (heights, wet.then_some((lift * 10.0).round() as i16))
}

/// The corners of `from` cells read at those of `to` cells.
fn resized(corners: &[f32], from: [usize; 2], to: [usize; 2]) -> Vec<f32> {
    if from == to {
        return corners.to_vec();
    }
    let place = |i: usize, k: usize| {
        let at = i as f64 * from[k] as f64 / to[k] as f64;
        let cell = (at as usize).min(from[k] - 1);
        (cell, (at - cell as f64) as f32)
    };
    let mut out = Vec::with_capacity((to[0] + 1) * (to[1] + 1));
    for y in 0..=to[1] {
        let (cy, fy) = place(y, 1);
        for x in 0..=to[0] {
            let (cx, fx) = place(x, 0);
            let row = |y: usize| {
                let i = y * (from[0] + 1) + cx;
                corners[i] * (1.0 - fx) + corners[i + 1] * fx
            };
            out.push(row(cy) * (1.0 - fy) + row(cy + 1) * fy);
        }
    }
    out
}

/// A terrain type per cell and the table of them: the map's types, each in
/// the materials it shows.
fn types(
    info: &Table,
    smf: &Smf,
    [w, h]: [usize; 2],
    rise: &[i32],
    look: &Look,
) -> Result<(Vec<u8>, Vec<TerrainType>)> {
    let hard = info.number("maphardness").unwrap_or(100.0);
    // (cost, closed, hardness) of each of the map's types
    let own: Vec<(u8, bool, u8)> = (0..256)
        .map(|k| {
            let of = |key: &str| info.number(&format!("terraintypes.{k}.{key}")).unwrap_or(1.0);
            let speed = of("movespeeds.tank").min(of("movespeeds.kbot"));
            let cost = (10.0 / speed.max(0.01)).round().clamp(1.0, 255.0) as u8;
            let hardness = (hard / 100.0 * of("hardness")).round().clamp(1.0, 255.0) as u8;
            (cost, speed <= 0.0, hardness)
        })
        .collect();
    let keys: Vec<(u8, u8, bool, u8)> = (0..w * h)
        .map(|i| {
            let (x, y) = (i % w * smf.w / w, i / w * smf.h / h);
            let (cost, closed, hardness) = own[smf.types[y / 2 * (smf.w / 2) + x / 2] as usize];
            (look.cells[y * smf.w + x], cost, closed || rise[i] > STEEP, hardness)
        })
        .collect();
    let mut kinds: BTreeMap<(u8, u8, bool, u8), u8> = keys.iter().map(|k| (*k, 0)).collect();
    ensure!(kinds.len() <= 256, "{} kinds of cells (at most 256)", kinds.len());
    for (i, v) in kinds.values_mut().enumerate() {
        *v = i as u8;
    }
    let table = (kinds.keys())
        .map(|&(material, cost, solid, hardness)| {
            let material = look.materials[material as usize].name.clone();
            TerrainType {
                name: format!("{material}{}", if solid { " cliff" } else { "" }),
                cost,
                solid,
                hardness,
                material,
            }
        })
        .collect();
    Ok((keys.iter().map(|k| kinds[k]).collect(), table))
}

/// The cells with one of `stops` within [`CLEAR`] of them.
fn widen(stops: &[bool], [w, h]: [usize; 2]) -> Vec<bool> {
    let pass = |a: &[bool], n: usize, step: usize, place: &dyn Fn(usize) -> usize| -> Vec<bool> {
        (0..a.len())
            .map(|i| {
                let at = place(i);
                (at.saturating_sub(CLEAR)..=(at + CLEAR).min(n - 1)).any(|to| a[i + to * step - at * step])
            })
            .collect()
    };
    let across = pass(stops, w, 1, &|i| i % w);
    pass(&across, h, w, &|i| i / w)
}

/// The lands one can walk over, as a number per cell: 0 where it is stopped,
/// 1 on the largest.
fn lands(stops: &[bool], [w, h]: [usize; 2]) -> Vec<u32> {
    let mut land = vec![0u32; stops.len()];
    let mut sizes = vec![0usize];
    let mut todo = Vec::new();
    for s in 0..stops.len() {
        if stops[s] || land[s] != 0 {
            continue;
        }
        let me = sizes.len() as u32;
        sizes.push(0);
        land[s] = me;
        todo.push(s);
        while let Some(c) = todo.pop() {
            sizes[me as usize] += 1;
            let (x, y) = (c % w, c / w);
            let mut go = |inside: bool, to: usize| {
                if inside && !stops[to] && land[to] == 0 {
                    land[to] = me;
                    todo.push(to);
                }
            };
            go(x > 0, c.wrapping_sub(1));
            go(x + 1 < w, c + 1);
            go(y > 0, c.wrapping_sub(w));
            go(y + 1 < h, c + w);
        }
    }
    let largest = (1..sizes.len())
        .max_by_key(|&i| (sizes[i], std::cmp::Reverse(i)))
        .unwrap_or(0) as u32;
    for l in &mut land {
        *l = match *l {
            l if l == largest && l > 0 => 1,
            1 => largest,
            l => l,
        };
    }
    land
}

/// The start points, each on open ground, the bases first: the farthest pair
/// one can walk between, on the land with most starts (none: the farthest).
fn starts(info: &Table, scale: f64, land: &[u32], [w, h]: [usize; 2]) -> Vec<[f32; 2]> {
    let mut out: Vec<[f64; 2]> = Vec::new();
    for (_, team) in info.table("teams").map(Table::numbered).unwrap_or_default() {
        let Value::Table(team) = team else { continue };
        let (Some(x), Some(z)) = (team.number("startpos.x"), team.number("startpos.z")) else {
            continue;
        };
        let mut p = [x * scale, z * scale];
        if !(p.iter().zip([w, h])).all(|(v, n)| (0.0..n as f64 * CELL).contains(v)) {
            println!("start {x:.0}, {z:.0} is off the map: left out");
            continue;
        }
        let [cx, cz] = p.map(|v| (v / CELL) as usize);
        if land[cz * w + cx] == 0 {
            let far = |i: &usize| (i % w).abs_diff(cx).pow(2) + (i / w).abs_diff(cz).pow(2);
            if let Some(i) = (0..land.len()).filter(|&i| land[i] == 1).min_by_key(far) {
                let to = [i % w, i / w].map(|c| (c as f64 + 0.5) * CELL);
                println!(
                    "start {:.0}, {:.0} is not on open ground: moved {:.0} m",
                    p[0],
                    p[1],
                    (to[0] - p[0]).hypot(to[1] - p[1])
                );
                p = to;
            }
        }
        if !out.contains(&p) {
            out.push(p);
        }
    }
    let of: Vec<u32> = (out.iter())
        .map(|p| land[(p[1] / CELL) as usize * w + (p[0] / CELL) as usize])
        .collect();
    let mut pair = (0, 1);
    let mut best = (0, 0.0);
    for a in 0..out.len() {
        for b in a + 1..out.len() {
            let together = match of[a] == of[b] && of[a] != 0 {
                true => of.iter().filter(|&&l| l == of[a]).count(),
                false => 0,
            };
            let far = (out[a][0] - out[b][0]).hypot(out[a][1] - out[b][1]);
            if (together, far) > best {
                (pair, best) = ((a, b), (together, far));
            }
        }
    }
    if out.len() > 1 {
        let (b, a) = (out.remove(pair.1), out.remove(pair.0));
        out.splice(0..0, [a, b]);
    }
    out.iter()
        .map(|p| p.map(|v| (v * 10.0).round() as f32 / 10.0))
        .collect()
}

/// Every feature of the map: the `.smf`'s, the feature placer's and
/// SpringBoard's.
fn features(files: &Files, smf: &Smf) -> Vec<Feature> {
    let mut out = smf.features.clone();
    for (_, text) in files.ending("featureplacer/set.lua") {
        let placed = lua::read(text, "setcfg").unwrap_or_default();
        for f in placed.table("objectlist").into_iter().flat_map(Table::list) {
            let Value::Table(f) = f else { continue };
            let heading = match f.get("rot") {
                Some(Value::Number(n)) => *n,
                Some(Value::Text(s)) => match &s.to_lowercase()[..] {
                    "east" => 16384.0,
                    "north" => 32768.0,
                    "west" => 49152.0,
                    s => s.trim().parse().unwrap_or(0.0),
                },
                _ => 0.0,
            };
            if let (Some(name), Some(x), Some(z)) = (f.text("name"), f.number("x"), f.number("z")) {
                out.push(Feature {
                    name: name.to_lowercase(),
                    x,
                    z,
                    heading,
                });
            }
        }
    }
    for (_, text) in files.ending("mapconfig/model.lua") {
        let model = lua::read(text, "model").unwrap_or_default();
        for (_, f) in model.table("features11n").map(Table::numbered).unwrap_or_default() {
            let Value::Table(f) = f else { continue };
            if let (Some(name), Some(x), Some(z)) = (f.text("defname"), f.number("pos.x"), f.number("pos.z")) {
                out.push(Feature {
                    name: name.to_lowercase(),
                    x,
                    z,
                    heading: f.number("rot.y").unwrap_or(0.0) / std::f64::consts::TAU * 65536.0,
                });
            }
        }
    }
    out
}

/// Skirmish's props that stand for a map's features: rocks, then bare trees.
const KINDS: [&str; 5] = ["boulder_a", "boulder_b", "boulder_c", "dead_tree_a", "dead_tree_b"];
/// What a feature is, by its name.
#[derive(Clone, Copy, PartialEq)]
enum Sort {
    Rock,
    Bare,
    Tree,
}
const TREES: [&str; 14] = [
    "tree",
    "pine",
    "fir_",
    "oak",
    "birch",
    "palm",
    "cycas",
    "senegal",
    "spruce",
    "maple",
    "willow",
    "cedar",
    "jacaranda",
    "baobab",
];
const DEAD: [&str; 4] = ["dead", "burn", "bare", "stump"];
const ROCKS: [&str; 3] = ["rock", "boulder", "stone"];
const OTHERS: [&str; 5] = ["geo", "vent", "metal", "crystal", "wreck"];

fn sort(name: &str) -> Option<Sort> {
    let has = |words: &[&str]| words.iter().any(|w| name.contains(w));
    match () {
        _ if has(&OTHERS) => None,
        _ if has(&TREES) => Some(if has(&DEAD) { Sort::Bare } else { Sort::Tree }),
        _ if has(&ROCKS) => Some(Sort::Rock),
        _ => None,
    }
}

/// Files by their paths in the package.
type Written = BTreeMap<String, Vec<u8>>;

/// `props.json`, a line a prop, and the files of the map's own kinds; empty:
/// there are none. And the packages that they need.
fn props(
    files: &Files,
    smf: &Smf,
    (scale, o): (f64, &Options),
    dry: impl Fn(f64, f64) -> bool,
) -> Result<(Written, Vec<String>)> {
    // Each model's radius and height, from its header.
    let sizes: BTreeMap<&str, (f64, f64)> = (files.ending(".s3o"))
        .filter(|(_, b)| b.len() >= 24 && b.starts_with(b"Spring unit\0"))
        .map(|(path, b)| {
            let float = |i: usize| f32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]) as f64;
            let file = path.rsplit('/').next().unwrap_or(path);
            (file.trim_end_matches(".s3o"), (float(16), float(20)))
        })
        .collect();
    let all = features(files, smf);
    // The models the map's features have, those with most first.
    let tree = |name: &str| matches!(sort(name), Some(Sort::Bare | Sort::Tree));
    let mut count: BTreeMap<&str, usize> = BTreeMap::new();
    for f in &all {
        *count.entry(&f.name).or_default() += 1;
    }
    let mut sources: BTreeMap<String, (usize, own::Source)> = BTreeMap::new();
    // By a feature's name its model's, and for a tree without one which of the firs it is.
    let (mut named, mut crystals): (BTreeMap<&str, String>, usize) = Default::default();
    let mut firs: BTreeMap<&str, (&str, f32)> = BTreeMap::new();
    for (&name, n) in &count {
        let mut source = match is_name(name) {
            true => own::source(files, name, tree(name))?,
            false => None,
        };
        if source.is_none() && sort(name) == Some(Sort::Tree) {
            let number = name.trim_start_matches(|c: char| !c.is_ascii_digit());
            firs.insert(name, FIRS[number.parse::<usize>().unwrap_or(0) % FIRS.len()]);
        }
        if source.is_none() && name.contains("crystal") {
            source = Some(own::crystal(name));
            crystals += n;
        }
        if let Some(source) = source {
            named.insert(name, source.name.clone());
            sources.entry(source.name.clone()).or_insert((0, source)).0 += n;
        }
    }
    let mut sources: Vec<(usize, own::Source)> = sources.into_values().collect();
    sources.sort_by(|a, b| (b.0, &a.1.name).cmp(&(a.0, &b.1.name)));
    let found = sources.len();
    let (sources, drawn_as) = {
        let most = own::MOST_KINDS - firs.values().map(|f| f.0).collect::<BTreeSet<_>>().len();
        own::fold(sources.into_iter().map(|s| s.1).collect(), most)
    };
    let drawn = own::Sizes {
        props: o.props,
        plants: o.trees,
    };
    let own = own::convert(files, &sources, drawn)?;
    let standard = standard(firs.values().map(|f| f.0).collect(), drawn)?;
    if let Some(dir) = &o.gltf {
        std::fs::create_dir_all(dir)?;
        for (s, k) in sources.iter().zip(&own) {
            std::fs::write(dir.join(format!("{}.glb", s.name)), &k.gltf)?;
        }
    }
    let (mut own_rows, mut fir_rows) = (0, 0);
    // A kind ([`KINDS`], then the map's own, then the firs) and the rest of its row.
    let mut rows: Vec<(usize, String)> = Vec::new();
    let mut left: BTreeMap<String, u32> = BTreeMap::new();
    for (i, f) in all.iter().enumerate() {
        // (Recoil puts what its maker moved past the edge on it.)
        let side = |n: usize| n as f64 * CELL * scale;
        let [x, z] = [(f.x, smf.w), (f.z, smf.h)].map(|(v, n)| (v * scale).clamp(1.0, side(n) - 1.0));
        let on = |v: f64, n: usize| (0.0..=side(n)).contains(&(v * scale));
        let turn = (f.heading / 65536.0 * 360.0).rem_euclid(360.0);
        // Of a model that comes with the map or the engine: its kind, radius and lean.
        let modelled = match (named.get(&f.name[..]), firs.get(&f.name[..])) {
            (Some(name), _) => {
                let (of, larger) = drawn_as[name];
                Some((KINDS.len() + of, own[of].radius * larger, own[of].lean))
            }
            (_, Some(&(name, larger))) => {
                let of = standard.iter().position(|s| s.name == name).expect("one of those");
                Some((KINDS.len() + own.len() + of, standard[of].radius * larger, 0.0))
            }
            _ => None,
        };
        let sort = sort(&f.name);
        let why = match sort {
            None if modelled.is_none() => f
                .name
                .trim_end_matches(|c: char| c.is_ascii_digit() || c == '_')
                .to_string(),
            _ if !on(f.x, smf.w) || !on(f.z, smf.h) => "off the map".into(),
            Some(Sort::Bare | Sort::Tree) if !dry(x, z) => "tree in the water".into(),
            _ if let Some((kind, radius, lean)) = modelled => {
                let row = format!("{x:.1},{z:.1},{turn:.0},{radius:.2},0,{lean}]");
                rows.push((kind, row));
                *(if kind < KINDS.len() + own.len() {
                    &mut own_rows
                } else {
                    &mut fir_rows
                }) += 1;
                continue;
            }
            _ => {
                let (r, h) = sizes.get(&f.name[..]).copied().unwrap_or((20.0, 100.0));
                // As large as the Mesas' trees and rocks: a Recoil tree is ten times a tree here.
                let (first, n, radius, lean) = match sort {
                    Some(Sort::Rock) => (0, 3, (r * 0.25).clamp(1.5, 9.0), 0.3),
                    _ => (3, 2, (if h > 0.0 { h } else { 2.0 * r } / 14.0).clamp(3.5, 9.5), 0.0),
                };
                let sink = 0.04 * radius;
                let row = format!("{x:.1},{z:.1},{turn:.0},{radius:.2},{sink:.2},{lean}]");
                rows.push((first + i % n, row));
                continue;
            }
        };
        *left.entry(why).or_default() += 1;
    }
    let mut left: Vec<(u32, String)> = left.into_iter().map(|(k, n)| (n, k)).collect();
    left.sort_by(|a, b| b.cmp(a));
    let left: Vec<String> = left.iter().take(8).map(|(n, k)| format!("{n} {k}")).collect();
    println!(
        "{} bare trees and rocks of the game's, {own_rows} props of the map's own ({} kinds{}){}{}{}",
        rows.len() - own_rows - fir_rows,
        own.len(),
        if found > own.len() {
            format!(" for its {found}")
        } else {
            String::new()
        },
        if crystals > 0 {
            format!("; {crystals} of them crystals of this tool's")
        } else {
            String::new()
        },
        if fir_rows > 0 {
            format!("; {fir_rows} of the engine's firs")
        } else {
            String::new()
        },
        if left.is_empty() {
            String::new()
        } else {
            format!("; left out: {}", left.join(", "))
        }
    );
    let mut out = BTreeMap::new();
    if rows.is_empty() {
        return Ok((out, Vec::new()));
    }
    // Of the game's and the engine's only those that stand here: each is a class to draw.
    let mine = KINDS.len()..KINDS.len() + sources.len();
    let names: Vec<&str> = (KINDS.into_iter())
        .chain(sources.iter().map(|s| &s.name[..]))
        .chain(standard.iter().map(|s| s.name))
        .collect();
    let used: Vec<usize> = (0..names.len())
        .filter(|k| mine.contains(k) || rows.iter().any(|r| r.0 == *k))
        .collect();
    let kinds: Vec<&str> = used.iter().map(|k| names[*k]).collect();
    let rows: Vec<String> = (rows.iter())
        .map(|(k, row)| format!("[{},{row}", used.binary_search(k).unwrap()))
        .collect();
    let text = format!(
        "{{\n\"version\": 1,\n\"kinds\": {},\n\"props\": [\n{}\n]\n}}\n",
        serde_json::to_string(&kinds).unwrap(),
        rows.join(",\n")
    );
    out.insert(PROPS_JSON.into(), text.into_bytes());
    let standard: Vec<own::Standard> = (standard.into_iter()).filter(|s| kinds.contains(&s.name)).collect();
    let depends = (!standard.is_empty()).then(|| STANDARD.into()).into_iter().collect();
    if !own.is_empty() || !standard.is_empty() {
        out.extend(own::files(
            sources.iter().map(|s| s.name.clone()).zip(own).collect(),
            &standard,
        ));
    }
    Ok((out, depends))
}

/// Those of [`FIRS`] named `names`, from the engine's package.
fn standard(names: BTreeSet<&'static str>, drawn: own::Sizes) -> Result<Vec<own::Standard>> {
    if names.is_empty() {
        return Ok(Vec::new());
    }
    let engine = ae_sim::build::engine_packages();
    let found = ae_vfs::resolve_specs(&[] as &[PathBuf], &engine, &[STANDARD.into()])
        .context("the engine's standard trees (run from the checkout, or beside `packages`)")?;
    let mut vfs = ae_vfs::Vfs::new();
    vfs.mount_packages(&found);
    (names.into_iter())
        .map(|name| own::Standard::of(&vfs, name, drawn))
        .collect()
}

/// Whether a feature's name may be a file's.
fn is_name(name: &str) -> bool {
    !name.is_empty() && (name.chars()).all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || "_-".contains(c))
}

fn png(image: &image::RgbImage) -> Result<Vec<u8>> {
    let mut out = std::io::Cursor::new(Vec::new());
    image.write_to(&mut out, image::ImageFormat::Png)?;
    Ok(out.into_inner())
}

/// The map's picture for the menu: its minimap, black beside the map.
fn preview(smf: &Smf) -> Result<Vec<u8>> {
    const SIDE: usize = 384;
    let side = smf.w.max(smf.h);
    let (w, h) = (smf.w * SIDE / side, smf.h * SIDE / side);
    let map = image::RgbImage::from_raw(1024, 1024, smf.minimap.as_flattened().to_vec()).context("the minimap")?;
    let filter = image::imageops::FilterType::Lanczos3;
    let map = image::imageops::resize(&map, w as u32, h as u32, filter);
    let mut out = image::RgbImage::new(SIDE as u32, SIDE as u32);
    image::imageops::replace(&mut out, &map, ((SIDE - w) / 2) as i64, ((SIDE - h) / 2) as i64);
    png(&out)
}

/// The map's texture, and beside it the colours its cells have here.
fn write_sheet(path: &Path, smf: &Smf, look: &Look, slope: &[f32]) -> Result<()> {
    let image = image::RgbImage::from_fn(2 * smf.w as u32, smf.h as u32, |x, y| {
        let i = y as usize * smf.w + x as usize % smf.w;
        image::Rgb(if (x as usize) < smf.w {
            smf.colour[i]
        } else {
            look.colour(i, slope[i])
        })
    });
    std::fs::write(path, png(&image)?).with_context(|| format!("{}", path.display()))
}

#[cfg(test)]
mod tests;
