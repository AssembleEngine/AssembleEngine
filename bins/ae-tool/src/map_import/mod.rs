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
//! - **What stands on it:** a feature whose model the map has, but for
//!   trees, is a prop of the map's own ([`own`]). Trees, and rocks whose
//!   model is another's, are Skirmish's. Other features are counted and left out.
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
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const USAGE: &str = "usage: ae-tool map-import MAP.sd7|DIR OUT_DIR [--name NAME] [--scale S] [--grain G] [--props S] [--gltf DIR] [--sheet FILE.png]";

const CELL: f64 = 8.0;
/// A map's side is a multiple of this many cells (`NavConfig::sector_cells`).
const SECTOR: usize = 64;
/// How large a rock is here against Recoil's, whose units are larger.
const PROPS: f32 = 0.25;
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
    /// Where to keep the glTF files that those models are converted from.
    pub gltf: Option<PathBuf>,
}

pub fn run(args: &[String]) -> Result<()> {
    let (mut paths, mut name, mut scale, mut sheet) = (Vec::new(), None, 1.0, None);
    let (mut grain, mut props, mut gltf) = (1.0, PROPS, None);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = || it.next().with_context(|| format!("{a} needs a value\n{USAGE}"));
        match a.as_str() {
            "--name" => name = Some(value()?.clone()),
            "--scale" => scale = value()?.parse().context("--scale")?,
            "--grain" => grain = value()?.parse().context("--grain")?,
            "--props" => props = value()?.parse().context("--props")?,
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
    ensure!((0.01..=4.0).contains(&o.props), "--props {} (0.01 to 4)", o.props);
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
    let mut package = map.files()?;
    let manifest = ae_vfs::Manifest {
        name: name.clone(),
        version: "1".into(),
        kind: "map".into(),
        depends: Vec::new(),
        client_module: None,
        menu_module: None,
        engine: None,
    };
    package.insert(
        ae_vfs::MANIFEST.into(),
        format!("{}\n", serde_json::to_string_pretty(&manifest)?).into_bytes(),
    );
    package.extend(props(&files, &smf, (scale, o), |x, z| {
        depth[(z / CELL) as usize * w + (x / CELL) as usize] <= 0
    })?);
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
    let mut vfs = ae_vfs::Vfs::new();
    vfs.mount(&o.out)?;
    let back = GameMap::load(&vfs)?;
    Props::load(&vfs, PROPS_JSON, back.extent())?;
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

/// Skirmish's props that stand for a map's features.
const KINDS: [&str; 7] = [
    "boulder_a",
    "boulder_b",
    "boulder_c",
    "dead_tree_a",
    "dead_tree_b",
    "tree_a",
    "tree_b",
];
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

/// The first of [`KINDS`] of what `name` is, and how many there are.
fn kind(name: &str) -> Option<(usize, usize)> {
    let has = |words: &[&str]| words.iter().any(|w| name.contains(w));
    match () {
        _ if has(&OTHERS) => None,
        _ if has(&TREES) => Some(if has(&DEAD) { (3, 2) } else { (5, 2) }),
        _ if has(&ROCKS) => Some((0, 3)),
        _ => None,
    }
}

/// `props.json`, a line a prop, and the files of the map's own kinds; empty:
/// there are none.
fn props(
    files: &Files,
    smf: &Smf,
    (scale, o): (f64, &Options),
    dry: impl Fn(f64, f64) -> bool,
) -> Result<BTreeMap<String, Vec<u8>>> {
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
    // The map's own kinds, those with most first.
    let mut count: BTreeMap<&str, usize> = BTreeMap::new();
    for f in &all {
        let tree = matches!(kind(&f.name), Some((first, _)) if first > 0);
        if !tree && is_name(&f.name) {
            *count.entry(&f.name).or_default() += 1;
        }
    }
    let mut most: Vec<(&str, usize)> = count.into_iter().collect();
    most.sort_by_key(|&(name, n)| (std::cmp::Reverse(n), name));
    let mut own: BTreeMap<String, own::Kind> = BTreeMap::new();
    for (name, _) in most {
        if own.len() < own::MOST_KINDS
            && let Some(k) = own::kind(files, name, o.props)?
        {
            if let Some(dir) = &o.gltf {
                std::fs::create_dir_all(dir)?;
                std::fs::write(dir.join(format!("{name}.glb")), &k.gltf)?;
            }
            own.insert(name.into(), k);
        }
    }
    let mut kinds: Vec<&str> = KINDS.to_vec();
    kinds.extend(own.keys().map(|name| &name[..]));
    let mut own_rows = 0;
    let mut rows = Vec::new();
    let mut left: BTreeMap<String, u32> = BTreeMap::new();
    for (i, f) in all.iter().enumerate() {
        let (x, z) = (f.x * scale, f.z * scale);
        let on = |v: f64, n: usize| (1.0..n as f64 * CELL * scale - 1.0).contains(&(v * scale));
        let turn = (f.heading / 65536.0 * 360.0).rem_euclid(360.0);
        if let Some(k) = own.get(&f.name)
            && on(f.x, smf.w)
            && on(f.z, smf.h)
        {
            let of = kinds.iter().position(|n| *n == f.name).unwrap();
            let (radius, lean) = (k.radius * o.props, k.lean);
            rows.push(format!("[{of},{x:.1},{z:.1},{turn:.0},{radius:.2},0,{lean}]"));
            own_rows += 1;
            continue;
        }
        let kind = kind(&f.name);
        let why = match kind {
            _ if own.contains_key(&f.name) => "off the map".into(),
            None => f
                .name
                .trim_end_matches(|c: char| c.is_ascii_digit() || c == '_')
                .to_string(),
            Some(_) if !on(f.x, smf.w) || !on(f.z, smf.h) => "off the map".into(),
            Some((first, _)) if first > 0 && !dry(x, z) => "tree in the water".into(),
            Some((first, n)) => {
                let (r, h) = sizes.get(&f.name[..]).copied().unwrap_or((20.0, 100.0));
                // As large as the Mesas' trees and rocks: a Recoil tree is ten times a tree here.
                let radius = match first {
                    0 => (r * 0.25).clamp(1.5, 9.0),
                    _ => (if h > 0.0 { h } else { 2.0 * r } / 14.0).clamp(3.5, 9.5),
                };
                let (sink, lean) = (0.04 * radius, if first == 0 { 0.3 } else { 0.0 });
                rows.push(format!(
                    "[{},{x:.1},{z:.1},{turn:.0},{radius:.2},{sink:.2},{lean}]",
                    first + i % n
                ));
                continue;
            }
        };
        *left.entry(why).or_default() += 1;
    }
    let mut left: Vec<(u32, String)> = left.into_iter().map(|(k, n)| (n, k)).collect();
    left.sort_by(|a, b| b.cmp(a));
    let left: Vec<String> = left.iter().take(8).map(|(n, k)| format!("{n} {k}")).collect();
    println!(
        "{} trees and rocks of the game's, {own_rows} props of the map's own ({} kinds){}",
        rows.len() - own_rows,
        own.len(),
        if left.is_empty() {
            String::new()
        } else {
            format!("; left out: {}", left.join(", "))
        }
    );
    let mut out = BTreeMap::new();
    if rows.is_empty() {
        return Ok(out);
    }
    let text = format!(
        "{{\n\"version\": 1,\n\"kinds\": {},\n\"props\": [\n{}\n]\n}}\n",
        serde_json::to_string(&kinds).unwrap(),
        rows.join(",\n")
    );
    out.insert(PROPS_JSON.into(), text.into_bytes());
    if !own.is_empty() {
        out.extend(own::files(own));
    }
    Ok(out)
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
