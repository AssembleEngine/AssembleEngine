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
//! - **Trees and rocks** are Skirmish's props where the map's features stand.
//!   Other features are counted and left out.
//! - **Start points:** the bases come first: the two farthest apart of the
//!   land with most starts, or of all when no land has two. One that is not on
//!   open ground is moved there, and said.
//!
//! A map that is not square lies in the middle of one that is ([`frame`]),
//! whose sides are closed.
//!
//! The map's Lua is read and never run ([`lua`]). A converted map holds its
//! authors' work: its licence is theirs.

mod frame;
mod look;
mod lua;
mod picture;
mod smf;
mod tint;
mod weave;

use ae_ground::version::{CM_PER_DM, centimetres};
use ae_map::props::{DECOR_JSON, PROPS_JSON, Props};
use ae_map::{GameMap, MapInfo, TerrainType};
use anyhow::{Context, Result, bail, ensure};
use frame::Frame;
use look::Look;
use lua::{Table, Value};
use smf::{Feature, Files, Smf};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const USAGE: &str =
    "usage: ae-tool map-import MAP.sd7|DIR OUT_DIR [--name NAME] [--scale S] [--grain G] [--sheet FILE.png]";

const CELL: f64 = 8.0;
/// A map's side is a multiple of this many cells (`NavConfig::sector_cells`).
const SECTOR: usize = 64;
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
}

pub fn run(args: &[String]) -> Result<()> {
    let (mut paths, mut name, mut scale, mut sheet) = (Vec::new(), None, 1.0, None);
    let mut grain = 1.0;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = || it.next().with_context(|| format!("{a} needs a value\n{USAGE}"));
        match a.as_str() {
            "--name" => name = Some(value()?.clone()),
            "--scale" => scale = value()?.parse().context("--scale")?,
            "--grain" => grain = value()?.parse().context("--grain")?,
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
    let frame = Frame::new(smf.w, smf.h);
    if smf.w != smf.h {
        println!(
            "{title} is {} by {} cells: in the middle of {} by {}, and closed beside it",
            smf.w, smf.h, frame.side, frame.side
        );
    }

    let cells = ((frame.side as f64 * o.scale / SECTOR as f64).round() as usize).max(1) * SECTOR;
    let scale = cells as f64 / frame.side as f64;
    let side = cells as f64 * CELL;
    let wet = smf.heights.iter().any(|&h| h < 0.0) && !info.flag("voidwater");
    let (heights, water) = ground(&frame.corners(&smf.heights), cells, wet);
    let (range, corners) = GameMap::pack(&heights).with_context(|| title.clone())?;
    // Each cell's rise over its corners and its deepest corner under water, centimetres.
    let (rise, depth): (Vec<i32>, Vec<i32>) = (0..cells * cells)
        .map(|i| {
            let i = i / cells * (cells + 1) + i % cells;
            let q = [i, i + 1, i + cells + 1, i + cells + 2].map(|i| centimetres(heights[i]));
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
    let (types, table) = types(&info, &smf, &frame, cells, &rise, &look)?;
    let solid: Vec<bool> = types.iter().map(|&t| table[t as usize].solid).collect();

    // Where a heavy unit can go on foot.
    let stops: Vec<bool> = (0..cells * cells)
        .map(|i| solid[i] || rise[i] > HEAVY || depth[i] > WADE)
        .collect();
    let land = lands(&widen(&stops, cells), cells);
    let starts = starts(&info, frame.origin(), scale, side, &land, cells);
    let land_at = |p: &[f32; 2]| land[(p[1] as f64 / CELL) as usize * cells + (p[0] as f64 / CELL) as usize];
    let share = |n: usize| 100.0 * n as f64 / (cells * cells) as f64;
    println!(
        "{title}: {cells} cells ({:.1} km), ground {:.0} to {:.0} m, {}; solid {:.1}%, open to heavy units {:.0}%",
        side / 1000.0,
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
            cells: cells as i32,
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
    if let Some(props) = props(&files, &smf, &frame, scale, |x, z| {
        depth[(z / CELL) as usize * cells + (x / CELL) as usize] <= 0
    }) {
        package.insert(PROPS_JSON.into(), props.into_bytes());
    }
    package.insert("ui/preview.png".into(), preview(&smf, &frame)?);
    // (What an earlier import wrote and this one does not.)
    for old in [PROPS_JSON, DECOR_JSON] {
        if o.out.join(old).is_file() && !package.contains_key(old) {
            std::fs::remove_file(o.out.join(old))?;
        }
    }
    for (path, bytes) in &package {
        let path = o.out.join(path);
        std::fs::create_dir_all(path.parent().unwrap())?;
        std::fs::write(&path, bytes).with_context(|| format!("{}", path.display()))?;
    }
    look.bake(&name, o.texels, &o.out.join("tilesets").join(&name))?;
    let tint = tint::encode(frame.colours(look.tint(&smf, &faces)), frame.side * 8, &|i| {
        smf.bits(frame.block(i)?)
    })?;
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

/// The corners' heights in metres and the water's level in decimetres.
fn ground(corners: &[f32], cells: usize, wet: bool) -> (Vec<f32>, Option<i16>) {
    let from = corners.len().isqrt() - 1;
    let scale = cells as f64 / from as f64;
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

/// Corners `from` cells a side read at `to` cells a side.
fn resized(corners: &[f32], from: usize, to: usize) -> Vec<f32> {
    if from == to {
        return corners.to_vec();
    }
    let place = |i: usize| {
        let at = i as f64 * from as f64 / to as f64;
        let cell = (at as usize).min(from - 1);
        (cell, (at - cell as f64) as f32)
    };
    let mut out = Vec::with_capacity((to + 1) * (to + 1));
    for y in 0..=to {
        let (cy, fy) = place(y);
        for x in 0..=to {
            let (cx, fx) = place(x);
            let row = |y: usize| {
                let i = y * (from + 1) + cx;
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
    frame: &Frame,
    cells: usize,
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
    let keys: Vec<(u8, u8, bool, u8)> = (0..cells * cells)
        .map(|i| {
            let from = |v: usize| v * frame.side / cells;
            let (x, y, inside) = frame.cell(from(i % cells), from(i / cells));
            let (cost, closed, hardness) = own[smf.types[y / 2 * (smf.w / 2) + x / 2] as usize];
            (
                look.cells[y * smf.w + x],
                cost,
                closed || !inside || rise[i] > STEEP,
                hardness,
            )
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
fn widen(stops: &[bool], cells: usize) -> Vec<bool> {
    let pass = |a: &[bool], step: usize, place: &dyn Fn(usize) -> usize| -> Vec<bool> {
        (0..a.len())
            .map(|i| {
                let at = place(i);
                (at.saturating_sub(CLEAR)..=(at + CLEAR).min(cells - 1)).any(|to| a[i + to * step - at * step])
            })
            .collect()
    };
    let across = pass(stops, 1, &|i| i % cells);
    pass(&across, cells, &|i| i / cells)
}

/// The lands one can walk over, as a number per cell: 0 where it is stopped,
/// 1 on the largest.
fn lands(stops: &[bool], cells: usize) -> Vec<u32> {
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
            let (x, y) = (c % cells, c / cells);
            let mut go = |inside: bool, to: usize| {
                if inside && !stops[to] && land[to] == 0 {
                    land[to] = me;
                    todo.push(to);
                }
            };
            go(x > 0, c.wrapping_sub(1));
            go(x + 1 < cells, c + 1);
            go(y > 0, c.wrapping_sub(cells));
            go(y + 1 < cells, c + cells);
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
fn starts(info: &Table, origin: [f64; 2], scale: f64, side: f64, land: &[u32], cells: usize) -> Vec<[f32; 2]> {
    let mut out: Vec<[f64; 2]> = Vec::new();
    for (_, team) in info.table("teams").map(Table::numbered).unwrap_or_default() {
        let Value::Table(team) = team else { continue };
        let (Some(x), Some(z)) = (team.number("startpos.x"), team.number("startpos.z")) else {
            continue;
        };
        let mut p = [(x + origin[0]) * scale, (z + origin[1]) * scale];
        if !p.iter().all(|v| (0.0..side).contains(v)) {
            println!("start {x:.0}, {z:.0} is off the map: left out");
            continue;
        }
        let [cx, cz] = p.map(|v| (v / CELL) as usize);
        if land[cz * cells + cx] == 0 {
            let far = |i: &usize| (i % cells).abs_diff(cx).pow(2) + (i / cells).abs_diff(cz).pow(2);
            if let Some(i) = (0..land.len()).filter(|&i| land[i] == 1).min_by_key(far) {
                let to = [i % cells, i / cells].map(|c| (c as f64 + 0.5) * CELL);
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
        .map(|p| land[(p[1] / CELL) as usize * cells + (p[0] / CELL) as usize])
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

/// `props.json`, a line a prop; `None`: there are none.
fn props(files: &Files, smf: &Smf, frame: &Frame, scale: f64, dry: impl Fn(f64, f64) -> bool) -> Option<String> {
    // Each model's radius and height, from its header.
    let sizes: BTreeMap<&str, (f64, f64)> = (files.ending(".s3o"))
        .filter(|(_, b)| b.len() >= 24 && b.starts_with(b"Spring unit\0"))
        .map(|(path, b)| {
            let float = |i: usize| f32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]) as f64;
            let file = path.rsplit('/').next().unwrap_or(path);
            (file.trim_end_matches(".s3o"), (float(16), float(20)))
        })
        .collect();
    let mut rows = Vec::new();
    let mut left: BTreeMap<String, u32> = BTreeMap::new();
    for (i, f) in features(files, smf).iter().enumerate() {
        let origin = frame.origin();
        let (x, z) = ((f.x + origin[0]) * scale, (f.z + origin[1]) * scale);
        let on = |v: f64, n: usize| (1.0..n as f64 * CELL * scale - 1.0).contains(&(v * scale));
        let kind = kind(&f.name);
        let why = match kind {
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
                let turn = (-f.heading / 65536.0 * 360.0).rem_euclid(360.0);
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
        "{} trees and rocks{}",
        rows.len(),
        if left.is_empty() {
            String::new()
        } else {
            format!("; left out: {}", left.join(", "))
        }
    );
    (!rows.is_empty()).then(|| {
        let kinds = serde_json::to_string(&KINDS).unwrap();
        format!(
            "{{\n\"version\": 1,\n\"kinds\": {kinds},\n\"props\": [\n{}\n]\n}}\n",
            rows.join(",\n")
        )
    })
}

fn png(image: &image::RgbImage) -> Result<Vec<u8>> {
    let mut out = std::io::Cursor::new(Vec::new());
    image.write_to(&mut out, image::ImageFormat::Png)?;
    Ok(out.into_inner())
}

/// The map's picture for the menu: its minimap, black beside the map.
fn preview(smf: &Smf, frame: &Frame) -> Result<Vec<u8>> {
    const SIDE: usize = 384;
    let part = |n: usize| (n * SIDE / frame.side) as u32;
    let map = image::RgbImage::from_raw(1024, 1024, smf.minimap.as_flattened().to_vec()).context("the minimap")?;
    let filter = image::imageops::FilterType::Lanczos3;
    let map = image::imageops::resize(&map, part(smf.w), part(smf.h), filter);
    let mut out = image::RgbImage::new(SIDE as u32, SIDE as u32);
    image::imageops::replace(&mut out, &map, part(frame.left).into(), part(frame.top).into());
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
