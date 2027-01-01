//! What stands on a map and comes with it: the models of its features
//! ([`s3o`](super::s3o)) as props of the map's own, each a kind in
//! `data/map_props.json`, which the game reads beside its own kinds, and a
//! model in `models/props/`. A model and its textures are made a binary glTF
//! first, which is converted as any other is (`ae-tool model convert`).
//!
//! Trees are not among them: their leaves are another matter.

use super::picture::{self, Picture};
use super::s3o::{self, Mesh};
use super::smf::Files;
use ae_model::Model;
use anyhow::{Context, Result};
use serde_json::{Value, json};
use std::collections::BTreeMap;

/// Where the game looks for a map's kinds (`games/skirmish/src/props.rs`).
pub const KINDS_JSON: &str = "data/map_props.json";
/// The most kinds of a map's own: with the units' and the game's they are
/// under the 64 that the client keeps a bit each for.
pub const MOST_KINDS: usize = 32;
/// How high a unit is, metres: what of a prop is in its way.
const UNIT: f32 = 3.0;

/// A kind of a map's own.
pub struct Kind {
    /// The glTF it is converted from.
    pub gltf: Vec<u8>,
    model: Model,
    /// The radius in metres its model is drawn at in Recoil.
    pub radius: f32,
    /// How far it leans to the ground's normal.
    pub lean: f64,
    like: Value,
}

pub fn model_path(name: &str) -> String {
    format!("models/props/{name}.aemodel")
}

/// What `key` is set to in the definition of the feature `name`, as it is
/// written there. Definitions are programs, which are not run: this is the first
/// `key = ...` of the file that has the name, or else of one that has it without its
/// number, as a loop over the numbers does.
fn defined<'a>(files: &'a Files, name: &str, key: &str) -> Option<&'a str> {
    let stem = name.trim_end_matches(|c: char| c.is_ascii_digit() || c == '_');
    let has = |what: &str| {
        (files.ending(".lua").filter(|(path, _)| path.starts_with("features/")))
            .filter_map(|(_, text)| std::str::from_utf8(text).ok())
            .filter(|text| text.to_lowercase().contains(what))
            .find_map(|text| text.lines().find_map(|line| set(line, key)))
    };
    has(name).or_else(|| has(stem))
}

/// What `line` sets `key` to: of `key = value,` or `some.key = value`.
fn set<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let line = line.split("--").next()?;
    let (left, value) = line.split_once('=')?;
    let left = left.trim().strip_suffix(key)?;
    let whole = !left.ends_with(|c: char| c.is_ascii_alphanumeric() || c == '_');
    whole.then(|| value.trim().trim_end_matches([',', ';']).trim_end())
}

/// The text a value is for the feature `name`, in lower case: texts, `name`
/// and a number it counts by, joined with `..`. `None`: it is something else.
fn joined(value: &str, name: &str) -> Option<String> {
    let number = &name[name.trim_end_matches(|c: char| c.is_ascii_digit()).len()..];
    let mut out = String::new();
    // (No text in question has two dots in it.)
    for part in value.split("..") {
        let part = part.trim();
        let quoted = ['"', '\''].iter().find_map(|&q| part.strip_prefix(q)?.strip_suffix(q));
        out += match quoted {
            Some(text) => text,
            None if part == "name" => name,
            None if part.len() == 1 && part.chars().all(|c| c.is_ascii_alphabetic()) => number,
            None => return None,
        };
    }
    Some(out.to_lowercase().replace('\\', "/"))
}

/// The kind of the feature `name`, whose model the map has; `None`: it has none. `scale`:
/// how large it is to be drawn against Recoil's.
pub fn kind(files: &Files, name: &str, scale: f32) -> Result<Option<Kind>> {
    let text = |key: &str| joined(defined(files, name, key)?, name);
    let named = text("object").and_then(|object| files.find(&format!("objects3d/{object}")));
    let file = format!("/{name}.s3o");
    let like_it = || files.ending(&file).find(|(path, _)| path.starts_with("objects3d/"));
    let Some((path, bytes)) = named.or_else(like_it) else {
        return Ok(None);
    };
    let convert = || {
        let mesh = s3o::read(bytes)?;
        let gltf = glb(&mesh, &Textures::of(files, &mesh, text("normaltex"))?)?;
        let converted = ae_gltf::convert(&gltf, None)?;
        for w in &converted.warnings {
            eprintln!("warning: {name}: {w}");
        }
        anyhow::Ok((gltf, converted.model))
    };
    let (gltf, model) = convert().with_context(|| path.to_string())?;
    let radius = model.footprint();
    // What units pass through is in nobody's way: the lightest fells it.
    let solid = defined(files, name, "blocking") != Some("false");
    let lean = match defined(files, name, "upright") {
        Some("true") => 0.0,
        _ => 1.0,
    };
    let like = measures(&model, radius * scale, solid);
    Ok(Some(Kind {
        gltf,
        model,
        radius,
        lean,
        like,
    }))
}

/// The files of `kinds`. A texture of several is in the first one's model.
pub fn files(kinds: BTreeMap<String, Kind>) -> Vec<(String, Vec<u8>)> {
    let mut out = Vec::new();
    let mut like = serde_json::Map::new();
    let mut before: Vec<(String, Model)> = Vec::new();
    for (name, kind) in kinds {
        let (path, whole) = (model_path(&name), kind.model);
        let mut model = whole.clone();
        for (file, of) in &before {
            model.borrow_textures(of, file);
        }
        out.push((path.clone(), model.to_bytes()));
        before.push((path, model));
        like.insert(name, kind.like);
    }
    let kinds = json!({"version": 1, "kinds": like});
    let text = serde_json::to_string_pretty(&kinds).unwrap();
    out.push((KINDS_JSON.into(), format!("{text}\n").into_bytes()));
    out
}

/// What the game is told of a kind, in the radii its model is drawn at, drawn
/// `radius` metres wide.
fn measures(model: &Model, radius: f32, solid: bool) -> Value {
    let to = 1.0 / model.footprint();
    // As it is drawn: a model's corners are kept before its root bone's turn.
    let rest = ae_model::pose::rest_palette(model);
    let drawn = |v| (ae_model::pose::skin(v, &rest) * to).to_array();
    let all: Vec<[f32; 3]> = model.vertices.iter().map(drawn).collect();
    let top = all.iter().fold(0.05f32, |m, v| m.max(v[1]));
    let round = |v: f32| (v as f64 * 1000.0).round() / 1000.0;
    if !solid {
        return json!({
            "health": 1.0, "radius": 0.1, "effect": "wood_crushed", "height": round(top),
        });
    }
    let low: Vec<[f32; 3]> = (all.iter().copied())
        .filter(|v| (0.0..UNIT / radius).contains(&v[1]))
        .collect();
    let foot = Flat::of(if low.len() < 3 { &all } else { &low });
    let whole = Flat::of(&all);
    json!({
        "health": 60.0,
        "radius": round(foot.half[1]),
        "half": round(foot.half[0] - foot.half[1]),
        "turn": foot.turn,
        "at": foot.middle.map(round),
        "effect": "rock_crushed",
        "height": round(top),
        // (A turn about +y takes +x toward -z.)
        "cover": {
            "at": [round(whole.middle[0]), round(0.5 * top), round(whole.middle[1])],
            "half": [round(0.95 * whole.half[0]), round(0.5 * top), round(0.95 * whole.half[1])],
            "turn": (180 - whole.turn) % 180,
        },
    })
}

/// The narrowest box around points as seen from above.
struct Flat {
    /// Of its long side, degrees from +x toward +z.
    turn: u32,
    middle: [f32; 2],
    /// Half its length and half its width.
    half: [f32; 2],
}

impl Flat {
    fn of(points: &[[f32; 3]]) -> Self {
        let at = |turn: u32| {
            let (sin, cos) = (turn as f32).to_radians().sin_cos();
            let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
            for p in points {
                let q = [p[0] * cos + p[2] * sin, p[2] * cos - p[0] * sin];
                for i in 0..2 {
                    (lo[i], hi[i]) = (lo[i].min(q[i]), hi[i].max(q[i]));
                }
            }
            let [a, b] = [0, 1].map(|i| 0.5 * (lo[i] + hi[i]));
            Self {
                turn,
                middle: [a * cos - b * sin, a * sin + b * cos],
                half: [0, 1].map(|i| (0.5 * (hi[i] - lo[i])).max(0.01)),
            }
        };
        (0..180)
            .map(at)
            .filter(|f| f.half[0] >= f.half[1])
            .min_by(|a, b| a.half[1].total_cmp(&b.half[1]))
            .expect("one of two at right angles is the longer way")
    }
}

/// A model's textures, as the engine's material has them.
struct Textures {
    colour: Picture,
    /// Roughness in green and metalness in blue.
    surface: Option<Picture>,
    glow: Option<Picture>,
    normal: Option<Picture>,
}

impl Textures {
    /// The first holds the colour, and in its alpha where a side's colour
    /// goes, which a prop has none of; the second how much of the colour
    /// glows, the metalness and the roughness. The normal map is the one the
    /// definition names, or the one beside them by its name.
    fn of(files: &Files, mesh: &Mesh, normal: Option<String>) -> Result<Self> {
        let find = |name: &str| {
            let (path, bytes) = files.find(&format!("unittextures/{name}"))?;
            Some(picture::read(bytes, path))
        };
        let [first, second] = &mesh.textures;
        let colour = find(first).with_context(|| format!("no texture `{first}`"))??;
        let second = match second.is_empty() {
            true => None,
            false => find(second).transpose()?,
        };
        let map = |p: &Picture, f: &dyn Fn([u8; 4]) -> [u8; 4]| Picture {
            texels: p.texels.iter().map(|t| f(*t)).collect(),
            ..p.clone()
        };
        // One nearly without roughness is of the older kind, which had none:
        // black in it is no reflection, not a mirror.
        let surface = (second.as_ref())
            .filter(|p| p.texels.iter().filter(|t| t[2] > 4).count() > p.texels.len() / 20)
            .map(|p| map(p, &|[_, metal, rough, _]| [0, rough, metal, 255]));
        let glow = (second.as_ref())
            .filter(|p| p.texels.iter().any(|t| t[0] > 4))
            .map(|p| Picture {
                texels: (0..colour.w * colour.h)
                    .map(|i| {
                        let (x, y) = (i % colour.w * p.w / colour.w, i / colour.w * p.h / colour.h);
                        glowing(colour.texels[i], p.texels[y * p.w + x][0])
                    })
                    .collect(),
                ..colour.clone()
            });
        let named =
            (normal.filter(|n| !n.is_empty())).and_then(|n| find(n.strip_prefix("unittextures/").unwrap_or(&n)));
        let beside = || {
            ["_tex1", "_1", ""].iter().find_map(|end| {
                let stem = first.rsplit_once('.').map_or(&first[..], |f| f.0).strip_suffix(end)?;
                ["_normal", "_normals", "_n"].iter().find_map(|n| {
                    let named = ["png", "tga", "dds"].map(|e| format!("{stem}{n}.{e}"));
                    named.iter().find_map(|name| find(name))
                })
            })
        };
        let normal = named.or_else(beside);
        Ok(Self {
            colour: map(&colour, &|[r, g, b, _]| [r, g, b, 255]),
            surface,
            glow,
            normal: normal.transpose()?,
        })
    }
}

#[test]
fn a_definition_names_its_model() {
    let of = |line: &str, name: &str| joined(set(line, "object")?, name);
    for (line, name, is) in [
        (
            "\tobject\t\t=\"RedPlanetRock3.S3O\",",
            "redplanetrock3",
            Some("redplanetrock3.s3o"),
        ),
        (
            "\tdef.object =  'rock' .. i .. \".s3o\"",
            "agorm_rock5",
            Some("rock5.s3o"),
        ),
        (
            "\tdef.object =  'pdrock/'..'pdrock' .. i .. \".s3o\"",
            "pdrock12",
            Some("pdrock/pdrock12.s3o"),
        ),
        (
            "\tall[name].object = \"fir/\" .. name .. \".s3o\"",
            "fir_2",
            Some("fir/fir_2.s3o"),
        ),
        ("\t--object = \"old.s3o\",", "fir_2", None),
        ("\tnoobject = \"old.s3o\",", "fir_2", None),
        ("\tobject = path(name),", "fir_2", None),
    ] {
        assert_eq!(of(line, name).as_deref(), is, "{line}");
    }
}

#[test]
fn a_box_lies_as_its_points_do() {
    // A line from the west-north-west to the east-south-east, 1 wide.
    let (sin, cos) = 30f32.to_radians().sin_cos();
    let points: Vec<[f32; 3]> = [(-3.0, -0.5), (-3.0, 0.5), (3.0, -0.5), (3.0, 0.5)]
        .map(|(a, b)| [1.0 + a * cos - b * sin, 0.0, 2.0 + a * sin + b * cos])
        .into();
    let f = Flat::of(&points);
    assert_eq!(f.turn, 30);
    for (a, b) in [
        (f.middle[0], 1.0),
        (f.middle[1], 2.0),
        (f.half[0], 3.0),
        (f.half[1], 0.5),
    ] {
        assert!((a - b).abs() < 1e-3, "{a}, not {b}");
    }
}

/// The share `of` 255 of a colour's light, both as sRGB values.
fn glowing([r, g, b, _]: [u8; 4], of: u8) -> [u8; 4] {
    // (A share of the light is that share's 2.4th root of the value, nearly.)
    let share = (of as f32 / 255.0).powf(1.0 / 2.4);
    let c = [r, g, b].map(|c| (c as f32 * share).round() as u8);
    [c[0], c[1], c[2], 255]
}

/// The mesh as a binary glTF, which the engine's converter reads.
fn glb(mesh: &Mesh, t: &Textures) -> Result<Vec<u8>> {
    let mut bin: Vec<u8> = Vec::new();
    let mut views = Vec::new();
    let mut add = |bytes: Vec<u8>| {
        bin.resize(bin.len().next_multiple_of(4), 0);
        views.push(json!({"buffer": 0, "byteOffset": bin.len(), "byteLength": bytes.len()}));
        bin.extend(bytes);
        views.len() - 1
    };
    // The engine's x is glTF's z and its z glTF's -x (`GLTF_TO_ENGINE`).
    let turned = |v: &[[f32; 3]]| -> Vec<[f32; 3]> { v.iter().map(|[x, y, z]| [-z, *y, *x]).collect() };
    let bytes3 = |v: &[[f32; 3]]| -> Vec<u8> { v.iter().flatten().flat_map(|c| c.to_le_bytes()).collect() };
    let at = turned(&mesh.positions);
    let bound = |f: fn(f32, f32) -> f32| at.iter().copied().reduce(|a, b| [0, 1, 2].map(|i| f(a[i], b[i])));
    let normals: Vec<[f32; 3]> = (turned(&mesh.normals).into_iter())
        .map(|n| match n.iter().map(|c| c * c).sum::<f32>().sqrt() {
            len if len > 1e-6 => n.map(|c| c / len),
            _ => [0.0, 1.0, 0.0],
        })
        .collect();
    let n = mesh.positions.len();
    let accessors = json!([
        {"bufferView": add(bytes3(&at)), "componentType": 5126, "count": n, "type": "VEC3",
            "min": bound(f32::min), "max": bound(f32::max)},
        {"bufferView": add(bytes3(&normals)), "componentType": 5126, "count": n, "type": "VEC3"},
        {"bufferView": add(mesh.uvs.iter().flatten().flat_map(|c| c.to_le_bytes()).collect()),
            "componentType": 5126, "count": n, "type": "VEC2"},
        {"bufferView": add(mesh.indices.iter().flat_map(|i| i.to_le_bytes()).collect()),
            "componentType": 5125, "count": mesh.indices.len(), "type": "SCALAR"},
    ]);
    let mut images = Vec::new();
    let mut texture = |p: &Option<Picture>| -> Result<Option<Value>> {
        let Some(p) = p else { return Ok(None) };
        let view = add(png(p)?);
        images.push(json!({"bufferView": view, "mimeType": "image/png"}));
        Ok(Some(json!({"index": images.len() - 1})))
    };
    let mut pbr = json!({"metallicFactor": 0.0, "roughnessFactor": 0.8});
    let mut material = json!({"name": mesh.textures[0]});
    pbr["baseColorTexture"] = texture(&Some(t.colour.clone()))?.unwrap();
    if let Some(surface) = texture(&t.surface)? {
        pbr = json!({"baseColorTexture": pbr["baseColorTexture"], "metallicRoughnessTexture": surface});
    }
    if let Some(normal) = texture(&t.normal)? {
        material["normalTexture"] = normal;
    }
    if let Some(glow) = texture(&t.glow)? {
        material["emissiveTexture"] = glow;
        material["emissiveFactor"] = json!([1.0, 1.0, 1.0]);
    }
    material["pbrMetallicRoughness"] = pbr;
    bin.resize(bin.len().next_multiple_of(4), 0);
    let doc = json!({
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{
            "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3, "material": 0,
        }]}],
        "materials": [material],
        "textures": (0..images.len()).map(|i| json!({"source": i})).collect::<Vec<_>>(),
        "images": images, "accessors": accessors, "bufferViews": views,
        "buffers": [{"byteLength": bin.len()}],
    });
    let mut text = serde_json::to_vec(&doc)?;
    text.resize(text.len().next_multiple_of(4), b' ');
    let mut out = b"glTF".to_vec();
    for v in [2, 12 + 8 + text.len() + 8 + bin.len(), text.len()] {
        out.extend((v as u32).to_le_bytes());
    }
    out.extend(b"JSON");
    out.extend(text);
    out.extend((bin.len() as u32).to_le_bytes());
    out.extend(b"BIN\0");
    out.extend(bin);
    Ok(out)
}

fn png(p: &Picture) -> Result<Vec<u8>> {
    let texels = p.texels.as_flattened().to_vec();
    let image = image::RgbaImage::from_raw(p.w as u32, p.h as u32, texels).context("a picture's size")?;
    let mut out = std::io::Cursor::new(Vec::new());
    image.write_to(&mut out, image::ImageFormat::Png)?;
    Ok(out.into_inner())
}
