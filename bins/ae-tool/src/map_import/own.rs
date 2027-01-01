//! What stands on a map and comes with it: the models of its features
//! ([`s3o`](super::s3o)) as props of the map's own, each a kind in
//! `data/map_props.json`, which the game reads beside its own kinds, and a
//! model in `models/props/`. A model and its textures are made a binary glTF
//! first, which is converted as any other is (`ae-tool model convert`).
//!
//! A plant's leaves are cards, cut out where the second texture's alpha is
//! under a half, as Recoil cuts them. Its glTF has levels of detail of its own
//! ([`levels`]), since simplifying would drop whole leaves. One without leaves
//! (a bare trunk) is a plant by its name.

use super::look;
use super::picture::{self, Picture};
use super::s3o::{self, Mesh};
use super::smf::Files;
use ae_model::Model;
use anyhow::{Context, Result, anyhow};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;

/// Where the game looks for a map's kinds (`games/skirmish/src/props.rs`).
pub const KINDS_JSON: &str = "data/map_props.json";
/// The most kinds of a map's own. The client draws 128 classes, of which the
/// units of both sides, their wrecks and the shots are 56, and a boulder of
/// the game's is three. Of a map with more, the rarest stand as others ([`fold`]).
pub const MOST_KINDS: usize = 48;
/// The leaves are where the cut-out's alpha is at least this (Recoil's).
const CUTOFF: f32 = 0.5;
/// How metallic a plant is said to be: of what a surface here reflects at once, that much
/// has its own colour and only the rest is grey.
const METALLIC: f32 = 0.6;
/// That rest, a share of the light (without it 0.035, as measured on trees painted red, green and blue).
const SHEEN: f32 = 0.014;
/// How much of the sun on a leaf's far side comes through (the game's own trees').
const THROUGH: f32 = 0.5;
/// The game's kinds, whose names a map's may not have.
const TAKEN: [&str; 11] = [
    "boulder_a",
    "boulder_b",
    "boulder_c",
    "cliff",
    "dead_tree_a",
    "dead_tree_b",
    "log",
    "outcrop",
    "slab",
    "tree_a",
    "tree_b",
];
/// How high a unit is, metres: what of a prop is in its way.
const UNIT: f32 = 3.0;

/// A model that the map's features name, as it is found.
pub struct Source {
    /// Its kind's name. A tree's has `tree` in it: by that the client knows
    /// what falls over.
    pub name: String,
    mesh: Mesh,
    tree: bool,
    /// What units cannot pass through.
    solid: bool,
    lean: f64,
    skin: Skin,
}

enum Skin {
    Found(Found),
    Made(Textures),
}

/// A kind of a map's own.
pub struct Kind {
    /// The glTF it is converted from.
    pub gltf: Vec<u8>,
    model: Model,
    /// The radius its model is drawn at, metres.
    pub radius: f32,
    /// How far it leans to the ground's normal.
    pub lean: f64,
    like: Value,
}

/// A tree of the engine's ([`super::STANDARD`]), which a map only names.
pub struct Standard {
    pub name: &'static str,
    /// The radius its model is drawn at, metres.
    pub radius: f32,
    like: Value,
}

impl Standard {
    pub fn of(vfs: &ae_vfs::Vfs, name: &'static str, sizes: Sizes) -> Result<Self> {
        let model = Model::from_bytes(&vfs.read(&model_path(name))?).context(name)?;
        Ok(Self {
            name,
            radius: model.footprint() * sizes.plants,
            like: wood(&model, true),
        })
    }
}

/// How large a map's models are drawn against Recoil's.
#[derive(Clone, Copy)]
pub struct Sizes {
    pub props: f32,
    pub plants: f32,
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

/// The model of the feature `name`, a tree by its name or not; `None`: `files` have none.
pub fn source(files: &Files, name: &str, tree: bool) -> Result<Option<Source>> {
    let text = |key: &str| joined(defined(files, name, key)?, name);
    let named = text("object").and_then(|object| files.find(&format!("objects3d/{object}")));
    let file = format!("/{name}.s3o");
    let like_it = || files.ending(&file).find(|(path, _)| path.starts_with("objects3d/"));
    let Some((path, bytes)) = named.or_else(like_it) else {
        return Ok(None);
    };
    let mesh = s3o::read(bytes).with_context(|| path.to_string())?;
    let textures = Found::of(files, &mesh, text("normaltex")).with_context(|| path.to_string())?;
    Ok(Some(Source {
        name: match name {
            _ if tree && !name.contains("tree") => format!("tree_{name}"),
            _ if TAKEN.contains(&name) => format!("map_{name}"),
            _ => name.into(),
        },
        mesh,
        tree,
        // What units pass through is in nobody's way: the lightest fells it.
        solid: defined(files, name, "blocking") != Some("false"),
        lean: match defined(files, name, "upright") {
            Some("true") => 0.0,
            _ => 1.0,
        },
        skin: Skin::Found(textures),
    }))
}

/// What [`crystal`] knows of colours (sRGB): a name's first that is in it.
const CRYSTALS: [(&str, [u8; 3]); 9] = [
    ("violet", [150, 70, 220]),
    ("blue", [50, 110, 230]),
    ("teal", [40, 200, 190]),
    ("green", [60, 200, 80]),
    ("lime", [170, 220, 50]),
    ("obsidian", [34, 30, 44]),
    ("orange", [240, 140, 40]),
    ("red", [220, 50, 50]),
    ("quartz", [225, 220, 230]),
];

/// Crystals for a feature `name` that is some and whose model is not the
/// map's: the tool's own, a cluster of six-sided points of the colour it
/// names. Its number is one of three shapes.
pub fn crystal(name: &str) -> Source {
    let (word, [r, g, b]) = (CRYSTALS.iter().copied())
        .find(|(word, _)| name.contains(word))
        .unwrap_or(CRYSTALS[8]);
    let number = name.trim_start_matches(|c: char| !c.is_ascii_digit());
    let shape = number.parse().unwrap_or(1).max(1u32).wrapping_sub(1) % 3;
    let (points, high) = [(4, 26.0f32), (8, 38.0), (12, 46.0)][shape as usize];
    let mut mesh = Mesh::default();
    for i in 0..points {
        // (Parts of the golden ratio: spread, and the same each time.)
        let part = |k: f32| ((i as f32 + 1.0 + 7.0 * shape as f32) * k).fract();
        let (way, tilt) = (
            std::f32::consts::TAU * part(0.618),
            if i == 0 { 0.08 } else { 0.3 + 0.55 * part(0.755) },
        );
        let length = high * if i == 0 { 0.8 } else { 0.3 + 0.35 * part(0.57) };
        let wide = length * (0.1 + 0.05 * part(0.382));
        let along = [tilt.sin() * way.cos(), tilt.cos(), tilt.sin() * way.sin()];
        let (side, up) = (
            [way.sin(), 0.0, -way.cos()],
            [tilt.cos() * way.cos(), -tilt.sin(), tilt.cos() * way.sin()],
        );
        let foot = if i == 0 { 0.0 } else { 0.1 * high };
        let at = |turn: usize, l: f32, w: f32| -> [f32; 3] {
            let (sin, cos) = (std::f32::consts::TAU * turn as f32 / 6.0).sin_cos();
            [0, 1, 2].map(|k| {
                along[k] * l + w * (cos * side[k] + sin * up[k]) + [foot * way.cos(), 0.0, foot * way.sin()][k]
            })
        };
        for turn in 0..6 {
            let (a, b) = (turn, turn + 1);
            let low = [at(a, -0.25 * length, wide), at(b, -0.25 * length, wide)];
            let (high, tip) = (
                [at(a, length, 0.8 * wide), at(b, length, 0.8 * wide)],
                at(0, 1.25 * length, 0.0),
            );
            for face in [&[low[0], low[1], high[1], high[0]][..], &[high[0], high[1], tip]] {
                let first = mesh.positions.len() as u32;
                let [p, q] = [1, 2].map(|k| [0, 1, 2].map(|c| face[k][c] - face[0][c]));
                let n = [0, 1, 2].map(|c| p[(c + 1) % 3] * q[(c + 2) % 3] - p[(c + 2) % 3] * q[(c + 1) % 3]);
                // Away from its axis.
                let out = [0, 1, 2].map(|c| 0.5 * (face[0][c] + face[1][c]) - at(0, 0.0, 0.0)[c]);
                let axial: f32 = (0..3).map(|c| out[c] * along[c]).sum();
                let away: f32 = (0..3).map(|c| n[c] * (out[c] - axial * along[c])).sum();
                for (k, v) in face.iter().enumerate() {
                    mesh.positions.push(*v);
                    mesh.normals.push(n.map(|c| c * away.signum()));
                    let height = [[0.0, 0.0, 0.8, 0.8], [0.8, 0.8, 1.0, 1.0]][(face.len() == 3) as usize][k];
                    mesh.uvs.push([(turn as f32 + 0.5) / 6.0, 0.02 + 0.96 * height]);
                }
                for t in [[0, 1, 2], [0, 2, 3]].iter().take(face.len() - 2) {
                    let t = t.map(|k: u32| first + k);
                    mesh.indices.extend(s3o::outward(&mesh.positions, &mesh.normals, t));
                }
            }
        }
    }
    mesh.textures[0] = format!("crystal {word}");
    // Brighter to the tip, and each side a little other than the next.
    let picture = |f: &dyn Fn(f32, usize) -> [u8; 4]| Picture {
        w: 12,
        h: 32,
        texels: (0..12 * 32).map(|i| f((i / 12) as f32 / 31.0, i % 12 / 2)).collect(),
        alpha: false,
    };
    let shade = |up: f32, side: usize| {
        let of = (0.55 + 0.45 * up) * [1.0, 0.86, 0.95, 0.8, 0.92, 0.88][side];
        let [r, g, b] = [r, g, b].map(|c| (c as f32 * of) as u8);
        [r, g, b, 255]
    };
    let glows = word != "obsidian";
    Source {
        name: format!("crystal_{word}{}", shape + 1),
        mesh,
        tree: false,
        solid: true,
        lean: 1.0,
        skin: Skin::Made(Textures {
            colour: picture(&shade),
            surface: Some(picture(&|_, _| [0, 46, 0, 255])),
            glow: glows.then(|| picture(&|up, side| glowing(shade(up, side), (70.0 * up * up) as u8))),
            normal: None,
        }),
    }
}

impl Source {
    /// How far it reaches from where it stands, as `Model::footprint` has it.
    pub fn reach(&self) -> f32 {
        (self.mesh.positions.iter()).fold(1e-3, |m, p| m.max(p[0].abs()).max(p[2].abs()))
    }

    /// How unlike another's shape its is, its size aside.
    fn unlike(&self, other: &Self) -> f32 {
        let slim = |s: &Self| s.mesh.positions.iter().fold(1e-3f32, |m, p| m.max(p[1])) / s.reach();
        let fine = |s: &Self| s.mesh.indices.len() as f32;
        // (A texture may have several sorts side by side, green and snowed on.)
        let part = |s: &Self, k: usize| s.mesh.uvs.iter().map(|uv| uv[k]).sum::<f32>() / s.mesh.uvs.len() as f32;
        let apart = [0, 1].map(|k| (part(self, k) - part(other, k)).abs());
        let others = [
            self.mesh.textures != other.mesh.textures,
            self.tree != other.tree,
            self.solid != other.solid,
        ];
        (slim(self) / slim(other)).ln().abs()
            + (fine(self) / fine(other)).ln().abs()
            + 10.0 * (apart[0] + apart[1])
            + 100.0 * others.iter().filter(|o| **o).count() as f32
    }
}

/// The first `most` of `all`, and by the name of each of `all` which of those
/// it is drawn as, and how much larger: a prop has its own size in its row.
pub fn fold(mut all: Vec<Source>, most: usize) -> (Vec<Source>, BTreeMap<String, (usize, f32)>) {
    let rest = all.split_off(most.min(all.len()));
    let mut of: BTreeMap<_, _> = (all.iter().enumerate())
        .map(|(i, s)| (s.name.clone(), (i, 1.0)))
        .collect();
    for s in rest {
        let like = (0..all.len()).min_by(|&a, &b| s.unlike(&all[a]).total_cmp(&s.unlike(&all[b])));
        let like = like.expect("`most` is some");
        of.insert(s.name.clone(), (like, s.reach() / all[like].reach()));
    }
    (all, of)
}

/// The kinds of `sources`, in their order.
pub fn convert(files: &Files, sources: &[Source], sizes: Sizes) -> Result<Vec<Kind>> {
    let pictures = Pictures {
        files,
        read: Mutex::default(),
    };
    let next = std::sync::atomic::AtomicUsize::new(0);
    let work = || {
        let mut done = Vec::new();
        while let Some(s) = sources.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
            done.push((&s.name, one(&pictures, s, sizes).with_context(|| s.name.clone())));
        }
        done
    };
    // (A texture of 2,048 texels is 16 MB in each.)
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8);
    let mut all: HashMap<&String, Result<Kind>> = std::thread::scope(|scope| {
        let running: Vec<_> = (0..workers).map(|_| scope.spawn(work)).collect();
        running
            .into_iter()
            .flat_map(|w| w.join().expect("a conversion panicked"))
            .collect()
    });
    (sources.iter())
        .map(|s| {
            all.remove(&s.name)
                .ok_or_else(|| anyhow!("two models named {}", s.name))?
        })
        .collect()
}

fn one(pictures: &Pictures, s: &Source, sizes: Sizes) -> Result<Kind> {
    let (textures, leaves) = match &s.skin {
        Skin::Found(found) => Textures::of(pictures, found, s.tree)?,
        Skin::Made(textures) => (textures.clone(), false),
    };
    let plant = s.tree || leaves;
    let meshes = match plant {
        true => levels(&s.mesh),
        false => vec![(0.0, s.mesh.clone())],
    };
    let gltf = glb(&meshes, &textures, plant, leaves)?;
    let options = ae_gltf::Options {
        levels: plant,
        ..Default::default()
    };
    let converted = ae_gltf::convert_with(&gltf, None, &options)?;
    for w in &converted.warnings {
        eprintln!("warning: {}: {w}", s.name);
    }
    let model = converted.model;
    let radius = model.footprint() * if plant { sizes.plants } else { sizes.props };
    let like = match plant {
        true => wood(&model, s.tree),
        false => measures(&model, radius, s.solid),
    };
    Ok(Kind {
        gltf,
        model,
        radius,
        lean: s.lean,
        like,
    })
}

/// A plant's levels of detail and their errors in metres: of its parts (leaf
/// cards, twigs) a half and then a quarter, each as much larger, so that the
/// crown covers what it did (`tools/props/plants.py` has the same rule). The
/// tallest part, its trunk, stays. One of few parts has only the full level.
fn levels(mesh: &Mesh) -> Vec<(f32, Mesh)> {
    let mut out = vec![(0.0, mesh.clone())];
    // Corners in one place are of one part.
    let mut first: HashMap<[u32; 3], usize> = HashMap::new();
    let place: Vec<usize> = (mesh.positions.iter().enumerate())
        .map(|(i, p)| *first.entry(p.map(|c| (c + 0.0).to_bits())).or_insert(i))
        .collect();
    let mut part: Vec<usize> = (0..place.len()).collect();
    fn root(part: &mut [usize], mut i: usize) -> usize {
        while part[i] != i {
            part[i] = part[part[i]];
            i = part[i];
        }
        i
    }
    let triangles = mesh.indices.as_chunks::<3>().0;
    for t in triangles {
        let [a, b, c] = t.map(|i| root(&mut part, place[i as usize]));
        part[b] = a;
        let c = root(&mut part, c);
        part[c] = a;
    }
    let mut parts: BTreeMap<usize, Vec<[u32; 3]>> = BTreeMap::new();
    for t in triangles {
        parts.entry(root(&mut part, place[t[0] as usize])).or_default().push(*t);
    }
    if parts.len() < 12 {
        return out;
    }
    // Each part's triangles, the middle of its box and half the box's sides.
    let mut parts: Vec<_> = (parts.into_values())
        .map(|list| {
            let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
            for &i in list.as_flattened() {
                let p = mesh.positions[i as usize];
                (lo, hi) = ([0, 1, 2].map(|k| lo[k].min(p[k])), [0, 1, 2].map(|k| hi[k].max(p[k])));
            }
            let half = [0, 1, 2].map(|k| 0.5 * (hi[k] - lo[k]));
            (list, [0, 1, 2].map(|k| 0.5 * (lo[k] + hi[k])), half)
        })
        .collect();
    parts.sort_by(|a, b| b.2[1].total_cmp(&a.2[1]));
    let trunk = parts.remove(0);
    // Every other one from the ground up, and every other of those.
    parts.sort_by(|a, b| a.1[1].total_cmp(&b.1[1]));
    let size = parts
        .iter()
        .map(|p| p.2.iter().map(|h| h * h).sum::<f32>().sqrt())
        .sum::<f32>()
        / parts.len() as f32;
    for (every, error) in [(2, 0.5), (4, 1.0)] {
        let mut level = Mesh {
            textures: mesh.textures.clone(),
            ..Mesh::default()
        };
        let larger = (every as f32).sqrt();
        let kept = parts.iter().skip(every / 2).step_by(every).map(|p| (p, larger));
        for ((list, middle, _), larger) in std::iter::once((&trunk, 1.0)).chain(kept) {
            let mut new: HashMap<u32, u32> = HashMap::new();
            for &i in list.as_flattened() {
                let to = *new.entry(i).or_insert_with(|| {
                    let p = mesh.positions[i as usize];
                    (level.positions).push([0, 1, 2].map(|k| middle[k] + larger * (p[k] - middle[k])));
                    level.normals.push(mesh.normals[i as usize]);
                    level.uvs.push(mesh.uvs[i as usize]);
                    level.positions.len() as u32 - 1
                });
                level.indices.push(to);
            }
        }
        out.push((error * size, level));
    }
    out
}

/// The files of `kinds`, and what the game is told of them and of the `standard` trees, whose
/// models are the engine's. A texture of several is in the first one's model.
pub fn files(kinds: BTreeMap<String, Kind>, standard: &[Standard]) -> Vec<(String, Vec<u8>)> {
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
    like.extend(standard.iter().map(|s| (s.name.to_string(), s.like.clone())));
    let kinds = json!({"version": 1, "kinds": like});
    let text = serde_json::to_string_pretty(&kinds).unwrap();
    out.push((KINDS_JSON.into(), format!("{text}\n").into_bytes()));
    out
}

/// A model's corners as it is drawn, in the radii it is drawn at: they are kept
/// before its root bone's turn.
fn drawn(model: &Model) -> Vec<[f32; 3]> {
    let (to, rest) = (1.0 / model.footprint(), ae_model::pose::rest_palette(model));
    let drawn = |v| (ae_model::pose::skin(v, &rest) * to).to_array();
    model.vertices.iter().map(drawn).collect()
}

fn round(v: f32) -> f64 {
    (v as f64 * 1000.0).round() / 1000.0
}

/// What the game is told of a plant: a tree is as the game's own, its trunk in
/// units' way; lower ones any unit flattens.
fn wood(model: &Model, tree: bool) -> Value {
    let all = drawn(model);
    let top = all.iter().fold(0.05f32, |m, v| m.max(v[1]));
    if !tree {
        return json!({
            "health": 1.0, "radius": 0.1, "effect": "wood_crushed", "height": round(top),
        });
    }
    let foot = (all.iter().filter(|v| v[1] < 0.05 * top)).fold(0.0f32, |m, v| m.max(v[0].hypot(v[2])));
    json!({
        "burns": true, "health": 4.0, "radius": round(foot.clamp(0.04, 0.15)), "effect": "wood_crushed",
        "height": round(top),
    })
}

/// What the game is told of a kind, in the radii its model is drawn at, drawn
/// `radius` metres wide.
fn measures(model: &Model, radius: f32, solid: bool) -> Value {
    let all = drawn(model);
    let top = all.iter().fold(0.05f32, |m, v| m.max(v[1]));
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

/// The pictures of `files`, each read once.
struct Pictures<'a> {
    files: &'a Files,
    read: Mutex<HashMap<String, std::sync::Arc<Picture>>>,
}

impl Pictures<'_> {
    fn get(&self, path: &str) -> Result<std::sync::Arc<Picture>> {
        if let Some(p) = self.read.lock().unwrap().get(path) {
            return Ok(p.clone());
        }
        let (_, bytes) = (self.files.find(path)).with_context(|| format!("no texture `{path}`"))?;
        let p = std::sync::Arc::new(picture::read(bytes, path)?);
        self.read.lock().unwrap().insert(path.into(), p.clone());
        Ok(p)
    }
}

/// The paths of a model's textures.
struct Found {
    first: String,
    second: Option<String>,
    normal: Option<String>,
}

impl Found {
    /// The normal map is the one the definition names, in whatever format it
    /// is there, or the one beside the others by its name.
    fn of(files: &Files, mesh: &Mesh, normal: Option<String>) -> Result<Self> {
        let find = |name: &str| Some(files.find(&format!("unittextures/{name}"))?.0.to_string());
        let any = |stem: &str| ["png", "tga", "dds"].iter().find_map(|e| find(&format!("{stem}.{e}")));
        let stem = |name: &str| name.rsplit_once('.').map_or(name, |f| f.0).to_string();
        let [first, second] = &mesh.textures;
        let named = normal.filter(|n| !n.is_empty()).and_then(|n| {
            let n = n.strip_prefix("unittextures/").unwrap_or(&n);
            find(n).or_else(|| any(&stem(n)))
        });
        let beside = || {
            ["_tex1", "_1", ""].iter().find_map(|end| {
                let stem = stem(first).strip_suffix(end)?.to_string();
                ["_normal", "_normals", "_n"]
                    .iter()
                    .find_map(|n| any(&format!("{stem}{n}")))
            })
        };
        Ok(Self {
            first: find(first).with_context(|| format!("no texture `{first}`"))?,
            second: Some(second).filter(|s| !s.is_empty()).and_then(|s| find(s)),
            normal: named.or_else(beside),
        })
    }
}

/// A model's textures, as the engine's material has them.
#[derive(Clone)]
struct Textures {
    /// In alpha what is there of it, for one with leaves.
    colour: Picture,
    /// Roughness in green and metalness in blue.
    surface: Option<Picture>,
    glow: Option<Picture>,
    normal: Option<std::sync::Arc<Picture>>,
}

impl Textures {
    /// The textures, and whether they are of leaves. The first holds the colour, and in its alpha
    /// where a side's colour goes, which a prop has none of; the second how much of the colour
    /// glows, the metalness and the roughness, and in its alpha what is
    /// there at all. Of a `tree` or of leaves that alpha is all it is read for, as
    /// Beyond All Reason does: the rest is of an older kind.
    fn of(pictures: &Pictures, found: &Found, tree: bool) -> Result<(Self, bool)> {
        let colour = pictures.get(&found.first)?;
        let second = found.second.as_ref().map(|s| pictures.get(s)).transpose()?;
        let map = |p: &Picture, f: &dyn Fn([u8; 4]) -> [u8; 4]| Picture {
            texels: p.texels.iter().map(|t| f(*t)).collect(),
            ..p.clone()
        };
        // Each texel of the colour with the one of `p` over it.
        let over = |p: &Picture, f: &dyn Fn([u8; 4], [u8; 4]) -> [u8; 4]| Picture {
            texels: (0..colour.w * colour.h)
                .map(|i| {
                    let (x, y) = (i % colour.w * p.w / colour.w, i / colour.w * p.h / colour.h);
                    f(colour.texels[i], p.texels[y * p.w + x])
                })
                .collect(),
            ..(*colour).clone()
        };
        let under = |p: &&std::sync::Arc<Picture>| {
            let cut = p.texels.iter().filter(|t| (t[3] as f32) < CUTOFF * 255.0).count();
            p.alpha && cut > p.texels.len() / 50 && cut < p.texels.len()
        };
        let cut = second.as_ref().filter(under);
        let (leaves, normal) = (
            cut.is_some(),
            found.normal.as_ref().map(|n| pictures.get(n)).transpose()?,
        );
        let whole = match cut {
            Some(p) => over(p, &|c, [.., a]| lifted(c, a)),
            None if tree => map(&colour, &|c| lifted(c, 255)),
            None => map(&colour, &|[r, g, b, _]| [r, g, b, 255]),
        };
        let second = second.as_ref().filter(|_| !tree && !leaves);
        // One nearly without roughness is of the older kind, which had none:
        // black in it is no reflection, not a mirror.
        let surface = second
            .filter(|p| p.texels.iter().filter(|t| t[2] > 4).count() > p.texels.len() / 20)
            .map(|p| map(p, &|[_, metal, rough, _]| [0, rough, metal, 255]));
        let glow = second
            .filter(|p| p.texels.iter().any(|t| t[0] > 4))
            .map(|p| over(p, &|c, [glow, ..]| glowing(c, glow)));
        let all = Self {
            colour: whole,
            surface,
            glow,
            normal,
        };
        Ok((all, leaves))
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

/// A plant's colour, lifted. Theirs are so dark (1 to 2% of the light) that the
/// grey which any surface here reflects of the sky and the sun would be all
/// one saw: Recoil's trees reflect none. So most of it gets the plant's own colour
/// ([`METALLIC`]), what is seen is made lighter, the darkest most, and the grey that is left
/// ([`SHEEN`]) is taken out of it. Beyond All Reason, too, draws what stands on
/// a map 1.3 times as bright as its texture.
fn lifted([r, g, b, _]: [u8; 4], a: u8) -> [u8; 4] {
    let light = [r, g, b].map(|v| look::linear(v as f32));
    let of = 0.2126 * light[0] + 0.7152 * light[1] + 0.0722 * light[2];
    let times = 1.3f32.powf(2.2) * (1.0 + 0.06 / (of + 0.01));
    let [r, g, b] = light.map(|l| {
        let seen = l * times;
        look::srgb((seen - SHEEN).max(0.2 * seen)).round() as u8
    });
    [r, g, b, a]
}

/// The share `of` 255 of a colour's light, both as sRGB values.
fn glowing([r, g, b, _]: [u8; 4], of: u8) -> [u8; 4] {
    // (A share of the light is that share's 2.4th root of the value, nearly.)
    let share = (of as f32 / 255.0).powf(1.0 / 2.4);
    let c = [r, g, b].map(|c| (c as f32 * share).round() as u8);
    [c[0], c[1], c[2], 255]
}

/// A model as a binary glTF, which the engine's converter reads: its full level and, of
/// a `plant`, the others with their errors.
fn glb(levels: &[(f32, Mesh)], t: &Textures, plant: bool, leaves: bool) -> Result<Vec<u8>> {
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
    let (mut accessors, mut meshes, mut nodes) = (Vec::new(), Vec::new(), Vec::new());
    for (k, (error, mesh)) in levels.iter().enumerate() {
        let at = turned(&mesh.positions);
        let bound = |f: fn(f32, f32) -> f32| at.iter().copied().reduce(|a, b| [0, 1, 2].map(|i| f(a[i], b[i])));
        let normals: Vec<[f32; 3]> = (turned(&mesh.normals).into_iter())
            .map(|n| match n.iter().map(|c| c * c).sum::<f32>().sqrt() {
                len if len > 1e-6 => n.map(|c| c / len),
                _ => [0.0, 1.0, 0.0],
            })
            .collect();
        let (n, first) = (mesh.positions.len(), accessors.len());
        accessors.extend([
            json!({"bufferView": add(bytes3(&at)), "componentType": 5126, "count": n, "type": "VEC3",
                "min": bound(f32::min), "max": bound(f32::max)}),
            json!({"bufferView": add(bytes3(&normals)), "componentType": 5126, "count": n, "type": "VEC3"}),
            json!({"bufferView": add(mesh.uvs.iter().flatten().flat_map(|c| c.to_le_bytes()).collect()),
                "componentType": 5126, "count": n, "type": "VEC2"}),
            json!({"bufferView": add(mesh.indices.iter().flat_map(|i| i.to_le_bytes()).collect()),
                "componentType": 5125, "count": mesh.indices.len(), "type": "SCALAR"}),
        ]);
        meshes.push(json!({"primitives": [{
            "attributes": {"POSITION": first, "NORMAL": first + 1, "TEXCOORD_0": first + 2},
            "indices": first + 3, "material": 0,
        }]}));
        let mut node = json!({"mesh": k});
        if plant {
            node["name"] = format!("LOD{k}").into();
        }
        if k > 0 {
            node["extras"] = json!({"error": error});
        }
        nodes.push(node);
    }
    let mut images = Vec::new();
    let mut texture = |p: Option<&Picture>| -> Result<Option<Value>> {
        let Some(p) = p else { return Ok(None) };
        let view = add(png(p)?);
        images.push(json!({"bufferView": view, "mimeType": "image/png"}));
        Ok(Some(json!({"index": images.len() - 1})))
    };
    let mut pbr = json!({"metallicFactor": 0.0, "roughnessFactor": 0.8});
    let mut material = json!({"name": levels[0].1.textures[0]});
    if plant {
        pbr = json!({"metallicFactor": METALLIC, "roughnessFactor": 0.9});
    }
    if leaves {
        material["alphaMode"] = "MASK".into();
        material["alphaCutoff"] = CUTOFF.into();
        material["extensions"] = json!({"KHR_materials_diffuse_transmission": {"diffuseTransmissionFactor": THROUGH}});
    }
    pbr["baseColorTexture"] = texture(Some(&t.colour))?.unwrap();
    if let Some(surface) = texture(t.surface.as_ref())? {
        pbr = json!({"baseColorTexture": pbr["baseColorTexture"], "metallicRoughnessTexture": surface});
    }
    if let Some(normal) = texture(t.normal.as_deref())? {
        material["normalTexture"] = normal;
    }
    if let Some(glow) = texture(t.glow.as_ref())? {
        material["emissiveTexture"] = glow;
        material["emissiveFactor"] = json!([1.0, 1.0, 1.0]);
    }
    material["pbrMetallicRoughness"] = pbr;
    bin.resize(bin.len().next_multiple_of(4), 0);
    let doc = json!({
        "asset": {"version": "2.0"}, "scene": 0,
        "extensionsUsed": if leaves { vec!["KHR_materials_diffuse_transmission"] } else { vec![] }, "scenes": [{"nodes": (0..nodes.len()).collect::<Vec<_>>()}], "nodes": nodes,
        "meshes": meshes,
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

#[test]
fn the_rarest_stand_as_those_like_them() {
    let all = ["violet1", "violet2", "teal3", "violet3"].map(crystal).into();
    let (kept, of) = fold(all, 3);
    assert_eq!(kept.len(), 3);
    assert_eq!(of["crystal_teal3"], (2, 1.0));
    // Of its colour, at its own size: not the teal one of its shape.
    let (like, larger) = of["crystal_violet3"];
    assert_eq!(kept[like].name, "crystal_violet2");
    assert!((larger * kept[like].reach() - crystal("violet3").reach()).abs() < 1e-3);
}

#[test]
fn a_plants_levels_cover_what_it_did() {
    // Twelve parts: the tallest stays, of the others a half and a quarter.
    let whole = crystal("teal3").mesh;
    let levels = levels(&whole);
    let parts: Vec<_> = levels
        .iter()
        .map(|(_, m)| m.indices.len() * 12 / whole.indices.len())
        .collect();
    assert_eq!(parts, [12, 6, 4]);
    assert!(levels.iter().map(|l| l.0).is_sorted_by(|a, b| a < b));
    assert_eq!(levels[2].1.uvs.len(), levels[2].1.positions.len());
}
