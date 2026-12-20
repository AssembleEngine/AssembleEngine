//! The wreck's look: its materials, and soot in the vertex colour. (A
//! creature's skin is stained by [`crate::skin`].)
//!
//! The renderer multiplies a material's base colour by the vertex colour and
//! the texture. No texture is touched (the textures are block-compressed,
//! and the tool has no decoder), so on a textured material a stain can only
//! darken. A material
//! without a base colour texture is painted instead: its base colour moves
//! into the vertex colours, where a stain can be any colour (blue blood on
//! a yellow hide). Either way a stain is as fine as the mesh.

use crate::deform::Dent;
use crate::mesh::Mesh;
use crate::recipe::{Interior, Recipe};
use crate::refine::{refine, smooth};
use crate::rng::noise;
use ae_model::{Material, Model};
use glam::Vec3;

/// The material the renderer tints with the team's colour.
pub const CLASS_COLOUR: &str = "ae.class_colour";
/// The name of the material a cut shows.
pub const INTERIOR: &str = "wreck.interior";

pub const SOOT: Vec3 = Vec3::new(0.035, 0.032, 0.03);
/// A cut burnt shut.
const SEARED: Vec3 = Vec3::new(0.025, 0.018, 0.014);
/// How much of its light a charred material's base colour keeps under full
/// soot, before the vertex colours' patches.
const CHARRED: f32 = 0.45;

/// How many times as light as the texture ash can make it.
const ASH: f32 = 8.0;

/// How many times lighter the recipe makes a textured material, so that ash
/// can lighten it: its vertex colours are as many times darker.
pub fn lightest(recipe: &Recipe) -> f32 {
    1.0 + (ASH - 1.0) * recipe.ash
}

/// The source's materials as the wreck wears them, then the interior
/// material.
pub fn materials(source: &Model, recipe: &Recipe) -> Vec<Material> {
    let mut out: Vec<Material> = source
        .materials
        .iter()
        .map(|m| {
            let mut m = m.clone();
            m.roughness += (1.0 - m.roughness) * recipe.dull;
            m.metallic *= 1.0 - recipe.dull;
            // A metallic-roughness texture scales the factors, so a smooth
            // texel stays smooth whatever the factor: past half, the finish
            // is the factors' alone.
            if recipe.dull > 0.5 && m.metallic_roughness_texture.take().is_some() {
                m.roughness = 0.55 + 0.45 * recipe.dull;
                m.metallic *= 0.5;
            }
            let keep = 1.0 - (1.0 - CHARRED) * recipe.char;
            for c in &mut m.base_color[..3] {
                *c *= keep;
            }
            if recipe.lights_out {
                m.emissive = [0.0; 3];
                m.emissive_texture = None;
            }
            if !recipe.team_colour && m.name == CLASS_COLOUR {
                m.name = "wreck.class_colour".into();
            }
            m
        })
        .collect();
    let (colour, metallic, roughness) = match recipe.interior {
        // A torn sheet's edge, its inner side and its cables have their
        // colours in their vertices.
        Interior::Metal if recipe.mangles() => ([1.0; 3], 0.3, 0.6),
        Interior::Metal => ([0.11, 0.1, 0.095], 0.9, 0.7),
        // So have a wound's layers; burnt shut it is matt.
        Interior::Flesh => {
            let wet = if recipe.holes > 0 { 0.6 } else { 0.25 };
            (
                [1.0; 3],
                0.0,
                wet + if recipe.holes > 0 { 0.3 } else { 0.55 } * recipe.sear,
            )
        }
        Interior::Rock => ([0.4, 0.33, 0.28], 0.0, 0.95),
        Interior::Wood => ([0.55, 0.4, 0.25], 0.0, 0.85),
    };
    let [r, g, b] = if recipe.interior == Interior::Flesh || recipe.mangles() {
        colour
    } else {
        // Burnt shut, a cut shows char.
        let colour = Vec3::from(recipe.interior_colour.unwrap_or(colour));
        colour.lerp(SEARED, recipe.sear).to_array()
    };
    out.push(Material {
        name: INTERIOR.into(),
        base_color: [r, g, b, 1.0],
        metallic,
        roughness,
        // A cut's face stands alone: seen from behind it must not vanish.
        double_sided: true,
        ..Material::default()
    });
    out
}

/// Soots the vertex colours: by `recipe.char`, in patches with a fine grain,
/// most at the dents and the cuts; by `recipe.sear` about the cuts; and fades
/// what is painted by `recipe.pallor`.
///
/// A material of `materials` without a base colour texture gives its base
/// colour to its vertices (and becomes white), so it is painted over; a
/// textured one is only darkened. `cuts`: the points of the cuts; `scale`:
/// the footprint.
#[allow(clippy::too_many_arguments)]
pub fn stain(
    mesh: &mut Mesh,
    materials: &mut [Material],
    recipe: &Recipe,
    dents: &[Dent],
    cuts: &[Vec3],
    interior: u32,
    scale: f32,
) {
    if recipe.char <= 0.0 && recipe.pallor <= 0.0 && recipe.sear <= 0.0 {
        return;
    }
    if recipe.grain > 0.0 {
        let longest = recipe.grain * scale;
        for _ in 0..8 {
            if refine(mesh, |_, _, a, b| (b - a).length() > longest) == 0 {
                break;
            }
        }
    }
    let at = mesh.weld_positions();
    let reach = 0.2 * scale;
    let wave =
        |seed: u64, p: Vec3, per_footprint: f32| 0.5 + 0.5 * noise(recipe.seed ^ seed, p * (per_footprint / scale));
    let soots: Vec<f32> = at
        .iter()
        .map(|&p| {
            let nearest = cuts.iter().fold(f32::INFINITY, |d, c| d.min((p - *c).length_squared()));
            let cut = 1.0 - smooth(0.0, reach, nearest.sqrt());
            let burnt = 1.0 - smooth(0.0, 2.5 * reach, nearest.sqrt());
            let dented = dents.iter().fold(0.0f32, |most, d| {
                most.max(1.0 - smooth(0.0, d.radius, (p - d.at).length()))
            });
            let patch = smooth(0.3, 0.7, wave(0x5007, p, 2.5));
            let grain = wave(0x6A17, p, 14.0);
            let charred = recipe.char * (0.35 + 0.4 * patch + 0.25 * grain + 0.5 * dented + 0.5 * cut).min(1.0);
            charred.max(recipe.sear * (1.6 * burnt).min(1.0) * (0.75 + 0.25 * grain))
        })
        .collect();

    // Each vertex's material (a vertex belongs to one: the cuts' faces have
    // their own vertices).
    let mut of = vec![u32::MAX; mesh.vertices.len()];
    for t in &mesh.tris {
        for &v in &t.v {
            of[v as usize] = t.material;
        }
    }
    let painted: Vec<bool> = materials
        .iter()
        .enumerate()
        .map(|(i, m)| i as u32 != interior && m.base_color_texture.is_none() && m.name != CLASS_COLOUR)
        .collect();
    let lightest = lightest(recipe);
    for (i, (v, &w)) in mesh.vertices.iter_mut().zip(&mesh.weld).enumerate() {
        let Some(material) = materials.get(of[i] as usize) else {
            continue;
        };
        let soot = Vec3::ONE.lerp(SOOT, soots[w as usize]);
        let mut colour = Vec3::new(v.color[0] as f32, v.color[1] as f32, v.color[2] as f32) / 65535.0;
        if of[i] == interior {
            // Bare metal keeps its light.
            colour *= Vec3::ONE.lerp(soot, if recipe.mangles() { 0.35 } else { 1.0 });
        } else if painted[of[i] as usize] {
            let base = material.base_color;
            colour *= Vec3::new(base[0], base[1], base[2]);
            // Pallor: towards the grey of its own lightness.
            let grey = colour.dot(Vec3::new(0.2126, 0.7152, 0.0722));
            colour = colour.lerp(Vec3::splat(grey), recipe.pallor);
            colour *= soot;
        } else {
            // The material is made lighter by as much as the ash can, and every
            // vertex the ash is not on takes that back. Ash covers soot.
            let p = at[w as usize];
            let lies = smooth(0.1, 0.8, v.normal[1]) * 0.75 + 0.25;
            let patch = smooth(0.4, 0.8, wave(0xA54, p, 2.2)) * (0.5 + 0.5 * wave(0xA55, p, 6.0));
            let ash = if recipe.ash > 0.0 { lies * patch } else { 0.0 };
            colour *= (soot * (1.0 - ash) + Vec3::splat(lightest * ash)) / lightest;
        }
        for k in 0..3 {
            v.color[k] = (colour[k].clamp(0.0, 1.0) * 65535.0).round() as u16;
        }
    }
    for (i, (m, painted)) in materials.iter_mut().zip(painted).enumerate() {
        if painted {
            m.base_color[..3].fill(1.0);
        } else if i as u32 != interior {
            for c in &mut m.base_color[..3] {
                *c *= lightest;
            }
        }
    }
}
