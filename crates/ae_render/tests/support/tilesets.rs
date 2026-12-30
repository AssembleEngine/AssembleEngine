//! The tests' tilesets: the game's own, and a plain one whose texels a test
//! can set.

use ae_render::terrain::tileset::{self, Layer, LayerSettings, MaterialLayers, Projection, Tileset};

/// The game's `mars`, from its committed files.
#[allow(dead_code)]
pub fn mars() -> Tileset {
    let dir = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../games/skirmish/content/tilesets/mars"
    );
    tileset::load(dir.as_ref()).expect("the mars tileset")
}

/// One even grey layer, without relief or any declared effect: the map's
/// every material shows it.
#[allow(dead_code)]
pub fn plain() -> Tileset {
    const SIZE: u32 = 16;
    let texels = (SIZE * SIZE) as usize;
    let t = Tileset {
        name: "plain".into(),
        baked: None,
        size: SIZE,
        layers: vec![Layer {
            settings: LayerSettings {
                name: "grey".into(),
                tile_size: 24.0,
                normal_strength: 1.0,
                height: 0.0,
                roughness: 0.9,
                specular: 1.0,
                projection: Projection::ByOrientation,
                directional: false,
                detail: 0.0,
                strata: tileset::no_strata(),
                anti_tiling: 1.0,
            },
            albedo: [120, 120, 120, 128].repeat(texels),
            normal: [128, 128].repeat(texels),
        }],
        materials: vec![MaterialLayers {
            name: "grey".into(),
            ground: 0,
            cliff: 0,
        }],
        anti_tiling: 0.0,
        cliff_slope: (0.18, 0.42),
        blend_depth: 0.22,
        detail_tilt: 0.35,
        warp: (2.0, 40.0),
        macro_variation: (0.0, 120.0),
        relief_tint: 0.0,
    };
    t.validate().expect("the plain tileset");
    t
}
