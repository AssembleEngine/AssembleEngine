//! What stands and lies on the map, in two files of one form
//! (`ae_map::props`):
//!
//! * its **props** (`props.json`): rocks, trees, fallen trunks, what a unit
//!   goes around or crushes. Things of the world; the sim does not know
//!   them yet (`docs/PLAN.md` § Props);
//! * its **decor** (`decor.json`): stones, grass, twigs, tumbleweeds, which
//!   are in nobody's way. The client's alone: units walk over it, no
//!   message names it, and whether it is drawn is the player's (`decor`).
//!
//! Both are drawn as the units are, by the same cull, levels of detail,
//! prepass, shading and shadow pages, as the rows after the units' capacity
//! (`units_common.glsl`'s `isStill`; the decor's the last, `isDecor`), so
//! one costs its 32 bytes a frame copy, its placement and its caster
//! record, and none of a unit's columns, palette range, animation or
//! per-tick work. Decor too small to see shrinks away (`decorShown`).

use ae_render_sdk::scene::Env;

pub const PROPS: &str = "props.json";
pub const DECOR: &str = "decor.json";
/// Bytes of a row after the units' columns.
pub const ROW_BYTES: u64 = 32;
const VERSION: u32 = 1;
/// Decor that casts no shadow. It is lower than the shadow lookup's offset
/// (2.5 texels, `unitShadowAt`) as soon as the camera is a little way off,
/// and the texels double at once, so its shadow went out in one step while
/// the camera zoomed. Its models are painted dark toward the ground instead
/// (`tools/props/plants.py`, `root`).
const FLAT: [&str; 2] = ["grass", "dry_grass"];

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    version: u32,
    /// Model names (`models/props/<kind>.aemodel`, `client/decor/<kind>.aemodel`).
    kinds: Vec<String>,
    /// `[kind, x, z, turn, radius, sink, lean]` each: metres, the turn about
    /// the vertical in degrees, the lean to the ground's normal 0 to 1.
    props: Vec<(u32, f32, f32, f32, f32, f32, f32)>,
}

/// The rows as the shaders read them, two `vec4` each.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Props {
    /// The props', then the decor's.
    pub rows: Vec<[f32; 8]>,
    /// How many of them are props.
    pub props: u32,
    /// The classes that cast no shadow ([`FLAT`]), a bit each.
    pub flat: u64,
}

impl Props {
    /// The map's, when the engine has their models: its still classes, the
    /// props' kinds and then the decor's (`units.still`; a scene without
    /// units has none).
    pub fn of(env: &Env) -> Self {
        let (first, still) = (
            env.setting_or("units.still.first", 0u32),
            env.setting_or("units.still", 0u32),
        );
        let mut all = Self::default();
        let mut kinds = 0;
        for file in [PROPS, DECOR] {
            if kinds == still || (file == DECOR && env.setting_or("decor", 1u32) == 0) {
                break;
            }
            let Some(bytes) = ae_render_sdk::content::read(file) else {
                continue;
            };
            let (rows, names) = Self::parse(&bytes, first + kinds).expect(file);
            if file == DECOR {
                all.flat = flat(&names, first + kinds);
            }
            kinds += names.len() as u32;
            assert!(kinds <= still, "{file} is not the engine's");
            all.rows.extend(rows);
            if file == PROPS {
                all.props = all.rows.len() as u32;
            }
        }
        all
    }

    /// The rows of `bytes`, kind k drawn as class `first` + k, and the
    /// kinds' names.
    fn parse(bytes: &[u8], first: u32) -> Result<(Vec<[f32; 8]>, Vec<String>), String> {
        let file: File = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        if file.version != VERSION {
            return Err(format!("version {} (this module reads {VERSION})", file.version));
        }
        let rows = file
            .props
            .iter()
            .map(|&(kind, x, z, turn, radius, sink, lean)| {
                if kind as usize >= file.kinds.len() {
                    return Err(format!("kind {kind} of {}", file.kinds.len()));
                }
                let (sin, cos) = (0.5 * turn.to_radians()).sin_cos();
                Ok([x, z, radius, sink, sin, cos, lean, (first + kind) as f32])
            })
            .collect::<Result<_, _>>()?;
        Ok((rows, file.kinds))
    }
}

/// The bits of `kinds` ([`Props::flat`]), kind k being class `first` + k.
fn flat(kinds: &[String], first: u32) -> u64 {
    (kinds.iter().zip(first..))
        .filter(|(kind, _)| FLAT.contains(&kind.as_str()))
        .fold(0, |bits, (_, class)| bits | 1 << class)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_is_its_place_then_its_turn_and_class() {
        let file = br#"{"version": 1, "kinds": ["a", "b"], "props": [[1, 10, 20, 180, 3, 0.5, 0.25]]}"#;
        let rows = Props::parse(file, 19).unwrap().0;
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0][..4], [10.0, 20.0, 3.0, 0.5]);
        assert!((rows[0][4] - 1.0).abs() < 1e-6 && rows[0][5].abs() < 1e-6);
        assert_eq!(rows[0][6..], [0.25, 20.0]);
    }

    /// The shaders find the props' rows after the units' columns.
    #[test]
    fn the_shaders_count_the_columns_as_the_feed_does() {
        let glsl = include_str!("../shaders/units_common.glsl");
        let define = format!("#define ATTRIBUTE_COUNT {}u", crate::feed::ATTRIBUTE_COUNT);
        assert!(glsl.lines().any(|l| l == define));
    }

    #[test]
    fn a_kind_the_file_does_not_name_is_refused() {
        let file = br#"{"version": 1, "kinds": ["a"], "props": [[1, 0, 0, 0, 1, 0, 0]]}"#;
        assert!(Props::parse(file, 0).is_err());
    }

    #[test]
    fn low_grass_casts_no_shadow() {
        let kinds = ["stone_a", "grass", "dry_bush", "dry_grass"].map(String::from);
        assert_eq!(flat(&kinds, 30), 1 << 31 | 1 << 33);
        let decor = include_bytes!("../../../games/skirmish/maps/mesas/decor.json");
        let names = Props::parse(decor, 0).unwrap().1;
        assert!(FLAT.iter().all(|f| names.iter().any(|n| n == f)), "{names:?}");
    }

    /// The committed map's files read.
    #[test]
    fn the_mesas_props_read() {
        let props = include_bytes!("../../../games/skirmish/maps/mesas/props.json");
        let decor = include_bytes!("../../../games/skirmish/maps/mesas/decor.json");
        for file in [&props[..], &decor[..]] {
            assert!(!Props::parse(file, 19).unwrap().0.is_empty());
        }
    }
}
