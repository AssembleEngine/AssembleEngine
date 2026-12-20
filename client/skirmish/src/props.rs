//! What stands and lies on the map, in two files of one form
//! (`ae_map::props`):
//!
//! * its **props** (`props.json`): rocks, trees, fallen trunks, what a unit
//!   goes around or crushes. Things of the world, and entities of the sim
//!   (`games/skirmish/src/props.rs`), which says only which of them are
//!   gone ([`Fallen`]);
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
/// Ticks a tree takes to fall, and then to go; a rock breaks up in the last.
const TOPPLE: u64 = 18;
const SINK: u64 = 12;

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
    /// The props' classes that fall over, a bit each: the trees.
    tall: u64,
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
                all.flat = bits(&names, first + kinds, |n| FLAT.contains(&n));
            } else {
                all.tall = bits(&names, first + kinds, |n| n.contains("tree"));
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

/// The bits of the `kinds` that `are`, kind k being class `first` + k.
fn bits(kinds: &[String], first: u32, are: impl Fn(&str) -> bool) -> u64 {
    (kinds.iter().zip(first..))
        .filter(|(kind, _)| are(kind))
        .fold(0, |bits, (_, class)| bits | 1 << class)
}

impl Props {
    /// Prop `index`'s row `age` ticks after it was felled the way `dir`
    /// points: a tree falls over and then goes into the ground, a rock does
    /// that at once. Of no size once it is gone: nothing draws it then.
    fn felled(&self, index: u32, age: u64, dir: [f32; 2]) -> [f32; 8] {
        let mut row = self.rows[index as usize];
        let tall = self.tall >> (row[7] as u32 & 63) & 1 != 0;
        let falls = if tall { TOPPLE } else { 0 };
        if age >= falls + SINK {
            row[2] = 0.0;
            return row;
        }
        let going = age.saturating_sub(falls) as f32 / SINK as f32;
        if tall {
            // Leaning past the ground's normal: over by this angle, toward
            // the heading in place of the depth (`units_common.glsl`).
            let t = (age as f32 / TOPPLE as f32).min(1.0);
            row[6] = -(t * t * 1.45).max(1e-3);
            row[3] = dir[1].atan2(dir[0]);
            row[2] *= 1.0 - going;
        } else {
            row[3] += going * 1.2 * row[2];
        }
        row
    }
}

/// The props this player has seen gone, from the sim's `Felled` rows. They stay
/// gone out of sight, so it is kept here and not read off a frame; another
/// observer's are others, and so are another match's.
#[derive(Debug, Default)]
pub struct Fallen {
    observer: Option<u32>,
    /// The last frame's tick: an earlier one is of another match.
    tick: u64,
    /// Those still going: the prop, the tick it was felled at and which way.
    going: Vec<(u32, u64, [f32; 2])>,
    /// A bit for each prop told of.
    told: Vec<u64>,
    /// Those told of, for rows made anew.
    all: Vec<(u32, u64, [f32; 2])>,
}

impl Fallen {
    /// The frame of `tick` for `observer` names `felled`: the rows that are
    /// others from now on go to `out` (the row's place and itself). `whole`:
    /// every row ever changed, as the buffers were made anew.
    pub fn update(
        &mut self,
        props: &Props,
        tick: u64,
        observer: u32,
        felled: impl Iterator<Item = (u32, u64, [f32; 2])>,
        whole: bool,
        out: &mut Vec<(u32, [f32; 8])>,
    ) {
        if self.observer != Some(observer) || tick < self.tick {
            // What the last one knew stands again, until this one sees it.
            out.extend(self.all.iter().map(|f| (f.0, props.rows[f.0 as usize])));
            *self = Self {
                observer: Some(observer),
                ..Self::default()
            };
        }
        self.tick = tick;
        self.told.resize(props.props.div_ceil(64) as usize, 0);
        for f in felled.filter(|f| f.0 < props.props) {
            let (word, bit) = (&mut self.told[f.0 as usize / 64], 1 << (f.0 % 64));
            if *word & bit == 0 {
                *word |= bit;
                self.going.push(f);
                self.all.push(f);
            }
        }
        let row = |f: &(u32, u64, [f32; 2])| (f.0, props.felled(f.0, tick.saturating_sub(f.1), f.2));
        out.extend(if whole { &self.all } else { &self.going }.iter().map(row));
        self.going.retain(|f| tick.saturating_sub(f.1) < TOPPLE + SINK);
    }
}

/// The frame's felled props: each one's place in `props.json`, when it was
/// felled and which way.
pub fn felled() -> Vec<(u32, u64, [f32; 2])> {
    use ae_sdk::Component;
    use ae_skirmish_components::{Felled, Prop};
    let mut out = Vec::new();
    for chunk in ae_render_sdk::world::Query::new(&[Prop::ID, Felled::ID]).chunks() {
        // SAFETY: the columns hold these components (the sim's layouts).
        let (props, felled) = unsafe { (chunk.column::<Prop>(0), chunk.column::<Felled>(1)) };
        out.extend(props.iter().zip(felled).map(|(p, f)| (p.index, f.tick, [f.dx, f.dy])));
    }
    out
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
        let flat = bits(&kinds, 30, |n| FLAT.contains(&n));
        assert_eq!(flat, 1 << 31 | 1 << 33);
        let decor = include_bytes!("../../../games/skirmish/maps/mesas/decor.json");
        let names = Props::parse(decor, 0).unwrap().1;
        assert!(FLAT.iter().all(|f| names.iter().any(|n| n == f)), "{names:?}");
    }

    /// A felled prop goes over some ticks, stays gone out of sight and in
    /// buffers made anew, and stands again for another observer.
    #[test]
    fn a_felled_prop_goes_and_stays_gone() {
        let file = br#"{"version": 1, "kinds": ["rock", "tree_a"], "props":
            [[0, 10, 20, 0, 3, 0.5, 0.25], [1, 30, 20, 0, 5, 0.5, 0.0], [0, 50, 20, 0, 3, 0.5, 0.25]]}"#;
        let (rows, names) = Props::parse(file, 4).unwrap();
        let props = Props {
            props: 3,
            tall: bits(&names, 4, |n| n.contains("tree")),
            rows,
            flat: 0,
        };
        let mut fallen = Fallen::default();
        let mut step = |tick: u64, observer: u32, felled: &[u32], whole: bool| {
            let mut out = Vec::new();
            let felled = felled.iter().map(|&k| (k, 100, [0.0, 1.0]));
            fallen.update(&props, tick, observer, felled, whole, &mut out);
            out
        };
        assert!(step(99, 0, &[], true).is_empty());
        let first = step(100, 0, &[0, 1], false);
        assert_eq!(first[0], (0, props.rows[0]));
        assert!(first[1].1[6] < 0.0 && first[1].1[2] == 5.0);
        // Out of sight at once: they go on going.
        let mid = step(106, 0, &[], false);
        assert!(mid[0].1[3] > 1.0 && mid[0].1[2] == 3.0, "{mid:?}");
        assert!((mid[1].1[3] - 0.5 * std::f32::consts::PI).abs() < 1e-6, "toward +y");
        assert!(mid[1].1[6] < first[1].1[6]);
        let end = step(100 + TOPPLE + SINK, 0, &[], false);
        assert!(end.iter().all(|(_, r)| r[2] == 0.0) && end.len() == 2);
        assert!(step(200, 0, &[0, 1], false).is_empty(), "told of again");
        assert_eq!(step(201, 0, &[], true).len(), 2);
        assert_eq!(step(202, 1, &[], false), [(0, props.rows[0]), (1, props.rows[1])]);
        // Found gone later: no fall to see.
        assert_eq!(step(900, 1, &[1], false)[0].1[2], 0.0);
        // The next match starts with all of them.
        assert_eq!(step(3, 1, &[], false), [(1, props.rows[1])]);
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
