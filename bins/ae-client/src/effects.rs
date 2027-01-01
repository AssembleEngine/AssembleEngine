//! The effect editor (`ae-effects`): one of the game's effects at a time,
//! drawn by the game's own client module on its own map, with no match
//! running.
//!
//! ```text
//! ae-effects [EFFECT] [--at X,Z] [--distance D] [--range R] [--speed X] [--size X] [--crowd] [--hits unit|water] [--depth D] [--unit robot|jet|gunship] [--power P] [--time T] [any option of ae-client]
//! ```
//!
//! The editor is the game's: its client module draws the effect and fills the
//! editor's panels (Skirmish's `client/skirmish/src/stage.rs`, `stage_ui.rs`
//! and the content's `ui/effects.rml`). This side opens the window on a stage
//! ([`Stage`]): a place on the map (`--at`), one unit beside it ([`UNITS`]), no
//! sim, no sound, and the module's `stage.*` settings. Which unit is the effect's to say
//! (an aircraft for the exhaust), or the panel's, or `--unit`'s. A second unit is for shots
//! to hit (`--hits unit`), and the shore closest to that place for what falls in
//! water (`--hits water`; `--depth D`: it goes off `D` metres under it): the module
//! shows them when they are asked for.
//!
//! The module looks at the content's `data/effects.json` a few times a second
//! and plays what it says as soon as it is saved. A file it cannot take shows
//! its error, and the last good one goes on. Its panel edits the same file, and
//! has this side write it ([`save`]).
//!
//! `EFFECT` is the effect shown first; `--speed`, `--size` (times the size the
//! game gives it) and `--crowd` (many of them at once) are how it is played
//! first. `--range R` is how far a shot goes, metres: the panel has a few to pick
//! from, and this one with them. `--power P` is how hard an aircraft's engines run, 0 to 1. `--time T` stops it `T` seconds after it starts: with `--capture
//! FILE.ppm`, the frame that is written.

use crate::sim::{SPECTATOR, UiView};
use crate::{Options, exit, parse, run, sim_options_for, units_setup};
use ae_render::scene::game::GameInputs;
use ae_render::terrain::view::TerrainSource;
use ae_sdk::anim::{Layer, Layers, model_id};
use ae_store::ComponentId;
use ae_store::render::{Stamp, Writer};
use anyhow::{Context, Result, bail, ensure};
use glam::Vec2;
use std::path::{Component, Path};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

const USAGE: &str = "ae-effects [EFFECT|piece:NAME|weapon:NAME] [--at X,Z] [--distance D] [--range R] [--speed X] [--size X] [--crowd] [--hits unit|water] [--depth D] [--unit robot|jet|gunship] [--power P] [--time T] [any option of ae-client, such as --capture FILE.ppm, --capture-size WxH, --content DIR, --seconds S]";

/// How close the wheel brings the camera here, metres.
pub(crate) const CLOSEST: f32 = 5.0;
/// How often the editor's panels are filled again, times a second.
pub(crate) const BEATS: f32 = 20.0;
/// The stage on the Mesas: dry, open ground between the bases of `--battle`.
const AT: Vec2 = Vec2::new(3140.0, 2084.0);
/// The camera's distance at the start, metres.
const DISTANCE: f32 = 45.0;
/// How far this side of the stage it looks, of its distance: the panel under the
/// picture leaves the upper part of the window.
const NEARER: f32 = 0.22;
/// The camera's distance that has a shot whole in the picture, of its length.
const WHOLE: f32 = 1.1;
/// The window's size at the start, pixels.
pub(crate) const WINDOW: (u32, u32) = (1600, 900);
/// The frames a capture draws before the effect starts (`stage.wait` seconds),
/// while the ground's detail and the exposure settle.
const SETTLES: f32 = 1.5;

/// A unit that can be on the stage.
struct Unit {
    name: &'static str,
    /// Of [`crate::LOOK_MODELS`].
    model: &'static str,
    /// How high over the ground its middle is, metres; 0: it stands.
    lift: f32,
    /// The joint what breaks out on it stays on, and the one its shots leave from.
    joint: &'static str,
    gun: &'static str,
}

/// They take each other's place; the first (the cannon's) is the one that is hit, too.
const UNITS: [Unit; 3] = [
    Unit {
        name: "robot",
        model: "mike",
        lift: 0.0,
        joint: "Chest",
        gun: "UpperArm.R",
    },
    Unit {
        name: "jet",
        model: "jet",
        lift: FLIES,
        joint: "Engine",
        gun: "Gun",
    },
    Unit {
        name: "gunship",
        model: "gunship",
        lift: FLIES,
        joint: "Engine",
        gun: "Gun",
    },
];
/// How high the aircraft are here, metres: lower than in a match, for the camera that
/// looks at the ground to have them in the picture.
const FLIES: f32 = 7.0;
/// Their radius, and how far to the west of the stage the one that fires is, facing it.
const RADIUS: f32 = 5.0;
const AWAY: f32 = 14.0;
/// How far shots may go, metres: to the stage, and farther over the ground.
const RANGES: [f32; 4] = [AWAY, 50.0, 100.0, 160.0];
/// How far to either side of straight ahead a farther one may go to have the way
/// clear, degrees; the step, and how high over the ground it is to stay, metres.
const ASIDE: i32 = 40;
const ASIDE_STEP: i32 = 4;
const CLEARS: f32 = 1.0;
/// The clip a unit is in, where its model has it.
const STANDS: &str = "Idle";
/// How far ahead of the gun's joint its shots leave, in its radii: the sim's own rule
/// (`muzzle` and `FLASH_OFFSET` in `games/skirmish/src/lib.rs`), with an arm up at the
/// stage.
const AHEAD: f32 = 0.3;
/// The one that is hit: another side's. The [`UNITS`] follow it.
const TARGET: u64 = 1;
/// The shore ([`shore`]): how high over the water the unit stands there and how
/// deep it is where a shot goes, metres; how far apart the places are that are
/// tried, and how far they stay from the map's edge.
const DRY: std::ops::Range<f32> = 0.5..4.0;
const DEEP: f32 = 1.0;
const PLACES: f32 = 8.0;
const EDGE: f32 = 100.0;

/// Where the editor shows its effects.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Stage {
    at: Vec2,
    /// How far its shots may go, metres.
    ranges: Vec<f32>,
    /// It starts at the water, and the camera, from `distance` metres, has a shot of
    /// `range` there in the picture.
    at_shore: Option<(f32, f32)>,
    /// The module's settings for it (`key=value` lines).
    settings: String,
}

impl Stage {
    /// `inputs` with the stage: the unit, in a world no sim writes, and the
    /// module's settings.
    pub(crate) fn set(&self, inputs: GameInputs, source: &TerrainSource, o: &Options) -> Result<GameInputs> {
        let mut s = sim_options_for(o, 2)?.context("the editor needs a map")?;
        s.observer = None;
        let stands = self.at - Vec2::new(AWAY, 0.0);
        let mut units = Vec::new();
        let (mut clips, mut eye) = ([0; UNITS.len()], 0.0);
        for (k, u) in UNITS.iter().enumerate() {
            let model = (s.models.iter())
                .find(|m| m.name == u.model)
                .with_context(|| format!("the content has no `{}`", u.model))?
                .model
                .clone();
            let bone = |name: &str| {
                let bone = model.bone(name);
                bone.with_context(|| format!("no joint `{name}` in `{}`", u.model))
            };
            let (joint, gun) = (bone(u.joint)?, bone(u.gun)?);
            // At rest, as the sim has them: it samples no clips.
            let rest = ae_model::pose::globals(&model, &ae_model::pose::Pose::rest(&model).locals(&model));
            let of = |bone: usize| rest[bone].w_axis.truncate() * (RADIUS / model.footprint());
            let (gun, body) = (of(gun) + glam::Vec3::X * AHEAD * RADIUS, of(joint));
            clips[k] = (model.clips.iter())
                .position(|c| c.name.ends_with(STANDS))
                .map_or(0, |k| k as u16 + 1);
            if k == 0 {
                eye = gun.y;
            }
            units.push(format!(
                "{},{},{},{RADIUS},{joint},{},{},{},{},{},{}",
                u.name,
                TARGET + 1 + k as u64,
                u.lift,
                gun.x,
                gun.y,
                gun.z,
                body.x,
                body.y,
                body.z
            ));
        }
        // Its components are the sim's, which is built for them and not run.
        let link = Arc::into_inner(s.render_link()?).context("the world is new")?;
        let target = self.at;
        let link = Arc::new(link.with_frame(move |w| {
            if let Err(e) = stand(w, stands, target, clips) {
                eprintln!("the stage's units: {e:#}");
            }
        }));
        let mut inputs = inputs.with_units(units_setup(&s, link, o.unit_min_pixels)?);
        let (y, under) = (source.height_at(self.at), source.height_at(stands));
        let height = |at: Vec2| source.height_at(at);
        let shots: Vec<String> = (self.ranges.iter())
            .map(|&range| {
                let to = if range == AWAY {
                    self.at
                } else {
                    reaches(stands, under + eye, range, height, |_| true).map_or(self.at, |r| r.1)
                };
                format!("{range},{},{},{}", to.x, height(to), to.y)
            })
            .collect();
        inputs.options += &format!("stage.shots={}\n", shots.join(";"));
        if let Some(level) = source.info.water_level
            && let (w, h) = source.info.extent()
            && let Some((from, shots)) = shore(self.at, Vec2::new(w, h), level, eye, &self.ranges, height)
        {
            if let Some((range, distance)) = self.at_shore {
                let to = shots.iter().find(|s| s.0 == range).or(shots.first());
                let middle = to.map_or(from, |s| 0.5 * (from + s.1));
                inputs.view.lock().unwrap().camera.target = middle + Vec2::Y * NEARER * distance;
            }
            let shots: Vec<String> = (shots.iter())
                .map(|(range, to)| format!("{range},{},{level},{}", to.x, to.y))
                .collect();
            inputs.options += &format!(
                "stage.shore={},{level},{},{},{},{}\nstage.shore_shots={}\n",
                from.x + AWAY,
                from.y,
                from.x,
                height(from),
                from.y,
                shots.join(";")
            );
        }
        inputs.options += &format!(
            "stage.at={},{y},{}\nstage.stands={},{under},{}\nstage.units={}\nstage.target={TARGET}\n{}",
            self.at.x,
            self.at.y,
            stands.x,
            stands.y,
            units.join(";"),
            self.settings
        );
        Ok(inputs)
    }
}

/// Where on the ground a shot from `eye` metres high over `from` goes that is to go
/// `range` metres: as near to the east as the way is clear, else where it is the clearest,
/// and how far into the ground it is there (0: it is clear), of the places that are `fit`.
fn reaches(
    from: Vec2,
    eye: f32,
    range: f32,
    height: impl Fn(Vec2) -> f32,
    fit: impl Fn(Vec2) -> bool,
) -> Option<(f32, Vec2)> {
    let clear = |to: Vec2| {
        let down = height(to);
        // (Close to its end it comes down to the ground.)
        let over = (1..=36).map(|k| k as f32 / 40.0).map(|t| {
            let line = eye + (down - eye) * t;
            line - height(from.lerp(to, t)) - CLEARS * (1.0 - t)
        });
        over.fold(0.0, f32::min)
    };
    let mut best: Option<(f32, Vec2)> = None;
    for k in 0..=ASIDE / ASIDE_STEP {
        for side in [1, -1] {
            let to = from + Vec2::from_angle(((side * k * ASIDE_STEP) as f32).to_radians()) * range;
            if !fit(to) {
                continue;
            }
            let is = clear(to);
            if best.is_none_or(|best| is > best.0) {
                best = Some((is, to));
            }
        }
    }
    best
}

/// The shore closest to `near`, on a map of `size` metres with its water at `level`:
/// where on dry, even ground the unit stands, and where in the water to the east of it
/// its shots go, those of `ranges` that can. Where not all can anywhere, where the most do.
fn shore(
    near: Vec2,
    size: Vec2,
    level: f32,
    gun: f32,
    ranges: &[f32],
    height: impl Fn(Vec2) -> f32,
) -> Option<(Vec2, Vec<(f32, Vec2)>)> {
    let wet = |at: Vec2| {
        let inside = at.min_element() > 0.0 && (size - at).min_element() > 0.0;
        inside && height(at) <= level - DEEP
    };
    let steps = |of: f32| ((of - 2.0 * EDGE) / PLACES).max(0.0) as u32;
    let mut places: Vec<Vec2> = (0..=steps(size.y))
        .flat_map(|z| (0..=steps(size.x)).map(move |x| Vec2::splat(EDGE) + Vec2::new(x as f32, z as f32) * PLACES))
        .filter(|&at| {
            let y = height(at);
            let even = [Vec2::X, Vec2::Y, -Vec2::X, -Vec2::Y].map(|d| (height(at + d * RADIUS) - y).abs());
            DRY.contains(&(y - level)) && wet(at + Vec2::X * AWAY) && even.iter().all(|&off| off < 0.3 * RADIUS)
        })
        .collect();
    places.sort_by(|a, b| a.distance_squared(near).total_cmp(&b.distance_squared(near)));
    let mut best: Option<(Vec2, Vec<(f32, Vec2)>)> = None;
    for from in places {
        let eye = height(from) + gun;
        let over = |at: Vec2| height(at).max(level);
        let shots: Vec<(f32, Vec2)> = (ranges.iter())
            .filter_map(|&range| {
                let to = match range == AWAY {
                    true => Some((0.0, from + Vec2::X * AWAY)),
                    false => reaches(from, eye, range, over, wet),
                };
                to.filter(|to| to.0 >= 0.0).map(|to| (range, to.1))
            })
            .collect();
        let all = shots.len() == ranges.len();
        if best.as_ref().is_none_or(|b| shots.len() > b.1.len()) {
            best = Some((from, shots));
        }
        if all {
            break;
        }
    }
    best
}

/// Write the stage's units into a module's new world, facing east, each in its clip of
/// `clips` (0: none): the [`UNITS`] at `at`, of which the module shows one, and the one
/// that is hit.
fn stand(w: &mut Writer, at: Vec2, target: Vec2, clips: [u16; UNITS.len()]) -> Result<()> {
    let bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
    let turn = bytes(&[0.0, 0.0, 0.0, 1.0]);
    let mut frame = w.begin();
    let beside = (0..UNITS.len()).map(|k| (TARGET + 1 + k as u64, at, 0u32, k));
    for (entity, at, side, k) in std::iter::once((TARGET, target, 1, 0)).chain(beside) {
        let look = crate::LOOK_MODELS.iter().find(|m| m.0 == UNITS[k].model);
        let look = look.context("a unit's model is one of a look")?.1;
        let mut layers = Layers::new(model_id(UNITS[k].model));
        layers.layer[0] = Layer {
            clip: clips[k],
            speed: 1.0,
            w_from: 1.0,
            w_to: 1.0,
            ..Layer::default()
        };
        // SAFETY: `Layers` is plain data with no implicit padding (its pads are
        // fields).
        let layers = unsafe { std::slice::from_raw_parts((&raw const layers).cast::<u8>(), size_of::<Layers>()) };
        let pos = bytes(&at.to_array());
        let values: [(&str, &[u8]); 8] = [
            ("Position", &pos),
            ("Position.prev", &pos),
            ("Orientation", &turn),
            ("Orientation.prev", &turn),
            ("Body", &bytes(&[0.0, 0.0, RADIUS])),
            ("Team", &side.to_le_bytes()),
            ("Look", &look.to_le_bytes()),
            ("Layers", layers),
        ];
        let values = values.map(|(name, v)| (ComponentId(ae_abi::name_id(name)), v));
        frame.push(entity, &values)?;
    }
    frame.publish_stamp(Stamp {
        tick: 1,
        published: Instant::now(),
        period: Duration::ZERO,
        observer: SPECTATOR,
    });
    Ok(())
}

/// What saves the module's files: into the content directory the editor reads. A
/// package's files are not to be written.
pub(crate) fn saver(o: &Options) -> crate::hud::Saver {
    let content = match &o.content {
        Some(dir) => Some(dir.into()),
        None => o.mounts.is_empty().then(crate::skirmish_content),
    };
    Box::new(move |file, text| {
        let content = content.as_deref();
        save(
            content.context("the content is a package: give a directory with --content")?,
            file,
            text,
        )
    })
}

/// Write `text` over the file `file` of the content directory `content`: one it
/// has, and at once, so that no one reads half of it.
pub(crate) fn save(content: &Path, file: &str, text: &str) -> Result<()> {
    ensure!(
        content.is_dir(),
        "the content is not a directory: {}",
        content.display()
    );
    let inside = Path::new(file).components().all(|c| matches!(c, Component::Normal(_)));
    ensure!(inside, "{file} is not a path in the content");
    // (A link stays one: what it is to is written.)
    let path = content.join(file);
    let path = path.canonicalize().with_context(|| path.display().to_string())?;
    ensure!(path.is_file(), "{} is no file", path.display());
    let mut new = path.clone().into_os_string();
    new.push(".new");
    std::fs::write(&new, text)
        .and_then(|()| std::fs::rename(&new, &path))
        .with_context(|| format!("writing {}", path.display()))
}

/// The view that has the module fill its panels again: there are no ticks to.
pub(crate) fn beat(n: u64) -> UiView {
    UiView {
        ally: SPECTATOR,
        epoch: 0,
        tick: n,
    }
}

/// The editor: its options from the command line, then its run.
pub fn editor() -> ExitCode {
    exit(options(std::env::args().skip(1)).and_then(|o| run(o, None)))
}

/// The client's options for the editor's `args`.
fn options(mut args: impl Iterator<Item = String>) -> Result<Options> {
    let mut client: Vec<String> = ["--units", "0", "--observer", "all", "--no-audio", "--music", "off"]
        .map(String::from)
        .into();
    let own = client.len();
    let (mut at, mut far, mut shot, mut settings) = (AT, None, None, String::new());
    let (mut effect, mut time, mut camera, mut capture) = (None, None, false, false);
    let (mut ranges, mut water, mut at_shore) = (RANGES.to_vec(), false, None);
    while let Some(arg) = args.next() {
        let mut number = |least: f32| -> Result<f32> {
            let v = args.next().and_then(|v| v.parse::<f32>().ok());
            v.filter(|v| v.is_finite() && *v >= least)
                .with_context(|| format!("{arg} takes a number, {least} or more"))
        };
        match arg.as_str() {
            "--help" | "-h" => bail!("{USAGE}"),
            "--at" => {
                let text = args.next().unwrap_or_default();
                let (x, z) = (text.split_once(','))
                    .and_then(|(x, z)| Some((x.parse().ok()?, z.parse().ok()?)))
                    .context("--at X,Z")?;
                at = Vec2::new(x, z);
            }
            "--distance" => far = Some(number(CLOSEST)?),
            "--range" => {
                let range = number(1.0)?;
                if !ranges.contains(&range) {
                    ranges.push(range);
                    ranges.sort_by(f32::total_cmp);
                }
                settings += &format!("stage.range={range}\n");
                shot = Some(range);
            }
            "--speed" => settings += &format!("stage.speed={}\n", number(0.01)?),
            "--size" => settings += &format!("stage.size={}\n", number(0.01)?),
            "--crowd" => settings += "stage.crowd=1\n",
            "--hits" => match args.next().as_deref() {
                Some(what @ ("unit" | "water")) => {
                    water = what == "water";
                    settings += &format!("stage.hits={what}\n");
                }
                _ => bail!("--hits takes unit or water"),
            },
            "--unit" => {
                let name = args.next().unwrap_or_default();
                ensure!(
                    UNITS.iter().any(|u| u.name == name),
                    "--unit takes one of {}",
                    UNITS.map(|u| u.name).join(", ")
                );
                settings += &format!("stage.unit={name}\n");
            }
            "--power" => settings += &format!("stage.power={}\n", number(0.0)?),
            "--depth" => settings += &format!("stage.depth={}\n", number(0.0)?),
            "--time" => time = Some(number(0.0)?),
            // (After an option of the client's, a name is its value.)
            name if !name.starts_with("--") && effect.is_none() && client.len() == own => {
                effect = Some(name.to_owned())
            }
            _ => {
                camera |= arg == "--camera";
                capture |= arg == "--capture";
                client.push(arg);
            }
        }
    }
    let mut o = parse(client.into_iter())?;
    ensure!(o.units == 0 && o.bench.is_none(), "the editor plays no match\n{USAGE}");
    if let Some(name) = &effect {
        settings += &format!("stage.effect={name}\n");
    }
    if let Some(t) = time {
        settings += &format!("stage.wait={SETTLES}\nstage.hold={t}\n");
        if capture {
            // A capture's frame is 1/60 s.
            // (`--capture-frames` may ask for more.)
            o.capture_frames = o.capture_frames.max(((SETTLES + t) * 60.0).ceil() as u32 + 4);
        }
    }
    if !camera {
        // All of a shot is seen.
        let distance = far.unwrap_or(shot.map_or(DISTANCE, |range: f32| DISTANCE.max(WHOLE * range)));
        let middle = at.x + shot.map_or(0.0, |range| (0.5 * range - AWAY).max(0.0));
        o.camera = Some([middle, at.y + NEARER * distance, distance, 0.0, 0.5]);
        at_shore = water.then_some((shot.unwrap_or(AWAY), distance));
    }
    o.stage = Some(Stage {
        at,
        ranges,
        at_shore,
        settings,
    });
    Ok(o)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_far_shot_goes_round_what_is_in_the_way() {
        let from = Vec2::new(10.0, 20.0);
        assert_eq!(
            reaches(from, 4.0, 100.0, |_| 0.0, |_| true),
            Some((0.0, Vec2::new(110.0, 20.0))),
            "straight ahead"
        );
        // A hill 20 m wide, 50 m ahead.
        let hill = |p: Vec2| {
            if p.distance(Vec2::new(60.0, 20.0)) < 10.0 {
                30.0
            } else {
                0.0
            }
        };
        let (_, to) = reaches(from, 4.0, 100.0, hill, |_| true).unwrap();
        assert!((to.distance(from) - 100.0).abs() < 1e-3);
        let off = (to - from).to_angle().to_degrees().abs();
        assert!((11.9..=16.1).contains(&off), "{off} degrees");
    }

    #[test]
    fn the_closest_shore_has_water_as_far_as_the_shots_go() {
        // Dry to the west of x = 1,000, 2 m over the water; a lake to the east, and a
        // pond of 30 m closer by.
        let ground = |p: Vec2| match p {
            p if p.x > 1000.0 || p.distance(Vec2::new(600.0, 500.0)) < 15.0 => 5.0,
            _ => 14.0,
        };
        let size = Vec2::splat(2000.0);
        let near = Vec2::new(500.0, 500.0);
        let (from, shots) = shore(near, size, 12.0, 4.0, &RANGES, ground).unwrap();
        assert!((986.0..1000.0).contains(&from.x), "{from}");
        assert_eq!(shots.iter().map(|s| s.0).collect::<Vec<_>>(), RANGES);
        for (range, to) in shots {
            assert!(ground(to) < 12.0 && (to.distance(from) - range).abs() < 1e-2, "{to}");
        }
        // The pond is enough for a short shot, and is taken where there is no lake.
        let (from, _) = shore(near, size, 12.0, 4.0, &RANGES[..1], ground).unwrap();
        assert!(from.x < 610.0, "{from}");
        let pond = |p: Vec2| if p.x > 1000.0 { 14.0 } else { ground(p) };
        let (_, shots) = shore(near, size, 12.0, 4.0, &RANGES, pond).unwrap();
        assert_eq!(shots.len(), 1);
        assert!(shore(near, size, 12.0, 4.0, &RANGES, |_| 14.0).is_none());
    }

    #[test]
    fn it_saves_over_a_file_of_the_content_and_nothing_else() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("ae-effects-save-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("content/data"))?;
        let (content, file) = (dir.join("content"), dir.join("content/data/effects.json"));
        std::fs::write(&file, "old")?;
        std::fs::write(dir.join("outside.json"), "old")?;
        save(&content, "data/effects.json", "new")?;
        assert_eq!(std::fs::read_to_string(&file)?, "new");
        for bad in ["../outside.json", "/etc/hostname", "data/none.json", "data"] {
            assert!(save(&content, bad, "new").is_err(), "{bad}");
        }
        assert_eq!(std::fs::read_to_string(dir.join("outside.json"))?, "old");
        assert!(save(&file, "data/effects.json", "new").is_err(), "an archive");
        // The editor's own: the directory it was given, and none when what it
        // reads is a package.
        let mut o = options(["--content".to_owned(), content.display().to_string()].into_iter())?;
        saver(&o)("data/effects.json", "newer")?;
        assert_eq!(std::fs::read_to_string(&file)?, "newer");
        o.content = None;
        o.mounts.mount_dir(&content)?;
        assert!(saver(&o)("data/effects.json", "lost").is_err_and(|e| e.to_string().contains("a package")));
        assert_eq!(std::fs::read_to_string(&file)?, "newer");
        assert_eq!(std::fs::read_dir(content.join("data"))?.count(), 1);
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
