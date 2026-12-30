//! Saved matches: the world's image (`ae_sim::runtime::snapshot`) in
//! `NAME.aesnap`, and beside it `NAME.json`, which says what the match was made
//! of, so that a menu can list the saves without reading the images, and a
//! load can make the match again before it takes the image.
//!
//! They lie in `--saves DIR`, else in `assemble-engine/saves/` of the user's
//! data directory (`$XDG_DATA_HOME`, else `~/.local/share`; `%LOCALAPPDATA%` on
//! Windows), a directory for each game.
//!
//! A load begins a match of its own, with the settings the save names; the
//! image is checked against that match before the running one ends
//! ([`open`]). The sim thread makes the images ([`Writer`]).

use crate::settings::Settings;
use crate::sim::Sim;
use crate::{Options, sim_options};
use ae_sim::runtime::snapshot::{read_file, write_file};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

const IMAGE: &str = "aesnap";
const ABOUT: &str = "json";
/// The longest name, characters.
const LONGEST: usize = 60;

/// What a save says of its match.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct About {
    pub game: String,
    /// The engine's build: another one cannot go on with the image.
    pub engine: String,
    /// The settings the match was made with ([`Settings::world`]).
    pub settings: BTreeMap<String, String>,
    /// Where the camera was, as `--camera` says it.
    pub camera: Option<[f32; 5]>,
    pub tick: u64,
    pub seconds: f32,
}

/// The directory of `game`'s saves (`None`: the user has no data directory
/// and `--saves` names none).
pub fn dir(o: &Options, game: &str) -> Option<PathBuf> {
    let var = |name| std::env::var_os(name).filter(|v| !v.is_empty()).map(PathBuf::from);
    let user = || {
        let base = var("XDG_DATA_HOME")
            .or_else(|| var("HOME").map(|home| home.join(".local/share")))
            .or_else(|| var("LOCALAPPDATA"))?;
        Some(base.join("assemble-engine/saves"))
    };
    Some(o.saves.clone().map(PathBuf::from).or_else(user)?.join(game))
}

/// The save's image in `dir`. The name comes from the game's module: no path,
/// and none that a file system takes for something else.
pub fn path(dir: Option<&Path>, name: &str) -> Result<PathBuf> {
    let dir = dir.context("there is no directory for saves (--saves DIR names one)")?;
    let ok = |c: char| c.is_alphanumeric() || " -_.,".contains(c);
    ensure!(
        name.chars().all(ok) && (1..=LONGEST).contains(&name.chars().count()),
        "a save's name has letters, digits, spaces and -_., only, and at most {LONGEST} of them"
    );
    ensure!(
        name.trim() == name && !name.starts_with('.') && !name.ends_with('.'),
        "a save's name does not begin or end with a space or a dot"
    );
    // (Not `with_extension`, which would cut a name at its last dot.)
    Ok(dir.join(format!("{name}.{IMAGE}")))
}

fn about_path(image: &Path) -> PathBuf {
    image.with_extension(ABOUT)
}

fn about(image: &Path) -> Result<About> {
    let path = about_path(image);
    let text = std::fs::read(&path).with_context(|| format!("there is no save {}", path.display()))?;
    serde_json::from_slice(&text).with_context(|| format!("{} is damaged", path.display()))
}

/// The saves in `dir`, the newest first. What is no save, or a damaged one, is
/// left out.
pub fn list(dir: Option<&Path>) -> Vec<ae_ui_sdk::Save> {
    let entries = dir.and_then(|dir| std::fs::read_dir(dir).ok());
    let mut saves: Vec<ae_ui_sdk::Save> = (entries.into_iter().flatten().flatten())
        .filter_map(|entry| {
            let file = entry.path();
            let name = file.file_name()?.to_str()?.strip_suffix(".json")?.to_string();
            let image = path(dir, &name).ok().filter(|image| image.is_file())?;
            let about = about(&image).ok()?;
            let age = (entry.metadata().ok()?.modified().ok()).and_then(|at| at.elapsed().ok());
            Some(ae_ui_sdk::Save {
                name,
                seconds: about.seconds,
                age: age.unwrap_or_default().as_secs(),
                refused: (about.engine != ae_version::ENGINE)
                    .then(|| format!("saved with engine {}, this is {}", about.engine, ae_version::ENGINE)),
                settings: about.settings,
            })
        })
        .collect();
    saves.sort_by(|a, b| (a.age, &a.name).cmp(&(b.age, &b.name)));
    saves
}

/// Delete the save `image`: what lists it first.
pub fn delete(image: &Path) -> Result<()> {
    std::fs::remove_file(about_path(image)).with_context(|| format!("there is no save {}", image.display()))?;
    std::fs::remove_file(image).with_context(|| format!("deleting {}", image.display()))
}

/// The match saved in `image`, ready to begin: `settings` become the ones it
/// was made with, and the image is known to be of the world they make. A save
/// that is refused leaves the settings as they were.
pub fn open(settings: &Settings, image: &Path) -> Result<Options> {
    let about = about(image)?;
    let before = settings.set_world(&about.settings)?;
    let opened = (|| {
        ensure!(
            settings.given()?.connect.is_none(),
            "the settings name a network game (connect), which begins no save"
        );
        use ae_render::startup::phase;
        let mut o = phase("load: map and content", || settings.options())?;
        let bytes =
            phase("load: save read", || read_file(image)).with_context(|| format!("reading {}", image.display()))?;
        let mut sim = sim_options(&o)?.context("a save needs units")?;
        phase("load: sim module built (cargo)", || sim.module())?;
        phase("load: save checked against the content", || sim.accepts(&bytes))?;
        o.camera = about.camera.or(o.camera);
        o.load = Some(Arc::new(bytes));
        Ok(o)
    })();
    if opened.is_err() {
        settings.put_back(before);
    }
    opened
}

/// `--load`'s save: a file, or the name of one of the game's.
pub fn named(o: &Options, save: &str) -> Result<PathBuf> {
    match Path::new(save) {
        file if file.is_file() => Ok(file.into()),
        _ => path(dir(o, &o.game).as_deref(), save),
    }
}

/// A save asked of the sim thread.
#[derive(Debug)]
pub struct Job {
    pub name: String,
    pub image: PathBuf,
    pub game: String,
    pub settings: BTreeMap<String, String>,
    pub camera: Option<[f32; 5]>,
    /// Hears of the outcome, with the name.
    pub done: Sender<(String, Result<()>)>,
}

/// The saves the sim thread has yet to take.
pub type Jobs = Arc<Mutex<Vec<Job>>>;

/// The sim thread's side: the world is copied between two ticks, and a
/// thread of its own encodes and writes it, one save at a time.
#[derive(Default)]
pub struct Writer(Option<JoinHandle<()>>);

impl Writer {
    /// Take the next save that waits, unless one is being written.
    pub fn poll(&mut self, sim: &Sim, jobs: &Jobs) {
        if self.0.as_ref().is_some_and(|w| !w.is_finished()) {
            return;
        }
        let job = {
            let mut jobs = jobs.lock().unwrap_or_else(|p| p.into_inner());
            if jobs.is_empty() {
                return;
            }
            jobs.remove(0)
        };
        self.wait();
        let (tick, seconds) = (sim.tick_now(), sim.tick_now() as f32 * ae_nav::math::TICK_SECONDS);
        let (name, done) = (job.name.clone(), job.done.clone());
        let writes = sim.capture().and_then(|capture| {
            let write = move || {
                let about = About {
                    game: job.game,
                    engine: ae_version::ENGINE.into(),
                    settings: job.settings,
                    camera: job.camera,
                    tick,
                    seconds,
                };
                let write = || -> Result<()> {
                    let dir = job.image.parent().context("no directory")?;
                    std::fs::create_dir_all(dir).with_context(|| format!("making {}", dir.display()))?;
                    write_file(&job.image, &capture.encode()?)?;
                    write_file(about_path(&job.image), &serde_json::to_vec_pretty(&about)?)
                };
                let _ = job.done.send((job.name, write()));
            };
            Ok(std::thread::Builder::new().name("save".into()).spawn(write)?)
        });
        match writes {
            Ok(writer) => self.0 = Some(writer),
            Err(error) => drop(done.send((name, Err(error)))),
        }
    }

    fn wait(&mut self) {
        if let Some(writer) = self.0.take()
            && writer.join().is_err()
        {
            eprintln!("the thread that wrote a save panicked");
        }
    }

    /// The match ends: write what was asked for all the same.
    pub fn finish(&mut self, sim: &Sim, jobs: &Jobs) {
        while !jobs.lock().unwrap_or_else(|p| p.into_inner()).is_empty() {
            self.wait();
            self.poll(sim, jobs);
        }
        self.wait();
    }
}

/// Refuse what cannot be saved, before the sim hears of it.
pub fn check(online: bool, sim: bool) -> Result<()> {
    if online {
        bail!("a network game cannot be saved from here (its relay goes on with one: ae-relay --resume)");
    }
    ensure!(sim, "there is no match to save");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_save_s_name_is_no_path() {
        let dir = Path::new("/saves");
        assert_eq!(
            path(Some(dir), "Mesas 1.5, left").unwrap(),
            dir.join("Mesas 1.5, left.aesnap")
        );
        for bad in [
            "",
            "../x",
            "a/b",
            "a\\b",
            ".hidden",
            "a.",
            " a",
            "a:b",
            "a\0",
            &"x".repeat(61),
        ] {
            assert!(path(Some(dir), bad).is_err(), "{bad:?}");
        }
        assert!(path(None, "a").is_err());
        // The name keeps its dots in both files.
        let image = path(Some(dir), "v1.5").unwrap();
        assert_eq!(about_path(&image), dir.join("v1.5.json"));
    }

    #[test]
    fn the_saves_are_listed_newest_first_and_the_damaged_left_out() {
        let dir = std::env::temp_dir().join(format!("ae-saves-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        assert!(list(Some(&dir)).is_empty(), "no directory yet");
        std::fs::create_dir_all(&dir).unwrap();
        let mut about = About {
            game: "skirmish".into(),
            engine: ae_version::ENGINE.into(),
            settings: BTreeMap::from([("units".into(), "40".into())]),
            camera: None,
            tick: 60,
            seconds: 2.0,
        };
        let write = |name: &str, about: &About, ago: u64| {
            let image = path(Some(&dir), name).unwrap();
            std::fs::write(&image, "image").unwrap();
            let file = std::fs::File::create(about_path(&image)).unwrap();
            serde_json::to_writer(&file, about).unwrap();
            let at = std::time::SystemTime::now() - std::time::Duration::from_secs(ago);
            file.set_modified(at).unwrap();
        };
        write("older", &about, 500);
        write("newer", &about, 5);
        about.engine = "0.0.0+another".into();
        write("strange", &about, 5000);
        std::fs::write(dir.join("broken.json"), "{").unwrap();
        std::fs::write(dir.join("broken.aesnap"), "").unwrap();
        std::fs::write(dir.join("alone.json"), serde_json::to_vec(&about).unwrap()).unwrap();
        let saves = list(Some(&dir));
        let names: Vec<&str> = saves.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, ["newer", "older", "strange"]);
        assert_eq!((saves[0].seconds, &saves[0].settings["units"][..]), (2.0, "40"));
        assert!(saves[1].age >= 500 && saves[0].refused.is_none());
        assert!(saves[2].refused.as_ref().unwrap().contains("0.0.0+another"));
        delete(&path(Some(&dir), "newer").unwrap()).unwrap();
        assert_eq!(list(Some(&dir)).len(), 2);
        assert!(delete(&path(Some(&dir), "newer").unwrap()).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
