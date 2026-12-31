//! The maps a game can be played on, for its menu's list and for `--map`: the
//! map packages the client was given (`--package`), those beside them and in
//! the `--packages` directories, and a source game's `games/<game>/maps/`.

use crate::Options;
use ae_vfs::{Package, Vfs};
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

/// The package's own picture of the map.
const PREVIEW: &str = "ui/preview.png";
/// The most bytes of a picture.
const MOST: usize = 8 << 20;

/// A picture for the UI: its path there, its bytes.
pub type Picture = (String, Vec<u8>);

/// The directories maps are looked for in, for `game`.
fn dirs(o: &Options, game: &str) -> Vec<PathBuf> {
    let beside = o.packages.iter().map(Path::new).filter(|p| p.exists());
    let mut dirs: Vec<PathBuf> = (o.package_dirs.iter().map(PathBuf::from))
        .chain(beside.map(|p| match p.parent() {
            Some(dir) if !dir.as_os_str().is_empty() => dir.into(),
            _ => ".".into(),
        }))
        .chain([ae_sim::build::repo_root().join("games").join(game).join("maps")])
        .collect();
    let mut seen = std::collections::BTreeSet::new();
    dirs.retain(|dir| seen.insert(dir.clone()));
    dirs
}

/// Every map package, each name once: one that cannot be read is said and left
/// out, as the others can be played on.
fn packages(o: &Options, game: &str) -> Vec<Package> {
    let mut maps: Vec<Package> = Vec::new();
    let given = o
        .map
        .iter()
        .chain(&o.packages)
        .map(PathBuf::from)
        .filter(|p| p.exists());
    let found = dirs(o, game).into_iter().flat_map(|dir| {
        let mut files: Vec<PathBuf> = (std::fs::read_dir(dir).into_iter().flatten().flatten())
            .map(|entry| entry.path())
            .filter(|file| match file.is_dir() {
                true => file.join(ae_vfs::MANIFEST).is_file(),
                false => file.extension().is_some_and(|e| e == "aemap"),
            })
            .collect();
        files.sort();
        files
    });
    for file in given.chain(found) {
        match Package::open(&file) {
            Ok(p) if p.manifest.kind == "map" && maps.iter().all(|m| m.manifest.name != p.manifest.name) => {
                maps.push(p)
            }
            Ok(_) => {}
            Err(error) => eprintln!("the map package {} is left out: {error:#}", file.display()),
        }
    }
    maps
}

/// `--map`'s package: a file or a directory, or the name of one that is found.
pub fn find(o: &Options, map: &str) -> Result<Package> {
    if Path::new(map).exists() {
        return Package::open(map);
    }
    let all = packages(o, &o.game);
    let names: Vec<&str> = all.iter().map(|p| p.manifest.name.as_str()).collect();
    let names = names.join(", ");
    (all.iter().find(|p| p.manifest.name == map).cloned()).with_context(|| format!("no map {map} (there are: {names})"))
}

/// The maps for `game`'s menu, with their pictures.
pub fn list(o: &Options, game: &str) -> Vec<(ae_ui_sdk::Map, Option<Picture>)> {
    let all = packages(o, game);
    // What `complete` would play on: `--map`'s, a package's, or the first.
    let given = |spec: &String| {
        let path = Path::new(spec);
        // (A spec from a library may say the version: `name@1`.)
        let name = spec.split('@').next();
        let same = |p: &&Package| match path.exists() {
            true => p.source == path,
            false => Some(&p.manifest.name[..]) == name,
        };
        all.iter().find(same).map(|p| p.manifest.name.clone())
    };
    let chosen = (o.map.iter().chain(o.packages.iter().rev()).find_map(given))
        .or_else(|| (all.iter().find(|p| p.manifest.name == crate::MESAS)).map(|p| p.manifest.name.clone()));
    all.iter()
        .filter_map(|package| {
            let mut vfs = Vfs::new();
            vfs.mount_packages(std::slice::from_ref(package));
            let name = package.manifest.name.clone();
            let info = (vfs.read(ae_map::MAP_JSON).map_err(|e| e.to_string()))
                .and_then(|json| serde_json::from_slice::<ae_map::MapInfo>(&json).map_err(|e| e.to_string()));
            let info = match info {
                Ok(info) => info,
                Err(error) => {
                    eprintln!("the map {name} is left out: {error}");
                    return None;
                }
            };
            let picture = (vfs
                .exists(PREVIEW)
                .then(|| vfs.read_limited(PREVIEW, MOST).ok())
                .flatten())
            .map(|png| (format!("ui/maps/{name}.png"), png.into()));
            let map = ae_ui_sdk::Map {
                chosen: chosen.as_ref() == Some(&name),
                about: info.description.clone(),
                size: info.cells as f32 * ae_nav::service::NavConfig::default().cell_size,
                starts: info.starts.len() as u32,
                picture: picture.as_ref().map(|(path, _): &Picture| path["ui/".len()..].into()),
                name,
            };
            Some((map, picture))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The game's own map is listed and is the one played on; one beside it is
    /// found by its name and by its path; a broken package does not keep the
    /// others away.
    #[test]
    fn maps_are_found_by_name_and_path() {
        let dir = std::env::temp_dir().join(format!("ae-maps-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let own = ae_sim::build::repo_root().join("games/skirmish/maps/mesas");
        for (folder, manifest) in [
            ("shelf", r#"{"name":"shelf","version":"1","kind":"map"}"#),
            ("broken", "{"),
            ("tool", r#"{"name":"tool","version":"1","kind":"mod"}"#),
        ] {
            std::fs::create_dir_all(dir.join(folder).join("ui")).unwrap();
            std::fs::write(dir.join(folder).join("manifest.json"), manifest).unwrap();
            std::fs::copy(own.join("map.json"), dir.join(folder).join("map.json")).unwrap();
        }
        std::fs::write(dir.join("shelf/ui/preview.png"), "png").unwrap();
        let mut o = Options {
            package_dirs: vec![dir.to_string_lossy().into()],
            ..Options::default()
        };
        let chosen = |o: &Options| {
            let maps = list(o, "skirmish");
            let names: Vec<String> = maps.iter().map(|m| m.0.name.clone()).collect();
            let chosen: Vec<String> = maps.iter().filter(|m| m.0.chosen).map(|m| m.0.name.clone()).collect();
            (names, chosen)
        };
        let (names, on) = chosen(&o);
        assert_eq!(names, ["shelf", crate::MESAS, "skirmish-straits"]);
        assert_eq!(on, [crate::MESAS]);
        let maps = list(&o, "skirmish");
        assert_eq!(maps[0].0.picture.as_deref(), Some("maps/shelf.png"));
        assert_eq!(maps[0].1, Some(("ui/maps/shelf.png".into(), b"png".to_vec())));
        assert_eq!((maps[0].0.starts, maps[0].0.size), (2, 8192.0));
        o.map = Some("shelf".into());
        assert_eq!(chosen(&o).1, ["shelf"]);
        assert_eq!(find(&o, "shelf").unwrap().source, dir.join("shelf"));
        o.map = Some(dir.join("shelf").to_string_lossy().into());
        assert_eq!(chosen(&o).1, ["shelf"]);
        assert_eq!(find(&o, o.map.as_ref().unwrap()).unwrap().manifest.name, "shelf");
        // A package that was given wins over the source tree's of its name.
        let given = dir.join("shelf/given");
        std::fs::create_dir_all(&given).unwrap();
        std::fs::write(
            given.join("manifest.json"),
            format!(r#"{{"name":"{}","version":"9","kind":"map"}}"#, crate::MESAS),
        )
        .unwrap();
        std::fs::copy(own.join("map.json"), given.join("map.json")).unwrap();
        o.packages = vec![given.to_string_lossy().into()];
        assert_eq!(find(&o, crate::MESAS).unwrap().source, given);
        (o.map, o.packages) = (None, vec!["shelf@1".into()]);
        assert_eq!(chosen(&o).1, ["shelf"]);
        let error = format!("{:#}", find(&o, "nowhere").unwrap_err());
        assert!(error.contains("shelf") && error.contains(crate::MESAS), "{error}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
