//! Skirmish's models (one test each) are their sources converted by `ae-tool model convert`,
//! byte for byte, on every platform the engine runs on: the converter gives
//! the same bits on x86-64 and arm64 (`docs/PLAN.md` § Floats across
//! platforms), and each content file is its source converted now.
//!
//! The tests are `#[ignore]`d (22 s together). Run them after any change to
//! the converter, the model format or a model; CI runs them on every platform:
//!
//! ```sh
//! cargo test -p ae_gltf --test content -- --ignored
//! ```
//!
//! After a
//! format or converter change, convert them again with the commands in
//! `games/skirmish/content/models/*.LICENSE.md` and
//! `assets/models/quaternius/monsters/README.md`.

use anyhow::{Context as _, Result, bail};
use std::path::Path;

/// Where `a` and `b` first differ, if they do.
fn first_off<T: PartialEq + std::fmt::Debug>(part: &str, a: &[T], b: &[T], off: &mut Vec<String>) {
    if a.len() != b.len() {
        off.push(format!("{part}: {} vs {}", a.len(), b.len()));
    } else if let Some(i) = a.iter().zip(b).position(|(x, y)| x != y) {
        let n = a.iter().zip(b).filter(|(x, y)| x != y).count();
        let short = |v: &T| format!("{v:?}").chars().take(240).collect::<String>();
        off.push(format!(
            "{part}: {n} of {} differ, first {i}: {} vs {}",
            a.len(),
            short(&a[i]),
            short(&b[i])
        ));
    }
}

/// [`converted_to`] of the content's model `name`.
fn converted(name: &str, source: &str, stance: Option<&str>, footprint: Option<f32>) -> Result<()> {
    let file = format!("games/skirmish/content/models/{name}.aemodel");
    converted_to(&file, source, stance, footprint)
}

/// `source`, converted as `ae-tool model convert [--stance STANCE]
/// [--footprint F]` does, is `file`.
fn converted_to(file: &str, source: &str, stance: Option<&str>, footprint: Option<f32>) -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut fresh = ae_gltf::convert_file(&root.join(source))?.model;
    if let Some(clip) = stance {
        let clip = fresh.clip(clip).context("stance clip")?;
        fresh.stance = Some(ae_model::pose::clip_bounds(&fresh, clip));
    }
    fresh.footprint = footprint;
    let path = root.join(file);
    let bytes = std::fs::read(&path).with_context(|| path.display().to_string())?;
    if fresh.to_bytes() == bytes {
        return Ok(());
    }
    let disk = ae_model::Model::from_bytes(&bytes)?;
    let mut off = Vec::new();
    first_off("bones", &fresh.bones, &disk.bones, &mut off);
    first_off("joints", &fresh.joints, &disk.joints, &mut off);
    first_off("primitives", &fresh.primitives, &disk.primitives, &mut off);
    first_off("lods", &fresh.lods, &disk.lods, &mut off);
    first_off("materials", &fresh.materials, &disk.materials, &mut off);
    first_off("vertices", &fresh.vertices, &disk.vertices, &mut off);
    first_off("indices", &fresh.indices, &disk.indices, &mut off);
    first_off("textures", &fresh.textures, &disk.textures, &mut off);
    first_off("clips", &fresh.clips, &disk.clips, &mut off);
    first_off("keys", &fresh.keys, &disk.keys, &mut off);
    first_off("bounds", &[fresh.bounds], &[disk.bounds], &mut off);
    first_off("stance", &[fresh.stance], &[disk.stance], &mut off);
    first_off("footprint", &[fresh.footprint], &[disk.footprint], &mut off);
    bail!(
        "{}-{}: {file} is stale (or the converter differs on this platform): {off:#?}",
        std::env::consts::OS,
        std::env::consts::ARCH,
    )
}

const Q: &str = "assets/models/quaternius";

#[test]
#[ignore = "converts a whole model: run after a converter, format or model change"]
fn fox() -> Result<()> {
    let dir = "assets/models/khronos/Fox";
    converted_to(&format!("{dir}/fox.aemodel"), &format!("{dir}/Fox.glb"), None, None)
}

#[test]
#[ignore = "converts a whole model: run after a converter, format or model change"]
fn stan() -> Result<()> {
    converted("stan", &format!("{Q}/stan.glb"), Some("Idle"), None)
}

#[test]
#[ignore = "converts a whole model: run after a converter, format or model change"]
fn leela() -> Result<()> {
    converted("leela", &format!("{Q}/leela.glb"), Some("Idle"), None)
}

#[test]
#[ignore = "converts a whole model: run after a converter, format or model change"]
fn mike() -> Result<()> {
    converted("mike", &format!("{Q}/mike.glb"), Some("Idle"), None)
}

#[test]
#[ignore = "converts a whole model: run after a converter, format or model change"]
fn george() -> Result<()> {
    converted("george", &format!("{Q}/george.glb"), Some("Idle"), None)
}

#[test]
#[ignore = "converts a whole model: run after a converter, format or model change"]
fn alien() -> Result<()> {
    converted("alien", &format!("{Q}/monsters/alien.glb"), Some("Idle"), Some(1.08))
}

#[test]
#[ignore = "converts a whole model: run after a converter, format or model change"]
fn demon() -> Result<()> {
    converted("demon", &format!("{Q}/monsters/demon.glb"), Some("Idle"), Some(1.26))
}

#[test]
#[ignore = "converts a whole model: run after a converter, format or model change"]
fn orc() -> Result<()> {
    converted("orc", &format!("{Q}/monsters/orc.glb"), Some("Idle"), Some(1.57))
}

#[test]
#[ignore = "converts a whole model: run after a converter, format or model change"]
fn frog() -> Result<()> {
    converted("frog", &format!("{Q}/monsters/frog.glb"), Some("Idle"), Some(0.811))
}

#[test]
#[ignore = "converts a whole model: run after a converter, format or model change"]
fn aircraft() -> Result<()> {
    converted("jet", &format!("{Q}/aircraft/jet.glb"), None, Some(4.17))?;
    converted("gunship", &format!("{Q}/aircraft/gunship.glb"), None, Some(4.17))?;
    converted("dragon", "assets/models/wyvern/dragon.glb", Some("Fly"), Some(4.4))?;
    converted("drake", &format!("{Q}/aircraft/drake.glb"), Some("Fly"), Some(1.72))?;
    converted("drone", "assets/models/drone/drone.glb", None, Some(0.6))?;
    converted("imp", &format!("{Q}/aircraft/imp.glb"), Some("Fly"), Some(1.5))
}

#[test]
#[ignore = "converts a whole model: run after a converter, format or model change"]
fn shots() -> Result<()> {
    converted("shots/rocket", "assets/models/shots/rocket.glb", None, None)?;
    converted("shots/missile", "assets/models/shots/missile.glb", None, None)?;
    converted("shots/bomb", "assets/models/shots/bomb.glb", None, None)
}

#[test]
#[ignore = "converts a whole model: run after a converter, format or model change"]
fn station() -> Result<()> {
    converted("station", "assets/models/buildings/station.glb", None, None)
}

#[test]
#[ignore = "converts a whole model: run after a converter, format or model change"]
fn altar() -> Result<()> {
    converted("altar", "assets/models/buildings/altar.glb", None, None)
}

#[test]
#[ignore = "converts a whole model: run after a converter, format or model change"]
fn battleship() -> Result<()> {
    converted(
        "battleship",
        "assets/models/naval/battleship.glb",
        Some("Idle"),
        Some(1.2),
    )
}

#[test]
#[ignore = "converts a whole model: run after a converter, format or model change"]
fn submarine() -> Result<()> {
    converted(
        "submarine",
        "assets/models/naval/submarine.glb",
        Some("Idle"),
        Some(1.15),
    )
}

#[test]
#[ignore = "converts a whole model: run after a converter, format or model change"]
fn crawler() -> Result<()> {
    converted("crawler", "assets/models/naval/crawler.glb", Some("Idle"), Some(1.35))
}

#[test]
#[ignore = "converts a whole model: run after a converter, format or model change"]
fn galleon() -> Result<()> {
    converted("galleon", "assets/models/naval/galleon.glb", Some("Idle"), Some(1.2))
}

#[test]
#[ignore = "converts a whole model: run after a converter, format or model change"]
fn shark() -> Result<()> {
    converted("shark", "assets/models/naval/shark.glb", Some("Idle"), Some(1.35))
}

#[test]
#[ignore = "converts a whole model: run after a converter, format or model change"]
fn crab() -> Result<()> {
    converted("crab", "assets/models/naval/crab.glb", Some("Idle"), Some(0.75))
}

#[test]
#[ignore = "converts a whole model: run after a converter, format or model change"]
fn shipyard() -> Result<()> {
    converted("shipyard", "assets/models/naval/shipyard.glb", None, Some(20.0))
}

#[test]
#[ignore = "converts a whole model: run after a converter, format or model change"]
fn wharf() -> Result<()> {
    converted("wharf", "assets/models/naval/wharf.glb", None, Some(20.0))
}

#[test]
#[ignore = "converts a whole model: run after a converter, format or model change"]
fn shells_torpedoes_and_charges() -> Result<()> {
    for n in ["shell", "fish", "charge"] {
        converted(
            &format!("shots/{n}"),
            &format!("assets/models/shots/{n}.glb"),
            None,
            None,
        )?;
    }
    Ok(())
}
