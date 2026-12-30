//! The game's modules as a run needs them, looked for before a window opens.
//! The client reads modules that `ae-tool build` or a package's author built;
//! it builds none.

use crate::{Options, menu};
use ae_sim::build::not_built;
use anyhow::Result;

/// Whether every module that `o` and its menu name by source is built; the
/// error lists all that are not. `sim`: a sim runs.
pub fn check(o: &Options, menu: Option<&menu::From>, sim: bool) -> Result<()> {
    let client = match (&o.client_module, &o.package_client) {
        (Some(name), _) => Some(name),
        (None, Some(_)) => None,
        (None, None) => Some(&o.game),
    };
    let menu = match menu {
        Some(menu::From::Built(name)) => Some(name),
        _ => None,
    };
    let (mut missing, mut names) = (Vec::new(), Vec::new());
    for name in client.into_iter().chain(menu) {
        if !ae_render::module::wasm_path(name).is_file() {
            missing.push(format!("client/{name}"));
            names.push(name.as_str());
        }
    }
    if sim && o.wasm.is_none() && !ae_sim::build::game_wasm(&o.game).is_file() {
        missing.push(format!("games/{}", o.game));
        names.push(&o.game);
    }
    if missing.is_empty() {
        return Ok(());
    }
    // (The game's name builds its menu too.)
    let own = format!("{}_menu", o.game);
    names.iter_mut().filter(|n| **n == own).for_each(|n| *n = &o.game);
    names.sort_unstable();
    names.dedup();
    Err(not_built(&missing, &names.join(" ")))
}

/// Build Skirmish's three modules, for a test that has the client read them.
#[cfg(test)]
pub fn build_skirmish() {
    static BUILT: std::sync::Once = std::sync::Once::new();
    BUILT.call_once(|| {
        ae_sim::build::game("skirmish").expect("build games/skirmish");
        for name in ["skirmish", "skirmish_menu"] {
            ae_render::module::build(name).expect("build client/skirmish and its menu");
        }
    });
}
