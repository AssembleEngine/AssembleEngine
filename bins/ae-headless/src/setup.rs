//! What a run is built from: the sim module, its content and its map.
//!
//! Content is a stack of mounts ([`ae_vfs`]): the packages named with
//! `--package SPEC|PATH` (repeatable; each with its dependencies, found in
//! the `--packages DIR` libraries or among the engine's own), then `--content DIR` directories on top.
//! The stack decides the rest:
//! * a `module.wasm` in it is the sim module (else `--game NAME` is built);
//! * `defs/*.json` are the catalogue, loaded against the module's schema;
//! * a `map.json` (a map package, `ae_map`) is the map (else `--nav`);
//! * `models/*.aemodel` are the model service's models.
//!
//! The header records the content hash (every visible file, so module,
//! defs and map), the packages by `name@version`, and the map. A replay
//! made from packages finds them again by those names in `--packages`, so
//! it needs no `--package` of its own.

use super::Opts;
use ae_replay::Header;
use ae_services::nav::{Map, NavPlugin};
use ae_services::spatial::SpatialPlugin;
use ae_sim::host::HostPlugin;
use ae_sim::runtime::snapshot::Origin;
use ae_sim::runtime::{Runtime, RuntimeConfig};
use ae_vfs::Vfs;
use anyhow::{Context, Result, bail, ensure};
use std::collections::BTreeMap;
use std::sync::Arc;

/// A package's sim module.
pub const MODULE: &str = "module.wasm";

pub fn map_of(name: &str) -> Result<Map> {
    Ok(match name {
        "water" => Map::WaterCrossing,
        "land" => Map::LandCrossing,
        "coast" => Map::Coast,
        "package" => Map::Loaded,
        other => bail!("unknown map {other}"),
    })
}

/// Mounted content: its hash, packages and catalogue.
pub struct Content {
    pub hash: u128,
    /// `name@version` of each package, in mount order.
    pub packages: Vec<String>,
    pub catalog: Option<Arc<ae_catalog::Catalog>>,
    /// The content's models (`models/*.aemodel`), for the model service
    /// (none without any).
    pub models: Option<ae_services::model::ModelPlugin>,
}

pub struct Setup {
    pub wasm: Vec<u8>,
    pub nav: Option<NavPlugin>,
    pub content: Option<Content>,
}

impl Setup {
    /// From the options, or for a replay from its header (`recorded`): its
    /// packages (unless `--package` names others), map and teams.
    pub fn new(o: &Opts, recorded: Option<&Header>) -> Result<Self> {
        let mut specs = o.packages.clone();
        if specs.is_empty()
            && let Some(p) = recorded.and_then(|h| h.config.get("packages"))
        {
            ensure!(
                !o.package_dirs.is_empty(),
                "the replay was made from packages {p}: name a --packages DIR to find them"
            );
            specs = p.split(',').map(String::from).collect();
        }
        let packages = ae_vfs::resolve_specs(&o.package_dirs, &ae_sim::build::engine_packages(), &specs)?;
        let mut vfs = Vfs::new();
        vfs.mount_packages(&packages);
        for dir in &o.content {
            vfs.mount_dir(dir)?;
        }
        let mounted = !packages.is_empty() || !o.content.is_empty();
        let wasm = if vfs.exists(MODULE) {
            vfs.read(MODULE)?.into()
        } else {
            ensure!(!o.game.is_empty(), "no --game, and no package has a {MODULE}");
            ae_sim::build::built_game(&o.game)?
        };
        let catalog = if vfs.list("defs", "json")?.is_empty() {
            None
        } else {
            let schema = ae_sim::schema::Schema::from_module(&wasm)?;
            Some(Arc::new(
                ae_catalog::Catalog::load(&vfs, "defs", &schema).context("the content's catalogue")?,
            ))
        };
        let teams = match recorded.and_then(|h| h.config.get("teams")) {
            Some(t) => t.parse()?,
            None => o.teams,
        };
        let nav = if vfs.exists(ae_map::MAP_JSON) {
            let map = ae_map::GameMap::load(&vfs)?;
            let terrain = map.to_terrain();
            let props = ae_map::props::Props::load(&vfs, ae_map::props::PROPS_JSON, map.extent())?;
            Some(NavPlugin {
                teams,
                props: props.map(Arc::new),
                ..NavPlugin::loaded(Arc::new(terrain), map.info.starts.clone())
            })
        } else if let Some(h) = recorded {
            match h.config.get("map") {
                Some(m) => {
                    let map = map_of(m)?;
                    ensure!(
                        map != Map::Loaded,
                        "the replay's map came from a package; mount the same packages"
                    );
                    Some(NavPlugin {
                        teams,
                        ..NavPlugin::new(map, h.config["map_cells"].parse()?)
                    })
                }
                None => None,
            }
        } else {
            o.nav.map(|m| NavPlugin {
                teams,
                ..NavPlugin::new(m, o.map_cells)
            })
        };
        let models = Some(ae_services::model::ModelPlugin::from_content(&vfs)?).filter(|m| !m.is_empty());
        let content = if mounted {
            Some(Content {
                hash: vfs.content_hash()?,
                packages: packages
                    .iter()
                    .map(|p| format!("{}@{}", p.manifest.name, p.manifest.version))
                    .collect(),
                catalog,
                models,
            })
        } else {
            None
        };
        Ok(Self { wasm, nav, content })
    }

    /// The content's and the host plugins' configuration.
    fn config(&self) -> BTreeMap<String, String> {
        let mut config = match &self.content {
            Some(c) => Header::content(c.hash, &c.packages),
            None => BTreeMap::new(),
        };
        if let Some(n) = &self.nav {
            config.extend(n.config());
        }
        config
    }

    /// The world's header.
    pub fn header(&self, params: [u64; 2], checkpoint_every: u64) -> Result<Header> {
        Header::of(ae_version::ENGINE, &self.wasm, params, self.config(), checkpoint_every)
    }

    /// What the worlds' snapshots say of them, and are checked against.
    pub fn origin(&self) -> Origin {
        ae_replay::origin(ae_version::ENGINE, self.config())
    }

    /// The host plugins: nav and spatial with a map, the catalogue with
    /// content defs (and data files), the model service with content
    /// models. No channels: what the sim sends to render is dropped.
    pub fn plugins(&self) -> Vec<Arc<dyn HostPlugin>> {
        let mut plugins: Vec<Arc<dyn HostPlugin>> = Vec::new();
        if let Some(n) = &self.nav {
            plugins.push(Arc::new(n.clone()));
            plugins.push(Arc::new(SpatialPlugin::new(n.extent(), 64.0)));
            plugins.push(Arc::new(ae_services::sensors::SensorsPlugin::new(n.extent())));
        }
        if let Some(c) = self.content.as_ref().and_then(|c| c.catalog.clone()) {
            plugins.push(Arc::new(ae_services::catalog::CatalogPlugin::new(c)));
        }
        if let Some(m) = self.content.as_ref().and_then(|c| c.models.clone()) {
            plugins.push(Arc::new(m));
        }
        plugins
    }

    pub fn runtime(&self, workers: usize, range_rows: usize) -> Result<Runtime> {
        let cfg = RuntimeConfig {
            max_workers: workers,
            range_rows,
            ..RuntimeConfig::default()
        };
        let mut rt = Runtime::with_hosts(&self.wasm, cfg, self.plugins())?;
        rt.set_origin(self.origin());
        Ok(rt)
    }
}
