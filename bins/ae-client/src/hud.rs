//! The game's client UI: its documents and styles from the package's `ui/`
//! directory, rendered by RmlUi, and its one UI module, which fills the data
//! models and handles the events the markup raises.

mod build;

use crate::sim::UiView;
use ae_render::window::Click;
use ae_ui::module::{MAX_MODULE_BYTES, Module, Sandbox};
use ae_ui::{Button, Command, Context, Event, Feed, MAX_FILE_BYTES};
use ae_ui_sdk::Action;
use anyhow::{Context as _, Result, ensure};
use std::fs::File;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Where the game's `ui/` files come from.
#[derive(Clone)]
pub struct Source {
    location: Location,
    /// The module's package path, such as `ui/module.wasm`.
    module: String,
}

#[derive(Clone)]
enum Location {
    Directory(PathBuf),
    Archive(PathBuf),
    /// A game in this checkout: documents from its content directory, the
    /// module from Cargo's output.
    Checkout(Arc<build::Build>),
}

impl Source {
    pub fn from_game(game: &ae_vfs::Package) -> Option<Self> {
        Some(Self {
            module: game.manifest.ui_module.clone()?,
            location: if game.source.is_dir() {
                Location::Directory(game.source.clone())
            } else {
                Location::Archive(game.source.clone())
            },
        })
    }

    pub fn from_source_game(name: &str) -> Result<Option<Self>> {
        Ok(build::Build::for_game(name)?.map(|build| Self {
            module: build.module.clone(),
            location: Location::Checkout(Arc::new(build)),
        }))
    }

    /// A file under the package's `ui/` directory, at most `limit` bytes.
    fn read(&self, path: &str, limit: usize) -> Result<Vec<u8>> {
        ae_vfs::check_ui_path(path)?;
        match &self.location {
            Location::Directory(package) => read_under(package, path, limit),
            Location::Archive(package) => {
                let mut vfs = ae_vfs::Vfs::new();
                vfs.mount_archive(package)?;
                vfs.read_limited(path, limit)
            }
            Location::Checkout(build) if path == self.module => read_file(&build.output(), limit),
            Location::Checkout(build) => read_under(&build.content, path, limit),
        }
    }

    fn read_module(&self) -> Result<Vec<u8>> {
        self.read(&self.module, MAX_MODULE_BYTES)
            .with_context(|| format!("read the game UI module {}", self.module))
    }

    /// Changes when the module or any file under `ui/` changes.
    fn stamp(&self) -> u64 {
        let mut hash = DefaultHasher::new();
        match &self.location {
            Location::Directory(package) => stamp_tree(&package.join("ui"), &mut hash),
            Location::Archive(package) => stamp_file(package, &mut hash),
            Location::Checkout(build) => {
                stamp_file(&build.output(), &mut hash);
                stamp_tree(&build.content.join("ui"), &mut hash);
            }
        }
        hash.finish()
    }
}

/// `path` inside `package`, refusing links that leave its `ui/` directory.
fn read_under(package: &Path, path: &str, limit: usize) -> Result<Vec<u8>> {
    let root = package.canonicalize()?.join("ui");
    let file = package
        .join(path)
        .canonicalize()
        .with_context(|| format!("find {path}"))?;
    ensure!(
        file.starts_with(&root),
        "{path} resolves outside the game's ui directory"
    );
    read_file(&file, limit)
}

fn read_file(path: &Path, limit: usize) -> Result<Vec<u8>> {
    ensure!(path.is_file(), "not a regular file: {}", path.display());
    let mut bytes = Vec::new();
    File::open(path)?.take(limit as u64 + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= limit, "{} exceeds {limit} bytes", path.display());
    Ok(bytes)
}

fn stamp_file(path: &Path, hash: &mut DefaultHasher) {
    path.hash(hash);
    if let Ok(meta) = path.metadata() {
        (meta.modified().ok(), meta.len()).hash(hash);
    }
}

fn stamp_tree(dir: &Path, hash: &mut DefaultHasher) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    let mut paths: Vec<_> = entries.flatten().map(|entry| entry.path()).collect();
    paths.sort();
    for path in paths {
        if path.is_dir() {
            stamp_tree(&path, hash);
        } else {
            stamp_file(&path, hash);
        }
    }
}

pub struct Hud {
    source: Source,
    sandbox: Sandbox,
    module: Option<Module>,
    /// Events for the module's next update, in order.
    pending: Vec<Event>,
    context: Context,
    feed: Feed,
    view: Option<UiView>,
    extent: [u32; 2],
    watch: Option<Watch>,
    dirty: bool,
}

struct Watch {
    stamp: u64,
    next: Instant,
}

/// Rounds of module updates per frame. Events a command raises, such as a
/// refused command, wait for the next frame after this many.
const ROUNDS: usize = 4;

impl Hud {
    pub fn new(source: &Source, watch: bool) -> Result<Self> {
        if let Location::Checkout(build) = &source.location {
            build.run()?;
        }
        let files = source.clone();
        let context = Context::new(Box::new(move |path| files.read(path, MAX_FILE_BYTES)))?;
        let mut hud = Self {
            source: source.clone(),
            sandbox: Sandbox::new()?,
            module: None,
            pending: Vec::new(),
            context,
            feed: Feed::default(),
            view: None,
            extent: [0; 2],
            watch: watch.then(|| Watch {
                stamp: source.stamp(),
                next: Instant::now(),
            }),
            dirty: false,
        };
        hud.start()?;
        Ok(hud)
    }

    pub fn feed(&self) -> Feed {
        self.feed.clone()
    }

    /// Start the module again from its declaration. A module that does not
    /// compile or declare keeps the running UI.
    fn start(&mut self) -> Result<()> {
        let bytes = self.source.read_module()?;
        let compiled = self.sandbox.compiler().compile(&bytes)?;
        let (module, declaration) = self.sandbox.instantiate(&compiled)?;
        ae_ui::validate(&declaration)?;
        self.stop();
        self.context.reset_atlas()?;
        self.context.declare(&declaration)?;
        self.module = Some(module);
        self.pending.push(Event::Started);
        if let Some(view) = &self.view {
            self.pending.push(Event::View { tick: view.table.tick });
        }
        self.pump();
        self.dirty = true;
        Ok(())
    }

    fn stop(&mut self) {
        self.context.reset();
        self.module = None;
        self.pending.clear();
        self.dirty = true;
    }

    pub fn update(&mut self, extent: [u32; 2], view: Option<UiView>) {
        if extent.contains(&0) {
            return;
        }
        let resized = self.extent != extent;
        let observer = |view: &Option<UiView>| view.as_ref().map(|view| view.ally);
        let tick = |view: &Option<UiView>| view.as_ref().map(|view| view.table.tick);
        let changed_observer = observer(&self.view) != observer(&view);
        let new_tick = tick(&self.view) != tick(&view);
        self.extent = extent;
        self.view = view;

        if changed_observer {
            // Drop all module state and the published frame before the new
            // observer's view reaches the UI.
            self.stop();
            *self.feed.lock().unwrap_or_else(|poison| poison.into_inner()) = None;
            if let Err(error) = self.start() {
                report("Game UI could not start for the new observer", &error);
            }
        } else if new_tick && let Some(view) = &self.view {
            self.pending.push(Event::View { tick: view.table.tick });
        }

        if let Some(watch) = &mut self.watch
            && Instant::now() >= watch.next
        {
            watch.next = Instant::now() + Duration::from_millis(400);
            let stamp = self.source.stamp();
            if stamp != watch.stamp {
                watch.stamp = stamp;
                match self.start() {
                    Ok(()) => eprintln!("Game UI reloaded"),
                    Err(error) => report("Game UI reload rejected", &error),
                }
            }
        }

        self.pump();
        if resized || self.dirty {
            self.redraw();
        }
    }

    /// Hover and completed clicks. A click an element takes is removed from
    /// `clicks`, so the world never sees it.
    pub fn input(&mut self, cursor: Option<(f32, f32)>, clicks: &mut [Option<Click>]) {
        if self.extent.contains(&0) {
            return;
        }
        let [width, height] = self.extent;
        let pixel = |(x, y): (f32, f32)| [(x * width as f32) as i32, (y * height as f32) as i32];
        let cursor = cursor.map(pixel);
        let mut hover = self.context.pointer(cursor);
        for entry in clicks {
            let Some(click) = *entry else { continue };
            let button = match click.button {
                Click::LEFT => Button::Left,
                Click::RIGHT => Button::Right,
                2 => Button::Middle,
                _ => continue,
            };
            if self.context.click(pixel((click.x, click.y)), button) {
                *entry = None;
                self.dirty = true;
            }
        }
        hover |= self.context.pointer(cursor);
        self.dirty |= hover;
        self.pump();
        if self.dirty {
            self.redraw();
        }
    }

    /// Deliver pending and markup events to the module and apply its commands.
    fn pump(&mut self) {
        for _ in 0..ROUNDS {
            let mut events = std::mem::take(&mut self.pending);
            events.extend(self.context.take_events());
            if events.is_empty() {
                return;
            }
            let table = self.view.as_ref().map(|view| view.table.clone());
            let Some(module) = &mut self.module else { return };
            let commands = match module.update(table, &events) {
                Ok(commands) => commands,
                Err(error) => {
                    report("Game UI module stopped", &error);
                    self.module = None;
                    return;
                }
            };
            for command in commands {
                let result = self.context.apply(&command);
                self.dirty |= result.as_ref().is_ok_and(|changed| *changed);
                if let Err(error) = result {
                    report("Game UI command refused", &error);
                    let (action, target) = match command {
                        Command::Open { document } => (Action::Open, document),
                        Command::Close { document } => (Action::Close, document),
                        Command::Show { document } => (Action::Show, document),
                        Command::Hide { document } => (Action::Hide, document),
                        Command::Set { model, field, .. } => (Action::Set, format!("{model}.{field}")),
                    };
                    self.pending.push(Event::Failed { action, target });
                }
            }
        }
    }

    fn redraw(&mut self) {
        self.dirty = false;
        match self.context.render(self.extent) {
            Ok(frame) => *self.feed.lock().unwrap_or_else(|p| p.into_inner()) = Some(Arc::new(frame)),
            Err(error) => report("Game UI render failed", &error),
        }
    }
}

fn report(message: &str, error: &anyhow::Error) {
    eprintln!("{message}: {}", format!("{error:#}").escape_debug());
}

#[cfg(test)]
mod tests {
    use super::*;
    use ae_ui::Value;
    use ae_view::{RowState, ViewTable};

    const INTEL: &str = "ui/intel.rml";
    const HUD: &str = "ui/hud.rml";
    /// RmlUi allows one context per process; tests take turns.
    static RUNTIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    #[ignore = "needs the wasm32-unknown-unknown target and installed outline fonts"]
    fn skirmish_ui_binds_the_view_and_handles_markup_events() -> Result<()> {
        let _turn = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        let source = Source::from_source_game("skirmish")?.context("Skirmish has no source UI")?;
        for outside in ["ui/../module.wasm", "defs/units.json", "/etc/passwd"] {
            assert!(source.read(outside, 1024).is_err(), "{outside}");
        }

        let mut hud = Hud::new(&source, false)?;
        let view = |ally, tick| {
            Some(UiView {
                ally,
                table: Arc::new(ViewTable {
                    tick,
                    ids: vec![7, 11, 19, 23],
                    state: vec![RowState::Own, RowState::Seen, RowState::Blip, RowState::Ghost],
                    ..ViewTable::default()
                }),
            })
        };
        hud.update([800, 450], view(0, 90));
        assert_eq!(value(&hud, "clock"), "00:03");
        assert_eq!(value(&hud, "intel_open"), true);
        assert_eq!(value(&hud, "confirmed_pct"), 50);

        // The world gets clicks outside the panels, never on one.
        assert!(!click_at(&mut hud, [400.0, 400.0]));
        let [x, y, ..] = hud.context.element_rect(HUD, "hud").context("HUD panel")?;
        assert!(click_at(&mut hud, [x + 4.0, y + 4.0]));

        click(&mut hud, INTEL, "tab-roster")?;
        assert_eq!(value(&hud, "tab"), "roster");
        assert_eq!(value(&hud, "roster")[0]["status"], "Friendly");
        click(&mut hud, INTEL, "filter")?;
        click(&mut hud, INTEL, "filter")?;
        assert_eq!(value(&hud, "filter"), "Opposition");
        assert_eq!(value(&hud, "matches"), 3);
        click(&mut hud, INTEL, "tab-sensors")?;
        assert_eq!(value(&hud, "tab"), "sensors");

        let [x, y, w, h] = hud.context.element_rect(INTEL, "intel").context("intel panel")?;
        click(&mut hud, INTEL, "close-intel")?;
        assert_eq!(value(&hud, "intel_open"), false);
        // A hidden document takes no clicks: the world under it gets them.
        assert!(!click_at(&mut hud, [x + w / 2.0, y + h / 2.0]));
        click(&mut hud, HUD, "toggle-intel")?;
        assert_eq!(value(&hud, "intel_open"), true);
        click(&mut hud, INTEL, "tab-roster")?;

        // A new observer starts the module again from its declaration.
        hud.update([800, 450], view(1, 120));
        assert_eq!(value(&hud, "clock"), "00:04");
        assert_eq!(value(&hud, "tab"), "sensors");

        // Numbers in markup calls, such as page(1), reach the module as integers.
        let many = ViewTable {
            tick: 150,
            ids: (1..=12).collect(),
            state: vec![RowState::Own; 12],
            ..ViewTable::default()
        };
        hud.update(
            [800, 450],
            Some(UiView {
                ally: 1,
                table: Arc::new(many),
            }),
        );
        click(&mut hud, INTEL, "tab-roster")?;
        assert_eq!(value(&hud, "page_label"), "1–8 of 12");
        click(&mut hud, INTEL, "next")?;
        assert_eq!(value(&hud, "page_label"), "9–12 of 12");
        assert_eq!(value(&hud, "roster")[0]["id"], 9);
        Ok(())
    }

    #[test]
    #[ignore = "needs the wasm32-unknown-unknown target and installed outline fonts"]
    fn package_edits_reload_and_a_bad_declaration_keeps_the_running_ui() -> Result<()> {
        let _turn = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        // Build Skirmish's module, then run it from a package directory.
        let built = Source::from_source_game("skirmish")?.context("Skirmish has no source UI")?;
        let Location::Checkout(build) = &built.location else {
            unreachable!()
        };
        build.run()?;
        let package = std::env::temp_dir().join(format!("ae-client-ui-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&package);
        std::fs::create_dir_all(package.join("ui"))?;
        std::fs::write(
            package.join(ae_vfs::MANIFEST),
            r#"{"name":"reload","version":"1","kind":"game","ui_module":"ui/module.wasm"}"#,
        )?;
        std::fs::copy(build.output(), package.join("ui/module.wasm"))?;
        for file in ["hud.rml", "intel.rml", "skirmish.rcss"] {
            std::fs::copy(build.content.join("ui").join(file), package.join("ui").join(file))?;
        }
        let source = Source::from_game(&ae_vfs::Package::open(&package)?).context("no UI module")?;
        let mut hud = Hud::new(&source, true)?;
        let view = Some(UiView {
            ally: 0,
            table: Arc::new(ViewTable {
                tick: 60,
                ..ViewTable::default()
            }),
        });
        hud.update([800, 450], view.clone());
        assert!(hud.context.element_rect(HUD, "added").is_none());

        let rml = std::fs::read_to_string(package.join("ui/hud.rml"))?;
        let edited = rml.replace("<h1>Skirmish</h1>", "<h1 id=\"added\">Edited</h1>");
        assert_ne!(rml, edited);
        std::fs::write(package.join("ui/hud.rml"), edited)?;
        let reload = |hud: &mut Hud| {
            hud.watch.as_mut().unwrap().next = Instant::now();
            hud.update([800, 450], view.clone());
        };
        reload(&mut hud);
        assert!(hud.context.element_rect(HUD, "added").is_some(), "the edit reloaded");
        assert_eq!(value(&hud, "clock"), "00:02");

        // A module whose declaration RmlUi would refuse leaves the UI running.
        let bad = r#"{"models":[{"name":"hud","fields":{"ev":"int"}}]}"#;
        let wasm = wat::parse_str(format!(
            r#"(module (memory (export "memory") 1)
                 (data (i32.const 0) "{}")
                 (func (export "ae_ui_version") (result i32) i32.const 2)
                 (func (export "ae_ui_init") (result i64) i64.const {})
                 (func (export "ae_ui_update") (result i64) i64.const {}))"#,
            bad.replace('"', "\\22"),
            (bad.len() as u64) << 32,
            (2u64 << 32) | 1024,
        ))?;
        std::fs::write(package.join("ui/module.wasm"), wasm)?;
        reload(&mut hud);
        assert!(hud.module.is_some());
        assert!(hud.context.element_rect(HUD, "added").is_some());
        assert_eq!(value(&hud, "clock"), "00:02");

        std::fs::remove_dir_all(&package)?;
        Ok(())
    }

    fn value(hud: &Hud, field: &str) -> Value {
        hud.context.get("hud", field).unwrap_or(Value::Null)
    }

    fn click(hud: &mut Hud, document: &str, id: &str) -> Result<()> {
        let [x, y, w, h] = hud
            .context
            .element_rect(document, id)
            .with_context(|| format!("no element {id} in {document}"))?;
        ensure!(click_at(hud, [x + w / 2.0, y + h / 2.0]), "{id} did not take the click");
        Ok(())
    }

    /// Returns true when the UI took the click.
    fn click_at(hud: &mut Hud, [x, y]: [f32; 2]) -> bool {
        let [width, height] = hud.extent;
        let position = (x / width as f32, y / height as f32);
        let mut clicks = [Some(Click {
            button: Click::LEFT,
            x: position.0,
            y: position.1,
            shift: false,
            ctrl: false,
        })];
        hud.input(Some(position), &mut clicks);
        clicks[0].is_none()
    }
}
