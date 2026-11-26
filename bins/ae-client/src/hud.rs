mod session;

use crate::sim::WidgetView;
use ae_render::window::Click;
use ae_ui::widget::{Compiled, Compiler, Layout, MAX_MODULE_BYTES, Sandbox};
use ae_ui::{Document, Feed};
use anyhow::{Context, Result, ensure};
use session::{Change, Session};
use std::ffi::CString;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

type Stamp = (SystemTime, u64);

#[derive(Clone)]
pub enum Source {
    Demo(PathBuf),
    Game {
        package: PathBuf,
        entry: String,
        directory: bool,
        controller: bool,
    },
}

impl Source {
    pub fn from_game(game: &ae_vfs::Package) -> Option<Self> {
        let controller = game.manifest.ui_controller.is_some();
        let entry = game
            .manifest
            .ui_controller
            .as_ref()
            .or(game.manifest.ui_widget.as_ref())?;
        Some(Self::Game {
            package: game.source.clone(),
            entry: entry.clone(),
            directory: game.source.is_dir(),
            controller,
        })
    }

    fn is_controller(&self) -> bool {
        matches!(self, Self::Game { controller: true, .. })
    }

    fn asset(&self, path: &str) -> Result<Self> {
        ae_vfs::check_ui_module_path(path)?;
        let Self::Game {
            package,
            entry,
            directory,
            ..
        } = self
        else {
            anyhow::bail!("widget has no owning game package");
        };
        ensure!(path != entry, "cannot load the controller as a widget");
        Ok(Self::Game {
            package: package.clone(),
            entry: path.into(),
            directory: *directory,
            controller: false,
        })
    }

    fn watch_path(&self) -> PathBuf {
        match self {
            Self::Demo(path) => path.clone(),
            Self::Game {
                package,
                entry,
                directory: true,
                ..
            } => package.join(entry),
            Self::Game { package, .. } => package.clone(),
        }
    }

    fn stamp(&self) -> Option<Stamp> {
        let meta = self.watch_path().metadata().ok()?;
        Some((meta.modified().ok()?, meta.len()))
    }

    fn read(&self) -> Result<Vec<u8>> {
        match self {
            Self::Demo(path) => read_file(path),
            Self::Game {
                package,
                entry,
                directory: true,
                ..
            } => {
                let root = package.canonicalize()?;
                let file = root.join(entry).canonicalize()?;
                ensure!(
                    file.starts_with(root.join("ui")),
                    "UI module resolves outside its game's ui directory"
                );
                read_file(&file)
            }
            Self::Game { package, entry, .. } => {
                let mut vfs = ae_vfs::Vfs::new();
                vfs.mount_archive(package)?;
                vfs.read_limited(entry, MAX_MODULE_BYTES)
            }
        }
    }

    fn compile(&self, compiler: &Compiler) -> Result<Compiled> {
        self.read()
            .and_then(|bytes| compiler.compile(&bytes))
            .with_context(|| format!("load UI module from {}", self.watch_path().display()))
    }
}

fn read_file(path: &Path) -> Result<Vec<u8>> {
    ensure!(path.is_file(), "UI module is not a regular file: {}", path.display());
    let mut bytes = Vec::new();
    File::open(path)?
        .take(MAX_MODULE_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    Ok(bytes)
}

pub struct Hud {
    source: Source,
    sandbox: Sandbox,
    module: Compiled,
    module_bytes: Vec<u8>,
    session: Option<Session>,
    document: Document,
    fields: Vec<CString>,
    feed: Feed,
    view: Option<WidgetView>,
    extent: [u32; 2],
    watch: Option<Watch>,
    next_event: Instant,
}

struct Watch {
    stamp: Option<Stamp>,
    next: Instant,
}

impl Hud {
    pub fn new(source: Option<&Source>, watch: bool) -> Result<Self> {
        let source = source.cloned().map_or_else(|| build_default().map(Source::Demo), Ok)?;
        let watch = watch.then(|| Watch {
            stamp: source.stamp(),
            next: Instant::now(),
        });
        let sandbox = Sandbox::new()?;
        let module_bytes = source.read()?;
        let module = sandbox.compiler().compile(&module_bytes)?;
        let session = Session::new(&sandbox, &source, &module, None)?;
        let fields = Layout::model_fields();
        let field_refs: Vec<_> = fields.iter().map(|field| field.as_c_str()).collect();
        let mut document = Document::new(&field_refs)?;
        scene(&mut document, &fields, &session, Change::Document)?;
        Ok(Self {
            source,
            sandbox,
            module,
            module_bytes,
            session: Some(session),
            document,
            fields,
            feed: Feed::default(),
            view: None,
            extent: [0; 2],
            watch,
            next_event: Instant::now(),
        })
    }

    pub fn feed(&self) -> Feed {
        self.feed.clone()
    }

    pub fn update(&mut self, extent: [u32; 2], view: Option<WidgetView>) {
        if extent.contains(&0) {
            return;
        }
        let resized = self.extent != extent;
        let changed_observer = self.view.as_ref().map(|view| view.ally) != view.as_ref().map(|view| view.ally);
        let new_tick = self.view.as_ref().map(|view| view.table.tick) != view.as_ref().map(|view| view.table.tick);
        self.extent = extent;
        self.view = view;
        let table = self.table();

        let mut change = Change::None;
        if changed_observer {
            // Drop all Wasm state and the published frame before the new observer is visible.
            self.session = None;
            *self.feed.lock().unwrap_or_else(|poison| poison.into_inner()) = None;
            let candidate = Session::new(&self.sandbox, &self.source, &self.module, table.clone());
            if let Err(error) = candidate.and_then(|session| self.install(session)) {
                report("Game UI could not start for the new observer", &error);
            }
        }

        if let Some(watch) = &mut self.watch
            && Instant::now() >= watch.next
        {
            watch.next = Instant::now() + Duration::from_millis(400);
            let stamp = self.source.stamp();
            if stamp != watch.stamp {
                watch.stamp = stamp;
                match self.reload_root(table.clone()) {
                    Ok(true) => {
                        eprintln!("Game UI reloaded");
                        return;
                    }
                    Ok(false) => {}
                    Err(error) => report("Game UI reload rejected", &error),
                }
            }
            if let Some(session) = &mut self.session {
                change = session.reload_widgets(&self.sandbox, &self.source, &table);
            }
        }

        let live_events = self.watch.is_none() || Instant::now() >= self.next_event;
        if let Some(session) = &mut self.session
            && ((!changed_observer && new_tick) || (live_events && session.has_events()))
        {
            self.next_event = Instant::now() + Duration::from_millis(16);
            change = change.max(session.step(&self.sandbox, &self.source, table, !changed_observer && new_tick, None));
        }
        if resized || change != Change::None {
            self.redraw(change);
        }
    }

    pub fn input(&mut self, cursor: Option<(f32, f32)>, clicks: &mut [Option<Click>]) {
        if self.extent.contains(&0) || self.session.is_none() {
            return;
        }
        let [width, height] = self.extent;
        let pixel = |(x, y): (f32, f32)| [(x * width as f32) as i32, (y * height as f32) as i32];
        let cursor = cursor.map(pixel);
        let hover = self.document.pointer(cursor);
        let table = self.table();
        for entry in clicks {
            let Some(click) = entry.filter(|click| click.button == Click::LEFT) else {
                continue;
            };
            let Some(action) = self.document.click(pixel((click.x, click.y))) else {
                continue;
            };
            let session = self.session.as_mut().unwrap();
            let Some(button) = session.button(action) else { continue };
            *entry = None;
            let change = session.step(&self.sandbox, &self.source, table.clone(), false, Some(button));
            self.redraw(change);
        }
        if self.document.pointer(cursor) || hover {
            self.redraw(Change::None);
        }
    }

    fn table(&self) -> Option<Arc<ae_view::ViewTable>> {
        self.view.as_ref().map(|view| view.table.clone())
    }

    /// A repack that changes only a widget keeps the running controller.
    fn reload_root(&mut self, table: Option<Arc<ae_view::ViewTable>>) -> Result<bool> {
        let bytes = self.source.read()?;
        if self.module_bytes == bytes {
            return Ok(false);
        }
        let module = self.sandbox.compiler().compile(&bytes)?;
        let session = Session::new(&self.sandbox, &self.source, &module, table)?;
        self.install(session)?;
        self.module = module;
        self.module_bytes = bytes;
        Ok(true)
    }

    fn install(&mut self, session: Session) -> Result<()> {
        let result = scene(&mut self.document, &self.fields, &session, Change::Document)
            .and_then(|()| publish(&mut self.document, &self.feed, self.extent));
        if result.is_ok() {
            self.session = Some(session);
        } else if let Some(previous) = &self.session {
            scene(&mut self.document, &self.fields, previous, Change::Document)?;
        }
        result
    }

    fn redraw(&mut self, change: Change) {
        if let Some(session) = &self.session {
            let result = scene(&mut self.document, &self.fields, session, change)
                .and_then(|()| publish(&mut self.document, &self.feed, self.extent));
            if let Err(error) = result {
                report("Game UI render failed", &error);
            }
        }
    }
}

fn scene(document: &mut Document, fields: &[CString], session: &Session, change: Change) -> Result<()> {
    if change == Change::Document {
        let rml = Layout::compose(
            session
                .widgets
                .iter()
                .map(|(&id, widget)| (widget.slot, id, &widget.layout)),
        );
        document.load(&rml)?;
    }
    if change != Change::None {
        for widget in session.widgets.values() {
            let offset = Layout::field_offset(widget.slot);
            for (field, text) in fields[offset..].iter().zip(widget.layout.values()) {
                document.set(field, text)?;
            }
        }
    }
    if change == Change::Document {
        document.reset_atlas()?;
    }
    Ok(())
}

fn report(message: &str, error: &anyhow::Error) {
    // Serialized output and Wasm debug names are controlled by the guest.
    eprintln!("{message}: {}", format!("{error:#}").escape_debug());
}

fn publish(document: &mut Document, feed: &Feed, extent: [u32; 2]) -> Result<()> {
    let frame = Arc::new(document.render(extent)?);
    *feed.lock().unwrap_or_else(|p| p.into_inner()) = Some(frame);
    Ok(())
}

fn build_default() -> Result<PathBuf> {
    Ok(build_examples(&["ae-hud-widget"])?.join("ae_hud_widget.wasm"))
}

fn build_examples(packages: &[&str]) -> Result<PathBuf> {
    // Same toolchain and separate target directory as the built-in render modules.
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let target = root.join("target/ui-widgets");
    let status = Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()))
        .args([
            "build",
            "--release",
            "--locked",
            "--quiet",
            "--target",
            "wasm32-unknown-unknown",
            "--target-dir",
        ])
        .arg(&target)
        .args(packages.iter().flat_map(|&package| ["-p", package]))
        .current_dir(root)
        .env("CARGO_PROFILE_RELEASE_STRIP", "symbols")
        .env_remove("RUSTFLAGS")
        .env_remove("CARGO_ENCODED_RUSTFLAGS")
        .status()
        .context("build default UI widget")?;
    ensure!(status.success(), "default UI widget build failed");
    Ok(target.join("wasm32-unknown-unknown/release"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ae_view::ViewTable;

    #[test]
    #[ignore = "needs the wasm32-unknown-unknown target and installed outline fonts"]
    fn game_controller_routes_clicks_and_messages_between_runtime_widgets() -> Result<()> {
        let examples = build_examples(&["ae-hud-widget", "ae-ui-controller-demo", "ae-ui-details-widget"])?;
        let package = std::env::temp_dir().join(format!("ae-ui-controller-{}", std::process::id()));
        std::fs::create_dir_all(package.join("ui"))?;
        let result = (|| -> Result<()> {
            for (from, to) in [
                ("ae_hud_widget.wasm", "ui/hud.wasm"),
                ("ae_ui_controller_demo.wasm", "ui/controller.wasm"),
                ("ae_ui_details_widget.wasm", "ui/details.wasm"),
            ] {
                std::fs::copy(examples.join(from), package.join(to))?;
            }
            std::fs::write(
                package.join(ae_vfs::MANIFEST),
                r#"{"name":"example","kind":"game","version":"1","ui_controller":"ui/controller.wasm"}"#,
            )?;
            let source = Source::from_game(&ae_vfs::Package::open(&package)?).unwrap();
            assert!(source.asset("ui/../module.wasm").is_err());

            let mut hud = Hud::new(Some(&source), false)?;
            let view = |ally, tick| {
                Some(WidgetView {
                    ally,
                    table: Arc::new(ViewTable {
                        tick,
                        ..ViewTable::default()
                    }),
                })
            };
            hud.update([800, 450], view(0, 17));
            let session = hud.session.as_ref().unwrap();
            assert!(!session.widgets.contains_key(&2));
            assert!(
                session.widgets[&1]
                    .layout
                    .values()
                    .iter()
                    .any(|text| text == "Open match details")
            );

            // Find the native hit targets by their namespaced action IDs.
            click_button(&mut hud, 1, 4, 100)?;
            hud.update([800, 450], view(0, 17));
            let session = hud.session.as_ref().unwrap();
            assert_eq!(session.widgets.len(), 2);
            assert!(
                session.widgets[&2]
                    .layout
                    .values()
                    .iter()
                    .any(|text| text == "Observer view at tick 17")
            );

            click_button(&mut hud, 2, 4, 560)?;
            assert!(!hud.session.as_ref().unwrap().widgets.contains_key(&2));

            click_button(&mut hud, 1, 4, 100)?;
            hud.update([800, 450], view(1, 18));
            assert!(!hud.session.as_ref().unwrap().widgets.contains_key(&2));
            Ok(())
        })();
        std::fs::remove_dir_all(package)?;
        result
    }

    fn click_button(hud: &mut Hud, widget: u32, button: u32, x: i32) -> Result<()> {
        let action = u64::from(widget) << 32 | u64::from(button);
        let y = (0..180)
            .find(|&y| hud.document.click([x, y]) == Some(action))
            .with_context(|| format!("widget {widget} button {button} did not have a native hit target at x={x}"))?;
        let [width, height] = hud.extent;
        let position = ((x as f32 + 0.5) / width as f32, (y as f32 + 0.5) / height as f32);
        let mut clicks = [Some(Click {
            button: Click::LEFT,
            x: position.0,
            y: position.1,
            shift: false,
            ctrl: false,
        })];
        hud.input(Some(position), &mut clicks);
        assert_eq!(clicks, [None]);
        Ok(())
    }
}
