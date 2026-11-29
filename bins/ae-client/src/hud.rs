//! The game's client UI: its documents and styles from the package's `ui/`
//! directory, rendered by RmlUi, and its one UI module, which fills the data
//! models and handles the events the markup raises.

mod build;

use crate::input::{self, Claims, Router, Unclaimed};
use crate::sim::{UiInput, UiView};
use ae_render::window::{Click, WindowEvents};
use ae_ui::module::{MAX_MODULE_BYTES, Module, Sandbox, Screen};
use ae_ui::{Button, Command, Context, Event, Feed, MAX_FILE_BYTES, MouseButton};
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

    /// The package's fonts: `ui/fonts/*.ttf`, `.otf` and `.ttc`, sorted.
    /// Reading one goes through [`Self::read`] and its checks.
    fn fonts(&self) -> Result<Vec<String>> {
        let is_font = |path: &str| {
            path.strip_prefix(FONTS_DIR).is_some_and(|name| {
                !name.contains('/')
                    && Path::new(name)
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| ["ttf", "otf", "ttc"].contains(&e.to_ascii_lowercase().as_str()))
            })
        };
        let in_dir = |root: &Path| -> Result<Vec<String>> {
            let Ok(entries) = std::fs::read_dir(root.join(FONTS_DIR)) else {
                return Ok(Vec::new());
            };
            let mut paths = Vec::new();
            for entry in entries {
                let name = entry?.file_name();
                if let Some(name) = name.to_str() {
                    paths.push(format!("{FONTS_DIR}{name}"));
                }
            }
            Ok(paths)
        };
        let mut paths = match &self.location {
            Location::Directory(package) => in_dir(package)?,
            Location::Archive(package) => ae_vfs::zip::Archive::open(package)?
                .paths()
                .map(str::to_owned)
                .collect(),
            Location::Checkout(build) => in_dir(&build.content)?,
        };
        paths.retain(|path| is_font(path));
        paths.sort();
        Ok(paths)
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

/// Where package fonts live.
const FONTS_DIR: &str = "ui/fonts/";

/// The largest package font.
const MAX_FONT_BYTES: usize = 32 * 1024 * 1024;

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
    /// The hash of the module bytes last started, or tried: a rejected
    /// module left on disk does not stop style edits from reloading.
    module_hash: Option<u64>,
    /// The hash of the font files registered.
    fonts_hash: Option<u64>,
    /// What the module claimed from the world's input.
    claims: Claims,
    camera: Option<Camera>,
    /// The rows' screen positions, for this table, camera and extent.
    screen: Option<(Arc<ae_view::ViewTable>, glam::Mat4, [u32; 2], Screen)>,
    /// Selections for the sim, in order.
    choices: Vec<UiInput>,
}

/// The camera of this frame: world to clip space, and the ground height at
/// a world point, where a unit is taken to stand.
#[derive(Clone)]
pub struct Camera {
    pub matrix: glam::Mat4,
    pub ground: Arc<dyn Fn(f32, f32) -> f32 + Send + Sync>,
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
            module_hash: None,
            fonts_hash: None,
            claims: Claims::default(),
            camera: None,
            screen: None,
            choices: Vec::new(),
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
        self.module_hash = Some(hash(&bytes));
        let compiled = self.sandbox.compiler().compile(&bytes)?;
        let (module, declaration) = self.sandbox.instantiate(&compiled)?;
        ae_ui::validate(&declaration)?;
        self.stop();
        self.context.reset_atlas()?;
        self.sync_fonts();
        self.context.declare(&declaration)?;
        self.module = Some(module);
        self.pending.push(Event::Started);
        if !self.extent.contains(&0) {
            let [width, height] = self.extent;
            self.pending.push(Event::Viewport { width, height });
        }
        if let Some(view) = &self.view {
            self.pending.push(Event::View { tick: view.table.tick });
        }
        self.pump();
        self.dirty = true;
        Ok(())
    }

    /// After a package change: a changed or stopped module starts again and
    /// resets the models; otherwise the open documents reload and the
    /// models keep their values. A rejected module keeps the running one,
    /// whose documents still reload.
    fn reload(&mut self) -> Result<&'static str> {
        let module = self.source.read_module().map(|bytes| hash(&bytes));
        if self.module.is_none() || module.ok() != self.module_hash {
            match self.start() {
                Ok(()) => return Ok("Game UI restarted"),
                Err(error) if self.module.is_none() => return Err(error),
                Err(error) => report("Game UI module rejected", &error),
            }
        }
        self.sync_fonts();
        self.context.reload()?;
        self.dirty = true;
        Ok("Game UI reloaded")
    }

    /// Register the package's fonts when they changed, in place of the ones
    /// registered before. A font that cannot be read or is not a font is
    /// reported and skipped; documents fall back from its family.
    fn sync_fonts(&mut self) {
        let paths = match self.source.fonts() {
            Ok(paths) => paths,
            Err(error) => return report("Game UI fonts could not be listed", &error),
        };
        let fonts: Vec<_> = paths
            .into_iter()
            .map(|path| {
                let bytes = self.source.read(&path, MAX_FONT_BYTES);
                (path, bytes)
            })
            .collect();
        let mut state = DefaultHasher::new();
        for (path, bytes) in &fonts {
            (path, bytes.as_ref().ok()).hash(&mut state);
        }
        if self.fonts_hash == Some(state.finish()) {
            return;
        }
        self.fonts_hash = Some(state.finish());
        if let Err(error) = self.context.clear_fonts() {
            report("Game UI fonts could not be reset", &error);
        }
        for (path, bytes) in fonts {
            if let Err(error) = bytes.and_then(|bytes| self.context.add_font(bytes)) {
                report(&format!("Game UI font {path} was skipped"), &error);
            }
        }
    }

    fn stop(&mut self) {
        self.context.reset();
        self.module = None;
        // A restart ends the module's claims and its claimed presses.
        self.claims = Claims {
            generation: self.claims.generation + 1,
            ..Claims::default()
        };
        self.pending.clear();
        self.dirty = true;
    }

    /// Selections the module made since the last call, for the sim.
    pub fn take_choices(&mut self) -> Vec<UiInput> {
        std::mem::take(&mut self.choices)
    }

    pub fn update(&mut self, extent: [u32; 2], view: Option<UiView>, camera: Option<Camera>) {
        if extent.contains(&0) {
            return;
        }
        self.camera = camera;
        let resized = self.extent != extent;
        let observer = |view: &Option<UiView>| view.as_ref().map(|view| view.ally);
        let tick = |view: &Option<UiView>| view.as_ref().map(|view| view.table.tick);
        let changed_observer = observer(&self.view) != observer(&view);
        let new_tick = tick(&self.view) != tick(&view);
        self.extent = extent;
        self.view = view;
        if resized {
            let [width, height] = extent;
            self.pending.push(Event::Viewport { width, height });
        }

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
                match self.reload() {
                    Ok(done) => eprintln!("{done}"),
                    Err(error) => report("Game UI reload rejected", &error),
                }
            }
        }

        self.pump();
        if resized || self.dirty {
            self.redraw();
        }
    }

    /// Route this batch's input through the UI first; `events` keeps the
    /// world's share.
    pub fn input(&mut self, router: &mut Router, events: &mut WindowEvents) {
        if self.extent.contains(&0) {
            router.route(events, &mut ());
            return;
        }
        let mut panels = Panels {
            context: &mut self.context,
            extent: self.extent,
            dirty: false,
            pending: &mut self.pending,
            dropped: false,
            claims: self.claims,
        };
        router.route(events, &mut panels);
        self.dirty |= panels.dirty;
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
            let screen = self.screen();
            let Some(module) = &mut self.module else { return };
            let commands = match module.update(table, screen, &events) {
                Ok(commands) => commands,
                Err(error) => {
                    report("Game UI module stopped", &error);
                    self.module = None;
                    return;
                }
            };
            for command in commands {
                let command = match command {
                    Command::Claim { buttons, wheel } => {
                        self.claims.buttons = buttons.iter().fold(0, |bits, button| bits | 1 << sdl_button(*button));
                        self.claims.wheel = wheel;
                        continue;
                    }
                    Command::Select { ids } => {
                        // Made against the view the module read.
                        if let Some(view) = &self.view {
                            self.choices.push(UiInput::Choose {
                                epoch: view.epoch,
                                ids: ids.into(),
                            });
                        }
                        continue;
                    }
                    command => command,
                };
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
                        Command::Claim { .. } | Command::Select { .. } => unreachable!("applied above"),
                    };
                    self.pending.push(Event::Failed { action, target });
                }
            }
        }
    }

    /// Where the view's rows stand on the screen through this frame's
    /// camera, at the view's tick; kept while the table, camera and extent
    /// are the same.
    fn screen(&mut self) -> Option<Screen> {
        let (view, camera) = (self.view.as_ref()?, self.camera.as_ref()?);
        let [column_x, column_y] = view.position?;
        if let Some((table, matrix, extent, screen)) = &self.screen
            && Arc::ptr_eq(table, &view.table)
            && *matrix == camera.matrix
            && *extent == self.extent
        {
            return Some(screen.clone());
        }
        let table = &view.table;
        let [width, height] = self.extent.map(|side| side as f32);
        let word = |row: usize, column: usize| {
            (table.mask[row] & (1 << column) != 0).then(|| f32::from_bits(table.columns[column][row]))
        };
        let screen: Screen = (0..table.len())
            .map(|row| {
                let (x, y) = (word(row, column_x)?, word(row, column_y)?);
                let clip = camera.matrix * glam::Vec4::new(x, (camera.ground)(x, y), y, 1.0);
                (clip.w > 0.0).then(|| {
                    [
                        (clip.x / clip.w + 1.0) * 0.5 * width,
                        (clip.y / clip.w + 1.0) * 0.5 * height,
                    ]
                })
            })
            .collect();
        self.screen = Some((table.clone(), camera.matrix, self.extent, screen.clone()));
        Some(screen)
    }

    fn redraw(&mut self) {
        self.dirty = false;
        match self.context.render(self.extent) {
            Ok(frame) => *self.feed.lock().unwrap_or_else(|p| p.into_inner()) = Some(Arc::new(frame)),
            Err(error) => report("Game UI render failed", &error),
        }
    }
}

/// The SDL number of a button, as the router counts them.
fn sdl_button(button: MouseButton) -> u8 {
    match button {
        MouseButton::Left => Click::LEFT,
        MouseButton::Middle => Click::MIDDLE,
        MouseButton::Right => Click::RIGHT,
        MouseButton::X1 => 4,
        MouseButton::X2 => 5,
    }
}

fn hash(bytes: &[u8]) -> u64 {
    let mut state = DefaultHasher::new();
    bytes.hash(&mut state);
    state.finish()
}

fn report(message: &str, error: &anyhow::Error) {
    eprintln!("{message}: {}", format!("{error:#}").escape_debug());
}

/// The game UI's side of the input router: window fractions to drawable
/// pixels, SDL buttons to RmlUi's, and a redraw after anything that may
/// change a style.
struct Panels<'a> {
    context: &'a mut Context,
    extent: [u32; 2],
    dirty: bool,
    /// The module's next events, where unclaimed input joins markup events
    /// in the order they happened.
    pending: &'a mut Vec<Event>,
    dropped: bool,
    claims: Claims,
}

/// Input events in one batch to the module, after coalescing. More are
/// dropped and reported.
const MAX_INPUT_EVENTS: usize = 512;

impl input::Panels for Panels<'_> {
    fn pointer(&mut self, at: Option<(f32, f32)>, mods: u8) {
        let [width, height] = self.extent;
        let at = at.map(|(x, y)| [(x * width as f32) as i32, (y * height as f32) as i32]);
        self.dirty |= self.context.pointer(at, mods);
    }

    fn button(&mut self, button: u8, down: bool, mods: u8) -> bool {
        let button = match button {
            Click::LEFT => Button::Left,
            Click::RIGHT => Button::Right,
            Click::MIDDLE => Button::Middle,
            _ => return false,
        };
        let taken = self.context.button(button, down, mods);
        // Presses and releases move :active and focus.
        self.dirty |= taken || !down;
        taken
    }

    fn wheel(&mut self, dx: f32, dy: f32, mods: u8) -> bool {
        let taken = self.context.wheel([dx, dy], mods);
        self.dirty |= taken;
        taken
    }

    fn key(&mut self, key: u8, down: bool, mods: u8) {
        self.context.key(key, down, mods);
        self.dirty |= self.context.typing();
    }

    fn text(&mut self, text: &str) {
        self.context.text(text);
        self.dirty = true;
    }

    fn typing(&self) -> bool {
        self.context.typing()
    }

    fn claims(&self) -> Claims {
        self.claims
    }

    fn blur(&mut self) {
        self.dirty |= self.context.typing();
        self.context.blur();
    }

    fn unclaimed(&mut self, input: Unclaimed) {
        // Markup events this batch raised so far come first.
        self.pending.extend(self.context.take_events());
        let [width, height] = self.extent.map(|side| side as f32);
        let event = match input {
            Unclaimed::Pointer { x, y, mods } => Event::Pointer {
                x: x * width,
                y: y * height,
                over_ui: self.context.hovering(),
                mods,
            },
            Unclaimed::PointerLeft => Event::PointerLeft,
            Unclaimed::Button {
                button,
                down,
                x,
                y,
                mods,
                click,
            } => Event::Button {
                button: match button {
                    Click::LEFT => MouseButton::Left,
                    Click::MIDDLE => MouseButton::Middle,
                    Click::RIGHT => MouseButton::Right,
                    4 => MouseButton::X1,
                    5 => MouseButton::X2,
                    _ => return,
                },
                down,
                x: x * width,
                y: y * height,
                mods,
                click,
            },
            Unclaimed::Wheel { x, y, dx, dy, mods } => Event::Wheel {
                x: x * width,
                y: y * height,
                dx,
                dy,
                mods,
            },
            Unclaimed::Key {
                key,
                down,
                repeat,
                mods,
            } => Event::Key {
                key,
                down,
                repeat,
                mods,
            },
            Unclaimed::FocusLost => Event::FocusLost,
        };
        if let (Some(last @ Event::Pointer { .. }), Event::Pointer { .. }) = (self.pending.last_mut(), &event) {
            *last = event;
            return;
        }
        let inputs = self.pending.iter().filter(|event| is_input(event)).count();
        if inputs >= MAX_INPUT_EVENTS {
            if !self.dropped {
                eprintln!("Game UI input: more than {MAX_INPUT_EVENTS} events in one batch, the rest dropped");
            }
            self.dropped = true;
            return;
        }
        self.pending.push(event);
    }
}

fn is_input(event: &Event) -> bool {
    matches!(
        event,
        Event::Pointer { .. }
            | Event::PointerLeft
            | Event::Button { .. }
            | Event::Wheel { .. }
            | Event::Key { .. }
            | Event::FocusLost
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use ae_render::window::Input;
    use ae_ui::Value;
    use ae_view::{RowState, ViewTable};

    const INTEL: &str = "ui/intel.rml";
    const HUD: &str = "ui/hud.rml";
    const SELECT: &str = "ui/select.rml";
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
                epoch: 0,
                position: None,
                table: Arc::new(ViewTable {
                    tick,
                    ids: vec![7, 11, 19, 23],
                    state: vec![RowState::Own, RowState::Seen, RowState::Blip, RowState::Ghost],
                    ..ViewTable::default()
                }),
            })
        };
        hud.update([800, 450], view(0, 90), None);
        assert_eq!(value(&hud, "clock"), "00:03");
        assert_eq!(value(&hud, "intel_open"), true);
        assert_eq!(value(&hud, "confirmed_pct"), 50);

        // The world gets clicks outside the panels, never on one.
        assert!(!click_at(&mut hud, [400.0, 400.0]));
        let [x, y, ..] = hud.context.element_rect(HUD, "hud").context("HUD panel")?;
        assert!(click_at(&mut hud, [x + 4.0, y + 4.0]));

        // A wheel turn or a drag that starts on a panel background stays out
        // of the world; over the map both reach it.
        let (panel, map) = (fraction(&hud, [x + 4.0, y + 4.0]), fraction(&hud, [400.0, 400.0]));
        let wheel = |(x, y)| Input::Wheel {
            x,
            y,
            dx: 0.0,
            dy: 1.0,
            mods: 0,
        };
        let drag = |from: (f32, f32), to: (f32, f32)| {
            vec![
                press(Click::RIGHT, true, from),
                Input::Motion {
                    x: to.0,
                    y: to.1,
                    dx: 30.0,
                    dy: 0.0,
                    mods: 0,
                },
                press(Click::RIGHT, false, to),
            ]
        };
        let mut router = Router::default();
        let events = send(&mut hud, &mut router, [vec![wheel(panel)], drag(panel, map)].concat());
        assert_eq!((events.wheel, events.drag, events.clicks), (0.0, (0.0, 0.0), [None; 4]));
        let events = send(&mut hud, &mut router, [vec![wheel(map)], drag(map, panel)].concat());
        assert_eq!((events.wheel, events.drag), (1.0, (30.0, 0.0)));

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
        hud.update([800, 450], view(1, 120), None);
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
                epoch: 0,
                position: None,
                table: Arc::new(many),
            }),
            None,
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
    fn the_module_gets_unclaimed_input_in_pixels_and_in_order() -> Result<()> {
        let _turn = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        let source = Source::from_source_game("skirmish")?.context("Skirmish has no source UI")?;
        let mut hud = Hud::new(&source, false)?;
        // Twice the window's size in pixels, as on a high-density display.
        hud.update([1600, 900], None, None);
        assert_eq!(value(&hud, "intel_open"), true);
        let button = hud.context.element_rect(HUD, "toggle-intel").context("toggle")?;
        let on_button = fraction(&hud, [button[0] + button[2] / 2.0, button[1] + button[3] / 2.0]);
        let map = (0.5, 0.75);
        let motion = |(x, y): (f32, f32)| Input::Motion {
            x,
            y,
            dx: 20.0,
            dy: 0.0,
            mods: 0,
        };
        let key = |down| Input::Key {
            key: ae_ui_sdk::key::letter('i').unwrap(),
            toggle: 0,
            down,
            repeat: false,
            mods: 0,
        };
        let mut events = WindowEvents {
            inputs: vec![
                motion((0.4, 0.7)),
                motion(map),
                press(Click::RIGHT, true, map),
                motion(on_button),
                press(Click::RIGHT, false, on_button),
                press(Click::LEFT, true, on_button),
                press(Click::LEFT, false, on_button),
                key(true),
            ],
            ..WindowEvents::default()
        };
        let mut pending = Vec::new();
        let mut panels = Panels {
            context: &mut hud.context,
            extent: hud.extent,
            dirty: false,
            pending: &mut pending,
            dropped: false,
            claims: Claims::default(),
        };
        Router::default().route(&mut events, &mut panels);
        pending.extend(hud.context.take_events());
        let pointer = |(x, y): (f32, f32), over_ui| Event::Pointer {
            x: x * 1600.0,
            y: y * 900.0,
            over_ui,
            mods: 0,
        };
        let right = |down, (x, y): (f32, f32)| Event::Button {
            button: MouseButton::Right,
            down,
            x: x * 1600.0,
            y: y * 900.0,
            mods: 0,
            click: false,
        };
        assert_eq!(
            pending,
            [
                pointer(map, false),
                right(true, map),
                pointer(on_button, true),
                right(false, on_button),
                Event::Ui {
                    document: HUD.into(),
                    model: "hud".into(),
                    name: "toggle_intel".into(),
                    args: vec![],
                },
                Event::Key {
                    key: ae_ui_sdk::key::letter('i').unwrap(),
                    down: true,
                    repeat: false,
                    mods: 0
                },
            ]
        );

        // Through the module: I toggles the panel, as the button does.
        // (Skirmish has no text field; the router's tests cover one.)
        let mut router = Router::default();
        send(&mut hud, &mut router, vec![key(true), key(false)]);
        assert_eq!(value(&hud, "intel_open"), false);
        send(&mut hud, &mut router, vec![key(true), key(false)]);
        assert_eq!(value(&hud, "intel_open"), true);
        Ok(())
    }

    #[test]
    #[ignore = "needs the wasm32-unknown-unknown target and installed outline fonts"]
    fn skirmish_selects_with_the_left_button_it_claims() -> Result<()> {
        let _turn = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        let source = Source::from_source_game("skirmish")?.context("Skirmish has no source UI")?;
        let mut hud = Hud::new(&source, false)?;
        // A camera that puts world (x, y) at the same drawable pixel at
        // 800×450.
        let camera = Camera {
            matrix: glam::Mat4::from_cols(
                glam::Vec4::new(1.0 / 400.0, 0.0, 0.0, 0.0),
                glam::Vec4::ZERO,
                glam::Vec4::new(0.0, 1.0 / 225.0, 0.0, 0.0),
                glam::Vec4::new(-1.0, -1.0, 0.0, 1.0),
            ),
            ground: Arc::new(|_, _| 0.0),
        };
        let units = [
            (7, RowState::Own, 500.0, 300.0),
            (9, RowState::Own, 520.0, 310.0),
            (11, RowState::Own, 700.0, 400.0),
            (13, RowState::Seen, 510.0, 305.0),
        ];
        let view = |ally| {
            Some(UiView {
                ally,
                epoch: u64::from(ally),
                position: Some([0, 1]),
                table: Arc::new(ViewTable {
                    tick: 30,
                    ids: units.map(|unit| unit.0).into(),
                    state: units.map(|unit| unit.1).into(),
                    mask: vec![0b11; 4],
                    columns: vec![
                        units.map(|unit| f32::to_bits(unit.2)).into(),
                        units.map(|unit| f32::to_bits(unit.3)).into(),
                    ],
                    fields: vec![0, 1],
                }),
            })
        };
        hud.update([800, 450], view(0), Some(camera.clone()));
        let at = |x: f32, y: f32| (x / 800.0, y / 450.0);
        let left = |down, (x, y): (f32, f32), mods| Input::Button {
            button: Click::LEFT,
            down,
            x,
            y,
            mods,
        };
        let moved = |(x, y): (f32, f32)| Input::Motion {
            x,
            y,
            dx: 30.0,
            dy: 30.0,
            mods: 0,
        };
        let chosen = |hud: &mut Hud| -> Vec<Vec<u32>> {
            hud.take_choices()
                .into_iter()
                .map(|choice| match choice {
                    UiInput::Choose { epoch, ids } => {
                        assert_eq!(epoch, 0);
                        ids.to_vec()
                    }
                    _ => unreachable!(),
                })
                .collect()
        };
        let mut router = Router::default();

        // A drag over 7, 9 and the enemy 13 shows the box, then picks the
        // own two; the world gets no click and no drag.
        let events = send(
            &mut hud,
            &mut router,
            vec![
                moved(at(480.0, 290.0)),
                left(true, at(480.0, 290.0), 0),
                moved(at(530.0, 320.0)),
            ],
        );
        assert_eq!(value(&hud, "dragging"), true);
        assert_eq!(
            hud.context.element_rect(SELECT, "drag-box"),
            Some([480.0, 290.0, 50.0, 30.0])
        );
        assert_eq!((events.drag, events.clicks[0]), ((0.0, 0.0), None));
        let events = send(&mut hud, &mut router, vec![left(false, at(530.0, 320.0), 0)]);
        assert!(events.clicks[0].is_none());
        assert_eq!(chosen(&mut hud), [vec![7, 9]]);
        assert_eq!(
            (value(&hud, "dragging"), value(&hud, "selected")),
            (false.into(), 2.into())
        );

        // A click picks the nearest own unit, Shift adds, empty ground clears.
        let click = |hud: &mut Hud, router: &mut Router, (x, y), mods| {
            send(
                hud,
                router,
                vec![left(true, at(x, y), mods), left(false, at(x, y), mods)],
            )
        };
        click(&mut hud, &mut router, (702.0, 398.0), 0);
        click(&mut hud, &mut router, (508.0, 304.0), ae_render::window::mods::SHIFT);
        click(&mut hud, &mut router, (300.0, 420.0), 0);
        assert_eq!(chosen(&mut hud), [vec![11], vec![7, 11], vec![]]);

        // The right button is still the world's: its click orders a move.
        let events = send(
            &mut hud,
            &mut router,
            vec![
                press(Click::RIGHT, true, at(300.0, 380.0)),
                press(Click::RIGHT, false, at(300.0, 380.0)),
            ],
        );
        assert_eq!(events.clicks[0].map(|click| click.button), Some(Click::RIGHT));

        // An observer change restarts the module mid-press: the press ends
        // and its release picks nothing; the new module claims again.
        click(&mut hud, &mut router, (500.0, 300.0), 0);
        send(&mut hud, &mut router, vec![left(true, at(480.0, 290.0), 0)]);
        hud.update([800, 450], view(1), Some(camera));
        assert_eq!(value(&hud, "selected"), 0);
        send(&mut hud, &mut router, vec![left(false, at(530.0, 320.0), 0)]);
        assert_eq!(chosen(&mut hud), [vec![7]]);
        let events = click(&mut hud, &mut router, (520.0, 310.0), 0);
        assert!(events.clicks[0].is_none(), "the new module claims the left button");
        assert_eq!(
            hud.take_choices()
                .iter()
                .map(|choice| matches!(choice, UiInput::Choose { epoch: 1, ids } if ids[..] == [9]))
                .collect::<Vec<_>>(),
            [true]
        );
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
        std::fs::create_dir_all(package.join("ui/images"))?;
        for file in ["hud.rml", "intel.rml", "skirmish.rcss", "images/emblem.png"] {
            std::fs::copy(build.content.join("ui").join(file), package.join("ui").join(file))?;
        }
        // A package font, when the system has one to copy.
        let font = std::fs::read("/usr/share/fonts/TTF/DejaVuSansMono.ttf").ok();
        if let Some(font) = &font {
            std::fs::create_dir_all(package.join("ui/fonts"))?;
            std::fs::write(package.join("ui/fonts/mono.ttf"), font)?;
            std::fs::write(package.join("ui/fonts/notes.txt"), "not a font")?;
        }
        let source = Source::from_game(&ae_vfs::Package::open(&package)?).context("no UI module")?;
        assert_eq!(
            source.fonts()?,
            font.iter().map(|_| "ui/fonts/mono.ttf").collect::<Vec<_>>()
        );
        let mut hud = Hud::new(&source, true)?;
        if let Some(font) = &font {
            assert!(
                hud.context.add_font(font.clone())?.is_empty(),
                "the hud registered the font"
            );
        }
        let view = Some(UiView {
            ally: 0,
            epoch: 0,
            position: None,
            table: Arc::new(ViewTable {
                tick: 60,
                ..ViewTable::default()
            }),
        });
        hud.update([800, 450], view.clone(), None);
        assert!(hud.context.element_rect(HUD, "added").is_none());
        // A value only a click sets: the module would start with it true.
        let intel = hud.context.element_rect(INTEL, "intel").context("intel panel")?;
        click(&mut hud, HUD, "toggle-intel")?;
        assert_eq!(value(&hud, "intel_open"), false);
        let hidden = |hud: &mut Hud| !click_at(hud, [intel[0] + 4.0, intel[1] + 4.0]);
        assert!(hidden(&mut hud));

        let rml = std::fs::read_to_string(package.join("ui/hud.rml"))?;
        let edited = rml.replace("<h1>", "<h1 id=\"added\">");
        assert_ne!(rml, edited);
        std::fs::write(package.join("ui/hud.rml"), edited)?;
        let reload = |hud: &mut Hud| {
            hud.watch.as_mut().unwrap().next = Instant::now();
            hud.update([800, 450], view.clone(), None);
        };
        reload(&mut hud);
        assert!(hud.context.element_rect(HUD, "added").is_some(), "the edit reloaded");
        assert_eq!(value(&hud, "clock"), "00:02");
        assert_eq!(value(&hud, "intel_open"), false, "the models keep their values");
        assert!(hidden(&mut hud), "a hidden document stays hidden");

        // A style edit applies to the open documents.
        let height = |hud: &mut Hud| hud.context.element_rect(HUD, "added").map(|[.., h]| h);
        let style = |extra: &str| -> Result<()> {
            let rcss = std::fs::read_to_string(build.content.join("ui/skirmish.rcss"))?;
            Ok(std::fs::write(package.join("ui/skirmish.rcss"), rcss + extra)?)
        };
        style("#added { height: 77px; }")?;
        reload(&mut hud);
        assert_eq!(height(&mut hud), Some(77.0));
        assert_eq!(value(&hud, "intel_open"), false);

        // A removed font is unregistered, not left beside the others.
        if let Some(font) = &font {
            std::fs::remove_file(package.join("ui/fonts/mono.ttf"))?;
            reload(&mut hud);
            assert!(
                !hud.context.add_font(font.clone())?.is_empty(),
                "the hud dropped the font"
            );
        }

        // A module whose declaration RmlUi would refuse leaves the UI running.
        let bad = r#"{"models":[{"name":"hud","fields":{"ev":"int"}}]}"#;
        let wasm = wat::parse_str(format!(
            r#"(module (memory (export "memory") 1)
                 (data (i32.const 0) "{}")
                 (func (export "ae_ui_version") (result i32) i32.const 4)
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
        assert_eq!(value(&hud, "intel_open"), false);
        // With the rejected module still on disk, a style edit applies.
        style("#added { height: 55px; }")?;
        reload(&mut hud);
        assert!(hud.module.is_some());
        assert_eq!(height(&mut hud), Some(55.0));

        // A changed module starts again and resets the models.
        std::fs::write(package.join("ui/module.wasm"), {
            let mut bytes = std::fs::read(build.output())?;
            // An unknown custom section: the same module, other bytes.
            bytes.extend_from_slice(&[0, 4, 1, b'x', 0, 0]);
            bytes
        })?;
        reload(&mut hud);
        assert_eq!(value(&hud, "intel_open"), true);
        assert!(!hidden(&mut hud));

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

    /// Returns true when the UI took the click: an element was under it.
    /// (Skirmish claims the left button, so a world click is not a sign.)
    fn click_at(hud: &mut Hud, at: [f32; 2]) -> bool {
        let at = fraction(hud, at);
        let mut router = Router::default();
        send(hud, &mut router, vec![motion(at)]);
        let taken = hud.context.hovering();
        let events = send(
            hud,
            &mut router,
            vec![press(Click::LEFT, true, at), press(Click::LEFT, false, at)],
        );
        taken && events.clicks[0].is_none()
    }

    fn motion((x, y): (f32, f32)) -> Input {
        Input::Motion {
            x,
            y,
            dx: 0.0,
            dy: 0.0,
            mods: 0,
        }
    }

    fn send(hud: &mut Hud, router: &mut Router, inputs: Vec<Input>) -> WindowEvents {
        let mut events = WindowEvents {
            inputs,
            ..WindowEvents::default()
        };
        hud.input(router, &mut events);
        events
    }

    fn fraction(hud: &Hud, [x, y]: [f32; 2]) -> (f32, f32) {
        (x / hud.extent[0] as f32, y / hud.extent[1] as f32)
    }

    fn press(button: u8, down: bool, (x, y): (f32, f32)) -> Input {
        Input::Button {
            button,
            down,
            x,
            y,
            mods: 0,
        }
    }
}
