//! The game's HUD: its documents and styles from the package's `ui/`
//! directory, laid out and drawn by the engine's RmlUi, and the UI half of
//! the game's client module, which fills the data models and handles the
//! events the markup raises. It runs in the client step on the render
//! thread ([`crate::play`]), on the same module instance as the scene.

use crate::input::{self, Claims, Router, Unclaimed};
use crate::sim::UiView;
use ae_render::scene::ModuleUi;
use ae_render::window::{Click, CursorSheet, WindowEvents};
use ae_ui::module::{Grounder, Projector};
use ae_ui::{Button, Command, Context, Event, Frame, MAX_FILE_BYTES, MouseButton};
use ae_ui_sdk::{Action, Cursor, Player};
use anyhow::{Context as _, Result, ensure};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Where the game's `ui/` files come from: a package directory or
/// archive, or a game's content directory in this checkout.
#[derive(Clone)]
pub enum Source {
    Directory(PathBuf),
    Archive(Arc<Packed>),
}

/// A package archive, opened again when its file changes ([`Hud::new`]'s
/// `watch`).
pub struct Packed {
    file: PathBuf,
    /// As it was when `stamp` was its file's.
    opened: Mutex<(u64, ae_vfs::Archive)>,
}

impl Packed {
    fn archive(&self) -> Result<ae_vfs::Archive> {
        let mut opened = self.opened.lock().unwrap_or_else(|p| p.into_inner());
        let stamp = stamp_of(&self.file);
        if opened.0 != stamp {
            *opened = (stamp, ae_vfs::Archive::open(&self.file)?);
        }
        Ok(opened.1.clone())
    }
}

impl Source {
    /// A packaged game's, when it has a client module.
    pub fn from_game(game: &ae_vfs::Package) -> Option<Self> {
        game.manifest.client_module.as_ref()?;
        let file = game.source.clone();
        Some(match game.archive() {
            None => Self::Directory(file),
            Some(archive) => Self::Archive(Arc::new(Packed {
                opened: Mutex::new((stamp_of(&file), archive.clone())),
                file,
            })),
        })
    }

    /// A game in this checkout (`games/<name>/content`), when it has a
    /// `ui/` directory.
    pub fn from_source_game(name: &str) -> Option<Self> {
        let valid = !name.is_empty()
            && name
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || b"-_".contains(&byte));
        let content = ae_sim::build::repo_root().join("games").join(name).join("content");
        (valid && content.join("ui").is_dir()).then_some(Self::Directory(content))
    }

    /// A file under the package's `ui/` directory, at most `limit` bytes.
    fn read(&self, path: &str, limit: usize) -> Result<Vec<u8>> {
        ae_vfs::check_ui_path(path)?;
        match self {
            Self::Directory(package) => read_under(package, path, limit),
            Self::Archive(package) => {
                let mut vfs = ae_vfs::Vfs::new();
                vfs.mount_opened(package.archive()?);
                Ok(vfs.read_limited(path, limit)?.into())
            }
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
        let mut paths = match self {
            Self::Directory(package) => {
                let Ok(entries) = std::fs::read_dir(package.join(FONTS_DIR)) else {
                    return Ok(Vec::new());
                };
                let mut paths = Vec::new();
                for entry in entries {
                    let name = entry?.file_name();
                    if let Some(name) = name.to_str() {
                        paths.push(format!("{FONTS_DIR}{name}"));
                    }
                }
                paths
            }
            Self::Archive(package) => package.archive()?.paths().map(str::to_owned).collect(),
        };
        paths.retain(|path| is_font(path));
        paths.sort();
        Ok(paths)
    }

    /// Changes when any file under `ui/` changes.
    fn stamp(&self) -> u64 {
        match self {
            Self::Directory(package) => {
                let mut hash = DefaultHasher::new();
                stamp_tree(&package.join("ui"), &mut hash);
                hash.finish()
            }
            Self::Archive(package) => stamp_of(&package.file),
        }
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

/// Changes when the file at `path` does.
fn stamp_of(path: &Path) -> u64 {
    let mut hash = DefaultHasher::new();
    stamp_file(path, &mut hash);
    hash.finish()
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

/// Writes a content file's text: the file's path in the content, the text.
pub type Saver = Box<dyn Fn(&str, &str) -> Result<()> + Send>;

/// Pictures for the documents that are not in the package (the maps'), by path.
pub type Pictures = Arc<Mutex<HashMap<String, Vec<u8>>>>;

pub struct Hud {
    source: Source,
    pictures: Pictures,
    /// The settings that were given another value in this match, for a module
    /// that starts again.
    given: BTreeMap<String, String>,
    /// The module load the UI was started for, while its UI runs (a call
    /// that fails stops it until the next load).
    started: Option<u64>,
    /// The last load tried, started or not.
    tried: Option<u64>,
    /// Events for the module's next update, in order.
    pending: Vec<Event>,
    context: Context,
    view: Option<UiView>,
    /// A network game's players, as the module last heard.
    players: Arc<[Player]>,
    extent: [u32; 2],
    /// The desktop's scale: what is set, and what the module last heard.
    desktop: f32,
    told_desktop: f32,
    watch: Option<Watch>,
    dirty: bool,
    /// The hash of the font files registered.
    fonts_hash: Option<u64>,
    /// What the module claimed from the world's input.
    claims: Claims,
    camera: Option<Camera>,
    /// The module's selection, by sim entity, and the observer epoch it was
    /// made in: the client's alone (the sim never sees it).
    selection: (u64, Arc<[u64]>),
    /// The command records the module sent for the sim, each with the
    /// observer epoch it was made in: (epoch, stream, records).
    sent: Vec<(u64, u64, Vec<u8>)>,
    /// The pointer image the module asked for, and those read so far.
    cursor: Option<Cursor>,
    cursors: HashMap<Cursor, Arc<CursorSheet>>,
    /// The module said that the player leaves.
    leaves: bool,
    /// The module said that the player wants a rematch.
    rematch: bool,
    /// The camera's distance the module asked for.
    zoom: Option<(f32, Option<[f32; 2]>)>,
    /// Writes a content file for the module (an editor's).
    saver: Option<Saver>,
    /// Selections the module made, in order (for tests).
    #[cfg(test)]
    choices: Vec<(u64, Arc<[u64]>)>,
    /// What the module asked of the client around it, in order: the menu,
    /// the settings, a match, the end.
    asks: Vec<Command>,
    /// The pointer image shown now.
    sheet: Option<Arc<CursorSheet>>,
    /// A new frame for the tail.
    frame: Option<Arc<Frame>>,
    /// The frame drawn last.
    last: Option<Arc<Frame>>,
}

/// The camera of this frame: world to clip space, and the ground height at
/// a world point, where a unit is taken to stand.
#[derive(Clone)]
pub struct Camera {
    pub matrix: glam::Mat4,
    pub ground: Arc<dyn Fn(f32, f32) -> f32 + Send + Sync>,
    /// The map's size, world units.
    pub extent: glam::Vec2,
}

struct Watch {
    stamp: u64,
    next: Instant,
}

/// Rounds of module updates per frame. Events a command raises, such as a
/// refused command, wait for the next frame after this many.
const ROUNDS: usize = 4;

impl Hud {
    /// The HUD over `source`'s documents; its RmlUi context is this
    /// thread's. `watch` reloads documents, styles and fonts on a change.
    pub fn new(source: &Source, watch: bool) -> Result<Self> {
        let files = source.clone();
        let pictures = Pictures::default();
        let more = pictures.clone();
        let read = move |path: &str| match more.lock().unwrap_or_else(|p| p.into_inner()).get(path) {
            Some(bytes) => Ok(bytes.clone()),
            None => files.read(path, MAX_FILE_BYTES),
        };
        let context = Context::new(Box::new(read))?;
        Ok(Self::over(context, source, watch, None, pictures))
    }

    /// Another module's UI from the same documents, drawn over this one
    /// ([`stacked`]).
    pub fn beside(&self, watch: bool) -> Result<Self> {
        let context = self.context.beside()?;
        Ok(Self::over(
            context,
            &self.source,
            watch,
            self.fonts_hash,
            self.pictures.clone(),
        ))
    }

    /// Give the documents a picture at `path` (`ui/...`).
    pub fn add_picture(&self, path: String, bytes: Vec<u8>) {
        let mut pictures = self.pictures.lock().unwrap_or_else(|p| p.into_inner());
        pictures.insert(path, bytes);
    }

    fn over(context: Context, source: &Source, watch: bool, fonts_hash: Option<u64>, pictures: Pictures) -> Self {
        Self {
            source: source.clone(),
            pictures,
            given: BTreeMap::new(),
            started: None,
            tried: None,
            pending: Vec::new(),
            context,
            view: None,
            players: Arc::from([]),
            extent: [0; 2],
            desktop: 1.0,
            told_desktop: 1.0,
            watch: watch.then(|| Watch {
                stamp: source.stamp(),
                next: Instant::now(),
            }),
            dirty: false,
            fonts_hash,
            claims: Claims::default(),
            camera: None,
            selection: (0, Arc::from([])),
            sent: Vec::new(),
            cursor: None,
            cursors: HashMap::new(),
            leaves: false,
            rematch: false,
            zoom: None,
            saver: None,
            #[cfg(test)]
            choices: Vec::new(),
            asks: Vec::new(),
            sheet: None,
            frame: None,
            last: None,
        }
    }

    /// The module load the UI was last started for, or tried to be.
    pub fn tried(&self) -> Option<u64> {
        self.tried
    }

    /// An element of a document, `[x, y, width, height]` in pixels.
    #[cfg(test)]
    pub fn rect(&mut self, document: &str, id: &str) -> Option<[f32; 4]> {
        self.context.element_rect(document, id)
    }

    /// The middle of an element of a document, in fractions of the window.
    #[cfg(test)]
    pub fn middle(&mut self, document: &str, id: &str) -> Option<(f32, f32)> {
        let [x, y, w, h] = self.rect(document, id)?;
        let [width, height] = self.extent.map(|side| side as f32);
        Some(((x + w * 0.5) / width, (y + h * 0.5) / height))
    }

    /// Whether the module's UI runs.
    pub fn running(&self) -> bool {
        self.started.is_some()
    }

    /// A setting the module takes at once has another value; `tell` it so (it
    /// asked for none itself).
    pub fn give(&mut self, setting: String, value: String, tell: bool) {
        self.given.insert(setting.clone(), value.clone());
        if tell {
            self.tell(Event::Configured { setting, value });
        }
    }

    /// Tell the module something at its next update.
    pub fn tell(&mut self, event: Event) {
        self.pending.push(event);
    }

    /// What the module asked of the client since the last call, in order.
    pub fn take_asks(&mut self) -> Vec<Command> {
        std::mem::take(&mut self.asks)
    }

    /// The pointer image it shows.
    pub fn cursor(&self) -> Option<Arc<CursorSheet>> {
        self.sheet.clone()
    }

    /// Its frame as it is now, laid out for the glyph atlas there is now
    /// (another UI beside it may have started that over).
    pub fn current(&mut self) -> Option<Arc<Frame>> {
        if self.last.as_ref().is_some_and(|f| f.glyphs != self.context.glyphs()) {
            self.redraw();
        }
        self.last.clone()
    }

    /// The module's selection and the observer epoch it was made in.
    #[cfg(test)]
    pub fn selection(&self) -> (u64, Arc<[u64]>) {
        self.selection.clone()
    }

    /// The command records the module sent since the last call, in order:
    /// (observer epoch, stream, records).
    pub fn take_sent(&mut self) -> Vec<(u64, u64, Vec<u8>)> {
        std::mem::take(&mut self.sent)
    }

    /// Show the pointer as `cursor` from now on.
    fn set_cursor(&mut self, cursor: Option<Cursor>) {
        let sheet = cursor.as_ref().and_then(|c| {
            if let Some(sheet) = self.cursors.get(c) {
                return Some(sheet.clone());
            }
            match self.source.read(&c.image, MAX_FILE_BYTES) {
                Ok(png) => {
                    let sheet = Arc::new(CursorSheet {
                        png,
                        frames: c.frames,
                        frame_ms: c.frame_ms,
                        size: c.size,
                        hot: c.hot,
                    });
                    self.cursors.insert(c.clone(), sheet.clone());
                    Some(sheet)
                }
                Err(error) => {
                    report("Game UI cursor could not be read", &error);
                    None
                }
            }
        });
        self.cursor = cursor;
        self.sheet = sheet;
    }

    /// Whether the player left since the last call.
    pub fn take_leave(&mut self) -> bool {
        std::mem::take(&mut self.leaves)
    }

    /// Let the module save content files (`Command::Save`), through `saver`.
    pub fn set_saver(&mut self, saver: Saver) {
        self.saver = Some(saver);
    }

    /// The camera's distance the module asked for since the last call, and what
    /// it is to look at (x, z).
    pub fn take_zoom(&mut self) -> Option<(f32, Option<[f32; 2]>)> {
        self.zoom.take()
    }

    /// Whether the player asked for a rematch since the last call.
    pub fn take_rematch(&mut self) -> bool {
        std::mem::take(&mut self.rematch)
    }

    /// A frame drawn since the last call.
    pub fn take_frame(&mut self) -> Option<Arc<Frame>> {
        self.frame.take()
    }

    /// Start the UI from the module's declaration: a module with no UI, or
    /// one that does not declare, leaves the UI stopped.
    fn start(&mut self, module: &mut ModuleUi<'_>) -> Result<()> {
        self.tried = Some(module.generation());
        self.stop();
        let Some(declaration) = module.init()? else {
            return Ok(());
        };
        ae_ui::validate(&declaration)?;
        self.context.reset_atlas()?;
        self.sync_fonts();
        self.context.declare(&declaration)?;
        self.started = Some(module.generation());
        self.pending.push(Event::Started);
        if !self.extent.contains(&0) {
            self.pending.push(self.viewport());
        }
        for (setting, value) in self.given.clone() {
            self.pending.push(Event::Configured { setting, value });
        }
        if let Some(view) = &self.view {
            self.pending.push(Event::Observer { ally: view.ally });
            self.pending.push(Event::View { tick: view.tick });
        }
        if !self.players.is_empty() {
            self.pending.push(Event::Players {
                players: self.players.to_vec(),
            });
        }
        self.dirty = true;
        Ok(())
    }

    /// How a network game's players do now, for the next update.
    pub fn set_players(&mut self, players: &Arc<[Player]>) {
        if self.players != *players {
            self.players = players.clone();
            self.pending.push(Event::Players {
                players: players.to_vec(),
            });
        }
    }

    /// After a package change: the open documents reload and the models
    /// keep their values.
    fn reload(&mut self) -> Result<()> {
        self.sync_fonts();
        self.cursors.clear();
        if let Some(cursor) = self.cursor.take() {
            self.set_cursor(Some(cursor));
        }
        self.context.reload()?;
        self.dirty = true;
        Ok(())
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
        self.started = None;
        if self.cursor.is_some() {
            self.set_cursor(None);
        }
        // A restart ends the module's claims and its claimed presses.
        self.claims = Claims {
            generation: self.claims.generation + 1,
            ..Claims::default()
        };
        self.pending.clear();
        self.selection = (self.selection.0, Arc::from([]));
        self.dirty = true;
    }

    /// The desktop's scale setting ([`Event::Viewport`]), from the next
    /// update on.
    pub fn set_desktop(&mut self, scale: f32) {
        self.desktop = scale;
    }

    fn viewport(&self) -> Event {
        let [width, height] = self.extent;
        Event::Viewport {
            width,
            height,
            desktop: self.desktop,
        }
    }

    /// The frame's view, camera and extent: a new module load starts the
    /// UI again, a new observer and a new tick are events, a package change
    /// reloads the documents.
    pub fn update(
        &mut self,
        module: &mut ModuleUi<'_>,
        extent: [u32; 2],
        view: Option<UiView>,
        camera: Option<Camera>,
    ) {
        if extent.contains(&0) {
            return;
        }
        self.camera = camera;
        let resized = self.extent != extent || self.told_desktop != self.desktop;
        let observer = |view: &Option<UiView>| view.as_ref().map(|view| view.ally);
        let tick = |view: &Option<UiView>| view.as_ref().map(|view| view.tick);
        let changed_observer = observer(&self.view) != observer(&view);
        let new_tick = tick(&self.view) != tick(&view);
        self.extent = extent;
        self.told_desktop = self.desktop;
        self.view = view;
        if self.tried != Some(module.generation()) {
            if let Err(error) = self.start(module) {
                report("Game UI could not start", &error);
            }
        } else {
            if resized {
                self.pending.push(self.viewport());
            }
            if changed_observer && let Some(view) = &self.view {
                self.pending.push(Event::Observer { ally: view.ally });
            }
            if new_tick && let Some(view) = &self.view {
                self.pending.push(Event::View { tick: view.tick });
            }
        }

        if let Some(watch) = &mut self.watch
            && Instant::now() >= watch.next
        {
            watch.next = Instant::now() + Duration::from_millis(400);
            let stamp = self.source.stamp();
            if stamp != watch.stamp {
                watch.stamp = stamp;
                match self.reload() {
                    Ok(()) => eprintln!("Game UI reloaded"),
                    Err(error) => report("Game UI reload rejected", &error),
                }
            }
        }

        self.pump(module);
        if resized || self.dirty {
            self.redraw();
        }
    }

    /// Route this batch's input through the UI first; `events` keeps the
    /// world's share.
    pub fn input(&mut self, module: &mut ModuleUi<'_>, router: &mut Router, events: &mut WindowEvents) {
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
        self.pump(module);
        if self.dirty {
            self.redraw();
        }
    }

    /// Where ground points stand on the screen through this frame's camera
    /// (the module's `project`), in drawable pixels.
    fn projector(&self) -> Option<Projector> {
        let camera = self.camera.clone()?;
        let [width, height] = self.extent.map(|side| side as f32);
        Some(Arc::new(move |x: f32, y: f32| {
            let clip = camera.matrix * glam::Vec4::new(x, (camera.ground)(x, y), y, 1.0);
            (clip.w > 0.0).then(|| {
                [
                    (clip.x / clip.w + 1.0) * 0.5 * width,
                    (clip.y / clip.w + 1.0) * 0.5 * height,
                ]
            })
        }))
    }

    /// The ground point under a drawable pixel through this frame's camera
    /// (the module's `ground`).
    fn grounder(&self) -> Option<Grounder> {
        let camera = self.camera.clone()?;
        let [width, height] = self.extent.map(|side| side.max(1) as f32);
        Some(Arc::new(move |x: f32, y: f32| {
            let ground = |p: glam::Vec2| (camera.ground)(p.x, p.y);
            crate::march(camera.matrix, x / width, y / height, camera.extent, ground).map(|p| p.to_array())
        }))
    }

    /// Deliver pending and markup events to the module and apply its
    /// commands; the projector stays for the scene half's `frame`.
    fn pump(&mut self, module: &mut ModuleUi<'_>) {
        let projector = self.projector();
        module.set_projector(projector.clone());
        module.set_grounder(self.grounder());
        module.set_camera(self.camera.as_ref().map(|c| ae_ui::module::ViewCamera {
            matrix: c.matrix.to_cols_array(),
            size: self.extent.map(|side| side as f32),
        }));
        if self.started != Some(module.generation()) {
            // No UI running: nothing to deliver to.
            self.pending.clear();
            return;
        }
        for _ in 0..ROUNDS {
            if self.started != Some(module.generation()) {
                return;
            }
            let mut events = std::mem::take(&mut self.pending);
            events.extend(self.context.take_events());
            if events.is_empty() {
                return;
            }
            let commands = match module.update(projector.clone(), &events) {
                Ok(commands) => commands,
                Err(error) => {
                    report("Game UI stopped (until the module reloads)", &error);
                    module.take_sent();
                    self.stop();
                    return;
                }
            };
            // Orders are made against the view the module read.
            let epoch = self.view.as_ref().map_or(self.selection.0, |view| view.epoch);
            let sent = module.take_sent().into_iter();
            self.sent.extend(sent.map(|(stream, records)| (epoch, stream, records)));
            for command in commands {
                let command = match command {
                    Command::Claim { buttons, wheel } => {
                        self.claims.buttons = buttons.iter().fold(0, |bits, button| bits | 1 << sdl_button(*button));
                        self.claims.wheel = wheel;
                        continue;
                    }
                    Command::Select { ids } => {
                        // Made against the view the module read.
                        let epoch = self.view.as_ref().map_or(self.selection.0, |view| view.epoch);
                        self.selection = (epoch, ids.into());
                        #[cfg(test)]
                        self.choices.push(self.selection.clone());
                        continue;
                    }
                    Command::Cursor { cursor } => {
                        self.set_cursor(cursor);
                        continue;
                    }
                    Command::Leave => {
                        self.leaves = true;
                        continue;
                    }
                    Command::Rematch => {
                        self.rematch = true;
                        continue;
                    }
                    Command::Zoom { distance, at } => {
                        let at = at.filter(|at| at.iter().all(|v| v.is_finite()));
                        self.zoom = Some((distance, at)).filter(|z| z.0.is_finite() && z.0 > 0.0);
                        continue;
                    }
                    Command::Save { file, text } => {
                        let saved = match &self.saver {
                            Some(saver) => saver(&file, &text),
                            None => Err(anyhow::anyhow!("only an editor saves")),
                        };
                        if let Err(error) = saved {
                            report(&format!("{file} is not saved"), &error);
                            self.pending.push(Event::Failed {
                                action: Action::Save,
                                target: format!("{error:#}"),
                            });
                        }
                        continue;
                    }
                    command @ (Command::OpenMenu { .. }
                    | Command::SetPause { .. }
                    | Command::CloseMenu
                    | Command::Configure { .. }
                    | Command::Start
                    | Command::SaveMatch { .. }
                    | Command::LoadMatch { .. }
                    | Command::DeleteSave { .. }
                    | Command::Quit) => {
                        self.asks.push(command);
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
                        Command::Scale { scale } => (Action::Scale, scale.to_string()),
                        Command::Claim { .. }
                        | Command::Select { .. }
                        | Command::Cursor { .. }
                        | Command::Leave
                        | Command::Rematch
                        | Command::Zoom { .. }
                        | Command::Save { .. }
                        | Command::OpenMenu { .. }
                        | Command::SetPause { .. }
                        | Command::CloseMenu
                        | Command::Configure { .. }
                        | Command::Start
                        | Command::SaveMatch { .. }
                        | Command::LoadMatch { .. }
                        | Command::DeleteSave { .. }
                        | Command::Quit => {
                            unreachable!("applied above")
                        }
                    };
                    self.pending.push(Event::Failed { action, target });
                }
            }
        }
    }

    /// Lay the documents out and turn them into triangles for the tail.
    fn redraw(&mut self) {
        self.dirty = false;
        match self.context.render(self.extent) {
            Ok(frame) => {
                let frame = Arc::new(frame);
                self.last = Some(frame.clone());
                self.frame = Some(frame);
            }
            Err(error) => report("Game UI render failed", &error),
        }
    }
}

/// `above`'s frame over `below`'s. When the two together fill the glyph
/// atlas, drawing one starts it over under the other: then `above` alone.
pub fn stacked(below: &mut Hud, above: &mut Hud) -> Option<Arc<Frame>> {
    for _ in 0..2 {
        let (Some(under), Some(over)) = (below.current(), above.current()) else {
            break;
        };
        if under.glyphs == over.glyphs {
            return Some(Arc::new(under.under(&over)));
        }
    }
    above.current()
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
pub(crate) mod tests {
    use super::*;
    use ae_render::module::SceneWasm;
    use ae_render::window::Input;
    use ae_store::render::Writer;
    use ae_ui::Value;
    use std::sync::OnceLock;

    /// What a test unit is to the observer.
    #[derive(Clone, Copy, PartialEq)]
    enum RowState {
        Own,
        Seen,
        Blip,
        Ghost,
    }

    /// Skirmish's render world components (the sim's schema's).
    fn components() -> &'static [ae_store::render::RenderComponent] {
        static COMPONENTS: OnceLock<Vec<ae_store::render::RenderComponent>> = OnceLock::new();
        COMPONENTS.get_or_init(|| {
            let wasm = ae_sim::build::game("skirmish").expect("build games/skirmish");
            ae_sim::schema::Schema::from_module(&wasm)
                .expect("its schema")
                .render_components()
        })
    }

    /// Skirmish's client module, built once.
    fn skirmish() -> &'static [u8] {
        static WASM: OnceLock<Vec<u8>> = OnceLock::new();
        WASM.get_or_init(|| ae_render::module::build("skirmish").expect("build client/skirmish"))
    }

    /// A HUD over its own instance of a client module, as the render
    /// thread's client step runs it (no GPU needed).
    struct Rig {
        hud: Hud,
        wasm: SceneWasm,
        /// The module's render world, as the sim writes it.
        world: Writer,
        generation: u64,
        /// The match's winner and the tick it was decided at.
        ended: Option<(u32, u64)>,
    }

    impl Rig {
        fn new(source: &Source, watch: bool) -> Result<Self> {
            let mut wasm = SceneWasm::load(&ae_render::module::engine(), skirmish())?;
            let world = wasm.attach_render_world(components(), Default::default())?;
            Ok(Self {
                hud: Hud::new(source, watch)?,
                wasm,
                world,
                generation: 0,
                ended: None,
            })
        }

        /// Load another module instance, as a rebuild swaps one in.
        fn load(&mut self, bytes: &[u8]) -> Result<()> {
            self.wasm = SceneWasm::load(&ae_render::module::engine(), bytes)?;
            self.world = self.wasm.attach_render_world(components(), Default::default())?;
            self.generation += 1;
            Ok(())
        }

        /// Publish a frame of tick `tick` for allyteam `ally`: units
        /// `(entity, what the observer sees, x, y)` as the stream systems
        /// write them; the view the HUD is told of.
        fn frame(&mut self, ally: u32, epoch: u64, tick: u64, units: &[(u64, RowState, f32, f32)]) -> Option<UiView> {
            use ae_sdk::Component;
            use ae_sdk::nav::{Body, Position, Team};
            use ae_store::ComponentId;
            fn bytes<T: Copy>(v: &T) -> &[u8] {
                unsafe { std::slice::from_raw_parts((v as *const T).cast(), size_of::<T>()) }
            }
            let id = |name: &str| ComponentId(ae_abi::name_id(name));
            let mut f = self.world.begin();
            for &(entity, state, x, y) in units {
                let pos = Position { x, y };
                let team = Team {
                    ally: if state == RowState::Own { ally } else { ally + 1 },
                };
                let body = Body {
                    vx: 0.0,
                    vy: 0.0,
                    radius: 2.0,
                };
                let look = 0u32;
                let mut values: Vec<(ComponentId, &[u8])> = vec![
                    (ComponentId(Position::ID), bytes(&pos)),
                    (id("Position.prev"), bytes(&pos)),
                    (ComponentId(Team::ID), bytes(&team)),
                ];
                if state != RowState::Blip {
                    values.push((id("Look"), bytes(&look)));
                    values.push((ComponentId(Body::ID), bytes(&body)));
                }
                if state == RowState::Ghost {
                    values.push((id("Ghost"), bytes(&look)));
                }
                f.push(entity, &values).expect("a test row");
            }
            // `Match`: the winner, the yards, the tick, the bases, the yards' places.
            let (winner, at) = self.ended.unwrap_or((u32::MAX, 0));
            let row = [winner, 0, at as u32, (at >> 32) as u32, 0, 0, 0, 0, 0, 0, 0, 0];
            f.set_single(id("Match"), bytes(&row)).expect("the match");
            f.publish_as(tick, Duration::ZERO, ally);
            Some(UiView { ally, epoch, tick })
        }

        fn update(&mut self, extent: [u32; 2], view: Option<UiView>, camera: Option<Camera>) {
            let mut module = ModuleUi::new(Some(&mut self.wasm), self.generation);
            self.hud.update(&mut module, extent, view, camera);
        }

        fn input(&mut self, router: &mut Router, events: &mut WindowEvents) {
            let mut module = ModuleUi::new(Some(&mut self.wasm), self.generation);
            self.hud.input(&mut module, router, events);
        }
    }

    impl std::ops::Deref for Rig {
        type Target = Hud;
        fn deref(&self) -> &Hud {
            &self.hud
        }
    }

    impl std::ops::DerefMut for Rig {
        fn deref_mut(&mut self) -> &mut Hud {
            &mut self.hud
        }
    }

    const INTEL: &str = "ui/intel.rml";
    const HUD: &str = "ui/hud.rml";
    const SELECT: &str = "ui/select.rml";
    const PLAYERS: &str = "ui/players.rml";
    const END: &str = "ui/end.rml";
    /// RmlUi allows one context per process; tests take turns (the play
    /// tests' with a HUD too).
    pub(crate) static RUNTIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    #[ignore = "needs the wasm32-wasip1-threads target and installed outline fonts"]
    fn skirmish_ui_binds_the_view_and_handles_markup_events() -> Result<()> {
        let _turn = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        let source = Source::from_source_game("skirmish").context("Skirmish has no source UI")?;
        for outside in ["ui/../module.wasm", "defs/units.json", "/etc/passwd"] {
            assert!(source.read(outside, 1024).is_err(), "{outside}");
        }

        let mut hud = Rig::new(&source, false)?;
        let units = [
            (7, RowState::Own, 1.0, 1.0),
            (11, RowState::Seen, 2.0, 2.0),
            (19, RowState::Blip, 3.0, 3.0),
            (23, RowState::Ghost, 4.0, 4.0),
        ];
        let view = |hud: &mut Rig, ally, tick| hud.frame(ally, 0, tick, &units);
        let v = view(&mut hud, 0, 90);
        hud.update([800, 450], v, None);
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
        // The middle button drags the world (the right is the module's).
        let drag = |from: (f32, f32), to: (f32, f32)| {
            vec![
                press(Click::MIDDLE, true, from),
                Input::Motion {
                    x: to.0,
                    y: to.1,
                    dx: 30.0,
                    dy: 0.0,
                    mods: 0,
                },
                press(Click::MIDDLE, false, to),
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

        // A new observer is an event, not a restart: the module keeps its
        // state (the tab) and shows the new view.
        let v = view(&mut hud, 1, 120);
        hud.update([800, 450], v, None);
        assert_eq!(value(&hud, "clock"), "00:04");
        assert_eq!(value(&hud, "tab"), "roster");

        // Numbers in markup calls, such as page(1), reach the module as integers.
        let many: Vec<_> = (1..=12).map(|e| (e, RowState::Own, e as f32, 0.0)).collect();
        let v = hud.frame(1, 0, 150, &many);
        hud.update([800, 450], v, None);
        click(&mut hud, INTEL, "tab-roster")?;
        // The filter kept its value over the observer change: back to all.
        click(&mut hud, INTEL, "filter")?;
        assert_eq!(value(&hud, "filter"), "All");
        assert_eq!(value(&hud, "page_label"), "1–8 of 12");
        click(&mut hud, INTEL, "next")?;
        assert_eq!(value(&hud, "page_label"), "9–12 of 12");
        assert_eq!(value(&hud, "roster")[0]["id"], 9);
        Ok(())
    }

    /// A network game's players reach the module, which shows how each does
    /// for as long as there is a game.
    #[test]
    #[ignore = "needs the wasm32-wasip1-threads target and installed outline fonts"]
    fn skirmish_shows_how_the_players_of_a_network_game_do() -> Result<()> {
        use ae_ui_sdk::{Connection, Seat};
        let _turn = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        let source = Source::from_source_game("skirmish").context("Skirmish has no source UI")?;
        let mut hud = Rig::new(&source, false)?;
        let well = Player {
            seat: Seat::Player(0),
            you: true,
            connection: Connection::Connected,
            quiet_ms: 4,
            ping_ms: 34,
            cpu: 0.12,
            behind_ms: 100,
            rematch: false,
        };
        let mut all = vec![
            well.clone(),
            Player {
                seat: Seat::Player(1),
                you: false,
                cpu: 1.0,
                behind_ms: 2400,
                ..well.clone()
            },
            Player {
                seat: Seat::Spectator(0),
                you: false,
                connection: Connection::Lost,
                quiet_ms: 12_300,
                ..well
            },
        ];
        // Known before the module starts.
        hud.set_players(&all.clone().into());
        hud.update([800, 450], None, None);
        let player = |hud: &Rig, i: usize| {
            let p = &value(hud, "players")[i];
            let lines: Vec<_> = p["details"].as_array().unwrap().to_vec();
            let text = |v: &Value| v.as_str().unwrap().to_string();
            let details: Vec<_> = lines.iter().map(text).collect();
            (text(&p["name"]), text(&p["light"]), details.join(", "))
        };
        let is = |(name, light, details): (String, String, String), what: [&str; 3]| {
            assert_eq!([name.as_str(), &light, &details], what);
        };
        is(
            player(&hud, 0),
            [
                "Player 1 (you)",
                "green",
                "Connected, Ping 34 ms, CPU 12%, 0.1 s behind",
            ],
        );
        is(
            player(&hud, 1),
            [
                "Player 2",
                "yellow",
                "Falling behind, Ping 34 ms, CPU 100%, 2.4 s behind",
            ],
        );
        is(player(&hud, 2), ["Spectator 1", "red", "Connection lost 12 s ago"]);
        all[2].connection = Connection::CatchingUp;
        hud.set_players(&all.clone().into());
        hud.update([800, 450], None, None);
        assert_eq!(player(&hud, 2).1, "yellow");
        all[2].connection = Connection::Differs;
        hud.set_players(&all.into());
        hud.update([800, 450], None, None);
        assert_eq!(player(&hud, 2).1, "red");
        // The game is over.
        hud.set_players(&Arc::from([]));
        hud.update([800, 450], None, None);
        assert!(hud.context.element_rect(PLAYERS, "players").is_none());
        Ok(())
    }

    /// The match's end opens over the world once there is a winner, as who
    /// looks on sees it, and its button leaves the game.
    #[test]
    #[ignore = "needs the wasm32-wasip1-threads target and installed outline fonts"]
    fn skirmish_shows_how_the_match_ended() -> Result<()> {
        let _turn = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        let source = Source::from_source_game("skirmish").context("Skirmish has no source UI")?;
        let mut hud = Rig::new(&source, false)?;
        let show = |hud: &mut Rig, ally, tick| {
            let view = hud.frame(ally, 0, tick, &[]);
            hud.update([800, 450], view, None);
        };
        // A spectator's number is the one for no winner yet.
        for (ally, tick) in [(u32::MAX, 30), (0, 60)] {
            show(&mut hud, ally, tick);
            assert!(hud.context.element_rect(END, "end").is_none(), "the match goes on");
        }
        hud.ended = Some((0, 2700));
        show(&mut hud, 0, 2760);
        assert!(hud.context.element_rect(END, "end").is_some());
        assert_eq!(value(&hud, "end_title"), "Victory");
        assert_eq!(value(&hud, "end_text"), "Match time 01:30");
        assert_eq!(value(&hud, "clock"), "01:30", "the clock stops with the match");
        show(&mut hud, 1, 2790);
        assert_eq!(value(&hud, "end_title"), "Defeat");
        show(&mut hud, u32::MAX, 2820);
        assert_eq!(value(&hud, "end_title"), "Player 1 won");
        hud.ended = Some((u32::MAX - 1, 2700));
        show(&mut hud, 1, 2850);
        assert_eq!(value(&hud, "end_title"), "Draw");
        assert!(!hud.take_leave());
        click(&mut hud, END, "leave")?;
        assert!(hud.take_leave() && !hud.take_leave());
        // Alone a rematch takes one press, and is asked for once.
        assert_eq!(
            (value(&hud, "end_rematch"), value(&hud, "end_note")),
            (true.into(), "".into())
        );
        click(&mut hud, END, "rematch")?;
        assert!(hud.take_rematch());
        click(&mut hud, END, "rematch")?;
        assert!(!hud.take_rematch());
        // Another match.
        hud.ended = None;
        show(&mut hud, 1, 30);
        assert!(hud.context.element_rect(END, "end").is_none());

        // With others it waits for them.
        use ae_ui_sdk::{Connection, Seat};
        let player = |seat, you, rematch, connection| Player {
            seat,
            you,
            connection,
            quiet_ms: 4,
            ping_ms: 34,
            cpu: 0.1,
            behind_ms: 100,
            rematch,
        };
        hud.ended = Some((0, 60));
        let mut tick = 60;
        let mut told = |hud: &mut Rig, all: &[Player]| {
            tick += 1;
            hud.set_players(&all.to_vec().into());
            show(hud, 0, tick);
            (
                value(hud, "end_rematch") == true,
                value(hud, "end_note").as_str().unwrap().to_string(),
            )
        };
        let (me, them) = (Seat::Player(0), Seat::Player(1));
        let here = Connection::Connected;
        let both = |mine, theirs, how| [player(me, true, mine, here), player(them, false, theirs, how)];
        assert_eq!(told(&mut hud, &both(false, false, here)), (true, "".into()));
        assert_eq!(
            told(&mut hud, &both(false, true, here)),
            (true, "Player 2 wants a rematch".into())
        );
        assert_eq!(
            told(&mut hud, &both(true, false, here)),
            (true, "Waiting for Player 2".into())
        );
        assert_eq!(
            told(&mut hud, &both(true, false, Connection::Left)),
            (false, "Player 2 left the game".into())
        );
        let watching = [
            player(me, false, true, here),
            player(Seat::Spectator(0), true, false, here),
        ];
        assert_eq!(
            told(&mut hud, &watching),
            (false, "The players may begin a rematch".into())
        );
        assert_eq!(told(&mut hud, &[]), (false, "The network game is over".into()));
        Ok(())
    }

    #[test]
    #[ignore = "needs the wasm32-wasip1-threads target and installed outline fonts"]
    fn the_module_gets_unclaimed_input_in_pixels_and_in_order() -> Result<()> {
        let _turn = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        let source = Source::from_source_game("skirmish").context("Skirmish has no source UI")?;
        let mut hud = Rig::new(&source, false)?;
        // Twice the window's size in pixels, as on a high-density display.
        hud.update([1600, 900], None, None);
        // The volume levers tell where they were put when the page first shows.
        for event in hud.context.take_events() {
            assert!(
                matches!(&event, Event::Ui { name, .. } if name == "volume"),
                "{event:?}"
            );
        }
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
            context: &mut hud.hud.context,
            extent: hud.hud.extent,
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

    /// Skirmish's UI keeps its share of the window, is no smaller than the
    /// desktop's scale asks for, and fits; a change comes with the next update.
    #[test]
    #[ignore = "needs the wasm32-wasip1-threads target and installed outline fonts"]
    fn skirmish_ui_scales_with_the_window_and_the_desktop() -> Result<()> {
        let _turn = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        let source = Source::from_source_game("skirmish").context("Skirmish has no source UI")?;
        let mut hud = Rig::new(&source, false)?;
        for (extent, desktop, scale) in [
            ([1920, 1080], 1.0, 1.0),
            ([3840, 2160], 1.0, 2.0),
            ([3840, 2160], 2.0, 2.0),
            ([1920, 1080], 1.25, 1.25),
            ([1920, 1080], 1.0, 1.0),
            ([576, 320], 1.0, 0.5),
        ] {
            hud.set_desktop(desktop);
            hud.update(extent, None, None);
            let [x, y, w, _] = hud.context.element_rect(HUD, "hud").context("HUD panel")?;
            // 255 dp, its padding and its borders.
            let want = [20.0, 20.0, 289.0].map(|dp| dp * scale);
            for (got, want) in [x, y, w].into_iter().zip(want) {
                assert!((got - want).abs() <= 1.5, "{extent:?} at {desktop}: {got}, not {want}");
            }
            let shown = hud.take_frame().context("a frame")?;
            assert_eq!(shown.extent, extent);
        }
        Ok(())
    }

    #[test]
    #[ignore = "needs the wasm32-wasip1-threads target and installed outline fonts"]
    fn skirmish_selects_with_the_left_button_it_claims() -> Result<()> {
        let _turn = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        let source = Source::from_source_game("skirmish").context("Skirmish has no source UI")?;
        let mut hud = Rig::new(&source, false)?;
        // A camera that puts world (x, y) at the same drawable pixel at
        // 800×450, looking straight down (heights are its depth, so the
        // module's `ground` finds the point under a pixel).
        let camera = Camera {
            extent: glam::Vec2::splat(4096.0),
            matrix: glam::Mat4::from_cols(
                glam::Vec4::new(1.0 / 400.0, 0.0, 0.0, 0.0),
                glam::Vec4::new(0.0, 0.0, 1.0 / 1000.0, 0.0),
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
        let view = |hud: &mut Rig, ally: u32| hud.frame(ally, u64::from(ally), 30, &units);
        let v = view(&mut hud, 0);
        hud.update([800, 450], v, Some(camera.clone()));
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
        let chosen = |hud: &mut Rig| -> Vec<(u64, Vec<u64>)> {
            std::mem::take(&mut hud.choices)
                .into_iter()
                .map(|(epoch, ids)| (epoch, ids.to_vec()))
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
        assert_eq!(chosen(&mut hud), [(0, vec![7, 9])]);
        assert_eq!(hud.selection().1[..], [7, 9], "the client keeps the selection");
        assert_eq!(
            (value(&hud, "dragging"), value(&hud, "selected")),
            (false.into(), 2.into())
        );

        // A click picks the nearest own unit, Shift adds, empty ground clears.
        let click = |hud: &mut Rig, router: &mut Router, (x, y), mods| {
            send(
                hud,
                router,
                vec![left(true, at(x, y), mods), left(false, at(x, y), mods)],
            )
        };
        click(&mut hud, &mut router, (702.0, 398.0), 0);
        click(&mut hud, &mut router, (508.0, 304.0), ae_render::window::mods::SHIFT);
        click(&mut hud, &mut router, (100.0, 380.0), 0);
        assert_eq!(chosen(&mut hud), [(0, vec![11]), (0, vec![7, 11]), (0, vec![])]);

        // The right button is the module's too: with nothing selected its
        // click orders nothing; with 7 selected the module sends 7's move,
        // made in this epoch. The world gets no click.
        let right = |hud: &mut Rig, router: &mut Router| {
            let at = at(100.0, 380.0);
            send(
                hud,
                router,
                vec![press(Click::RIGHT, true, at), press(Click::RIGHT, false, at)],
            )
        };
        let events = right(&mut hud, &mut router);
        assert!(events.clicks[0].is_none() && hud.take_sent().is_empty());
        click(&mut hud, &mut router, (500.0, 300.0), 0);
        right(&mut hud, &mut router);
        let sent = hud.take_sent();
        assert_eq!(chosen(&mut hud), [(0, vec![7])]);
        match &sent[..] {
            [(0, stream, bytes)] => {
                assert_eq!(*stream, ae_abi::name_id("Order"));
                assert_eq!(
                    (bytes.len(), &bytes[40..48]),
                    (80, &7u64.to_le_bytes()[..]),
                    "unit 7's order"
                );
            }
            other => panic!("one command record: {other:?}"),
        }

        // With 7 selected the pointer over the enemy 13 is the attack's
        // (what the right button gives there), and the system's again over
        // the ground.
        send(&mut hud, &mut router, vec![moved(at(510.0, 305.0))]);
        let shown = hud.cursor().context("the pointer changed over the enemy")?;
        assert!(shown.frames == 12 && !shown.png.is_empty());
        send(&mut hud, &mut router, vec![moved(at(100.0, 380.0))]);
        assert!(hud.cursor().is_none(), "the usual pointer over the ground");

        // An observer change mid-press: the module drops its selection
        // and the press, whose release picks nothing; it still claims the
        // left button, and its next pick is made in the new epoch.
        click(&mut hud, &mut router, (500.0, 300.0), 0);
        send(&mut hud, &mut router, vec![left(true, at(480.0, 290.0), 0)]);
        let v = view(&mut hud, 1);
        hud.update([800, 450], v, Some(camera));
        assert_eq!(value(&hud, "selected"), 0);
        send(&mut hud, &mut router, vec![left(false, at(530.0, 320.0), 0)]);
        assert_eq!(chosen(&mut hud), [(0, vec![7]), (1, vec![])]);
        let events = click(&mut hud, &mut router, (520.0, 310.0), 0);
        assert!(events.clicks[0].is_none(), "the module still claims the left button");
        assert_eq!(chosen(&mut hud), [(1, vec![9])]);
        Ok(())
    }

    /// A package packed again while it is open: the next read is of the new
    /// file. (Windows does not replace an open file.)
    #[test]
    #[cfg(unix)]
    fn a_repacked_archive_is_read_again() -> Result<()> {
        let manifest = r#"{"name":"repack","version":"1","kind":"game","client_module":"client/scene.wasm"}"#;
        let pack = |file: &Path, text: &str| {
            let files = [
                (ae_vfs::MANIFEST, manifest),
                ("ui/hud.rml", text),
                ("ui/fonts/a.ttf", "font"),
            ];
            let files = files.map(|(path, text)| (path.to_string(), text.as_bytes().to_vec()));
            ae_vfs::zip::write_file(file, &files.into())
        };
        let file = std::env::temp_dir().join(format!("ae-client-repack-{}.aegame", std::process::id()));
        pack(&file, "old")?;
        let source = Source::from_game(&ae_vfs::Package::open(&file)?).context("no client module")?;
        let stamp = source.stamp();
        assert_eq!(source.read("ui/hud.rml", 16)?, b"old");
        assert_eq!(source.fonts()?, ["ui/fonts/a.ttf"]);
        assert!(source.read("ui/hud.rml", 2).is_err());
        assert_eq!(source.stamp(), stamp);
        pack(&file, "newer")?;
        assert_ne!(source.stamp(), stamp);
        assert_eq!(source.read("ui/hud.rml", 16)?, b"newer");
        std::fs::remove_file(file)?;
        Ok(())
    }

    #[test]
    #[ignore = "needs the wasm32-wasip1-threads target and installed outline fonts"]
    fn package_edits_reload_and_a_module_load_starts_the_ui_again() -> Result<()> {
        let _turn = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        // Skirmish's documents, run from a package directory.
        let Source::Directory(content) = Source::from_source_game("skirmish").context("Skirmish has no source UI")?
        else {
            unreachable!()
        };
        let package = std::env::temp_dir().join(format!("ae-client-ui-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&package);
        std::fs::create_dir_all(package.join("ui"))?;
        std::fs::write(
            package.join(ae_vfs::MANIFEST),
            r#"{"name":"reload","version":"1","kind":"game","client_module":"client/scene.wasm"}"#,
        )?;
        std::fs::create_dir_all(package.join("ui/images"))?;
        for file in [
            "hud.rml",
            "intel.rml",
            "select.rml",
            "skirmish.rcss",
            "images/emblem.png",
        ] {
            std::fs::copy(content.join("ui").join(file), package.join("ui").join(file))?;
        }
        // A package font, when the system has one to copy.
        let font = std::fs::read("/usr/share/fonts/TTF/DejaVuSansMono.ttf").ok();
        if let Some(font) = &font {
            std::fs::create_dir_all(package.join("ui/fonts"))?;
            std::fs::write(package.join("ui/fonts/mono.ttf"), font)?;
            std::fs::write(package.join("ui/fonts/notes.txt"), "not a font")?;
        }
        let source = Source::from_game(&ae_vfs::Package::open(&package)?).context("no client module")?;
        assert_eq!(
            source.fonts()?,
            font.iter().map(|_| "ui/fonts/mono.ttf").collect::<Vec<_>>()
        );
        let mut hud = Rig::new(&source, true)?;
        let view = hud.frame(0, 0, 60, &[]);
        hud.update([800, 450], view, None);
        if let Some(font) = &font {
            assert!(
                hud.context.add_font(font.clone())?.is_empty(),
                "the hud registered the font"
            );
        }
        assert!(hud.context.element_rect(HUD, "added").is_none());
        // A value only a click sets: the module would start with it true.
        let intel = hud.context.element_rect(INTEL, "intel").context("intel panel")?;
        click(&mut hud, HUD, "toggle-intel")?;
        assert_eq!(value(&hud, "intel_open"), false);
        let hidden = |hud: &mut Rig| !click_at(hud, [intel[0] + 4.0, intel[1] + 4.0]);
        assert!(hidden(&mut hud));

        let rml = std::fs::read_to_string(package.join("ui/hud.rml"))?;
        let edited = rml.replace("<h1>", "<h1 id=\"added\">");
        assert_ne!(rml, edited);
        std::fs::write(package.join("ui/hud.rml"), edited)?;
        let reload = |hud: &mut Rig| {
            hud.watch.as_mut().unwrap().next = Instant::now();
            hud.update([800, 450], view, None);
        };
        reload(&mut hud);
        assert!(hud.context.element_rect(HUD, "added").is_some(), "the edit reloaded");
        assert_eq!(value(&hud, "clock"), "00:02");
        assert_eq!(value(&hud, "intel_open"), false, "the models keep their values");
        assert!(hidden(&mut hud), "a hidden document stays hidden");

        // A style edit applies to the open documents.
        let height = |hud: &mut Rig| hud.context.element_rect(HUD, "added").map(|[.., h]| h);
        let style = |extra: &str| -> Result<()> {
            let rcss = std::fs::read_to_string(content.join("ui/skirmish.rcss"))?;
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

        // A module load whose UI declaration RmlUi refuses stops the UI
        // (the scene half runs on); the next good load starts it again,
        // with the models reset.
        let bad = r#"{"models":[{"name":"hud","fields":{"ev":"int"}}]}"#;
        let wasm = wat::parse_str(format!(
            r#"(module (import "env" "memory" (memory 17 65536 shared))
                 (import "env" "ae_pages_alloc" (func (param i32) (result i32)))
                 (data (i32.const 0) "{}")
                 (func (export "ae_ui_version") (result i32) i32.const {})
                 (func (export "ae_ui_init") (result i64) i64.const {})
                 (func (export "ae_ui_update") (result i64) i64.const {})
                 (func (export "ae_render_version") (result i32) i32.const {})
                 (func (export "ae_render_declare_input") (param i32) (result i32) i32.const 4096)
                 (func (export "ae_render_input") (result i32) i32.const 8192)
                 (func (export "ae_render_declare") (result i32) i32.const 0)
                 (func (export "ae_render_frame") (result i32) i32.const 0))"#,
            bad.replace('"', "\\22"),
            ae_ui_sdk::VERSION,
            (bad.len() as u64) << 32,
            (2u64 << 32) | 1024,
            ae_render_abi::module::CONTRACT_VERSION,
        ))?;
        hud.load(&wasm)?;
        reload(&mut hud);
        assert!(hud.started.is_none(), "the refused UI is stopped");
        assert!(hud.context.element_rect(HUD, "added").is_none());
        hud.load(skirmish())?;
        reload(&mut hud);
        assert!(hud.started.is_some());
        assert_eq!(height(&mut hud), Some(77.0));
        assert_eq!(value(&hud, "intel_open"), true);
        assert!(!hidden(&mut hud));

        std::fs::remove_dir_all(&package)?;
        Ok(())
    }

    /// What the module asked of its sound.
    #[derive(Default)]
    struct Heard {
        paths: Vec<String>,
        plays: Vec<ae_render_abi::module::audio::Play>,
        /// The user's volumes the module set, by bus (`MASTER` last).
        volumes: [Option<f32>; 4],
    }

    /// A sink that records instead of playing.
    struct Ear(std::sync::Arc<std::sync::Mutex<Heard>>);

    impl ae_render::module::AudioSink for Ear {
        /// Each path's id is its place in the paths asked for.
        fn sound(&self, path: &str) -> u32 {
            let mut heard = self.0.lock().unwrap();
            match heard.paths.iter().position(|p| p == path) {
                Some(k) => k as u32,
                None => {
                    heard.paths.push(path.into());
                    heard.paths.len() as u32 - 1
                }
            }
        }
        fn ready(&self, _: u32) -> u32 {
            1
        }
        fn length(&self, _: u32) -> f32 {
            0.03
        }
        fn track(&self) -> u32 {
            0
        }
        /// At 0.8 until the module sets it.
        fn volume(&self, bus: u32) -> f32 {
            self.0.lock().unwrap().volumes[bus as usize].unwrap_or(0.8)
        }
        fn set_volume(&self, bus: u32, volume: f32) {
            self.0.lock().unwrap().volumes[bus as usize] = Some(volume);
        }
        fn submit(&mut self, batch: &[ae_render_abi::module::audio::Command]) {
            for c in batch {
                if let ae_render_abi::module::audio::Command::Play(p) = c {
                    self.0.lock().unwrap().plays.push(*p);
                }
            }
        }
        fn ended(&mut self, _: &mut Vec<u32>) {}
        fn end_all(&mut self, _: f32) {}
    }

    /// A rig whose module reads Skirmish's content (its sound table) and
    /// plays into an [`Ear`].
    fn hearing(source: &Source) -> Result<(Rig, std::sync::Arc<std::sync::Mutex<Heard>>)> {
        let heard = std::sync::Arc::new(std::sync::Mutex::new(Heard::default()));
        let mut hud = Rig::new(source, false)?;
        let content = ae_sim::build::repo_root().join("games/skirmish/content");
        let mut vfs = ae_vfs::Vfs::new();
        vfs.mount(content)?;
        let files = vfs.clone();
        hud.wasm.set_content(Some(ae_store::channel::Content {
            read: Arc::new(move |path| vfs.read(path).ok()),
            list: Arc::new(move |dir| files.under(dir).unwrap_or_default()),
        }));
        hud.wasm.set_audio(Some(Box::new(Ear(heard.clone()))));
        Ok((hud, heard))
    }

    #[test]
    #[ignore = "needs the wasm32-wasip1-threads target and installed outline fonts"]
    fn skirmish_clicks_when_a_hud_button_is_pressed() -> Result<()> {
        use ae_render_abi::module::audio::{BUS_UI, FLAT};
        let _turn = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        let source = Source::from_source_game("skirmish").context("Skirmish has no source UI")?;
        let (mut hud, heard) = hearing(&source)?;
        hud.update([800, 450], None, None);
        // The UI asks for every sound of the table when it starts, so they
        // are decoded by their first use: the HUD's, the effects', the
        // beams', then the movement hum's.
        assert_eq!(
            heard.lock().unwrap().paths,
            [
                "audio/click.wav",
                "audio/order.wav",
                "audio/select.wav",
                "audio/explosion.wav",
                "audio/impact.wav",
                "audio/impact_b.wav",
                "audio/blaster.wav",
                "audio/blaster_b.wav",
                "audio/laser.wav",
                "audio/laser_b.wav",
                "audio/laser_c.wav",
                "audio/laser_hit.wav",
                "audio/laser_hit_b.wav",
                "audio/shot.wav",
                "audio/shot_b.wav",
                "audio/rocket_hit.wav",
                "audio/rocket_hit_b.wav",
                "audio/rocket.wav",
                "audio/rocket_b.wav",
                "audio/water_hit.wav",
                "audio/wreck_smoke.wav",
                "audio/beam.wav",
                "audio/hum.wav",
                "audio/rumble.wav",
            ]
        );
        assert!(heard.lock().unwrap().plays.is_empty());

        click(&mut hud, INTEL, "tab-roster")?;
        click(&mut hud, HUD, "toggle-intel")?;
        let plays = std::mem::take(&mut heard.lock().unwrap().plays);
        assert_eq!(plays.len(), 2, "one click a button");
        for p in &plays {
            assert_eq!((p.sound, p.bus, p.flags & FLAT), (0, BUS_UI, FLAT));
            assert!(p.voice != 0 && p.gain > 0.0);
        }
        assert_ne!(plays[0].voice, plays[1].voice, "a handle each");

        // A click on the world is not a button.
        assert!(!click_at(&mut hud, [400.0, 400.0]));
        assert!(heard.lock().unwrap().plays.is_empty());
        Ok(())
    }

    /// The HUD's Music dropdown lists the content's sets of music by their
    /// paths and closes on the one clicked.
    #[test]
    #[ignore = "needs the wasm32-wasip1-threads target and installed outline fonts"]
    fn skirmishs_music_is_chosen_in_the_hud() -> Result<()> {
        let _turn = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        let source = Source::from_source_game("skirmish").context("Skirmish has no source UI")?;
        let (mut hud, _) = hearing(&source)?;
        let press = |hud: &mut Rig, id: &str| -> Result<()> {
            // Twice: an element shown by the first is laid out by the second.
            hud.update([1280, 720], None, None);
            hud.update([1280, 720], None, None);
            click(hud, HUD, id)?;
            hud.update([1280, 720], None, None);
            Ok(())
        };
        hud.update([1280, 720], None, None);
        assert!(click(&mut hud, HUD, "music-metal").is_err(), "the list begins closed");
        let sets = [
            "electronic",
            "electronic/alexander_nakarada",
            "electronic/boxcat_games",
            "electronic/holiznacc0",
            "electronic/john_bartmann",
            "electronic/kevin_macleod",
            "electronic/komiku",
            "industrial/teknoaxe",
            "metal",
            "metal/alexander_nakarada",
            "metal/david_j_barrios",
            "metal/tri_tachyon",
        ];
        let mut choices: Vec<_> = (sets.iter())
            .map(|name| serde_json::json!({"dir": format!("audio/music/{name}"), "name": name}))
            .collect();
        choices.push(serde_json::json!({"dir": "off", "name": "off"}));
        assert_eq!(value(&hud, "music_choices"), Value::Array(choices));
        for choice in sets {
            press(&mut hud, "music")?;
            assert_eq!(value(&hud, "music_open"), true);
            press(&mut hud, &format!("music-{choice}"))?;
            assert_eq!(value(&hud, "music"), format!("audio/music/{choice}"));
            // The next match, and the next run, begin with it.
            let asked = hud.take_asks().into_iter().find_map(|ask| match ask {
                Command::Configure { setting, value } => Some((setting, value)),
                _ => None,
            });
            assert_eq!(asked, Some(("music".into(), format!("audio/music/{choice}"))));
            assert_eq!(value(&hud, "music_name"), choice);
            assert_eq!(value(&hud, "music_open"), false);
            // What the list lay over takes clicks again.
            press(&mut hud, "next-track")?;
            assert_eq!(value(&hud, "music_name"), choice);
        }
        // No scene runs here, so no playlist was sent: no track of it is named.
        assert_eq!((value(&hud, "track"), value(&hud, "track_by")), ("".into(), "".into()));
        let levers = |hud: &mut Rig| {
            Ok::<_, anyhow::Error>(hud.context.element_rect(HUD, "volume-general").context("no lever")?[1])
        };
        let below = levers(&mut hud)?;
        press(&mut hud, "music")?;
        press(&mut hud, "music-off")?;
        hud.update([1280, 720], None, None);
        assert_eq!(value(&hud, "music"), "off");
        // The track and its button are gone: what is below them moved up.
        assert!(levers(&mut hud)? < below - 40.0, "nothing to skip without music");
        // The button closes the list too, with nothing chosen.
        for open in [true, false] {
            press(&mut hud, "music")?;
            assert_eq!(value(&hud, "music_open"), open);
        }
        assert_eq!(value(&hud, "music"), "off");
        Ok(())
    }

    /// The HUD's levers begin at the volumes the client has, follow a drag, and
    /// set each its own volume, silently.
    #[test]
    #[ignore = "needs the wasm32-wasip1-threads target and installed outline fonts"]
    fn skirmishs_volume_levers_set_the_users_volumes() -> Result<()> {
        use ae_render_abi::module::audio::{BUS_MUSIC, BUS_UI, BUS_WORLD, MASTER};
        let _turn = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        let source = Source::from_source_game("skirmish").context("Skirmish has no source UI")?;
        let (mut hud, heard) = hearing(&source)?;
        for _ in 0..3 {
            hud.update([1280, 720], None, None);
        }
        let levers = [("general", MASTER), ("battle", BUS_WORLD), ("music", BUS_MUSIC)];
        for (name, _) in levers {
            assert_eq!(value(&hud, &format!("volume_{name}")), 89, "{name}: 0.8's root");
        }
        send(&mut hud, &mut Router::default(), vec![]);
        assert_eq!(
            heard.lock().unwrap().volumes,
            [None; 4],
            "showing the levers sets nothing"
        );
        for (k, (name, bus)) in levers.into_iter().enumerate() {
            let id = format!("volume-{name}");
            let [x, y, w, h] = hud.context.element_rect(HUD, &id).context("no lever")?;
            assert!(w > 80.0 && h > 8.0, "{name}: {w}x{h}");
            let mut router = Router::default();
            let at = |hud: &Rig, part: f32| fraction(hud, [x + w * part, y + h / 2.0]);
            // A press on the track moves the bar there, and a drag from it on.
            let middle = at(&hud, 0.5);
            send(&mut hud, &mut router, vec![motion(middle)]);
            send(&mut hud, &mut router, vec![press(Click::LEFT, true, middle)]);
            hud.update([1280, 720], None, None);
            assert_eq!(value(&hud, &format!("volume_{name}")), 50, "{name}: a press");
            let mut last = 50;
            for part in [0.4, 0.3, 0.2, 0.1, -0.5] {
                let to = at(&hud, part);
                send(&mut hud, &mut router, vec![motion(to)]);
                hud.update([1280, 720], None, None);
                let now = value(&hud, &format!("volume_{name}")).as_i64().context("a number")?;
                assert!(now < last, "{name}: {last} to {now}");
                last = now;
            }
            assert_eq!(last, 0, "{name}: dragged past its end");
            let to = at(&hud, 0.5);
            send(&mut hud, &mut router, vec![motion(to), press(Click::LEFT, false, to)]);
            for _ in 0..3 {
                hud.update([1280, 720], None, None);
            }
            let set = heard.lock().unwrap().volumes[bus as usize].context("no volume set")?;
            assert!(
                (set - 0.25).abs() < 0.02,
                "{name}: half way is a quarter's gain, not {set}"
            );
            assert_eq!(
                value(&hud, &format!("volume_{name}")),
                (set.sqrt() * 100.0).round() as i64
            );
            // The levers below it stand where they stood.
            for (below, _) in &levers[k + 1..] {
                assert_eq!(value(&hud, &format!("volume_{below}")), 89, "{below}");
            }
        }
        let heard = heard.lock().unwrap();
        assert_eq!(heard.volumes[BUS_UI as usize], None);
        assert!(heard.plays.is_empty(), "a lever does not click");
        Ok(())
    }

    /// The effect editor's panels take the HUD's place where the settings have
    /// a stage, and each of their controls does what it says.
    #[test]
    #[ignore = "needs the wasm32-wasip1-threads target and installed outline fonts"]
    fn the_effect_editors_controls_work() -> Result<()> {
        const EFFECTS: &str = "ui/effects.rml";
        let _turn = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        let source = Source::from_source_game("skirmish").context("Skirmish has no source UI")?;
        let (mut hud, _) = hearing(&source)?;
        let target = ae_render::module::DeclareTarget {
            width: 1280,
            height: 720,
            color_format: ash::vk::Format::B8G8R8A8_SRGB,
            flags: 0,
            encoding: ae_render::encode::OutputEncoding::Sdr,
            levels: ae_render::encode::DisplayLevels::FLAT,
            working: ae_render::colorspace::WorkingSpace::Bt709,
            gamut: ae_render::colorspace::Gamut::Bt709,
        };
        let settings = "stage.at=100,20,200\nstage.effect=rocket_hit\n";
        hud.wasm.declare(&target, settings, 2)?;
        let step = |hud: &mut Rig| {
            for _ in 0..3 {
                hud.update([1280, 720], None, None);
            }
        };
        let is = |hud: &Rig, field: &str| hud.context.get("stage", field).unwrap_or(Value::Null);
        step(&mut hud);
        assert!(hud.context.element_rect(HUD, "volume-music").is_none(), "no HUD");
        assert_eq!(
            (is(&hud, "effect"), is(&hud, "place")),
            ("rocket_hit".into(), "ground".into())
        );
        assert_eq!(is(&hud, "percent"), 100, "showing the lever sets nothing");
        for (id, field, now) in [
            ("play", "playing", Value::from(false)),
            ("play", "playing", true.into()),
            ("quarter", "speed", "0.25".into()),
            ("gun", "place", "gun".into()),
            ("water", "water", true.into()),
            ("crowd", "crowd", true.into()),
            ("before", "before", true.into()),
            ("keep", "before", false.into()),
        ] {
            click(&mut hud, EFFECTS, id)?;
            step(&mut hud);
            assert_eq!(is(&hud, field), now, "{id}");
        }
        let on = |hud: &Rig| -> Vec<bool> {
            let layers = is(hud, "layers");
            (layers.as_array().into_iter().flatten())
                .map(|l| l["on"] == true)
                .collect()
        };
        for (id, layers) in [
            ("on-0", [false, true]),
            ("on-0", [true, true]),
            ("solo-0", [true, false]),
            ("solo-0", [true, true]),
        ] {
            click(&mut hud, EFFECTS, id)?;
            step(&mut hud);
            assert_eq!(on(&hud), layers, "{id}");
        }
        let [x, y, w, h] = hud.context.element_rect(EFFECTS, "size").context("no lever")?;
        assert!(click_at(&mut hud, [x + w / 2.0, y + h / 2.0]));
        step(&mut hud);
        assert_eq!(is(&hud, "percent"), 200, "half way of 400");
        assert_eq!(hud.take_zoom(), None);
        click(&mut hud, EFFECTS, "close")?;
        step(&mut hud);
        assert_eq!(hud.take_zoom(), Some((25.0, Some([100.0, 205.5]))));
        // The pieces' list, and the effects' again.
        click(&mut hud, EFFECTS, "list-pieces")?;
        step(&mut hud);
        assert_eq!(is(&hud, "lists_effects"), false);
        click(&mut hud, EFFECTS, "list-effects")?;
        step(&mut hud);
        click(&mut hud, EFFECTS, "effect-explosion")?;
        step(&mut hud);
        assert_eq!(
            (is(&hud, "effect"), is(&hud, "place")),
            ("explosion".into(), "ground".into())
        );
        let file = std::fs::read(crate::skirmish_content().join("data/effects.json"))?;
        let file: Value = serde_json::from_slice(&file)?;
        let mut effects = file["effects"].as_array().into_iter().flatten();
        let explosion = effects.find(|e| e["name"] == "explosion").context("no explosion")?;
        let rows = explosion["layers"].as_array().map(Vec::len);
        assert_eq!(Some(on(&hud).len()), rows, "a row for each layer of the file");
        // The keys, and an effect with no layers.
        let mut router = Router::default();
        let space = |down| Input::Key {
            key: ae_ui_sdk::key::SPACE,
            toggle: 0,
            down,
            repeat: false,
            mods: 0,
        };
        send(&mut hud, &mut router, vec![space(true), space(false)]);
        step(&mut hud);
        assert_eq!(is(&hud, "playing"), false);
        click(&mut hud, EFFECTS, "effect-laser_hit")?;
        step(&mut hud);
        assert_eq!((is(&hud, "empty"), is(&hud, "playing")), (true.into(), true.into()));
        Ok(())
    }

    /// The unit on the stage is swapped for another, and its engines turned down.
    #[test]
    #[ignore = "needs the wasm32-wasip1-threads target and installed outline fonts"]
    fn the_effect_editor_swaps_its_unit() -> Result<()> {
        const EFFECTS: &str = "ui/effects.rml";
        let _turn = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        let source = Source::from_source_game("skirmish").context("Skirmish has no source UI")?;
        let (mut hud, _) = hearing(&source)?;
        let target = ae_render::module::DeclareTarget {
            width: 1280,
            height: 720,
            color_format: ash::vk::Format::B8G8R8A8_SRGB,
            flags: 0,
            encoding: ae_render::encode::OutputEncoding::Sdr,
            levels: ae_render::encode::DisplayLevels::FLAT,
            working: ae_render::colorspace::WorkingSpace::Bt709,
            gamut: ae_render::colorspace::Gamut::Bt709,
        };
        let settings = "stage.at=100,20,200\nstage.effect=engine_exhaust\nstage.stands=86,20,200\n\
                        stage.units=robot,2,0,5,7,2,4,1,0,5,0;jet,3,7,5,2,4,-1,0,-4,0,0;gunship,4,7,5,2,3,-1,0,-2,0,0\n";
        hud.wasm.declare(&target, settings, 2)?;
        let press = |hud: &mut Rig, id: &str| -> Result<()> {
            click(hud, EFFECTS, id)?;
            (0..3).for_each(|_| hud.update([1280, 720], None, None));
            Ok(())
        };
        (0..3).for_each(|_| hud.update([1280, 720], None, None));
        let on = |hud: &Rig, field: &str| -> Option<String> {
            let all = hud.context.get("stage", field)?;
            let on = all.as_array()?.iter().find(|u| u["on"] == true)?;
            Some(on["text"].as_str()?.to_owned())
        };
        assert_eq!(
            (on(&hud, "units").as_deref(), on(&hud, "powers").as_deref()),
            (Some("Jet"), Some("Full"))
        );
        press(&mut hud, "power-0")?;
        press(&mut hud, "unit-2")?;
        assert_eq!(
            (on(&hud, "units").as_deref(), on(&hud, "powers").as_deref()),
            (Some("Gunship"), Some("Idle"))
        );
        // The robot has no engines.
        press(&mut hud, "unit-0")?;
        assert_eq!(hud.context.get("stage", "powered"), Some(false.into()));
        Ok(())
    }

    /// A curve of the effect editor's: its graph's points under the pointer, the
    /// file's curves, and what a layer flies toward.
    #[test]
    #[ignore = "needs the wasm32-wasip1-threads target and installed outline fonts"]
    fn the_effect_editor_bends_a_curve() -> Result<()> {
        bends_a_curve(1.0)
    }

    /// The same with panels the desktop has larger: 1280 pixels are 1152 dp then.
    #[test]
    #[ignore = "needs the wasm32-wasip1-threads target and installed outline fonts"]
    fn the_effect_editor_bends_a_curve_on_a_scaled_desktop() -> Result<()> {
        bends_a_curve(2.0)
    }

    fn bends_a_curve(desktop: f32) -> Result<()> {
        let scale = desktop.min(1280.0 / 1152.0);
        const EFFECTS: &str = "ui/effects.rml";
        let _turn = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        let source = Source::from_source_game("skirmish").context("Skirmish has no source UI")?;
        let (mut hud, _) = hearing(&source)?;
        hud.set_desktop(desktop);
        let target = ae_render::module::DeclareTarget {
            width: 1280,
            height: 1400,
            color_format: ash::vk::Format::B8G8R8A8_SRGB,
            flags: 0,
            encoding: ae_render::encode::OutputEncoding::Sdr,
            levels: ae_render::encode::DisplayLevels::FLAT,
            working: ae_render::colorspace::WorkingSpace::Bt709,
            gamut: ae_render::colorspace::Gamut::Bt709,
        };
        hud.wasm
            .declare(&target, "stage.at=100,20,200\nstage.effect=piece:shell_hit\n", 2)?;
        let step = |hud: &mut Rig| {
            for _ in 0..3 {
                hud.update([1280, 1400], None, None);
            }
        };
        let row = |hud: &Rig, id: &str, kind: &str| -> Value {
            let rows = hud.context.get("stage", "rows").unwrap_or(Value::Null);
            let mut rows = rows.as_array().into_iter().flatten();
            rows.find(|r| r["id"] == id && r["kind"] == kind)
                .cloned()
                .unwrap_or_default()
        };
        step(&mut hud);
        assert_eq!(row(&hud, "size_curve", "curve")["text"], "straight");
        click(&mut hud, EFFECTS, "curve-size_curve")?;
        step(&mut hud);
        let dots = |hud: &Rig| row(hud, "size_curve", "graph")["dots"].as_array().map_or(0, Vec::len);
        assert_eq!(dots(&hud), 2);
        // A click between them makes one more there, on the line.
        click(&mut hud, EFFECTS, "graph-bar-size_curve-12")?;
        step(&mut hud);
        assert_eq!(dots(&hud), 3);
        assert_eq!(row(&hud, "size_curve:at", "number")["text"], "0.25");
        assert_eq!(row(&hud, "size_curve:to", "number")["text"], "0.25");
        // It is drawn where it is, and goes with the pointer.
        let place = |hud: &mut Rig, id: &str| hud.context.element_rect(EFFECTS, id).context(id.to_owned());
        let [gx, gy, gw, gh] = place(&mut hud, "graph-of-size_curve")?;
        assert!(
            (gw - 300.0 * scale).abs() < 1.0 && (gh - 72.0 * scale).abs() < 1.0,
            "as knobs.rs has it: {gw} {gh}"
        );
        let [x, y, w, h] = place(&mut hud, "graph-dot-size_curve-1")?;
        let (x, y) = (x + w / 2.0, y + h / 2.0);
        assert!(
            (x - gx - 75.0 * scale).abs() < 2.0 && (y - gy - 54.0 * scale).abs() < 2.0,
            "{x} {y} in {gx} {gy}"
        );
        let mut router = Router::default();
        let at = |hud: &Rig, dx: f32, dy: f32| fraction(hud, [x + dx * scale, y + dy * scale]);
        let start = at(&hud, 0.0, 0.0);
        send(
            &mut hud,
            &mut router,
            vec![motion(start), press(Click::LEFT, true, start)],
        );
        step(&mut hud);
        for part in [0.3, 0.6, 1.0] {
            let to = at(&hud, -45.0 * part, -45.0 * part);
            send(&mut hud, &mut router, vec![motion(to)]);
            step(&mut hud);
        }
        let end = at(&hud, -45.0, -45.0);
        send(&mut hud, &mut router, vec![press(Click::LEFT, false, end)]);
        step(&mut hud);
        assert_eq!(row(&hud, "size_curve:at", "number")["text"], "0.1");
        let to = row(&hud, "size_curve:to", "number")["text"]
            .as_str()
            .map(str::parse::<f64>);
        assert!(matches!(to, Some(Ok(v)) if (0.85..=0.9).contains(&v)), "{to:?}");
        assert_eq!(row(&hud, "size_curve", "curve")["text"], "its own");
        // One undo takes the whole way back.
        click(&mut hud, EFFECTS, "undo")?;
        step(&mut hud);
        assert_eq!(dots(&hud), 3);
        click(&mut hud, EFFECTS, "undo")?;
        step(&mut hud);
        assert_eq!(row(&hud, "size_curve", "curve")["text"], "straight");
        click(&mut hud, EFFECTS, "size_curve:name-pop")?;
        step(&mut hud);
        assert_eq!(row(&hud, "size_curve", "curve")["text"], "pop");
        click(&mut hud, EFFECTS, "size_curve:point-remove")?;
        step(&mut hud);
        assert_eq!(dots(&hud), 3);
        click(&mut hud, EFFECTS, "size_curve:name-straight")?;
        step(&mut hud);
        assert_eq!(hud.context.get("stage", "unsaved"), Some(false.into()));
        // Its aim, and the cone's edges in place of how close it holds to that.
        click(&mut hud, EFFECTS, "curve-size_curve")?;
        step(&mut hud);
        for id in ["aim-back", "within-in a cone"] {
            hud.context.element_rect(EFFECTS, id).context(id)?;
            click(&mut hud, EFFECTS, id)?;
            step(&mut hud);
        }
        assert_eq!(row(&hud, "cone.1", "number")["text"], "30");
        assert_eq!(row(&hud, "up", "number"), Value::Null);
        assert_eq!(hud.context.get("stage", "trouble"), Some("".into()));
        Ok(())
    }

    /// What happens at the ends of the lasers: opened, changed, made one's own; and
    /// the beam that stays on.
    #[test]
    #[ignore = "needs the wasm32-wasip1-threads target and installed outline fonts"]
    fn the_effect_editor_opens_the_end_of_a_laser() -> Result<()> {
        const EFFECTS: &str = "ui/effects.rml";
        let _turn = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        let source = Source::from_source_game("skirmish").context("Skirmish has no source UI")?;
        let (mut hud, _) = hearing(&source)?;
        let target = ae_render::module::DeclareTarget {
            width: 1280,
            height: 1400,
            color_format: ash::vk::Format::B8G8R8A8_SRGB,
            flags: 0,
            encoding: ae_render::encode::OutputEncoding::Sdr,
            levels: ae_render::encode::DisplayLevels::FLAT,
            working: ae_render::colorspace::WorkingSpace::Bt709,
            gamut: ae_render::colorspace::Gamut::Bt709,
        };
        hud.wasm.declare(
            &target,
            "stage.at=100,20,200\nstage.effect=laser_flash\nstage.shots=14,100,20,200;100,186,25,210\n",
            2,
        )?;
        let step = |hud: &mut Rig| {
            for _ in 0..3 {
                hud.update([1280, 1400], None, None);
            }
        };
        let is = |hud: &Rig, field: &str| hud.context.get("stage", field).unwrap_or(Value::Null);
        let row = |hud: &Rig, id: &str| -> Value {
            let rows = is(hud, "rows");
            let mut rows = rows.as_array().into_iter().flatten();
            rows.find(|r| r["id"] == id).cloned().unwrap_or_default()
        };
        let count = |hud: &Rig| is(hud, "layers").as_array().map_or(0, Vec::len);
        let press = |hud: &mut Rig, id: &str| -> Result<()> {
            click(hud, EFFECTS, id)?;
            step(hud);
            Ok(())
        };
        step(&mut hud);
        assert_eq!((is(&hud, "end"), count(&hud)), ("".into(), 1));
        // A shot as far as is asked, and all of it in the picture.
        click(&mut hud, EFFECTS, "range-1")?;
        step(&mut hud);
        let (distance, at) = hud.take_zoom().context("the camera stays")?;
        let [x, z] = at.context("it looks where it did")?;
        assert!((distance - 110.0).abs() < 0.01 && x == 186.0 && (z - 234.2).abs() < 0.01);
        click(&mut hud, EFFECTS, "range-0")?;
        step(&mut hud);
        press(&mut hud, "press-line.impact:edit")?;
        assert_eq!((is(&hud, "end"), count(&hud)), ("beam_impact".into(), 10));
        assert_eq!(row(&hud, "nits")["own"], false, "as the bolts' has it");
        assert_eq!(is(&hud, "shared"), true);
        press(&mut hud, "own-end")?;
        assert_eq!(is(&hud, "end"), "laser_flash_impact");
        assert_eq!(is(&hud, "shared"), false);
        // A lever, half way.
        let [x, y, w, h] = hud.context.element_rect(EFFECTS, "slide-nits").context("no lever")?;
        assert!(click_at(&mut hud, [x + w / 2.0, y + h / 2.0]));
        step(&mut hud);
        assert_eq!(
            (row(&hud, "nits")["own"].clone(), is(&hud, "unsaved")),
            (true.into(), true.into())
        );
        press(&mut hud, "reset-nits")?;
        assert_eq!(row(&hud, "nits")["text"], "15000");
        press(&mut hud, "layer-1")?;
        press(&mut hud, "press-spark:own")?;
        assert_eq!(is(&hud, "trouble"), "");
        assert_eq!(row(&hud, "spark:own"), Value::Null);
        let mut steps = 0;
        while is(&hud, "can_undo") == true && steps < 10 {
            press(&mut hud, "undo")?;
            steps += 1;
        }
        assert_eq!(
            (is(&hud, "end"), is(&hud, "unsaved")),
            ("beam_impact".into(), false.into())
        );
        press(&mut hud, "close-end")?;
        assert_eq!((is(&hud, "end"), count(&hud)), ("".into(), 1));
        // The one that no effect has.
        press(&mut hud, "effect-steady_beam")?;
        assert_eq!(
            (is(&hud, "effect"), is(&hud, "place")),
            ("steady_beam".into(), "shot".into())
        );
        assert_eq!(is(&hud, "beam"), true);
        press(&mut hud, "armour")?;
        assert_eq!((is(&hud, "armour"), is(&hud, "water")), (true.into(), false.into()));
        press(&mut hud, "press-line.muzzle:edit")?;
        assert_eq!(is(&hud, "end"), "steady_muzzle");
        assert_eq!(row(&hud, "life"), Value::Null, "a beam's glow has no end of its own");
        Ok(())
    }

    /// The effect editor's rows change the selected layer, go back and forth,
    /// and are saved: a lever, a number typed, a colour picked, layers added.
    #[test]
    #[ignore = "needs the wasm32-wasip1-threads target and installed outline fonts"]
    fn the_effect_editor_edits_and_saves() -> Result<()> {
        const EFFECTS: &str = "ui/effects.rml";
        let _turn = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        let source = Source::from_source_game("skirmish").context("Skirmish has no source UI")?;
        let (mut hud, _) = hearing(&source)?;
        let target = ae_render::module::DeclareTarget {
            width: 1280,
            height: 2000,
            color_format: ash::vk::Format::B8G8R8A8_SRGB,
            flags: 0,
            encoding: ae_render::encode::OutputEncoding::Sdr,
            levels: ae_render::encode::DisplayLevels::FLAT,
            working: ae_render::colorspace::WorkingSpace::Bt709,
            gamut: ae_render::colorspace::Gamut::Bt709,
        };
        hud.wasm
            .declare(&target, "stage.at=100,20,200\nstage.effect=piece:shell_hit\n", 2)?;
        let step = |hud: &mut Rig| {
            for _ in 0..3 {
                hud.update([1280, 2000], None, None);
            }
        };
        let is = |hud: &Rig, field: &str| hud.context.get("stage", field).unwrap_or(Value::Null);
        let row = |hud: &Rig, id: &str| -> Value {
            let rows = is(hud, "rows");
            let mut rows = rows.as_array().into_iter().flatten();
            rows.find(|r| r["id"] == id).cloned().unwrap_or_default()
        };
        let texts = |hud: &Rig| -> Vec<String> {
            let layers = is(hud, "layers");
            let layers = layers.as_array().into_iter().flatten();
            layers.map(|l| l["text"].as_str().unwrap_or("").to_owned()).collect()
        };
        step(&mut hud);
        assert_eq!(texts(&hud), ["fire · 6", "sparks · 12"]);
        assert_eq!(row(&hud, "count")["text"], "6");
        assert_eq!(
            (is(&hud, "unsaved"), is(&hud, "can_undo")),
            (false.into(), false.into()),
            "showing the levers changes nothing"
        );
        // The list of rows ends within its panel: its last can be scrolled to.
        let bottom = |hud: &mut Rig, id: &str| -> Result<f32> {
            let rect = hud.context.element_rect(EFFECTS, id);
            let [_, y, _, h] = rect.with_context(|| id.to_owned())?;
            Ok(y + h)
        };
        let (rows, panel) = (bottom(&mut hud, "rows")?, bottom(&mut hud, "layers")?);
        assert!(
            rows > panel - 40.0 && rows <= panel,
            "the rows end at {rows} of {panel}"
        );
        // A lever, a quarter of the way.
        let [x, y, w, h] = hud.context.element_rect(EFFECTS, "slide-size.0").context("no lever")?;
        assert!(click_at(&mut hud, [x + w / 4.0, y + h / 2.0]));
        step(&mut hud);
        let size: f64 = row(&hud, "size.0")["text"].as_str().context("a size")?.parse()?;
        assert!(
            (0.2..0.5).contains(&size),
            "{size} a quarter of the way from 0.05 to 100"
        );
        assert_eq!(is(&hud, "unsaved"), true);
        let made = size;
        // One on its way under the pointer: the value follows, as one edit.
        let [x, y, w, h] = (hud.context.element_rect(EFFECTS, "slide-count")).context("no lever")?;
        let at = |hud: &Rig, share: f32| fraction(hud, [x + w * share, y + h / 2.0]);
        let count = |hud: &Rig| -> i64 {
            row(hud, "count")["text"]
                .as_str()
                .map_or(-1, |t| t.parse().unwrap_or(-1))
        };
        let (mut router, start) = (Router::default(), at(&hud, 0.3));
        send(
            &mut hud,
            &mut router,
            vec![motion(start), press(Click::LEFT, true, start)],
        );
        step(&mut hud);
        let mut last = count(&hud);
        for share in [0.4, 0.5, 0.6, 0.7, 0.8] {
            let to = at(&hud, share);
            send(&mut hud, &mut router, vec![motion(to)]);
            step(&mut hud);
            let now = count(&hud);
            assert!(now > last, "{now} after {last}");
            last = now;
        }
        let end = at(&hud, 0.8);
        send(&mut hud, &mut router, vec![press(Click::LEFT, false, end)]);
        step(&mut hud);
        assert_eq!(count(&hud), last);
        assert!((110..=145).contains(&last), "{last} at 0.8 of the way to 200");
        click(&mut hud, EFFECTS, "undo")?;
        step(&mut hud);
        assert_eq!(
            (count(&hud), &row(&hud, "size.0")["text"]),
            (6, &made.to_string().into())
        );
        // A number: each key goes to the field, Enter takes it.
        let typed = |hud: &mut Rig, id: &str, text: &str| -> Result<()> {
            click(hud, EFFECTS, id)?;
            let mut router = Router::default();
            let press = |key, mods| {
                [true, false].map(|down| Input::Key {
                    key,
                    toggle: 0,
                    down,
                    repeat: false,
                    mods,
                })
            };
            let mut keys: Vec<Input> = press(ae_ui_sdk::key::A, ae_ui_sdk::mods::CTRL).into();
            keys.push(Input::Text(text.into()));
            send(hud, &mut router, keys);
            step(hud);
            send(hud, &mut router, press(ae_ui_sdk::key::RETURN, 0).into());
            step(hud);
            Ok(())
        };
        typed(&mut hud, "text-life.0", "0.25")?;
        assert_eq!(row(&hud, "life.0")["text"], "0.25");
        // The keys are the editor's again.
        let ctrl = |key| {
            [true, false].map(|down| Input::Key {
                key,
                toggle: 0,
                down,
                repeat: false,
                mods: ae_ui_sdk::mods::CTRL,
            })
        };
        for (key, life) in [('z', "0.35"), ('y', "0.25")] {
            let key = ae_ui_sdk::key::letter(key).unwrap();
            send(&mut hud, &mut Router::default(), ctrl(key).into());
            step(&mut hud);
            assert_eq!(row(&hud, "life.0")["text"], life);
        }
        typed(&mut hud, "color-color_end", "1 0.5 0.25")?;
        assert_eq!(row(&hud, "color_end")["text"], "1 0.5 0.25");
        // A colour's levers and its palette.
        click(&mut hud, EFFECTS, "levers-color_start")?;
        step(&mut hud);
        assert_eq!(row(&hud, "color_start:hue")["kind"], "number");
        click(&mut hud, EFFECTS, "cell-240,0.7")?;
        step(&mut hud);
        assert_eq!(row(&hud, "color_start:hue")["text"], "240");
        // Saving: refused by a host that does not, then done.
        click(&mut hud, EFFECTS, "save")?;
        step(&mut hud);
        assert!(
            is(&hud, "trouble")
                .as_str()
                .is_some_and(|t| t.contains("only an editor saves"))
        );
        let saved = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let to = saved.clone();
        hud.hud.set_saver(Box::new(move |file, text| {
            to.lock().unwrap().push((file.to_owned(), text.to_owned()));
            Ok(())
        }));
        click(&mut hud, EFFECTS, "save")?;
        step(&mut hud);
        let (file, text) = saved.lock().unwrap().pop().context("nothing saved")?;
        assert_eq!(file, "data/effects.json");
        assert!(text.contains("\"life\": [0.25, 0.9]") && text.contains("\"color_end\": [1.0, 0.5, 0.25, 0.0]"));
        // Layers.
        click(&mut hud, EFFECTS, "undo")?;
        click(&mut hud, EFFECTS, "add")?;
        step(&mut hud);
        click(&mut hud, EFFECTS, "add-picture:smoke")?;
        step(&mut hud);
        assert_eq!(texts(&hud), ["fire · 6", "smoke · 6", "sparks · 12"]);
        assert_eq!((is(&hud, "selected"), is(&hud, "adding")), (1.into(), false.into()));
        click(&mut hud, EFFECTS, "down")?;
        step(&mut hud);
        assert_eq!(texts(&hud), ["fire · 6", "sparks · 12", "smoke · 6"]);
        click(&mut hud, EFFECTS, "remove")?;
        click(&mut hud, EFFECTS, "layer-0")?;
        click(&mut hud, EFFECTS, "duplicate")?;
        step(&mut hud);
        assert_eq!(texts(&hud), ["fire · 6", "fire · 6", "sparks · 12"]);
        // By the keyboard, back to the file's.
        let mut router = Router::default();
        let z = [true, false].map(|down| Input::Key {
            key: ae_ui_sdk::key::letter('z').unwrap(),
            toggle: 0,
            down,
            repeat: false,
            mods: ae_ui_sdk::mods::CTRL,
        });
        for _ in 0..12 {
            send(&mut hud, &mut router, z.to_vec());
            step(&mut hud);
        }
        assert_eq!(texts(&hud), ["fire · 6", "sparks · 12"]);
        assert_eq!(
            (is(&hud, "unsaved"), is(&hud, "can_undo")),
            (false.into(), false.into())
        );
        Ok(())
    }

    /// A hit made from nothing in the effect editor, by clicks alone: a piece of
    /// pictures, moved on the timeline, named, put on a gun and saved.
    #[test]
    #[ignore = "needs the wasm32-wasip1-threads target and installed outline fonts"]
    fn the_effect_editor_makes_a_hit_from_nothing() -> Result<()> {
        const EFFECTS: &str = "ui/effects.rml";
        let _turn = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        let source = Source::from_source_game("skirmish").context("Skirmish has no source UI")?;
        let (mut hud, _) = hearing(&source)?;
        // What is saved is read again.
        let written = Arc::new(Mutex::new(Vec::<(String, String)>::new()));
        let mut vfs = ae_vfs::Vfs::new();
        vfs.mount(ae_sim::build::repo_root().join("games/skirmish/content"))?;
        let (files, over) = (vfs.clone(), written.clone());
        hud.wasm.set_content(Some(ae_store::channel::Content {
            read: Arc::new(move |path| {
                let over = over.lock().unwrap();
                let new = over.iter().rev().find(|(file, _)| file == path);
                // (Two guns have the same hit.)
                let shared = |old: &[u8]| {
                    let text = std::str::from_utf8(old).unwrap();
                    text.replace("heavy_hit", "impact").into_bytes().into()
                };
                new.map_or_else(
                    || match path {
                        "data/weapons.json" => vfs.read(path).ok().map(|old| shared(&old)),
                        _ => vfs.read(path).ok(),
                    },
                    |(_, text)| Some(text.clone().into_bytes().into()),
                )
            }),
            list: Arc::new(move |dir| files.under(dir).unwrap_or_default()),
        }));
        let to = written.clone();
        hud.hud.set_saver(Box::new(move |file, text| {
            to.lock().unwrap().push((file.to_owned(), text.to_owned()));
            Ok(())
        }));
        let target = ae_render::module::DeclareTarget {
            width: 1280,
            height: 1000,
            color_format: ash::vk::Format::B8G8R8A8_SRGB,
            flags: 0,
            encoding: ae_render::encode::OutputEncoding::Sdr,
            levels: ae_render::encode::DisplayLevels::FLAT,
            working: ae_render::colorspace::WorkingSpace::Bt709,
            gamut: ae_render::colorspace::Gamut::Bt709,
        };
        hud.wasm.declare(&target, "stage.at=100,20,200\n", 2)?;
        let step = |hud: &mut Rig| {
            for _ in 0..3 {
                hud.update([1280, 1000], None, None);
            }
        };
        let is = |hud: &Rig, field: &str| hud.context.get("stage", field).unwrap_or(Value::Null);
        let texts = |hud: &Rig| -> Vec<String> {
            let layers = is(hud, "layers");
            let layers = layers.as_array().into_iter().flatten();
            layers.map(|l| l["text"].as_str().unwrap_or("").to_owned()).collect()
        };
        let press = |hud: &mut Rig, id: &str| -> Result<()> {
            click(hud, EFFECTS, id)?;
            step(hud);
            assert_eq!(is(hud, "trouble"), "", "{id}");
            Ok(())
        };
        step(&mut hud);
        press(&mut hud, "new-piece")?;
        assert_eq!((is(&hud, "piece"), is(&hud, "adding")), ("piece".into(), true.into()));
        press(&mut hud, "add-picture:flash")?;
        for picture in ["fireball", "smoke"] {
            press(&mut hud, "add")?;
            press(&mut hud, &format!("add-picture:{picture}"))?;
        }
        assert_eq!(texts(&hud), ["flash · 1", "fireball · 6", "smoke · 6"]);
        press(&mut hud, "layer-1")?;
        press(&mut hud, "picture-flame")?;
        assert_eq!(texts(&hud)[1], "flame · 6");

        // Its bar goes with the pointer, and is where it starts.
        let place = |hud: &mut Rig, id: &str| hud.context.element_rect(EFFECTS, id).context(id.to_owned());
        let [x, y, w, h] = place(&mut hud, "track-1")?;
        let mut router = Router::default();
        let at = |hud: &Rig, dx: f32| fraction(hud, [x + 0.5 * w + dx, y + 0.5 * h]);
        let start = at(&hud, 0.0);
        send(
            &mut hud,
            &mut router,
            vec![motion(start), super::tests::press(Click::LEFT, true, start)],
        );
        step(&mut hud);
        for part in [0.3, 0.6, 1.0] {
            let to = at(&hud, 60.0 * part);
            send(&mut hud, &mut router, vec![motion(to)]);
            step(&mut hud);
        }
        let end = at(&hud, 60.0);
        send(
            &mut hud,
            &mut router,
            vec![super::tests::press(Click::LEFT, false, end)],
        );
        step(&mut hud);
        let now = place(&mut hud, "track-1")?[0];
        assert!((now - x - 60.0).abs() < 3.0, "from {x} to {now}");
        let delay = |hud: &Rig| -> f64 {
            let rows = is(hud, "rows");
            let mut rows = rows.as_array().into_iter().flatten();
            let row = rows.find(|r| r["id"] == "delay").cloned().unwrap_or_default();
            row["text"].as_str().map_or(-1.0, |t| t.parse().unwrap_or(-1.0))
        };
        assert!(delay(&hud) > 0.05, "{}", delay(&hud));
        press(&mut hud, "undo")?;
        assert_eq!(delay(&hud), 0.0, "one undo for the whole way");
        press(&mut hud, "redo")?;

        // Its name: Enter takes it.
        click(&mut hud, EFFECTS, "piece-name")?;
        let key = |key, mods| {
            [true, false].map(|down| Input::Key {
                key,
                toggle: 0,
                down,
                repeat: false,
                mods,
            })
        };
        let mut keys: Vec<Input> = key(ae_ui_sdk::key::A, ae_ui_sdk::mods::CTRL).into();
        keys.push(Input::Text("big boom".into()));
        send(&mut hud, &mut Router::default(), keys);
        step(&mut hud);
        send(&mut hud, &mut Router::default(), key(ae_ui_sdk::key::RETURN, 0).into());
        step(&mut hud);
        assert_eq!(
            (is(&hud, "open"), is(&hud, "piece")),
            ("piece:big_boom".into(), "big boom".into())
        );

        // On the gun, in the place of what it had.
        press(&mut hud, "weapon:heavy_gun")?;
        assert_eq!((is(&hud, "effect"), texts(&hud).len()), ("impact".into(), 1));
        press(&mut hud, "add")?;
        press(&mut hud, "add-piece:big_boom")?;
        assert_eq!(is(&hud, "effect"), "heavy_gun_hit");
        press(&mut hud, "layer-0")?;
        press(&mut hud, "remove")?;
        assert_eq!(texts(&hud), ["big boom"]);
        press(&mut hud, "press-piece:open")?;
        assert_eq!(is(&hud, "open"), "piece:big_boom");
        press(&mut hud, "save")?;
        // (The next event has the other file go; the client sends one all the
        // time, `effects::BEATS`.)
        press(&mut hud, "layer-0")?;
        press(&mut hud, "layer-1")?;
        assert_eq!((is(&hud, "error"), is(&hud, "trouble")), ("".into(), "".into()));
        let written = written.lock().unwrap();
        let names: Vec<_> = written.iter().map(|w| w.0.as_str()).collect();
        assert_eq!(names, ["data/effects.json", "data/weapons.json"]);
        assert!(written[0].1.contains("heavy_gun_hit") && written[1].1.contains("\"heavy_gun_hit\""));
        Ok(())
    }

    /// Picking units plays the HUD's `select`; a right click on the world
    /// with units picked (an order) plays `order`; neither without.
    #[test]
    #[ignore = "needs the wasm32-wasip1-threads target and installed outline fonts"]
    fn skirmish_sounds_a_selection_and_an_order() -> Result<()> {
        use ae_render_abi::module::audio::BUS_UI;
        let _turn = RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        let source = Source::from_source_game("skirmish").context("Skirmish has no source UI")?;
        let (mut hud, heard) = hearing(&source)?;
        // World (x, y) at the same drawable pixel at 800×450.
        let camera = Camera {
            extent: glam::Vec2::splat(4096.0),
            matrix: glam::Mat4::from_cols(
                glam::Vec4::new(1.0 / 400.0, 0.0, 0.0, 0.0),
                glam::Vec4::new(0.0, 0.0, 1.0 / 1000.0, 0.0),
                glam::Vec4::new(0.0, 1.0 / 225.0, 0.0, 0.0),
                glam::Vec4::new(-1.0, -1.0, 0.0, 1.0),
            ),
            ground: Arc::new(|_, _| 0.0),
        };
        let units = [(7, RowState::Own, 500.0, 300.0)];
        let v = hud.frame(0, 0, 30, &units);
        hud.update([800, 450], v, Some(camera));
        let at = |x: f32, y: f32| (x / 800.0, y / 450.0);
        let mut router = Router::default();
        let mut press = |hud: &mut Rig, button, (x, y): (f32, f32)| {
            let input = |down| Input::Button {
                button,
                down,
                x,
                y,
                mods: 0,
            };
            send(hud, &mut router, vec![input(true), input(false)]);
            let mut heard = heard.lock().unwrap();
            let plays = std::mem::take(&mut heard.plays);
            plays
                .iter()
                .map(|p| {
                    assert_eq!(p.bus, BUS_UI);
                    heard.paths[p.sound as usize].clone()
                })
                .collect::<Vec<_>>()
        };
        // Open ground, clear of the panels and of the unit.
        let ground = at(400.0, 200.0);
        assert!(press(&mut hud, Click::RIGHT, ground).is_empty(), "no units: no order");
        assert_eq!(press(&mut hud, Click::LEFT, at(502.0, 301.0)), ["audio/select.wav"]);
        assert_eq!(press(&mut hud, Click::RIGHT, ground), ["audio/order.wav"]);
        assert!(
            press(&mut hud, Click::LEFT, ground).is_empty(),
            "empty ground picks none"
        );
        assert!(press(&mut hud, Click::RIGHT, ground).is_empty());
        Ok(())
    }

    fn value(hud: &Rig, field: &str) -> Value {
        hud.context.get("hud", field).unwrap_or(Value::Null)
    }

    fn click(hud: &mut Rig, document: &str, id: &str) -> Result<()> {
        let [x, y, w, h] = hud
            .context
            .element_rect(document, id)
            .with_context(|| format!("no element {id} in {document}"))?;
        ensure!(click_at(hud, [x + w / 2.0, y + h / 2.0]), "{id} did not take the click");
        Ok(())
    }

    /// Returns true when the UI took the click: an element was under it.
    /// (Skirmish claims the left button, so a world click is not a sign.)
    fn click_at(hud: &mut Rig, at: [f32; 2]) -> bool {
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

    fn send(hud: &mut Rig, router: &mut Router, inputs: Vec<Input>) -> WindowEvents {
        let mut events = WindowEvents {
            inputs,
            ..WindowEvents::default()
        };
        hud.input(router, &mut events);
        events
    }

    fn fraction(hud: &Rig, [x, y]: [f32; 2]) -> (f32, f32) {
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
