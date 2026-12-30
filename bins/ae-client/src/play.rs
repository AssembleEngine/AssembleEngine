//! The game's client step: everything the player's input drives, run on the
//! render thread at the top of each frame, before the scene's `frame`
//! (`ae_render::scene::ClientStep`). The main thread only pumps SDL: it
//! sends each batch of window events here through a channel and does what
//! [`Request`]s ask of the window.
//!
//! A step takes the queued input, lets the HUD (the client module's UI half)
//! take its share first, and acts on the rest: the camera moves, the
//! toggles flip. The orders are the module's: it sends the game's command
//! records itself, and the step hands them to the sim. Then the UI's documents
//! are drawn for the tail when they changed.
//!
//! While the game's menu is open ([`crate::menu`]) it alone gets the input: the
//! HUD goes on under it, and what stands still is what the game asked.

use crate::hud::{Camera, Hud, Source};
use crate::input::Router;
use crate::menu::{self, Menu, Open};
use crate::saves;
use crate::settings::Settings;
use crate::sim::{self, PlayersFeed, SimSpeed, UiInput, UiQueue, UiViewFeed};
use ae_render::scene::{ClientStep, ModuleUi};
use ae_render::terrain::view::{TerrainSource, TerrainView};
use ae_render::window::{CursorSheet, HeldKeys, WindowEvents, keys};
use ae_ui_sdk::{Action, Command, Event, Pause};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// One batch of window input, as the main thread saw it.
pub struct Input {
    pub events: WindowEvents,
    /// The movement keys held when the batch was pumped (SDL's keyboard
    /// state is the main thread's).
    pub held: HeldKeys,
    /// Where the cursor was (the window's fractions), if over it.
    pub cursor: Option<(f32, f32)>,
    /// The desktop's scale (`SdlWindow::desktop_scale`).
    pub desktop: f32,
}

/// What a step asks of the window (main thread).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Request {
    Quit,
    /// The player leaves the match: to the start menu, if there is one.
    Leave,
    /// Begin a match with the settings as they are.
    Start,
    /// Go on with the match saved in this image.
    Load(PathBuf),
    /// A setting that takes effect at once has another value.
    Apply,
    /// Ctrl+U: HDR on or off.
    ToggleHdr,
    /// Ctrl+V: vsync on or off.
    ToggleVsync,
    /// The F8 key: GPU profiling on or off.
    ToggleProfile,
    /// Ctrl+P, after the camera line: the GPU profile's table (while
    /// profiling).
    PrintProfile,
    /// A UI text field took or left the keyboard.
    TextInput(bool),
    /// The game's pointer image (`None`: the system's).
    Cursor(Option<Arc<CursorSheet>>),
}

/// What the window could not do for the UI, and why.
pub type Refusal = (Action, String);

/// The world's side of the client.
pub struct World {
    pub terrain: Arc<Mutex<TerrainView>>,
    pub source: Arc<TerrainSource>,
    pub ui: UiQueue,
    pub sim_speed: SimSpeed,
    /// The observer's view (with a HUD).
    pub view: Option<UiViewFeed>,
    /// A network game's players.
    pub players: Option<PlayersFeed>,
    pub water_volume: bool,
    /// Y may switch the observer (not in a network game, where it is the
    /// player).
    pub observer: bool,
    /// `--exercise`: explosions around the camera's target every second.
    pub exercise: bool,
    /// How close the wheel brings the camera (`None`: the game's limit).
    pub closest: Option<f32>,
    /// Saves content files for the module (the effect editor).
    pub saver: Option<crate::hud::Saver>,
    /// The client's settings (`None`: they are not the game's to change).
    pub settings: Option<Settings>,
    /// The game's menu, and whether the client began with it.
    pub menu: Option<menu::From>,
    pub has_start: bool,
    /// The game's name, the settings its match was made with, and where its
    /// saves are asked for (`None`: this match has none).
    pub game: String,
    pub made: BTreeMap<String, String>,
    pub jobs: Option<saves::Jobs>,
    /// Why another match could not begin, for whoever asked.
    pub failures: Receiver<Refusal>,
}

/// A save's name, and whether it is written.
type Saved = (String, anyhow::Result<()>);

pub struct Play {
    inputs: Receiver<Input>,
    requests: Sender<Request>,
    hud: Option<Hud>,
    router: Router,
    world: World,
    held: HeldKeys,
    /// The wheel's glide (`crate::Zoom`).
    zoom: crate::Zoom,
    cursor: Option<(f32, f32)>,
    typing: bool,
    menu: Option<Menu>,
    /// The menu asked for while its module was loading.
    wanted: Option<(String, Pause)>,
    /// The menu was open in the last frame.
    was_open: bool,
    /// How the saves went.
    saved: (Sender<Saved>, Receiver<Saved>),
    /// Counts the scene's stops: each keeps a picture of its own.
    stops: u64,
    shown: Option<Arc<CursorSheet>>,
    last: Instant,
    started: Instant,
    last_boom: Instant,
}

impl Play {
    /// Made on the render thread (the HUD's RmlUi context is this
    /// thread's).
    pub fn new(
        inputs: Receiver<Input>,
        requests: Sender<Request>,
        hud: Option<(Source, bool)>,
        mut world: World,
    ) -> anyhow::Result<Self> {
        let mut hud = hud.map(|(source, watch)| Hud::new(&source, watch)).transpose()?;
        if let (Some(hud), Some(saver)) = (&mut hud, world.saver.take()) {
            hud.set_saver(saver);
        }
        let menu = match (&hud, world.menu.take(), &world.settings) {
            (Some(hud), Some(from), Some(settings)) => {
                Some(Menu::new(hud.beside(true)?, from, settings.clone(), &world.game))
            }
            _ => None,
        };
        Ok(Self {
            inputs,
            requests,
            menu,
            wanted: None,
            was_open: false,
            saved: std::sync::mpsc::channel(),
            stops: 0,
            shown: None,
            hud,
            router: Router::default(),
            held: HeldKeys::default(),
            zoom: crate::Zoom {
                closest: world.closest,
                ..crate::Zoom::default()
            },
            world,
            cursor: None,
            typing: false,
            last: Instant::now(),
            started: Instant::now(),
            last_boom: Instant::now(),
        })
    }

    /// The queued batches as one, in order.
    fn take_input(&mut self) -> WindowEvents {
        let mut events = WindowEvents::default();
        for input in self.inputs.try_iter() {
            events.inputs.extend(input.events.inputs);
            self.held = input.held;
            self.cursor = input.cursor;
            let menu = self.menu.as_mut().map(Menu::hud);
            for hud in self.hud.iter_mut().chain(menu) {
                hud.set_desktop(input.desktop);
            }
        }
        events
    }

    fn request(&self, request: Request) {
        // The window is gone when the receiver is: nothing to ask.
        let _ = self.requests.send(request);
    }

    fn menu_open(&mut self) -> bool {
        self.menu.as_mut().is_some_and(|m| m.opened().is_some())
    }

    /// Have what the game asked stand still, and return what does.
    fn hold(&mut self, pause: Pause) -> Pause {
        let sim = self.world.sim_speed.hold(pause.sim);
        self.world.terrain.lock().unwrap_or_else(|p| p.into_inner()).paused = self.world.sim_speed.paused();
        self.stops += 1;
        Pause {
            sim,
            scene: pause.scene,
        }
    }

    /// Open the menu that was asked for, once its module has loaded, or tell
    /// the HUD that it will not open.
    fn open_wanted(&mut self) {
        let Some(menu) = &mut self.menu else { return };
        if self.wanted.is_none() || !menu.settled() {
            return;
        }
        let Some((name, pause)) = self.wanted.take() else {
            return;
        };
        if !menu.works() {
            return self.menu_failed(name);
        }
        let pause = self.hold(pause);
        let speed = &self.world.sim_speed;
        if let Some(settings) = &self.world.settings
            && !speed.is_fixed()
        {
            settings.note_speed(speed.current());
        }
        let (online, has_start) = (speed.is_fixed(), self.world.has_start);
        if let Some(menu) = &mut self.menu {
            menu.open(Open {
                name,
                pause,
                in_match: true,
                online,
                has_start,
            });
        }
    }

    fn menu_failed(&mut self, name: String) {
        if let Some(hud) = &mut self.hud {
            hud.tell(Event::Failed {
                action: Action::OpenMenu,
                target: name,
            });
        }
    }

    fn close_menu(&mut self) {
        self.wanted = None;
        if self.menu_open() {
            self.hold(Pause::NONE);
            if let Some(menu) = &mut self.menu {
                menu.close();
            }
        }
    }

    /// Do what the HUD (or the menu, `by_menu`) asked of the client.
    fn answer(&mut self, ask: Command, by_menu: bool) {
        match ask {
            Command::OpenMenu { name, pause } => match &self.menu {
                Some(menu) if menu.works() => self.wanted = Some((name, pause)),
                _ => self.menu_failed(name),
            },
            Command::SetPause { pause } => {
                let open = self.menu_open();
                let answer = match open {
                    true => Event::Paused {
                        pause: self.hold(pause),
                    },
                    false => Event::Failed {
                        action: Action::SetPause,
                        target: "no menu is open".into(),
                    },
                };
                if let (Event::Paused { pause }, Some(open)) = (&answer, self.menu.as_mut().and_then(Menu::opened)) {
                    open.pause = *pause;
                }
                if let Some(asker) = self.asker(by_menu) {
                    asker.tell(answer);
                }
            }
            Command::CloseMenu => self.close_menu(),
            Command::Configure { setting, value } => {
                let settings = self.world.settings.clone();
                let speed = setting == "sim-speed";
                let Some(asker) = self.asker(by_menu) else { return };
                if menu::configure(settings.as_ref(), asker, setting.clone(), &value) {
                    if let (Some(hud), Some(value)) =
                        (&mut self.hud, settings.as_ref().and_then(|s| s.at_once(&setting)))
                    {
                        hud.give(setting, value, by_menu);
                    }
                    if speed && let Some(given) = settings.and_then(|s| s.given().ok()) {
                        self.world.sim_speed.go_at(given.o.sim_speed);
                    }
                    self.request(Request::Apply);
                }
            }
            Command::Start => self.request(Request::Start),
            Command::Quit => self.request(Request::Quit),
            Command::SaveMatch { save } => {
                if let Err(error) = self.save(save) {
                    self.refuse(by_menu, Action::SaveMatch, &error);
                }
            }
            Command::LoadMatch { save } => {
                let saves = self.menu.as_ref().and_then(|m| m.saves.as_deref());
                match saves::path(saves, &save) {
                    Ok(image) => self.request(Request::Load(image)),
                    Err(error) => self.refuse(by_menu, Action::LoadMatch, &error),
                }
            }
            Command::DeleteSave { save } => {
                if let Some(menu) = &mut self.menu {
                    menu.delete_save(&save);
                }
            }
            _ => {}
        }
    }

    fn refuse(&mut self, by_menu: bool, action: Action, error: &anyhow::Error) {
        if let Some(asker) = self.asker(by_menu) {
            asker.tell(menu::refused(action, error));
        }
    }

    /// Have the sim thread save the match.
    fn save(&self, name: String) -> anyhow::Result<()> {
        saves::check(self.world.sim_speed.is_fixed(), self.world.jobs.is_some())?;
        let dir = self.menu.as_ref().and_then(|m| m.saves.as_deref());
        let image = saves::path(dir, &name)?;
        let camera = self.world.terrain.lock().unwrap_or_else(|p| p.into_inner()).camera;
        let job = saves::Job {
            name,
            image,
            game: self.world.game.clone(),
            settings: self.world.made.clone(),
            camera: Some([
                camera.target.x,
                camera.target.y,
                camera.distance,
                camera.yaw,
                camera.pitch,
            ]),
            done: self.saved.0.clone(),
        };
        if let Some(jobs) = &self.world.jobs {
            jobs.lock().unwrap_or_else(|p| p.into_inner()).push(job);
        }
        Ok(())
    }

    /// Tell whoever has the input now how the saves went.
    fn tell_saved(&mut self, open: bool) {
        while let Ok((save, written)) = self.saved.1.try_recv() {
            let event = match written {
                Ok(()) => {
                    println!("saved as {save:?}");
                    Event::Saved { save }
                }
                Err(error) => {
                    eprintln!("{save:?} is not saved: {error:#}");
                    menu::refused(Action::SaveMatch, &error)
                }
            };
            if let Some(asker) = self.asker(open) {
                asker.tell(event);
            }
            if open && let Some(menu) = &mut self.menu {
                menu.tell_saves();
            }
        }
    }

    fn asker(&mut self, by_menu: bool) -> Option<&mut Hud> {
        match by_menu {
            true => self.menu.as_mut().map(Menu::hud),
            false => self.hud.as_mut(),
        }
    }

    /// The UI's new frame: the HUD's, and an open menu's over it.
    fn frame(&mut self) -> Option<Arc<ae_ui::Frame>> {
        let open = self.menu_open();
        let was = std::mem::replace(&mut self.was_open, open);
        let hud = self.hud.as_mut()?;
        let new = hud.take_frame();
        match &mut self.menu {
            Some(menu) if open => {
                let menu = menu.hud();
                let over = menu.take_frame();
                if new.is_none() && over.is_none() {
                    return None;
                }
                let both = crate::hud::stacked(hud, menu);
                // (Either may have been drawn again for the other's glyphs.)
                hud.take_frame();
                menu.take_frame();
                both
            }
            _ if was => {
                let alone = hud.current();
                hud.take_frame();
                alone
            }
            _ => new,
        }
    }
}

impl ClientStep for Play {
    fn step(&mut self, module: &mut ModuleUi<'_>, extent: [u32; 2]) -> Option<Arc<ae_ui::Frame>> {
        let mut events = self.take_input();
        let size = (extent[0], extent[1]);
        let was_open = self.menu_open();
        if let Some(menu) = &mut self.menu {
            // (A menu that stopped takes its rebuilt module here.)
            menu.settled();
        }
        self.open_wanted();
        let open = self.menu_open();
        // An open menu takes the batch, and the HUD lets go of its presses.
        let mut menus = WindowEvents::default();
        if open {
            menus = std::mem::replace(
                &mut events,
                match was_open {
                    true => WindowEvents::default(),
                    false => menu::lost(),
                },
            );
            self.held = HeldKeys::default();
            self.cursor = None;
        }
        while let Ok((action, target)) = self.world.failures.try_recv() {
            if let Some(asker) = self.asker(open) {
                asker.tell(Event::Failed { action, target });
            }
        }
        self.tell_saved(open);
        // Escape is a running HUD's, when it has a menu to open with it.
        self.router.keeps_escape =
            self.hud.as_ref().is_some_and(Hud::running) && self.menu.as_ref().is_some_and(Menu::works);
        // The game UI takes its share of the input first; `events` keeps the world's.
        match &mut self.hud {
            Some(hud) => {
                let view = self
                    .world
                    .view
                    .as_ref()
                    .and_then(|feed| *feed.lock().unwrap_or_else(|p| p.into_inner()));
                let camera = {
                    let terrain = *self.world.terrain.lock().unwrap_or_else(|p| p.into_inner());
                    Some(crate::hud_camera(&terrain, &self.world.source, size))
                };
                if let Some(feed) = &self.world.players {
                    let players = feed.lock().unwrap_or_else(|p| p.into_inner()).clone();
                    hud.set_players(&players);
                }
                hud.update(module, extent, view, camera);
                hud.input(module, &mut self.router, &mut events);
            }
            None => self.router.route(&mut events, &mut ()),
        }
        if open {
            if let Some(menu) = &mut self.menu {
                menu.step(extent, &mut menus);
                events = menus;
            }
            for ask in self.asker(true).map(Hud::take_asks).unwrap_or_default() {
                self.answer(ask, true);
            }
            if self.menu.as_ref().is_some_and(|m| !m.works()) {
                // It stopped: the match goes on without it.
                let name = self.menu.as_mut().and_then(Menu::opened).map(|o| o.name.clone());
                self.close_menu();
                self.menu_failed(name.unwrap_or_default());
            }
        }
        for ask in self.asker(false).map(Hud::take_asks).unwrap_or_default() {
            self.answer(ask, false);
        }
        // The orders the client module sent (it owns the buttons that give
        // them), for the sim with the observer epoch they were made in.
        if let Some(hud) = &mut self.hud {
            let sent = hud.take_sent();
            if !sent.is_empty() {
                let mut ui = self.world.ui.lock().unwrap_or_else(|p| p.into_inner());
                ui.extend(
                    sent.into_iter()
                        .map(|(epoch, stream, bytes)| UiInput::Send { stream, bytes, epoch }),
                );
            }
        }
        let over = match self.menu_open() {
            true => self.menu.as_ref().and_then(Menu::cursor),
            false => self.hud.as_ref().and_then(Hud::cursor),
        };
        if let Some(cursor) = menu::changed(&mut self.shown, over) {
            self.request(Request::Cursor(cursor));
        }
        if events.typing != self.typing {
            self.typing = events.typing;
            self.request(Request::TextInput(self.typing));
        }
        if events.quit {
            self.request(Request::Quit);
        }
        let left = |hud: Option<&mut Hud>| hud.is_some_and(Hud::take_leave);
        if left(self.menu.as_mut().map(Menu::hud)) | left(self.hud.as_mut()) {
            self.request(Request::Leave);
        }
        if events.pressed & keys::U != 0 {
            self.request(Request::ToggleHdr);
        }
        if events.pressed & keys::V != 0 {
            self.request(Request::ToggleVsync);
        }
        let rematch = self.hud.as_mut().is_some_and(Hud::take_rematch);
        if rematch {
            let mut ui = self.world.ui.lock().unwrap_or_else(|p| p.into_inner());
            ui.push(UiInput::Rematch);
        }
        // A new match does not begin paused.
        if events.pressed & keys::PAUSE != 0 || rematch && self.world.sim_speed.paused_by_player() {
            let paused = self.world.sim_speed.toggle_pause();
            self.world.terrain.lock().unwrap_or_else(|p| p.into_inner()).paused = self.world.sim_speed.paused();
            println!(
                "simulation {}",
                match paused {
                    _ if self.world.sim_speed.is_fixed() => "running: a network game has no pause",
                    true => "paused",
                    false => "running",
                }
            );
        }
        let dt = self.last.elapsed().as_secs_f32().min(0.1);
        self.last = Instant::now();
        {
            let mut view = self.world.terrain.lock().unwrap_or_else(|p| p.into_inner());
            if let Some((distance, at)) = self.hud.as_mut().and_then(Hud::take_zoom) {
                if let Some(at) = at {
                    view.camera.target = at.into();
                }
                self.zoom.glide(view.camera.distance, distance);
            }
            let held = match events.typing {
                true => HeldKeys::default(),
                false => crate::edge_pan(self.held, self.cursor, size),
            };
            crate::steer(
                held,
                size,
                &events,
                &mut view,
                &self.world.source,
                dt,
                &self.world.sim_speed,
                self.world.water_volume,
                &mut self.zoom,
            );
            // X: an explosion under the cursor; `--exercise`: three around
            // the camera's target every second (the module draws them).
            let seed = self.started.elapsed().as_nanos() as u32;
            if events.pressed & keys::X != 0 {
                let at = self
                    .cursor
                    .and_then(|(x, y)| crate::ground_at(&view, &self.world.source, size, x, y));
                match at {
                    Some(at) => explode_around(&mut view, &self.world.source, at, 1, seed),
                    None => println!("Ctrl+X: the cursor is not over the map; no explosion"),
                }
            }
            if self.world.exercise && !self.world.sim_speed.paused() && self.last_boom.elapsed().as_secs_f32() >= 1.0 {
                let target = view.camera.target;
                explode_around(&mut view, &self.world.source, target, 3, seed);
                self.last_boom = Instant::now();
            }
        }
        if events.pressed & keys::F8 != 0 {
            self.request(Request::ToggleProfile);
        }
        // After `steer` printed the camera line.
        if events.pressed & keys::P != 0 {
            self.request(Request::PrintProfile);
        }
        if self.world.observer && events.pressed & keys::Y != 0 {
            self.world
                .ui
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(sim::UiInput::NextObserver);
        }
        self.frame()
    }

    fn still(&self) -> Option<u64> {
        let open = self.menu.as_ref().and_then(|m| m.shown())?;
        open.pause.scene.then_some(self.stops)
    }
}

/// `count` explosions scattered around `target` (over 120 m when more than
/// one; seeded, master's `explode_around`), each a land explosion or, where
/// the ground is under the map's water, a water hit: queued for the next
/// frame (`FrameData::shells`, at most three).
fn explode_around(view: &mut TerrainView, source: &TerrainSource, target: glam::Vec2, count: u32, seed: u32) {
    for k in 0..count {
        let h = (seed ^ k.wrapping_mul(0x9e37_79b9)).wrapping_mul(0x85eb_ca6b);
        let spread = if count > 1 { 120.0 } else { 0.0 };
        let at = target
            + glam::Vec2::new(
                ((h & 0xffff) as f32 / 65535.0 - 0.5) * spread,
                ((h >> 16) as f32 / 65535.0 - 0.5) * spread,
            );
        let scale = 0.8 + (h % 7) as f32 * 0.2;
        let water = source
            .info
            .water_level
            .is_some_and(|level| source.height_at(at) < level);
        view.shell(at.x, at.y, scale, h, water);
    }
}

/// A capture's client step: the HUD over the view the capture sets, with no
/// input.
pub struct Capture {
    hud: Hud,
    view: Arc<Mutex<Option<sim::UiView>>>,
}

impl Capture {
    pub fn new(source: &Source, view: Arc<Mutex<Option<sim::UiView>>>) -> anyhow::Result<Self> {
        Ok(Self {
            hud: Hud::new(source, false)?,
            view,
        })
    }
}

impl ClientStep for Capture {
    fn step(&mut self, module: &mut ModuleUi<'_>, extent: [u32; 2]) -> Option<Arc<ae_ui::Frame>> {
        let view = *self.view.lock().unwrap_or_else(|p| p.into_inner());
        self.hud.update(module, extent, view, None::<Camera>);
        self.hud.take_frame()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::UiView;
    use ae_render::module::SceneWasm;
    use ae_render::window::{Click, Input, ui_keys};
    use std::collections::BTreeSet;
    use std::sync::mpsc::channel;

    fn source() -> Arc<TerrainSource> {
        Arc::new(crate::nav_source(&ae_nav::scenario::coast_terrain(256)))
    }

    struct Rig {
        play: Play,
        terrain: Arc<Mutex<TerrainView>>,
        source: Arc<TerrainSource>,
        cursor: Option<(f32, f32)>,
        inputs: Sender<super::Input>,
        requests: Receiver<Request>,
        orders: UiQueue,
        view: UiViewFeed,
        speed: SimSpeed,
        wasm: Option<SceneWasm>,
        generation: u64,
        desktop: f32,
    }

    impl Rig {
        fn new(hud: Option<Source>) -> anyhow::Result<Self> {
            let source = source();
            let mut terrain = TerrainView::new(&source);
            let (w, h) = source.info.extent();
            terrain.camera.target = glam::Vec2::new(w * 0.5, h * 0.5);
            terrain.camera.pitch = 0.9;
            terrain.camera.distance = w * 0.3;
            let (inputs, received) = channel();
            let (asked, requests) = channel();
            let (orders, view, speed) = (UiQueue::default(), UiViewFeed::default(), SimSpeed::default());
            let terrain = Arc::new(Mutex::new(terrain));
            let world = World {
                terrain: terrain.clone(),
                source: source.clone(),
                ui: orders.clone(),
                sim_speed: speed.clone(),
                view: Some(view.clone()),
                players: None,
                water_volume: false,
                observer: true,
                exercise: false,
                closest: None,
                saver: None,
                settings: None,
                menu: None,
                has_start: false,
                game: "skirmish".into(),
                made: BTreeMap::new(),
                jobs: None,
                failures: channel().1,
            };
            let wasm = match hud {
                Some(_) => Some(SceneWasm::load(
                    &ae_render::module::engine(),
                    &ae_render::module::build("skirmish")?,
                )?),
                None => None,
            };
            Ok(Self {
                play: Play::new(received, asked, hud.map(|source| (source, false)), world)?,
                terrain,
                source,
                cursor: None,
                inputs,
                requests,
                orders,
                view,
                speed,
                wasm,
                generation: 0,
                desktop: 1.0,
            })
        }

        /// One batch of input, then one step.
        fn step(&mut self, inputs: Vec<Input>) {
            self.inputs
                .send(super::Input {
                    events: WindowEvents {
                        inputs,
                        ..WindowEvents::default()
                    },
                    held: HeldKeys::default(),
                    cursor: self.cursor,
                    desktop: self.desktop,
                })
                .unwrap();
            let mut module = ModuleUi::new(self.wasm.as_mut(), self.generation);
            self.play.step(&mut module, [1600, 900]);
        }

        fn orders(&self) -> Vec<UiInput> {
            std::mem::take(&mut *self.orders.lock().unwrap())
        }
    }

    fn key(key: u8, toggle: u32) -> [Input; 2] {
        [true, false].map(|down| Input::Key {
            key,
            toggle,
            down,
            repeat: false,
            mods: 0,
        })
    }

    fn click(button: u8, (x, y): (f32, f32)) -> [Input; 2] {
        [true, false].map(|down| Input::Button {
            button,
            down,
            x,
            y,
            mods: 0,
        })
    }

    /// Without a HUD: the window's keys come back as requests (P's after
    /// the camera line), a click orders nothing (orders are the client
    /// module's), Y asks for the next observer and pause pauses.
    #[test]
    fn the_step_turns_the_world_input_into_requests_and_orders() -> anyhow::Result<()> {
        let mut rig = Rig::new(None)?;
        rig.step(
            [
                key(ui_keys::ESCAPE, 0),
                key(0, keys::U),
                key(0, keys::V),
                key(0, keys::F8),
                key(0, keys::P),
            ]
            .concat(),
        );
        assert_eq!(
            rig.requests.try_iter().collect::<Vec<_>>(),
            [
                Request::Quit,
                Request::ToggleHdr,
                Request::ToggleVsync,
                Request::ToggleProfile,
                Request::PrintProfile
            ]
        );
        rig.step(click(Click::RIGHT, (0.5, 0.5)).into());
        rig.step(click(Click::LEFT, (0.5, 0.5)).into());
        assert!(rig.orders().is_empty(), "no module: no orders");
        rig.step(key(0, keys::Y).into());
        assert!(matches!(rig.orders()[..], [UiInput::NextObserver]));
        rig.step(key(0, keys::PAUSE).into());
        assert!(rig.speed.paused());
        Ok(())
    }

    /// X sets off an explosion under the cursor in the next frame (none off
    /// the map), over water or land as the host's heights say.
    #[test]
    fn x_sets_off_an_explosion_under_the_cursor() -> anyhow::Result<()> {
        let mut rig = Rig::new(None)?;
        rig.step(key(0, keys::X).into());
        assert_eq!(rig.terrain.lock().unwrap().shells, [[0; 4]; 3], "no cursor: none");
        let level = rig.source.info.water_level.expect("the coast has water");
        let mut kinds = BTreeSet::new();
        for x in [0.2, 0.5, 0.8] {
            rig.cursor = Some((x, 0.5));
            rig.step(key(0, keys::X).into());
            let shells = std::mem::take(&mut rig.terrain.lock().unwrap().shells);
            let [s, rest @ ..] = shells;
            assert!(
                rest.iter().all(|r| r[2] == 0) && f32::from_bits(s[2]) > 0.0,
                "{shells:?}"
            );
            let at = glam::Vec2::new(f32::from_bits(s[0]), f32::from_bits(s[1]));
            let water = s[3] & ae_render_abi::module::SHELL_WATER != 0;
            assert_eq!(water, rig.source.height_at(at) < level, "at {at}");
            kinds.insert(water);
        }
        println!("over water, over land: {kinds:?}");
        Ok(())
    }

    /// Skirmish's one-unit `Order`s in `orders` (the records the module
    /// sent): (epoch, unit, kind, options, target).
    fn unit_commands(orders: &[UiInput]) -> Vec<(u64, u64, u32, u32, u64)> {
        let stream = ae_abi::name_id("Order");
        let word = |b: &[u8], at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap());
        let long = |b: &[u8], at: usize| u64::from_le_bytes(b[at..at + 8].try_into().unwrap());
        orders
            .iter()
            .flat_map(|o| match o {
                UiInput::Send {
                    stream: s,
                    bytes,
                    epoch,
                } if *s == stream => bytes
                    .as_chunks::<80>()
                    .0
                    .iter()
                    .map(|c| (*epoch, long(c, 40), word(c, 0), word(c, 4), long(c, 16)))
                    .collect::<Vec<_>>(),
                other => panic!("not a unit command: {other:?}"),
            })
            .collect()
    }

    /// Through Skirmish's HUD: a left click on a unit selects it in the
    /// module, and a right click orders it: the module sends its unit
    /// commands, with the epoch of the view it was picked in. The sim never
    /// sees the selection itself.
    #[test]
    #[ignore = "needs the wasm32-wasip1-threads target and installed outline fonts"]
    fn a_hud_selection_rides_on_the_order() -> anyhow::Result<()> {
        let _turn = crate::hud::tests::RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        let source = Source::from_source_game("skirmish").expect("Skirmish's UI");
        let mut rig = Rig::new(Some(source))?;
        // An own unit where the middle of the screen meets the ground, an
        // enemy up and left of it, a dying one right of it.
        let [at, foe, dead] = [(0.5, 0.5), (0.4, 0.4), (0.7, 0.5)].map(|(x, y)| {
            let terrain = *rig.play.world.terrain.lock().unwrap();
            crate::ground_at(&terrain, &rig.play.world.source, (1600, 900), x, y).expect("the ground")
        });
        // Units 41 to 43 in the module's render world, as the stream systems
        // write them.
        {
            use ae_sdk::Component;
            use ae_sdk::nav::{Body, Position, Team};
            use ae_store::ComponentId;
            fn bytes<T: Copy>(v: &T) -> &[u8] {
                unsafe { std::slice::from_raw_parts((v as *const T).cast(), size_of::<T>()) }
            }
            let wasm = ae_sim::build::game("skirmish")?;
            let components = ae_sim::schema::Schema::from_module(&wasm)?.render_components();
            let mut writer = rig
                .wasm
                .as_mut()
                .expect("the HUD's module")
                .attach_render_world(&components, Default::default())?;
            let look = 0u32;
            let body = Body {
                vx: 0.0,
                vy: 0.0,
                radius: 2.0,
            };
            let mut f = writer.begin();
            for (id, ally, hp, (x, y)) in [
                (41, 0, 9u32, (at.x, at.y)),
                (42, 1, 9, (foe.x, foe.y)),
                (43, 1, 0, (dead.x, dead.y)),
            ] {
                let (pos, team) = (Position { x, y }, Team { ally });
                f.push(
                    id,
                    &[
                        (ComponentId(Position::ID), bytes(&pos)),
                        (ComponentId(ae_abi::name_id("Position.prev")), bytes(&pos)),
                        (ComponentId(Team::ID), bytes(&team)),
                        (ComponentId(ae_abi::name_id("Look")), bytes(&look)),
                        (ComponentId(Body::ID), bytes(&body)),
                        (ComponentId(ae_abi::name_id("Health")), bytes(&[hp, 9])),
                    ],
                )?;
            }
            f.publish_as(30, std::time::Duration::ZERO, 0);
        }
        *rig.view.lock().unwrap() = Some(UiView {
            ally: 0,
            epoch: 3,
            tick: 30,
        });
        rig.step(Vec::new());
        rig.step(click(Click::LEFT, (0.5, 0.5)).into());
        assert!(rig.orders().is_empty(), "a selection is no order");
        // `games/skirmish`'s `command` kinds.
        let (go, fight, attack) = (1, 2, 5);
        rig.step(click(Click::RIGHT, (0.3, 0.6)).into());
        assert_eq!(unit_commands(&rig.orders()), [(3, 41, go, 0, 0)], "a move of unit 41");
        // On the enemy: an attack on it; with ctrl a fight there; a
        // click beside it in the same batch is for the ground.
        rig.step([click(Click::RIGHT, (0.4, 0.4)), click(Click::RIGHT, (0.3, 0.6))].concat());
        assert_eq!(
            unit_commands(&rig.orders()),
            [(3, 41, attack, 0, 42), (3, 41, go, 0, 0)],
            "an attack on unit 42 and a move"
        );
        // Where one lies dying the ground is meant.
        rig.step(click(Click::RIGHT, (0.7, 0.5)).into());
        assert_eq!(unit_commands(&rig.orders()), [(3, 41, go, 0, 0)]);
        let held = click(Click::RIGHT, (0.4, 0.4)).map(|input| match input {
            Input::Button { button, down, x, y, .. } => Input::Button {
                button,
                down,
                x,
                y,
                mods: ae_render::window::mods::CTRL,
            },
            other => other,
        });
        rig.step(held.into());
        assert_eq!(unit_commands(&rig.orders()), [(3, 41, fight, 0, 0)]);
        // The attack key shows its pointer, the shot at the ground the
        // system's again.
        assert!(rig.requests.try_iter().next().is_none(), "the usual pointer so far");
        rig.step(key(ae_ui_sdk::key::letter('a').unwrap(), 0).into());
        let asked: Vec<_> = rig.requests.try_iter().collect();
        let [Request::Cursor(Some(sheet))] = &asked[..] else {
            panic!("no cursor: {} requests", asked.len());
        };
        let png = std::fs::read(ae_sim::build::repo_root().join("games/skirmish/content/ui/cursors/attack.png"))?;
        assert!(sheet.png == png && sheet.frames > 1);
        rig.step(click(Click::LEFT, (0.3, 0.6)).into());
        assert_eq!(rig.requests.try_iter().collect::<Vec<_>>(), [Request::Cursor(None)]);
        Ok(())
    }

    /// A world with Skirmish's HUD and its menu, the module loaded.
    fn with_menu(speed: SimSpeed) -> anyhow::Result<Rig> {
        let source = Source::from_source_game("skirmish").expect("Skirmish's UI");
        let mut rig = Rig::new(Some(source))?;
        rig.speed = speed.clone();
        rig.play.world.sim_speed = speed;
        let settings = Settings::new(["--volume".to_string(), "0.5".to_string()]);
        let from = menu::From::Build("skirmish_menu".into());
        let hud = rig.play.hud.as_ref().expect("the HUD").beside(false)?;
        rig.play.world.settings = Some(settings.clone());
        rig.play.world.has_start = true;
        rig.play.menu = Some(Menu::new(hud, from, settings, "skirmish"));
        rig.step(Vec::new());
        let since = Instant::now();
        while !rig.play.menu.as_mut().is_some_and(Menu::settled) {
            assert!(since.elapsed().as_secs() < 100, "the menu does not load");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        rig.requests.try_iter().count();
        Ok(rig)
    }

    fn escape(rig: &mut Rig) {
        rig.step(key(ui_keys::ESCAPE, 0).into());
        rig.step(Vec::new());
    }

    /// Press the menu's button `id`.
    fn press(rig: &mut Rig, id: &str) {
        let at = (rig.play.menu.as_mut().expect("a menu").hud())
            .middle("ui/menu.rml", id)
            .unwrap_or_else(|| panic!("no {id}"));
        rig.step(click(Click::LEFT, at).into());
        rig.step(Vec::new());
    }

    /// Skirmish's HUD opens its menu with Escape and says what stands still:
    /// all of it, and under the settings the sim alone. The open menu alone
    /// gets the input; a setting is what it was set to; Escape again closes it
    /// and everything goes on.
    #[test]
    #[ignore = "needs the wasm32-wasip1-threads target and installed outline fonts"]
    fn the_game_opens_its_menu_and_says_what_stands_still() -> anyhow::Result<()> {
        let _turn = crate::hud::tests::RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        let mut rig = with_menu(SimSpeed::default())?;
        assert!(!rig.speed.paused() && rig.play.still().is_none());
        escape(&mut rig);
        assert!(rig.play.menu_open());
        assert!(rig.speed.paused() && rig.terrain.lock().unwrap().paused);
        assert!(rig.play.still().is_some(), "the scene stands still too");
        let asked: Vec<_> = rig.requests.try_iter().collect();
        assert!(!asked.contains(&Request::Quit), "Escape is the menu's: {asked:?}");

        // The world gets nothing.
        let before = rig.terrain.lock().unwrap().camera.distance;
        rig.step(vec![Input::Wheel {
            x: 0.1,
            y: 0.9,
            dx: 0.0,
            dy: 3.0,
            mods: 0,
        }]);
        rig.step(click(Click::RIGHT, (0.1, 0.9)).into());
        assert_eq!(rig.terrain.lock().unwrap().camera.distance, before);
        assert!(rig.orders().is_empty());

        // The game lets the scene go on under its settings.
        press(&mut rig, "menu-settings");
        assert!(rig.speed.paused() && rig.play.still().is_none());
        press(&mut rig, "group-Sound");
        press(&mut rig, "lever-volume-ui");
        let given = rig.play.world.settings.as_ref().unwrap().given()?;
        assert_eq!(given.o.volumes.ui, 0.25, "the middle of its lever, squared");
        assert_eq!(given.o.volumes.master, 0.5, "as the command line said");
        assert_eq!(rig.requests.try_iter().filter(|r| *r == Request::Apply).count(), 1);
        escape(&mut rig);
        assert!(rig.play.menu_open() && rig.play.still().is_some(), "back in the menu");

        escape(&mut rig);
        assert!(!rig.play.menu_open());
        assert!(!rig.speed.paused() && !rig.terrain.lock().unwrap().paused);
        assert!(rig.play.still().is_none());

        // The player's own pause is not the menu's to end.
        rig.step(key(0, keys::PAUSE).into());
        escape(&mut rig);
        escape(&mut rig);
        assert!(!rig.play.menu_open() && rig.speed.paused());

        escape(&mut rig);
        rig.requests.try_iter().count();
        press(&mut rig, "menu-leave");
        assert_eq!(rig.requests.try_iter().last(), Some(Request::Leave));
        Ok(())
    }

    /// The menu and the HUD are as large as the desktop's scale and the player's
    /// setting have them, which they take at once, and keep when the module
    /// starts again or the scene is declared again with what the match began with.
    #[test]
    #[ignore = "needs the wasm32-wasip1-threads target and installed outline fonts"]
    fn the_menu_is_scaled_with_the_desktop_and_the_setting() -> anyhow::Result<()> {
        let _turn = crate::hud::tests::RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        let mut rig = with_menu(SimSpeed::default())?;
        let settings = rig.play.world.settings.clone().unwrap();
        settings.declare(&ae_render::module::build("skirmish")?)?;
        escape(&mut rig);
        // (1600x900: the menu is 354 dp wide, the HUD 289.)
        let widths = |rig: &mut Rig| {
            rig.step(Vec::new());
            rig.step(Vec::new());
            let menu = rig.play.menu.as_mut().unwrap().hud().rect("ui/menu.rml", "menu");
            let hud = rig.play.hud.as_mut().unwrap().rect("ui/hud.rml", "hud");
            [menu.unwrap()[2], hud.unwrap()[2]]
        };
        let near = |got: [f32; 2], want: [f32; 2]| {
            let off = got.iter().zip(want).any(|(got, want)| (got - want).abs() > 1.5);
            assert!(!off, "{got:?}, not {want:?}");
        };
        near(widths(&mut rig), [354.0, 289.0]);
        rig.desktop = 1.25;
        near(widths(&mut rig), [442.5, 361.25]);
        let choose = |rig: &mut Rig, value: &str| {
            let (setting, value) = ("ui.scale".to_string(), value.to_string());
            rig.play.answer(Command::Configure { setting, value }, true);
        };
        choose(&mut rig, "0.75");
        let smaller = [354.0 * 1.25 * 0.75, 289.0 * 1.25 * 0.75];
        near(widths(&mut rig), smaller);
        assert!(settings.given()?.o.set.contains("ui.scale=0.75"));
        // None of its values: refused, and nothing changes.
        choose(&mut rig, "7");
        near(widths(&mut rig), smaller);
        // A rebuilt module.
        rig.wasm = Some(SceneWasm::load(
            &ae_render::module::engine(),
            &ae_render::module::build("skirmish")?,
        )?);
        rig.generation += 1;
        near(widths(&mut rig), smaller);
        choose(&mut rig, "");
        near(widths(&mut rig), [442.5, 361.25]);
        Ok(())
    }

    /// The pause menu saves the match under the name it offers, with the settings
    /// it was made with and not those changed since; the save is written while
    /// everything stands still, and what comes of it is told.
    #[test]
    #[ignore = "needs the wasm32-wasip1-threads target and installed outline fonts"]
    fn the_match_is_saved_from_its_menu() -> anyhow::Result<()> {
        let _turn = crate::hud::tests::RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        let mut rig = with_menu(SimSpeed::default())?;
        let dir = std::env::temp_dir().join(format!("ae-play-saves-{}", std::process::id()));
        rig.play.menu.as_mut().unwrap().saves = Some(dir.clone());
        let jobs = saves::Jobs::default();
        rig.play.world.jobs = Some(jobs.clone());
        rig.play.world.made = BTreeMap::from([("units".to_string(), "40".to_string())]);
        rig.play.world.settings.as_ref().unwrap().set("units", "70")?;
        let since = Instant::now();
        while !rig.play.menu.as_mut().unwrap().maps_read() {
            assert!(since.elapsed().as_secs() < 20, "the maps are not read");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        escape(&mut rig);
        press(&mut rig, "menu-save");
        press(&mut rig, "save-do");
        assert!(rig.speed.paused());
        let job = jobs.lock().unwrap().pop().expect("a save");
        assert!(jobs.lock().unwrap().is_empty());
        assert_eq!((&job.name[..], &job.image), ("Mesas 1", &dir.join("Mesas 1.aesnap")));
        assert_eq!((&job.settings["units"][..], &job.game[..]), ("40", "skirmish"));
        let camera = rig.terrain.lock().unwrap().camera;
        assert_eq!(job.camera.unwrap()[2], camera.distance);

        // Written: the list has it, and the next one is offered another name.
        std::fs::create_dir_all(&dir)?;
        std::fs::write(&job.image, "image")?;
        let about = saves::About {
            game: job.game.clone(),
            engine: ae_version::ENGINE.into(),
            settings: job.settings.clone(),
            camera: job.camera,
            tick: 3,
            seconds: 0.1,
        };
        std::fs::write(job.image.with_extension("json"), serde_json::to_vec(&about)?)?;
        job.done.send((job.name.clone(), Ok(())))?;
        rig.step(Vec::new());
        rig.step(Vec::new());
        press(&mut rig, "saves-back");
        press(&mut rig, "menu-save");
        press(&mut rig, "save-do");
        assert_eq!(jobs.lock().unwrap().pop().expect("another").name, "Mesas 2");
        press(&mut rig, "saves-back");
        press(&mut rig, "menu-load");
        rig.requests.try_iter().count();
        press(&mut rig, "load-Mesas 1");
        assert_eq!(rig.requests.try_iter().last(), Some(Request::Load(job.image)));
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    /// A network game's sim is nobody's to stop: the menu hears that it goes
    /// on, whatever was asked.
    #[test]
    #[ignore = "needs the wasm32-wasip1-threads target and installed outline fonts"]
    fn a_network_game_goes_on_under_the_menu() -> anyhow::Result<()> {
        let _turn = crate::hud::tests::RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        let mut rig = with_menu(SimSpeed::fixed())?;
        rig.play.answer(
            Command::OpenMenu {
                name: "pause".into(),
                pause: Pause::ALL,
            },
            false,
        );
        rig.step(Vec::new());
        assert!(!rig.speed.paused() && !rig.terrain.lock().unwrap().paused);
        let open = rig.play.menu.as_ref().and_then(Menu::shown).expect("open").clone();
        assert!(
            open.online
                && open.pause
                    == Pause {
                        sim: false,
                        scene: true
                    }
        );
        Ok(())
    }
}
