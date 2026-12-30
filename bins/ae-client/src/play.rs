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
//! The game's menu ([`crate::menu`]) opens over the match when a module asks
//! for it. While it is open the input is all its own, the HUD's documents
//! stay below its, and the sim and the scene stand still if it says so.

use crate::hud::{Ask, Camera, Hud, Source};
use crate::input::Router;
use crate::menu::{Code, Host, Menu};
use crate::sim::{self, PlayersFeed, SimSpeed, UiInput, UiQueue, UiViewFeed};
use ae_render::scene::{ClientStep, ModuleUi};
use ae_render::swapchain::HdrRequest;
use ae_render::terrain::view::{TerrainSource, TerrainView};
use ae_render::window::{self, CursorSheet, HeldKeys, WindowEvents, keys};
use ae_ui_sdk::{Action, Event, Pause};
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
}

/// What a step asks of the window (main thread).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Request {
    Quit,
    /// Leave the match: back to the start menu the client began with, else as
    /// [`Self::Quit`].
    Leave,
    /// Begin a match with the settings as they are.
    Start,
    Vsync(bool),
    Hdr(HdrRequest),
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
}

pub struct Play {
    inputs: Receiver<Input>,
    requests: Sender<Request>,
    hud: Option<Hud>,
    menu: Option<Menu>,
    host: Host,
    /// The menu opened: the HUD has yet to let go of the pointer and keys.
    hush: bool,
    /// The menu was in the last frame.
    menu_shown: bool,
    /// Counts the pictures of the scene that a still one is taken anew for.
    picture: u64,
    router: Router,
    world: World,
    held: HeldKeys,
    /// The wheel's glide (`crate::Zoom`).
    zoom: crate::Zoom,
    cursor: Option<(f32, f32)>,
    typing: bool,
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
        menu: Option<&Code>,
        host: Host,
        mut world: World,
    ) -> anyhow::Result<Self> {
        let mut hud = hud.map(|(source, watch)| Hud::new(&source, watch)).transpose()?;
        if let (Some(hud), Some(saver)) = (&mut hud, world.saver.take()) {
            hud.set_saver(saver);
        }
        Ok(Self {
            inputs,
            requests,
            hud,
            menu: menu.map(Menu::new).transpose()?,
            host,
            hush: false,
            menu_shown: false,
            picture: 0,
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
        }
        events
    }

    fn request(&self, request: Request) {
        // The window is gone when the receiver is: nothing to ask.
        let _ = self.requests.send(request);
    }

    /// What stands still, in the sim and in the terrain's clocks.
    fn sync_pause(&self) -> bool {
        let paused = self.world.sim_speed.paused();
        self.world.terrain.lock().unwrap_or_else(|p| p.into_inner()).paused = paused;
        paused
    }

    fn open_menu(&mut self, name: String, pause: Pause) -> anyhow::Result<()> {
        use anyhow::Context;
        let menu = self.menu.as_mut().context("the game has no menu")?;
        let hud = &self.hud;
        let pause = Pause {
            sim: self.world.sim_speed.hold(pause.sim),
            ..pause
        };
        let opened = menu.open(name, pause, || {
            hud.as_ref().context("a menu opens beside the HUD")?.beside()
        });
        if opened.is_err() {
            self.world.sim_speed.hold(false);
        }
        self.hush = true;
        self.sync_pause();
        opened
    }

    fn close_menu(&mut self) {
        if let Some(menu) = self.menu.as_mut().filter(|m| m.is_open()) {
            menu.close();
            self.world.sim_speed.hold(false);
            self.sync_pause();
        }
    }

    /// Do what the HUD (or `by_menu` the menu) asked for.
    fn answer(&mut self, asks: Vec<Ask>, by_menu: bool) {
        for ask in asks {
            let refused = match ask {
                Ask::OpenMenu { name, pause } => {
                    let failed = self.open_menu(name.clone(), pause).err();
                    failed.map(|error| {
                        eprintln!("menu {name:?} is not opened: {error:#}");
                        Event::Failed {
                            action: Action::OpenMenu,
                            target: name,
                        }
                    })
                }
                Ask::CloseMenu => {
                    self.close_menu();
                    None
                }
                Ask::Configure { setting, value } => {
                    self.picture += 1;
                    if let Some(asker) = asker(&mut self.hud, &mut self.menu, by_menu) {
                        self.host.configure(asker, setting, &value);
                    }
                    None
                }
                Ask::Start => {
                    self.request(Request::Start);
                    None
                }
                Ask::Quit => {
                    self.request(Request::Quit);
                    None
                }
            };
            if let Some(event) = refused
                && let Some(asker) = asker(&mut self.hud, &mut self.menu, by_menu)
            {
                asker.tell(event);
            }
        }
    }

    /// The HUD's frame, with the menu's over it while it is open, when either
    /// changed.
    fn compose(&mut self) -> Option<Arc<ae_ui::Frame>> {
        let mut new = self.hud.as_mut().and_then(Hud::take_frame).is_some();
        let open = self.menu.as_ref().is_some_and(Menu::is_open);
        let mut over = self.menu.as_mut().filter(|_| open).and_then(Menu::hud);
        new |= over.as_mut().and_then(|menu| menu.take_frame()).is_some();
        if !new && open == self.menu_shown {
            return None;
        }
        self.menu_shown = open;
        // Drawing one may start the glyphs over under the other: until both
        // are laid out for the same ones.
        for _ in 0..3 {
            let below = self.hud.as_mut().and_then(Hud::picture);
            let above = over.as_mut().and_then(|menu| menu.picture());
            match (below, above) {
                (Some(below), Some(above)) if below.glyphs == above.glyphs => {
                    return Some(Arc::new(below.under(&above)));
                }
                (Some(_), Some(_)) => {}
                (below, above) => return above.or(below),
            }
        }
        over.and_then(|menu| menu.picture())
    }
}

fn asker<'a>(hud: &'a mut Option<Hud>, menu: &'a mut Option<Menu>, by_menu: bool) -> Option<&'a mut Hud> {
    match by_menu {
        true => menu.as_mut()?.hud(),
        false => hud.as_mut(),
    }
}

/// The keys that work whatever has the input: the display's and the
/// profile's.
const HOTKEYS: u32 = keys::U | keys::V | keys::F8 | keys::P;

/// The requests of the window's own keys in `events`.
pub fn hotkeys(events: &WindowEvents, requests: &Sender<Request>) {
    for (key, request) in [
        (keys::U, Request::ToggleHdr),
        (keys::V, Request::ToggleVsync),
        (keys::F8, Request::ToggleProfile),
        // (After `steer` printed the camera line.)
        (keys::P, Request::PrintProfile),
    ] {
        if events.pressed & key != 0 {
            let _ = requests.send(request);
        }
    }
}

impl ClientStep for Play {
    fn step(&mut self, module: &mut ModuleUi<'_>, extent: [u32; 2]) -> Option<Arc<ae_ui::Frame>> {
        let mut events = self.take_input();
        let size = (extent[0], extent[1]);
        // An open menu has the input; the HUD and the world get none.
        let mut menu_events = WindowEvents::default();
        if self.menu.as_ref().is_some_and(Menu::is_open) {
            menu_events.inputs = std::mem::take(&mut events.inputs);
            if std::mem::take(&mut self.hush) {
                events.inputs = vec![window::Input::FocusLost, window::Input::Left];
            }
        }
        let view = (self.world.view.as_ref()).and_then(|feed| *feed.lock().unwrap_or_else(|p| p.into_inner()));
        let camera = self.hud.as_ref().map(|_| {
            let terrain = *self.world.terrain.lock().unwrap_or_else(|p| p.into_inner());
            crate::hud_camera(&terrain, &self.world.source, size)
        });
        // The game UI takes its share of the input first; `events` keeps the world's.
        match &mut self.hud {
            Some(hud) => {
                if let Some(feed) = &self.world.players {
                    let players = feed.lock().unwrap_or_else(|p| p.into_inner()).clone();
                    hud.set_players(&players);
                }
                hud.update(module, extent, view, camera.clone());
                hud.input(module, &mut self.router, &mut events);
            }
            None => self.router.route(&mut events, &mut ()),
        }
        // With a menu, Escape is the HUD's (it opens the menu): without, or
        // when the HUD does not run, it leaves.
        let mut quit = events.quit && (self.menu.is_none() || !self.hud.as_ref().is_some_and(Hud::running));
        let asks = self.hud.as_mut().map(Hud::take_asks).unwrap_or_default();
        self.answer(asks, false);
        if let Some(menu) = self.menu.as_mut().filter(|m| m.is_open()) {
            let stepped = menu.step(&self.host, true, extent, view, camera, &mut menu_events);
            let asks = menu.hud().map(Hud::take_asks).unwrap_or_default();
            self.answer(asks, true);
            if let Err(error) = stepped {
                eprintln!("the menu closes: {error:#}");
                self.close_menu();
                quit |= menu_events.quit;
            }
            events.pressed |= menu_events.pressed & HOTKEYS;
            events.typing = menu_events.typing && self.menu.as_ref().is_some_and(Menu::is_open);
        }
        let open = self.menu.as_ref().is_some_and(Menu::is_open);
        let mut over = self.menu.as_mut().and_then(Menu::hud);
        // The orders the client module sent (it owns the buttons that give
        // them), and a menu's, for the sim with the observer epoch they were
        // made in.
        for hud in self.hud.iter_mut().chain(over.as_deref_mut()) {
            let sent = hud.take_sent();
            if !sent.is_empty() {
                let mut ui = self.world.ui.lock().unwrap_or_else(|p| p.into_inner());
                ui.extend(
                    sent.into_iter()
                        .map(|(epoch, stream, bytes)| UiInput::Send { stream, bytes, epoch }),
                );
            }
        }
        // The pointer is whose the input is.
        let (mut below, mut above) = (self.hud.as_mut(), over.as_deref_mut());
        let new = [below.as_mut(), above.as_mut()].map(|hud| hud.and_then(|h| h.take_cursor()).is_some());
        if new[open as usize] || open != self.menu_shown {
            let whose = if open { above } else { below };
            let cursor = whose.and_then(|hud| hud.cursor());
            if new[open as usize] || self.hud.as_ref().is_some_and(|hud| hud.cursor().is_some()) {
                let _ = self.requests.send(Request::Cursor(cursor));
            }
        }
        let mut leaves = false;
        let mut rematch = false;
        for hud in self.hud.iter_mut().chain(over) {
            leaves |= hud.take_leave();
            rematch |= hud.take_rematch();
        }
        if events.typing != self.typing {
            self.typing = events.typing;
            self.request(Request::TextInput(self.typing));
        }
        if quit {
            self.request(Request::Quit);
        }
        if leaves {
            self.request(Request::Leave);
        }
        if rematch {
            let mut ui = self.world.ui.lock().unwrap_or_else(|p| p.into_inner());
            ui.push(UiInput::Rematch);
        }
        // A new match does not begin paused.
        if events.pressed & keys::PAUSE != 0 || rematch && self.world.sim_speed.player_paused() {
            self.world.sim_speed.toggle_pause();
            let paused = self.sync_pause();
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
            let held = match events.typing || open {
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
        hotkeys(&events, &self.requests);
        if self.world.observer && events.pressed & keys::Y != 0 {
            self.world
                .ui
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(sim::UiInput::NextObserver);
        }
        self.compose()
    }

    fn still(&self) -> Option<u64> {
        let still = self.menu.as_ref().is_some_and(|menu| menu.pause().scene);
        still.then_some(self.picture)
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
    use crate::menu::{Live, Settings};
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
    }

    impl Rig {
        fn new(hud: Option<Source>) -> anyhow::Result<Self> {
            Self::with_menu(hud, None)
        }

        fn with_menu(hud: Option<Source>, menu: Option<Code>) -> anyhow::Result<Self> {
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
            };
            let wasm = match hud {
                Some(_) => Some(SceneWasm::load(
                    &ae_render::module::engine(),
                    &ae_render::module::build("skirmish")?,
                )?),
                None => None,
            };
            Ok(Self {
                play: Play::new(
                    received,
                    asked.clone(),
                    hud.map(|source| (source, false)),
                    menu.as_ref(),
                    Host {
                        settings: Settings::default(),
                        live: Live {
                            terrain: Some(terrain.clone()),
                            sound: None,
                            sim_speed: Some(speed.clone()),
                            shadows: true,
                            water: false,
                        },
                        requests: asked,
                        online: false,
                    },
                    world,
                )?,
                terrain,
                source,
                cursor: None,
                inputs,
                requests,
                orders,
                view,
                speed,
                wasm,
            })
        }

        /// One batch of input, then one step: its new frame.
        fn step(&mut self, inputs: Vec<Input>) -> Option<Arc<ae_ui::Frame>> {
            self.inputs
                .send(super::Input {
                    events: WindowEvents {
                        inputs,
                        ..WindowEvents::default()
                    },
                    held: HeldKeys::default(),
                    cursor: self.cursor,
                })
                .unwrap();
            let mut module = ModuleUi::new(self.wasm.as_mut(), 0);
            self.play.step(&mut module, [1600, 900])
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

    /// Escape opens Skirmish's menu over the match: the sim and the scene
    /// stand still, the menu has the input, its settings reach the match, and
    /// closing it gives all of it back.
    #[test]
    #[ignore = "needs the wasm32-wasip1-threads target and installed outline fonts"]
    fn escape_opens_the_menu_over_the_match_and_closes_it() -> anyhow::Result<()> {
        const MENU: &str = "ui/menu.rml";
        let _turn = crate::hud::tests::RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        let source = Source::from_source_game("skirmish").expect("Skirmish's UI");
        let code = Code {
            bytes: ae_render::module::build("skirmish_menu")?,
            reload: Default::default(),
        };
        let mut rig = Rig::with_menu(Some(source), Some(code))?;
        let page = |rig: &mut Rig| {
            let menu = rig.play.menu.as_mut().unwrap();
            menu.hud().and_then(|hud| hud.value("menu", "page"))
        };
        let press = |rig: &mut Rig, id: &str| {
            let hud = rig.play.menu.as_mut().unwrap().hud().unwrap();
            let at = hud
                .middle(MENU, id)
                .unwrap_or_else(|| panic!("{id} is not on the page"));
            rig.step(click(Click::LEFT, at).into())
        };
        let escape = || Vec::from(key(ui_keys::ESCAPE, 0));

        let alone = rig.step(Vec::new()).expect("the HUD's first frame");
        assert_eq!(rig.play.still(), None);
        let both = rig.step(escape()).expect("the menu's first frame");
        assert!(both.draws.len() > alone.draws.len(), "the HUD stays below the menu");
        assert_eq!(page(&mut rig), Some("pause".into()));
        assert!(rig.speed.paused() && !rig.speed.player_paused());
        assert!(rig.terrain.lock().unwrap().paused);
        let still = rig.play.still().expect("the scene stands still");

        // The world gets none of the input, the window's keys work.
        rig.step([key(0, keys::PAUSE), key(0, keys::V), key(0, keys::Y)].concat());
        assert!(!rig.speed.player_paused() && rig.orders().is_empty());
        assert_eq!(rig.requests.try_iter().collect::<Vec<_>>(), [Request::ToggleVsync]);

        // A setting of the running match, and one of the next.
        press(&mut rig, "pause-settings");
        assert_eq!(page(&mut rig), Some("settings".into()));
        let menu = rig.play.menu.as_mut().unwrap().hud().unwrap();
        for (setting, value) in [("shadows", "false"), ("msaa", "4"), ("msaa", "3")] {
            rig.play.host.configure(menu, setting.into(), value);
        }
        assert!(!rig.terrain.lock().unwrap().shadows);
        rig.step(Vec::new());
        let menu = rig.play.menu.as_mut().unwrap().hud().unwrap();
        let note = menu.value("menu", "note").unwrap().to_string();
        assert!(
            note.contains("--msaa 3") && note.contains("expected 1, 2, 4, 8"),
            "{note}"
        );
        assert_eq!(rig.play.host.settings.lock().unwrap().value("msaa"), "4");
        rig.play.answer(
            vec![Ask::Configure {
                setting: "shadows".into(),
                value: String::new(),
            }],
            true,
        );
        assert!(rig.terrain.lock().unwrap().shadows, "its default");
        assert_ne!(rig.play.still(), Some(still), "the scene's picture is taken anew");

        // Back, and out: the HUD alone again.
        rig.step(escape());
        assert_eq!(page(&mut rig), Some("pause".into()));
        let closed = rig.step(escape()).expect("the HUD's frame without the menu's");
        assert_eq!(closed.draws.len(), alone.draws.len());
        assert!(!rig.speed.paused() && rig.play.still().is_none());
        assert!(!rig.terrain.lock().unwrap().paused);
        rig.step(key(0, keys::PAUSE).into());
        assert!(rig.speed.paused(), "the player's own pause");
        rig.requests.try_iter().for_each(drop);

        // The buttons that end the match; the player's pause outlives a menu.
        rig.step(escape());
        for (id, asks) in [
            ("restart", Request::Start),
            ("pause-leave", Request::Leave),
            ("pause-quit", Request::Quit),
        ] {
            press(&mut rig, id);
            let asked: Vec<_> = rig.requests.try_iter().collect();
            assert_eq!(asked, [asks], "{id}");
            if id == "restart" {
                // It waits for the match, which here never comes.
                assert_eq!(page(&mut rig), Some("loading".into()));
                rig.play.close_menu();
                rig.step(escape());
            }
        }
        rig.play.close_menu();
        assert!(rig.speed.paused());
        Ok(())
    }
}
