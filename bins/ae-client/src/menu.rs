//! The game's menu: a module of its own (a UI and no scene,
//! `SceneWasm::load_ui`), with documents and data models of its own from the
//! package's `ui/`, drawn over the HUD by the same tail. The engine opens it,
//! gives it the input and the settings, and does what it asks; what it shows
//! and when is the game's.
//!
//! It runs in two places: over a match ([`crate::play::Play`] steps it while
//! it is open), and alone before one ([`StartMenu`]).

use crate::audio;
use crate::hud::{Ask, Camera, Hud, Source};
use crate::input::Router;
use crate::play::{Input, Request, hotkeys};
use crate::settings::{Args, HDRS};
use crate::sim::{SimSpeed, UiView};
use ae_render::module::SceneWasm;
use ae_render::scene::{ClientStep, ModuleUi};
use ae_render::terrain::view::TerrainView;
use ae_render::window::WindowEvents;
use ae_ui_sdk::{Action, Applies, Event, Pause, START_MENU, Setting};
use anyhow::{Context as _, Result, ensure};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex};

/// The settings as they are, between the window's thread and the menu.
pub type Settings = Arc<Mutex<Args>>;

/// What a running match takes a new value of a setting to at once.
#[derive(Default)]
pub struct Live {
    pub terrain: Option<Arc<Mutex<TerrainView>>>,
    pub sound: Option<Arc<audio::Output>>,
    pub sim_speed: Option<SimSpeed>,
    /// The match has the sun's shadows, and the water's surface: they may be
    /// hidden and shown. Without, they come with the next match.
    pub shadows: bool,
    pub water: bool,
}

impl Live {
    fn view<T>(&self, f: impl FnOnce(&mut TerrainView) -> T) -> Option<T> {
        let view = self.terrain.as_ref()?;
        Some(f(&mut view.lock().unwrap_or_else(|p| p.into_inner())))
    }

    /// The match's switch `name`, if it has one it can turn.
    fn switch<T>(&self, name: &str, f: impl FnOnce(&mut bool) -> T) -> Option<T> {
        self.view(|view| {
            Some(f(match name {
                "weights" => &mut view.weights,
                "shadows" if self.shadows => &mut view.shadows,
                "water" if self.water => &mut view.water,
                _ => return None,
            }))
        })?
    }

    /// The value there is, where the match may have changed it since.
    fn value(&self, name: &str) -> Option<String> {
        if let Some(sound) = &self.sound
            && let Some(volume) = volume(&mut sound.volumes(), name)
        {
            return Some(volume.to_string());
        }
        if name == "sim-speed" {
            return self.sim_speed.as_ref().map(|s| s.current().to_string());
        }
        self.switch(name, |on| on.to_string())
    }
}

/// The volume setting `name` is about.
pub fn volume<'a>(volumes: &'a mut audio::Volumes, name: &str) -> Option<&'a mut f32> {
    Some(match name {
        "volume" => &mut volumes.master,
        "volume-world" => &mut volumes.world,
        "volume-ui" => &mut volumes.ui,
        "volume-music" => &mut volumes.music,
        _ => return None,
    })
}

/// The client as the menu sees it.
pub struct Host {
    pub settings: Settings,
    pub live: Live,
    /// To the window's thread.
    pub requests: Sender<Request>,
    /// A network game: no pause.
    pub online: bool,
}

impl Host {
    fn args(&self) -> std::sync::MutexGuard<'_, Args> {
        self.settings.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Every setting a menu offers, as it is now.
    fn offered(&self) -> Vec<Setting> {
        let mut settings = self.args().offered();
        for s in &mut settings {
            if let Some(value) = self.live.value(&s.name) {
                s.value = value;
                s.applies = Applies::Now;
            }
        }
        settings
    }

    /// Give a setting another value, here and now where it can be. Returns
    /// how it reads.
    fn set(&self, name: &str, value: &str) -> Result<String> {
        ensure!(
            name != "sim-speed" || !self.online,
            "a network game's pace is the relay's"
        );
        let value = self.args().configure(name, value)?;
        let ask = |request| {
            let _ = self.requests.send(request);
        };
        match name {
            "vsync" => ask(Request::Vsync(value == "true")),
            "hdr" => {
                let hdr = HDRS.iter().find(|(n, _)| *n == value).context("an encoding")?;
                ask(Request::Hdr(hdr.1));
            }
            "sim-speed" => {
                if let Some(speed) = &self.live.sim_speed {
                    speed.set(crate::settings::sim_speed(&value)?);
                }
            }
            _ => {
                if let Some(sound) = &self.live.sound {
                    let mut volumes = sound.volumes();
                    if let Some(v) = volume(&mut volumes, name) {
                        *v = value.parse()?;
                        sound.set_volumes(volumes);
                    }
                }
                self.live.switch(name, |on| *on = value == "true");
            }
        }
        Ok(value)
    }

    /// [`Self::set`] for the module that asked, which hears how it went.
    pub fn configure(&self, asker: &mut Hud, setting: String, value: &str) {
        asker.tell(match self.set(&setting, value) {
            Ok(value) => Event::Configured { setting, value },
            Err(error) => Event::Failed {
                action: Action::Configure,
                target: format!("{error:#}"),
            },
        });
    }
}

/// A menu module's code, and where a rebuilt one comes from.
#[derive(Clone)]
pub struct Code {
    pub bytes: Vec<u8>,
    pub reload: Arc<Mutex<Option<Vec<u8>>>>,
}

pub struct Menu {
    wasm: SceneWasm,
    /// Counts the module's loads.
    generation: u64,
    reload: Arc<Mutex<Option<Vec<u8>>>>,
    /// Its documents: made when it first opens.
    hud: Option<Hud>,
    router: Router,
    open: Option<Open>,
}

struct Open {
    name: String,
    pause: Pause,
    /// The load that heard of it.
    told: Option<u64>,
}

impl Menu {
    /// Loaded and closed.
    pub fn new(code: &Code) -> Result<Self> {
        Ok(Self {
            wasm: SceneWasm::load_ui(&ae_render::module::engine(), &code.bytes).context("the menu module")?,
            generation: 0,
            reload: code.reload.clone(),
            hud: None,
            router: Router::default(),
            open: None,
        })
    }

    pub fn is_open(&self) -> bool {
        self.open.is_some()
    }

    /// What stands still because of it.
    pub fn pause(&self) -> Pause {
        self.open.as_ref().map_or(Pause::NONE, |open| open.pause)
    }

    /// Its UI, once it was open.
    pub fn hud(&mut self) -> Option<&mut Hud> {
        self.hud.as_mut()
    }

    /// Open it, or say how it is open now, with its documents made by `hud`
    /// the first time. It hears of it in its next [`Self::step`].
    pub fn open(&mut self, name: String, pause: Pause, hud: impl FnOnce() -> Result<Hud>) -> Result<()> {
        if self.hud.is_none() {
            self.hud = Some(hud()?);
        }
        self.open = Some(Open {
            name,
            pause,
            told: None,
        });
        Ok(())
    }

    /// Close it: the module hears of it, and lets go of what was pressed.
    pub fn close(&mut self) {
        self.open = None;
        let Some(hud) = &mut self.hud else { return };
        let mut module = ModuleUi::new(Some(&mut self.wasm), self.generation);
        let mut gone = WindowEvents {
            inputs: vec![ae_render::window::Input::FocusLost, ae_render::window::Input::Left],
            ..WindowEvents::default()
        };
        hud.input(&mut module, &mut self.router, &mut gone);
        hud.tell(Event::MenuClosed);
        hud.deliver(&mut module);
        // A closed menu asks for nothing.
        hud.take_asks();
    }

    /// One frame of the open menu: `events` is all its own. An error: its
    /// module's UI does not run.
    pub fn step(
        &mut self,
        host: &Host,
        in_match: bool,
        extent: [u32; 2],
        view: Option<UiView>,
        camera: Option<Camera>,
        events: &mut WindowEvents,
    ) -> Result<()> {
        let bytes = self.reload.lock().unwrap_or_else(|p| p.into_inner()).take();
        if let Some(bytes) = bytes {
            match SceneWasm::load_ui(&ae_render::module::engine(), &bytes) {
                Ok(wasm) => {
                    self.wasm = wasm;
                    self.generation += 1;
                }
                Err(error) => eprintln!("the menu module is not reloaded: {error:#}"),
            }
        }
        let (Some(hud), Some(open)) = (&mut self.hud, &mut self.open) else {
            return Ok(());
        };
        let mut module = ModuleUi::new(Some(&mut self.wasm), self.generation);
        hud.update(&mut module, extent, view, camera);
        if open.told != Some(self.generation) && hud.running() {
            open.told = Some(self.generation);
            hud.tell(Event::Settings {
                settings: host.offered(),
            });
            hud.tell(Event::Menu {
                name: open.name.clone(),
                pause: open.pause,
                in_match,
                online: host.online,
            });
            hud.deliver(&mut module);
        }
        hud.input(&mut module, &mut self.router, events);
        ensure!(hud.running(), "the menu's UI does not run");
        Ok(())
    }
}

/// The start menu: the menu module alone, as a scene-less app's client step
/// (`SceneApp::ui_only`).
pub struct StartMenu {
    inputs: Receiver<Input>,
    /// What the window's thread has to tell the menu (a match that could not
    /// start).
    news: Receiver<Event>,
    menu: Menu,
    host: Host,
    typing: bool,
}

impl StartMenu {
    pub fn new(
        inputs: Receiver<Input>,
        news: Receiver<Event>,
        code: &Code,
        source: &Source,
        watch: bool,
        host: Host,
    ) -> Result<Self> {
        let mut menu = Menu::new(code)?;
        menu.open(START_MENU.into(), Pause::NONE, || Hud::new(source, watch))?;
        Ok(Self {
            inputs,
            news,
            menu,
            host,
            typing: false,
        })
    }

    fn request(&self, request: Request) {
        let _ = self.host.requests.send(request);
    }
}

impl ClientStep for StartMenu {
    fn step(&mut self, _: &mut ModuleUi<'_>, extent: [u32; 2]) -> Option<Arc<ae_ui::Frame>> {
        let mut events = WindowEvents::default();
        for input in self.inputs.try_iter() {
            events.inputs.extend(input.events.inputs);
        }
        let stepped = self.menu.step(&self.host, false, extent, None, None, &mut events);
        // The module takes Escape as it likes; without one, it closes.
        if stepped.is_err() && events.quit {
            self.request(Request::Quit);
        }
        // Once the menu has heard that it is open.
        for event in self.news.try_iter() {
            if let Some(hud) = self.menu.hud() {
                hud.tell(event);
            }
        }
        if events.typing != self.typing {
            self.typing = events.typing;
            self.request(Request::TextInput(self.typing));
        }
        hotkeys(&events, &self.host.requests);
        let hud = self.menu.hud.as_mut()?;
        if let Some(cursor) = hud.take_cursor() {
            let _ = self.host.requests.send(Request::Cursor(cursor));
        }
        if hud.take_leave() {
            let _ = self.host.requests.send(Request::Quit);
        }
        for ask in hud.take_asks() {
            match ask {
                Ask::Configure { setting, value } => self.host.configure(hud, setting, &value),
                Ask::Start => {
                    let _ = self.host.requests.send(Request::Start);
                }
                Ask::Quit => {
                    let _ = self.host.requests.send(Request::Quit);
                }
                // It is open, and has nothing behind it.
                Ask::OpenMenu { .. } | Ask::CloseMenu => {}
            }
        }
        hud.take_frame()
    }
}
