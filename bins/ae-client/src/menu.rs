//! The game's menu: a WASM module of its own that is a UI and no scene
//! (`client/<game>_menu`, or its package's `menu_module`), beside the client
//! module and over the same documents. The client begins with it (`--menu`:
//! [`StartMenu`]), and in a match the HUD opens it (`Command::OpenMenu`;
//! [`crate::play::Play`] runs it).
//!
//! What it shows and does is the game's, and so is what stands still
//! meanwhile: the client gives no pause of its own. The client's part is to
//! load it, give it the input, the settings ([`crate::settings`]) and its
//! place over the HUD, and do what it asks.

use crate::hud::{Hud, Source};
use crate::input::Router;
use crate::play::{Input, Refusal, Request};
use crate::settings::Settings;
use crate::watch::ModuleWatch;
use ae_render::module::SceneWasm;
use ae_render::scene::{ClientStep, ModuleUi};
use ae_render::window::{CursorSheet, WindowEvents, keys};
use ae_ui_sdk::{Action, Command, Event, Map, Pause, START_MENU};
use anyhow::{Context as _, Result};
use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

/// Where a menu module comes from.
#[derive(Clone)]
pub enum From {
    /// `client/NAME`'s as it was last built, or a `.wasm` file: watched.
    Built(String),
    /// A package's.
    Bytes(Arc<Vec<u8>>),
}

/// The game's client module, whose WASM declares the game's settings: built
/// or read when called.
pub type ClientModule = Box<dyn FnOnce() -> Result<Vec<u8>> + Send>;

type Loading = JoinHandle<Result<(Vec<u8>, SceneWasm)>>;

/// The menu opened: what the game asked, and what the client made of it.
#[derive(Clone, Debug, PartialEq)]
pub struct Open {
    pub name: String,
    /// What does stand still (a network game's sim does not).
    pub pause: Pause,
    pub in_match: bool,
    pub online: bool,
    pub has_start: bool,
}

pub struct Menu {
    hud: Hud,
    router: Router,
    settings: Settings,
    from: From,
    /// The module being built and compiled, off the render thread.
    loading: Option<Loading>,
    wasm: Option<SceneWasm>,
    /// Counts the loads, for [`Hud::update`].
    generation: u64,
    reload: Arc<Mutex<Option<Vec<u8>>>>,
    _watch: Option<ModuleWatch>,
    open: Option<Open>,
    /// The load that heard of `open` as it is.
    told: Option<u64>,
    /// What the settings were ([`Settings::generation`]) when it heard them.
    heard: u64,
    /// The maps being read, off the render thread, and those read.
    reading: Option<JoinHandle<Vec<Listed>>>,
    maps: Vec<Map>,
    /// Where the game's saves are.
    pub saves: Option<PathBuf>,
}

type Listed = (Map, Option<crate::maps::Picture>);

impl Menu {
    /// `game`'s menu `from` over `hud`'s context; its module loads meanwhile.
    pub fn new(hud: Hud, from: From, settings: Settings, game: &str) -> Self {
        let (given, name) = (settings.clone(), game.to_string());
        let reading = std::thread::Builder::new().name("maps".into()).spawn(move || {
            let given = given.given();
            given.map_or_else(|_| Vec::new(), |given| crate::maps::list(&given.o, &name))
        });
        let saves = settings
            .given()
            .ok()
            .and_then(|given| crate::saves::dir(&given.o, game));
        let source = from.clone();
        let loading = std::thread::Builder::new().name("menu load".into()).spawn(move || {
            let bytes = match source {
                From::Built(name) => ae_render::module::built(&name)?,
                From::Bytes(bytes) => bytes.to_vec(),
            };
            let wasm = SceneWasm::load_ui(&ae_render::module::engine(), &bytes)?;
            Ok((bytes, wasm))
        });
        Self {
            hud,
            router: Router::default(),
            settings,
            from,
            loading: loading.ok(),
            wasm: None,
            generation: 0,
            reload: Arc::default(),
            _watch: None,
            open: None,
            told: None,
            heard: 0,
            reading: reading.ok(),
            maps: Vec::new(),
            saves,
        }
    }

    /// Take the maps when they are read.
    fn read(&mut self) {
        let Some(reading) = self.reading.take_if(|r| r.is_finished()) else {
            return;
        };
        for (map, picture) in reading.join().unwrap_or_default() {
            if let Some((path, bytes)) = picture {
                self.hud.add_picture(path, bytes);
            }
            self.maps.push(map);
        }
        if self.told.is_some() {
            let maps = self.maps.clone();
            self.hud.tell(Event::Maps { maps });
        }
    }

    /// Whether the maps are read, for the next step to take.
    #[cfg(test)]
    pub fn maps_read(&mut self) -> bool {
        self.reading.as_ref().is_none_or(|r| r.is_finished())
    }

    fn tell_settings(&mut self) {
        self.heard = self.settings.generation();
        self.hud.tell(Event::Settings {
            settings: self.settings.list(),
        });
    }

    pub fn tell_saves(&mut self) {
        let saves = crate::saves::list(self.saves.as_deref());
        self.hud.tell(Event::Saves { saves });
    }

    /// Delete a save, or say why it is still there.
    pub fn delete_save(&mut self, save: &str) {
        match crate::saves::path(self.saves.as_deref(), save).and_then(|image| crate::saves::delete(&image)) {
            Ok(()) => self.tell_saves(),
            Err(error) => self.hud.tell(refused(Action::DeleteSave, &error)),
        }
    }

    /// Take the module when it has loaded.
    fn load(&mut self) {
        if let Some(loading) = self.loading.take_if(|l| l.is_finished()) {
            match loading
                .join()
                .unwrap_or_else(|_| Err(anyhow::anyhow!("its loading panicked")))
            {
                Ok((bytes, wasm)) => {
                    self.wasm = Some(wasm);
                    self.generation += 1;
                    if let From::Built(name) = &self.from {
                        self._watch = Some(ModuleWatch::start(name.clone(), bytes, self.reload.clone()));
                    }
                }
                Err(error) => eprintln!("the menu could not be loaded: {error:#}"),
            }
        }
        // (Not after a load that failed: only a menu that runs is watched.)
        if let Some(bytes) = self.reload.lock().unwrap_or_else(|p| p.into_inner()).take() {
            match SceneWasm::load_ui(&ae_render::module::engine(), &bytes) {
                Ok(wasm) => {
                    self.wasm = Some(wasm);
                    self.generation += 1;
                }
                Err(error) => eprintln!("the menu's new module is refused: {error:#}"),
            }
        }
    }

    /// Whether it has loaded, or never will.
    pub fn settled(&mut self) -> bool {
        self.load();
        self.loading.is_none()
    }

    /// Whether it can be shown, or may yet (it is loading).
    pub fn works(&self) -> bool {
        let stopped = self.hud.tried() == Some(self.generation) && !self.hud.running();
        self.loading.is_some() || self.wasm.is_some() && !stopped
    }

    /// Whether there is no module, nor will be.
    fn missing(&self) -> bool {
        self.loading.is_none() && self.wasm.is_none()
    }

    pub fn open(&mut self, open: Open) {
        self.open = Some(open);
        self.told = None;
    }

    pub fn opened(&mut self) -> Option<&mut Open> {
        self.open.as_mut()
    }

    pub fn shown(&self) -> Option<&Open> {
        self.open.as_ref()
    }

    /// Close it, and let it know.
    pub fn close(&mut self) {
        if self.open.take().is_none() {
            return;
        }
        // End its presses and its hold of the pointer.
        self.update(&mut lost());
        if self.told.take().is_some() {
            self.hud.tell(Event::MenuClosed);
            self.update(&mut WindowEvents::default());
        }
        // What it asked while closing has nobody to answer it.
        self.hud.take_asks();
        self.hud.take_leave();
    }

    fn update(&mut self, events: &mut WindowEvents) {
        let mut module = ModuleUi::new(self.wasm.as_mut(), self.generation);
        self.hud.input(&mut module, &mut self.router, events);
        // (No match to send orders to, and no camera of its own.)
        self.hud.take_sent();
        self.hud.take_zoom();
        self.hud.take_rematch();
    }

    /// One frame of the open menu over this batch's input. `events` keeps
    /// what is the client's own: the window's keys.
    pub fn step(&mut self, extent: [u32; 2], events: &mut WindowEvents) {
        self.load();
        self.read();
        let mut module = ModuleUi::new(self.wasm.as_mut(), self.generation);
        self.hud.update(&mut module, extent, None, None);
        if self.hud.running()
            && self.told != Some(self.generation)
            && let Some(open) = self.open.clone()
        {
            self.told = Some(self.generation);
            ae_render::startup::log(&format!("menu {:?} shown", open.name), std::time::Instant::now());
            if self.reading.is_none() {
                let maps = self.maps.clone();
                self.hud.tell(Event::Maps { maps });
            }
            let saves = crate::saves::list(self.saves.as_deref());
            self.hud.tell(Event::Saves { saves });
            self.tell_settings();
            self.hud.tell(Event::Menu {
                name: open.name,
                pause: open.pause,
                in_match: open.in_match,
                online: open.online,
                has_start: open.has_start,
            });
        } else if self.told.is_some() && self.heard != self.settings.generation() {
            self.tell_settings();
        }
        self.update(events);
        *events = WindowEvents {
            typing: events.typing,
            pressed: events.pressed & (keys::U | keys::V | keys::F8 | keys::P),
            ..WindowEvents::default()
        };
    }

    pub fn hud(&mut self) -> &mut Hud {
        &mut self.hud
    }

    pub fn cursor(&self) -> Option<Arc<CursorSheet>> {
        self.hud.cursor()
    }
}

/// Why `action` was not done, for the module that asked.
pub fn refused(action: Action, error: &anyhow::Error) -> Event {
    Event::Failed {
        action,
        target: format!("{error:#}"),
    }
}

/// A batch that lets go of every press.
pub fn lost() -> WindowEvents {
    WindowEvents {
        inputs: vec![ae_render::window::Input::FocusLost],
        ..WindowEvents::default()
    }
}

/// Give a setting another value for the module behind `hud`, and tell it.
/// Returns whether that is to take effect now.
pub fn configure(settings: Option<&Settings>, hud: &mut Hud, setting: String, value: &str) -> bool {
    let set = settings
        .context("there are no settings here")
        .and_then(|s| s.set(&setting, value));
    match set {
        Ok((value, now)) => {
            hud.tell(Event::Configured { setting, value });
            now
        }
        Err(error) => {
            hud.tell(refused(Action::Configure, &error));
            false
        }
    }
}

/// The start menu's client step: the menu alone, over an app with no scene
/// (`SceneApp::ui_only`).
pub struct StartMenu {
    inputs: Receiver<Input>,
    requests: Sender<Request>,
    /// Why a match could not start, for the menu.
    failures: Receiver<Refusal>,
    menu: Menu,
    /// Where the game's settings are read from, until they are.
    module: Option<ClientModule>,
    typing: bool,
    cursor: Option<Arc<CursorSheet>>,
}

impl StartMenu {
    /// Made on the render thread, as [`crate::play::Play`] is.
    pub fn new(
        inputs: Receiver<Input>,
        requests: Sender<Request>,
        failures: Receiver<Refusal>,
        (source, from, game, module): (Source, From, String, ClientModule),
        settings: Settings,
    ) -> Result<Self> {
        let mut menu = Menu::new(Hud::new(&source, true)?, from, settings, &game);
        menu.open(Open {
            name: START_MENU.into(),
            pause: Pause::NONE,
            in_match: false,
            online: false,
            has_start: true,
        });
        Ok(Self {
            inputs,
            requests,
            failures,
            menu,
            module: Some(module),
            typing: false,
            cursor: None,
        })
    }

    /// Read which settings the game has, once the menu itself has loaded: both
    /// may be builds, and the menu's comes first.
    fn read_settings(&mut self) {
        if !self.menu.settled() {
            return;
        }
        let Some(module) = self.module.take() else { return };
        let settings = self.menu.settings.clone();
        let read = move || {
            if let Err(error) = module().and_then(|wasm| settings.declare(&wasm)) {
                eprintln!("the game's own settings are not in the menu: {error:#}");
            }
        };
        // (It ends by itself; a match reads them again.)
        drop(std::thread::Builder::new().name("game settings".into()).spawn(read));
    }

    fn request(&self, request: Request) {
        let _ = self.requests.send(request);
    }

    fn answer(&mut self, ask: Command) {
        match ask {
            Command::Configure { setting, value } => {
                if configure(Some(&self.menu.settings), &mut self.menu.hud, setting, &value) {
                    self.request(Request::Apply);
                }
            }
            Command::Start => self.request(Request::Start),
            Command::Quit => self.request(Request::Quit),
            Command::LoadMatch { save } => match crate::saves::path(self.menu.saves.as_deref(), &save) {
                Ok(image) => self.request(Request::Load(image)),
                Err(error) => self.menu.hud.tell(refused(Action::LoadMatch, &error)),
            },
            Command::DeleteSave { save } => self.menu.delete_save(&save),
            Command::SaveMatch { .. } => {
                let error = anyhow::anyhow!("there is no match to save");
                self.menu.hud.tell(refused(Action::SaveMatch, &error));
            }
            // Another page of the same menu.
            Command::OpenMenu { name, .. } => {
                if let Some(open) = self.menu.opened() {
                    open.name = name;
                    self.menu.told = None;
                }
            }
            Command::SetPause { .. } => self.menu.hud.tell(Event::Failed {
                action: Action::SetPause,
                target: "there is no match to pause".into(),
            }),
            _ => {}
        }
    }
}

impl ClientStep for StartMenu {
    fn step(&mut self, _: &mut ModuleUi<'_>, extent: [u32; 2]) -> Option<Arc<ae_ui::Frame>> {
        let mut events = WindowEvents::default();
        for input in self.inputs.try_iter() {
            events.inputs.extend(input.events.inputs);
            self.menu.hud.set_desktop(input.desktop);
        }
        self.menu.step(extent, &mut events);
        self.read_settings();
        // (After the step: the menu has heard it is open.)
        if self.menu.told.is_some() {
            for (action, target) in self.failures.try_iter() {
                self.menu.hud.tell(Event::Failed { action, target });
            }
        }
        for ask in self.menu.hud.take_asks() {
            self.answer(ask);
        }
        // (One that stopped may come back when its sources change.)
        if self.menu.hud.take_leave() || self.menu.missing() {
            self.request(Request::Quit);
        }
        if events.pressed & keys::U != 0 {
            self.request(Request::ToggleHdr);
        }
        if events.pressed & keys::V != 0 {
            self.request(Request::ToggleVsync);
        }
        if events.typing != self.typing {
            self.typing = events.typing;
            self.request(Request::TextInput(self.typing));
        }
        if let Some(cursor) = changed(&mut self.cursor, self.menu.cursor()) {
            self.request(Request::Cursor(cursor));
        }
        self.menu.hud.take_frame()
    }
}

/// The pointer image to show when it is another than `shown`.
#[allow(clippy::option_option)]
pub fn changed(
    shown: &mut Option<Arc<CursorSheet>>,
    now: Option<Arc<CursorSheet>>,
) -> Option<Option<Arc<CursorSheet>>> {
    let same = match (&*shown, &now) {
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        (a, b) => a.is_none() && b.is_none(),
    };
    (!same).then(|| {
        shown.clone_from(&now);
        now
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ae_render::window::{Click, HeldKeys, Input as Key};
    use std::sync::mpsc::channel;
    use std::time::Instant;

    /// Skirmish's start menu asks for the match chosen, says why it could not
    /// start and can be tried again; it lists the saves, loads one and deletes
    /// one asked for twice. With no module that works the client closes.
    #[test]
    #[ignore = "needs the wasm32-wasip1-threads target and installed outline fonts"]
    fn the_start_menu_begins_a_match_and_says_why_it_did_not() -> Result<()> {
        let _turn = crate::hud::tests::RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        let source = Source::from_source_game("skirmish").context("Skirmish's UI")?;
        let saves = std::env::temp_dir().join(format!("ae-menu-saves-{}", std::process::id()));
        let image = crate::saves::path(Some(&saves.join("skirmish")), "Mesas 1")?;
        std::fs::create_dir_all(saves.join("skirmish"))?;
        std::fs::write(&image, "image")?;
        let about = crate::saves::About {
            game: "skirmish".into(),
            engine: ae_version::ENGINE.into(),
            settings: Default::default(),
            camera: None,
            tick: 60,
            seconds: 2.0,
        };
        std::fs::write(image.with_extension("json"), serde_json::to_vec(&about)?)?;
        let settings = Settings::new(["--saves".to_string(), saves.to_string_lossy().into()]);
        let start = |from: &str| {
            let (input, inputs) = channel();
            let (asked, requests) = channel();
            let (failures, failed) = channel();
            let module: ClientModule = Box::new(|| ae_render::module::build("skirmish"));
            crate::modules::build_skirmish();
            let menu = (source.clone(), From::Built(from.into()), "skirmish".into(), module);
            let step = StartMenu::new(inputs, asked, failed, menu, settings.clone())?;
            anyhow::Ok((step, input, requests, failures))
        };
        let (mut step, input, requests, failures) = start("skirmish_menu")?;
        let frame = |step: &mut StartMenu| step.step(&mut ModuleUi::new(None, 0), [1600, 900]);
        let since = Instant::now();
        while step.menu.told.is_none() || step.menu.reading.is_some() {
            assert!(since.elapsed().as_secs() < 100, "the menu does not load");
            assert!(step.menu.works(), "the menu does not start");
            frame(&mut step);
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let press = |step: &mut StartMenu, id: &str| {
            let (x, y) = step
                .menu
                .hud
                .middle("ui/menu.rml", id)
                .unwrap_or_else(|| panic!("no {id}"));
            let inputs = [true, false].map(|down| Key::Button {
                button: Click::LEFT,
                down,
                x,
                y,
                mods: 0,
            });
            let events = WindowEvents {
                inputs: inputs.into(),
                ..WindowEvents::default()
            };
            let batch = Input {
                events,
                held: HeldKeys::default(),
                cursor: None,
                desktop: 1.0,
            };
            input.send(batch).expect("the step is there");
            frame(step);
            frame(step);
            requests
                .try_iter()
                .filter(|r| !matches!(r, Request::Cursor(_)))
                .collect::<Vec<_>>()
        };
        // The logo behind the menu is at the window's lower left whatever its
        // size, on the panel's grid, and gives way to a panel that leaves it
        // no room.
        let logo = |step: &mut StartMenu, size: [u32; 2]| {
            let mut drawn = None;
            for _ in 0..3 {
                drawn = step.step(&mut ModuleUi::new(None, 0), size).or(drawn);
            }
            // (A hidden element keeps its box.)
            drawn?.images.iter().find(|image| image.size == [464, 92])?;
            let [x, y, w, h] = step.menu.hud.rect("ui/menu.rml", "logo-name")?;
            Some([x, size[1] as f32 - y - h, w])
        };
        assert_eq!(logo(&mut step, [1920, 1080]), Some([64.0, 108.0, 232.0]));
        // Three pieces of 112 with 8 between them, six columns further.
        let panel = step.menu.hud.rect("ui/menu.rml", "menu");
        assert_eq!(panel, Some([64.0 + 6.0 * 120.0, 184.0, 352.0, 352.0]));
        assert_eq!(logo(&mut step, [3840, 2160]), Some([128.0, 216.0, 464.0]));
        assert_eq!(logo(&mut step, [2592, 1080]), Some([40.0, 108.0, 232.0]));
        assert_eq!(logo(&mut step, [1280, 720]), Some([104.0, 108.0, 232.0]));
        // (A press is at a place of the 1600x900 window.)
        assert!(logo(&mut step, [1600, 900]).is_some());
        press(&mut step, "menu-play");
        assert_eq!(logo(&mut step, [1280, 720]), None);
        assert!(logo(&mut step, [1600, 900]).is_some());
        press(&mut step, "game-back");
        let given = || settings.given().expect("they are read");
        assert_eq!(press(&mut step, "menu-play"), []);
        for id in ["map-skirmish-mesas", "side-1", "units-50"] {
            assert_eq!(press(&mut step, id), []);
        }
        assert_eq!(given().o.units, 10_000, "nothing is set before the match");
        assert_eq!(press(&mut step, "game-start"), [Request::Start]);
        let o = given().o;
        assert_eq!(
            (o.units, o.observer, o.map.as_deref()),
            (50, Some(1), Some(crate::MESAS))
        );
        failures.send((Action::Start, "no such map".into()))?;
        assert_eq!(press(&mut step, "game-note"), []);
        press(&mut step, "kind-battle2");
        assert_eq!(press(&mut step, "game-start"), [Request::Start], "once more");
        assert!(given().battle2 && given().o.observer.is_none());
        failures.send((Action::Start, "no such map".into()))?;
        press(&mut step, "game-note");
        // The other map: the battle over the river is the Mesas' alone, so it
        // gives way to watching, and is not offered.
        press(&mut step, "map-skirmish-straits");
        assert!(step.menu.hud.middle("ui/menu.rml", "kind-battle2").is_none());
        assert_eq!(press(&mut step, "game-start"), [Request::Start]);
        let g = given();
        assert_eq!(
            (g.o.map.as_deref(), g.battle, g.battle2),
            (Some("skirmish-straits"), false, false)
        );
        // It has a battle of its own.
        failures.send((Action::Start, "no such map".into()))?;
        press(&mut step, "game-note");
        press(&mut step, "kind-battle");
        assert_eq!(press(&mut step, "game-start"), [Request::Start]);
        let o = crate::complete(given())?;
        assert_eq!((o.observer, &o.starts[..]), (None, &crate::STRAITS_BASES[..]));
        failures.send((Action::Start, "no such map".into()))?;
        press(&mut step, "game-note");
        press(&mut step, "map-skirmish-mesas");
        press(&mut step, "game-back");

        press(&mut step, "menu-load");
        assert_eq!(press(&mut step, "load-Mesas 1"), [Request::Load(image.clone())]);
        failures.send((Action::LoadMatch, "damaged".into()))?;
        press(&mut step, "saves-note");
        press(&mut step, "delete-Mesas 1");
        assert!(image.is_file(), "asked once");
        press(&mut step, "delete-Mesas 1");
        assert!(!image.exists() && !image.with_extension("json").exists());
        press(&mut step, "saves-back");

        // The game's own settings are read from its client module, and stand
        // with the client's.
        let since = Instant::now();
        while settings.generation() == 0 {
            assert!(since.elapsed().as_secs() < 100, "the game's settings are read");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        press(&mut step, "menu-settings");
        press(&mut step, "group-Interface");
        press(&mut step, "switch-icons.counts");
        press(&mut step, "switch-icons.group");
        assert_eq!(given().o.set, "icons.counts=1\nicons.group=0\n");
        press(&mut step, "switch-icons.group");
        press(&mut step, "lever-icons.size");
        press(&mut step, "group-Graphics");
        press(&mut step, "switch-shadows");
        let set = "icons.counts=1\nicons.group=1\nicons.size=34\n";
        assert_eq!(given().o.set, set, "the middle of 4 to 64");
        assert!(!given().o.shadows);
        press(&mut step, "settings-back");
        press(&mut step, "menu-multiplayer");
        press(&mut step, "multiplayer-back");
        assert_eq!(press(&mut step, "menu-quit"), [Request::Quit]);
        std::fs::remove_dir_all(&saves)?;

        // (One runtime of RmlUi at a time.)
        drop(step);
        let (mut step, _input, requests, _failures) = start("/nowhere/menu.wasm")?;
        while !step.menu.settled() {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        step.step(&mut ModuleUi::new(None, 0), [1600, 900]);
        assert_eq!(requests.try_iter().next(), Some(Request::Quit));
        Ok(())
    }

    /// Skirmish's client module declares its settings: each has a name and a
    /// place, none is one the client or the engine writes among the render
    /// settings itself (the module would never see it changed), and the documented `--set`s of
    /// them are taken.
    #[test]
    #[ignore = "needs the wasm32-wasip1-threads target"]
    fn skirmish_s_settings_are_declared() -> Result<()> {
        let wasm = ae_render::module::build("skirmish")?;
        let all = crate::settings::declared(&wasm)?;
        assert!(all.len() > 30, "{} settings", all.len());
        let mut writes = include_str!("lib.rs").to_string();
        for file in std::fs::read_dir(ae_sim::build::repo_root().join("crates/ae_render/src/scene"))? {
            writes += &std::fs::read_to_string(file?.path())?;
        }
        assert!(writes.contains("water.foam="), "the sources that write them");
        let code = |line: &&str| !line.trim_start().starts_with("//");
        let writes: Vec<&str> = writes.lines().filter(code).collect();
        for d in &all {
            for before in ["\"", "\\n", " "] {
                let written = format!("{before}{}=", d.key);
                assert!(
                    !writes.iter().any(|line| line.contains(&written)),
                    "{} is written already",
                    d.key
                );
            }
            assert!(d.place.contains('/'), "{} has a section", d.key);
        }
        crate::settings::check_set(&wasm, "icons.size=22\nterrain.relief=0\nfog.look=today\nicons.demo=1\n")?;
        for (bad, says) in [
            ("icons.size=100", "from 4 to 64"),
            ("icons.crowd=1.5", "whole"),
            ("edges=9", "0, 1, 2"),
            ("terrain.relief=some", "1 or 0"),
        ] {
            let error = format!("{:#}", crate::settings::check_set(&wasm, bad).unwrap_err());
            assert!(error.contains(says), "{bad}: {error}");
        }
        Ok(())
    }

    /// The start menu, its buttons pressed by their names.
    struct Pressed {
        menu: StartMenu,
        input: Sender<Input>,
        ids: Receiver<&'static str>,
    }

    impl ClientStep for Pressed {
        fn step(&mut self, module: &mut ModuleUi<'_>, extent: [u32; 2]) -> Option<Arc<ae_ui::Frame>> {
            for id in self.ids.try_iter() {
                let (x, y) = self
                    .menu
                    .menu
                    .hud
                    .middle("ui/menu.rml", id)
                    .unwrap_or_else(|| panic!("no {id}"));
                for down in [true, false] {
                    let events = WindowEvents {
                        inputs: vec![Key::Button {
                            button: Click::LEFT,
                            down,
                            x,
                            y,
                            mods: 0,
                        }],
                        ..WindowEvents::default()
                    };
                    let _ = self.input.send(Input {
                        events,
                        held: HeldKeys::default(),
                        cursor: None,
                        desktop: 1.0,
                    });
                }
            }
            self.menu.step(module, extent)
        }
    }

    /// The start menu and every page of its settings are drawn over an app
    /// with no scene (`AE_TEST_CAPTURE_DIR` saves them).
    #[test]
    #[ignore = "needs a Vulkan 1.3 GPU, the wasm32-wasip1-threads target and installed outline fonts"]
    fn the_start_menu_is_drawn_without_a_scene() -> Result<()> {
        use ae_render::device::{GpuDevice, GpuInstance};
        use ae_render::executor::ExecutorConfig;
        use ae_render::scene::{Output, SceneApp, Tail};
        use ae_render::thread::{Headless, RenderApp, TargetInfo};
        const EXTENT: ash::vk::Extent2D = ash::vk::Extent2D {
            width: 1536,
            height: 864,
        };
        let _turn = crate::hud::tests::RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
        let instance = Arc::new(GpuInstance::new(&[], Some(true))?);
        let gpu = Arc::new(GpuDevice::new(instance, None)?);
        let source = Source::from_source_game("skirmish").context("Skirmish's UI")?;
        let saves = std::env::temp_dir().join(format!("ae-menu-drawn-saves-{}", std::process::id()));
        std::fs::create_dir_all(saves.join("skirmish"))?;
        for (name, engine, seconds) in [
            ("Mesas 1", ae_version::ENGINE, 754.0),
            ("Before the bridge", ae_version::ENGINE, 4000.0),
            ("Old", "0.0.1+0123456789ab", 61.0),
        ] {
            let image = crate::saves::path(Some(&saves.join("skirmish")), name)?;
            let about = crate::saves::About {
                game: "skirmish".into(),
                engine: engine.into(),
                settings: [("map".to_string(), crate::MESAS.to_string())].into(),
                camera: None,
                tick: 1,
                seconds,
            };
            std::fs::write(&image, "image")?;
            std::fs::write(image.with_extension("json"), serde_json::to_vec(&about)?)?;
        }
        let settings = Settings::new(["--saves".to_string(), saves.to_string_lossy().into()]);
        let wasm = ae_render::module::build("skirmish")?;
        settings.declare(&wasm)?;
        let module: ClientModule = Box::new(|| Ok(wasm));
        let window = settings.clone();
        let mut spec = crate::output_spec(&settings.given()?.o);
        spec.encoding = ae_render::encode::OutputEncoding::Sdr;
        let (press, ids) = channel();
        let (input, inputs) = channel();
        let (asked, _requests) = channel();
        let (_failures, failed) = channel();
        let mut app = SceneApp::ui_only(Tail::new(Output::Readback, spec)).with_client(Box::new(move || {
            crate::modules::build_skirmish();
            let from = From::Built("skirmish_menu".into());
            let mut menu = StartMenu::new(
                inputs,
                asked,
                failed,
                (source, from, "skirmish".into(), module),
                settings,
            )?;
            while !menu.menu.settled() || menu.menu.reading.as_ref().is_some_and(|r| !r.is_finished()) {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            Ok(Box::new(Pressed { menu, input, ids }) as Box<dyn ClientStep>)
        }));
        let mut h = {
            let target = TargetInfo {
                extent: EXTENT,
                format: ash::vk::Format::R8G8B8A8_SRGB,
                color_space: ash::vk::ColorSpaceKHR::SRGB_NONLINEAR,
            };
            Headless::new(&gpu, &mut app, target, ExecutorConfig::default())?
        };
        let mut shot = |app: &mut SceneApp, name: &str| -> Result<Vec<u8>> {
            h.frames(app, 4)?;
            h.wait()?;
            let pixels = app.readback().context("a picture")?;
            if let Ok(dir) = std::env::var("AE_TEST_CAPTURE_DIR") {
                crate::write_ppm(&format!("{dir}/menu-{name}.ppm"), &pixels, EXTENT)?;
            }
            Ok(pixels)
        };
        let mut pages = vec![shot(&mut app, "start")?];
        for (page, back) in [
            ("menu-play", "game-back"),
            ("menu-load", "saves-back"),
            ("menu-multiplayer", "multiplayer-back"),
        ] {
            press.send(page)?;
            pages.push(shot(&mut app, page)?);
            press.send(back)?;
            shot(&mut app, back)?;
        }
        press.send("menu-settings")?;
        for group in [
            "group-Game",
            "group-Network",
            "group-Sound",
            "group-Display",
            "group-Graphics",
            "group-Interface",
            "group-Advanced",
        ] {
            if group != "group-Game" {
                press.send(group)?;
            }
            pages.push(shot(&mut app, group)?);
            if group == "group-Display" {
                // Greyed out, and a press changes nothing.
                window.idle("native-resolution", Some("Nothing to gain here"));
                pages.push(shot(&mut app, "idle")?);
                press.send("switch-native-resolution")?;
                shot(&mut app, "idle-pressed")?;
                assert!(!window.given()?.o.native_resolution);
            }
            if group == "group-Sound" {
                press.send("lever-volume-ui")?;
                shot(&mut app, "lever")?;
            }
        }
        for (k, page) in pages.iter().enumerate() {
            assert!(pages[..k].iter().all(|p| p != page), "page {k} is another picture");
        }
        std::fs::remove_dir_all(&saves)?;
        drop(h);
        RenderApp::destroy(&mut app, &gpu);
        let counters = &gpu.instance.counters;
        assert_eq!((counters.errors(), counters.warnings()), (0, 0), "validation messages");
        Ok(())
    }
}
