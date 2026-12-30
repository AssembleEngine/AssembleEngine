//! A run of the client: one window, and in it the game's start menu
//! (`--menu`) and matches, one at a time. Each has a render thread of its
//! own; the window, the Vulkan instance and the settings ([`Args`]) stay.

use super::*;
use crate::menu::{Code, Host, Live, Settings, StartMenu};
use crate::settings::Args;
use ae_ui_sdk::{Action, Event};
use std::sync::mpsc::{Receiver, Sender, channel};

/// What comes after a start menu or a match.
enum Next {
    Close,
    /// Back to where it began: the start menu, or closing.
    Leave,
    /// A match with the settings as they are.
    Start,
    /// The start menu, with why a match did not start.
    Front(Option<String>),
    Match(Box<Game>),
}

/// A match, read and built.
struct Game {
    o: Options,
    source: Arc<TerrainSource>,
    nav: Arc<Terrain>,
    /// The client module and the name a watcher rebuilds it from.
    module: (Option<String>, Vec<u8>),
    menu: Option<(Option<String>, Vec<u8>)>,
}

/// Read what a match with `o` needs: nothing of the window's, so a start
/// menu goes on meanwhile.
fn load(mut o: Options) -> Result<Game> {
    // (The first options' are applied; a later match's do nothing.)
    ae_render::driver_shenanigans::take_choices(&mut o.set)?;
    ae_threads::configure(o.workers);
    let (source, nav) = ae_render::startup::phase("terrain", || terrain_source(&o))?;
    let (module, menu) = match o.capture {
        Some(_) => Default::default(),
        // Built (a nested cargo build each, a real compile after their
        // sources change) before the sim's thread starts, so the sim does
        // not tick meanwhile.
        None => ae_render::startup::phase("client modules built (cargo)", || {
            anyhow::Ok((client_module(&o)?, menu_module(&o)?))
        })?,
    };
    Ok(Game {
        source: Arc::new(source),
        nav,
        module,
        menu,
        o,
    })
}

/// What the process does once, before any window. Some: that was all of it.
fn prepare(o: &mut Options) -> Result<Option<ExitCode>> {
    let workarounds = ae_render::driver_shenanigans::take_choices(&mut o.set)?;
    // Safety: this is the only thread yet, and there is no Vulkan instance.
    unsafe { ae_render::driver_shenanigans::apply(&workarounds) };
    ae_threads::configure(o.workers);
    if o.probe_display {
        // A window is needed for a surface, and on Wayland the compositor
        // describes it only once it is mapped; nothing is rendered.
        let mut window = SdlWindow::new("AssembleEngine display probe", 320, 200)?;
        ae_render::display::probe(&mut window)?;
        return Ok(Some(ExitCode::SUCCESS));
    }
    if let Some(b) = &o.bench {
        let ran = bench::run(&bench::BenchOptions {
            record_threads: o.record_threads,
            particles_full: o.particles_full,
            msaa: o.msaa,
            particle_checkerboard: o.particle_checkerboard,
            particle_blend: o.particle_blend,
            unit_lod_pixels: o.unit_lod_pixels,
            unit_lod_budget: o.unit_lod_budget,
            unit_min_pixels: o.unit_min_pixels,
            decal_relief: o.decal_relief,
            camera: o.camera,
            shadows: o.shadows,
            shadow_lod: o.shadow_lod.clone(),
            set: o.set.clone(),
            bolts_show: o.bolts_show,
            client_module: o.client_module.clone(),
            content: o.content.clone(),
            ..b.clone()
        });
        return ran.map(Some);
    }
    ae_render::device::keep_pipelines_on_disk();
    ae_render::module::keep_compiled_on_disk();
    if o.capture.is_none() {
        ae_render::startup::begin();
    }
    Ok(None)
}

/// The run that `o` asks for: the options `settings` give, which a menu may
/// change for the next match.
pub fn run(mut o: Options, settings: Args) -> Result<ExitCode> {
    let menu = o.menu;
    anyhow::ensure!(
        !menu || o.bench.is_none() && o.capture.is_none() && !o.probe_display,
        "--menu opens the window; --bench, --capture and --probe-display do without"
    );
    if let Some(code) = prepare(&mut o)? {
        return Ok(code);
    }
    let settings: Settings = Arc::new(Mutex::new(settings));
    let (mut next, mut shell) = if menu {
        (Next::Front(None), Shell::new(&o, settings)?)
    } else {
        let game = load(o)?;
        if let Some(path) = &game.o.capture {
            return capture(game.source, game.nav, &game.o, path);
        }
        let shell = Shell::new(&game.o, settings)?;
        (Next::Match(Box::new(game)), shell)
    };
    let mut front: Option<Front> = None;
    loop {
        next = match next {
            Next::Close => break,
            Next::Leave if menu => Next::Front(None),
            Next::Leave => Next::Close,
            Next::Start => match shell.args().options().and_then(load) {
                Ok(game) => Next::Match(Box::new(game)),
                Err(error) => failed(&error),
            },
            Next::Match(game) => match shell.play(*game) {
                Err(error) if menu => failed(&error),
                ended => ended?,
            },
            Next::Front(failed) => {
                match (shell.args().front().and_then(Front::new), &front) {
                    (Ok(new), _) => front = Some(new),
                    // The settings of the match that failed may not do for a
                    // menu either: the one before does.
                    (Err(error), Some(_)) => eprintln!("the start menu stays as it was: {error:#}"),
                    (Err(error), None) => return Err(error),
                }
                let front = front.as_ref().context("a start menu")?;
                shell.start_menu(front, failed)?
            }
        };
    }
    let counted = &shell.vulkan;
    Ok(if counted.counters.errors() + counted.counters.warnings() > 0 {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    })
}

fn failed(error: &anyhow::Error) -> Next {
    eprintln!("no match: {error:#}");
    Next::Front(Some(format!("{error:#}")))
}

/// What the start menu runs from.
struct Front {
    o: Options,
    source: hud::Source,
    module: (Option<String>, Vec<u8>),
}

impl Front {
    fn new(o: Options) -> Result<Self> {
        let module = ae_render::startup::phase("menu module built (cargo)", || menu_module(&o))?;
        Ok(Self {
            module: module.with_context(|| format!("{} has no menu (--menu-module names one)", o.game))?,
            source: o.game_ui.clone().context("the game has no UI documents")?,
            o,
        })
    }
}

/// The menu's module, and the watcher that rebuilds one built from source.
fn watched((name, bytes): (Option<String>, Vec<u8>)) -> (Code, Option<watch::ModuleWatch>) {
    let reload = Arc::default();
    let code = Code {
        bytes: bytes.clone(),
        reload: Arc::clone(&reload),
    };
    (code, name.map(|name| watch::ModuleWatch::start(name, bytes, reload)))
}

fn output(o: &Options) -> ae_render::scene::OutputSpec {
    ae_render::scene::OutputSpec {
        encoding: ae_render::encode::OutputEncoding::Sdr,
        levels: ae_render::encode::DisplayLevels::FLAT,
        working: o.working_space,
        gamut: ae_render::colorspace::Gamut::Bt709,
    }
}

fn hdr_name(request: HdrRequest) -> &'static str {
    let named = settings::HDRS.iter().find(|(_, r)| *r == request);
    named.map_or("auto", |(name, _)| name)
}

/// What stays from the start menu to a match and back.
struct Shell {
    /// The run's one Vulkan instance, dropped before the window.
    vulkan: Arc<GpuInstance>,
    window: SdlWindow,
    settings: Settings,
    hdr_settings: Arc<Mutex<HdrSettings>>,
    hdr_capable: bool,
    headroom: f32,
    display_peak: f32,
    hdr_request: HdrRequest,
    /// What the U key turns on.
    hdr_on: HdrRequest,
    /// SDL's HDR properties arrive with the compositor's surface description
    /// after the event: read them until the SDR white level is there.
    hdr_settle: Option<Instant>,
    /// The setting, as last applied: the player may size the window since.
    maximized: bool,
    vsync: bool,
    profiling: bool,
    /// When the first frame's thread started: what `--seconds` counts from.
    started: Option<Instant>,
    /// A test hook for the runtime HDR toggle (the U key path), since a
    /// Wayland session has no synthetic keyboard here: flip every N seconds.
    hdr_toggle_seconds: Option<f32>,
    next_hdr_toggle: f32,
}

impl Shell {
    fn new(o: &Options, settings: Settings) -> Result<Self> {
        let since = Instant::now();
        let (width, height) = o.stage.as_ref().map_or((1280, 720), |_| effects::WINDOW);
        let mut window = SdlWindow::new("AssembleEngine", width, height)?;
        if o.maximized {
            window.maximize();
        }
        ae_render::startup::log("window", since);
        let vulkan = ae_render::startup::phase("Vulkan instance", || {
            anyhow::Ok(Arc::new(GpuInstance::new(&window.instance_extensions()?, None)?))
        })?;
        // SDL owns the window's HDR state and delivers it once the window is
        // mapped; read it before the swapchain is created (M13 stage 5).
        let display_state = ae_render::startup::phase("window's HDR state", || {
            ae_render::display::settled_hdr_state(&mut window)
        });
        let hdr_capable = display_state.enabled && display_state.headroom > 1.0 && display_state.sdr_white_level > 0.0;
        let headroom = if hdr_capable { display_state.headroom } else { 1.0 };
        let display_peak = if hdr_capable { display_state.peak_nits() } else { 0.0 };
        println!(
            "[hdr] --hdr {} | SDL HDR {} | SDR white {:.1} nits | headroom {:.3}x | paper white {} | peak {}",
            hdr_name(o.hdr),
            if display_state.enabled { "enabled" } else { "off" },
            display_state.paper_white_nits(),
            headroom,
            o.paper_white
                .map(|n| format!("{n:.1} nits (--paper-white)"))
                .unwrap_or_else(|| "the WSI's reference".into()),
            o.peak
                .map(|n| format!("{n:.1} nits (--peak)"))
                .unwrap_or_else(|| format!("paper white × headroom (the panel's {display_peak:.1} nits)")),
        );
        Ok(Self {
            vulkan,
            window,
            settings,
            hdr_settings: Arc::new(Mutex::new(HdrSettings {
                paper_white: o.paper_white,
                peak: o.peak,
                headroom,
                display_peak,
            })),
            hdr_capable,
            headroom,
            display_peak,
            hdr_request: o.hdr,
            hdr_on: o.hdr.toggled_on(),
            hdr_settle: None,
            maximized: o.maximized,
            vsync: o.present == PresentPolicy::Fifo,
            profiling: o.gpu_profile,
            started: None,
            hdr_toggle_seconds: std::env::var("AE_HDR_TOGGLE_SECONDS").ok().and_then(|s| s.parse().ok()),
            next_hdr_toggle: 0.0,
        })
    }

    /// The settings as they are.
    fn args(&self) -> Args {
        self.settings.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    /// A setting changed another way than by a menu.
    fn note(&self, name: &str, value: &str) {
        let mut settings = self.settings.lock().unwrap_or_else(|p| p.into_inner());
        if let Err(error) = settings.configure(name, value) {
            eprintln!("setting {name}: {error:#}");
        }
    }

    /// A match's volumes, where its HUD changed them, are the next one's.
    fn keep_volumes(&self, mut now: audio::Volumes, mut was: audio::Volumes) {
        for name in ["volume", "volume-world", "volume-ui", "volume-music"] {
            let (now, was) = (menu::volume(&mut now, name), menu::volume(&mut was, name));
            if let (Some(now), true) = (&now, now != was) {
                self.note(name, &now.to_string());
            }
        }
    }

    fn hdr(&self) -> HdrControl {
        HdrControl {
            request: self.hdr_request,
            capable: self.hdr_capable,
            headroom: self.headroom,
        }
    }

    /// A render thread's configuration with `o`, which becomes the window's.
    fn config(&mut self, o: &Options) -> GpuRenderConfig {
        self.hdr_request = o.hdr;
        if o.hdr != HdrRequest::Off {
            self.hdr_on = o.hdr.toggled_on();
        }
        self.vsync = o.present == PresentPolicy::Fifo;
        {
            let mut settings = self.hdr_settings.lock().unwrap_or_else(|p| p.into_inner());
            settings.paper_white = o.paper_white;
            settings.peak = o.peak;
        }
        if o.maximized && !self.maximized {
            self.window.maximize();
        }
        self.maximized = o.maximized;
        self.window.set_cursor(None);
        self.window.set_text_input(false);
        self.started.get_or_insert_with(Instant::now);
        GpuRenderConfig {
            frames_in_flight: o.frames_in_flight,
            early: o.early,
            present: o.present,
            max_fps: 0,
            profile: self.profiling,
            verbose: false,
            record_threads: o.record_threads,
            hdr: self.hdr(),
        }
    }

    /// One turn of the window's loop: its events to the client step, and what
    /// that asked of it. Some: the screen ends. `units`: what a printed
    /// profile says of them.
    fn turn(
        &mut self,
        o: &Options,
        thread: &GpuRenderThread,
        inputs: &Sender<play::Input>,
        requests: &Receiver<play::Request>,
        units: impl Fn() -> Option<String>,
    ) -> Option<Next> {
        let ran = self.started.map_or(0.0, |s| s.elapsed().as_secs_f32());
        let events = self.window.pump();
        // The window's own: resize, minimise, the HDR state.
        thread.handle_events(&events);
        let (quit, hdr_changed, display_changed) = (events.quit, events.hdr_changed, events.display_changed);
        if !events.inputs.is_empty() {
            let _ = inputs.send(play::Input {
                events,
                held: self.window.held(),
                cursor: self.window.cursor(),
            });
        }
        let (mut hdr, mut vsync, mut next) = (None, None, None);
        let toggled_hdr = |shell: &Self| match shell.hdr_request {
            HdrRequest::Off => shell.hdr_on,
            _ => HdrRequest::Off,
        };
        for request in requests.try_iter() {
            match request {
                play::Request::Quit => next = Some(Next::Close),
                play::Request::Leave => next = Some(Next::Leave),
                play::Request::Start => next = Some(Next::Start),
                play::Request::Hdr(to) => hdr = Some(to),
                play::Request::Vsync(on) => vsync = Some(on),
                play::Request::ToggleHdr => hdr = Some(toggled_hdr(self)),
                play::Request::ToggleVsync => vsync = Some(!self.vsync),
                play::Request::ToggleProfile => {
                    self.profiling = !self.profiling;
                    thread.set_profile(self.profiling);
                    println!(
                        "GPU profiling {}",
                        if self.profiling {
                            "on: the title shows the GPU total and the 3 costliest passes, Ctrl+P prints every pass and shader"
                        } else {
                            "off"
                        }
                    );
                }
                play::Request::PrintProfile if self.profiling => {
                    let render = thread.stats();
                    match &render.profile {
                        Some(summary) => print!(
                            "{}",
                            summary.table(&profile_header(
                                summary,
                                render.extent,
                                &render.output,
                                &render.present_mode,
                                units()
                            ))
                        ),
                        None => println!("GPU profile: no frame read back yet"),
                    }
                }
                play::Request::PrintProfile => {}
                play::Request::TextInput(on) => self.window.set_text_input(on),
                play::Request::Cursor(sheet) => self.window.set_cursor(sheet.as_ref()),
            }
        }
        if let Some(every) = self.hdr_toggle_seconds
            && ran >= self.next_hdr_toggle
        {
            self.next_hdr_toggle += every;
            hdr = Some(toggled_hdr(self));
        }
        if let Some(request) = hdr {
            self.hdr_request = request;
            if request != HdrRequest::Off {
                self.hdr_on = request;
            }
            self.note("hdr", hdr_name(request));
            println!(
                "HDR {}",
                match request {
                    HdrRequest::Off => "off (SDR)",
                    on => hdr_name(on),
                }
            );
            thread.set_hdr(self.hdr());
        }
        if hdr_changed || display_changed {
            // The compositor's HDR switch or a display change: re-read SDL
            // and recreate the swapchain for the new state.
            self.hdr_settle = Some(Instant::now());
        }
        if let Some(since) = self.hdr_settle {
            let state = ae_render::display::hdr_state(&self.window);
            if state.sdr_white_level > 0.0 || since.elapsed().as_millis() > 800 {
                self.hdr_capable = state.enabled && state.headroom > 1.0 && state.sdr_white_level > 0.0;
                self.headroom = if self.hdr_capable { state.headroom } else { 1.0 };
                self.display_peak = if self.hdr_capable { state.peak_nits() } else { 0.0 };
                if let Ok(mut settings) = self.hdr_settings.lock() {
                    settings.headroom = self.headroom;
                    settings.display_peak = self.display_peak;
                }
                println!(
                    "[hdr] window state changed: HDR {} | SDR white {:.1} nits | headroom {:.3}x | peak {:.1} nits | {}",
                    if state.enabled { "enabled" } else { "off" },
                    state.paper_white_nits(),
                    self.headroom,
                    self.display_peak,
                    if self.hdr_capable { "capable" } else { "SDR only" }
                );
                thread.set_hdr(self.hdr());
                self.hdr_settle = None;
            }
        }
        if let Some(on) = vsync {
            self.vsync = on;
            self.note("vsync", if on { "true" } else { "false" });
            thread.set_present(if on {
                PresentPolicy::Fifo
            } else {
                PresentPolicy::Mailbox
            });
            println!("vsync {}", if on { "on" } else { "off" });
        }
        if quit || !thread.running() || o.seconds.is_some_and(|s| ran >= s) {
            return Some(Next::Close);
        }
        next
    }

    /// The start menu: the menu module's UI and nothing else, until it
    /// starts a match or closes the window. The match is read meanwhile.
    fn start_menu(&mut self, front: &Front, failed: Option<String>) -> Result<Next> {
        use ae_render::scene::{ClientStep, Output, SceneApp, Tail};
        let o = &front.o;
        let (input_tx, input_rx) = channel();
        let (request_tx, requests) = channel();
        let (news_tx, news) = channel();
        let tell = |reason: String| {
            let _ = news_tx.send(Event::Failed {
                action: Action::Start,
                target: reason,
            });
        };
        if let Some(reason) = failed {
            tell(reason);
        }
        let (code, _watch) = watched(front.module.clone());
        let host = Host {
            settings: self.settings.clone(),
            live: Live::default(),
            requests: request_tx,
            online: false,
        };
        let source = front.source.clone();
        let app = SceneApp::ui_only(Tail::new(Output::Present, output(o)))
            .with_hdr(self.hdr_settings.clone(), o.display_gamut)
            .with_client(Box::new(move || {
                let menu = StartMenu::new(input_rx, news, &code, &source, true, host)?;
                Ok(Box::new(menu) as Box<dyn ClientStep>)
            }));
        self.window.set_title("AssembleEngine");
        let config = self.config(o);
        let mut thread = GpuRenderThread::start(self.vulkan.clone(), &self.window, app, config)?;
        let mut loading: Option<std::thread::JoinHandle<Result<Game>>> = None;
        let next = loop {
            match self.turn(o, &thread, &input_tx, &requests, || None) {
                Some(Next::Start) if loading.is_some() => {}
                Some(Next::Start) => {
                    let args = self.args();
                    let load = move || args.options().and_then(load);
                    loading = Some(std::thread::Builder::new().name("match load".into()).spawn(load)?);
                }
                Some(next) => break next,
                None => {}
            }
            if let Some(done) = loading.take_if(|l| l.is_finished()) {
                match done.join() {
                    Ok(Ok(game)) => break Next::Match(Box::new(game)),
                    Ok(Err(error)) => {
                        eprintln!("no match: {error:#}");
                        tell(format!("{error:#}"));
                    }
                    Err(_) => tell("reading the match failed (see the terminal)".into()),
                }
            }
            std::thread::sleep(Duration::from_millis(2));
        };
        let stats = thread.stop();
        println!(
            "start menu: {} frames, {}",
            stats.frames,
            validation_text(stats.validation, stats.validation_errors, stats.validation_warnings)
        );
        if let Some(error) = stats.error {
            bail!("render thread: {error}");
        }
        Ok(next)
    }

    /// A match, until it is left.
    fn play(&mut self, game: Game) -> Result<Next> {
        let shell = self;
        let Game {
            o,
            source,
            nav,
            module: (name, wasm),
            menu,
        } = game;
        let (menu, _menu_watch) = menu.map(watched).unzip();
        let since = Instant::now();
        let content = content_reader(&o)?;
        // After the window (SDL's init on the main thread), dropped before it.
        let sound = if o.no_audio {
            None
        } else {
            let reader =
                (content.as_ref()).map_or_else(|| Arc::new(|_: &str| None) as ae_audio::Reader, |c| c.read.clone());
            match audio::Sound::open(reader, o.speakers, o.volumes) {
                Ok(s) => Some(s),
                Err(e) => {
                    eprintln!("[audio] no sound: {e:#}");
                    None
                }
            }
        };
        ae_render::startup::log("content and audio", since);
        let mut sim_thread = None;
        let mut ground_thread = None;
        let mut edits = None;
        let ui: sim::UiQueue = Arc::default();
        let sim_speed = match &o.online {
            Some(_) => sim::SimSpeed::fixed(),
            None => sim::SimSpeed::starting_at(o.sim_speed),
        };
        let ui_view = o.game_ui.as_ref().map(|_| sim::UiViewFeed::default());
        // Input goes to the client step on the render thread; what it asks of
        // the window comes back.
        let (input_tx, input_rx) = channel::<play::Input>();
        let (request_tx, requests) = channel::<play::Request>();
        // The scene through Skirmish's client module (`--client-module` names
        // another), its HUD, the sim's thread and the ground's.
        // `AE_CHANNEL_STATS=S`: the channels' turns every S seconds (each
        // window on its own); unset, they count nothing.
        let channel_window = std::env::var("AE_CHANNEL_STATS")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|s| *s > 0.0)
            .map(Duration::from_secs_f32);
        let channels = match channel_window {
            Some(_) => ae_store::channel::Channels::measured(),
            None => ae_store::channel::Channels::new(),
        };
        let (mut thread, module) = {
            use ae_render::scene::{NoAssets, Output, SceneApp, Tail};
            let mut inputs = ae_render::startup::phase("scene inputs", || scene_inputs(source.clone(), &o, false))?;
            if let Some(mut s) = sim_options(&o)? {
                s.channels = channels.clone();
                let link = ae_render::startup::phase("sim module built (cargo), models read", || s.render_link())?;
                inputs = inputs.with_units(ae_render::startup::phase("units set up", || {
                    units_setup(&s, link.clone(), o.unit_min_pixels)
                })?);
                let vision = observer_vision(&s);
                if let Some(v) = &vision {
                    inputs = inputs.with_vision(v.clone());
                }
                s.terrain = Some(nav.clone());
                let ground = Arc::new(GroundOut::default());
                ground_thread = Some(ground::GroundThread::start(
                    ground.clone(),
                    source.clone(),
                    Arc::clone(&nav.ground),
                    inputs.ground.edits.clone(),
                ));
                edits = Some(inputs.ground.edits.clone());
                sim_thread = Some(sim::SimThread::start(
                    true,
                    s,
                    link,
                    ground,
                    vision,
                    ui.clone(),
                    sim_speed.clone(),
                    ui_view.clone(),
                    o.online.clone(),
                ));
            } else if let Some(stage) = &o.stage {
                inputs = stage.set(inputs, &source, &o)?;
            }
            let terrain = inputs.view.clone();
            let config = shell.config(&o);
            let mut app = SceneApp::new(
                wasm.clone(),
                Tail::new(Output::Present, output(&o)).with_scaling(scaling(&o)?),
                Box::new(inputs),
                Box::new(NoAssets),
            )
            .with_hdr(shell.hdr_settings.clone(), o.display_gamut)
            .with_content(content.clone(), channels.clone())
            .with_audio(
                sound
                    .as_ref()
                    .map(|s| s.out.clone() as Arc<dyn ae_render::module::AudioOut>),
            )
            // (Not in the effect editor: it changes the rows the worker would
            // read.)
            .with_worker(o.stage.is_none());
            let world = play::World {
                terrain,
                source: source.clone(),
                ui: ui.clone(),
                sim_speed: sim_speed.clone(),
                view: ui_view.clone(),
                players: o.online.as_ref().map(|n| n.players.clone()),
                water_volume: o.water && o.water_quality.tiers().volume,
                observer: o.observer.is_some() && o.online.is_none(),
                exercise: o.exercise,
                closest: o.stage.as_ref().map(|_| effects::CLOSEST),
                saver: o.stage.as_ref().map(|_| effects::saver(&o)),
            };
            let host = Host {
                settings: shell.settings.clone(),
                live: Live {
                    terrain: Some(world.terrain.clone()),
                    sound: sound.as_ref().map(|s| s.out.clone()),
                    sim_speed: o.online.is_none().then(|| sim_speed.clone()),
                    shadows: o.shadows,
                    water: o.water,
                },
                requests: request_tx.clone(),
                online: o.online.is_some(),
            };
            let hud = o.game_ui.clone().map(|source| (source, true));
            app = app.with_client(Box::new(move || {
                let play = play::Play::new(input_rx, request_tx, hud, menu.as_ref(), host, world)?;
                Ok(Box::new(play) as Box<dyn ae_render::scene::ClientStep>)
            }));
            // A module built from source is rebuilt and swapped in when its
            // sources change; a package's is not watched.
            let module = (
                name.map(|name| watch::ModuleWatch::start(name, wasm, app.reload.clone())),
                app.status.clone(),
            );
            ae_render::startup::log("render thread starts", Instant::now());
            (
                GpuRenderThread::start(shell.vulkan.clone(), &shell.window, app, config)?,
                module,
            )
        };
        let started = Instant::now();
        let mut sample = (Instant::now(), 0u64);
        let mut step = 0;
        let mut module_errors = 0;
        let mut last_module_error: Option<String> = None;
        let mut channel_window_started = Instant::now();
        // `AE_AUDIO_STATS=S`: the mixer's frames every S seconds (each window
        // on its own).
        let audio_window = std::env::var("AE_AUDIO_STATS")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|s| *s > 0.0)
            .map(Duration::from_secs_f32);
        let mut audio_window_started = Instant::now();
        let mut audio_was = ae_audio::Stats::default();
        let next = loop {
            if let (Some(every), Some(sound)) = (audio_window, &sound)
                && audio_window_started.elapsed() >= every
            {
                let now = sound.out.stats();
                println!(
                    "at {:.0} s: {}",
                    started.elapsed().as_secs_f32(),
                    audio::timing_line(&sound.out.timing(true), &now, &audio_was)
                );
                audio_was = now;
                audio_window_started = Instant::now();
            }
            if let Some(every) = channel_window
                && channel_window_started.elapsed() >= every
            {
                let sim = sim_thread.as_ref().map(|t| t.stats());
                if let Some(s) = sim.filter(|s| s.ready) {
                    println!(
                        "at {:.0} s: sim tick {}, {:.2} ms/tick, capture + stream {:.3} ms/tick, {} late",
                        started.elapsed().as_secs_f32(),
                        s.tick,
                        s.tick_ms,
                        s.capture_ms,
                        s.late
                    );
                }
                print_channel_stats(&channels, true);
                channel_window_started = Instant::now();
            }
            if let (Some(_), Some(view)) = (&o.stage, &ui_view) {
                let beat = (started.elapsed().as_secs_f32() * effects::BEATS) as u64;
                *view.lock().unwrap_or_else(|p| p.into_inner()) = Some(effects::beat(beat));
            }
            let units = || {
                let stats = sim_thread.as_ref().map(|t: &sim::SimThread| t.stats());
                stats.filter(|s| s.ready).map(|s| format!("{} units", s.units))
            };
            if let Some(next) = shell.turn(&o, &thread, &input_tx, &requests, units) {
                break next;
            }
            if o.exercise {
                exercise(&mut shell.window, started, &mut step);
            }
            // The sim ticks once the window shows its first frame.
            if let Some(sim) = &sim_thread
                && thread.presented_frames() > 0
            {
                if !sim.going() {
                    ae_render::startup::log("the sim may tick", Instant::now());
                }
                sim.go();
            }
            let now = Instant::now();
            let elapsed = now.duration_since(sample.0).as_secs_f64();
            if elapsed >= 0.5 {
                let frames = thread.presented_frames();
                let render = thread.stats();
                let fps = frames.saturating_sub(sample.1) as f64 / elapsed;
                let sim = match &sim_thread {
                    Some(t) => {
                        let s = t.stats();
                        if s.failed {
                            " | sim failed (see the terminal)".into()
                        } else if s.ready {
                            let view = match &s.online {
                                Some(state) => format!(", {state}"),
                                None => o.observer.map(|ally| format!(", observer {ally}")).unwrap_or_default(),
                            };
                            format!(
                                " | {} units, tick {}, {:.1} ms/tick, {:.1}x({}) speed{view}",
                                s.units,
                                s.tick,
                                s.tick_ms,
                                s.actual_speed,
                                sim_speed.label()
                            )
                        } else {
                            format!(" | {}", s.online.as_deref().unwrap_or("building the world"))
                        }
                    }
                    None => String::new(),
                };
                // The module's last error (it keeps its last good graph).
                let error = module.1.lock().unwrap_or_else(|p| p.into_inner()).clone();
                if let Some(e) = error.as_ref().filter(|e| last_module_error.as_ref() != Some(*e)) {
                    eprintln!("client module: {e}");
                    module_errors += 1;
                }
                last_module_error = error;
                let detail = format!("{sim} | [{}]", module_label(&o));
                let detail = detail + if sim_speed.paused() { " | paused" } else { "" };
                let detail = detail
                    + if render.present_mode == "FIFO" {
                        " | vsync on"
                    } else {
                        " | vsync off"
                    };
                let detail = detail + &format!(" | {}", render.encoding);
                // F8: the GPU total and the three costliest passes, first.
                let gpu = match (&render.profile, render.profiling) {
                    (Some(summary), true) => format!(" | {}", summary.title()),
                    (None, true) => " | GPU profiling (no frame yet)".into(),
                    _ => String::new(),
                };
                let name = o.stage.as_ref().map_or("AssembleEngine", |_| "AssembleEngine effects");
                shell.window.set_title(&format!("{name} | {fps:.0} fps{gpu}{detail}"));
                sample = (now, frames);
            }
            std::thread::sleep(Duration::from_millis(2));
        };
        let stats = thread.stop();
        // No more batches: close the sound before the window.
        if let Some(sound) = sound {
            shell.keep_volumes(sound.out.volumes(), o.volumes);
        }
        drop(ground_thread);
        if channel_window.is_some() {
            print_channel_stats(&channels, false);
        }
        if let Some(e) = &edits {
            let e = e.lock().unwrap_or_else(|p| p.into_inner());
            if e.applied > 0 {
                println!(
                    "terrain edits: {} applied (version {}), last {} bytes staged in {:.2} ms",
                    e.applied, e.version, e.last_bytes, e.last_ms
                );
            }
        }
        if let Some(e) = module.1.lock().unwrap_or_else(|p| p.into_inner()).as_ref() {
            eprintln!("client module, last error: {e}");
        }
        println!("client module: {module_errors} errors");
        if let Some(t) = sim_thread {
            let s = t.stop().context("sim thread")?;
            if s.ready {
                println!(
                    "sim: {} units, tick {}, last second: {:.2} ms/tick, capture + stream {:.3} ms/tick; {} ticks ran late",
                    s.units, s.tick, s.tick_ms, s.capture_ms, s.late
                );
            }
        }
        if o.record_threads > 1 {
            println!(
                "{} of {} frames recorded on {} threads",
                stats.executor.parallel_frames, stats.executor.frames, o.record_threads
            );
        }
        println!(
            "{} frames in {:.1} s on {} ({}), {} swapchain recreates, {} graph bakes, {} acquire timeouts, {}",
            stats.frames,
            started.elapsed().as_secs_f32(),
            stats.device,
            stats.present_mode,
            stats.swapchain_recreates,
            stats.executor.bakes,
            stats.acquire_timeouts,
            validation_text(stats.validation, stats.validation_errors, stats.validation_warnings)
        );
        if let Some(error) = stats.error {
            bail!("render thread: {error}");
        }
        Ok(next)
    }
}
