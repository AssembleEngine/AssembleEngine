//! A network game of the window's sim thread, without the window: `ae-relay`
//! and this process's [`SimThread`] (player 1, streaming as it does for the
//! renderer), both on a bad network, and `ae-headless` with a bot as player 0.
//! * Both build the same world: the relay takes the join, and every digest
//!   agrees.
//! * The orders of a whole army arrive, once each.
//! * The window leaves a game without an end, and the relay hears it.

use crate::sim::{Online, SimOptions, SimSpeed, SimThread, UiInput, UiQueue, UiViewFeed};
use ae_services::nav::Map;
use std::io::{BufRead, BufReader, Read};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

const CONTENT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../games/skirmish/content");
const UNITS: u32 = 400;

/// A workspace binary of this test's profile.
fn built(name: &str) -> Command {
    let me = std::env::current_exe().unwrap();
    let dir = me.parent().unwrap().parent().unwrap();
    let mut cargo = Command::new(std::env::var("CARGO").unwrap_or_else(|_| "cargo".into()));
    cargo.args(["build", "-q", "-p", name]);
    if dir.ends_with("release") {
        cargo.arg("--release");
    }
    assert!(cargo.status().expect("cargo").success(), "building {name}");
    Command::new(dir.join(format!("{name}{}", std::env::consts::EXE_SUFFIX)))
}

fn options() -> SimOptions {
    SimOptions {
        map: Map::LandCrossing,
        map_cells: 256,
        units: UNITS,
        workers: 2,
        quake: 0,
        teams: 2,
        observer: Some(0),
        own_bot: false,
        game: "skirmish".into(),
        mounts: vec![CONTENT.into()],
        param: None,
        param2: 0,
        wasm: None,
        loaded_map: None,
        terrain: None,
        starts: Vec::new(),
        models: Vec::new(),
        channels: ae_store::channel::Channels::new(),
    }
}

/// Wait up to a minute for `what`.
fn until(what: &str, mut done: impl FnMut() -> bool) {
    let started = Instant::now();
    while !done() {
        assert!(started.elapsed() < Duration::from_secs(60), "waiting for {what}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// The relay's child, its invites and the rest of what it says.
fn relay(addr: &str, ticks: Option<&str>) -> (Child, Vec<String>, std::thread::JoinHandle<String>) {
    let mut relay = built("ae-relay");
    relay.args(["--players", "2", "--bind", addr, "--latency", "30", "--jitter", "20"]);
    relay.args(["--loss", "5"]);
    if let Some(t) = ticks {
        relay.args(["--ticks", t]);
    }
    let mut relay = relay
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start the relay");
    let mut log = BufReader::new(relay.stderr.take().unwrap());
    let mut said = String::new();
    while said.matches("--invite ").count() < 2 {
        assert!(log.read_line(&mut said).unwrap() > 0, "no invites:\n{said}");
    }
    let invites = said
        .lines()
        .filter_map(|l| l.split("--invite ").nth(1))
        .map(str::to_string)
        .collect();
    let mut out = relay.stdout.take().unwrap();
    let log = std::thread::spawn(move || {
        log.read_to_string(&mut said).unwrap();
        out.read_to_string(&mut said).unwrap();
        said
    });
    (relay, invites, log)
}

fn bot(addr: &str, invite: &str) -> Child {
    built("ae-headless")
        .args(["--game", "skirmish", "--content", CONTENT, "--nav", "land"])
        .args(["--map-cells", "256", "--units", "0", "--workers", "1"])
        .args(["--param-hi", &(2048u32 >> 8 | UNITS << 8).to_string()])
        .args(["--connect", addr, "--invite", invite, "--script", "bot"])
        .stdout(Stdio::null())
        .spawn()
        .expect("start the bot")
}

struct Window {
    thread: SimThread,
    ui: UiQueue,
    view: UiViewFeed,
}

fn window(addr: &str, invite: &str) -> Window {
    let mut o = options();
    let link = o.render_link().expect("the render link");
    let world = ae_store::render::RenderWorld::new(
        Box::new(Arc::new(ae_store::pages::PagePool::reserved(64 << 20))),
        link.components(),
    );
    link.attach(Arc::new(world.expect("a render world")).writer().expect("its writer"));
    let vision = crate::observer_vision(&o);
    let (ui, view) = (UiQueue::default(), UiViewFeed::default());
    let online = Online {
        relay: addr.parse().unwrap(),
        invite: invite.parse().unwrap(),
        packages: Vec::new(),
        emulate: (30, 20, 0.05),
    };
    let thread = SimThread::start(
        o,
        link,
        Arc::default(),
        vision,
        ui.clone(),
        SimSpeed::fixed(),
        Some(view.clone()),
        Some(online),
    );
    Window { thread, ui, view }
}

#[test]
fn the_window_plays_in_step_with_a_headless_client() {
    let _one = crate::ONE_RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
    // Player 1's army: the same entities in every world.
    let army: Arc<[u64]> = {
        let mut sim = crate::sim::Sim::new(&options(), None).unwrap();
        sim.tick().unwrap();
        sim.units_of(1).into()
    };
    assert!(army.len() > UNITS as usize);

    let addr = "127.0.0.1:7661";
    let (mut child, invites, log) = relay(addr, Some("150"));
    let mut other = bot(addr, &invites[0]);
    let w = window(addr, &invites[1]);
    let now = || *w.view.lock().unwrap();
    until("tick 20", || {
        now().is_some_and(|v| v.tick >= 20) || w.thread.stats().failed
    });
    let view = now().expect("the sim runs");
    assert_eq!(view.ally, 1, "the invite says whose view it is");
    let order = |epoch| UiInput::Move {
        x: 1000.0,
        y: 1000.0,
        attack: true,
        append: false,
        epoch,
        ids: army.clone(),
    };
    // One from before the side was known does nothing.
    w.ui.lock()
        .unwrap()
        .extend([order(view.epoch - 1), order(view.epoch), UiInput::NextObserver]);
    let over = || w.thread.stats().online.is_some_and(|s| s.starts_with("game over"));
    until("the end", || over() || w.thread.stats().failed);
    assert_eq!(now().unwrap().ally, 1, "no look at the other side");
    let stats = w.thread.stop().expect("the sim thread");
    assert_eq!(stats.online.as_deref(), Some("game over"));
    let (ok, bot_ok) = (child.wait().unwrap().success(), other.wait().unwrap().success());
    let said = log.join().unwrap();
    assert!(
        ok && bot_ok && said.contains("in sync") && said.contains("5 of 5 digest rounds"),
        "{said}"
    );
    let commands = said.split(" commands (").next().unwrap().split_whitespace().last();
    let commands: usize = commands.unwrap().parse().unwrap();
    assert!(
        commands >= army.len() && commands < 2 * army.len(),
        "{commands}: {said}"
    );

    // No last tick: it goes on until the players leave.
    let addr = "127.0.0.1:7662";
    let (mut child, invites, log) = relay(addr, None);
    let mut other = bot(addr, &invites[0]);
    let w = window(addr, &invites[1]);
    until("tick 35", || {
        w.view.lock().unwrap().is_some_and(|v| v.tick >= 35) || w.thread.stats().failed
    });
    w.thread.stop().expect("the sim thread");
    other.kill().unwrap();
    other.wait().unwrap();
    // The bot cannot say that it goes; the relay need not wait for that.
    child.kill().unwrap();
    child.wait().unwrap();
    let said = log.join().unwrap();
    assert!(said.contains("player 1 left: left the game"), "{said}");
}
