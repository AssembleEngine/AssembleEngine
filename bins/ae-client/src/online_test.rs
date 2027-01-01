//! A network game of the window's sim thread, without the window: `ae-relay`
//! and this process's [`SimThread`] (player 1, streaming as it does for the
//! renderer), both on a bad network, and `ae-headless` with a bot as player 0.
//! * Both build the same world: the relay takes the join, and every digest
//!   agrees.
//! * The orders of a whole army arrive, once each.
//! * In a game without an end the window's connection is cut for a while: it
//!   comes back by itself and catches up. The window closes, the relay hears
//!   it, and another one with the same invite plays the game through to the
//!   present.
//! * A spectator's window comes late, sees all of the map, and gives no
//!   orders.
//! * The players ask for a rematch: a new game, in step from its first tick
//!   to its last, for a spectator too. A game without a relay begins again
//!   at once.
//! * The HUD's list of players says how both do: their round trips and
//!   loads, the window's own outage, and a bot that is gone without a word.
//! * A window whose world differs from the players' is sent away alone: it
//!   says so, begins again with a new world, which the relay lets start
//!   from a player's image, and sees the game through.
//! * A save of `ae-headless` loads into the window's world of the same game,
//!   and not into one with start points of its own.

use crate::sim::{Online, PlayersFeed, SPECTATOR, Sim, SimOptions, SimSpeed, SimThread, UiInput, UiQueue, UiViewFeed};
use ae_render::terrain::view::VisionFeed;
use ae_render::units::RenderLink;
use ae_services::nav::Map;
use ae_ui_sdk::{Connection, Player, Seat};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Once};
use std::time::{Duration, Instant};

const CONTENT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../games/skirmish/content");
/// Units a side: an army worth one order, and a world that catches up fast
/// on a slow machine.
const UNITS: u32 = 400;
const FEW: u32 = 50;

/// A workspace binary of this test's profile, both built once a process.
///
/// `--workspace` and a test target give the dependencies the features that
/// `cargo test --workspace` gives them, so that after it only the binaries
/// are linked. With `-p ae-headless` alone they have others, and a hundred
/// crates, wasmtime and Cranelift among them, compile a second time.
fn built(name: &str) -> Command {
    static BUILT: Once = Once::new();
    let me = std::env::current_exe().unwrap();
    let dir = me.parent().unwrap().parent().unwrap();
    BUILT.call_once(|| {
        // (The program runs the game as it was built.)
        crate::modules::build_skirmish();
        let mut cargo = Command::new(std::env::var("CARGO").unwrap_or_else(|_| "cargo".into()));
        cargo.args([
            "build",
            "-q",
            "--workspace",
            "--bin",
            "ae-relay",
            "--bin",
            "ae-headless",
        ]);
        cargo.args(["--test", "packages"]);
        if dir.ends_with("release") {
            cargo.arg("--release");
        }
        assert!(
            cargo.status().expect("cargo").success(),
            "building ae-relay and ae-headless"
        );
    });
    Command::new(dir.join(format!("{name}{}", std::env::consts::EXE_SUFFIX)))
}

fn options(units: u32) -> SimOptions {
    crate::modules::build_skirmish();
    SimOptions {
        map: Map::LandCrossing,
        map_cells: [256; 2],
        units,
        workers: 2,
        quake: 0,
        teams: 2,
        observer: Some(0),
        own_bot: false,
        game: "skirmish".into(),
        mounts: crate::skirmish_mounts(),
        param: None,
        param2: 0,
        wasm: None,
        loaded_map: None,
        terrain: None,
        starts: Vec::new(),
        models: Vec::new(),
        own_models: None,
        channels: ae_store::channel::Channels::new(),
        load: None,
        saves: Default::default(),
    }
}

/// What the latest relay has said so far, for a test that times out. The
/// tests that start one run one at a time ([`crate::ONE_RUNTIME`]).
static RELAY_SAID: Mutex<String> = Mutex::new(String::new());

/// Wait up to two minutes for `what`. Its panic carries what the relay said.
fn until(what: &str, mut done: impl FnMut() -> bool) {
    let started = Instant::now();
    while !done() {
        if started.elapsed() >= Duration::from_secs(120) {
            let said = RELAY_SAID.lock().unwrap_or_else(|p| p.into_inner()).clone();
            panic!("waiting for {what}; the relay said:\n{said}");
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// The relay's child, its address, its invites and the rest of what it says.
fn relay(ticks: Option<&str>) -> (Child, String, Vec<String>, std::thread::JoinHandle<String>) {
    relay_with(ticks, &[])
}

/// [`relay`] with more options.
fn relay_with(ticks: Option<&str>, more: &[&str]) -> (Child, String, Vec<String>, std::thread::JoinHandle<String>) {
    let (child, addr, invites, log, _) = relay_heard(ticks, more);
    (child, addr, invites, log)
}

/// [`relay_with`], and a flag that is set once the game has begun.
#[allow(clippy::type_complexity)]
fn relay_heard(
    ticks: Option<&str>,
    more: &[&str],
) -> (
    Child,
    String,
    Vec<String>,
    std::thread::JoinHandle<String>,
    Arc<AtomicBool>,
) {
    let mut relay = built("ae-relay");
    relay.args(more);
    relay.args([
        "--players",
        "2",
        "--bind",
        "127.0.0.1:0",
        "--latency",
        "30",
        "--jitter",
        "20",
    ]);
    relay.args(["--loss", "5", "--spectators", "1"]);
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
    while said.matches("--invite ").count() < 3 {
        assert!(log.read_line(&mut said).unwrap() > 0, "no invites:\n{said}");
    }
    let addr = said.split("relay on ").nth(1).unwrap();
    let addr = addr.split(": ").next().unwrap().to_string();
    let invites = said
        .lines()
        .filter_map(|l| l.split("--invite ").nth(1))
        .map(str::to_string)
        .collect();
    let mut out = relay.stdout.take().unwrap();
    *RELAY_SAID.lock().unwrap_or_else(|p| p.into_inner()) = said.clone();
    let begun = Arc::new(AtomicBool::new(false));
    let begins = begun.clone();
    let log = std::thread::spawn(move || {
        let mut line = String::new();
        while log.read_line(&mut line).unwrap() > 0 {
            if line.contains("players joined; game") {
                begins.store(true, Ordering::Relaxed);
            }
            said.push_str(&line);
            RELAY_SAID.lock().unwrap_or_else(|p| p.into_inner()).push_str(&line);
            line.clear();
        }
        out.read_to_string(&mut said).unwrap();
        said
    });
    (relay, addr, invites, log, begun)
}

fn bot(addr: &str, invite: &str, units: u32, more: &[&str]) -> Child {
    built("ae-headless")
        .args(["--game", "skirmish", "--content", CONTENT, "--nav", "land"])
        .args(["--map-cells", "256", "--units", "0", "--workers", "1"])
        .args(["--param-hi", &(2048u32 >> 8 | units << 8).to_string()])
        .args(["--connect", addr, "--invite", invite, "--script", "bot"])
        .args(more)
        .stdout(Stdio::null())
        .spawn()
        .expect("start the bot")
}

#[test]
fn a_save_of_the_headless_program_is_of_the_window_s_world() {
    let _one = crate::ONE_RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
    let file = std::env::temp_dir().join(format!("ae-client-save-{}.aesnap", std::process::id()));
    let saved = built("ae-headless")
        .args(["--game", "skirmish", "--content", CONTENT, "--nav", "land"])
        .args(["--map-cells", "256", "--units", "0", "--workers", "1", "--ticks", "3"])
        .args(["--param-hi", &(2048u32 >> 8 | FEW << 8).to_string(), "--save"])
        .arg(&file)
        .stdout(Stdio::null())
        .status()
        .expect("run ae-headless");
    assert!(saved.success());
    let image = ae_sim::runtime::snapshot::read_file(&file).unwrap();
    std::fs::remove_file(&file).unwrap();

    let mut o = options(FEW);
    o.module().unwrap();
    let mut sim = Sim::new(&o, None).unwrap();
    o.starts = vec![[100.0, 100.0], [900.0, 900.0]];
    sim.set_origin(o.origin().unwrap());
    let error = sim.load(&image).unwrap_err().to_string();
    assert!(error.contains("starts is set here but not in the save"), "{error}");
    o.starts.clear();
    sim.set_origin(o.origin().unwrap());
    assert_eq!(sim.load(&image).unwrap(), 3);
}

struct Window {
    thread: SimThread,
    link: Arc<RenderLink>,
    channels: ae_store::channel::Channels,
    ui: UiQueue,
    view: UiViewFeed,
    players: PlayersFeed,
    vision: Arc<VisionFeed>,
}

impl Window {
    /// What the HUD knows of a player.
    fn player(&self, n: u32) -> Option<Player> {
        let all = self.players.lock().unwrap().clone();
        all.iter().find(|p| p.seat == Seat::Player(n)).cloned()
    }

    fn is(&self, n: u32, connection: Connection) -> bool {
        self.player(n).is_some_and(|p| p.connection == connection)
    }
}

fn window(addr: &str, invite: &str, units: u32, outage: Option<(Duration, Duration)>) -> Window {
    window_with(addr, invite, units, outage, false)
}

/// [`window`], taking a player's image of the world if `trust_images`.
fn window_with(
    addr: &str,
    invite: &str,
    units: u32,
    outage: Option<(Duration, Duration)>,
    trust_images: bool,
) -> Window {
    let players = PlayersFeed::default();
    let online = Online {
        trust_images,
        relay: addr.parse().unwrap(),
        invite: invite.parse().unwrap(),
        packages: Vec::new(),
        emulate: (30, 20, 0.05),
        outage,
        players: players.clone(),
    };
    open(units, players, Some(online))
}

fn open(units: u32, players: PlayersFeed, online: Option<Online>) -> Window {
    let mut o = options(units);
    let link = o.render_link().expect("the render link");
    attach(&link);
    let vision = crate::observer_vision(&o).expect("an observer's");
    let (ui, view) = (UiQueue::default(), UiViewFeed::default());
    let channels = o.channels.clone();
    let speed = match online {
        Some(_) => SimSpeed::fixed(),
        None => SimSpeed::default(),
    };
    let thread = SimThread::start(
        false,
        o,
        link.clone(),
        Arc::default(),
        Some(vision.clone()),
        ui.clone(),
        speed,
        Some(view.clone()),
        online,
    );
    Window {
        thread,
        link,
        channels,
        ui,
        view,
        players,
        vision,
    }
}

/// A render world for the sim to write, as a module load brings one.
fn attach(link: &RenderLink) {
    let world = ae_store::render::RenderWorld::new(
        Box::new(Arc::new(ae_store::pages::PagePool::reserved(64 << 20))),
        link.components(),
    );
    link.attach(Arc::new(world.expect("a render world")).writer().expect("its writer"));
}

/// What Skirmish's client module sends for a fight of `army` to (1000,
/// 1000), made in observer epoch `epoch`: one order, its parts first.
fn attack_move(army: &[u64], epoch: u64) -> Vec<UiInput> {
    let spec = ae_bot::Spec {
        kind: ae_bot::FIGHT,
        x: 1000.0,
        y: 1000.0,
        ..ae_bot::Spec::default()
    };
    let records = ae_bot::order(0, 1, spec, army, &[]);
    let (head, parts) = records.split_first().expect("the order");
    let send = |stream, bytes| UiInput::Send { stream, bytes, epoch };
    vec![
        send(
            ae_abi::name_id("OrderUnits"),
            parts.iter().flat_map(|c| c.bytes.clone()).collect(),
        ),
        send(head.stream, head.bytes.clone()),
    ]
}

#[test]
fn the_window_plays_in_step_with_a_headless_client() {
    let _one = crate::ONE_RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
    // Player 1's army: the same entities in every world.
    let army: Arc<[u64]> = {
        let mut sim = crate::sim::Sim::new(&options(UNITS), None).unwrap();
        sim.tick().unwrap();
        sim.units_of(1).into()
    };
    assert!(army.len() > UNITS as usize);

    let (mut child, addr, invites, log) = relay(Some("150"));
    let mut other = bot(&addr, &invites[0], UNITS, &[]);
    let w = window(&addr, &invites[1], UNITS, None);
    let now = || *w.view.lock().unwrap();
    until("tick 20", || {
        now().is_some_and(|v| v.tick >= 20) || w.thread.stats().failed
    });
    let view = now().expect("the sim runs");
    assert_eq!(view.ally, 1, "the invite says whose view it is");
    // One from before the side was known does nothing: it names the army
    // four times, so that its records would show in the relay's count.
    let stale = attack_move(&army.repeat(4), view.epoch - 1);
    w.ui.lock().unwrap().extend(
        stale
            .into_iter()
            .chain(attack_move(&army, view.epoch))
            .chain([UiInput::NextObserver]),
    );
    until("how both players do", || {
        w.thread.stats().failed
            // The bot's load may round to nothing. The relay's 30 ms on the way to the bot, and the window's too.
            || [(0, 30), (1, 60)].iter().all(|&(n, way)| {
                w.player(n)
                    .is_some_and(|p| p.connection == Connection::Connected && p.ping_ms >= way && (n == 0 || p.cpu > 0.0))
            })
    });
    assert!(w.player(1).unwrap().you && !w.player(0).unwrap().you);
    let over = || w.thread.stats().online.is_some_and(|s| s.starts_with("game over"));
    until("the end", || over() || w.thread.stats().failed);
    assert_eq!(now().unwrap().ally, 1, "no look at the other side");
    let nobody = w.players.clone();
    let stats = w.thread.stop().expect("the sim thread");
    assert_eq!(stats.online.as_deref(), Some("game over"));
    assert!(nobody.lock().unwrap().is_empty(), "nobody is in a game that is over");
    let (ok, bot_ok) = (child.wait().unwrap().success(), other.wait().unwrap().success());
    let said = log.join().unwrap();
    assert!(
        ok && bot_ok && said.contains("in sync") && said.contains("5 of 5 digest rounds"),
        "{said}"
    );
    let commands = said.split(" commands (").next().unwrap().split_whitespace().last();
    let commands: usize = commands.unwrap().parse().unwrap();
    // The window's order (an `Order` with 4 units inline, 8 more in each
    // `OrderUnits`) and the bot's waves (about as many records), not the
    // stale order's 4 times as many.
    let records = 1 + army.len().saturating_sub(4).div_ceil(8);
    assert!(
        commands >= records && commands < 4 * records,
        "{commands} of {records}: {said}"
    );

    // No last tick: it goes on until the players leave.
    let (mut child, addr, invites, log) = relay(None);
    let mut other = bot(&addr, &invites[0], FEW, &[]);
    let tick = |w: &Window| w.view.lock().unwrap().map_or(0, |v| v.tick);
    let state = |w: &Window, what: &str| w.thread.stats().online.is_some_and(|s| s.contains(what));
    let w = window(
        &addr,
        &invites[1],
        FEW,
        Some((Duration::from_secs(2), Duration::from_secs(4))),
    );
    until("the outage", || state(&w, "connection lost") || w.thread.stats().failed);
    let cut = tick(&w);
    until("its own trouble", || {
        w.is(1, Connection::Lost) || w.thread.stats().failed
    });
    // A second of ticks past the catch-up, at the game's own pace.
    until("the way back", || {
        tick(&w) > cut + 120 && state(&w, "round trip") || w.thread.stats().failed
    });
    let left = tick(&w);
    w.thread.stop().expect("the sim thread");
    let w = window(&addr, &invites[1], FEW, None);
    until("the way back from the start", || {
        tick(&w) > left && state(&w, "round trip") || w.thread.stats().failed
    });
    // Two checkpoints on, so that the relay has compared its world.
    until("more of the game", || tick(&w) > left + 90 || w.thread.stats().failed);
    until("both connected", || {
        w.is(0, Connection::Connected) && w.is(1, Connection::Connected) || w.thread.stats().failed
    });
    let left = tick(&w);
    w.thread.stop().expect("the sim thread");
    let w = window(&addr, &invites[2], FEW, None);
    until("the spectator's way to the present", || {
        tick(&w) > left + 60 && state(&w, "spectator 0, round trip") || w.thread.stats().failed
    });
    // The relay hears of it, and tells.
    until("everyone's state", || {
        let all = w.players.lock().unwrap().clone();
        all.iter()
            .any(|p| p.you && p.seat == Seat::Spectator(0) && p.connection == Connection::Connected)
            || w.thread.stats().failed
    });
    let view = w.view.lock().unwrap().expect("the sim runs");
    assert_eq!(view.ally, SPECTATOR);
    let seen = w.vision.latest().expect("what a spectator sees");
    let cells: u32 = seen.los.iter().map(|w| w.count_ones()).sum();
    let grid = w.vision.grid;
    assert_eq!(cells, grid.width * grid.height, "all of the map");
    w.ui.lock().unwrap().extend(attack_move(&army, view.epoch));
    assert!(w.is(0, Connection::Connected) && w.is(1, Connection::Left));
    other.kill().unwrap();
    other.wait().unwrap();
    until("the bot's silence", || {
        w.is(0, Connection::Silent) || w.thread.stats().failed
    });
    until("the bot's loss", || {
        w.is(0, Connection::Lost) || w.thread.stats().failed
    });
    assert!(!w.thread.stats().failed);
    w.thread.stop().expect("the sim thread");
    // The bot cannot say that it goes; the relay need not wait for that.
    child.kill().unwrap();
    child.wait().unwrap();
    let said = log.join().unwrap();
    assert_eq!(said.matches("player 1 is back").count(), 2, "{said}");
    assert_eq!(said.matches("player 1 left the game").count(), 2, "{said}");
    assert!(said.contains("player 1 is back at tick 0 of"), "{said}");
    assert!(said.contains("spectator 0 joined at tick 0 of"), "{said}");
    assert!(said.contains("spectator 0 left the game"), "{said}");
    assert!(!said.contains("out of place"), "{said}");
    assert!(!said.contains("DESYNC") && !said.contains("differs"), "{said}");
}

#[test]
fn a_rematch_is_a_new_game_for_everyone() {
    let _one = crate::ONE_RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
    let tick = |w: &Window| w.view.lock().unwrap().map_or(0, |v| v.tick);
    let failed = |w: &Window| w.thread.stats().failed;
    // What the last match left in a channel.
    let left = |w: &Window| w.channels.get(7).unwrap();
    let leave = |w: &Window| left(w).send([&[1u8, 2, 3][..]]);

    let (mut child, addr, invites, log) = relay(Some("150"));
    // Both ask at once; the spectator has no say.
    let mut others = [0, 2].map(|seat| bot(&addr, &invites[seat], FEW, &["--rematch", "1"]));
    let w = window(&addr, &invites[1], FEW, None);
    until("the other's wish", || {
        w.player(0).is_some_and(|p| p.rematch) && tick(&w) >= 60 || failed(&w)
    });
    assert!(!w.link.take_restart(), "one player alone begins nothing");
    leave(&w);
    w.ui.lock().unwrap().push(UiInput::Rematch);
    until("the rematch", || w.link.take_restart() || failed(&w));
    until("its first ticks", || (1..60).contains(&tick(&w)) || failed(&w));
    assert_eq!(left(&w).outbox_len(), 0, "nothing of the last match");
    assert_eq!(w.view.lock().unwrap().unwrap().ally, 1, "the same side");
    attach(&w.link);
    let over = || w.thread.stats().online.is_some_and(|s| s.starts_with("game over"));
    until("the end", || over() || failed(&w));
    let stats = w.thread.stop().expect("the sim thread");
    assert_eq!(stats.online.as_deref(), Some("game over"));
    let ok = child.wait().unwrap().success();
    let others_ok = others.each_mut().map(|o| o.wait().unwrap().success());
    let said = log.join().unwrap();
    assert!(ok && others_ok == [true; 2], "{others_ok:?} {said}");
    assert_eq!(said.matches("wants a rematch").count(), 3, "{said}");
    assert_eq!(said.matches("the players want a rematch").count(), 1, "{said}");
    assert_eq!(said.matches("2 players joined; game of 150 ticks").count(), 2, "{said}");
    assert!(
        said.contains("relay: 150 ticks") && said.contains("5 of 5 digest rounds"),
        "{said}"
    );
    assert!(!said.contains("DESYNC") && !said.contains("differs"), "{said}");

    let w = open(FEW, PlayersFeed::default(), None);
    until("a game alone", || tick(&w) >= 60 || failed(&w));
    leave(&w);
    w.ui.lock().unwrap().push(UiInput::Rematch);
    until("the rematch", || w.link.take_restart() || failed(&w));
    until("its first ticks", || (1..60).contains(&tick(&w)) || failed(&w));
    assert_eq!(left(&w).outbox_len(), 0, "nothing of the last match");
    w.thread.stop().expect("the sim thread");
}

/// Both players' worlds get the same fault, so the window's (a spectator's,
/// which has no say) is the one that differs: the relay sends it away, and
/// the game goes on. The window says so, builds a new world and joins
/// again.
/// * A world that ran every tick itself comes again from a player's image,
///   and is in step from there to the end.
/// * A world that began from an image comes again by the bundles; here that
///   one differs too, and the relay, which lets no seat in again in this
///   game (`--rejoins 0`), refuses it: the window says that, and its sim
///   thread ends without an error.
#[test]
fn a_window_out_of_sync_joins_again() {
    let _one = crate::ONE_RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
    let tick = |w: &Window| w.view.lock().unwrap().map_or(0, |v| v.tick);
    let failed = |w: &Window| w.thread.stats().failed;
    let says = |w: &Window, what: &str| w.thread.stats().online.is_some_and(|s| s.contains(what));
    let marked = |w: &Window| {
        let me = w.players.lock().unwrap().iter().find(|p| p.you).cloned();
        me.map(|p| p.connection) == Some(Connection::Differs)
    };
    // A bit of a radius, which nothing writes after the spawn: a moving
    // unit's position may round its way back to the clean world's.
    let fault = ["--trust-images", "--inject", "70:Body.radius:5"];

    let (mut child, addr, invites, log) = relay(Some("300"));
    // There from the first tick: its world runs every bundle itself.
    let w = window_with(&addr, &invites[2], FEW, None, true);
    until("the window's seat", || says(&w, "waiting for the others") || failed(&w));
    let mut others = [0, 1].map(|seat| bot(&addr, &invites[seat], FEW, &fault));
    until("being sent away", || says(&w, "out of sync at tick") || failed(&w));
    assert!(marked(&w), "the HUD marks this player");
    until("a new world", || w.link.take_restart() || failed(&w));
    attach(&w.link);
    until("the note of it", || says(&w, "was out of sync at tick") || failed(&w));
    until("the game's present", || tick(&w) >= 240 || failed(&w));
    let over = || w.thread.stats().online.is_some_and(|s| s.starts_with("game over"));
    until("the end", || over() || failed(&w));
    let stats = w.thread.stop().expect("the sim thread");
    assert_eq!(
        stats.online.as_deref(),
        Some("game over"),
        "the note went with the catching up"
    );
    let ok = child.wait().unwrap().success();
    let others_ok = others.each_mut().map(|o| o.wait().unwrap().success());
    let said = log.join().unwrap();
    assert!(ok && others_ok == [true; 2], "{others_ok:?} {said}");
    assert!(
        said.contains("spectator 0 came with a world that differs at tick 90")
            && said.contains("spectator 0 comes again after its world differed (1 times): by a player's image")
            && said.contains("handed the image of tick ")
            && said.matches("came with a world that differs").count() == 1
            && !said.contains("DESYNC"),
        "{said}"
    );

    let (mut child, addr, invites, log, begun) = relay_heard(Some("360"), &["--rejoins", "0"]);
    let fault = ["--trust-images", "--inject", "190:Body.radius:5"];
    let mut others = [0, 1].map(|seat| bot(&addr, &invites[seat], FEW, &fault));
    // Late: its world begins from a player's image, of before the fault.
    until("the game", || begun.load(Ordering::Relaxed));
    let w = window_with(&addr, &invites[2], FEW, None, true);
    until("being sent away", || says(&w, "out of sync at tick") || failed(&w));
    until("the relay's refusal", || says(&w, "out of the game: ") || failed(&w));
    let stats = w.thread.stop().expect("the sim thread ends without an error");
    assert!(
        stats
            .online
            .is_some_and(|s| s.contains("world differed from the game's 1 times")),
        "what the relay said"
    );
    let ok = child.wait().unwrap().success();
    let others_ok = others.each_mut().map(|o| o.wait().unwrap().success());
    let said = log.join().unwrap();
    assert!(ok && others_ok == [true; 2], "{others_ok:?} {said}");
    assert!(
        said.contains("handed the image of tick ") && said.contains("refused a connection: this seat's world differed"),
        "{said}"
    );
}

/// A match that stands still is saved, and another begins where it was; one of
/// another size refuses the save before it begins.
#[test]
fn a_paused_match_is_saved_and_goes_on_in_another() {
    let _one = crate::ONE_RUNTIME.lock().unwrap_or_else(|p| p.into_inner());
    let dir = std::env::temp_dir().join(format!("ae-client-saves-{}", std::process::id()));
    let image = crate::saves::path(Some(&dir), "Mesas 1.5").unwrap();
    let start = |o: SimOptions, speed: SimSpeed| {
        let mut o = o;
        let link = o.render_link().expect("the render link");
        attach(&link);
        let view = UiViewFeed::default();
        let ui = UiQueue::default();
        let feed = Some(view.clone());
        let thread = SimThread::start(false, o, link, Arc::default(), None, ui, speed, feed, None);
        (thread, view)
    };
    let tick = |view: &UiViewFeed| view.lock().unwrap().map_or(0, |v| v.tick);

    let (o, speed) = (options(FEW), SimSpeed::default());
    let jobs = o.saves.clone();
    let (thread, view) = start(o, speed.clone());
    until("the match", || tick(&view) >= 10);
    assert!(speed.hold(true));
    let (done, saved) = std::sync::mpsc::channel();
    let ask = |name: &str, image: &std::path::Path| {
        jobs.lock().unwrap().push(crate::saves::Job {
            name: name.into(),
            image: image.into(),
            game: "skirmish".into(),
            settings: BTreeMap::from([("units".into(), FEW.to_string())]),
            camera: Some([1.0, 2.0, 3.0, 4.0, 5.0]),
            done: done.clone(),
        })
    };
    ask("Mesas 1.5", &image);
    let (name, written) = saved.recv_timeout(Duration::from_secs(60)).expect("an answer");
    written.expect("written");
    assert_eq!(name, "Mesas 1.5");
    let listed = crate::saves::list(Some(&dir));
    assert_eq!((listed.len(), &listed[0].name[..]), (1, "Mesas 1.5"));
    assert!(listed[0].refused.is_none() && listed[0].seconds >= 10.0 / 30.0);
    // One asked for as the match ends is written before it is gone.
    let last = crate::saves::path(Some(&dir), "last").unwrap();
    ask("last", &last);
    let ended = thread.stop().unwrap().tick;
    assert!(saved.try_recv().expect("an answer").1.is_ok() && last.is_file());

    let bytes = Arc::new(ae_sim::runtime::snapshot::read_file(&image).unwrap());
    let at = ae_sim::runtime::snapshot::Header::read(&bytes).unwrap().tick;
    assert!(at >= 10 && at >= ended, "saved at {at}, the match ended at {ended}");
    let error = options(FEW + 1).accepts(&bytes).unwrap_err().to_string();
    assert!(error.contains("game parameters"), "{error}");
    let mut o = options(FEW);
    o.accepts(&bytes).expect("a save of this world");
    o.load = Some(bytes);
    let (thread, view) = start(o, SimSpeed::default());
    until("the match that goes on", || tick(&view) > 0);
    assert!(tick(&view) > at, "it goes on after tick {at}");
    until("ten ticks more", || tick(&view) >= at + 10);
    thread.stop().unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}
