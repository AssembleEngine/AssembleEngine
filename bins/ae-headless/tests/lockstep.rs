//! Lockstep over QUIC on loopback: `ae-relay` and three `ae-headless
//! --connect` clients playing skirmish (200 units a side), each sending its
//! player's scripted moves, every sender with 30 ms latency, 20 ms jitter
//! and 5% loss.
//! The relay paces the clients in real time (30 ticks a second), so the runs
//! are as short as the checks allow: four checkpoints, and two past a fault.
//! * In sync: the relay compared every checkpoint and the final digests
//!   agree; the game it recorded replays with every checkpoint matching.
//! * No order is lost: the relay took every one the clients sent.
//! * The relay's traffic follows the game and what it hears, not its loop.
//! * A connection with a wrong token is refused, and the lobby goes on.
//! * A client whose network is cut comes back by itself, and one that is
//!   killed comes back when it is started again. With a world that differs
//!   it is sent away alone, and joins again by itself with a new one. The
//!   game ends in sync with every digest of every player compared, and no
//!   order of the first is lost or taken twice.
//! * A spectator who comes late sees that game through to the same end, has
//!   no orders in it, and is told how the players do.
//! * A fault injected in one client of three is caught at the first
//!   checkpoint after it: the relay says in which components that world
//!   differs and sends that client away alone; it joins again with a new
//!   world and the game ends in sync. With a fault in two of the three no
//!   two worlds are alike, nobody can say who is wrong, and the relay
//!   reports a desync and exits 1.

use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Child, Command, Output, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

fn relay_exe() -> PathBuf {
    // The clients run the game as it was built.
    ae_sim::build::game("skirmish").expect("build games/skirmish");
    let headless = PathBuf::from(env!("CARGO_BIN_EXE_ae-headless"));
    let relay = headless.with_file_name(format!("ae-relay{}", std::env::consts::EXE_SUFFIX));
    // Same profile as this test's binaries.
    let release = headless.components().any(|c| c.as_os_str() == "release");
    let mut cargo = Command::new(std::env::var("CARGO").unwrap_or_else(|_| "cargo".into()));
    // Of the whole workspace, with a test target: the dependencies then have the
    // features `cargo test --workspace` gives them, and only the relay is linked.
    cargo.args(["build", "-q", "--workspace", "--bin", "ae-relay", "--test", "packages"]);
    if release {
        cargo.arg("--release");
    }
    assert!(cargo.status().expect("cargo").success(), "building ae-relay");
    relay
}

const NET: [&str; 6] = ["--latency", "30", "--jitter", "20", "--loss", "5"];
const CONTENT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../games/skirmish/content");

/// The map side (2,048 m) and 200 units a side, as `--param-hi`.
fn param_hi() -> String {
    (2048u64 >> 8 | 200 << 8).to_string()
}

fn game(ticks: u64, record: Option<&str>, faults: &[(u32, &str)], trouble: bool) -> (Output, Vec<Output>) {
    let mut relay = Command::new(relay_exe());
    relay
        .args(["--players", "3", "--ticks", &ticks.to_string(), "--bind", "127.0.0.1:0"])
        .args(["--spectators", "1"])
        .args(NET);
    if let Some(path) = record {
        relay.args(["--record", path]);
    }
    let mut relay: Child = relay
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start the relay");
    // It prints one invite for each player and the spectator, then what happens.
    let mut log = BufReader::new(relay.stderr.take().unwrap());
    let mut said = String::new();
    while said.matches("--invite ").count() < 4 {
        assert!(log.read_line(&mut said).unwrap() > 0, "no invites:\n{said}");
    }
    let addr = said.split("relay on ").nth(1).unwrap();
    let addr = addr.split(": ").next().unwrap().to_string();
    let invites: Vec<String> = said
        .lines()
        .filter_map(|l| l.split("--invite ").nth(1))
        .map(str::to_string)
        .collect();
    let said = Arc::new(Mutex::new(said));
    let heard = said.clone();
    let log = std::thread::spawn(move || {
        for line in log.lines() {
            *heard.lock().unwrap() += &(line.unwrap() + "\n");
        }
    });
    let client = |invite: &str, p: u32, more: &[&str]| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_ae-headless"));
        c.args([
            "--game",
            "skirmish",
            "--content",
            CONTENT,
            "--nav",
            "land",
            "--map-cells",
            "256",
            "--units",
            "0",
            "--param-hi",
            &param_hi(),
            "--workers",
            "1",
            "--checkpoint-every",
            "30",
        ]);
        c.args([
            "--connect",
            &addr,
            "--invite",
            invite,
            "--script",
            "orders",
            "--seed",
            &p.to_string(),
        ])
        .args(NET);
        if let Some((_, inject)) = faults.iter().find(|(who, _)| *who == p) {
            c.args(["--inject", inject]);
        }
        c.args(more);
        c.stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("start a client")
    };
    // Player 0's invite with another token.
    let last = if invites[0].ends_with('0') { "1" } else { "0" };
    let forged = client(&format!("{}{last}", &invites[0][..95]), 0, &[])
        .wait_with_output()
        .unwrap();
    assert!(
        !forged.status.success() && text(&forged).contains("no such invite"),
        "{}",
        text(&forged)
    );
    let cut: &[&str] = if trouble { &["--outage", "2,5"] } else { &[] };
    let mut clients: Vec<Child> = (0..3)
        .map(|p| client(&invites[p as usize], p, if p == 0 { cut } else { &[] }))
        .collect();
    if trouble {
        let started = Instant::now();
        while !said.lock().unwrap().contains("players joined; game") {
            assert!(started.elapsed() < Duration::from_secs(60), "{}", said.lock().unwrap());
            std::thread::sleep(Duration::from_millis(20));
        }
        // The spectator comes late, but early enough to be there before the
        // end: the game does not wait for it, and a client takes over 2 s to
        // start on a loaded Windows runner.
        std::thread::sleep(Duration::from_secs(1));
        clients.push(client(&invites[3], 3, &[]));
        std::thread::sleep(Duration::from_secs(2));
        clients[1].kill().unwrap();
        clients[1].wait().unwrap();
        // With a world that goes another way: the relay sends it away, and
        // the client joins again by itself, with a new one.
        // A bit of a radius, which nothing writes after the spawn: a moving
        // unit's position may round its way back to the clean world's.
        clients[1] = client(&invites[1], 1, &["--inject", "40:Body.radius:5"]);
        let started = Instant::now();
        let part = loop {
            let log = said.lock().unwrap().clone();
            if let Some(part) = log.lines().find(|l| l.starts_with("  Body: ")) {
                break part.to_string();
            }
            assert!(started.elapsed() < Duration::from_secs(30), "what differs:\n{log}");
            std::thread::sleep(Duration::from_millis(20));
        };
        assert!(part.contains("player 1 ") && part.contains("; the game "), "{part}");
    }
    let clients: Vec<Output> = clients.into_iter().map(|c| c.wait_with_output().unwrap()).collect();
    let mut relay = relay.wait_with_output().unwrap();
    log.join().unwrap();
    relay.stderr = said.lock().unwrap().clone().into_bytes();
    (relay, clients)
}

/// What the relay and every client printed, for a failed check.
fn all(relay: &Output, clients: &[Output]) -> String {
    let mut s = format!("relay ({}):\n{}", relay.status, text(relay));
    for (p, c) in clients.iter().enumerate() {
        s += &format!("\nclient {p} ({}):\n{}", c.status, text(c));
    }
    s
}

fn text(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).into_owned() + &String::from_utf8_lossy(&o.stderr)
}

/// The number before `what`.
fn count(s: &str, what: &str) -> u64 {
    let before = s.split(what).next().unwrap();
    let n = before.split_whitespace().last().unwrap();
    n.parse().unwrap_or_else(|_| panic!("{what} in: {s}"))
}

#[test]
fn clients_stay_in_sync_and_a_desync_is_caught() {
    let dir = std::env::temp_dir().join(format!("ae-lockstep-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("game.aerep");
    let file = file.to_str().unwrap();

    let (relay, clients) = game(120, Some(file), &[], false);
    let r = text(&relay);
    assert!(
        relay.status.success()
            && r.contains("in sync")
            && r.contains("final digests agree")
            && r.contains("4 of 4 digest rounds compared"),
        "{}",
        all(&relay, &clients)
    );
    for c in &clients {
        assert!(c.status.success() && text(c).contains("120 ticks"), "{}", text(c));
    }
    let orders: u64 = clients.iter().map(|c| count(&text(c), " orders sent")).sum();
    assert!(orders > 0);
    let taken = count(&r, " commands (") + count(&r, " after the end");
    assert_eq!(taken, orders, "{}", all(&relay, &clients));
    // An answer and an acknowledgement for each packet heard, at most, and
    // the bundles; sending on every pass of its loop was over 10 a tick.
    let heard: u64 = clients.iter().map(|c| count(&text(c), " datagrams")).sum();
    assert!(
        count(&r, " datagrams") <= 2 * heard + 3 * 120,
        "the relay sent too much:\n{}",
        all(&relay, &clients)
    );
    let digest = r
        .split("agree (")
        .nth(1)
        .unwrap()
        .split(')')
        .next()
        .unwrap()
        .to_string();
    assert!(
        clients.iter().all(|c| text(c).contains(&digest)),
        "every client ends at {digest}"
    );
    let replay = Command::new(env!("CARGO_BIN_EXE_ae-headless"))
        .args([
            "--game",
            "skirmish",
            "--content",
            CONTENT,
            "--replay",
            file,
            "--verify",
            "--workers",
            "2",
        ])
        .output()
        .unwrap();
    assert!(
        replay.status.success() && text(&replay).contains("4 checkpoints match"),
        "{}",
        text(&replay)
    );

    // Player 1 flips a bit after tick 40: caught at the checkpoint after
    // it. The two others say what is right, so player 1 alone is sent away,
    // joins again with a new world, and the game ends in sync.
    let (relay, clients) = game(150, None, &[(1, "40:Body.radius:5")], false);
    let r = text(&relay);
    let said = all(&relay, &clients);
    assert!(
        relay.status.success()
            && r.contains("player 1 came with a world that differs at tick 60")
            && r.contains("player 1 comes again after its world differed (1 times): by the bundles")
            && !r.contains("DESYNC")
            && r.contains("final digests agree"),
        "{said}"
    );
    let part = r.lines().find(|l| l.starts_with("  Body: ")).expect("what differs");
    assert!(part.contains("player 1 ") && part.contains("; the game "), "{part}");
    assert!(
        clients
            .iter()
            .all(|c| c.status.success() && text(c).contains("150 ticks")),
        "{said}"
    );
    let one = text(&clients[1]);
    assert!(
        one.contains("out of sync: sent away at tick ") && one.contains("this world differs at tick 60 in "),
        "{said}"
    );
    assert!(
        !text(&clients[0]).contains("out of sync") && !text(&clients[2]).contains("out of sync"),
        "{said}"
    );

    // Players 1 and 2 each flip another bit: three worlds, no two alike.
    // Nobody can say who is wrong: a desync, the game's end for everyone.
    let (relay, clients) = game(90, None, &[(1, "40:Body.radius:5"), (2, "40:Body.radius:7")], false);
    let r = text(&relay);
    assert!(
        !relay.status.success() && r.contains("DESYNC at tick 60"),
        "{}",
        all(&relay, &clients)
    );
    let part = r.lines().find(|l| l.starts_with("  Body: ")).expect("what differs");
    assert!(
        ["player 0 ", "; player 1 ", "; player 2 "]
            .iter()
            .all(|who| part.contains(who)),
        "{part}"
    );
    assert!(
        clients.iter().all(|c| text(c).contains("DESYNC at tick 60 in ")),
        "{}",
        all(&relay, &clients)
    );

    // Player 0's network is cut for five seconds; player 1 is killed, and
    // started again.
    let (relay, clients) = game(240, Some(file), &[], true);
    let r = text(&relay);
    let said = all(&relay, &clients);
    assert!(
        relay.status.success()
            && r.contains("8 of 8 digest rounds compared")
            && r.contains("final digests agree")
            && r.contains("player 0 is back at tick ")
            && r.matches("player 1 is back at tick 0 of ").count() == 2,
        "{said}"
    );
    assert!(
        !r.contains("player 0 is back at tick 0 of "),
        "its world was there: {said}"
    );
    assert!(clients.iter().all(|c| c.status.success()), "{said}");
    assert!(
        text(&clients[1]).contains("this world differs at tick 60 in ") && r.contains("player 1 comes again"),
        "{said}"
    );
    // Told of player 2 as it joins; that player 1 has caught up may be the
    // game's last word, which the relay's close can overtake.
    let watched = text(&clients[3]);
    assert!(
        r.contains("spectator 0 joined at tick 0 of ")
            && watched.contains("spectator 0: 240 ticks, 0 orders sent")
            && watched.contains("player 2 is connected: ping "),
        "{said}"
    );
    let end = |c: &Output| text(c).split("digest ").nth(1).unwrap()[..16].to_string();
    assert_eq!(end(&clients[3]), end(&clients[0]), "{said}");
    let replay = ae_replay::Replay::load(std::path::Path::new(file)).unwrap();
    let commands = replay.bundles.values().flat_map(|b| &b.commands);
    let taken = commands.filter(|c| c.player == 0).count() as u64;
    let sent = count(&text(&clients[0]), " orders sent");
    let unused = count(&r, " after the end");
    assert!(taken <= sent && sent <= taken + unused, "{taken} of {sent}: {said}");
    std::fs::remove_dir_all(&dir).ok();
}
