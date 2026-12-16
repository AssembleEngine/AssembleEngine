//! Lockstep over loopback UDP: `ae-relay` and three `ae-headless
//! --connect` clients playing skirmish (200 foxes a side), each sending its
//! player's scripted moves, every sender with 30 ms latency, 20 ms jitter
//! and 5% loss.
//! The relay paces the clients in real time (30 ticks a second), so the runs
//! are as short as the checks allow: four checkpoints, and two past a fault.
//! * In sync: the relay compared every checkpoint and the final digests
//!   agree; the game it recorded replays with every checkpoint matching.
//! * The relay sends at most one datagram a bundle and one a packet it hears.
//! * A fault injected in one client is caught: the relay reports a desync
//!   at the first checkpoint after it, and exits 1.

use std::path::PathBuf;
use std::process::{Child, Command, Output, Stdio};

fn relay_exe() -> PathBuf {
    let headless = PathBuf::from(env!("CARGO_BIN_EXE_ae-headless"));
    let relay = headless.with_file_name(format!("ae-relay{}", std::env::consts::EXE_SUFFIX));
    // Same profile as this test's binaries.
    let release = headless.components().any(|c| c.as_os_str() == "release");
    let mut cargo = Command::new(std::env::var("CARGO").unwrap_or_else(|_| "cargo".into()));
    cargo.args(["build", "-q", "-p", "ae-relay"]);
    if release {
        cargo.arg("--release");
    }
    assert!(cargo.status().expect("cargo").success(), "building ae-relay");
    relay
}

const NET: [&str; 6] = ["--latency", "30", "--jitter", "20", "--loss", "5"];
const CONTENT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../games/skirmish/content");

/// The map side (2,048 m) and 200 foxes a side, as `--param-hi`.
fn param_hi() -> String {
    (2048u64 >> 8 | 200 << 8).to_string()
}

fn game(port: u16, ticks: u64, record: Option<&str>, fault: Option<(u32, &str)>) -> (Output, Vec<Output>) {
    let addr = format!("127.0.0.1:{port}");
    let mut relay = Command::new(relay_exe());
    relay
        .args(["--players", "3", "--ticks", &ticks.to_string(), "--bind", &addr])
        .args(NET);
    if let Some(path) = record {
        relay.args(["--record", path]);
    }
    let relay: Child = relay
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start the relay");
    let clients: Vec<Child> = (0..3u32)
        .map(|p| {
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
                "--player",
                &p.to_string(),
                "--script",
                "orders",
                "--seed",
                &p.to_string(),
            ])
            .args(NET);
            if let Some((who, inject)) = fault
                && who == p
            {
                c.args(["--inject", inject]);
            }
            c.stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("start a client")
        })
        .collect();
    let clients: Vec<Output> = clients.into_iter().map(|c| c.wait_with_output().unwrap()).collect();
    (relay.wait_with_output().unwrap(), clients)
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

#[test]
fn clients_stay_in_sync_and_a_desync_is_caught() {
    let dir = std::env::temp_dir().join(format!("ae-lockstep-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("game.aerep");
    let file = file.to_str().unwrap();

    let (relay, clients) = game(7651, 120, Some(file), None);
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
    // One datagram a closed bundle and one a packet heard, for each player,
    // and the 20 rounds that say the game ended.
    let sent = |s: &str| -> u64 {
        let n = s.split("sent ").last().unwrap().split(' ').next().unwrap();
        n.parse().unwrap_or_else(|_| panic!("datagrams sent in: {s}"))
    };
    let heard: u64 = clients.iter().map(|c| sent(&text(c))).sum();
    assert!(
        sent(&r) <= heard + 3 * (120 + 20),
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

    // Player 1 flips a bit after tick 40: caught at the checkpoint after it.
    let (relay, clients) = game(7652, 90, None, Some((1, "40:Position.x:5")));
    let r = text(&relay);
    assert!(
        !relay.status.success() && r.contains("DESYNC at tick 60"),
        "{}",
        all(&relay, &clients)
    );
    std::fs::remove_dir_all(&dir).ok();
}
