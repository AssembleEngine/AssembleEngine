//! Headless sim: runs a game module and reports digests and timings.
//!
//! ```text
//! ae-headless --game sandbox --units 50000 --ticks 3000 --workers 1,2,4,8,16 [--digest] [--every N] [--fuel] [--param-hi N] [--param2 N]
//! ae-headless --game crossing --nav water [--map-cells 2560] --units 10000 --ticks 1200 --workers 1,8 [--compare]
//! ```
//! The game parameter each system sees is `units | param_hi << 32`, and the
//! second one `--param2` (default 0; Skirmish: the crater scale).
//! `AE_TICK_DUMP=1` adds per-run tick statistics (odd vs even ticks, outliers).
//! `--par-stats` adds, per worker count, each parallel section's statistics
//! (`ae_profile::par`: calls, items, wall time, threads kept busy, by item
//! count) and each thread group's CPU time and time waiting for a CPU, over
//! the ticks (and streams) after the world's build; with `--replay`, over
//! the replayed ticks, with the counts nav samples (`ae_profile::par::gauge`).
//! `--game` is a directory under `games/` (built for wasm32-wasip1-threads)
//! or a `.wasm` path. Every worker count runs the same world from tick 0; the
//! final digests must be equal, or the exit status is 1.
//!
//! `--nav water|land` provides the engine's host systems (`ae_services`:
//! `nav_spawn`, `nav`, `spatial`) on that map, `--map-cells` cells square;
//! the nav service shares the run's sim workers.
//! `--teams N` gives the map's units allyteams and sensors
//! (`NavPlugin::teams`); `--observers K` then streams K allyteams' render
//! worlds after every tick (`Runtime::stream`: the game's stream systems
//! and `host(sensors)`'s coverage) and prints the median stream time (all K
//! together and per observer) and the rows each got on the last tick.
//!
//! `--record FILE` writes a replay of one run (with `--script orders`,
//! synthetic player commands; with `--script bot`, the skirmish game's
//! bots play both allyteams (`ae_bot`); a checkpoint digest every
//! `--checkpoint-every` ticks, default 30); `--replay FILE --verify` plays
//! it back from the file alone and checks every checkpoint (see
//! `replay.rs`). `--bisect --inject TICK:Component.field:ROW` flips a bit
//! of one entity's field in one run and reports where that run first
//! differs from a clean one: tick, digest parts, entities and fields.
//! `AE_DIGEST_COST=1` times the world digest.
//!
//! `--content DIR` mounts a game's content: its catalogue (`DIR/defs/`)
//! spawns the game's `SpawnRequest`s, and its hash goes into replay and
//! lockstep headers. `--package SPEC|PATH` (with `--packages DIR`
//! libraries) mounts packages and their dependencies: a package's
//! `module.wasm` is the game and a map package's `map.json` the map, so
//! `--game` and `--nav` are not needed (see `setup.rs`).
//!
//! `--connect ADDR --invite INVITE` plays in lockstep with `ae-relay`, which
//! prints the invites (see `client.rs`). There `--save FILE` writes the world
//! as the game ended, which `ae-relay --resume FILE` begins another from.
//!
//! `--compare` also runs the same plan through the standalone nav service
//! (`ae_nav::scenario`) at each worker count: its state hash must equal the
//! sim's nav digest, and both tick times are printed.

mod client;
mod replay;
mod setup;

use ae_nav::scenario::Scenario;
use ae_services::nav::{Map, NavPlugin};
use ae_sim::runtime::{Runtime, RuntimeConfig, TickStats};
use ae_store::pages::PagePool;
use ae_store::render::RenderWorld;
use ae_wasm::Metering;
use anyhow::{Context, Result, bail};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

const USAGE: &str = "usage: ae-headless --game NAME|PATH.wasm|--package SPEC|PATH... [--packages DIR] [--content DIR] [--units N] [--ticks N] [--workers 1,2,4,8] [--digest] [--every N] [--fuel] [--range-rows N] [--param-hi N] [--param2 N] [--nav water|land] [--map-cells N] [--compare] [--overlap on|off] [--teams N] [--observers K] [--par-stats] [--save FILE] [--load FILE]
       ae-headless --game NAME --nav water ... --record FILE.aerep [--script orders|bot] [--checkpoint-every N] [--snapshot-every TICKS]
       ae-headless --game NAME --replay FILE.aerep [--verify] [--workers N] [--seek TICK]
       ae-headless --game NAME --replay FILE.aerep --bisect --inject TICK:Component.field:ROW
       ae-headless --game NAME --nav water ... --connect RELAY_ADDR --invite INVITE [--trust-images] [--save FILE] [--script orders|bot] [--latency MS] [--jitter MS] [--loss PCT] [--outage AFTER,SECONDS] [--rematch TICK]";

/// Who sends player commands (`--script`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Script {
    None,
    /// Synthetic skirmish moves ([`replay::orders`]).
    Orders,
    /// The skirmish bots ([`ae_bot::SkirmishBot`]).
    Bot,
}

impl Opts {
    /// The game parameters: `units | param_hi << 32` and `--param2`.
    fn params(&self) -> [u64; 2] {
        [self.units | (self.param_hi as u64) << 32, self.param2]
    }
}

struct Opts {
    game: String,
    units: u64,
    ticks: u64,
    workers: Vec<usize>,
    digest: bool,
    every: u64,
    fuel: bool,
    /// Per-site parallel-section statistics and per-thread CPU use, per
    /// worker count (`ae_profile::par`).
    par_stats: bool,
    teams: u32,
    observers: u32,
    range_rows: usize,
    /// Game-specific bits 32..64 of the game parameter (sandbox: wear percent).
    param_hi: u32,
    /// The second game parameter, the game's own.
    param2: u64,
    nav: Option<Map>,
    map_cells: i32,
    compare: bool,
    /// Run host systems beside the layer's module systems.
    overlap: bool,
    save: Option<String>,
    load: Option<String>,
    seek: Option<u64>,
    /// `--trust-images`: take a world image from the relay, and give this
    /// player's to those who join.
    trust_images: bool,
    /// `--join-replay-hz N`: hold a join's replay to N ticks a second (tests).
    join_replay_hz: Option<f64>,
    snapshot_every: u64,
    record: Option<String>,
    replay: Option<String>,
    verify: bool,
    /// `--script orders|bot`: player commands while recording or playing.
    script: Script,
    checkpoint_every: u64,
    bisect: bool,
    inject: Option<replay::Inject>,
    connect: Option<String>,
    /// A content directory: its catalogue spawns defs (`SpawnRequest`).
    /// `--content DIR` (repeatable): directories mounted over the packages.
    content: Vec<String>,
    /// `--package SPEC|PATH` (repeatable) and `--packages DIR` (libraries).
    packages: Vec<String>,
    package_dirs: Vec<String>,
    invite: Option<String>,
    latency: u64,
    jitter: u64,
    loss: f64,
    /// `--outage`: the network is cut this long after the first tick, for this
    /// long.
    outage: Option<(Duration, Duration)>,
    /// `--rematch`: ask for another game at this tick of each.
    rematch: Option<u64>,
    seed: u64,
}

fn parse() -> Result<Opts> {
    let mut o = Opts {
        game: String::new(),
        units: 10_000,
        ticks: 300,
        workers: vec![1],
        digest: false,
        every: 0,
        fuel: false,
        par_stats: false,
        range_rows: 1024,
        param_hi: 0,
        param2: 0,
        nav: None,
        map_cells: 2560,
        compare: false,
        overlap: true,
        teams: 0,
        observers: 0,
        save: None,
        load: None,
        seek: None,
        trust_images: false,
        join_replay_hz: None,
        snapshot_every: 1800,
        record: None,
        replay: None,
        verify: false,
        script: Script::None,
        checkpoint_every: ae_net::client::CHECKPOINT_EVERY,
        bisect: false,
        inject: None,
        connect: None,
        content: Vec::new(),
        packages: Vec::new(),
        package_dirs: Vec::new(),
        invite: None,
        latency: 0,
        jitter: 0,
        loss: 0.0,
        outage: None,
        rematch: None,
        seed: 1,
    };
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || args.next().with_context(|| format!("{a} needs a value"));
        match a.as_str() {
            "--game" => o.game = value()?,
            "--units" => o.units = value()?.parse()?,
            "--ticks" => o.ticks = value()?.parse()?,
            "--workers" => {
                o.workers = value()?
                    .split(',')
                    .map(|w| w.trim().parse())
                    .collect::<Result<_, _>>()?
            }
            "--every" => o.every = value()?.parse()?,
            "--range-rows" => o.range_rows = value()?.parse()?,
            "--param-hi" => o.param_hi = value()?.parse()?,
            "--param2" => o.param2 = value()?.parse()?,
            "--nav" => {
                o.nav = Some(match value()?.as_str() {
                    "water" => Map::WaterCrossing,
                    "land" => Map::LandCrossing,
                    "coast" => Map::Coast,
                    m => bail!("unknown map {m} (water, land or coast)"),
                })
            }
            "--map-cells" => o.map_cells = value()?.parse()?,
            "--compare" => o.compare = true,
            "--teams" => o.teams = value()?.parse()?,
            "--observers" => o.observers = value()?.parse()?,
            "--overlap" => {
                o.overlap = match value()?.as_str() {
                    "on" => true,
                    "off" => false,
                    v => bail!("--overlap on|off, not {v}"),
                }
            }
            "--save" => o.save = Some(value()?),
            "--load" => o.load = Some(value()?),
            "--seek" => o.seek = Some(value()?.parse()?),
            "--snapshot-every" => o.snapshot_every = value()?.parse()?,
            "--record" => o.record = Some(value()?),
            "--replay" => o.replay = Some(value()?),
            "--verify" => o.verify = true,
            "--bisect" => o.bisect = true,
            "--trust-images" => o.trust_images = true,
            "--join-replay-hz" => o.join_replay_hz = Some(value()?.parse()?),
            "--connect" => o.connect = Some(value()?),
            "--content" => o.content.push(value()?),
            "--package" => o.packages.push(value()?),
            "--packages" => o.package_dirs.push(value()?),
            "--invite" => o.invite = Some(value()?),
            "--latency" => o.latency = value()?.parse()?,
            "--jitter" => o.jitter = value()?.parse()?,
            "--loss" => o.loss = value()?.parse::<f64>()? / 100.0,
            "--outage" => {
                let v = value()?;
                let (after, length) = v.split_once(',').context("--outage AFTER,SECONDS")?;
                let seconds = |s: &str| -> Result<Duration> { Ok(Duration::try_from_secs_f64(s.parse()?)?) };
                o.outage = Some((seconds(after)?, seconds(length)?));
            }
            "--rematch" => o.rematch = Some(value()?.parse()?),
            "--seed" => o.seed = value()?.parse()?,
            "--inject" => o.inject = Some(replay::Inject::parse(&value()?)?),
            "--checkpoint-every" => o.checkpoint_every = value()?.parse()?,
            "--script" => match value()?.as_str() {
                "orders" => o.script = Script::Orders,
                "bot" => o.script = Script::Bot,
                s => bail!("unknown script {s} (orders, bot)"),
            },
            "--digest" => o.digest = true,
            "--fuel" => o.fuel = true,
            "--par-stats" => o.par_stats = true,
            _ => bail!("unknown argument {a}\n{USAGE}"),
        }
    }
    if (o.game.is_empty() && o.packages.is_empty() && o.replay.is_none())
        || ((o.save.is_some() || o.load.is_some())
            && (o.workers.len() != 1 || o.record.is_some() || o.replay.is_some() || o.fuel))
        || (o.load.is_some() && o.connect.is_some())
        || (o.seek.is_some() && (o.replay.is_none() || o.bisect))
        || o.workers.is_empty()
        || o.workers.contains(&0)
        || (o.compare && o.nav.is_none())
        || o.observers > o.teams
        || (o.teams > 0 && o.nav.is_none() && o.packages.is_empty() && o.content.is_empty())
    {
        bail!("{USAGE}");
    }
    Ok(o)
}

struct RunResult {
    workers: usize,
    digest: u128,
    wall_ms: f64,
    tick_ms: Vec<f64>,
    totals: TickStats,
}

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::from(2)
        }
    }
}

fn run() -> Result<bool> {
    let o = parse()?;
    ae_threads::configure(o.workers.iter().copied().max().unwrap_or(1));
    if let Some(relay) = &o.connect {
        let invite = o
            .invite
            .as_deref()
            .context("--connect needs --invite (the relay prints one for each player)")?;
        return client::run(&o, relay, invite);
    }
    if let Some(path) = &o.record {
        return replay::record(&o, path);
    }
    if let Some(path) = &o.replay {
        if o.bisect {
            let inject = o
                .inject
                .as_ref()
                .context("--bisect compares a run with --inject TICK:Component.field:ROW against a clean one")?;
            return replay::bisect(&o, path, inject);
        }
        return replay::replay(&o, path, o.verify);
    }
    ae_profile::start();
    let setup = setup::Setup::new(&o, None)?;
    let wasm = &setup.wasm;
    let saved = o.load.as_ref().map(ae_sim::runtime::snapshot::read_file).transpose()?;
    let mut max = *o.workers.iter().max().unwrap();
    if let Some(bytes) = &saved {
        let h = ae_sim::runtime::snapshot::Header::read(bytes)?;
        anyhow::ensure!(h.cfg.max_workers <= 64, "unsupported instance count");
        max = max.max(h.cfg.max_workers);
    }
    let cfg = RuntimeConfig {
        max_workers: max,
        range_rows: o.range_rows,
        metering: if o.fuel { Metering::Fuel } else { Metering::None },
        overlap_hosts: o.overlap,
        ..RuntimeConfig::default()
    };
    if let Some(c) = &setup.content {
        let packages = if c.packages.is_empty() {
            String::new()
        } else {
            format!(" (packages {})", c.packages.join(", "))
        };
        println!(
            "content{packages}: {} defs, hash {:032x}",
            c.catalog.as_ref().map_or(0, |c| c.defs.len()),
            c.hash
        );
    }
    if let Some(n) = setup.nav.as_ref().filter(|n| n.map == Map::Loaded) {
        println!("map from a package: {} cells a side", n.map_cells);
    }
    let mut rt = Runtime::with_hosts(wasm, cfg, setup.plugins())?;
    println!(
        "game {}: {} components, {} systems in {} layers: {}",
        o.game,
        rt.schema.components.len(),
        rt.system_count(),
        rt.schedule.layers.len(),
        rt.schedule
            .layers
            .iter()
            .map(|l| l.iter().map(|&i| rt.system_name(i)).collect::<Vec<_>>().join(" "))
            .collect::<Vec<_>>()
            .join(" | ")
    );
    let mut results: Vec<RunResult> = Vec::new();
    let mut same = true;
    for &w in &o.workers {
        let built = Instant::now();
        let mut world = rt.world_with(o.params(), w)?;
        if let Some(bytes) = &saved {
            rt.restore(&mut world, bytes)?;
        }
        if setup.nav.is_some() {
            println!(
                "  {w}w: world with nav service built in {:.2} s",
                built.elapsed().as_secs_f64()
            );
        }
        let mut totals = TickStats::default();
        let mut tick_ms = Vec::with_capacity(o.ticks as usize);
        let mut host_ms = Vec::with_capacity(o.ticks as usize);
        let nav_index = (0..rt.system_count()).find(|&i| rt.is_host_system(i) && rt.system_name(i) == "nav");
        // One render world per observer, as each player's client has.
        let mut writers = (0..o.observers)
            .map(|_| -> Result<_> {
                let world = Arc::new(RenderWorld::new(
                    Box::new(Arc::new(PagePool::reserved(256 << 20))),
                    &rt.render_components(),
                )?);
                Ok(world.writer().expect("a new world's writer"))
            })
            .collect::<Result<Vec<_>>>()?;
        let (mut stream_ms, mut rows) = (Vec::new(), vec![0usize; writers.len()]);
        let mut view_ms = 0.0;
        // After the world's build: only the ticks (and streams) count.
        ae_profile::par::reset();
        ae_profile::par::enable(o.par_stats);
        let threads_before = if o.par_stats {
            ae_profile::par::threads()
        } else {
            Vec::new()
        };
        let started = Instant::now();
        for t in 0..o.ticks {
            let t0 = Instant::now();
            let s = rt.tick(&mut world, w)?;
            tick_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            if !writers.is_empty() {
                let v0 = Instant::now();
                for (a, writer) in writers.iter_mut().enumerate() {
                    let mut frame = writer.begin();
                    rt.stream(&mut world, a as u32, w, &mut frame)?;
                    rows[a] = frame.rows();
                    frame.publish(world.tick);
                }
                let ms = v0.elapsed().as_secs_f64() * 1e3;
                stream_ms.push(ms);
                view_ms += ms;
            }
            if let Some(i) = nav_index {
                host_ms.push(s.host_system_ns[i] as f64 / 1e6);
            }
            accumulate(&mut totals, &s);
            if o.every > 0 && (t + 1) % o.every == 0 {
                println!("  {w}w tick {:>6}: digest {:016x}", t + 1, rt.digest(&world)?.short());
            }
        }
        let wall_ms = started.elapsed().as_secs_f64() * 1e3 - view_ms;
        let par_report = o.par_stats.then(|| {
            let wall_ns = started.elapsed().as_nanos() as u64;
            ae_profile::par::enable(false);
            let groups = ae_profile::par::thread_groups(&threads_before, &ae_profile::par::threads());
            (ae_profile::par::report(), groups, wall_ns, ae_profile::par::gauges())
        });
        if std::env::var_os("AE_DIGEST_COST").is_some() {
            let t = Instant::now();
            for _ in 0..10 {
                std::hint::black_box(rt.digest(&world)?);
            }
            println!("  digest: {:.3} ms", t.elapsed().as_secs_f64() * 1e3 / 10.0);
        }
        if !writers.is_empty() {
            // Steady state: the second half of the run.
            let mut steady = stream_ms.split_off(stream_ms.len() / 2);
            steady.sort_by(f64::total_cmp);
            let median = steady.get(steady.len() / 2).copied().unwrap_or(0.0);
            let n = writers.len();
            println!(
                "  {w}w streams ({} teams, {n} observers, last tick rows {rows:?}): median {median:.3} ms ({:.3} ms per observer, coverage included)",
                o.teams,
                median / n as f64
            );
        }
        if let Some(path) = &o.save {
            ae_sim::runtime::snapshot::write_file(path, &rt.snapshot(&world)?)?;
        }
        let digest = rt.digest(&world)?;
        let units = rt
            .count(&world, "Position")
            .or_else(|_| rt.count(&world, "Body"))
            .unwrap_or(0);
        let ticks = o.ticks.max(1) as f64;
        let mut sorted = tick_ms.clone();
        sorted.sort_by(f64::total_cmp);
        let pct = |p: f64| {
            sorted
                .get(((sorted.len().saturating_sub(1)) as f64 * p).round() as usize)
                .copied()
                .unwrap_or(0.0)
        };
        println!(
            "{w:>2} worker(s): digest {:032x}  {units} units  tick median {:.3} ms p99 {:.3} max {:.3}  systems {:.3} host {:.3} apply {:.3} prepare {:.3} ms/tick  commands {} events {}",
            digest.total,
            pct(0.5),
            pct(0.99),
            pct(1.0),
            totals.systems_ns as f64 / ticks / 1e6,
            totals.host_ns as f64 / ticks / 1e6,
            totals.apply_ns as f64 / ticks / 1e6,
            totals.prepare_ns as f64 / ticks / 1e6,
            totals.commands,
            totals.events,
        );
        if o.digest {
            for (name, hash, rows) in &digest.parts {
                println!("    {name:<12} {rows:>8} rows  {:032x}", hash);
            }
        }
        for i in (0..rt.system_count()).filter(|&i| rt.is_host_system(i)) {
            println!(
                "    host {:<10} {:>8.3} ms/tick",
                rt.system_name(i),
                totals.host_system_ns[i] as f64 / ticks / 1e6
            );
        }
        if let Some((sites, groups, wall_ns, gauges)) = &par_report {
            println!(
                "    parallel sections over {} ticks (par: threads busy on average; thr: threads that ran pieces; peak: pieces running at once, every pool):",
                o.ticks
            );
            print!("{}", ae_profile::par::format_report(sites));
            println!(
                "    threads over {:.1} ms (wait: runnable, no CPU free):",
                *wall_ns as f64 / 1e6
            );
            print!("{}", ae_profile::par::format_thread_groups(groups, *wall_ns));
            if !gauges.is_empty() {
                println!("    counts, one sample a tick (or a call):");
                print!("{}", ae_profile::par::format_gauges(gauges));
            }
        }
        if o.fuel {
            for i in 0..rt.system_count() {
                println!("    fuel {:<12} {:>14}", rt.system_name(i), totals.fuel[i]);
            }
        }
        if std::env::var_os("AE_TICK_DUMP").is_some() {
            let even: Vec<f64> = tick_ms.iter().skip(1).step_by(2).copied().collect();
            let odd: Vec<f64> = tick_ms.iter().skip(2).step_by(2).copied().collect();
            let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
            let over: usize = tick_ms.iter().skip(1).filter(|&&t| t > 2.0 * pct(0.5)).count();
            println!(
                "    ticks 1,3,5..: mean {:.3}  ticks 2,4,..: mean {:.3}  p90 {:.3}  ticks over 2x median: {over}  sum of those {:.1} ms",
                mean(&even),
                mean(&odd),
                pct(0.9),
                tick_ms.iter().skip(1).filter(|&&t| t > 2.0 * pct(0.5)).sum::<f64>()
            );
        }
        if o.compare {
            let nav = rt.host_digest(&world, "nav").map(|h| h as u64);
            drop(world);
            let (same_nav, standalone) = compare(&o, w, nav, &rt.schema)?;
            same &= same_nav;
            let med = |v: &[f64]| {
                let mut s = v[1.min(v.len())..].to_vec();
                s.sort_by(f64::total_cmp);
                s.get(s.len() / 2).copied().unwrap_or(0.0)
            };
            println!(
                "    vs standalone nav service: tick median {:.3} ms in the sim (of which the nav system {:.3}), {:.3} ms standalone; nav state {}",
                med(&tick_ms),
                med(&host_ms),
                med(&standalone),
                if same_nav { "equal" } else { "DIFFERS" }
            );
        }
        results.push(RunResult {
            workers: w,
            digest: digest.total,
            wall_ms,
            tick_ms,
            totals,
        });
    }
    let base = &results[0];
    for r in &results[1..] {
        if r.digest != base.digest {
            same = false;
            println!(
                "DIGEST MISMATCH: {} worker(s) {:032x} vs {} worker(s) {:032x}",
                r.workers, r.digest, base.workers, base.digest
            );
        }
    }
    if results.len() > 1 {
        let one = results.iter().find(|r| r.workers == 1).unwrap_or(base);
        for r in &results {
            let sys = one.totals.systems_ns as f64 / r.totals.systems_ns.max(1) as f64;
            let med = |v: &[f64]| {
                let mut s = v.to_vec();
                s.sort_by(f64::total_cmp);
                s[s.len() / 2]
            };
            let steady = |v: &[f64]| v[1.min(v.len() - 1)..].iter().sum::<f64>() / (v.len().max(2) - 1) as f64;
            println!(
                "  {:>2}w: speedup vs 1w: whole run {:.2}x, mean tick after setup {:.2}x ({:.3} ms), median tick {:.2}x, system phase {:.2}x; setup tick {:.1} ms",
                r.workers,
                one.wall_ms / r.wall_ms,
                steady(&one.tick_ms) / steady(&r.tick_ms),
                steady(&r.tick_ms),
                med(&one.tick_ms) / med(&r.tick_ms),
                sys,
                r.tick_ms[0]
            );
        }
        println!(
            "{}",
            if same {
                "digests equal at every worker count"
            } else {
                "DIGESTS DIFFER"
            }
        );
    }
    Ok(same)
}

/// The same plan through the standalone nav service at `w` threads: whether
/// its final state hash equals the sim's nav digest, and its tick times (ms).
fn compare(o: &Opts, w: usize, sim_nav: Option<u64>, schema: &ae_sim::schema::Schema) -> Result<(bool, Vec<f64>)> {
    let plugin = NavPlugin::new(o.nav.unwrap(), o.map_cells);
    let (nav, plan) = plugin.plan(o.units as u32, w, plugin.profiles(schema)?);
    let mut s = Scenario::from_plan(nav, &plan);
    let mut ms = Vec::with_capacity(o.ticks as usize);
    // The sim's first tick is the scenario's first step only when orders
    // are given at tick 0.
    if o.param_hi != 0 {
        bail!("--compare runs the map's plan as is: orders at tick 0, nothing else (--param-hi 0)");
    }
    let mut last = Instant::now();
    s.run(o.ticks, |_, _, _| {
        let now = Instant::now();
        ms.push((now - last).as_secs_f64() * 1e3);
        last = now;
    });
    let hash = s.nav.state_hash();
    if sim_nav != Some(hash) {
        println!("NAV MISMATCH: standalone {hash:016x}, sim {sim_nav:x?}");
    }
    Ok((sim_nav == Some(hash), ms))
}

fn accumulate(t: &mut TickStats, s: &TickStats) {
    t.systems_ns += s.systems_ns;
    t.host_ns += s.host_ns;
    t.apply_ns += s.apply_ns;
    t.prepare_ns += s.prepare_ns;
    t.calls += s.calls;
    t.commands += s.commands;
    t.events += s.events;
    if t.fuel.len() < s.fuel.len() {
        t.fuel.resize(s.fuel.len(), 0);
    }
    for (a, b) in t.fuel.iter_mut().zip(&s.fuel) {
        *a += b;
    }
    if t.host_system_ns.len() < s.host_system_ns.len() {
        t.host_system_ns.resize(s.host_system_ns.len(), 0);
    }
    for (a, b) in t.host_system_ns.iter_mut().zip(&s.host_system_ns) {
        *a += b;
    }
}
