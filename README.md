# AssembleEngine

A game engine for worlds with thousands of units, written in Rust. Real-time strategy is its focus, not
its limit: the rules, the HUD and the renderer all belong to the game.

![A battle of 10,000 units a side in Skirmish, the demo game](docs/readme/battle.jpg)

- **Large battles.** The demo game, Skirmish, starts 10,000 units a side. Each one is simulated,
  animated by its own script, and finds its way around the others.
- **Deterministic.** The world has the same checksum on 1 or 16 threads, in debug and release builds,
  on x86-64 and ARM. Multiplayer, replays and saves all rest on that.
- **The game is WebAssembly.** Rules, HUD and the whole scene renderer are the game's own modules. The
  engine runs the rules on many cores from what each system declares it reads and writes, so a game has
  no threading code.
- **Snapshots of the world.** A game can be saved, resumed on several machines, and joined midway from
  another player's snapshot.

**The engine is at an early stage.** What is described here runs and is tested, but there is no map
editor and no stable SDK, there are no published releases, and interfaces change from week to week.

[Run it](#run-it) · [What it does](#what-it-does) · [Architecture](#architecture) ·
[Snapshots](#snapshots) · [Examples](#examples) · [Benchmarks](#benchmarks) ·
[Documentation](#documentation)

## Run it

You need:

- a GPU with a Vulkan 1.3 driver;
- [rustup](https://rustup.rs), which installs the pinned Rust version and the WASM target by itself;
- CMake 3.16 or newer, a C++17 compiler, `glslc` (shaderc) and SDL3. On Linux, Fontconfig's headers too.

```sh
git clone --recursive https://github.com/AssembleEngine/AssembleEngine.git
cd AssembleEngine

# You against a bot, 500 units a side
cargo run --release --bin ae-client -- --units 500

# Watch two bots fight, 1,000 a side
cargo run --release --bin ae-client -- --battle --units 1000
```

Cargo builds the game (its simulation, HUD and renderer, and menu, as WASM modules) along with the
client, and again after an edit of it. The first start compiles the graphics pipelines, which took about
10 s on an RTX 3060 Ti; later starts read them from a cache. Without `--units` a match has 10,000 units
a side.

| Input | What it does |
|---|---|
| Left click, left drag | Select units; Shift adds to the selection |
| Right click | Move, attack the enemy or guard the friend under the pointer |
| Right drag | Draw a line for the selection to stand along |
| `A` `F` `M` `P` `G`, then left click | Attack, fight, move, patrol, guard |
| `S`, `H` | Stop, hold position |
| Shift with an order, Space with an order | Queue it last, put it first |
| Arrows or screen edge, wheel, middle drag | Pan, zoom, turn the camera |
| Pause, `+`, `-`, Esc | Pause, change the speed, open the menu |

[docs/command-line.md](docs/command-line.md) has every control and command, and
[docs/building.md](docs/building.md) the requirements in full.

### Play over a network

Pack the game and the map, so that every player has the same files, and start the relay:

```sh
cargo build --release --bin ae-tool --bin ae-relay --bin ae-client
export PATH="$PWD/target/release:$PATH"

ae-tool pack games/skirmish/content skirmish.aegame --module skirmish --client-module skirmish --menu-module skirmish_menu
ae-tool pack games/skirmish/maps/mesas mesas.aemap          # or maps/straits, the one with navies
ae-relay --players 2 --spectators 1 --bind 0.0.0.0:7600     # prints an invite for each seat
```

Each player then joins with their own invite:

```sh
ae-client --package skirmish.aegame --package mesas.aemap --units 500 \
  --connect RELAY:7600 --invite INVITE
```

The connection is encrypted, and an invite holds its player's secret. All players need the same options
and an engine built from the same commit. A player who is cut off or restarts comes back with the same
invite, and spectators can join at any time. More in [docs/multiplayer.md](docs/multiplayer.md).

## What it does

| | |
|---|---|
| ![Mechs running and firing](docs/readme/mechs.jpg) | ![Units fighting over a causeway](docs/readme/causeway.jpg) |
| **Units with scripts.** Each unit runs a Rust `async fn` for its walk, aim, recoil, wounds and death. | **Many ways to move.** Units on foot take the causeway; amphibious ones cross the river. |
| ![Fog of war and unit icons, with the HUD](docs/readme/fog-of-war.jpg) | ![A pond under clouds](docs/readme/pond.jpg) |
| **Fog of war.** The picture and the HUD get only what the player's side sees. Small units become icons. | **Water.** Waves, reflection, refraction, foam, wakes and an underwater view. |
| ![Mesas with layered cliffs](docs/readme/mesas.jpg) | ![The effect editor](docs/readme/effect-editor.jpg) |
| **Terrain.** An adaptive mesh refined on the GPU. Explosions dig craters into it, for the units as for the eye. | **Effect editor.** `ae-effects` plays an effect in the game's renderer while you change it. |

**Simulation**

- Navigation with flow fields and crowd avoidance, for land, ships, hovercraft, amphibious and fording units
- Spatial queries, line of sight, radar, and rays against exact unit volumes
- Guns, rockets that steer and can be shot down, beams, splash damage, armour, cover, wrecks
- Queues of 32 orders: move, fight, attack, area attack, patrol, guard, and lines drawn on the ground

**Rendering and sound**

- Vulkan 1.3 with a frame graph; culling, levels of detail, skinning and particles on the GPU
- Soft shadows from hills, units and smoke; clustered lights; clouds; HDR10 and scRGB output
- 3D sound for headphones or speakers, and music that follows the battle

**Not built yet:** a map and world editor, hosting for AI players, new players (rather than spectators)
joining a running game, and protection against a modified client. In lockstep every client holds the
whole world, so such a client can show its player what fog of war should hide.
[docs/status.md](docs/status.md) goes through each part in detail.

## Architecture

![The game's content and two WASM modules on top; under them the simulation and the client; at the bottom the session with players, relay, command log and snapshots](docs/readme/architecture.svg)

Four rules explain most of it:

1. **Only the simulation's columns are the truth.** They are what is hashed, saved and replayed.
   Everything on the client's side is derived from them.
2. **Commands are the only way into a running world.** A click, a bot's order and an order from the
   network arrive the same way, in one bundle per tick.
3. **Nothing in the renderer can hold up a tick.** The simulation runs at a fixed 30 Hz. The renderer
   runs as fast as it can and interpolates between the last two ticks. (One short lock, for passing
   effects to the client, is an exception under trial.) The client module works through each new tick on
   a thread of its own before a frame takes it, so with the simulation at full speed and the camera close
   to moving units the window draws about 130 frames a second where it drew 77.
4. **The engine keeps what is heavy or universal.** Pathfinding, collision, loaders, fonts and the UI
   renderer are native. Everything else belongs to the game, the whole scene's rendering included.

[docs/architecture.md](docs/architecture.md) goes deeper: threads, one tick, one frame, and where to
start reading for a given change. [docs/crates.md](docs/crates.md) lists every crate.

## Snapshots

A snapshot is the whole world at one tick, compressed: the ECS, the game module's memory with every
unit's script in the middle of its `await`, and the state of the native services. A restored world
continues exactly as the original does.

| Use | How |
|---|---|
| Save and load | In the client: the menu (Esc), `--load NAME`, or `AE_AUTOSAVE=FILE` and `AE_LOAD_SNAPSHOT=FILE`; `ae-headless --save FILE`, `--load FILE` |
| Resume a network game | `ae-relay --resume FILE`, and `--trust-images` on every client: each gets the save from the relay, then the game goes on |
| Join a running game | `--trust-images` on every client, as below |

### Joining from a snapshot

A client that comes late has to reach the present somehow. There are two ways:

- **The command log**, the default. The client runs the game from tick 0 at full speed. It trusts
  nobody, but a long match takes a while to run through.
- **A snapshot**, for lobbies where the players trust each other. The client takes another player's
  world and runs only the few ticks since.

```
 joiner                      relay                       a player (donor)
   │ connect, with invite      │                                │
   ├──────────────────────────▸│  no recent snapshot kept?      │
   │                           ├── ask for one ────────────────▸│ copies its world at the
   │                           │                                │ next checkpoint, then
   │                           │◂─────────────── snapshot ──────┤ compresses off the sim thread
   │◂── snapshot, and the ─────┤  keeps it for later joiners    │
   │    commands since         │                                │
   │ restore, check digest,    │                                │
   │ catch up, play            │                                │
   ├── checksums, as everyone ▸│  compares them                 │
```

- **It covers rejoining too.** A player whose client crashed starts it again with the same invite and
  takes a snapshot from someone else.
- **It fails safely.** If no snapshot comes, or it does not pass its checks, the client runs the
  command log instead.
- **It repairs a world gone wrong.** If one client's world differs from what most players have, the relay
  sends that client away alone. It joins again with a new world while the others play on.
- **It needs trust.** A snapshot holds the donor's whole world, hidden units included, and the joiner
  runs what it is given.

This is what a spectator joining eight seconds into a small match prints (400 units, everything on one
machine):

```
joined from snapshot at tick 240: 613722 bytes, 87 ms after it was promised, …, restored in 163 ms, 0.3 s after connecting
snapshot reached live play at tick 241, 0.3 s after connecting
```

A snapshot loads only into the same engine build, game module, content and map, and a mismatch is named.
The format, the checks and the limits are in
[docs/SNAPSHOT_PROBE.md](docs/SNAPSHOT_PROBE.md).

## Examples

### A game module

This is a complete simulation module: units that walk east, rest and walk back.

```rust
use ae_sdk::script::{self, Script, Unit};
use ae_sdk::{Component, Run, Spawn, schedule, system};

#[repr(C)]
#[derive(Clone, Copy, Component)]
pub struct Position {
    pub x: f32,
    pub y: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Component)]
pub struct Velocity {
    pub x: f32,
    pub y: f32,
}

// Room for 16,384 unfinished scripts at once, each slot big enough for `patrol`.
ae_sdk::script_slots!(16384, patrol);

/// A unit's script: walk east, rest, walk back, forever.
async fn patrol(u: Unit) {
    loop {
        for speed in [8.0, 0.0, -8.0, 0.0] {
            u.update(|v: &mut Velocity| v.x = speed);
            u.sleep(2_000).await; // milliseconds of game time
        }
    }
}

/// Tick 0: as many units as the game's parameter says.
#[system(once, serial)]
fn setup(run: &Run) {
    for i in 0..run.param() as u32 {
        Spawn::new()
            .with(&Position { x: 0.0, y: i as f32 * 4.0 })
            .with(&Velocity { x: 0.0, y: 0.0 })
            .with(&Script::default())
            .submit();
    }
}

/// Resumes the scripts whose wait is over, on all workers.
#[system(write(Script, Velocity))]
fn scripts(run: &Run) {
    script::resume(run, patrol);
}

/// Runs on all workers, each on its own rows.
#[system(write(Position), read(Velocity))]
fn integrate(run: &Run) {
    let (pos, vel) = (run.write::<Position>(), run.read::<Velocity>());
    for i in run.rows() {
        pos[i].x += vel[i].x / 30.0;
        pos[i].y += vel[i].y / 30.0;
    }
}

schedule!(setup, scripts, integrate);
```

A script is an `async fn` that waits across ticks, so what it remembers between them has to be kept
somewhere. `script_slots!` reserves that memory:

- **The number** is the most units that may have an unfinished script at once. A unit takes a slot when it
  gets a `Script` and gives it back when the script ends or the unit is gone. One unit too many stops the
  simulation with an error that says to raise the number.
- **The functions** after it are all the scripts the module runs. The compiler knows how much each one has
  to remember, and every slot is as large as the largest needs.

A module without scripts leaves the line out.

A loop in a script has to wait on every way round. One that does not stops the simulation with an error that
names the unit and the line.

[Using the ECS in game code](docs/ecs.md) explains components, systems, events and the schedule, and
[Unit scripts in Skirmish](games/skirmish/UNIT_SCRIPTS.md) builds a script step by step in a full game.

To try it, copy `games/sandbox` to `games/wander`. In its `Cargo.toml`, name the crate
`ae_game_wander` and give the `ae-sdk` dependency `features = ["script"]`. Then put the code in
`src/lib.rs` and run it without a window, on one worker and on four:

```sh
cargo game wander
cargo run --release --bin ae-headless -- --game wander --units 10000 --ticks 300 --workers 1,4 --digest
```

It prints each component's checksum and ends with `digests equal at every worker count`.

### A unit, as data

This is how Skirmish does it; your game can do it its own way. Skirmish describes its units in JSON. This is
its scout, from [units.json](games/skirmish/content/defs/units.json):

```json
"scout": {
  "extends": "unit",
  "components": {
    "Armor":    { "value": 2 },
    "Body":     { "radius": 2.5 },
    "Health":   { "hp": 160, "max": 160 },
    "Layers":   { "model": "leela" },
    "Loadout":  { "w0": "scout_gun" },
    "Look":     { "class": 1 },
    "NavAgent": { "max_speed": 26.0, "profile": 0 },
    "Remains":  { "blast": "unit_death", "wreck": "leela" }
  }
}
```

The engine offers the mechanism: `extends`, a check of every name and value against the components the module
declares, and `host(catalog_spawn)`, a system that spawns a unit by its name. Which components there are is up
to the game: here `Armor`, `Health`, `Look` and `Remains` are Skirmish's own, and the other four come with
`ae-sdk`, for the engine's navigation, weapons and animation.

None of it is required. The module above spawns its units from code, and a game can also read files in a
format of its own. Skirmish does that for its [weapons, effects and props](games/skirmish/content/data/).

### Change the game while it runs

Start `cargo run --release --bin ae-client -- --battle --units 500`, and `cargo game --watch` in a second
terminal, which builds the modules again at every edit. Then edit a file:

- a HUD document or style in [`games/skirmish/content/ui/`](games/skirmish/content/ui/): the open
  documents reload in place;
- a shader or Rust source in [`client/skirmish/`](client/skirmish/): the client swaps the
  new module in while the battle goes on. If it does not compile, the running one stays;
- the rules in [`games/skirmish/`](games/skirmish/): the next match has them.

[docs/game-ui.md](docs/game-ui.md) explains the HUD, and
[docs/GAME_RENDERING.md](docs/GAME_RENDERING.md) how a game draws its scene.

### Record, replay and save

```sh
cargo build --release --bin ae-headless
G="--game skirmish --content games/skirmish/content --nav land --map-cells 256 --units 0 --param-hi 51208"

# Two bots, 200 units a side: record 600 ticks, then play them back and compare every checkpoint
./target/release/ae-headless $G --ticks 600 --workers 4 --script bot --record match.aerep
./target/release/ae-headless --game skirmish --content games/skirmish/content --replay match.aerep --verify

# Save at tick 300, load on fewer workers and run 600 more: the checksum of 900 ticks in one go
./target/release/ae-headless $G --ticks 300 --workers 4 --save match.aesnap
./target/release/ae-headless $G --ticks 600 --workers 2 --load match.aesnap --digest
```

## Benchmarks

Measured on 2026-12-28 on a **PC** with a Ryzen 9 5900X and an RTX 3060 Ti, unless a section says
otherwise. A tick has 33.3 ms at 30 Hz.

### Drawing

![The live-mech benchmark scene, 1,000 units a side](docs/readme/bench-live-mech.jpg)

GPU time a frame at 2560×1440, without anti-aliasing. Two rounds agreed within 1%, `water-close` within
5%. The picture is `live-mech`.

| Scene | What it shows | GPU |
|---|---|---|
| `live-mech` | 1,000 a side fighting, from 500 m | 8.7 ms |
| `lasers` | 100 beams | 6.1 ms |
| `battle2-mech` | 10,000 a side standing on both banks of the river | 3.7 ms |
| `battle-mech` | 10,000 a side standing on open ground | 3.4 ms |
| `army` | One side's 10,000 units from above | 3.2 ms |
| `water-close` | A pond's shallows from a low camera | 4.4 ms |
| `cliffs` | Mesas at a low angle, no units | 2.3 ms |

At 3840×1600, `live-mech` takes 11.9 ms. From its camera a fight of 10,000 a side costs about 1.6 times
the GPU time of 1,000 a side: 17.1 ms against 10.6 ms at 2560×1440, both with timers around every draw,
which slow the frame down.

### Simulating 10,000 a side

![10,000 units a side from 1,500 m, drawn as icons](docs/readme/bench-battle.jpg)

`--battle` with two bots and 8 simulation workers, mean time a tick:

| | |
|---|---|
| Ticks 0 to 2,600: the armies march and meet | 13.3 ms |
| Ticks 2,600 to 4,000: they fight | 18.5 ms |

Single ticks take longer. In a battle on 2026-12-24, where the armies started closer together, 25 of 1,488
ticks went over 33.3 ms, all while navigation took in changed terrain. The client showed that battle at 89
to 91 frames a second in a 3840×1600 window, from 1,800 m, where every unit is an icon.

### More workers

Median time a tick by the number of simulation workers. The results are identical at every count.

| Workers | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| Navigation, 10,000 units on land | 11.0 ms | 6.2 ms | 3.6 ms | 2.6 ms |
| Navigation, 10,000 units, land and water | 13.3 ms | 7.4 ms | 4.4 ms | 3.0 ms |
| A small test game, 50,000 units | 0.85 ms | 0.44 ms | 0.26 ms | 0.19 ms |

### Joining from a snapshot

Matches of 10,000 a side between the PC and a DGX Spark (arm64), connected over Wi-Fi, 2026-12-20. The
range of five joins; other work ran on the PC, so the times are a guide, not a benchmark. The pause is in the
simulation of the player whose world is copied; compressing the copy runs on another thread. It was measured
again on 2026-12-28, on each machine alone and idle, with four and eight workers.

| | |
|---|---|
| Snapshot size | 8.5 to 11.5 MB |
| Pause while the world's memory is copied, once per snapshot | 14 to 30 ms |
| Restoring it | 175 to 271 ms |
| From connecting to playing live | 2.3 to 2.9 s |

### Run them yourself

```sh
cargo build --release --bin ae-tool --bin ae-client && ./target/release/ae-tool build
./target/release/ae-tool bench all --label mine          # simulation, navigation, frame graph
./target/release/ae-client --bench all --label mine      # GPU scenes, about 1.5 minutes
./target/release/ae-tool bench-diff bench/results/baseline bench/results/mine
```

Stop other work first. `bench-diff` exits with 1 on a regression, and times compare only within one
machine. [docs/PLAN.md](docs/PLAN.md) (§ README benchmarks) has the conditions of the measurements above.

## Documentation

| | |
|---|---|
| [status.md](docs/status.md) | What is built, part by part |
| [architecture.md](docs/architecture.md) | The structure, level by level, and where to start reading |
| [crates.md](docs/crates.md) | Every crate, program and module |
| [building.md](docs/building.md) | Requirements, formatting and lints, CI, releases |
| [command-line.md](docs/command-line.md) | Commands by task, client controls, GPU profiling |
| [multiplayer.md](docs/multiplayer.md), [SNAPSHOT_PROBE.md](docs/SNAPSHOT_PROBE.md) | Network games and replays; snapshots |
| [ecs.md](docs/ecs.md) | Using the ECS in game code: components, systems, events |
| [UNIT_SCRIPTS.md](games/skirmish/UNIT_SCRIPTS.md) | Writing a unit script in Skirmish, step by step |
| [GAME_RENDERING.md](docs/GAME_RENDERING.md), [game-ui.md](docs/game-ui.md) | Writing a game's renderer and its HUD |
| [animation.md](docs/animation.md), [models.md](docs/models.md), [wrecks.md](docs/wrecks.md) | How animation works, models, wrecks |
| [lighting.md](docs/lighting.md), [water.md](docs/water.md), [tilesets.md](docs/tilesets.md) | Light and HDR, water, ground materials |
| [COMMANDS.md](docs/COMMANDS.md), [sound-for-designers.md](docs/sound-for-designers.md) | Unit orders, the game's sounds |
| [PLAN.md](docs/PLAN.md) | Design, measurements and roadmap |

## Contributing

```sh
cargo build --release --bin ae-tool && ./target/release/ae-tool hooks install # once per clone
tools/fmt.sh                                                                 # format
cargo test -p ae_sim --test sandbox                                          # one test file
cargo test --workspace                                                       # everything, slow
```

The hook checks the format and runs clippy. A change must not alter the pinned checksums unless it is
meant to change what the simulation does. CI tests Linux on x86-64 and ARM, Windows and macOS.

## Licence

Copyright 2026 the AssembleEngine authors. AssembleEngine and Skirmish are licensed under the Apache
License, Version 2.0 ([LICENSE](LICENSE)), and so is `ae_ecs`, in its own repository. A contribution
submitted to either is under the same licence, as its section 5 says, unless the contributor states
otherwise.

Third-party code, data and art keep their own licences: [THIRD_PARTY.md](THIRD_PARTY.md) lists them, and
models, tilesets, music and sounds have a `LICENSE.md` or `SOURCES.md` with them.
