# What is built

The state of each part of the engine and of Skirmish, in detail. The [README](../README.md) is the
short version; [PLAN.md](PLAN.md) has the design, the measurements and what is planned.

## Status at a glance

| Milestone | State |
|---|---|
| M0 Workspace, prototypes, risk spikes | Done |
| M1 Parallel deterministic sim core | Runs end to end; some optimisations left (see below) |
| M2 Native services (navigation, spatial index, terrain edits) | Runs inside the sim |
| M3 Frame-graph renderer, terrain, units | Done |
| M4 Sensors and fog of war | Runs; the copy layer was later replaced by the game's stream systems |
| M5 Lockstep and replays | Runs over QUIC, encrypted, with an invite per player, in the window too; a player who is cut off or restarts comes back |
| M6 Content and the Skirmish game | Runs: bases, factories, weapons, bots |
| M7 Water, shadows, particles, decals | Runs |
| M8 Game UI (RmlUi) | Runs: Skirmish's HUD and intelligence panel, its start menu (maps, kind of game, saved matches), pause menu and settings (kept from one run to the next), all sized by the window and the desktop's scale ([game-ui.md](game-ui.md) § Size on the screen); multiplayer from the menu is a page of text |
| M11 glTF models and skinning, M12 lights and the HDR scene target | Done |
| M13 HDR output | Done |
| M14 Unit scripts | Done |
| M15 Bindless resources | Done |
| M16 Water port from the RedAlert-graphics prototype | Done |
| M17 Formatting, lints, commit hook | Done |
| Sound (own mixer over SDL3, HRTF) | Built: WAV and Ogg Vorbis, resampled to 48 kHz at load; positioned sounds heard from the module's listener, the nearest 64 through `hrtf` and SADIE II's D1 set (headphones) or panned (speakers), the rest through a first-order ambisonic field (8 virtual speakers through `hrtf`, or two cardioids), with a crossfade between the two, distance gain and air absorption; 256 voices, a `Play` past them stealing the lowest priority times audibility, a voice limit lowered under load; pitch and gain fades; per-instance buses with gain fades and pause; a look-ahead limiter at −1 dBFS, then the user's volumes (three levers in Skirmish's HUD); Skirmish's sound table (`audio/sounds.json`): every effect where it happens, each with a level, a `near` and a `far` on one distance law (`docs/sound-for-designers.md`), and the HUD's click, selection and order sounds; music streamed from playlists beside the voices, which no sound takes the place of, with crossfades: Skirmish has calm, battle, victory and defeat pools in an electronic and a metal preset and picks by the fighting and the match's end (`audio/music.json`); effects culled by cell, threshold and a budget a second per effect, stopped on an observer switch, paused with the game, muffled under the water; an effect on radar and out of sight heard and not drawn (`FX_RADAR` records); the 12 loudest moving units hum, a looping voice each that follows the unit and ends when it stops or leaves the feed; a battle makes a din heard across the map (the 4 loudest 500 m zones, a low loop each, as loud as the zone is busy); the sounds are synthesised placeholders; in a 10,000-a-side battle the mixer takes 1.0 ms of each 10.7 ms frame, 2.6 ms at the longest (Ryzen 9 5900X) |
| M9 AI hosting, saves, late join | [Snapshots](SNAPSHOT_PROBE.md) run: saves, resumed network games, and joining or coming back from another player's snapshot in a trusted lobby. Offline matches are saved and loaded from the game's menu. AI hosting is pending. |
| M10 Tooling | The effect editor (`ae-effects`) runs. The map and world editor is not started |

## Simulation

Headless games support `--save FILE` and `--load FILE`; the client saves from the game's menu and takes
`--load NAME`.
For multiplayer, the command log is the default. In a trusted lobby the clients can pass
`--trust-images`: one that joins late, or again after a crash, then loads a player's image of the
world in place of running the commands from tick 0. A client whose world differs from the
game's is sent away alone and joins again with a new one, while the game goes on; only where
nobody can say whose world is wrong (two players who differ) is the game a desync. A network
client saves too (`--save FILE`,
`AE_AUTOSAVE`), and `ae-relay --resume FILE` begins a game from a save. Images expose private
guest memory. See the
[snapshot guide](SNAPSHOT_PROBE.md) for compatibility, verification and tests.

A game is a WASM module built with `ae-sdk`. It declares its components, events and systems with
Rust macros, and those declarations go into a schema section inside the module. From the schema the
engine works out everything else: which systems can run side by side (from what each one reads and
writes), the checksum layout, save data and content validation. The engine hard-codes no component
names.

Each tick, the systems of one schedule layer run on persistent worker threads, each over fixed row
ranges. What they want to change (spawns, despawns, events) is collected and merged in a fixed key
order, so the result does not depend on which thread ran first. Floating point follows strict rules
(no fused multiply-add, every float function through `ae_math`, a NaN stops the sim), and no result may depend on a
memory address. The sim runs at a fixed 30 Hz on its own thread.

What has been measured:

- A 50,000-unit test game gives the same checksum at 1, 2, 4, 8 and 16 workers and in dev and
  release builds, and runs about 5× faster on 8 workers than on 1.
- CI compares the pinned checksums on Linux x86-64 and aarch64, Windows and macOS.

Not done yet: per-worker bump arenas, so heap allocation from parallel systems is correct but
serialised by one lock; enable-bit columns; batched structural changes.

## Navigation and other native services

Work that is heavy on the CPU runs in native Rust (about twice as fast as WASM) as *host systems*.
They sit in the game's schedule beside its WASM systems and follow the same read and write rules.

- **Navigation** (`ae_nav`): flow fields, ORCA crowd avoidance and collision, taken from the pathsim
  prototype. A path costs the time it takes: terrain types and slopes slow units as they cost paths. Movement classes cover land, ships, hovercraft, amphibious and
  fording units. The game moves units by emitting order events (move, stop, route, formation).
- **Terrain edits**: the game can edit cells, blow craters (a bowl, a rim and ejecta from the dug
  material, the ground evened out so no step blocks a unit) and change costs while units move. Navigation repairs
  its paths at most every 2 s, for all the edits since, and moves buried units out. The renderer
  patches its heightfield in place the tick an edit is made.
- **Spatial index** (`ae_spatial`): batched radius, box, nearest-k and sweep queries, and rays
  against units' exact volumes and the ground (`spatial:rays`).
- **Sensors** (`ae_sensors`): line-of-sight and radar grids for each team, the basis of fog of war.

Navigation alone moves 10,000 units over a 2,560-cell map in 2.4 ms per tick on land and 2.8 ms with
water, on 8 workers (`bench/results/baseline/nav-sim.json`, 2026-12-17, Ryzen 9 5900X), with the same
checksum at any worker count.

## Unit scripts and animation

Each unit can run a script, a plain Rust `async fn`. Its state lives in shared memory and it resumes
on any worker, so a walk, an aim in steps, a shot with a muzzle flash at a joint and a death fall are
all part of the synced simulation and replay identically. A script that loops without waiting stops
the simulation with an error that names the unit and the line, in place of a hang. The pose is a
pure function of synced state (up to four animation clip layers and extra script-driven bones), so
the CPU never samples animation clips. The GPU poses only the units that survive culling. See
[docs/animation.md](animation.md).

## The game: Skirmish

`games/skirmish` is the one game, and it is defined by data: units, buildings and weapons are JSON
files checked against the game's schema. Two teams have bases, factories, weapons, armour and command
queues of 32 orders (move, fight, attack a unit, area attack, patrol, guard, stop, stance; lines drawn
on the ground for groups; [`docs/COMMANDS.md`](COMMANDS.md)). Host-side bots play either side through the same
commands a player sends. Allyteam 0 fields four mechs from Quaternius' Animated Mech Pack (CC0); allyteam 1 fields
four of Quaternius' monsters (CC0), each with the stats of the mech it stands in for. They aim
their gun arm or head before they fire, shoot while running, and play a death animation. Units and
buildings blow up as they die, which hurts and pushes all near them, as shells and rockets do. The mechs
are built at an assembly station and the monsters at an altar (both models CC0, from OpenGameArt).

Each side also has three aircraft: a fixed-wing one that fights other aircraft with guided missiles and a cannon and
bombs the ground when it is ordered to fight there, a gunship that shoots at the ground with a turret and
rockets, and an unarmed scout that patrols the parts of the map its side has not seen for longest and keeps
out of the reach of what stands there. Allyteam
0's are ships and a drone, allyteam 1's dragons and a bat (four models by Quaternius, CC0; the fixed-wing dragon by
na3ee1 and the drone by Adam Marc Williams, CC BY 3.0).
The jet and the gunship burn blue plumes at their nozzles, longer the harder their engines run, for as long as their script has them on.
The jet turns harder, the dragon stands more; the gunships have the same stats. The game flies them, not nav:
lift, drag, stall and roll for the first, thrust by leaning for the second, and a pilot for each that takes
the orders ground units take. The scout's gun, the heavy's machine gun and the amphibian's rockets shoot at them
([`docs/PLAN.md`](PLAN.md) § Aircraft). In the client a side starts with one aircraft for every twelve
units, at most 100, half jets and half gunships, and up to six scouts; `ae-client --air 12,8,3` sets the three numbers. The
bots' gunships and jets fly with the army, and some of the jets bomb who shoots at it and the enemy's factory.

Where a base has deep water within 1 km, its side also gets a shipyard there and a navy. Allyteam 0 has a
battleship (shells, depth charges, a machine gun that shoots rockets down), a submarine (torpedoes) and a
crawler, a tank that drives on the sea bed and on land (a gun ashore, torpedoes under water); allyteam 1 has a
galleon that fires broadsides, a shark and a crab with rockets and torpedoes. Ships and submarines keep to deep water;
only depth charges and torpedoes reach what is under it, and only torpedoes are fired from there. The Amphibious and
the frog carry torpedoes too, for the sea bed. The map for it is the Straits
(`ae-client --map skirmish-straits`, also in the start menu's list): two coasts, a strait 20 m deep between them, and
two bars in it that armies can wade over. The Mesas' river is too shallow, so there is no navy there.
What is sunk floods, goes down to the bed in a trail of bubbles, and lies there as a wreck.
A side is beaten when both its factory and its yard are gone. A bot's navy leaves at the start, for the enemy's yard and then its base.

`ae-client --battle` starts 10,000 a side on one bank of the Mesas' river, 3.1 km apart;
with `--map skirmish-straits` at the two ends of a bar over the strait, 3.3 km apart;
`ae-client --battle2` starts them on either side of its causeway (80 m wide; two fords are 2 km to
either side); `ae-client --battle3` is the battle on the Straits.
Headless on the Mesas, the 3,000 ticks in which 10,000 a side meet took 12.6 to 12.8 ms at the median and 25 to 26 ms at
the 99th percentile (8 workers, Ryzen 9 5900X, 2026-12-21); the tick budget at 30 Hz is 33 ms.

## Rendering

The renderer is Vulkan 1.3 with a frame graph (`ae_framegraph`), which works out barriers and pass
order from what each pass declares. Every pass reads its images, samplers and buffers through one
global bindless descriptor set. GPU tests render offscreen and must produce no validation messages.

**The game draws its own scene.** The game's client module (`client/skirmish`, one WASM) declares the
frame graph, its pipelines and shaders, and a callback per pass that records commands. Cargo
builds it along with the client, and a running client swaps a new build in (`cargo game --watch`). The engine keeps what every game
needs: the Vulkan device, the loaders (models, textures, fonts), the CPU side of the map, the UI, the
final encode and present. The boundary is described in [docs/GAME_RENDERING.md](GAME_RENDERING.md).

The sim never waits for the renderer. After each tick, the game's stream system decides what each
player may see, and the engine copies those rows into the client module's memory. The render thread
runs freely and interpolates between the last two ticks. The module's work on a new tick (the units' rows,
their poses, the HUD's view) runs on a thread of its own before a frame takes the tick, so a frame that
shows a new tick costs less of the render thread.

What Skirmish's module draws today:

- **Terrain**: a GPU-refined adaptive mesh (CBT/LEB) dressed by reusable material tilesets
  ([docs/tilesets.md](tilesets.md)). The hills cast exact shadows on everything at any distance. Rock,
  ripples and slabs also shade themselves.
  The sun is a disc 5° across by default (an art size; `--sun-angle`), so the hills' and the units'
  shadows are sharp at their casters and widen into a penumbra away from them.
  A drifting layer of clouds (`--clouds X`: the share of the sky it covers, 0.45 by default, 0 for
  none) is drawn in the sky and shades the ground, the water, the units and the smoke under it
  ([docs/lighting.md](lighting.md#sky-sun-and-clouds)).
- **Units**: glTF models converted offline, skinned on the GPU, culled on the GPU, with generated
  levels of detail. They cast shadows through a cascaded shadow map.
- **Icons**: as a unit gets small on the screen (half as wide as its icon, about 9 px for a scout on a
  screen 1,200 high), the icon (a shape per role, in the side's colour) fades in and then stands for
  it; the unit is no longer drawn. Units of one side and
  role whose icons would overlap share one, and a click on it selects the group. `--set icons=0`
  turns them off; the other settings are `icons.*` (`client/skirmish/src/icons.rs`).
- **Water**: tiers from off to `full`. `full` has planar reflection, refraction with a lit seabed and
  submerged hulls, a displaced surface, Kelvin wakes behind ships and wading units, the mud that waders
  stir up, impact rings, spray, bubbles and an underwater view. On a coastal map the benchmark scenes cost 0.91–1.27 ms per frame at 1280×720 on an
  RTX 3060 Ti (the scenes have since moved to the Mesas' river). Details in [docs/water.md](water.md).
- **Effects**: GPU particles for muzzle flashes, explosions, sparks and smoke, sorted and softly faded
  into the ground. Smoke casts coloured shadows. Explosions leave scorch decals that wrap over cliff
  edges and glow while hot.
- **Lights and colour**: clustered lights, an HDR scene target and bloom. The output is SDR, HDR10
  (PQ, BT.2020) or scRGB, picked from what the display offers ([docs/lighting.md](lighting.md)).
- **Fog of war**: with an observer, the world is drawn as that team sees it.

- **Render scale and sharpening**: the scene renders at 0.5 to 2 times the output's size per axis.
  NVIDIA Image Scaling upscales or a box filter averages down in the engine's tail, and contrast
  adaptive sharpening (after AMD's CAS) runs on request, before the UI and the encode, in SDR and HDR
  (`ae_render::scaling`).

Not built yet: a virtual shadow map, meshlets, async compute and temporal upscaling (PLAN.md
§ Render graph and rendering research).

## Game UI

The game writes its HUD as RmlUi documents (RML and RCSS) and handles them in the same client module
that draws the scene. Documents reload in place while the client runs. Text is laid out with Parley
and drawn as MSDF glyphs. Player state such as the selection stays in the client module and never
enters the sim; orders carry the unit ids. See [Writing a game's UI](game-ui.md).

## Tooling

- `ae-headless` runs a game with no window at several worker counts and prints checksums and timings.
- `ae-tool bench` records benchmarks and `ae-tool bench-diff` compares two runs and exits 1 on a
  regression. `ae-client --bench` does the same for GPU scenes. Its `pass/<name>` times run from
  after the pass's barriers to its end since 2026-12-06 (before, they also took in the barriers
  and the wait for the previous pass); `bench/results/baseline/`'s GPU records were taken
  on 2026-12-18, when the scenes moved to the Mesas, and compare with nothing older. Beside each median it records `p10/<name>`, the pass's 10th-percentile
  frame: on a desktop that draws during the run, the median of a long pass takes in the other
  program's work.
- Tracy profiling is behind the `tracy` feature.
- CI runs the formatter, clippy and the tests on four platforms (see [CI](building.md#ci)).
