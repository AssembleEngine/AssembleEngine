# Command reference

Commands by task, then the client's controls and its profiling. `ae-client --help`, and any of the
other programs with a wrong option, print every option.

## Commands

```sh
cargo test --workspace                     # everything; builds test guests on the fly
AE_TEST_CAPTURE_DIR=/tmp/a cargo test -p ae_render --test gpu -- --ignored --test-threads=1
./target/release/ae-tool capture-diff /tmp/a /tmp/b   # compare two capture runs byte for byte

# The game's modules. cargo build and cargo run build Skirmish's with ae-client and ae-headless, which only read them
AE_BUILD_GAME=0 cargo build --release      # the programs without the game
cargo game                                 # the game without the programs: games/skirmish, client/skirmish, client/skirmish_menu (= ae-tool build)
cargo game --watch                         # the same, and again at every edit; a running client swaps its client module and menu in
cargo game sandbox                         # another game's, or one module's (a name under games/ or client/)

# Benchmarks (no window, GPU or network needed)
cargo build --release --bin ae-tool
./target/release/ae-tool bench list
./target/release/ae-tool bench all --label mychange            # writes bench/results/mychange/
./target/release/ae-tool bench-diff bench/results/baseline bench/results/mychange   # exit 1 on regression
cargo bench -p ae_framegraph -p ae_nav     # criterion micro benches
./target/release/ae-client --bench all --label mychange          # GPU scenes (needs a GPU), one process each, ~1.5 min: bench/results/mychange/gpu-*.json
./target/release/ae-client --bench battle --bench-output hdr10 --bench-size 2560x1440 --label hdr-check   # the readback in HDR10 at 1440p (sdr|hdr10|scrgb)
./target/release/ae-client --bench battle-mech,battle2-mech --bench-shadow-pages   # diagnostic: shadow pages backed and read per level (no record, times not comparable)
./target/release/ae-client --bench army,live-mech --bench-vision --label fog   # with the observer's fog of war, which the scenes and the baselines are without

# Profiling
cargo run --release --bin ae-tool --features tracy -- bench nav --quick --no-save # attach Tracy

# Spikes
cargo run --release -p spike_parallel_guest                      # N instances over one shared memory
cargo run --release -p spike_parallel_guest --bin multi_module   # two separately linked modules

# Sim (M1)
cargo build --release --bin ae-headless && cargo game sandbox
./target/release/ae-headless --game sandbox --units 10000 --ticks 300 --workers 1 --fuel            # guest fuel per system
# Skirmish with 5,000 units a side (--param-hi: map side 2,048 m >> 8 | units a side << 8)
./target/release/ae-headless --game skirmish --content games/skirmish/content --nav land --map-cells 256 --units 0 --param-hi 1280008 --ticks 600 --workers 1,4 --digest
./target/release/ae-headless --game skirmish --content games/skirmish/content --nav land --map-cells 256 --units 0 --param-hi 1280008 --ticks 600 --workers 4,8 --teams 2 --observers 1 --par-stats   # the same, with parallel sections and thread CPU per worker count
./target/release/ae-tool bench sim-dispatch --threads 16 --no-save

# Determinism
cargo test --release -p ae_sim --test parallel_commands -- --nocapture   # 1..8 workers, same world
cargo test -p ae_sim --test sandbox                                      # whole runtime, pinned digest
cargo test --release -p ae_sim --test guest_alloc -- --nocapture         # guest heap from parallel systems
cargo test --release -p ae_services --test skirmish -- --nocapture       # the bot match golden, 10,000 units aiming
cargo test -p ae_nav --test golden                                       # pinned nav values (terrain, paths, crowd)
cargo test -p ae_nav --test reference_sim --test service_vs_reference    # the service equals the reference sim, pinned
cargo test --release -p ae_nav --test water                              # movement classes on water maps; the lakes' banks passable at 2560 cells
cargo test -p ae_nav --test coast                                       # the M16 coast fixture's digests

# Navigation at scale
./target/release/ae-tool bench nav-sim --threads 8 --no-save            # 10k units, land + water, 1..8 workers
cargo run --release -p ae_nav --bin navbench -- --quick                  # pathsim's navbench on the lifted reference
./target/release/ae-tool navbench --scaling                              # same binary, worker scaling (build navbench first)
cargo test --release -p ae-client -- --ignored --nocapture battle2_census   # --battle2's agents by nav mode, 10,000 a side (AE_CENSUS_TICKS, default 6,000)

# Rendering (needs a Vulkan 1.3 GPU)
cargo test -p ae_render --test gpu -- --ignored --test-threads=1         # the engine: executor, bindless, encode, text; validation must stay silent
cargo test -p ae_render --test skirmish -- --ignored --test-threads=1    # the scene on Skirmish's render module
tools/gpu-tests.sh                                       # the same scene tests in 3 processes: half the time
cargo test -p ae_render --test golden                                    # the module's baked plans (.dot); AE_UPDATE_GOLDEN=1 re-pins
./target/release/ae-tool render-graph --out mesas.dot                    # the plan as .dot without a GPU (--map DIR: another map package; AE_RENDER_TRACE=1 in the client: with GPU times)
./target/release/ae-tool hrir D1_48K_24bit_256tap_FIR_SOFA.sofa 'assets/hrtf/SADIE_II_D1_48k_15+cube.bin'   # the HRIR set (input from SADIE II's Zenodo record; md5s in assets/hrtf/NOTICE)
./target/release/ae-tool model wreck robot_shred_to_pieces --deform 30 --shred 60 --preview wreck.ppm games/skirmish/content/models/stan.aemodel stan_wreck.aemodel   # a model's wreck: deform 30% of its surface, break off 60% of the rest (`model wreck list`: the workflows; docs/wrecks.md)
cargo run --release --bin ae-client                                      # Skirmish on the mesas (games/skirmish/maps/mesas), 10,000 units a side (arrows, wheel, middle-drag)
cargo run --release --bin ae-effects -- explosion                        # the effect editor: plays and edits an effect of games/skirmish/content/data/effects.json; the file can be edited by hand beside it
cargo run --release --bin ae-effects -- piece:cannon_hit                 # the same with a piece: layers of pictures, to put on a weapon (weapon:heavy_gun)
cargo run --release --bin ae-effects -- scout_laser --range 100            # a shot over 100 m (the panel has 14, 50, 100 and 160)
cargo run --release --bin ae-effects -- steady_beam --hits water         # at a shore, into the water (--hits unit: at a second unit)
cargo run --release --bin ae-effects -- heavy_hit --hits water --depth 2  # 2 m under the water
cargo run --release --bin ae-effects -- engine_exhaust --unit gunship --power 0.5 # on another unit (robot, jet or gunship; the panel swaps them), its engines at half
cargo run --release --bin ae-tool -- pictures                            # after a change in games/skirmish/pictures (256x256 PNGs: grey, or alpha for how much is there and grey for how hot)
cargo run --release --bin ae-client -- --package path/to/map             # Skirmish on another map package (a directory or an .aemap)
./target/release/ae-tool map-export coast 768 target/coast                # one of the sim tests' generated maps as a package (land, water or coast; they name no tileset: plain colours)
./target/release/ae-tool map-import [--name NAME] [--scale S] [--grain G] [--props S] [--trees S] [--gltf DIR] [--sheet FILE.png] altair_crossing_v4.1.sd7 ~/ae-maps/altair   # a Recoil map (Beyond All Reason's) as a package (docs/recoil-maps.md)
cargo run --release --bin ae-client -- --capture mesas.ppm               # 300 sim ticks, then an offscreen frame + GPU ms per pass
cargo run --release --bin ae-client -- --units 0 --camera 7036,1196,22,0.1,-1,28.5 # look up from underwater
cargo run --release --bin ae-client -- --units 0                         # terrain only
cargo run --release --bin ae-client -- --menu                            # begin with Skirmish's start menu; the other options are the settings it begins with (docs/game-ui.md § The menu)
cargo run --release --bin ae-client -- --menu --fullscreen               # over the whole screen, a window without borders (Alt+Tab works); F11 and Alt+Enter switch it, as does the menu: Settings, Display
cargo run --release --bin ae-client -- --fullscreen --native-resolution # draw with the display's own pixels on a scaled Wayland desktop (docs/game-ui.md § Size on the screen); the menu switches it, too: Settings, Display
cargo run --release --bin ae-client -- --menu --menu-module skirmish_menu # another menu module: a name under client/, or a .wasm file
AE_INPUT='5:0.5,0.23;6:0.285,0.892;20:escape' cargo run --release --bin ae-client -- --menu --maximized --units 200 --seconds 30 # a run nobody sits at: left presses there (the window's fractions) at 5 and 6 s, Escape at 20 s (`f11` is that key); these are the buttons of a 1536x864 window, another size has them elsewhere
cargo run --release --bin ae-client -- --map target/coast                # a match on another map: a package's path, or the name of one the start menu lists
cargo run --release --bin ae-client -- --map skirmish-straits            # a match on the Straits, with navies (the bots' battle there: --battle3)
cargo run --release --bin ae-client -- --load "Mesas 1"                   # go on with a match saved from the menu (a name, or an .aesnap file)
cargo run --release --bin ae-client -- --menu --saves DIR                # keep the saves in DIR (else assemble-engine/saves/<game>/ in the user's data directory)
cargo run --release --bin ae-client -- --battle --settings none          # without the settings kept from the runs before (--settings FILE: kept there; else assemble-engine/<game>/settings.json in the user's configuration directory; docs/game-ui.md § The menu)
cargo run --release --bin ae-client -- --client-module skirmish          # the client module (HUD and scene): a name under client/, as last built, or a .wasm file; swapped in while running when the file changes (`cargo game --watch`)
cargo run --release --bin ae-client -- --tileset NAME                    # the map drawn with another set of the content's tilesets/ (none: plain colours; M: the same, B: blend weights)
cargo run --release --bin ae-client -- --units 0 --camera 4096,4096,450,0.6,0.45 # the river and its causeway: waves, glints, foam (O: water)
cargo run --release --bin ae-client -- --units 0 --camera 3100,2684,900,0.6,0.45 # mesas casting the sun's shadows (H: shadows)
cargo run --release --bin ae-client -- --msaa 1                         # no MSAA on the terrain's and the units' edges (1, 2, 4 or 8; default 4, in a benchmark 1)
cargo run --release --bin ae-client -- --battle --sun-lux 500 --sky-lux 500 --ev100 12.5 --bloom 0.8 # night: dim sun and sky (lux; defaults 100,000 and 10,000), manual exposure, stronger bloom (default 0.5)
cargo run --release --bin ae-client -- --battle --sun-angle 0            # hard shadows: a point sun (default 5 degrees across; up to 30)
cargo run --release --bin ae-client -- --battle --shadow-blend 0.5       # the units' shadows blend two levels over half of each level's step (0.01 to 1; default 0.125)
cargo run --release --bin ae-client -- --battle                          # 10,000 a side on one bank of the river, 3.1 km apart, both bots, both armies in view
cargo run --release --bin ae-client -- --battle --msaa 4 --set tone.compensation=0.5 # half a stop brighter with automatic exposure
cargo run --release --bin ae-client -- --battle --units 10 --air 12,8,2   # each side starts with 12 fixed-wing aircraft, 8 gunships and 2 scouts (JETS,GUNSHIPS,SCOUTS: bits 16..32, 32..48 and 48..64 of the second game parameter; default one aircraft for 12 units, at most 100, half of them gunships, and a scout for 4 of those, at most 6; 0: none)
cargo run --release --bin ae-client -- --battle2                         # as --battle, the bases on either side of the causeway over the river
cargo run --release --bin ae-client -- --battle3                         # as --battle, on the Straits, with navies: --map skirmish-straits --battle (--units 6: small armies beside the same navies)
cargo run --release --bin ae-client -- --battle2 --crater-scale 10       # killed units' craters 10 times as deep (the second game parameter's crater bits; 0.01 to 655.35, default 1)
cargo run --release --bin ae-client -- --battle --unit-lod-pixels 0      # every unit at its full model (default 2: a coarser level where its error covers at most 2 px; L tints the levels)
cargo run --release --bin ae-client -- --battle --unit-lod-budget 1      # also a coarser level while the finer one has more than 1 triangle a pixel of the unit's box (default 0: none)
cargo run --release --bin ae-client -- --battle --unit-min-pixels 0      # units at their own size at any distance (default 1: a unit smaller on screen is drawn 1 px across)
cargo run --release --bin ae-client -- --battle --set icons.size=22 --set icons.counts=1 # larger icons, each group's count under it (default 16 px at 1080 high)
cargo run --release --bin ae-client -- --battle --set icons.fade_start=1 --set icons.fade_end=0.6 # icons fade in from a unit as wide as its icon; the unit gives way at 0.6 (defaults 0.5, 0.3)
cargo run --release --bin ae-client -- --battle --set icons.spacing=2 --set icons.delay=0.3 # groups twice as far apart, changed 0.3 s after a zoom (icons.group=0: an icon a unit; icons.steps=1: at each step)
cargo run --release --bin ae-client -- --battle --units 10000 --set icons.crowd=0 # every icon is moved off those of its side's other roles it overlaps (default 8: one with more than 8 of them around it stays in place; icons.few=1000: none stays with no more icons than that)
cargo run --release --bin ae-client -- --battle --units 10000 --prepare-early never # every frame waits for its slot before it prepares, and the swapchain has an image fewer (default tick: a frame that takes a new sim tick prepares first; always: every frame)
cargo run --release --bin ae-client -- --battle --set icons=0            # no icons: every unit drawn at every distance
cargo run --release --bin ae-client -- --battle --set ui.scale=1.25      # a larger UI: a factor of the size that follows the window and the desktop's scale (default 1; 0.75, 0.9, 1.1, 1.25, 1.5 or 2)
cargo run --release --bin ae-client -- --battle --ticks 0 --capture-seconds 8 --capture-zoom 3000,zoom --capture zoom.ppm # every frame of a zoom out to 3 km and back, into zoom/ (3000,zoom,90: and a turn of 90 degrees)
cargo run --release --bin ae-client -- --battle --units 300 --ticks 2300 --camera 3140,2084,120,0.6,0.35 --capture-seconds 2 --capture mechs.ppm # the mechs running, aiming their arms and firing, close up
AE_CHANNEL_STATS=10 cargo run --release --bin ae-client -- --battle --seconds 120 # also each channel's turns every 10 s: waits, holds, buffer bytes (PLAN.md § Events and effects redesign)
AE_PAR_STATS=1650-2050 cargo run --release --bin ae-client -- --battle --seconds 100 # parallel sections per call site and each thread group's CPU and CPU wait over ticks 1,650-2,050 (PLAN.md § Parallel sections and thread pools measured)
AE_PAR_STATS=0-9000,1500 cargo run --release --bin ae-client -- --battle2 --sim-speed max --seconds 420 # the same every 1,500 ticks, the sim as fast as it runs (--sim-speed X|max: the starting speed; +/- change it)
./target/release/ae-headless --game skirmish --content games/skirmish/content --nav water --map-cells 2560 --teams 2 --units 268435456 --param-hi 2560014 --ticks 2400 --workers 8 --script bot --record battle.aerp   # a 10,000-a-side bot battle as a replay, on the generated water map
./target/release/ae-headless --game skirmish --content games/skirmish/content --workers 8 --replay battle.aerp --verify --par-stats   # replayed: every checkpoint checked, with the parallel sections and nav's counts (a fixed load to compare changes on)
cargo run --release --bin ae-client -- --units 0 --camera 1500,1500,350,0.6,0.45 --explode 12 --capture boom.ppm # explosions, a second in
cargo run --release --bin ae-client -- --water-quality refract             # a water tier: off|m7|reflect|refract|full (default full); --water-reflection half|full
cargo run --release --bin ae-client -- --particles-half --no-decals      # particles at half resolution, no scorch marks (--scars generated: the engine's own mark)
cargo run --release --bin ae-client -- --particle-blend sorted           # particles sorted back to front instead of the tile-binned packets (the default; --no-particle-checkerboard: the packets shade every pixel)
cargo run --release --bin ae-client -- --record-threads 4                # record render passes on several threads
cargo run --release --bin ae-client -- --probe-display                   # the display's HDR state and the surface's colour spaces, then exit
cargo run --release --bin ae-client -- --no-audio                        # no sound device (without one, the client warns once and runs silent)
cargo run --release --bin ae-client -- --audio speakers --listener 0.3   # panned rather than binaural; the listener 30% of the way from the eye to the focus
AE_AUDIO_STATS=10 cargo run --release --bin ae-client -- --battle --volume 0 # also what the mixer's frames cost every 10 s: times, hrtf calls, voices, steals, underruns (PLAN.md § Step 9 progress)
cargo run --bin ae-tool -- sounds                                        # each sound's level at a range of camera distances (docs/sound-for-designers.md)
cargo run --bin ae-tool -- music                                         # check the sets of music and list each one's calm, battle, victory and defeat tracks
cargo run --release --bin ae-client -- --music metal/alexander_nakarada            # the music's set at the start, a directory in the content's audio/music (electronic by default), or off (the HUD's Music dropdown changes it)
cargo run --release -p ae_audio --example mix_cost   # the mixer's cost by voice count, with no device (a benchmark: an idle machine)
cargo run --release --bin ae-client -- --volume 0.5 --volume-ui 0.3      # master and bus volumes at the start, 0 to 1 (also --volume-world, --volume-music); the HUD's General, Battle and Music levers change them
cargo run --release --bin ae-client -- --working-space bt2020            # light the scene in BT.2020 (SDR maps it back to BT.709; --display-gamut bt709|p3|bt2020 for HDR output)
cargo run --release --bin ae-client -- --hdr auto                        # HDR10 when the surface offers it, else scRGB, else SDR (Ctrl+U toggles HDR/SDR)
cargo run --release --bin ae-client -- --hdr hdr10 --paper-white 203 --peak 361 # force HDR10 with explicit levels (signal nits; KWin shows 203 at its 248)
cargo run --release --bin ae-client -- --render-scale 0.67 --sharpen 0.5 # render at 2/3 size per axis, NIS upscale, then CAS sharpening 0.5 (above 1, up to 2: supersample)
cargo run --release --bin ae-client -- --sharpen 0.4                      # the output's own size, CAS sharpening
cargo test --release -p ae_services --test ground_feed                   # publishing the craters' ground versions leaves the digest unchanged; each version taken is the world's ground
AE_VK_VALIDATION=1 cargo run --release --bin ae-client -- --seconds 8 --exercise # resize/minimize cycle
```

The window's client logs the size it presents at and the size the scene renders at, before the upscale or
downscale, at the start and when either changes: `[render] output 3072x1208, internal 2058x809 (0.67x, upscaled)`.
`1.00x` is a scene drawn at the output's size. Where the desktop then enlarges the picture, another line says
to what: `[window] the desktop shows 3072x1280 at 3840x1600 (1.25x)`.

Every option that says how to play is also a setting of the game's menu, by the option's name without
its dashes (`--no-shadows` is `shadows`, `--fifo` and `--mailbox` are `vsync`, `--no-audio` is `sound`).
The settings the game itself declares (`client/skirmish/src/options.rs`) are given with `--set KEY=VALUE`, and
one with a value it does not have is refused as the match begins.
The options that have the client do something else (captures, benchmarks, `--menu`, `--load`, `--saves`, `--settings`) are not.
What the player changes in the menu is kept for the next run; an option given here goes before it. A run with `--seconds`,
`--exercise` or `AE_INPUT`, a capture and a benchmark do not read what was kept.

`AE_HANG_SECONDS` is how long one call into the game's sim module may take before the process says which
system hangs and aborts, in every program that runs the sim (10 by default; 0: no limit).

Set `AE_BENCH_MACHINE` on a dedicated benchmark machine so wall times are only ever compared against
results from the same machine; deterministic counters are compared everywhere.

## Client controls

The arrows and the screen's edge (the pointer within 3 px of it) pan, the wheel zooms (the distance
glides to each notch's, closing by a factor e every 0.1 s, and notches add up; at the closest
distance, looking down, further notches in lower a raised orbit point to the ground), middle-drag
orbits and tilts, Ctrl+Left/Right orbit, Ctrl+Up/Down tilt, Page Up/Page Down raise and lower the
orbit point (Home returns it to the ground), shift moves faster;
the camera stays 4 m over the ground and rises for a hill before a zoom reaches it, tilting by at
most 20 degrees per doubling of the distance, and before a held pan or orbit does; the orbit point
glides to the height of the ground it pans over in about 0.8 s;
`+`/`-` sim speed, Pause pauses the sim and the animation clocks, `[`/`]` terrain detail. The
engine's letter keys take Ctrl (plain letters are the game's orders): Ctrl+T wireframe, Ctrl+L
colour by LOD depth, Ctrl+G fog, Ctrl+C freeze the LOD, Ctrl+P print the camera (as `--camera`, at
the distance the zoom glides to), Ctrl+V v-sync, Ctrl+N render module flag 0, Ctrl+M tileset,
Ctrl+B blend weights, Ctrl+O water, Ctrl+H shadows, Ctrl+Z bloom, Ctrl+X explosion under the mouse,
**Ctrl+U HDR/SDR**, **F11 or Alt+Enter fullscreen** (in a text field too), **F8 GPU profiling**, Esc opens the game's menu and never quits the client (while a UI text field has focus it leaves
it). The fog of war's look is set at the start: `--set fog.look=today`, `a`, `b`, `c` or `d` (the
default).

Workarounds for particular GPU drivers are switched with `--set driver.KEY=1` or `=0`, in the
window, a capture, a bench and the effect editor. Each is for one driver, a range of its versions
and one or more of Windows, Linux and macOS, and has a default
(`crates/ae_render/src/driver_shenanigans.rs`). At the start a line per wanted workaround says
whether it is on or why not; an unknown key prints them all. There is one:

- `driver.nvidia_no_shader_pgo` (default 1; NVIDIA 620.* on Linux, tested on 620.85.02). This driver profiles
  shaders as they run and compiles them again: one after another they are 2 to 7 times slower for 5
  to 12 frames, and may be faster after. With it off, the profiling thread is never started. In 5 s
  fights of 400 a side at 3840x1600 on an RTX 3060 Ti, every frame read back, 3 runs each by turns
  (2026-12-29): the particles' blend took more than 6 ms in 4 to 5 frames a run (at worst 25 ms)
  without the workaround and in none (at worst 5.3 ms) with it, at a median frame of 27.7 and 27.6 ms.
  The committed bench baselines were recorded without it (`=0`).

F8 (or `--gpu-profile` at start; off by default, and off costs nothing: no query pools, no
queries) times every pass and every draw and dispatch, each with a pipeline-statistics query. The
title shows the GPU total and the three costliest passes. Ctrl+P prints the camera line and then the
last 2 s of frames (at most 240; it starts over at a rebake and at each F8) as a table: each pass
(`pass/<name>`, as the bench names it), costliest first, with its median and max GPU time, its
share of the total and its counters (input-assembly vertices and primitives, vertex, clipped,
fragment and compute invocations), and under it each shader (pipeline) it ran, summed per frame
over its draws, with the time per invocation of its busiest stage. The header gives the extent,
encoding, present mode, unit count, frames and queries a frame; with v-sync on, a line says FIFO
lowers the GPU's clocks and inflates the times (V turns it off). The timestamps around each draw
may make the GPU finish it before the next starts, so these times may run higher than the
bench's (not measured).
`--capture FILE --gpu-profile` prints the same table for the captured frames. With
`AE_GPU_FRAMES=CSV` it also writes each captured frame's pass times (a row a frame, a column a
pass), and `AE_CAPTURE_MOTION=pan|fast|zoom` moves the camera from the 160th frame on: east by
0.9 or 2.5 times its distance every 60 frames, or in to a third of its distance over 40 frames and
back out.

`--capture` always writes the SDR readback (the offscreen path), so a capture shows neither the HDR
encoding nor the display's levels.
