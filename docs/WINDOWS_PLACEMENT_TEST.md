# Testing thread placement on Windows

For the agent that picks this branch (`windows-placement`) up on a Windows machine. Remove this file
before the branch is merged.

## Where things stand

The branch adds Windows support to `ae_threads::place`: which CPUs each engine thread runs on. Linux
has had it since 2026-12-16. It was written on Linux and checked there by clippy for
`x86_64-pc-windows-gnu`. **No line of it has run on Windows, or been linked.** Your job is to run it,
fix what is wrong, and then measure whether it should be on by default.

Read first:

- `CLAUDE.md`: the repository's rules. They apply to you.
- `crates/ae_threads/src/windows.rs`: the calls to Windows. `place.rs` has the policy (`AE_PLACE`),
  `topology.rs` the cores and their classes, `pools.rs` the thread counts.
- `docs/PLAN.md`, the section with "**Cores** (`ae_threads::place`": the policy's reasons, the Linux
  numbers, and "**Windows**" at its end.

Decided already:

- The toolchain is mingw (`x86_64-pc-windows-gnu`), not MSVC.
- Placement uses CPU sets (a preference), not affinity masks (a hard pin).
- It is off by default on Windows until it is measured. Changing the default is the user's decision.

## Rules that are easy to miss

- **Any timing needs the user's explicit consent first**, with the machine otherwise idle. Steps 1 to 3
  below are not measurements; step 4 is. Ask before you start it.
- Run only the tests named here, not the full suites.
- Commit on this branch if the user asks for it. Ask before you push.

## 1. Set up

Needed for steps 2 to 4 (`ae-headless`): Git, rustup, and a mingw-w64 `gcc` on `PATH` (MSYS2 has one).
A few dependencies compile C. In PowerShell:

```powershell
git clone --recursive -b windows-placement https://github.com/AssembleEngine/AssembleEngine.git
cd AssembleEngine
# An existing clone instead: git fetch; git switch windows-placement; git submodule update --init

$env:RUSTUP_TOOLCHAIN = "1.98.1-x86_64-pc-windows-gnu"   # for this shell; beats rust-toolchain.toml's host
rustup toolchain install 1.98.1-x86_64-pc-windows-gnu --component rustfmt,clippy
rustup target add wasm32-wasip1-threads wasm32-unknown-unknown --toolchain 1.98.1-x86_64-pc-windows-gnu
rustc -vV      # host: x86_64-pc-windows-gnu
gcc --version
```

Set `RUSTUP_TOOLCHAIN` in every new shell. Without it `rust-toolchain.toml` picks rustup's default host,
which is usually MSVC. If linking fails on C runtime symbols, look at which runtime the `gcc` is built
for (MSYS2's MINGW64 is msvcrt, its UCRT64 is ucrt) against the one Rust's target uses.

## 2. The placement tests

```powershell
cargo test --locked -p ae_threads
```

Two of them call Windows and are new:

- `windows::tests::the_machine_says_its_cpu_sets`: the CPU sets are read, and the siblings of a core
  share a class and a cache.
- `windows::tests::a_thread_keeps_the_cpu_sets_selected`: a thread's choice is set and read back.

Then check that the layout is the machine's real one. The tests cannot know that. Print
`ae_threads::topology()` from a throwaway test or example (do not commit it) and compare with Task
Manager or Sysinternals' `coreinfo`:

- the number of logical CPUs, of physical cores (`core`), and of last-level caches (`cache`);
- `class`: all `Fast` where the cores are alike; on a hybrid CPU the P-cores `Fast`, the rest
  `Efficient`.

Also print `ae_threads::sim_threads()` and `ae_threads::job_threads(8)` with `AE_PLACE` unset and with
`AE_PLACE=auto`, in two processes (the setting is read once). For a 5900X (12 cores, 24 threads):
8 and 4 unset, 8 and 3 with `auto`.

## 3. The sim's result is unchanged

Where threads run must never change a digest. 600 ticks of 5,000 foxes a side:

```powershell
cargo build --locked --release -p ae-headless
$run = "--game skirmish --content games/skirmish/content --nav land --map-cells 256 --units 0 --param-hi 1280008 --ticks 600 --workers 1,8 --digest".Split(" ")
Remove-Item Env:AE_PLACE -ErrorAction SilentlyContinue
.\target\release\ae-headless.exe @run
foreach ($p in "class", "cores", "auto") { $env:AE_PLACE = $p; .\target\release\ae-headless.exe @run }
Remove-Item Env:AE_PLACE
```

Every run must end with "digests equal at every worker count". The digest on Linux, at this branch's
code, is:

```
da5e77249084a979c2ba1f617cf269cf   (10002 units, commands 10003, events 12023602)
```

- Windows runs that differ **from each other** by `AE_PLACE` or by worker count are a bug in this branch
  or in the sim's threading.
- Windows runs that agree with each other but differ **from Linux** are a cross-platform float problem,
  not a placement one (the C flags for `windows-gnu` are in `.cargo/config.toml`). The output lists a
  digest per component. Report it to the user; do not re-pin anything.

## 4. Measure (ask the user first)

The question: should the default on Windows become `auto`, as on Linux?

**Client, the number that counts.** It runs the sim at 30 Hz beside the renderer, as a game does. The
client has not been built with mingw before, so expect to fix its build. Besides the above it needs:

- CMake and a C++ mingw compiler (RmlUi, Basis Universal, SDL), and `libclang` for bindgen
  (`LIBCLANG_PATH`);
- `glslc` from the Vulkan SDK on `PATH` (or `GLSLC`), and a Vulkan 1.3 driver;
- SDL3, which `--features ae-client/bundled-sdl` builds from source, so no separate install.

```powershell
cargo build --locked --release -p ae-client --features ae-client/bundled-sdl
$env:AE_PAR_STATS = "1500-2030"
.\target\release\ae-client.exe --battle --workers 8 --seconds 100
```

At tick 2030 it prints "par stats, ticks 1500 to 2030 (...): tick mean ...". The window's title shows the
frames a second. The sections' table works on Windows; the threads' CPU table reads `/proc` and stays
empty.

If the client's build turns out to be a long job, stop and tell the user. `ae-headless` is the fallback:
the command of step 3 with a single `--workers 8`, whose "tick median" counts. It has no renderer, no
pauses between ticks and no fight in those 600 ticks, so it says less.

**How to compare:**

- Arms: `AE_PLACE` unset (off), `class`, `cores`. On a hybrid CPU also `class,jobs=fast`.
- The same `--workers` and the same `AE_JOB_THREADS` (say 3) in every arm, or the thread counts differ
  as well as the placement. Give `ae-headless` one worker count per run: `cores` gives single cores only
  to a pool of the largest count listed.
- Four rounds each, in alternated order. The first run of a session is often off: drop it.
- Then one comparison of the real defaults: `AE_PLACE` unset against `auto`, with neither `--workers` nor
  `AE_JOB_THREADS` set. A hybrid CPU with few P-cores matters most here: with 4 of them `auto` runs 3 sim
  threads, where unset takes up to 8, which may well be slower.
- Note the CPU, the Windows version, the power plan, and whether the display was in front.

On Linux the 5900X went from a tick of 15.26 ms (`class`) to 14.31 ms (`cores`) in the windowed battle,
at 115.0 and 117.9 frames a second. No `off` run of this code was made there.

## 5. Report

Tell the user:

1. whether the tests of step 2 pass, and whether the layout printed is the machine's real one;
2. the digests of step 3 against the one above;
3. the numbers of step 4 as a table, with their conditions, and whether you would make `auto` the default;
4. every change you made, and what you did not run.

Update "**Windows**" in `docs/PLAN.md` with what was run and measured: it says now that the tests have not
run. If the user chooses a new default, it is the `cfg!(windows)` in `config()` (`place.rs`); the module's
doc comment, `sized_by_cores`' and `docs/architecture.md` § Cores describe it too.
