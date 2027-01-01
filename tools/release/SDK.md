# AssembleEngine SDK @VERSION@

The source a game is built from: the SDK crates, and Skirmish, the demo game, as the example. It is
an early prerelease, and its interfaces change between versions.

## You need

- The AssembleEngine programs, **version @VERSION@ too**, unpacked somewhere on your `PATH`.
- Rust through [rustup](https://rustup.rs). `rust-toolchain.toml` names the version and the WASM
  target, and rustup installs them on the first build.
- `glslc`, for the shaders: the `glslc` package on Debian and Ubuntu, `shaderc` on Arch and Fedora's
  `glslc`, or the Vulkan SDK on Windows.

## Build and run

Run these in this directory. The programs find the sources from the directory you are in.

```sh
ae-tool build
ae-client --battle --units 200
```

`ae-tool build` builds Skirmish from `games/skirmish`, `client/skirmish` and `client/skirmish_menu`;
the client only runs what is built, here a battle between two bots. After an edit, build again, or
leave `ae-tool build --watch` running in a second terminal: it builds at every edit, and a running
client swaps in what changed under `client/`. For an edit under `games/skirmish`, start the client
again.

To make the one file that players need:

```sh
ae-tool pack games/skirmish/content mygame.aegame --module skirmish --client-module skirmish --menu-module skirmish_menu
ae-client --package mygame.aegame --battle --units 200
```

## What is here

| Directory | What it is |
|---|---|
| `games/skirmish/src` | The game's rules: systems over the simulation's components, built to WASM |
| `games/skirmish/content` | Units, weapons, models, sounds, scars, and the HUD's documents |
| `games/skirmish/maps` | A map |
| `client/skirmish` | The client module: the HUD and the renderer, with its shaders |
| `client/skirmish_menu` | The menu: the start menu (`ae-client --menu`), a match's and the settings |
| `packages` | The engine's own packages, which a game or a map may depend on: `standard` has trees (CC BY-SA 3.0, its `LICENSE.md`) |
| `sdk/` | The crates a game uses: `ae-sdk`, `ae-render-sdk`, `ae-ui-sdk` |
| `crates/` | What those crates need |

## Limits

- **Start by changing Skirmish, and keep its name.** The client chooses the unit models and the bot,
  and offers `--battle`, only for a game named `skirmish`.
- **The simulation must give the same result on every machine.** Use `ae_sdk::math` for `sqrt`,
  `sin` and the like, not the standard library's: otherwise network games and replays fall out of
  step.
- The design documents are in the engine's repository, under `docs/`.

## Licence

This SDK and Skirmish are under the Apache License 2.0 (`LICENSE`). Third-party models, textures,
sounds and shader code keep their own licences, stated beside them or in the file.
