# AssembleEngine @VERSION@

A game engine for real-time strategy games, with its demo game, Skirmish. It is an early
prerelease: interfaces, files and controls change between versions.

## Start

You need a GPU with a Vulkan 1.3 driver. On Linux you also need glibc 2.39 or newer (Ubuntu
24.04, Debian 13, Fedora 40) and Fontconfig.

Run one of the scripts (`.sh` on Linux, `.bat` on Windows):

| Script | What it starts |
|---|---|
| `play` | You against the bot: a small start on a 2 km map |
| `battle` | Two bots, 2,000 units a side, on open ground |
| `battle2` | The same over a causeway on the water map |

The battles show a still picture for several seconds while their large map loads.

For a larger or smaller battle, change `UNITS` in the script or add `--units 500` after it.

- **Windows** may warn that the publisher is unknown, because the programs are not signed.
- **Linux arm64** is experimental. On one machine, an NVIDIA DGX Spark, the client locked up the
  GPU twice, which took a reboot to clear. The cause is not known.

## Controls

| Input | What it does |
|---|---|
| Left click | Select your units near the cursor |
| Right click | Move there, or attack the enemy under the cursor |
| Ctrl + right click | Move there and attack on the way |
| Shift with an order | Queue it after the current ones |
| WASD or arrows, wheel, right-drag | Move, zoom and turn the camera |
| Pause, `+`, `-` | Pause the game, or change its speed |
| Esc | Quit |

## What is here

| File | What it is |
|---|---|
| `ae-client` | The game's window. `ae-client --help` lists every option |
| `ae-headless` | The simulation without a window: tests, replays, bots |
| `ae-relay` | The server of a network game |
| `ae-tool` | Packs games and maps, and converts models |
| `skirmish.aegame`, `crossing.aemap` | The game and a map |
| `THIRD_PARTY.txt` | The licences of the code and data used |

## Play over a network

1. One player starts the relay, which prints an invite for each player:

   ```sh
   ./ae-relay --players 2 --bind 0.0.0.0:7600
   ```

2. Each player joins with their own invite, and the relay's IP address in place of `ADDRESS`:

   ```sh
   ./ae-client --package skirmish.aegame --package crossing.aemap --connect ADDRESS:7600 --invite INVITE
   ```

Every player needs the same files from the same version, and the same options. The relay uses UDP
port 7600. A player cannot join late or reconnect.

## Make your own game

The SDK is a separate download on the same release page. Use the SDK and the programs of one
version together: a game packed for another version is refused.

## Licence

No licence has been granted yet for AssembleEngine or Skirmish. `THIRD_PARTY.txt` covers the
third-party parts.
