# AssembleEngine @VERSION@

A game engine for worlds with thousands of units, with its demo game, Skirmish. Real-time strategy is
its focus, not its limit. This is an early prerelease: interfaces, files and controls change between
versions.

## Start

You need a GPU with a Vulkan 1.3 driver. On Linux you also need glibc 2.39 or newer (Ubuntu
24.04, Debian 13, Fedora 40) and Fontconfig.

Run one of the scripts (`.sh` on Linux, `.bat` on Windows):

| Script | What it starts |
|---|---|
| `play` | You against the bot: a small start on an 8 km map |
| `battle` | Two bots, 2,000 units a side, on open ground |
| `battle2` | The same over a causeway across a river |

To begin with the start menu, add `--menu` after a script's name: `./play.sh --menu`.

For a larger or smaller battle, change `UNITS` in the script or add `--units 500` after it.

- **Windows** may warn that the publisher is unknown, because the programs are not signed.
- **Linux arm64** is experimental. On one machine, an NVIDIA DGX Spark, the client locked up the
  GPU twice, which took a reboot to clear. The cause is not known.

## Controls

| Input | What it does |
|---|---|
| Left click, left drag | Select units; Shift adds to the selection |
| Right click | Move there, attack the enemy or guard the friend under the pointer |
| Ctrl + right click | Move there and attack on the way |
| Right drag | Draw a line for the selected units to stand along |
| `A` `F` `M` `P` `G`, then left click | Attack, fight, move, patrol, guard |
| `S`, `H` | Stop, hold position |
| Shift with an order, Space with an order | Queue it last, put it first |
| Arrows or the screen's edge, wheel, middle-drag | Move, zoom and turn the camera |
| Pause, `+`, `-` | Pause the game, or change its speed |
| Esc | Drop the armed command, or open the menu: settings, restart, leave, quit |

## What is here

| File | What it is |
|---|---|
| `ae-client` | The game's window. `ae-client --help` lists every option |
| `ae-headless` | The simulation without a window: tests, replays, bots |
| `ae-relay` | The server of a network game |
| `ae-tool` | Packs games and maps, and converts models |
| `skirmish.aegame`, `mesas.aemap` | The game and a map |
| `LICENSE` | The licence of AssembleEngine and Skirmish |
| `THIRD_PARTY.txt` | The licences of the code and data used |

## Play over a network

1. One player starts the relay, which prints an invite for each player:

   ```sh
   ./ae-relay --players 2 --bind 0.0.0.0:7600
   ```

2. Each player joins with their own invite, and the relay's IP address in place of `ADDRESS`:

   ```sh
   ./ae-client --package skirmish.aegame --package mesas.aemap --connect ADDRESS:7600 --invite INVITE
   ```

Every player needs the same files from the same version, and the same options. The relay uses UDP
port 7600.

- **A lost connection** comes back by itself. After a crash, start the client again with the same
  invite: it plays the game through to the present while the others go on.
- **Spectators** can join at any time. Start the relay with `--spectators 1` (or more), and it prints
  invites for them too. New players cannot join a game that has begun.
- **To join or come back faster**, every player can add `--trust-images`. The client then takes a
  snapshot of the world from another player. Use it only with people you trust: a snapshot holds the
  whole world, hidden units included.

## Make your own game

The SDK is a separate download on the same release page. Use the SDK and the programs of one
version together: a game packed for another version is refused.

## Licence

AssembleEngine and Skirmish are under the Apache License 2.0 (`LICENSE`). `THIRD_PARTY.txt` covers
the third-party parts.
