# Multiplayer and replays

How a network game runs, and how players and spectators join, leave and come back. Snapshots of the
world (saves, joining from one, resuming a game) are in [SNAPSHOT_PROBE.md](SNAPSHOT_PROBE.md).

Player input reaches the sim only as per-tick command bundles. A relay (`ae-relay`) paces the game:
it closes one bundle per tick and compares the checksums the clients report. In a test of 4 clients
with 40 ms latency, jitter and 5% packet loss, the clients stayed in sync at 29.4 Hz. Replays record
the bundles with checksums, and `ae-headless --replay --verify` checks them. `--bisect` finds the first tick
where the checksums differ, and the entity and field that differ. A replay recorded by another build of
the engine plays with `--other-engine`.

The connections are QUIC: encrypted, and each player joins with an invite the relay prints, which
names the relay's certificate and holds the player's secret:

```sh
ae-tool pack games/skirmish/content skirmish.aegame --module skirmish --client-module skirmish --menu-module skirmish_menu
ae-tool pack games/skirmish/maps/mesas mesas.aemap          # or maps/straits, the one with navies
ae-relay --players 2 --bind 0.0.0.0:7600        # prints an invite for each player; runs until they leave
ae-client --package skirmish.aegame --package mesas.aemap --units 500 --connect RELAY:7600 --invite INVITE     # each player
```

Every player needs the same game file, map and parameters, and an engine built from the same commit, or
the relay refuses the join. A module built on another machine differs in bytes, so share the package.
`ae-headless --connect` joins too (`bins/ae-headless/src/client.rs`). Each client delays what it shows
by what its own connection needs to look even, and times its orders by its own round trip.

A player whose connection is lost comes back by itself; after a crash, start the client again with the
same invite, and it plays the game through to the present at full speed. The others play on meanwhile.

`ae-relay --spectators M` prints invites for spectators too. One may join at any time, sees the whole
map and gives no orders; the game never waits for it.

The relay tells every client how everyone does, about once a second: connected, catching up, not
responding, lost or gone, the ping, how busy the sim thread is, and how far the world is behind.
Skirmish shows it as a panel with a light per player: green keeps up, yellow is behind, red is not
there or has an error. Pointing at one opens the details.

When the match ends, Skirmish shows who won, with buttons to leave and for a rematch. Leaving goes back to
the start menu when the client began with it (`--menu`), and otherwise closes the client. A rematch begins when every player has asked for one; the relay
then starts a new game with the same invites, and spectators come along. `ae-headless --rematch TICK` asks
for one at that tick of each game, and `--record FILE.aerep` writes the second game to `FILE-2.aerep`.

A player orders only their own units: every order carries the player the relay knows its connection by,
and the game refuses one for someone else's unit. If two worlds ever differ, the relay says at which
tick, in which components, and whose differs.

Not done yet: new players (not spectators) in a running game. Every client holds the whole world, so a
modified one can show its player what they should not see.
