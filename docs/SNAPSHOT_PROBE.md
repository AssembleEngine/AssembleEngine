# Simulation snapshot prototype

Use saves only from a trusted producer. A save loads only into the world it is of: the same WASM binary, engine build, content and map ("What a save is checked against" below). An image contains guest memory, including private simulation state, stacks and unused bytes inside occupied pages. Only share it with participants allowed to read the entire world.

## Local play and replays

Build the binaries and validate the linked game before using its snapshots.

```sh
cargo build -p ae-headless -p ae-relay -p ae-tool
target/debug/ae-tool check-snapshot skirmish
target/debug/ae-headless --game sandbox --units 32 --workers 1 --ticks 4 --save game.aesnap
target/debug/ae-headless --game sandbox --units 32 --workers 1 --load game.aesnap --ticks 8
target/debug/ae-headless --game sandbox --units 32 --workers 1 --ticks 90 --record game.aerep
target/debug/ae-headless --game sandbox --workers 1 --replay game.aerep --verify
python3 tools/check_snapshots.py
```

For a windowed Skirmish join, build `ae-client` as well and pass `--window` to the Python check. It opens a spectator window and checks client module errors, Vulkan validation and relay agreement.

The loaded run advances eight additional ticks. A replay file is the command log and its checkpoints and holds no image of the world: playback runs from tick 0, and `--verify` checks every checkpoint. Until 2026-12-19 a recording also held periodic images (keyframes) and `--replay --seek TICK` began at the nearest one. They were removed with the plan to rewind a game; `docs/PLAN.md` (M9 prototype, "Rewind and replay seeks") says what was there and how to build it again.

The client accepts `AE_AUTOSAVE=/path/to/game.aesnap` to replace one local save periodically, offline and in a network game. In a network game it saves only at the game's present. The network path of the windowed client's autosave has not been run; `ae-headless --connect --save` is the one the checks run. The offline client accepts `AE_LOAD_SNAPSHOT=/path/to/game.aesnap` to resume at startup. Rematches start fresh. Set `AE_SNAPSHOT_EVERY` to change the default 1800 ticks; zero disables the autosave. The timer stands in for a save the game asks for itself, which is not built. There is no save or load control in the HUD.

Capture freezes the simulation on its thread for what only that thread can take: the copy of the occupied guest memory, the ECS store's and the heap's layout, a copy of the events, the check that each occupied byte has one owner, and the first step of each host system's save (`HostSystem::freeze`). A host system's first step returns its second, which gives the bytes on any thread; the default does all the encoding in the first step, and `host(nav)` encodes only its changing state there and leaves its flow fields and destination contexts, which nothing writes once built, to the second. Autosaves and network joins run the second steps, the metadata's encoding, compression and checksumming on a worker. The offline client also writes the file on that worker and skips an interval if the previous save is still running. The synchronous runtime API remains available.

### What a save is checked against

An image's header says what its world was made of, and a load, a resume and a join refuse it, before anything changes, unless the world here is made of the same. The message names the first difference.

| Compared | What it is |
|---|---|
| Engine build | The version and the source's commit, `0.1.0+47e96aff1234` (`ae_version::ENGINE`). With uncommitted changes a hash of the changed files follows: `0.1.0+47e96aff1234.dirty.0123456789abcdef` |
| Module, schema | xxh3-128 of the WASM and of its schema section |
| Game parameters | Both |
| Content | `Vfs::content_hash`: xxh3-128 over the path and bytes of every file in the mounted directories and packages, a map package included, without `ui/`, `client/`, `audio/` and `decals/` |
| Map | Its kind and cells a side, and the allyteams |
| `starts`, `own_models` | Only in a game the window plays alone: `--battle`'s start points and `--model`'s files |

A network game's hello and a replay's header compare the same (`ae_replay::Header`), but a network game does not take `starts` and `own_models`, and those two also compare the packages' names and versions. A save does not: the same files mounted by their directory or as a package are the same content. A game package holds its `module.wasm` too, which the hash covers, so a save made with one does not load with the bare content directory.

- **What counts as the engine's source:** `bins`, `crates`, `sdk`, `ae_ecs`, `.cargo`, the root `Cargo.toml` and `Cargo.lock`, and `rust-toolchain.toml`. An uncommitted change to a game, a document or an integration test does not mark a build. A commit of any file does give it another name, so after a commit to the documents alone a save of the build before is refused.
- **Two machines:** the name is of the source and not of the binary, so an x86-64 and an arm64 build of one commit match. Sources copied without their repository need `AE_ENGINE_COMMIT=NAME` at the build; without it the build is `unknown`, and two unknown builds match whatever they were built from.
- **Replays of another build:** refused unless `ae-headless --replay FILE --other-engine` asks for it. The checkpoints then say whether the sim changed. A save has no such option: it holds the state of the engine's own systems.
- **Limits.** The hashes find mistakes. They do not find a client that lies about them, and a save from someone untrusted can say anything. Files of the client alone (the HUD, the client module, sounds, decals) may differ between players, and nobody is told; logging a hash of them is not built.

## Late joins and rejoins

A client opts in with `--trust-images`. With it a player gives its world's image to those who join, and a client that comes with a new world to a game under way (a late spectator, or a player's client started again after a crash) takes one. The donor is the first player who opted in and is at the game's present, so player zero's own client can come back from player one's image. The relay asks a player whose own world began from an image only when no other can give one. Use this only in a lobby whose players are all trusted: any of them can be the donor. A donor can expose private data, and a receiver's world is what the donor sent: no digest covers the guest memory outside the columns. An untrusted session should use the default command log.

A world begins one of two ways, and the relay says which: from a player's image, or from the command log at tick 0. The relay promises the image as the client joins (`SnapshotPending`), and the donor captures at its next reported checkpoint, unless the relay keeps an image young enough (below). A client that was promised an image runs no tick while it waits, so the world the image replaces is the one at tick 0, which has run no system yet. The relay sends the log from tick 0 ahead of the image all the same and the client keeps it: if no image comes, or the image is refused, the client runs the log from tick 0 on the same connection. The relay answers every promise: with the image, or with word that none comes (no player can give one, the donor went, or 30 s passed without a chunk from it). Should a relay not answer, the client gives up 120 s after the promise, or 45 s after the last chunk, and runs the log.

Until 2026-12-19 the client raced the two: after a two-second head start it ran the log while the image was on its way, held its ticks while chunks arrived, and cancelled the image if the log caught up first. The race was removed: an image that replaced a world which had run ticks stood beside a second populated world for the swap, and one way in at a time is simpler. What the race gave went with it: a client whose donor is slow now waits where it used to catch up meanwhile. With the default checkpoint every 30 ticks the donor captures within a second; the checks have a join with checkpoints every 150 ticks, where the client waits for the one at tick 150. The held ticks had a measured reason that still holds: a tick of a large world keeps the client from its connection long enough to stall the stream (the relay needed 30 s to hand a 16 MB image to a client on its own machine that ran ticks meanwhile, against 0.2 to 0.4 s with the ticks held). What a join holds at once is still more than one world: `join_snapshot` builds its runtime beside the one at tick 0 for the swap, and the restore holds the image's decompressed body beside the world while it copies. What that comes to was not measured (the joiner's peak memory is to be read in the next large runs). Not built: a restore into the runtime the client already has where the donor's worker capacity fits, and decoding straight into guest memory.

The relay keeps the last image a player gave, for the rest of the game, and decides for each joiner whether it will do (`supply` in `ae-relay`):

- **None kept:** it asks a donor, keeps the image once the players' digests at its tick agree with it, and hands it to everyone who waits. Clients that join together share the one upload.
- **One kept, young enough:** the joiner gets it at once, with the bundles since, and no player is asked. Young enough means at most `--image-age` seconds of the game behind the present (default 30; game time, so ticks over `--hz`).
- **One kept, too old:** the relay asks a donor for another and the joiner waits for it. The old one stays until the new one has passed its digest check, and is handed out after all if the new one does not come: the players agreed on it, and its joiner runs fewer bundles than from tick 0.
- **`--image-age 0`:** every joiner's image is a new one.

The setting trades the bundles a joiner runs after its image against captures asked of the donors; neither side of that was measured. The image kept is dropped when any world is sent away, since an image of this game may carry what made a world differ, and the next joiner's is a new one. The relay's memory holds that one image (at most 128 MiB) until the game ends.

A busy donor replies immediately. After 30 seconds without progress, or when nobody is waiting, the relay cancels the upload, and after a request that brought no image it asks no player again for 30 seconds. Each ordered 64 KiB chunk carries its request ID so late chunks cannot enter a newer upload, and chunks from anyone but the player asked are dropped. The image limit is 128 MiB. Oversize images and failed joins leave command playback available. A player can serve images after reconnecting.

On acceptance the client replaces its world with the image's and reports that world's digest at the image's tick, which the relay compares like any other. The join is final. `Runtime::join_snapshot` restores the image into a new runtime and puts it in the old one's place only when every check has passed, the digest's included, so a rejected image leaves the world at tick 0 and the client runs the log from there (`snapshot_join_is_all_or_nothing`). The client resets the render view.

Nothing replays the log behind an image's world. Until 2026-12-19 a second world did, from tick 0 on a background thread, and replaced the image's world when it caught up. It was removed: it cost a second world's memory and the CPU to run the whole match beside the game, it never caught up on a machine whose placement gave it the game's cores, and it left a client that could not save or give an image until it had. What stands in its place:

- **The image is the whole world.** It holds every occupied byte of guest memory, statics and heap included, and pages nobody owns read as zeros on every machine (§ Runtime contract). A restored world's memory equals the original's byte for byte, and stays equal as both run on (`snapshot_memory_equals_the_original`).
- **A world that differs is sent away, whatever made it differ, and its client joins again.** The relay closes that client alone, with a code of its own (`DIFFERS`), and the game goes on. Which world is the game's (`Digests::compare`): of the players who reported a digest round, those with the best claim say: first the worlds that ran every bundle themselves, then those begun from a player's image, last a player who came back and has not agreed since. Among them the world that more than half have is right, and everyone with another is sent away, however long it agreed before. So one player of three whose own run went wrong is sent away like a world from a wrong image. Spectators never have a say. Where no world is had by more than half of those who say (two players who differ, or two against two), nobody can say who is wrong: that is a `DESYNC`, the end of the game for everyone (decided on 2026-12-19: two players who differ both end).
- **The client says so and comes again; how is the relay's choice.** A client sent away builds a new world and joins with the same options as before (`ae-headless` prints `out of sync: sent away at tick N`; `ae-client` puts `out of sync at tick N: joining again` in the window's title and marks the player red in the HUD's players panel, as the other players see it marked). The relay decides how the seat enters (`entry` in `ae-relay`): by a player's image if its client takes images, unless its world from an image differed `--image-tries` times before in this game (default 1), then by the bundles from tick 0; and it refuses a seat that was sent away more than `--rejoins` times (default 3), which ends that client. So a world from an image that went wrong comes back by the bundles, and a world whose own run went wrong may come back by an image.
- **Limits.** A wrong image shows only when it reaches something the digest covers (`snapshot_forged_hidden_state_shows_in_the_digest`: an image with another world's heap passes the join and every digest until the guest acts on the hidden value). The orders a player gave from a wrong world stay in the game. More than half is a count, not a proof: if most players share a fault, the one right world is sent away. The window's sim thread is tested without a window (`a_window_out_of_sync_joins_again` in `ae-client`: sent away, the note, a new world from a player's image and in step to the end; and a seat the relay refuses, which ends the thread without an error). The title and the panel on a real window have not been looked at, and a notice in the middle of the screen is not built. The headless client is in the checks (below).

The relay's count of digest rounds that every player reported leaves out, for a player it handed an image, the rounds before the image's tick: that client never ran them in the foreground. A client that fell back to the log reports them as before.

## Network saves and resume

`ae-headless --connect ... --save FILE` writes the world as the network game ended, and the client's `AE_AUTOSAVE` saves in a network game. A world that began from an image saves like any other. Any one player's save holds the whole game: worlds in sync differ only in their memory layout.

`ae-relay --resume FILE.aesnap` begins a game at the save's tick instead of 0. `--ticks` still names the game's last tick.

- Every client must pass `--trust-images`: it runs the relay operator's file, and there is no command log before the save to fall back to. One without the flag is refused, as is one whose engine build, module, schema, game parameters, content or map differ from the save's.
- The relay sends each client the save before the game starts, and starts once every player has loaded it. A restore checks the world's digest against the save's header, and at a checkpoint tick each client reports it, so the first round compares the restored worlds.
- A client that comes later with a new world loads the save, then runs the bundles since. It gets no player's image (not built).
- The relay does not record such a game (`--record` with `--resume` is refused): a replay file has no place for a first world yet. A rematch begins at tick 0.

## Runtime contract

`Runtime::snapshot(&world)` and `Runtime::restore(&mut world, &bytes)` require one live world belonging to that runtime and unmetered execution. Snapshot at a successful tick boundary. In-tree game builds and the first snapshot operation on any runtime enforce the same rules as `ae-tool check-snapshot`. The check requires a shared imported memory and just two mutable globals, exported as `__stack_pointer` and `__tls_base`. It rejects memory growth, table mutation and data drops outside startup.

The AESNAP v4 prefix contains a version and a 128-bit XXH3 checksum. The header is readable without decompressing the Zstandard body. Earlier formats are unsupported. Postcard encodes the header and metadata. The header includes the engine build and the content's and map's configuration (`snapshot::Origin`, which the program sets with `Runtime::set_origin`), module and schema hashes, tick, digest, game parameters, runtime config and arena layout. The body is the metadata, then each host system's state as a length and its raw bytes, then the memory; a restore hands each host system a slice of the body. Memory follows in address order, covering the module region and occupied pool runs. Free pages are omitted: they are zeros on every machine, and a restore zeroes what the image does not cover (next paragraph).

Pages nobody owns read as zeros everywhere. The pool fills pages with zeros as they come back to it (`PagePool::zero_freed` in `ae_ecs`, set for the runtime's pool; the guest heap's pages come back through the same pool), memory never used is zeros, and a restore zeroes every pool byte the image does not cover, up to where the receiving runtime had used the pool. So a freed page, or one handed out and not yet written, reads the same on a machine that ran every tick as on one restored from an image, and a guest that reads one, against Rust's rules, still computes the same there. `snapshot_memory_equals_the_original` compares the whole guest memory of an original, of a new runtime restored from its image and of a used runtime restored from it, at each of 30 further ticks, for three test games and for a guest that frees four megabytes every eight ticks and reads a word of them two ticks later (it reads zero in all three worlds). With the zeroing switched off the same test fails: the memories differ.

What zeroing costs is a fill of each byte freed, under the pool's lock. Counted on 2026-12-19 in the Skirmish battle of 10,000 units a side with both bots (offline, six workers): in 10,800 ticks the pool got pages back in one tick, 2 MiB, and its used part stayed at 78.6 MB. In a replay of the first 1,840 ticks the process's peak resident memory was 326 MB with zeroing and 329 MB without (one run each), and the digest the same. Tick times were not compared: this game frees nothing to time. A game that frees large blocks every tick pays for filling them, and a page that was handed out and never written is backed with memory when it is zeroed.

What stays a rule for guests: a guest does not write memory it does not own (a write to a free page is in no image), and no result depends on an address. Not built: making free pages fault. File and decompressed body sizes are bounded at 512 MiB. Host plugins recreate shared values on load.

Navigation saves immutable job inputs, including pinned versions for fields and terrain repairs. On load it queues the work with the original IDs and publication ticks. Workers and the pending queue share immutable inputs. A flow field or a destination context is one allocation held by its cache and by every stage and slot routed through it. The save writes each once, in a table at its front, and the state holds indices into the table that follow who holds the same allocation (a key alone does not name one value: a stage may still use a value its cache dropped and built again). A load gives every holder the value it had. Ground versions and hierarchies are still written by value at each holder and reconnected when equal after decoding; separate versions can still duplicate individual pages.

In-place restore reuses the Wasmtime instances and memory. It stages new host and ECS state, checks allocator ownership and worker reservations, and checks the digest after application. After a late failure discard the runtime or restore a known good image. For a join, `Runtime::join_snapshot` restores into an independent runtime, so a rejected image leaves the world as it was.

The receiver needs capacity for every saved instance, even with fewer active workers. Join and file loaders select at least the donor capacity. Extra workers receive fresh TLS and stacks. Capacity is limited to 64. Render streams are rebuilt and local visibility history starts over.

The separate ae_ecs repository’s optional `snapshot` feature provides store image capture, validation and unsafe rebinding for page-backed stores. Rebinding requires a fresh world with identical component registrations and valid live bytes for all restored types. Components with destructors, external entity sources and zero-sized singletons are unsupported.

## Large correctness check

The following long test is `#[ignore]`d and not part of CI. It starts two armies of 10,000, runs bots for 1,800 ticks, restores tick 900 in place, then compares each subsequent digest while replaying orders with four active workers instead of eight.

The `AE_LARGE_WRITE` environment variable selects an exchange file containing the tick-900 snapshot, subsequent commands and reference digests. Run the same test on another host with `AE_LARGE_READ` pointing at that file and `AE_SNAPSHOT_WASM` pointing at the donor WASM. The reader expands to 12 workers and checks each of 900 ticks.

For a separate loopback join check with 10,000 units per side, run `python3 tools/check_snapshots.py --large` with debug binaries. The donor uses four workers and the recipient uses eight. The default checks also cover:

- a donor reconnect, a cached image's rejection (that client runs the log from tick 0) and a delayed checkpoint (every 150 ticks) that the recipient waits for;
- a rejoin: in a two-player Skirmish bot match of 200 units a side, player zero's client is killed and, 1.5 s later, a new one takes the seat from player one's image, and the relay ends in sync with every round complete;
- an image gone wrong: in a two-player match a client takes player one's seat from player zero's image and has a fault injected into its world at tick 200. The relay sends it away at the checkpoint of tick 210, it joins again with a new world, the relay gives it the bundles and no image, the game never desyncs, and it ends on player zero's digest with every round complete;
- a player out of sync: in a three-player match, each world having run the whole game, one has a fault injected at tick 200. The relay sends that client away alone at tick 210, it joins again by a player's image, and all three end on one digest with every round complete;
- no image to give: a spectator that takes images joins a game whose only player gives none; the relay tells it at once and it runs the bundles from tick 0;
- an image kept: two spectators join two seconds apart and get the same image, the player asked once; with `--image-age 2` and three seconds between them the second gets a newer one; a player's client killed after a spectator's join takes its seat again from the image kept, of a tick its old client had run past, and the game ends in sync with every round complete; and in a three-player match the image a spectator got is dropped when a player is sent away, so that player comes back by a new one;
- a desync beside an image: two players whose worlds ran the whole game differ at tick 210, and a spectator that began from an image is told of the desync at the end like the players, without joining again;
- a resume: a two-player network game saved at tick 60, then another begun from the save with a refused client (no `--trust-images`) and a late spectator, all ending on the digest of one uninterrupted 150-tick run.

For a join late into a long match, build `ae-headless` and `ae-relay` in release and run `python3 tools/check_snapshots.py --long`. It runs only this check: a 10,800-tick match of 10,000 units per side, with a recipient that connects after the agreed checkpoint at tick 3,600. It requires that the image's world reaches live play before the last checkpoint and that both clients end on the same digest. It has not been run since the replay check was removed.

One run on 2026-12-19, with the replay check still in (x86, 24 CPUs, loopback, donor four workers, recipient eight, with other work on the machine, so the ticks below are not a benchmark): the image was taken at tick 3,630 and was 14,293,819 bytes compressed, and the image's world was live at tick 3,710.

## Measured between two machines

On 2026-12-19, release builds, Skirmish with 10,000 units a side and both bots, 10,800 ticks a match. One machine is x86 (24 CPUs, `PC` below), the other a DGX Spark (arm64, 10 fast and 10 efficient cores). The relay ran on the Spark; the PC was on Wi-Fi (a 24 MB copy took 2.3 s either way, round trip 1 to 6 ms). Both machines ran nothing else. Each row is one join, so these are single readings, not medians. These matches, and those of the next section, ran with the replay check that has since been removed: each joiner also replayed the match from tick 0 beside its game, so its times include that load. They have not been run again without it.

| Donor to joiner | Image tick | Image | Capture on the donor's sim thread | Encode | Donor to relay | Relay to joiner | Restore | Live after connecting |
|---|---|---|---|---|---|---|---|---|
| PC to Spark | 1,830 | 20.0 MB | 376 ms | 145 ms | 2.2 s | 0.17 s | 429 ms | 4.9 s |
| PC to Spark | 7,230 | 33.6 MB | 669 ms | 226 ms | 3.1 s | 0.32 s | 687 ms | 6.8 s |
| Spark to PC | 1,830 | 19.4 MB | 242 ms | 115 ms | 0.29 s | 2.0 s | 527 ms | 4.9 s |
| Spark to PC | 7,230 | 31.8 MB | 417 ms | 163 ms | 0.52 s | 5.0 s | 845 ms | 9.5 s |
| PC to Spark (a killed player's client, `AE_PLACE=off`) | 2,460 | 22.8 MB | 439 ms | 201 ms | 2.1 s | 0.25 s | 491 ms | 5.1 s |
| Spark to PC (a killed player's client) | 7,830 | 28.6 MB | 417 ms | 156 ms | 0.43 s | 3.6 s | 877 ms | 7.5 s |

- **Sync.** Five matches of 10,800 ticks (three with both players on the PC and the Spark joining twice, one the other way round, one with a player on each machine whose clients were each killed and started again): every one compared 360 of 360 digest rounds, in sync, with equal final digests. The image came from an x86 world to an ARM one and back, between different worker counts (6, 8 and 12).
- **Resume.** The save a rejoined Spark client wrote at tick 10,800 (14.1 MB) began a match of 3,600 more ticks with a player on each machine and a spectator that came 1,800 ticks later: 121 of 121 rounds, in sync, equal final digests. Receiving and restoring took 1.7 s and 0.5 s on the PC, 0.16 s and 0.35 s on the Spark.
- **Time to play.** The image's world was at the game's present 4.9 to 9.5 s after the client connected. Most of it is waiting: up to a second for the donor's next checkpoint, then capture, encode and the two hops.
- **The donor's stall.** The capture stopped the donor's sim for 0.24 to 0.67 s (7 to 20 ticks), about 20 ms per MB of image. The other players go on; the donor catches up. These matches ran before the capture was changed; the table's image sizes, capture, encode and restore times are of that code. The next section has the same joins with the new one: 33 to 45 ms.
- **The replay check** these matches still ran: alone on a machine it replayed 95 to 110 ticks a second, so it caught up only for a join in the first 70% of a match (33.5 s and 101.3 s after connecting for the two Spark-to-PC joins); on the Spark's default placement it ran at 23 ticks a second, below real time, and never caught up.
- **A worker count above the fast cores** is far worse on the Spark, with or without snapshots: the same bot battle offline ran 2,400 ticks in 24 s with 8 workers and in 223 s with 12.
- **An invalid first match** is not counted: it ran 12 workers on the Spark and several clients on one machine, so the Spark's clients fell behind real time. It showed the stalled download above. No digest differed in it.

## What the capture costs

The donor's stall above was not the memory copy. A breakdown of the capture (the donor's log prints it) on 2026-12-19, in loopback matches on the x86 machine: release, 10,000 units a side with both bots at six workers and `AE_PLACE=off`, a spectator joining at tick 1,830. Three matches of each build, alternating, each value one reading (the three are listed in order). The machine was meant to be idle, but another build was found running on it later in the same half hour, and the third "before" match (its relay ran at 28.1 Hz, not 29.7) was probably disturbed. The matches are not tick for tick the same, as the bots' orders arrive over the network.

| | Before | After |
|---|---|---|
| Capture, on the donor's sim thread | 337, 294, 359 ms | 40.3, 40.6, 39.9 ms |
| of it: copy of 95.4 MB of occupied memory | 30.8, 11.5, 42.3 ms | 25.9, 26.2, 24.9 ms |
| of it: `host(nav)` | 212, 187, 217 ms (its whole save, 75.5 to 77.0 MB) | 8.8, 8.6, 9.4 ms (first step) |
| of it: metadata | 87, 90, 90 ms (with the host states inside its encoding) | 1.2, 0.9, 0.9 ms (layout and range check; encoded later) |
| Encode, on the worker | 133, 136, 137 ms | 100, 91, 87 ms (compression 68 to 80 ms, `host(nav)`'s second step 17 ms for 12.4 to 13.5 MB, metadata 0.9 to 1.2 ms for 0.4 MB) |
| Image | 19.7, 19.7, 19.9 MB | 8.9, 8.7, 8.3 MB |
| Restore on the joiner | 625, 663, 649 ms | 208, 208, 190 ms |
| Joiner at the game's present, after connecting | 3.0, 3.0, 3.1 s | 1.5, 1.4, 1.5 s |

All six matches compared 90 of 90 digest rounds in sync, and each joiner ended on the players' digest after 870 ticks on the image's world.

Between the two machines again, with the new build (same conditions as the table of the section above, relay on the Spark, one match a direction with two joins, single readings):

| Donor to joiner | Image tick | Image | Capture on the donor's sim thread | Encode | Donor to relay | Relay to joiner | Restore | Live after connecting |
|---|---|---|---|---|---|---|---|---|
| PC to Spark | 1,830 | 8.9 MB | 42 ms | 90 ms | 2.8 s | 0.08 s | 179 ms | 5.1 s |
| PC to Spark | 7,230 | 12.1 MB | 39 ms | 122 ms | 1.0 s | 0.09 s | 179 ms | 2.5 s |
| Spark to PC | 1,830 | 8.5 MB | 45 ms | 81 ms | 0.15 s | 1.1 s | 160 ms | 2.6 s |
| Spark to PC | 7,230 | 11.5 MB | 33 ms | 95 ms | 0.17 s | 1.4 s | 195 ms | 3.0 s |

- Both matches, and a third below: 360 of 360 digest rounds, in sync, equal final digests.
- The first PC-to-Spark upload took 2.8 s for 8.9 MB where the second took 1.0 s for 12.1 MB: the Wi-Fi link, not the image.
- The Spark-to-PC match was run twice, as another build was running on the PC that half hour (a sample of its processes shows compilers and another client). The table has the second run; the first run's restores took 169 and 299 ms.

Two things were wrong, and neither was the copy:

- **Nav wrote each shared value at every holder.** The same battle recorded offline (deterministic, tick 1,830) had 57.6 MB of slots repeating fields whose cache was 17.1 MB. Written once, nav's save there went from about 78.7 MB to 21.7 MB, and a recording of it with one keyframe (recordings held them then) from 25.3 MB to 14.7 MB, with the same final digest. (That battle is not the network match of the table: its bots order without a network between them, and it held more fields at that tick, so its 21.7 MB and the table's 13.3 MB are two different worlds.)
- **Encoding ran on the sim thread, and nav's bytes went through it three times.** They were encoded, wrapped in a second postcard value by its host system, then placed inside the metadata's postcard value, which writes a byte string one byte at a time. Host states are now raw bytes after the metadata, and every encoding runs on the worker.

What is left on the sim thread is the copy (20 to 28 ms for 95 MB with the new build, on either machine) and nav's changing state (9 to 15 ms): 33 to 46 ms in all, so still about one 33 ms tick or a little more. Not built: a copy that does not stop the sim (copy-on-write pages, or copying only what changed since the last image).

```sh
systemd-run --user --scope -p MemoryMax=10G env CARGO_BUILD_JOBS=8 cargo test --release -p ae_services --test skirmish -- --ignored --exact snapshot_large_bot_battle
```
