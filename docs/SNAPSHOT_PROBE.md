# Simulation snapshot prototype

Use saves only from a trusted producer with the same WASM binary, compatible engine and identical host content. An image contains guest memory, including private simulation state, stacks and unused bytes inside occupied pages. Only share it with participants allowed to read the entire world.

## Local play and replays

Build the binaries and validate the linked game before using its snapshots.

```sh
cargo build -p ae-headless -p ae-relay -p ae-tool
target/debug/ae-tool check-snapshot skirmish
target/debug/ae-headless --game sandbox --units 32 --workers 1 --ticks 4 --save game.aesnap
target/debug/ae-headless --game sandbox --units 32 --workers 1 --load game.aesnap --ticks 8
target/debug/ae-headless --game sandbox --units 32 --workers 1 --ticks 90 --record game.aerep --snapshot-every 30
target/debug/ae-headless --game sandbox --workers 1 --replay game.aerep --seek 65 --verify
python3 tools/check_snapshots.py
```

For a windowed Skirmish join, build `ae-client` as well and pass `--window` to the Python check. It opens a spectator window and checks client module errors, Vulkan validation and relay agreement.

The loaded run advances eight additional ticks. A seek loads the nearest keyframe at or before the selected tick, replays commands to that tick, then continues to the end. Verification after a seek checks subsequent checkpoints. Omit `--seek` to verify the entire log from the beginning. Replay records retain all commands even if snapshot creation fails. A damaged keyframe payload can be skipped when the record framing is intact.

The client accepts `AE_AUTOSAVE=/path/to/game.aesnap` to replace one local save periodically, offline and in a network game. In a network game it saves only at the game's present, and not while a join's replay still checks the world. The network path of the windowed client's autosave has not been run; `ae-headless --connect --save` is the one the checks run. The offline client accepts `AE_LOAD_SNAPSHOT=/path/to/game.aesnap` to resume at startup. Rematches start fresh. Set `AE_SNAPSHOT_EVERY` in the client or `--snapshot-every` in headless recording to change the default 1800 ticks. Zero disables periodic saves. There is no save or load control in the HUD and no interactive rewind control.

Headless recordings group up to eight frames. The first frame stands alone. Each later frame stores either an independent compressed image or a smaller compressed delta against the first. Deltas retain complete metadata and XOR the occupied memory bytes with the base. The recorder retains one compressed base and reads its memory in chunks for XOR. File playback indexes frame offsets and reads the selected frame and at most one base on demand. The decoder checks the reconstructed bytes and skips a delta with a missing or damaged base.

Capture freezes the simulation on its thread for what only that thread can take: the copy of the occupied guest memory, the ECS store's and the heap's layout, a copy of the events, the check that each occupied byte has one owner, and the first step of each host system's save (`HostSystem::freeze`). A host system's first step returns its second, which gives the bytes on any thread; the default does all the encoding in the first step, and `host(nav)` encodes only its changing state there and leaves its flow fields and destination contexts, which nothing writes once built, to the second. Autosaves, network joins and replay recording run the second steps, the metadata's encoding, compression and checksumming on a worker. The offline client also writes the file on that worker and skips an interval if the previous save is still running. Recording waits for a pending frame at the next interval or at the end. The synchronous runtime API remains available.

## Late joins and rejoins

A client opts in with `--trust-images`. With it a player gives its world's image to those who join, and a client that comes with a new world to a game under way (a late spectator, or a player's client started again after a crash) takes one. The donor is the first player who opted in and is at the game's present, so player zero's own client can come back from player one's image. The relay asks a player whose own world began from an image only when no other can give one, and that client answers no until its replay has replaced the image: an unchecked image is not handed on. Use this only in a lobby whose players are all trusted: any of them can be the donor. A donor can expose private data and a receiver runs speculative guest code before the audit completes. An untrusted session should use the default command log.

The relay sends the log immediately. The donor captures at its next reported checkpoint. The recipient gives the image a two-second head start, then starts running the log, but holds its ticks while the image's chunks arrive (and for a second after the last one). A tick of a large world keeps the client from its connection long enough to stall the stream: before this rule the relay needed 30 s to hand a 16 MB image to a client on its own machine, against 0.2 to 0.4 s since. If local playback catches up first, it cancels the request. An image older than local playback is discarded.

One upload serves concurrent joins. The relay requests at most one capture per 30 seconds, reusing an agreed image during that interval. A busy donor replies immediately. After 30 seconds without progress, or when nobody is waiting, the relay cancels the upload. Each ordered 64 KiB chunk carries its request ID so late chunks cannot enter a newer upload, and chunks from anyone but the player asked are dropped. The image limit is 128 MiB. Oversize images and failed joins leave command playback available. A player can serve images after reconnecting.

On acceptance the client reports the image world's digest at the image's tick, which the relay compares like any other. The local world continues replaying the original bundles on a background thread. It checks the agreed digest at the donor tick. When it catches up, the client compares both worlds at the same tick and switches to the locally computed world, including its hidden guest memory. The client resets the render view on both switches. A mismatch stops the session. A matching digest cannot prove the donor's heap was identical. Switching removes remaining donor state from the simulation, but cannot undo speculative output or orders already sent.

If the game ends first, the replay gets one more second (everyone's end waits for this client's last digest). Then the client drops it, says `the game ended at tick N on the snapshot's world`, and reports the image world's last digest, as it reported every checkpoint since the join. A client leaving early also ends before the audit completes.

The relay's count of digest rounds that every player reported leaves out, for a player it handed an image, the rounds before the image's tick: that client never ran them in the foreground. A client that fell back to the log reports them as before.

The audit requires a second live world and enough CPU to catch up. It can lag until the match ends. The game's world comes first: the replay waits while that world has not reached the game's present, or while its next bundle has been due for more than 50 ms. `ae-headless --join-replay-hz N` holds it to N ticks a second, for the check of that case. The replay ticks with half the runtime's workers, rounded up. A thread pool is shared by every user of one width and admits one tick leader at a time, so at the foreground's width a replay running flat out kept the lock and the image's world stood still (14 ticks while the replay ran 3,644 in the first long check). This relies on the foreground ticking at the runtime's full width, as `ae-headless` and `ae-client` do. The replay's host systems still run their parallel sections on the foreground's pool. The donor still copies occupied memory and serializes hosts on its sim thread. The rate limit bounds how often a request can cause that work. No cost measurements have been made.

## Network saves and resume

`ae-headless --connect ... --save FILE` writes the world as the network game ended, and the client's `AE_AUTOSAVE` saves in a network game. Neither writes a world that is a player's image this client's replay never replaced; the headless client says `not written`. Any one player's save holds the whole game: worlds in sync differ only in their memory layout.

`ae-relay --resume FILE.aesnap` begins a game at the save's tick instead of 0. `--ticks` still names the game's last tick.

- Every client must pass `--trust-images`: it runs the relay operator's file, and there is no command log before the save to check it with. One without the flag is refused, as is one whose module, schema or game parameters differ from the save's.
- The relay sends each client the save before the game starts, and starts once every player has loaded it. A restore checks the world's digest against the save's header, and at a checkpoint tick each client reports it, so the first round compares the restored worlds.
- A client that comes later with a new world loads the save, then runs the bundles since. It gets no player's image: a join's replay would need the bundles from tick 0.
- The relay does not record such a game (`--record` with `--resume` is refused): a replay file has no place for a first world yet. A rematch begins at tick 0.

## Runtime contract

`Runtime::snapshot(&world)` and `Runtime::restore(&mut world, &bytes)` require one live world belonging to that runtime and unmetered execution. Snapshot at a successful tick boundary. In-tree game builds and the first snapshot operation on any runtime enforce the same rules as `ae-tool check-snapshot`. The check requires a shared imported memory and just two mutable globals, exported as `__stack_pointer` and `__tls_base`. It rejects memory growth, table mutation and data drops outside startup.

The AESNAP v3 prefix contains a version and a 128-bit XXH3 checksum (a replay delta is AEDIFF v2). The header is readable without decompressing the Zstandard body. Earlier formats are unsupported. Postcard encodes the header and metadata. The header includes module and schema hashes, tick, digest, game parameters, runtime config and arena layout. The body is the metadata, then each host system's state as a length and its raw bytes, then the memory; a restore hands each host system a slice of the body. Memory follows in address order, covering the module region and occupied pool runs. Free pages are omitted, and a restore leaves whatever the receiver has in them.

That adds a requirement on guests: a guest reads only memory it owns and has written. Peers that ran every tick hold the same old bytes in a freed page wherever their allocations ran in the same order, and a world restored from an image does not. Safe Rust keeps the rule (reading freed or uninitialised memory, or a free page through a raw address, needs `unsafe`), and the heap already hands pages out as uninitialised (`ae-heap` tells dlmalloc `allocates_zeros` is false). The engine does not enforce it: the guest shares one writable memory, and nothing stops a write to a page nobody owns. Not built: saving the free runs below the pool's top too (a larger image, not measured), or making free pages fault. File and decompressed body sizes are bounded at 512 MiB. Host plugins recreate shared values on load.

Navigation saves immutable job inputs, including pinned versions for fields and terrain repairs. On load it queues the work with the original IDs and publication ticks. Workers and the pending queue share immutable inputs. A flow field or a destination context is one allocation held by its cache and by every stage and slot routed through it. The save writes each once, in a table at its front, and the state holds indices into the table that follow who holds the same allocation (a key alone does not name one value: a stage may still use a value its cache dropped and built again). A load gives every holder the value it had. Ground versions and hierarchies are still written by value at each holder and reconnected when equal after decoding; separate versions can still duplicate individual pages.

In-place restore reuses the Wasmtime instances and memory. It stages new host and ECS state, checks allocator ownership and worker reservations, and checks the digest after application. After a late failure discard the runtime or restore a known good image. For a fresh join, `Runtime::join_snapshot` stages an independent runtime so a rejected image leaves tick zero available.

The receiver needs capacity for every saved instance, even with fewer active workers. Join and file loaders select at least the donor capacity. Extra workers receive fresh TLS and stacks. Capacity is limited to 64. Render streams are rebuilt and local visibility history starts over.

The separate ae_ecs repository’s optional `snapshot` feature provides store image capture, validation and unsafe rebinding for page-backed stores. Rebinding requires a fresh world with identical component registrations and valid live bytes for all restored types. Components with destructors, external entity sources and zero-sized singletons are unsupported.

## Large correctness check

The following long test is `#[ignore]`d and not part of CI. It starts two armies of 10,000, runs bots for 1,800 ticks, restores tick 900 in place, then compares each subsequent digest while replaying orders with four active workers instead of eight.

The `AE_LARGE_WRITE` environment variable selects an exchange file containing the tick-900 snapshot, subsequent commands and reference digests. Run the same test on another host with `AE_LARGE_READ` pointing at that file and `AE_SNAPSHOT_WASM` pointing at the donor WASM. The reader expands to 12 workers and checks each of 900 ticks.

For a separate loopback join check with 10,000 units per side, run `python3 tools/check_snapshots.py --large` with debug binaries. The donor uses four workers and the recipient uses eight. The default checks also cover:

- a donor reconnect, cached image rejection and a delayed checkpoint where the log wins;
- a rejoin: in a two-player Skirmish bot match of 200 units a side, player zero's client is killed and, 1.5 s later, a new one takes the seat from player one's image, adopts its replay, and the relay ends in sync with every round complete;
- a replay that cannot finish: the same with player one, its replay held to five ticks a second, so the game ends on the image's world, says so, and `--save` writes nothing;
- a resume: a two-player network game saved at tick 60, then another begun from the save with a refused client (no `--trust-images`) and a late spectator, all ending on the digest of one uninterrupted 150-tick run.

For a join late into a long match, build `ae-headless` and `ae-relay` in release and run `python3 tools/check_snapshots.py --long`. It runs only this check: a 10,800-tick match of 10,000 units per side, with a recipient that connects after the agreed checkpoint at tick 3,600. It requires that the image's world reaches live play while the replay still runs, that the replay is adopted before the last checkpoint, and that both clients end on the same digest.

One run on 2026-12-19 (x86, 24 CPUs, loopback, donor four workers, recipient eight, with other work on the machine, so the ticks below are not a benchmark): the image was taken at tick 3,630 and was 14,293,819 bytes compressed; the image's world was live at tick 3,710; the replay was adopted at tick 7,185, about two minutes after the join.

In that run the replay covered 7,185 ticks while the match played 3,555, about twice real time, so the handoff came near twice the join tick. Both clients ran on one machine, where the placement policy gives two processes the same cores (`ae_threads::place`, `cores`), which lowered that rate: a client alone on a machine replays at 3.3 to 3.6 times real time (next section). The replay's pool is also not kept off the foreground's CPUs: only the pool of the sim's own width is given cores of its own.

## Measured between two machines

On 2026-12-19, release builds, Skirmish with 10,000 units a side and both bots, 10,800 ticks a match. One machine is x86 (24 CPUs, `PC` below), the other a DGX Spark (arm64, 10 fast and 10 efficient cores). The relay ran on the Spark; the PC was on Wi-Fi (a 24 MB copy took 2.3 s either way, round trip 1 to 6 ms). Both machines ran nothing else. Each row is one join, so these are single readings, not medians.

| Donor to joiner | Image tick | Image | Capture on the donor's sim thread | Encode | Donor to relay | Relay to joiner | Restore | Live after connecting | Replay adopted |
|---|---|---|---|---|---|---|---|---|---|
| PC to Spark | 1,830 | 20.0 MB | 376 ms | 145 ms | 2.2 s | 0.17 s | 429 ms | 4.9 s | no (see below) |
| PC to Spark | 7,230 | 33.6 MB | 669 ms | 226 ms | 3.1 s | 0.32 s | 687 ms | 6.8 s | no (see below) |
| Spark to PC | 1,830 | 19.4 MB | 242 ms | 115 ms | 0.29 s | 2.0 s | 527 ms | 4.9 s | tick 2,820, 33.5 s after connecting |
| Spark to PC | 7,230 | 31.8 MB | 417 ms | 163 ms | 0.52 s | 5.0 s | 845 ms | 9.5 s | tick 10,257, 101.3 s |
| PC to Spark (a killed player's client, `AE_PLACE=off`) | 2,460 | 22.8 MB | 439 ms | 201 ms | 2.1 s | 0.25 s | 491 ms | 5.1 s | tick 3,536, 36.6 s |
| Spark to PC (a killed player's client) | 7,830 | 28.6 MB | 417 ms | 156 ms | 0.43 s | 3.6 s | 877 ms | 7.5 s | no: at tick 10,320 of 10,800 when the game ended |

- **Sync.** Five matches of 10,800 ticks (three with both players on the PC and the Spark joining twice, one the other way round, one with a player on each machine whose clients were each killed and started again): every one compared 360 of 360 digest rounds, in sync, with equal final digests. The image came from an x86 world to an ARM one and back, between different worker counts (6, 8 and 12).
- **Resume.** The save a rejoined Spark client wrote at tick 10,800 (14.1 MB) began a match of 3,600 more ticks with a player on each machine and a spectator that came 1,800 ticks later: 121 of 121 rounds, in sync, equal final digests. Receiving and restoring took 1.7 s and 0.5 s on the PC, 0.16 s and 0.35 s on the Spark.
- **Time to play.** The image's world was at the game's present 4.9 to 9.5 s after the client connected. Most of it is waiting: up to a second for the donor's next checkpoint, then capture, encode and the two hops.
- **The donor's stall.** The capture stopped the donor's sim for 0.24 to 0.67 s (7 to 20 ticks), about 20 ms per MB of image. The other players go on; the donor catches up. These matches ran before the capture was changed; the table's image sizes, capture, encode and restore times are of that code. The next section has the same joins with the new one: 33 to 45 ms.
- **The swap** to the replayed world took 13 to 34 ms on the sim thread.
- **The replay's rate.** Alone on a machine it ran at 95 to 110 ticks a second, so a join is checked before the match ends if it comes in the first 70% of it. On the Spark with the default placement it ran at 23 ticks a second, below real time, and no join was ever checked: sim pools of any width go to the ten fast cores there, so the game's eight threads and the replay's four share them. With `AE_PLACE=off` it ran at 110.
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

All six matches compared 90 of 90 digest rounds in sync, and each joiner ended on the players' digest after 870 ticks on the image's world. By the game's end the join's replay had reached ticks 1,992, 2,041 and 1,356 before and 2,067, 1,913 and 1,650 after: the change does not touch its rate.

Between the two machines again, with the new build (same conditions as the table of the section above, relay on the Spark, one match a direction with two joins, single readings):

| Donor to joiner | Image tick | Image | Capture on the donor's sim thread | Encode | Donor to relay | Relay to joiner | Restore | Live after connecting | Replay adopted |
|---|---|---|---|---|---|---|---|---|---|
| PC to Spark | 1,830 | 8.9 MB | 42 ms | 90 ms | 2.8 s | 0.08 s | 179 ms | 5.1 s | no (the Spark's placement, as above) |
| PC to Spark | 7,230 | 12.1 MB | 39 ms | 122 ms | 1.0 s | 0.09 s | 179 ms | 2.5 s | no |
| Spark to PC | 1,830 | 8.5 MB | 45 ms | 81 ms | 0.15 s | 1.1 s | 160 ms | 2.6 s | tick 2,789, 32.4 s after connecting |
| Spark to PC | 7,230 | 11.5 MB | 33 ms | 95 ms | 0.17 s | 1.4 s | 195 ms | 3.0 s | tick 10,267, 101.6 s |

- Both matches, and a third below: 360 of 360 digest rounds, in sync, equal final digests.
- The first PC-to-Spark upload took 2.8 s for 8.9 MB where the second took 1.0 s for 12.1 MB: the Wi-Fi link, not the image.
- The Spark-to-PC match was run twice. In the first run the PC's replay was adopted at tick 6,072, 141.9 s after connecting, having waited 44.1 s for the game's world (0.3 s in the run of the table, whose times match the earlier table's 33.5 s and 101.3 s). Another build was running on the PC that half hour; a sample of the PC's processes during the second run shows it (compilers and another client), though lighter. So a busy joiner delays the check, as designed: the game's world comes first.

Two things were wrong, and neither was the copy:

- **Nav wrote each shared value at every holder.** The same battle recorded offline (deterministic, tick 1,830) had 57.6 MB of slots repeating fields whose cache was 17.1 MB. Written once, nav's save there went from about 78.7 MB to 21.7 MB, and the recording with one keyframe from 25.3 MB to 14.7 MB, with the same final digest. (That battle is not the network match of the table: its bots order without a network between them, and it held more fields at that tick, so its 21.7 MB and the table's 13.3 MB are two different worlds.)
- **Encoding ran on the sim thread, and nav's bytes went through it three times.** They were encoded, wrapped in a second postcard value by its host system, then placed inside the metadata's postcard value, which writes a byte string one byte at a time. Host states are now raw bytes after the metadata, and every encoding runs on the worker.

What is left on the sim thread is the copy (20 to 28 ms for 95 MB with the new build, on either machine) and nav's changing state (9 to 15 ms): 33 to 46 ms in all, so still about one 33 ms tick or a little more. Not built: a copy that does not stop the sim (copy-on-write pages, or copying only what changed since the last image).

```sh
systemd-run --user --scope -p MemoryMax=10G env CARGO_BUILD_JOBS=8 cargo test --release -p ae_services --test skirmish -- --ignored --exact snapshot_large_bot_battle
```
