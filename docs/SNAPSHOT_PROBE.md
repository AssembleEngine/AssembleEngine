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

The offline client accepts `AE_AUTOSAVE=/path/to/game.aesnap` to replace one local save periodically and `AE_LOAD_SNAPSHOT=/path/to/game.aesnap` to resume at startup. Rematches start fresh. Set `AE_SNAPSHOT_EVERY` in the offline client or `--snapshot-every` in headless recording to change the default 1800 ticks. Zero disables periodic saves. There is no interactive rewind control.

Headless recordings group up to eight frames. The first frame stands alone. Each later frame stores either an independent compressed image or a smaller compressed delta against the first. Deltas retain complete metadata and XOR the occupied memory bytes with the base. The recorder retains one compressed base and reads its memory in chunks for XOR. File playback indexes frame offsets and reads the selected frame and at most one base on demand. The decoder checks the reconstructed bytes and skips a delta with a missing or damaged base.

Capture freezes the simulation on its thread, including host serialization and the guest memory copy. Autosaves, network joins and replay recording move compression and checksumming to a worker. The offline client also writes the file on that worker and skips an interval if the previous save is still running. Recording waits for a pending frame at the next interval or at the end. The synchronous runtime API remains available.

## Late joins

Both player zero and the joining client must opt in with `--trust-player-zero`. Use this only with a trusted producer. A donor can expose private data and a receiver runs speculative guest code before the audit completes. An untrusted session should use the default command log.

The relay sends the log immediately. The donor captures at its next reported checkpoint. The recipient gives the image a two-second head start, then starts running the log. If local playback catches up first, it cancels the request. An image older than local playback is discarded.

One upload serves concurrent joins. The relay requests at most one capture per 30 seconds, reusing an agreed image during that interval. A busy donor replies immediately. After 30 seconds without progress, or when nobody is waiting, the relay cancels the upload. Each ordered 64 KiB chunk carries its request ID so late chunks cannot enter a newer upload. The image limit is 128 MiB. Oversize images and failed joins leave command playback available. Player zero can serve images after reconnecting.

On acceptance, the local world continues replaying the original bundles on a background thread. It checks the agreed digest at the donor tick. When it catches up, the client compares both worlds at the same tick and switches to the locally computed world, including its hidden guest memory. The client resets the render view on both switches. A mismatch stops the session. A matching digest cannot prove the donor's heap was identical. Switching removes remaining donor state from the simulation, but cannot undo speculative output or orders already sent. A client leaving early can end before the audit completes.

The audit requires a second live world and enough CPU to catch up. It can lag until the match ends. The donor still copies occupied memory and serializes hosts on its sim thread. The rate limit bounds how often a request can cause that work. No cost measurements have been made.

## Runtime contract

`Runtime::snapshot(&world)` and `Runtime::restore(&mut world, &bytes)` require one live world belonging to that runtime and unmetered execution. Snapshot at a successful tick boundary. In-tree game builds and the first snapshot operation on any runtime enforce the same rules as `ae-tool check-snapshot`. The check requires a shared imported memory and just two mutable globals, exported as `__stack_pointer` and `__tls_base`. It rejects memory growth, table mutation and data drops outside startup.

The AESNAP v2 prefix contains a version and a 128-bit XXH3 checksum. The header is readable without decompressing the Zstandard body. Earlier experimental formats are unsupported. Postcard encodes the header and metadata. The header includes module and schema hashes, tick, digest, game parameters, runtime config and arena layout. Memory follows in address order, covering the module region and occupied pool runs. Free pages are omitted. File and decompressed body sizes are bounded at 512 MiB. Host plugins recreate shared values on load.

Navigation saves immutable job inputs, including pinned versions for fields and terrain repairs. On load it queues the work with the original IDs and publication ticks. Workers and the pending queue share immutable inputs. Restoration reconnects equal ground versions, flow fields and destination contexts after decoding. Separate versions can still duplicate individual pages. The encoder serializes shared values by value, so peak memory can exceed steady-state memory.

In-place restore reuses the Wasmtime instances and memory. It stages new host and ECS state, checks allocator ownership and worker reservations, and checks the digest after application. After a late failure discard the runtime or restore a known good image. For a fresh join, `Runtime::join_snapshot` stages an independent runtime so a rejected image leaves tick zero available.

The receiver needs capacity for every saved instance, even with fewer active workers. Join and file loaders select at least the donor capacity. Extra workers receive fresh TLS and stacks. Capacity is limited to 64. Render streams are rebuilt and local visibility history starts over.

The separate ae_ecs repository’s optional `snapshot` feature provides store image capture, validation and unsafe rebinding for page-backed stores. Rebinding requires a fresh world with identical component registrations and valid live bytes for all restored types. Components with destructors, external entity sources and zero-sized singletons are unsupported.

## Large correctness check

Linux x64 CI also runs the following long test. It starts two armies of 10,000, runs bots for 1,800 ticks, restores tick 900 in place, then compares each subsequent digest while replaying orders with four active workers instead of eight.

The `AE_LARGE_WRITE` environment variable selects an exchange file containing the tick-900 snapshot, subsequent commands and reference digests. Run the same test on another host with `AE_LARGE_READ` pointing at that file and `AE_SNAPSHOT_WASM` pointing at the donor WASM. The reader expands to 12 workers and checks each of 900 ticks.

For a separate loopback join check with 10,000 units per side, run `python3 tools/check_snapshots.py --large` with debug binaries. The donor uses four workers and the recipient uses eight. The default checks also cover a donor reconnect, cached image rejection and a delayed checkpoint where the log wins.

```sh
systemd-run --user --scope -p MemoryMax=10G env CARGO_BUILD_JOBS=8 cargo test --release -p ae_services --test skirmish -- --ignored --exact snapshot_large_bot_battle
```
