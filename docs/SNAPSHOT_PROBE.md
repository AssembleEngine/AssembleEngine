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

The loaded run advances eight additional ticks. A seek loads the nearest keyframe at or before the selected tick, replays commands to that tick, then continues to the end. Verification after a seek checks subsequent checkpoints. Omit `--seek` to verify the entire log from the beginning. Replay records retain all commands even if snapshot creation fails. A damaged keyframe payload can be skipped when the record framing is intact.

The offline client accepts `AE_AUTOSAVE=/path/to/game.aesnap` to replace one local save periodically and `AE_LOAD_SNAPSHOT=/path/to/game.aesnap` to resume at startup. Rematches start fresh. Set `AE_SNAPSHOT_EVERY` in the offline client or `--snapshot-every` in headless recording to change the default 1800 ticks. Zero disables periodic saves. Snapshots run synchronously. There is no interactive rewind control.

## Late joins

Set `AE_TRUST_PLAYER_ZERO=1` on the producer and recipients to opt in. Player zero publishes at digest checkpoints divisible by the interval. The client uses 1800 ticks. For headless donors use `--snapshot-every` with a multiple of 30. The relay offers the latest complete image when its digest agrees with the checkpoint. A new connection starting at tick zero acknowledges the accepted tick or requests the full log. Existing connections can catch up from their current tick.

The relay transports up to 128 MiB per image in ordered 64 KiB chunks. Larger images require log catch-up. The checksum detects corruption. Neither it nor the world digest authenticates hidden state. There is no background replay audit. Leave the option unset for untrusted sessions.

## Runtime contract

`Runtime::snapshot(&world)` and `Runtime::restore(&mut world, &bytes)` require one live world belonging to that runtime and unmetered execution. Snapshot at a successful tick boundary. The linked guest must pass `ae-tool check-snapshot`. The check requires a shared imported memory and just two mutable globals, exported as `__stack_pointer` and `__tls_base`. It rejects memory growth, table mutation and data drops outside startup.

The AESNAP v1 prefix contains a version and a 128-bit XXH3 checksum. Postcard encodes the header and metadata. The header includes module and schema hashes, tick, digest, game parameters, runtime config and arena layout. Memory follows in address order, covering the module region and occupied pool runs. Free pages are omitted. The uncompressed file limit is 512 MiB. Host plugins recreate shared values on load. Nav waits for pending job results and keeps their original publication ticks.

In-place restore reuses the Wasmtime instances and memory. It stages new host and ECS state, checks allocator ownership and worker reservations, and checks the digest after application. After a late failure discard the runtime or restore a known good image. For a fresh join, `Runtime::join_snapshot` stages an independent runtime so a rejected image leaves tick zero available.

The receiver needs capacity for every saved instance, even with fewer active workers. Join and file loaders select at least the donor capacity. Extra workers receive fresh TLS and stacks. Capacity is limited to 64. Render streams are rebuilt and local visibility history starts over.

The separate ae_ecs repository provides store image capture, validation and unsafe rebinding for page-backed stores. Rebinding requires a fresh world with identical component registrations and valid live bytes for all restored types. Components with destructors, external entity sources and zero-sized singletons are unsupported.
