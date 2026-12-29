# ae_ecs: replacing flecs

`ae_ecs` is our own archetype ECS (formerly `recs`). It replaced flecs as the sim's storage on
2026-11-30 and also holds the render world a client module reads. This document records what is in
place, the decisions taken, and the scope of the remaining work. It was first collected on
2026-11-30 by reading both code bases; items marked **verify** have not been proven by running code.

## In place

- **The sim runs on `ae_ecs`.** The flecs wrapper crate is now `crates/ae_store`; its `backend`
  module is one `ae_ecs` World with one store per engine world, behind the same engine types
  (`EntityId`, `ComponentId`, `Access`, `Term`, chunks of column pointers). Component ids are the
  schema's stable ids: `name_id` of the type name for every type, engine types included (see
  Component ids). `ae_sim` no longer calls flecs.
- **Columns come from one page pool** (2026-12-01). Each world takes its columns' pages from the
  runtime's `ae_ecs::PagePool` (4 KiB pages), which every world of the runtime shares; a world gives
  its pages back when dropped. Entity columns stay on the host heap (`ae_ecs::EntityColumns::Heap`),
  so a guest can write only component data, as with flecs. The process-wide flecs arena is gone, and
  so are the limits of one runtime per process and one live world per runtime.
- **Paged columns** (2026-12-01). `ae_ecs` columns are lists of pages of the same rows in every
  column of a world: 1024 rows (`ae_store::backend::PAGE_ROWS`). `RuntimeConfig::range_rows` must
  divide it, so no work range crosses a page and the ranges, and so the digests, are unchanged.
- **Interpolated components** (2026-12-01). `#[component(interpolated)]`
  (`ae_abi::COMPONENT_INTERPOLATED`) gives a component a `<Name>.prev` shadow (`ae_ecs` shadow
  pairs): every row with the component has it, a new row's starts at the component's value, and the
  runtime copies every component into its shadow at the start of each tick
  (`snapshot_shadows`). Shadows are derived, so they are outside the digest and saves. The sandbox's
  `Position` is interpolated (`ae_sim --test sandbox`). Guests cannot reset a shadow after a snap
  yet (`ae_ecs`'s `sync_shadow` has no import).
- **One pool for everything past the module's part** (2026-12-01). The runtime creates the guest
  memory at `RuntimeConfig::memory_pages` (16,384 pages = 1 GiB by default), growable to
  `max_memory_pages` (65,536 = 4 GiB). The module's part comes first, up to `module_pages` (256 =
  16 MiB: static data, stack, and a small region for wasi-libc's own malloc through `ae-sdk`'s
  `sbrk`); one page pool takes the rest, up to one page below the maximum: the guest heap, event
  staging, script slots, worker stacks and TLS, per-worker scratch, and every world's columns. The
  pool grows the memory as its top rises; no sim module contains `memory.grow`. Sim guests link
  with `--max-memory=4294967296`. Digests unchanged.
- **The guest heap is dlmalloc on pool pages** (2026-12-01). `ae-sdk` installs the sim module's
  global allocator (`ae_sdk::heap`): the `dlmalloc` crate over pages it takes from the pool
  (`env.ae_pages_alloc`) and gives back (`env.ae_pages_free`), behind one lock; a coroutine poll's
  bump arena is part of it (`ScriptAlloc` is gone). The host records the pages the heap holds
  (`ae_sim::imports::GuestPages`) and traps on any other free. There is no cap by default: the heap
  and the columns share the pool first come, first served; `RuntimeConfig::guest_heap_limit` caps
  the heap's pages (`ae_sim --test traps`).
- **Trap errors say why** (2026-12-01): a trapping system's error names it and carries what the
  guest wrote to stdout or stderr (the host's `fd_write` keeps up to 4 KiB per call), so a panic's
  or a failed allocation's message reaches the tick error (`ae_sim --test traps`). Guests see an
  empty environment (`environ_get`), which Rust's panic hook reads first.
- **Digests re-pinned** (signed off): `ae_sim --test sandbox`, `--test parallel_commands`,
  `ae_services --test skirmish` (the bot match: winner 0 at tick 10,656) and `ae-headless --test
  packages`. Each is still the same at every worker count, and sandbox and parallel_commands give
  the same digests in release.
- **flecs is gone** (2026-12-01): `vendor/` keeps only RmlUi; `ae_store::flecs_backend`, its
  `column_arena` test and the `flecs_columns` spike are deleted. The structural bench
  (`ae_bench`'s `ecs_structural`) runs on `ae_store::backend` over a reserved page pool; the
  committed `bench/results/baseline/ecs-structural.json` is still flecs's; the `bench-diff`
  against it (2026-12-02) compares the two backends: `populate` −54%, `apply_tick_commands`
  −16%, `chunks` 8 → 52.
- `ae_ecs` is a separate git repository, `AssembleEngine/ae_ecs` on GitHub (public), a submodule
  of this one at `ae_ecs/` (since 2026-12-03; CI checks out submodules); the engine takes it as a
  path dependency (root `Cargo.toml`, with `ae_ecs` in `exclude`). Commits made in `ae_ecs/` are
  pushed to its `origin`, then the submodule pointer is committed here. The engine needs `ae_ecs` with page sources, paged-only
  columns and shadow pairs (`da2344d`, 2026-12-01).
- It is formatted like the engine (`ae_ecs/rustfmt.toml`: `max_width = 120`,
  `style_edition = "2024"`; `ae_ecs` itself stays on edition 2021). `tools/fmt.sh` does not look at
  `ae_ecs/`. Its tests (114) and clippy pass.

## Decisions taken

- **Digests change.** Every pinned digest may change with the switch (signed off 2026-11-30).
- **No manual component ids.** The `0xAE00_…` ids went away during the migration (see Component
  ids).
- **No submodule** until `ae_ecs` has an upstream repository.
- **One store in the sim.** Each sim world uses a single `ae_ecs` store. Several stores are for a
  separate `ae_ecs` instance that is to replace UnitStreamer.
- **The guest never grows the sim's memory.** Its address space is reserved up front (wasmtime
  reserves a shared memory's whole maximum); the memory starts at 1 GiB, not at its maximum, so
  Windows commits 1 GiB per runtime and not 4 GiB, and only the host's page pool grows it.
- **One page allocator per linear memory** (2026-12-01), shared by the guest heap, the host's
  ranges and every world's columns: no fixed regions.
- **No result depends on an address** (2026-12-01). Column and heap addresses depend on what took
  pages before (guests allocate inside parallel systems), so deterministic column addresses were
  dropped. `RuntimeConfig::pool_skew_pages` (hidden) shifts every pool address;
  `ae_sim --test sandbox` gets the pinned digest with it.
- **Rows per page are the world's** (2026-12-01): no vector columns and no per-component page
  sizes in `ae_ecs`, 1024 rows by default.

## Name collision (resolved)

`crates/ae_ecs` was the flecs wrapper; it is now `crates/ae_store` (`ae_store`), so the package name
`ae_ecs` is the library's. The engine takes `ae_ecs` as a path dependency on the `ae_ecs/` submodule.

## Memory: ae_ecs columns in the guest's linear memory

This is the main design question of the switch: where `ae_ecs` columns go in a sim module's linear
memory, next to the guest's own heap.

### The linear memory before (until 2026-12-01)

Sim guests (`wasm32-wasip1-threads`) imported a shared `env.memory`, declared `17 16384 shared`: 17
initial pages and a maximum of 16,384 pages (1 GiB), the Rust target's default. In address order:

```text
0                                   memory.grow claims, in this order                   maximum
├─ static data, stack ─┬─ guest heap ─┬─ column arena ─┬─ events ─┬─ script slots ─┬─ guest heap ─┤
   (instance 0)          (initial)      arena_pages      event_     (if declared)     (growth)
                                        4,096 = 256 MiB  pages 64
```

- wasmtime 51 backs a shared memory with an `mmap` reservation of its whole range. On Linux and
  macOS, growing makes pages accessible (`mprotect`), and a page takes physical memory on its first
  touch. On Windows, growing commits the pages (`VirtualAlloc(MEM_COMMIT)`): commit charge at once,
  physical memory still on first touch.
- Instance 0 runs the module's constructors. Then `after_heap_owner` (`ae_wasm`) claims the host's
  ranges with `memory.grow` (`claim_pages`), before anything else allocates.
- The guest heap is wasi-libc's malloc, behind a lock. It takes memory through `sbrk`, which calls
  `memory.grow`, so it grows the memory past the host's ranges and copes with the gaps. Worker
  stacks, TLS blocks and each worker's scratch buffers come from it, through instance 0's `malloc`.
- Guests allocate inside parallel systems and grow the memory from several instances at once
  (`games/alloc`). Guest heap addresses therefore depend on timing, and `games/alloc` does not hash
  them for that reason.
- Column offsets are reproducible: the arena is claimed at a fixed point and its allocator is
  deterministic.
- All worlds of a runtime share the arena, because flecs' column hook is process-wide.
- A full arena panics the host (`column_malloc` asserts).

### What ae_ecs expects

- One `MemoryBlock` per `World`. All stores of the world allocate from it through one buddy
  allocator. Its bookkeeping stays on the host heap.
- The block is one contiguous range that grows only at its end, through `MemoryBlock::resize`. Its
  base never moves. When `resize` fails, `ae_ecs` panics.

### The design (in place since 2026-12-01)

The memory's address space is reserved at its maximum (4 GiB); it starts at 1 GiB and only the
host grows it. Past the module's part, one page pool hands out 4 KiB pages to every user.

```text
0 ─ static data, stack ─ libc's sbrk region ─┬─ page pool ───────────────────────────────────┬─ last page
    (initial memory)     (wasi-libc's own      module_pages  guest heap (dlmalloc), event staging,  (unused)
                          malloc)              (16 MiB)      script slots, stacks, TLS, scratch,
                                                             every world's columns; first fit or
                                                             the top, which grows the memory
                                       memory_pages (1 GiB) at creation, max_memory_pages (4 GiB) at most
```

1. **One store per sim World.** The sim uses a single `ae_ecs` store; each engine `World` is one
   `ae_ecs` World with one store, so a new engine world starts fresh (ids, archetype order) with
   no reset. Components are registered and queries created per world, as now.
2. **Worlds share the pool** (done). `ae_store::backend::World::new` takes a `PageSource` (the
   runtime's `Arc<PagePool>`), so several worlds of one runtime may live at once; each gives its
   pages back when dropped.
3. **The memory starts at 1 GiB and only the pool grows it** (done:
   `SimModule::new_memory_pages`, `RuntimeConfig::memory_pages` = 16,384 pages and
   `max_memory_pages` = 65,536 = 4 GiB, the wasm32 limit, by default). The pool calls its `Grow`
   hook before its top passes the memory's end, and the runtime grows the shared memory there; a
   grow past the maximum fails the allocation (`OutOfMemory` for a column, a null pointer for the
   heap). `ae_sim --test sandbox` runs the pinned world on a memory that starts with the module's
   part only (same digest). `claim_pages` and `new_memory` (growable, as the module declares) stay
   for modules without the SDK (`parallel_commands`' guest, the spikes). The last page stays
   unused: a column ending at 4 GiB would have a one-past-the-end address that wraps to 0.
   - The size must fit the module's declared maximum, so sim guests link with
     `--max-memory=4294967296` (`cargo:rustc-link-arg` in the guests' `build.rs`).
   - Untouched pages cost no physical memory on Linux and macOS (**verify** at scale, with the
     user's consent: CLAUDE.md).
   - Offsets above `0x8000_0000` (checked): guest code loads, stores, slices and compares pointers
     at `0x8000_0000`, `0x9000_0000` and `0xFFFF_FFF0` correctly. On the host, every import takes
     guest offsets as `u32` (zero-extended); `ae_abi` has no signed offsets.
4. **The guest heap takes pool pages** (done). `ae-sdk` installs `ae_sdk::heap::Heap` as the
   global allocator on `target_os = "wasi"`: `dlmalloc` (0.2.14, the allocator of Rust's
   `wasm32-unknown-unknown` std; the `ae-heap` crate, which client modules use too), whose system allocator calls `env.ae_pages_alloc(bytes) -> addr`
   (0 for none) and `env.ae_pages_free(addr, bytes)`. dlmalloc copes with segments anywhere,
   merges adjacent ones, and gives back free segments and the free tail of the top one.
   - The host side (`GuestPages`) keeps a bit per pool page the heap holds: a free of pages it does
     not hold, or of partial pages, traps with a message, so a guest cannot free a column's pages.
   - One lock for every instance: a waiting instance spins 32 times, then yields
     (`sched_yield`). `ae_sim --test guest_alloc`: 24 million waits at 8 workers, as with
     wasi-libc's lock before (23 million).
   - A module must import `env.ae_pages_alloc` (built against `ae-sdk`), or it is refused at load.
   - wasi-libc's own malloc stays for libc's needs and the host's small `malloc` calls (modules
     without `alloc` in `InstanceSetBuilder`), in the module's part through `ae-sdk`'s `sbrk`
     (`env.ae_sbrk`, `GuestHeap`).
   - `Runtime::heap_bytes` is the pages the heap holds. `ae_sim --test traps` takes 1 GiB from a
     memory that started at 64 MiB and checks the heap holds under 16 MiB after freeing it.

   Out of memory, an allocation in a Rust guest traps, and the system call fails: the tick error
   reads ``tick T, layer L: system `name` trapped: memory allocation of N bytes failed`` and the
   wasm backtrace (`ae_sim --test traps`, with a 1 GiB memory and with `guest_heap_limit`).
5. **Columns are pages** (done). A column page of half a pool page or more takes whole pages;
   smaller ones share a page buddy-style, and a page goes back to the pool once nothing is in it.
6. **Returning pages.** Freed pages go back to the pool, but the memory keeps its size and the pages
   their physical memory. The engine can return them with `madvise(MADV_DONTNEED)`; they read as
   zero afterwards. On Windows a decommitted page faults instead of reading zero, so the
   counterpart is `MEM_RESET` or `DiscardVirtualMemory`, not `MEM_DECOMMIT`.
7. **A full pool does not crash the host** (done). `ae_ecs`'s `try_spawn_bytes`, `try_set_bytes`
   and `try_remove_by_id` return `OutOfMemory` when a column cannot grow, before any row, entity
   id or location changes; the backend passes it on as an error, and applying the tick's commands
   fails with it, as for other guest misuse.
8. **Entity columns** stay on the host heap (done: `ae_ecs::EntityColumns::Heap`), so a guest can
   write only component data and cannot corrupt the store's entity index.
9. **Bounds check** (done): `work.rs` checks every column pointer against the pool.

**Windows.** wasmtime 51 offers no custom backing for a shared memory (`SharedMemory::new` always
builds its own `mmap` memory), and on Windows the accessible part is committed: 1 GiB of commit
charge per runtime at creation (`memory_pages`), more as the pool grows it, though physical
memory still comes on first touch. Commit on page fault there would need a wasmtime change.

Considered, not taken:

- **wasi-libc's malloc over a pool-backed `sbrk`.** No new dependency, but dlmalloc's C recovery
  path assumes a second `sbrk` extends the first contiguously, which the pool cannot promise, and
  it never gives pages back.
- **A cap on the guest heap by default.** It would undo the shared pool's point; a leak instead
  starves the columns, whose allocation then fails with `OutOfMemory`.

### The render world (built 2026-12-01, Skirmish on it since 2026-12-02)

- **R, M and W stores** replacing UnitStreamer (`ae_ecs/docs/assemble-engine-design.md`):
  - *Memory.* Client modules build for `wasm32-wasip1-threads` and import a shared memory the
    host makes, laid out as the sim's (`ae_wasm::guest::GuestSpace`): the module's part, then one
    page pool for the module's heap (`ae-heap`; no `memory.grow` in the module) and the render
    world's columns, growable from any thread. A private memory did not work (the module's
    allocator grows it too, only the render thread's store can, and host slices would alias
    W), and a shared one does not link on `wasm32-unknown-unknown` (no atomics in its std).
  - *The world* (`ae_store::render`): one `ae_ecs` world, three stores, entity columns in the
    pool. Its one `Writer` clears W, copies rows in by component set and publishes (W ⇄ M,
    stamped with tick and time); its one `Reader` takes the newest frame (R ⇄ M). Neither
    waits on the other's work. Guest-chosen rows never panic the writer (`ae_ecs`'s
    `try_reserve` / `try_commit`). `ae_store --test render`: rotation, bad rows, and 400 frames
    against a reader that only ever sees whole ones. Since 2026-12-29 a fourth store, A, is for work
    ahead of the reader (`Ahead`): with a worker the newest frame goes M → A, and the reader takes it
    from there (R ⇄ A) once the work on it is done. The worker takes the next only after the reader took
    this one, so no work is dropped. The writer and the reader still wait for nobody.
  - *The sim's stream system* (`#[system(stream, read(..))]`, `MODE_STREAM`):
    `Runtime::stream(world, observer, workers, frame)` runs its ranges on the workers between ticks and replays what it
    asks into W: `Run::stream_view` (a level per row of the current range; the SDK picks the
    components their view classes show and the engine copies them, see below) and
    `ae_sdk::StreamRow` (a row it
    makes up: a ghost); `Run::observer` is the host's
    choice. It cannot reach the sim: read terms and gets only, no events or cadence, commands or
    events from it are an error, and it is outside the schedule, so other systems keep their
    positions. `ae_sim --test stream`: the pinned sandbox digest with streaming off, for one and
    for two observers; observer 0's frame equals the sim's rows and shadows, observer 1 gets
    healthy units in sight and the rest on radar only (rounded positions and shadows, no
    health), and no `never` component reaches a frame.
  - *View classes decide the copy; the engine only copies* (2026-12-02). The engine gives a
    stream system its range's archetype table (`RunDesc::stream_table`: every column's id, its
    offset in the sim's memory, its size and the view class the module declared, shadows
    included) and runs one batch per call (`ae_stream_submit`, `ae_abi::stream`):
    reservations (a component set and a row count each) and copies (`{reservation, column,
    dst_row, rows, src}`, the column an index into the set or the entity ids). It reserves,
    checks that every row of every reserved column and of the ids is written once and that
    every source lies in the sim's memory, copies (`memcpy`, split at page ends) and commits
    (ids non-zero, unique, below 2^20); a bad batch is an error and shows nothing. The check runs
    inside the call, which also keeps the ids and the system's own values, as the next range
    reuses them; the sim's columns are copied once every range ran, on the workers, into one
    reservation per component set, by system and range, so the frame is the same at any worker
    count (`ae_sim::stream`). A system that takes a channel's turn is `#[system(stream, serial)]`. Everything else is game code, `ae-sdk`'s `stream` module: the levels
    (`ae_sdk::level`: `OWN`, `SIGHT`, `RADAR`, `HIDDEN`), the class table (`shows`: own rows
    everything but `never`, in sight `always`, `los`, `ghost`, `radar`, radar-only `always` plus
    the degraded `radar` values; a shadow takes its component's class), and
    `Run::stream_view`, which turns a range's levels into one batch (one reservation per level,
    one copy per run and column, degraded values as one copy). A game can build its own
    `ae_sdk::stream::Batch` instead. A stream system with no query terms gets a table of the world's
    singletons instead of an archetype's, and `Run::stream_singles` sends the `always` ones
    (`ae_stream_single`); `Run::stream_single` sends one the system made. The render archetype is keyed by the copied component set,
    so sim archetypes that copy the same set share it (every blip is `Position`,
    `Position.prev`, `Team`). `Run::stream_rows` and its hand-written component lists are
    gone. The classes were
    reviewed: the nav service's state (`NavAgent`, `NavMode`), `Sensor`, `Def`, `Weapon`,
    `Armor`, `WeaponCooldown` and `RotationSnap` are `never` now.
  - *The module reads R* (`ae_world` imports: `acquire`, `query`, `chunks`, offsets into its
    own memory; `ae-render-sdk`'s `world`). `SceneWasm::attach_render_world` makes the world
    over the module's pool and returns the writer. `ae_render --test scene`'s non-GPU test: the
    scene test module sums a component over R.

  - *Skirmish on it* (2026-12-02): its stream system (`view_rows` since the view-class copy) decides what each allyteam sees
    (`games/skirmish/src/view.rs`; from the `Visibility` singleton `host(sensors)` keeps); the
    client module reads R for its units and its HUD (`client/skirmish/src/feed.rs`), with
    `Layers` and the custom bone rows (`BoneId`, `BoneAnim`, each linked to its unit) for the
    poses (docs/animation.md); `ae-client` hands the module load's writer to the
    sim thread through `ae_render::units::RenderLink`. `UnitFeed` is gone; render contract 6
    (the frame header carries the tick's length and the observer), UI ABI 6. The old copy
    layer (`ae_view`, `ae_services::view`, `ae_sim::capture`) is gone.

  Decided (2026-12-01):
  - **The sim decides what reaches W.** A sim program decides how well each player sees each
    row; each component's `#[component(view = ...)]` class decides what of it is copied
    (2026-12-02: the classes are the only filter, the client declares nothing). What a client
    may see is the sim's problem, not the client's.
  - **The client module gets a shared memory** on `wasm32-wasip1-threads`, as the sim has:
    `memory.grow` taken out of the module, its heap on the host's page pool, which W, R and M
    share.
  - **The module reads R directly**: R's segments (offsets into its own memory) through new
    imports, a contract version bump.

### Not built yet

- **Smaller pages in the render world.** A rare render archetype holds a whole page per column
  per store.
- **A thread-friendly guest heap.** One dlmalloc behind one lock serves every instance; look at
  per-thread caches or arenas (mimalloc- or rpmalloc-style) over the same pool pages.
- **Returning freed pages to the OS** (item 6 above).

## Component ids: no manual ids

- **Done.** The engine's components and events in `sdk/ae-sdk` (`nav`, `catalog`, `anim`,
  `script`, `aim`, `fx`, `life`, `rotation`) no longer carry `#[component(id = 0xAE00_…)]`. Every
  type's id is `name_id` (FNV-1a 64) of its type name, and each `ae_abi::engine` constant is
  `name_id("<TypeName>")`. `ae_services/tests/engine_ids.rs` checks each constant against the SDK
  type's `ID` and name.
- **Collisions.** `Schema::parse` rejects two different components with one id and names both.
  The `0xAE` prefix used to keep engine ids apart from a game's own names; now a game that uses the
  engine's components cannot also declare a type of the same name. No Skirmish or sandbox type has
  one.
- **Digests.** The digest hashes component ids (`digest.rs`), so every digest changed once more
  and was re-pinned (Determinism). The bot match's outcome did not move (winner 0 at tick 10,656).
- **Saved data.** Tick bundles carry stream ids (for example `MOVE_ORDER`), so recorded replays
  from before the change do not load, as with the switch itself.
- **`IdMap` is gone** (2026-12-01): `SchemaTables` (`ae_sim::imports`) keeps what the host checks
  calls against (component sizes, streams, emits, names, query ops); stable ids pass through as
  ECS ids, and `runtime::World` has no id table.
- **Field ids are gone** (2026-12-01): field records carry no id and `#[field(id = N)]` is
  removed. The digest sorted hashed fields by their id, always `name_id` of the name, and now
  sorts by `name_id(name)`: the same order, digests unchanged. The parser rejects two fields of
  one name instead. `#[component(id = N)]` stays (Open decisions).
- Not in scope: `0xAE5`, `0xAE6` and `0xAE7 << 40` in `ae_render` are render resource identities,
  and `Rng(0xAE)` in the structural bench is a seed.

## The seam (`ae_store::backend`)

| Engine call | `ae_ecs` | Notes |
| --- | --- | --- |
| `World::new(pages)` | `World::with_page_source(PAGE_ROWS, 1, pages, EntityColumns::Heap)` | One store over the runtime's pool; dropping the world gives its pages back |
| `register_shadow(component)` | `register_dynamic("<name>.prev")`, `register_shadow` | For interpolated components; `snapshot_shadows` at tick start |
| `register_component(name, id, size, align)` | `register_dynamic(ComponentDesc::new(..).id(id))` | The schema's stable id is the ECS id; a repeated name or id is an error |
| `spawn(&[(id, bytes)])` | `spawn_bytes` | Sizes checked first; a component listed twice keeps its last value (flecs' order of sets) |
| `set_component` | `set_bytes` | Alive and size checked first (`set_bytes` panics on either) |
| `remove_component`, `delete_entity` | `remove_by_id`, `despawn` | No-ops on missing entities or components |
| `entity_alive`, `has_component`, `get_component` | `is_alive`, `has_by_id`, `get_ptr_by_id` through `World::read(0)` | `&World`; one read guard per call. Workers look up through `World::reading`, one guard per batch (`ae_get`, `ae_parent`) |
| `set_single`, `single` | `try_set_singleton_bytes`, `singleton_ptr` | A component declared `singleton`; the value lies in the world's pages, so a guest uses it in place |
| `create_query`, `delete_query` | `create_query_desc(QueryDesc::all(..).without(..))`, `delete_query` | A query creates no entity, so captures and counts use the same call |
| `for_each_chunk` | `matches(query)` then `segments(archetype, ids)` | Empty archetypes skipped; one chunk per page |

Gaps left:

- **Chunk iteration.** `segments` allocates `Vec`s, one call per matched archetype per system per
  tick, and a `ReadView` whose match cache is behind rescans every archetype. Measure (with
  consent) before changing anything.
- **Errors, not panics.** A full pool is an error from `spawn`, `set_component` and
  `remove_component` (a remove moves the row, which can need memory), and the world stays as it
  was: no entity id taken, no row moved. Columns that grew before the one that failed keep that
  capacity until a compact. A component alignment above 4 KiB is refused at registration.
  Everything else guest input can reach (unknown component, wrong size, dead entity) is checked and
  returns an error too (`ae_store/tests/columns.rs`; `ae_ecs`'s
  `a_full_block_fails_without_changing_the_world` compares ids and values with a world that never
  failed). `ae_ecs`'s other calls (typed spawns, `Deferred`, streams) still panic when the pool is
  full; the sim does not use them.
- **Zero-sized components** cannot occur: the schema rejects a component of size 0.

## Determinism

- **Every pinned digest changed** (signed off), because the digest hashes entity ids: `ae_ecs`
  allocates different entity ids (index from 1, generation from 0; flecs started above its
  built-in entities, and every cached flecs query took an id). Dropping the manual component ids
  changed them once more (the digest hashes component ids).
  Re-pinned after both: `ae_sim --test sandbox` and `--test parallel_commands`, `ae_services --test
  skirmish`, `ae-headless --test packages`. Recorded replays' checkpoints no longer match. The
  `sim-dispatch` baseline records `digest_low32` as information (flecs-era values); it changes
  when the baseline is next recorded.
- **Sim behaviour changes too**, not only the hash: staggered systems filter on the entity index,
  Skirmish staggers work by entity, and `ae-sdk`'s `fx` seeds from the id. Expect different battles,
  so re-check test assertions that depend on outcomes.
- **Id layout.** Both use index in the low 32 bits. `ae_ecs` uses all high 32 bits as the
  generation; flecs uses 16. `Entity::index()` in `ae-sdk` keeps working. An index whose generation
  is exhausted is retired, not reused.
- **A new world equals a fresh one.** Each engine world is a new `ae_ecs` World, so its ids and
  archetype order start fresh; its column addresses are wherever the pool has pages. Checked: the
  sandbox test runs worlds one after another on one runtime and compares each with the first, and
  runs with every pool address shifted (`pool_skew_pages`).
- **Order.** Work ranges follow archetype match order, and command merge order and therefore spawn
  ids follow work ranges. `ae_ecs` matches in archetype creation order. **Verify** that no iteration
  over a `HashMap` can reach row or match order.
- **Command order.** Keep the engine's `{system, range, seq}` merge and apply commands one by one.
  Do not use `ae_ecs::Deferred`, whose order key is seed entity and row.
- **Parallelism.** The sim keeps its own worker crew. `each_par_adaptive` picks its split by timing;
  nothing in the sim may let that reach results.
- **Profiles.** Checked: the sandbox and parallel_commands digests are the same in dev and
  release, and every pinned test compares worker counts (1 to 8).
- **Query terms.** `QueryDesc` has no 16-term limit; the engine keeps `MAX_QUERY_TERMS` for its ABI.

## Removal and cleanup

Done (2026-12-01): the vendored flecs, `flecs_backend`, `column_arena.rs`, the `flecs_columns`
spike, the root dependency, and the flecs wording in `tools/fmt.sh`, the pre-commit hook,
`CLAUDE.md`, `README.md`, `docs/architecture.md` and `spikes/README.md` (whose flecs numbers stay
as a record).

## Repository upkeep

- **Hooks and CI.** The engine's `fmt.sh` and clippy gate do not cover `ae_ecs`. Decide whether it
  gets its own hook.
- **Toolchain.** Inside the engine's tree it builds with the engine's pinned 1.98.1; on its own it
  has no pin.
- **Edition.** Edition 2021; the engine is edition 2024. Both are under Apache-2.0 (since
  2026-12-19).
- **Its own vendored flecs** (4.2.0, `ae_ecs/vendor/`) serves only its comparison benchmarks.
  The engine no longer has one. Keep or drop.
- **Docs.** `ae_ecs/docs/assemble-engine-design.md` describes the embedding design; its Context
  section also covers a render world with three stores and streaming, which is for the instance
  that replaces UnitStreamer, not the sim. `ae_ecs/README.md` calls it an early prototype.
- **Unused by the sim:** several stores, hierarchies, typed queries, `Deferred`.

## Suggested order

Done: renaming the wrapper (`ae_store`), entity columns on the host heap, the backend over the
claimed column range, the switch with re-pinned digests and the determinism checks (worker
counts, dev and release, a world after another), dropping the manual ids with one more
re-pin, a full column block as an error instead of a panic, trap errors that name the system and
carry its message, paged-only columns, interpolated shadows, and one page pool per memory for the
columns, the host's ranges and the guest heap (dlmalloc), growing the memory from 1 GiB up to
4 GiB (digests unchanged since the re-pin), and removing flecs. The backends were not compared on recorded command streams; the pinned tests' own
assertions (counts, outcomes, worker invariance) held.

Left, in order:

1. `ae_ecs`: a borrowing chunk iterator if `segments`' allocations show in a profile.
2. With the user's consent, measure what untouched pages of a 1 GiB memory cost at scale.
3. Re-record `bench/results/baseline/` (with the user's consent): the CPU baseline is still
   flecs's (`ce6f6b1`), the GPU one from before the bench scenes moved to Skirmish's module.
4. The items under Not built yet.

Done since: the render world (its own section above); the structural bench against the flecs-era
record (2026-12-02, `docs/PLAN.md` § ae_ecs: `populate` −54%, `apply_tick_commands` −16%,
`chunks` 8 → 52 from paged columns).

## Open decisions

- The memory's sizes: chosen for now, 1 GiB at creation, 4 GiB at most, 16 MiB for the module's
  part, 4 KiB pool pages, no guest heap limit, all `RuntimeConfig` fields.
- Windows: accept 1 GiB of commit charge per runtime, or change wasmtime to commit on page fault.
- Whether `#[component(id = N)]` goes from the SDK macro entirely (only
  `ae_sim/tests/schema_records.rs` uses them besides the engine types).
