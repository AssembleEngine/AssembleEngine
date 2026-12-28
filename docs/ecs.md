# Using the ECS in game code

A game's state lives in [`ae_ecs`](https://github.com/AssembleEngine/ae_ecs), the engine's archetype ECS. Game
code never calls it directly: a simulation module declares components and systems with `ae-sdk`, and the engine
stores the columns, schedules the systems and runs them on its workers.

This guide is for the author of a simulation module. The snippets in order, from "Components" to "Schedule", are
one complete module: units that catch fire, burn and die.

- How the store works inside, and why: [AE_ECS.md](AE_ECS.md).
- `ae_ecs` as a Rust library of its own: its [README](https://github.com/AssembleEngine/ae_ecs#readme).
- Scripts, one `async fn` a unit: [Skirmish's unit scripts](../games/skirmish/UNIT_SCRIPTS.md).

## Components

```rust
use ae_sdk::{Component, Entity, Run, Spawn};
use ae_sdk::{add, despawn, emit, remove, schedule, set_single, system};

#[repr(C)]
#[derive(Clone, Copy, Component)]
#[component(view = "los")]
pub struct Health {
    pub hp: f32,
    pub max: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Component)]
#[component(view = "los", interpolated)]
pub struct Position {
    pub x: f32,
    pub y: f32,
}

/// Only units on fire have it.
#[repr(C)]
#[derive(Clone, Copy, Component)]
pub struct Burning {
    pub until: u64,
    pub per_second: f32,
    pub reserved: u32,
}
```

A component is a `#[repr(C)]`, `Copy` struct with at least one named field. Fields are integers, floats, `bool`,
`Entity`, or arrays of these; `#[field(bytes)]` takes any other plain data. There are no `Vec`s, `String`s or
references: what a unit knows has a fixed size. A list belongs in a fixed array, in entities of its own, or in
events.

| Attribute | Effect |
|---|---|
| `#[component(view = "los")]` | What a player may see of it: `always`, `owner`, `los`, `radar`, `ghost`, or `never` (the default). See [What the client sees](#what-the-client-sees) |
| `#[component(interpolated)]` | The engine keeps last tick's value beside it, for smooth drawing |
| `#[component(event)]` | An event, not a component |
| `#[component(event, command)]` | An event that players may send; one `u32` field is the `#[field(sender)]` |
| `#[component(singleton)]` | One value of the whole world, on no entity |
| `#[field(unhashed)]` | Left out of the checksum: for diagnostics that may differ between machines |

These attributes belong to `ae-sdk` and the engine's runtime, not to `ae_ecs`, which only stores the columns. The names
of the view classes are fixed; which component gets which, and who sees what, is up to the game.

**Keep all state in components.** A `static` or a thread-local is not saved, not hashed and not shared between
workers, so a game that relies on one goes out of sync. The exception is a cache of something that never changes,
such as a parsed content file.

## Systems

A system is a function with the data it touches declared above it:

```rust
/// What burns loses health, and stops burning when its time is up.
#[system(write(Health), read(Burning, Position), emits(Died))]
fn burn(run: &Run) {
    let (health, burning) = (run.write::<Health>(), run.read::<Burning>());
    let (positions, ids) = (run.read::<Position>(), run.entities());
    for i in run.rows() {
        health[i].hp -= burning[i].per_second / ae_sdk::tick_hz() as f32;
        if health[i].hp <= 0.0 {
            emit(&Died {
                unit: ids[i],
                x: positions[i].x,
                y: positions[i].y,
            });
            despawn(ids[i]);
        } else if run.tick() >= burning[i].until {
            remove::<Burning>(ids[i]);
        }
    }
}
```

The engine calls it once per range of at most 1,024 rows, many ranges at a time on different workers. `run.read`
and `run.write` give that range's columns as slices, and row `i` is the same entity in all of them.

| Declaration | Meaning |
|---|---|
| `write(A, ..)`, `read(B, ..)` | The rows: every entity that has all of them |
| `without(C, ..)` | And has none of these |
| `get(T, ..)` | May read `T` of any entity, with `run.get_of::<T>(entity)` |
| `emits(E, ..)`, `reads_events(E, ..)` | Events sent and received |
| `single(T, ..)`, `single_mut(T, ..)` | Singletons read, or changed in place |
| `serial` | All ranges on one worker, in order |
| `once`, `every(n)`, `every(n, phase)` | Only at tick 0; only every `n`th tick |
| `staggered(n)` | Every tick, but a different `n`th of the rows each time: always loop over `run.rows()` |
| `after(system, ..)` | Runs after that system although they share no data |

At most 16 query terms and singletons, 8 `get`s and 8 event streams a system.

A system without query terms is called once a tick. `run.tick()`, `run.param()` and `run.param2()` give the tick
and the numbers the host started the game with.

Three rules the declaration implies:

- **Say `write` only for what you write.** Two systems that share data one of them writes cannot run at the same
  time, so an unneeded `write` costs speed.
- **Call `run.write::<T>()` once per run.** Two calls give two mutable slices of the same column.
- **`get_of` cannot name what the system writes.** The module is refused at load, since the answer would depend on
  which range ran first.

## Changing the world

Creating and removing things waits until the system's layer is done, so no slice moves under a running system:

```rust
/// Tick 0: the units, and the score.
#[system(once, serial)]
fn setup(run: &Run) {
    for i in 0..run.param() as u32 {
        Spawn::new()
            .with(&Position { x: (i % 100) as f32 * 4.0, y: (i / 100) as f32 * 4.0 })
            .with(&Health { hp: 100.0, max: 100.0 })
            .submit();
    }
    set_single(&Score { died: 0, last_x: 0.0, last_y: 0.0 });
}

/// Once a second, one unit in 50 that is not burning catches fire.
#[system(every(30), read(Position), without(Burning))]
fn ignite(run: &Run) {
    let ids = run.entities();
    for i in run.rows() {
        if (ids[i].index() as u64 + run.tick() / 30) % 50 == 0 {
            add(
                ids[i],
                &Burning {
                    until: run.tick() + ae_sdk::ms_ticks(5_000),
                    per_second: 30.0,
                    reserved: 0,
                },
            );
        }
    }
}
```

| Call | Effect |
|---|---|
| `Spawn::new().with(&a).with(&b).submit()` | A new entity with these components |
| `.submit_child(parent)`, `set_parent`, `remove_parent` | Hierarchy: a despawn takes the children along |
| `despawn(entity)` | Gone, with its children |
| `add(entity, &value)` | Adds the component, or overwrites it |
| `remove::<T>(entity)` | Takes it away |
| `set_single(&value)` | Sets a singleton |

- `submit` does not return the new entity's id: the entity does not exist yet. A system in a later layer finds it
  by its components.
- The same goes for the change itself: later layers of the same tick see it, the rest of this layer does not.
- A command for an entity that is gone does nothing, so a system need not check.
- Two systems may both `despawn` or `add` to the same unit. Commands apply in a fixed order (system, range, then
  the order of the calls), and the last `add` wins.
- Adding or removing a component moves the entity to another table. That is fine for what happens now and then, such
  as catching fire. For something that flips every few ticks, keep a field and test it.

## Other entities

An `Entity` can be stored in a component and used later; it may be gone by then, and `get_of` says so:

```rust
/// A medic heals its patient while that lives.
#[repr(C)]
#[derive(Clone, Copy, Component)]
pub struct Medic {
    pub patient: Entity,
}

/// The medics whose patient is gone are free for another.
#[system(read(Medic), get(Health))]
fn discharge(run: &Run) {
    let (medics, ids) = (run.read::<Medic>(), run.entities());
    for i in run.rows() {
        if run.get_of::<Health>(medics[i].patient).is_none() {
            remove::<Medic>(ids[i]);
        }
    }
}
```

`get_of` copies the value out. A system can write only its own rows, so to change another unit, send an event that
a system over the units reads. Skirmish's damage works like that: weapons emit `Explosion`s and `on_hit` takes them
off each unit's `Health`.

For "who is near me", list `host(spatial)` in the schedule and ask `ae_sdk::spatial_radius`.

## Events

```rust
#[repr(C)]
#[derive(Clone, Copy, Component)]
#[component(event)]
pub struct Died {
    pub unit: Entity,
    pub x: f32,
    pub y: f32,
}
```

- **Every reader sees every event once**, also one that runs every tenth tick.
- A reader listed after the emitter in the schedule sees the events in the same tick; one listed before it, on its
  next run.
- They come in a fixed order, the same at any worker count.
- A parallel reader with query terms gets **all** the events in **each** of its ranges. Look for those that concern
  its rows. To count events, use a system without query terms, as below.

## Singletons

```rust
#[repr(C)]
#[derive(Clone, Copy, Component)]
#[component(singleton, view = "always")]
pub struct Score {
    pub died: u64,
    pub last_x: f32,
    pub last_y: f32,
}

/// The dead are counted.
#[system(single_mut(Score), reads_events(Died))]
fn score(run: &Run) {
    let Some(score) = run.single_mut::<Score>() else { return };
    for d in run.events::<Died>() {
        score.died += 1;
        (score.last_x, score.last_y) = (d.x, d.y);
    }
}
```

The world has no value until a system calls `set_single`, so reading gives an `Option`. Only a system that is
`serial` or has no query terms may use `single_mut`.

## Schedule

```rust
schedule!(setup, ignite, burn, discharge, score);
```

There is one `schedule!` in a module, and it names every system. The engine puts systems that share no written data
into the same layer and runs them together; those that do keep the order of the list. That order is part of the game:
`score` after `burn` counts a death in its own tick, before it a tick later. `ae-headless` prints the layers as it
starts.

The engine's own systems are listed the same way, as `host(nav)`, `host(spatial)` or `host(catalog_spawn)`. The
features of `ae-sdk` switch on the components they work with, such as `nav` for `NavAgent`.

## The same on every machine

Players' machines each run the simulation and must agree to the last bit. The engine sees to most of it. What is left
to the module:

- **Time** comes from `run.tick()`. Think in milliseconds and convert with `ae_sdk::ms_ticks`; a game may choose
  another tick rate than 30.
- **Random numbers** come from state: a seed in a component, or a hash of the entity and the tick.
- **Float functions** come from `ae_sdk::math` (`sqrt`, `sin`, `floor`), not from the standard library.
  A NaN stops the simulation.
- **No `HashMap` iteration** where the order matters. Use a `BTreeMap` or a sorted `Vec`.
- **No result from an address or from the number of ranges.** The memory a column gets depends on what was
  allocated before.

Check it by running the module at several worker counts; the checksums must match:

```sh
cargo run --release -p ae-headless -- --game mygame --units 10000 --ticks 600 --workers 1,4 --digest
```

`--game mygame` is `games/mygame`. The [README](../README.md#a-game-module) says how to start one from
`games/sandbox`.

## What the client sees

Nothing of the simulation reaches a player's screen by itself. A **stream system** runs outside the tick and gives each
row a level for the player it runs for. `ae-sdk` then picks the components whose view class shows at that level, and
the engine copies them:

| Level | What it copies |
|---|---|
| `OWN` | everything but `never` |
| `SIGHT` | `always`, `los`, `ghost`, `radar` |
| `RADAR` | `always`, and a coarser `radar` value the system gives |
| `HIDDEN` | nothing |

`view` in [`games/sandbox`](../games/sandbox/src/lib.rs) is a short one, and
[`view.rs`](../games/skirmish/src/view.rs) is Skirmish's.

The game's client module then reads those rows with `ae-render-sdk`. It is another module with another memory: it only
reads, and changes the game by sending commands.

```rust
use ae_render_sdk::world;
use ae_sdk::Component;

if let Some(frame) = world::acquire() {
    let units = world::Query::new(&[Position::ID, Health::ID]);
    for chunk in units.chunks() {
        // SAFETY: the types are those of the ids above.
        let (at, health) = unsafe { (chunk.column::<Position>(0), chunk.column::<Health>(1)) };
        // draw them, `frame.alpha()` of the way from the last tick to this one
    }
}
```

[GAME_RENDERING.md](GAME_RENDERING.md) goes on from there.

## When it goes wrong

| Message or symptom | Cause |
|---|---|
| ``system `x` is missing from schedule!`` | Every system must be listed |
| `system has no query term for T` | `run.read` or `run.write` of something not declared |
| `T is a read-only term` | It is declared `read`: declare `write` |
| ``system `x` gets `T`, which it writes`` | Take the write apart into another system, or send an event |
| ``writes a singleton from ranges that run at once`` | Make the system `serial`, or drop its query terms |
| Digests differ between worker counts | State outside components, or one of the rules under "The same on every machine" |
| A new unit is not there yet | It was spawned in this layer: read it in a system that comes later |
