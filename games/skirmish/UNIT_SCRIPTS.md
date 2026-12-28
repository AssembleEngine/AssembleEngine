# Unit scripts in Skirmish

Every unit, building and wreck in Skirmish, and every burning tree, runs a script: a Rust `async fn` that says what
it does over time. It aims, recoils, flinches, smokes when it is hurt, falls and leaves a wreck. A script reads
from top to bottom and waits where it has to, instead of being a state machine spread over many ticks.

Scripts are part of the synchronised simulation: they run the same on every player's machine, and are saved in
snapshots. The coroutines come from the engine's SDK (`ae_sdk::script`); everything the scripts do is Skirmish's, and
another game can use them differently or not at all.

- [Where the scripts are](#where-the-scripts-are)
- [How a script runs](#how-a-script-runs)
- [Waiting](#waiting) and [callins](#callins)
- [Animation](#animation), [aiming and firing](#aiming-and-firing), [effects](#effects), [dying](#dying)
- [Add a behaviour](#add-a-behaviour), [add a death](#add-a-death)
- [Rules](#rules) and [errors](#when-it-goes-wrong)

## Where the scripts are

| Script | File | What it does |
|---|---|---|
| `unit` | [`lib.rs`](src/lib.rs) | A living unit: `fights` beside `damaged` (machines) or `wounded` (beasts) |
| `fights`, `aim`, `relax`, `flinch` | [`lib.rs`](src/lib.rs) | Aims the first weapon when asked, recoils, flinches, lowers the gun |
| `damaged`, `wounded` | [`damage.rs`](src/damage.rs) | Sparks, smoke, fire and wounds, the worse the more it is hurt |
| `death`: `machine`, `beast` | [`deaths.rs`](src/deaths.rs) | How a unit dies and what is left of it |
| `building`, `building_dies` | [`deaths.rs`](src/deaths.rs) | A building waits to be killed, then blows up bit by bit |
| `wreck`: `machine`, `still` | [`wreck_scripts.rs`](src/wreck_scripts.rs) | A wreck burns, blows up, lies there, sinks |
| `burning` | [`props.rs`](src/props.rs) | A felled tree burns for a while |

What scripts do **not** do: walking and turning (`face`), choosing targets (`acquire`), firing (`fire`) and damage
(`on_hit`) are ordinary systems, since they run for every unit every tick. A script is for what takes time and
mostly waits.

## How a script runs

Three things make a unit scripted.

**1. It has the components.** The defs that units and buildings extend list them in
[`units.json`](content/defs/units.json): `"Script": {}` and `"Callins": {}`, and for units `"FxSlots": {}` for
effects that a script holds. A wreck or a burning tree gets them in code, with `Script::default()`.

**2. Its function has a place to live.** Between ticks a waiting script is kept in a slot. `lib.rs` declares them:

```rust
pub const SLOTS: u32 = 1 << 16;
ae_sdk::script_slots!(
    SLOTS,
    with_death(unit, deaths::death),
    deaths::building,
    props::burning,
    wreck_scripts::wreck
);
```

`SLOTS` is the most scripts unfinished at once. The list holds every function passed to `resume`, and the largest
sets the size of all slots.

**3. A system resumes it.** Each tick this runs the scripts whose wait is over, on all workers:

```rust
#[system(
    read(Position, Body, Orientation, Layers, Death, Arms, Health),
    write(Script, Callins, Weapons, FxSlots),
    get(BoneId, BoneAnim, Remains, Upright, Ground, Obstacle, Blow),
    emits(AnimCmd)
)]
fn scripts(run: &Run) {
    script::resume_with_death(run, unit, deaths::death, CAP_MS);
}
```

**What the system declares is what the script may touch.** A script that reads one more component needs it in this list.

A script gets a `Unit`, a handle to the entity it runs for:

| Call | Needs |
|---|---|
| `u.get::<Health>()`: a copy of its own component | `read` or `write` |
| `u.set(value)`, <code>u.update(&#124;w: &amp;mut Weapons&#124; ..)</code> | `write` |
| `u.get_of::<Remains>(entity)`: a component of any entity, or one the unit may not have | `get` |
| `u.entity()`, `u.tick()` | nothing |

## Waiting

| Await | Until |
|---|---|
| `u.sleep(ms)` | That many milliseconds have passed, rounded up to whole ticks; at least one tick |
| <code>u.until(&#124;&#124; condition)</code> | The condition holds; it is checked every tick, so prefer a callin where there is one |
| `u.callin(kinds)` | One of these [callins](#callins) comes; gives those that came |
| `u.turned(bone)`, `u.moved(bone)`, `u.scaled(bone)` | The bone has arrived; `false` if another command replaced the movement |
| `u.ended(layer)` | The clip played `once` on this layer has ended; `false` if something replaced it |

Two ways to do several things at once:

- `join(a, b).await` runs both and waits for both. A unit fights and shows its damage like this.
- `race(a, b).await` runs both until one is done, and drops the other where it stands. It gives `Either::Left` or
  `Either::Right`. This is how something is interrupted.

`or_callin` in `lib.rs` is the race used most: wait for a movement, unless something more urgent happens.

```rust
u.anim().turn_by(n.head, Axis::RIGHT, deg(-15.0), deg(720.0)).ramp(deg(3600.0));
let k = or_callin(u, u.turned(n.head)).await;
if k != 0 {
    return k; // it was hit, has to aim, or lost its target
}
```

## Callins

A callin tells a script that something happened. It is a bit in the unit's `Callins`, set by any system that has
`write(Callins)`:

```rust
posts[i].post(callin::HIT);
```

| Callin | Posted by | When |
|---|---|---|
| `callin::AIM` | `acquire`, `face` | The first weapon should point at a target, or the unit turned while aiming at one |
| `callin::FIRED` | `fire` | A weapon fired |
| `callin::HIT` | `on_hit` | The unit was hit |
| `HURT` | `on_hit` | It was hit, and has 70% of its health or less |
| `LOST` | `acquire` | Its last target is gone |
| `callin::KILLED` | `on_hit`, by `life::kill`; for a wreck, the system that breaks it | It is dead |
| `CRUSHED`, `MAKE_ROOM` | `crushed_wrecks`, `thin_wrecks` | A wreck was walked over; there are too many wrecks |

- **A callin nobody waits for is lost.** `scripts` clears them on every visit. What a script must not miss belongs in a
  component: after each callin, `fights` asks `Weapons::wants_aim` again instead of trusting that it saw every `AIM`.
- **One waiter takes it.** If both halves of a `join` wait for the same kind, only the first gets it. That is why
  there is `HURT` beside `HIT`: `fights` takes one, `damaged` the other.
- The game's own kinds start at `callin::GAME`. The next free one is `callin::GAME << 4`.

## Animation

`u.anim()` gives a unit's animation commands. They take effect at the end of the tick, in `animate`.

**Clips** play on four layers. Skirmish plays the gait on layers 0 and 1, and the shot on layer 2 (`SHOOT_LAYER`):

```rust
let _ = u.anim().play(SHOOT_LAYER, n.shoot).additive().once();
```

**Bones** can be moved over the clips, one at a time: `turn`, `turn_by`, `turn_toward`, `spin`, `move_to` and
`scale_to`, each at a speed, with `.ramp(..)` for a soft start and stop. From then on the bone is the script's.
`release(bone, ms)` gives it back to the clips; without it, it stays as it was left.

`names_of(u)` gives the clips and bones of the unit's model as `Names`: `n.head`, `n.spine2` (the chest), `n.arm`,
`n.shoot`, `n.death`. It hides that mechs and monsters have different skeletons.

The simulation knows the bones that scripts move, but not where a playing clip puts one: it takes such a bone to be at
rest. [animation.md](../../docs/animation.md) explains why.

## Aiming and firing

The script and the systems share the work through `Weapons`:

1. `acquire` picks a target, writes the direction with a request number, and posts `AIM`. `face` asks again when
   the unit turns under the gun.
2. The script turns the chest, then the head or the gun arm (`aim`), until the muzzle points there.
3. It answers: <code>u.update(&#124;w: &amp;mut Weapons&#124; w.set_aimed(0, w.asked[0]))</code>.
4. `fire` shoots once the weapon is loaded, the request is answered and the line of fire is clear, and posts `FIRED`.
5. The script plays the recoil. When the last target is gone, `LOST` comes and `relax` lowers the gun.

So **a unit does not fire until its script has answered**. A unit that aims forever and never shoots has a script that
never gets to step 3. The script aims the first weapon; the others turn by themselves.

## Effects

Effects are named in [`effects.json`](content/data/effects.json).

```rust
// Over by itself: sparks, a puff, a blast
effect::spawn(u.tick(), data::effect_id("damage_sparks"), at);

// On for as long as `_fire` lives
let _fire = effect::hold(u, data::effect_id("wreck_fire"), at, 0);
u.sleep(3_000).await;
```

`hold` is for effects marked `held` in that file. The value it returns keeps the effect on, so it stops when that part of
the script ends, for whatever reason: the block is left, a `race` is lost or the unit dies. Nothing has to be cleaned
up. A script can hold four at once (`FX_SLOTS`). Do not write `let _ = effect::hold(..)`: that drops it at once.

## Dying

`life::kill` posts `KILLED` and marks the unit `Dying`: it no longer moves, shoots or is a target, but it is still
there. `resume_with_death` then drops the `unit` script where it waits and starts `deaths::death`, which picks
the script named in the unit's def:

```json
"Death": { "script": "machine", "weapon": "unit_death" }
```

- A death ends with `Fate::Remove`, and the unit is despawned. After 8 seconds (`CAP_MS`) it is removed in any case.
- `Blow` says what killed it: the weapon, the direction, and how much more damage it did than was needed. A blast well
  beyond what was needed blows a machine apart; otherwise it falls.
- `leave(u, how)` puts the wreck in its place, in the same tick, so that no frame shows both or neither.

## Add a behaviour

Units that stand around for a while could twitch. Write it in `lib.rs`:

```rust
/// Now and then a unit with nothing to do goes through the motions of a shot.
async fn fidgets(u: Unit, n: Names) {
    loop {
        u.sleep(between(u, [6_000, 12_000], 40)).await;
        let body = u.get::<Body>();
        let moves = body.vx != 0.0 || body.vy != 0.0;
        if moves || u.get::<Weapons>().wants_aim(0) {
            continue;
        }
        let _ = u.anim().play(SHOOT_LAYER, n.shoot).additive().once();
        u.ended(SHOOT_LAYER).await;
    }
}
```

and run it beside the rest in `unit`:

```rust
join(fights(u, n), join(damage::damaged(u, n), fidgets(u, n))).await;
```

That is all. `Body`, `Weapons` and `AnimCmd` are already declared by `scripts`; the slots grow by themselves, since
`unit` is in `script_slots!`; and when the unit dies, `fidgets` goes with it.

- `between(u, [least, most], salt)` is the scripts' random number: another one for each unit, tick and salt, and the
  same on every machine. Give each use its own salt.
- To react to something new, declare a callin (`pub const MINE: u32 = callin::GAME << 4;`), post it from a system with
  `write(Callins)`, and wait for it with `u.callin(MINE)`.

Try it with a battle, then check that every worker count gives the same result:

```sh
cargo run --release -p ae-client -- --battle --units 500
cargo run --release -p ae-headless -- --game skirmish --content games/skirmish/content --nav land \
  --map-cells 256 --units 0 --param-hi 51208 --ticks 600 --workers 1,4 --script bot --digest
```

A new behaviour changes the simulation's checksum, so tests that pin one
(`cargo test -p ae_services --test skirmish`) need their values updated on purpose. Snapshots and replays from
before the change no longer fit.

## Add a death

1. In [`deaths.rs`](src/deaths.rs), name it: `const DRONE: u64 = ae_sdk::abi::name_id("drone");`
2. Write it: `async fn drone(u: Unit, blow: Option<Blow>) -> Fate`, ending in `Fate::Remove`.
3. Add it to the `match` in `death`: `DRONE => drone(u, blow).await,`
4. Use it in the def: `"Death": { "script": "drone", "weapon": "unit_death" }`

`is_machine` compares with `machine`, so a unit with a new death shows damage as a beast does until that is
extended.

## Rules

- **Keep nothing on the heap across an `await`.** A `Vec`, `String` or `Box` made before one and used after it stops the
  simulation. Use arrays and plain values.
- **Await only what the SDK gives**, and `async` functions made of it. There are no threads, files or timers.
- **What is kept across an `await` makes every slot larger**, times 65,536. Ask a component again after the wait
  instead of keeping a copy; it may have changed anyway.
- **Every loop needs an `await`.** One without never returns, and the tick with it.
- **Time is in milliseconds.** Do not count ticks.
- **Write only your own unit.** To act on another, emit an event or send a command (`spawn`, `add`, `despawn`).
- The rest of the simulation's rules hold too: [ecs.md](../../docs/ecs.md#the-same-on-every-machine).

## When it goes wrong

| Message or symptom | Cause |
|---|---|
| `system has no query term for T` | The script uses a component that its `#[system]` does not declare |
| `the script future does not fit a slot` | The function given to `resume` is not in `script_slots!` |
| `no script slot for entity ..: all .. are in use` | More unfinished scripts than `SLOTS` |
| `heap_survived_an_await` in the backtrace | Something on the heap was kept across an `await` |
| `a script waits for something that is not the engine's` | An `await` on a future from elsewhere |
| `a script holds more effects than it has slots for` | More than four `Held` at once |
| `model .. lacks a clip or bone the script uses` | A new model without one of the names `Names` needs |
| A unit aims but never fires | The script does not answer with `set_aimed` |
| A bone stays bent | It was never given back with `release` |
