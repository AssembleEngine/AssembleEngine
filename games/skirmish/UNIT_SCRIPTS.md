# Unit scripts in Skirmish

A script says what one unit does over time: turn the head, wait until it is there, wait half a second, turn it back.
You write it as one function that reads from top to bottom, and the game runs a copy of it for every unit.

This guide builds one script step by step: idle mechs that look around. Then it gives them a new way to die. Each step
is code you can paste and run. The [reference](#reference) at the end lists everything else.

![A mech looks ahead, to one side and to the other](../../docs/readme/look-around.jpg)

1. [Why scripts](#1-why-scripts)
2. [A first script](#2-a-first-script)
3. [What `await` does](#3-what-await-does)
4. [Stop when something happens](#4-stop-when-something-happens)
5. [Look at the unit](#5-look-at-the-unit)
6. [Tell a script something](#6-tell-a-script-something)
7. [Show an effect](#7-show-an-effect)
8. [A new death](#8-a-new-death)
9. [Give something else a script](#9-give-something-else-a-script)
10. [How a unit fights](#10-how-a-unit-fights)
11. [Check your change](#11-check-your-change)
12. [Reference](#reference)

You need the game running from source ([README](../../README.md)). How components and systems work is in
[Using the ECS in game code](../../docs/ecs.md).

## 1. Why scripts

A system runs every tick, 30 times a second, and starts from nothing each time. To turn a head left, wait and turn it
right, it would have to store in a component which part it is at and since when, and look that up every tick:

```rust
match state.step {
    0 if tick > state.since + 90 => { /* start turning left */ state.step = 1; }
    1 if arrived => { /* note the time */ state.step = 2; }
    2 if tick > state.since + 15 => { /* start turning right */ state.step = 3; }
    // ...
}
```

A script keeps its place by itself. The same thing is a list of what happens, in order.

Use a script for what takes time and mostly waits: aiming, flinching, dying, burning. Use a system for what every unit
does every tick: walking, choosing targets, damage.

## 2. A first script

Open [`src/lib.rs`](src/lib.rs) and add this above `async fn fights`:

```rust
/// Turns the head left, right and back again, for ever.
async fn look_around(u: Unit, n: Names) {
    loop {
        u.sleep(3_000).await;
        u.anim().turn(n.head, Axis::UP, deg(50.0), deg(90.0)).fade_in(200);
        u.turned(n.head).await;
        u.sleep(500).await;
        u.anim().turn(n.head, Axis::UP, deg(-50.0), deg(90.0));
        u.turned(n.head).await;
        u.sleep(500).await;
        u.anim().release(n.head, 200);
    }
}
```

Line by line:

| Code | Meaning |
|---|---|
| `async fn` | A function that can wait. Every script is one |
| `u: Unit` | The unit this copy of the script runs for. Everything it reads or does goes through `u` |
| `n: Names` | The parts of its model: `n.head`, `n.neck`, `n.spine2` (the chest), and its clips, such as `n.shoot` |
| `u.sleep(3_000).await` | Wait 3,000 milliseconds |
| `u.anim().turn(bone, axis, angle, speed)` | Start turning a bone: the head, about the upright axis, to 50° left of straight ahead, at 90° a second. It does not wait |
| `.fade_in(200)` | Blend over from what the walking or standing clip does with the head, in 200 ms, so it does not jump |
| `u.turned(n.head).await` | Wait until the head has arrived |
| `u.anim().release(n.head, 200)` | Give the head back to the clip. Until then it stays where the script left it |

Nothing calls it yet. A living unit's script is `unit`, a little further up:

```rust
async fn unit(u: Unit) {
    let n = names_of(u);
    if deaths::is_machine(u) {
        join!(fights(u, n), damage::damaged(u, n)).await;
    } else {
        join!(fights(u, n), damage::wounded(u, n)).await;
    }
}
```

`join!(a, b)` runs scripts side by side: a mech fights, and at the same time shows its damage. It takes as many as you
like. Add `look_around` to the first one, the mechs':

```rust
join!(fights(u, n), damage::damaged(u, n), look_around(u, n)).await;
```

Run the game with the camera at your base:

```sh
cargo run --release -p ae-client -- --units 40 --camera 1500,1500,75,0.8,0.3
```

After three seconds all the mechs turn their heads left, then right. You have written a script.

## 3. What `await` does

`.await` means "stop here, and go on from here when this is done". In between the script costs next to nothing: the
game sets it aside and does not run it until its time has come.

For one mech, at 30 ticks a second:

| Tick | What the script does |
|---|---|
| 0 | Runs to `sleep(3_000)` and stops |
| 1 to 89 | Nothing: it is not run |
| 90 | Goes on, starts the turn, stops at `turned` |
| about 107 | The head has arrived. Goes on to `sleep(500)` and stops |
| about 122 | Starts the turn to the right, stops at the next `turned` |

Between two `await`s everything happens in the same tick. So:

- **`turn` only starts a turn.** Without `u.turned(..).await` the script goes straight on, and the second turn replaces
  the first before it is seen.
- **Every `loop` needs an `await`.** One without never ends, and the game hangs.
- **The world changes while you wait.** What you read before an `await` may be out of date after it: read it again.

## 4. Stop when something happens

The script has a fault. `fights` moves the head too: some mechs aim with it, and all flinch with it when they are hit.
Now two scripts turn the same head, and each undoes the other. A mech should look around only while it has nothing
better to do, and stop at once when it has.

Two more pieces are needed.

**A callin** is a message to a unit's script: "you were hit" (`callin::HIT`), "aim at something" (`callin::AIM`).
`u.callin(kinds).await` waits for one and tells which came. `WAKE` in `lib.rs` holds all those that `fights` waits for.

**`race(a, b)`** runs two things side by side, like `join!`, but only until **one** of them is done. The other is dropped
where it stands. The result says which won: `Either::Left` for the first, `Either::Right` for the second.

Together they say "look around until something happens". First undo the change in `unit`, so that it reads
`join!(fights(u, n), damage::damaged(u, n))` again. Then find the place in `fights` where it has nothing to do:

```rust
let c = match core::mem::take(&mut next) {
    0 => u.callin(WAKE).await,
    c => c,
};
```

and let it look around there:

```rust
let c = match core::mem::take(&mut next) {
    0 => match race(u.callin(WAKE), look_around(u, n)).await {
        Either::Left(kinds) => {
            u.anim().release(n.head, 200);
            kinds
        }
        Either::Right(()) => 0, // it never ends by itself
    },
    c => c,
};
```

When a callin comes, `look_around` is dropped in the middle of whatever it was waiting for. The head may be half turned
then, so whoever drops it gives the head back. `fights` goes on with `kinds` as before.

This pattern is most of what Skirmish's scripts do. `or_callin(u, wait)` in `lib.rs` is short for it: it waits for
something, such as a turn, and gives 0 when that is done or the callins that came first.

**One bone, one script.** If two scripts that run side by side move the same bone, put one inside the other like this.

Beasts look around now too: `fights` is theirs as well.

## 5. Look at the unit

All mechs still look left at the same moment, even badly hurt ones. Change the start of the loop:

```rust
loop {
    u.sleep(between(u, [3_000, 8_000], 40)).await;
    let health = u.get::<Health>();
    if health.hp < health.max / 2 {
        continue; // too badly hurt to care
    }
    // the turns, as before
```

**`between(u, [least, most], salt)`** is a random number, different for each unit and each tick. A script must not use
any other kind: every player's machine runs the same scripts and has to come to the same result. The last number only
has to differ from the other uses of `between`, so that they do not all roll the same.

**`u.get::<Health>()`** gives a copy of the unit's component. These are the ways to a component:

| Call | What it does |
|---|---|
| `u.get::<Health>()` | A copy of the unit's own |
| <code>u.update(&#124;w: &amp;mut Weapons&#124; w.aimed[0] = 0)</code> | Changes the unit's own |
| `u.get_of::<Position>(other)` | A copy of another entity's: an `Option`, since it may be gone |

A script runs inside the system `scripts`, so it may touch only what that system declares:

```rust
#[system(
    read(Position, Body, Orientation, Layers, Death, Arms, Health),
    write(Script, Callins, Weapons, FxSlots),
    get(BoneId, BoneAnim, Remains, Upright, Ground, Obstacle, Blow),
    emits(AnimCmd)
)]
fn scripts(run: &Run) {
```

`get` needs the component under `read` or `write`, `update` under `write`, and `get_of` under `get`. `Health` is there
already. For one that is not, the game stops with `system has no query term for ..`: add it to the list. Under `read`
and `write` it must be one that **every** unit has, or those without it get no script at all.

## 6. Tell a script something

A script hears of the rest of the game through callins, and you can add your own. `HURT`, which makes a damaged mech
spark, shows the three parts.

**Name it**, in [`damage.rs`](src/damage.rs). It is one bit; the next free one is `callin::GAME << 4`.

```rust
pub const HURT: u32 = callin::GAME << 3;
```

**Post it** from the system that knows. This one is in [`hooks.rs`](src/hooks.rs), where a unit loses health. The system
declares `write(Callins)`, and `posts` is the hit unit's `Callins`:

```rust
if damage::left(&Health { hp, ..had }) <= damage::SPARKS {
    posts.post(damage::HURT);
}
```

**Wait for it** in the script. `damaged` does this in short:

```rust
loop {
    u.callin(HURT).await;
    sparks(u, n);
}
```

Two things to know:

- **A callin nobody waits for is lost.** If the unit is hurt while the script sleeps, the script never hears of it. What
  must not be missed belongs in a component, which the script reads after the wait.
- **Only one script gets it.** If two that run side by side wait for the same callin, the first takes it. That is why
  `HURT` exists beside `HIT`: `fights` waits for one and `damaged` for the other.

## 7. Show an effect

Effects have names, in [`effects.json`](content/data/effects.json). There are two kinds.

**Over by itself**, such as sparks. Start it and forget it:

```rust
let sparks = data::effect_id("damage_sparks");
let at = u.at_bone(n.spine, [0.0; 3]); // where the unit's spine is now
let seed = fx::seed(u.entity(), u.tick(), sparks as u64, 0); // so no two look the same
effect::spawn(u.tick(), sparks, effect::At::new(at.pos, 1.0, seed)); // 1.0: its size
```

**On until you stop it**, such as fire. It is marked `"held": true` in the file, and `hold` gives you a value that keeps
it on. In short, this is `burning` in [`props.rs`](src/props.rs), the script of a tree that was set on fire:

```rust
let _fire = effect::hold(w, effect, effect::At::new(at, 1.0, seed), 0);
w.sleep(between(w, [2500, 5000], 3)).await;
// here `_fire` goes out of scope, and the fire goes out
```

There is no call to stop it. It ends when the variable does: at the end of the block, when a `race` drops the script,
or when the unit dies. The name matters: `let _fire` keeps it, but `let _ = ..` drops it at once. A script can hold
four at a time.

## 8. A new death

When a unit's health is gone, its script is dropped where it stands and a second one starts: its death. The unit no
longer moves, shoots or is shot at, but it is still there until that script ends. This one lets sparks fly for a
second and a half, then blows the unit up. Add it to [`deaths.rs`](src/deaths.rs):

```rust
/// Sparks fly for a second and a half, then it blows up. Nothing is left.
async fn burnout(u: Unit) -> Fate {
    let n = names_of(u);
    let sparks = data::effect_id("damage_sparks");
    for k in 0..3 {
        let at = u.at_bone(n.spine, [0.0; 3]);
        let seed = fx::seed(u.entity(), u.tick(), sparks as u64, k);
        effect::spawn(u.tick(), sparks, effect::At::new(at.pos, 1.0, seed));
        u.sleep(500).await;
    }
    blast(u, n); // its death weapon goes off
    Fate::Remove
}
```

`Fate::Remove` takes the unit out of the game. After 8 seconds it is removed in any case (`CAP_MS`).

Give it a name next to the others, at the top of the file:

```rust
const BURNOUT: u64 = ae_sdk::abi::name_id("burnout");
```

and add it to the `match` in `death`, which picks the script:

```rust
BURNOUT => burnout(u).await,
```

`is_machine` tells mechs from beasts by their death, so tell it that this is a mech's too. Otherwise they bleed:

```rust
matches!(u.get::<Death>().script, MACHINE | BURNOUT)
```

Then use it. In [`units.json`](content/defs/units.json) the def `unit` has a `Death`, which all mechs take from it:

```json
"Death": { "script": "burnout", "weapon": "unit_death" }
```

Watch it in a battle:

```sh
cargo run --release -p ae-client -- --battle --units 300
```

The mechs now leave no wrecks. The deaths that do are `machine` and `beast` in the same file: they play the falling
clip, then `leave(u, how)` puts the wreck in the unit's place.

## 9. Give something else a script

Not only units have scripts: buildings, wrecks and burning trees do too. Three things make an entity run one. For the
trees, all in [`props.rs`](src/props.rs) but the second:

**1. It has the components.** `Script` holds where its script is, `Callins` its messages, `FxSlots` the effects it
holds. A tree gets them when it catches fire:

```rust
add(e, &Script::default());
add(e, &Callins::default());
add(e, &FxSlots::default());
```

Units and buildings have them from the start: their defs in `units.json` list `"Script": {}` and the others.

**2. Its function is in the list of scripts**, in `lib.rs`. The game sets memory aside for waiting scripts, and
has to know the largest:

```rust
ae_sdk::script_slots!(
    SLOTS, // the most scripts at once: 65,536
    with_death(unit, deaths::death),
    deaths::building,
    props::burning,
    wreck_scripts::wreck
);
```

Only the function a system starts is listed. `look_around` is not: it is part of `unit`.

**3. A system runs it**, and is named in `schedule!` like every system:

```rust
#[system(read(Prop, Position, Felled, Stand), write(Script, Callins, FxSlots))]
pub fn burning_props(run: &Run) {
    script::resume(run, burning);
}
```

`resume` starts the script of each new entity and goes on with those whose wait is over. Which entities those are
follows from the list: here, those with a `Prop`. For something that can be killed, `resume_with_death` takes the
script of its life and the one of its death.

## 10. How a unit fights

You need this only to change aiming or firing. The systems and the script take turns, through the component `Weapons`:

1. The system `acquire` picks a target, writes the direction to it as a numbered request, and posts `AIM`.
2. The script (`aim`) turns the chest, then the head or the gun arm, until the gun points there.
3. The script answers: "request number so-and-so is done", with `set_aimed`.
4. The system `fire` sees the answer, shoots once the weapon is loaded, and posts `FIRED`.
5. The script plays the recoil. When the last target is gone `LOST` comes, and `relax` lowers the gun.

So **a unit does not fire until its script has answered**. If yours aims for ever and never shoots, step 3 is missing.
When the unit itself turns, `face` posts `AIM` again. All this is for the first weapon: the others aim by themselves.

## 11. Check your change

Scripts are part of the simulation, which has to come out the same on every machine. This runs a match on one worker
and on four, and must end with `digests equal at every worker count`:

```sh
cargo run --release -p ae-headless -- --game skirmish --content games/skirmish/content --nav land \
  --map-cells 128 --units 0 --param-hi 51204 --ticks 900 --workers 1,4 --script bot --digest
```

A new behaviour changes the checksum itself. That is expected, but tests that compare with a stored one fail until it is
updated (`cargo test -p ae_services --test skirmish`), and older snapshots and replays no longer fit.

## Reference

### Waits

| Await | Until |
|---|---|
| `u.sleep(ms)` | The time has passed, rounded up to whole ticks, at least one |
| `u.turned(bone)`, `u.moved(bone)`, `u.scaled(bone)` | The bone has arrived. `false`: another command took over |
| `u.ended(layer)` | The clip played `once` on this layer is over. `false`: another took its place |
| `u.callin(kinds)` | One of these callins comes. Gives those that came |
| <code>u.until(&#124;&#124; condition)</code> | The condition holds. It is checked every tick, so prefer a callin |
| `join!(a, b, ..)` | All of them are done |
| `race(a, b)` | One is done; the other is dropped |

### Animation

All start with `u.anim()`, and none of them waits.

| Call | What it does |
|---|---|
| `turn(bone, axis, angle, speed)` | Turns it to an angle from its rest position |
| `turn_by(bone, axis, angle, speed)` | Turns it by an angle from where it is |
| `turn_toward(bone, axis, direction, speed)` | Turns it to point somewhere |
| `spin(bone, axis, speed)`, `stop_spin(bone, slowing)` | Turns it for ever |
| `move_to(bone, offset, speed)`, `scale_to(bone, factor, speed)` | Moves it, changes its size |
| `release(bone, ms)` | Gives it back to the clips |
| `play(layer, clip).once()` | Plays a clip. The gait uses layers 0 and 1, the shot `SHOOT_LAYER` |

- Angles are in radians: write `deg(50.0)`.
- `Axis::UP` turns left (a negative angle: right), `Axis::RIGHT` tips up, `Axis::FORWARD` rolls.
- `.ramp(deg(360.0))` after a movement makes it start and stop softly. `.additive()` after `play` adds the clip to what
  the body does already, as the recoil does.
- The simulation does not know how a playing clip moves the bones, only how scripts do.
  [animation.md](../../docs/animation.md) explains why.

### Callins

| Callin | Posted by | When |
|---|---|---|
| `callin::AIM` | `acquire`, `face` | The first weapon should point at a target, or the unit turned while aiming at one |
| `callin::FIRED` | `fire` | A weapon fired |
| `callin::HIT` | `on_hit` | The unit was hit |
| `HURT` | `on_hit` | It was hit, and has 70% of its health or less |
| `LOST` | `acquire` | Its last target is gone |
| `callin::KILLED` | `on_hit`; for a wreck, the system that breaks it | It is dead. The death script starts by itself |
| `CRUSHED`, `MAKE_ROOM` | `crushed_wrecks`, `thin_wrecks` | A wreck was walked over; there are too many wrecks |

### Where the scripts are

| Script | File | What it does |
|---|---|---|
| `unit` | [`lib.rs`](src/lib.rs) | A living unit: runs `fights` beside `damaged` or `wounded` |
| `fights`, `aim`, `relax`, `flinch` | [`lib.rs`](src/lib.rs) | Aims, recoils, lowers the gun, flinches. `flinch` is short and good to read first |
| `damaged`, `wounded` | [`damage.rs`](src/damage.rs) | A mech sparks, smokes and burns; a beast bleeds |
| `death`: `machine`, `beast` | [`deaths.rs`](src/deaths.rs) | How a unit dies |
| `building` | [`deaths.rs`](src/deaths.rs) | A building waits to be killed, then blows up bit by bit |
| `wreck` | [`wreck_scripts.rs`](src/wreck_scripts.rs) | A wreck burns, lies there, sinks |
| `burning` | [`props.rs`](src/props.rs) | A felled tree burns for a while |

### Rules

- **Keep no `Vec`, `String` or `Box` across an `await`.** Used after it, it stops the game. Arrays and numbers are fine.
- **Keep little across an `await`.** Every waiting script has room for the largest one, 65,536 times. Read a component
  again instead of keeping a copy.
- **Await only what is listed above**, and `async` functions made of it. There are no threads, files or timers.
- **Change only your own unit.** To act on another, emit an event or call `add`, `despawn` or `Spawn`.
- **Count time in milliseconds**, not in ticks.
- [The same on every machine](../../docs/ecs.md#the-same-on-every-machine) holds for scripts too.

### When it goes wrong

| What you see | Why |
|---|---|
| Nothing happens | No other script runs yours: see [step 2](#2-a-first-script) |
| The game hangs (watchdog planned) | A `loop` without an `await` |
| A bone jerks to and fro | Two scripts move it: see [step 4](#4-stop-when-something-happens) |
| A bone stays bent | It was never given back with `release` |
| A unit aims but never fires | The script does not answer with `set_aimed` |
| An effect does not show, or only for a moment | `let _ = effect::hold(..)` instead of `let _fire = ..` |
| `system has no query term for T` | The script uses a component that its system does not declare |
| `the script future does not fit a slot` | The function given to `resume` is not in `script_slots!` |
| `no script slot for entity ..: all .. are in use` | More scripts at once than `SLOTS` |
| `heap_survived_an_await` in the backtrace | A `Vec`, `String` or `Box` was kept across an `await` |
| `a script waits for something that is not the engine's` | An `await` on something else |
| `a script holds more effects than it has slots for` | More than four at once |
| `model .. lacks a clip or bone the script uses` | A new model without one of the names `Names` needs |
