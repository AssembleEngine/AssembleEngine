# Unit scripts in Skirmish

A script says what one unit does over time: turn the head, wait until it is there, wait half a second, turn it back.
You write it as one function that reads from top to bottom, and the game runs a copy of it for every unit.

This guide builds one script step by step: idle mechs that look around. Then it gives them a new way to die. Each step
is code you can paste and run. Step 9 puts all of it into [one complete script](#9-a-complete-script) for a new unit,
from an empty file to the running game. The [reference](#reference) at the end lists everything else.

![A mech looks ahead, to one side and to the other](../../docs/readme/look-around.jpg)

1. [Why scripts](#1-why-scripts)
2. [A first script](#2-a-first-script)
3. [What `await` does](#3-what-await-does)
4. [When something happens](#4-when-something-happens)
5. [Look at the unit](#5-look-at-the-unit)
6. [Tell a script something](#6-tell-a-script-something)
7. [Show an effect](#7-show-an-effect)
8. [A new death](#8-a-new-death)
9. [A complete script](#9-a-complete-script)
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

Open [`src/unit_script.rs`](src/unit_script.rs) and add this above `async fn fights`:

```rust
/// Turns the head left, right and back again, forever.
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
| `n: Names` | The parts of its model: `n.head`, `n.neck`, `n.chest`, and its clips, such as `n.shoot` |
| `u.sleep(3_000).await` | Wait 3,000 milliseconds |
| `u.anim().turn(bone, axis, angle, speed)` | Start turning a bone: the head, about the upright axis, to 50° left of straight ahead, at 90° a second. It does not wait |
| `.fade_in(200)` | Blend over from what the walking or standing clip does with the head, in 200 ms, so it does not jump |
| `u.turned(n.head).await` | Wait until the head has arrived |
| `u.anim().release(n.head, 200)` | Give the head back to the clip. Until then it stays where the script left it |

Nothing calls it yet. A living unit's script is `unit`, at the top of the file:

```rust
pub async fn unit(u: Unit) {
    let n = names_of(u);
    let shoot = n.shoot;
    let recoils = on! { callin::FIRED => on_fired(u, shoot) };
    if deaths::is_machine(u) {
        parallel!(recoils, fights(u, n), damage::damaged(u, n)).await;
    } else {
        parallel!(recoils, fights(u, n), damage::wounded(u, n)).await;
    }
}
```

(What `on!` is comes in [step 4](#4-when-something-happens).)

`parallel!(a, b)` runs scripts side by side: a mech fights, and at the same time shows its damage. It takes as many as
you like. Add `look_around` to the first one, the mechs':

```rust
parallel!(recoils, fights(u, n), damage::damaged(u, n), look_around(u, n)).await;
```

Run the game with the camera at your base:

```sh
cargo run --release --bin ae-client -- --units 40 --camera 1500,1500,75,0.8,0.3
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
- **Every way round a `loop` needs an `await`.** Otherwise the script would run forever within one tick. The engine
  catches that: it stops the simulation with an error, which in most cases names the unit and the line of your script
  ([When it goes wrong](#when-it-goes-wrong)). A wait whose `.await` you forgot does not even compile.
- **The world changes while you wait.** What you read before an `await` may be out of date after it: read it again.

## 4. When something happens

The script has a fault. `fights` moves the head too: some mechs aim with it, and all flinch with it when they are hit.
Now two scripts turn the same head, and each undoes the other. A mech should look around only while it has nothing
better to do, and stop at once when it has.

The game tells a unit's script what happens to it by **callins**: "you were hit" (`callin::HIT`), "aim at something"
(`callin::AIM`), "your target is gone" (`LOST`). **`on!`** gives each of them a function. This is how a unit fights, at
the end of `fights`:

```rust
on! {
    LOST => on_lost(u, n),
    callin::AIM => on_aim(u, n),
    callin::HIT if !holds_aim(u, n) => on_hit(u, n),
}
.await;
```

The `if` keeps a unit from flinching while its gun is up. Every aim turns the chest, so the chest tells:

```rust
/// A script has its chest: it aims, holds its aim or lowers its gun.
fn holds_aim(u: Unit, n: Names) -> bool {
    anim::is_custom(u.entity(), n.chest)
}
```

`anim::is_custom(unit, bone)` is true while a script moves the bone and the clips do not: from the first `turn` until
`release`.

The functions are scripts like any other. This one is the flinch:

```rust
/// The head jerked up and back, then given back to the clips.
async fn on_hit(u: Unit, n: Names) {
    u.anim().turn_by(n.head, Axis::RIGHT, deg(-15.0), deg(720.0)).ramp(deg(3600.0));
    u.turned(n.head).await;
    u.anim().turn_by(n.head, Axis::RIGHT, deg(15.0), deg(240.0)).ramp(deg(1200.0));
    u.turned(n.head).await;
    u.anim().release(n.head, RELEASE_MS);
}
```

**One of them runs at a time.** They share one body, so a callin drops the function that runs, wherever it waits, and
starts its own:

| What happens | What the unit does |
|---|---|
| It is hit | `on_hit` starts, and the head jerks up |
| It is hit again, in the middle of that | `on_hit` starts again from the top |
| It is asked to aim, in the middle of that | `on_hit` is dropped, `on_aim` starts |
| It is hit while it aims | Nothing: the `if` of `HIT` does not hold. `on_aim` goes on |
| The function that runs is over | It waits for the next callin |

Looking around is what a unit does when it does nothing else, and `on!` has a place for that: **`_`**, the last line. It
runs while none of the others does, over and over, and any callin of the list drops it. First undo the change in
`unit`, so that it reads `parallel!(recoils, fights(u, n), damage::damaged(u, n))` again. Then add the line to `fights`:

```rust
on! {
    LOST => on_lost(u, n),
    callin::AIM => on_aim(u, n),
    callin::HIT if !holds_aim(u, n) => on_hit(u, n),
    _ => look_around(u, n),
}
.await;
```

Now a mech that is hit or sees an enemy stops looking around, and starts again when it is over.

A few things to know:

- **A dropped function does not tidy up.** The head stays half turned if `look_around` is dropped in the middle of a turn.
  The next function has to deal with it: `on_hit` gives the head back at its end, and `on_aim` as it raises the gun.
- **The order counts only when several come in the same tick.** Then the first line that fits is taken, and the others
  are lost.
- **What should go on side by side gets an `on!` each.** A shot's recoil should not stop the aim. That is why `FIRED` is
  not in this list but in the one in `unit`, which runs beside it in `parallel!`.
- **One bone, one `on!`.** If two scripts that run side by side move the same bone, put them into one list, like here.

Beasts look around now too: `fights` is theirs as well.

## 5. Look at the unit

All mechs still look left at the same moment, even badly hurt ones. Change the start of the loop:

```rust
loop {
    u.sleep(u.random(3_000..8_000)).await;
    let health = u.get::<Health>();
    if health.hp < health.max / 2 {
        continue; // too badly hurt to care
    }
    // the turns, as before
```

`Health` is new in this file, so add it to the `use crate::{..}` line at the top.

**`u.random(3_000..8_000)`** is a random number from 3,000 up to 7,999, another one at every call. It follows from the
unit, the tick and how many the unit has drawn in it, so it is the same on every player's machine. A script must not use
any other kind: all of them run the same scripts and have to come to the same result.

**`u.get::<Health>()`** gives a copy of the unit's component. These are the ways to a component:

| Call | What it does |
|---|---|
| `u.get::<Health>()` | A copy of the unit's own |
| <code>u.update(&#124;w: &amp;mut Weapons&#124; w.aimed[0] = 0)</code> | Changes the unit's own |
| `u.set(Orientation::IDENTITY)` | Replaces the unit's own |
| `u.get_of::<Position>(other)` | A copy of another entity's: an `Option`, since it may be gone |

**A script may only use components that are listed for it.** The engine runs systems at the same time on many threads,
so each one has to say beforehand what it reads and what it changes. All unit scripts run inside one system, `scripts`
in [`lib.rs`](src/lib.rs), and use its lists:

```rust
#[system(
    read(Position, Body, Orientation, Layers, Death, Arms, Health),
    write(Script, Callins, Weapons, FxSlots),
    get(BoneId, BoneAnim, Remains, Upright, Ground, Obstacle, Blow),
    emits(AnimCmd)
)]
fn scripts(run: &Run) {
```

There are three lists of components, and the call you use decides which one the component must be in:

| To do this | Call | The component must be in |
|---|---|---|
| Read the unit's own | `u.get::<T>()` | `read(..)` or `write(..)` |
| Change the unit's own | `u.update(..)`, `u.set(..)` | `write(..)` |
| Read another entity's | `u.get_of::<T>(other)` | `get(..)` |
| Read the unit's own, if it may not have one | `u.get_of::<T>(u.entity())` | `get(..)` |

Mind the names: the list `get` is for the call `get_of`, not for `u.get`.

**`get(BoneId, BoneAnim)` is there for the animation calls.** No script names these two. A bone that a script moves is an
entity of its own, a child of the unit: `BoneId` says which bone it is, `BoneAnim` how it moves. `u.turned`, `u.at_bone`
and `anim::is_custom` look them up for you, in the name of your system. So a system that runs scripts which move bones
needs both in `get`.

`look_around` reads the unit's own `Health`, which is in `read` already, so there is nothing to add. To ask where another
unit is, with `u.get_of::<Position>(other)`, you would add `Position` to `get`. That it is in `read` is not enough:
`read` is about the unit itself.

If a component is in the wrong list, or in none, the game stops when the script gets to that call:

| Message | What to do |
|---|---|
| `system has no query term for T` | Add `T` to `read`, or to `write` if you change it |
| `T is a read-only term` | Move `T` from `read` to `write` |
| `system gets component .. without declaring it in get` | Add `T` to `get` |

Two limits:

- **`read` and `write` also choose the units.** The system runs only for units that have every component in them. Add one
  that some units lack, and those units get no script at all. Such a component goes in `get`, as `Remains` and `Blow`
  do: the death scripts read them with the last call of the table.
- **A component in `write` cannot be in `get` too.** The game would refuse to load.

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

**Give it a function**, in an `on!`:

```rust
on! { HURT => on_hurt(u, n) }.await;
```

Or wait for it in the middle of a function. `damaged` does this in short:

```rust
loop {
    u.callin(HURT).await;
    sparks(u, n);
}
```

`u.callin(kinds).await` waits for one of these callins and gives those that came. With **`first!(a, b)`** it can wait for
a time as well. That runs things side by side, like `parallel!`, but only until **one** of them is done, and drops the
others. The result has a place for each, in the same order: `Some` of what the finished one gave, `None` for the rest.

```rust
let (hurt, _) = first!(u.callin(HURT), u.sleep(5_000)).await;
if hurt.is_some() { /* it was hurt within five seconds */ }
```

Two things to know:

- **A callin nobody waits for is lost.** An `on!` always listens. A script that uses `u.callin` listens only while it is
  there: if the unit is hurt while it sleeps, it never hears of it. What must not be missed belongs in a component,
  which the script reads when it needs it.
- **Only one script gets it.** If two that run side by side wait for the same callin, the first takes it. That is why
  `HURT` exists beside `HIT`: `fights` waits for one and `damaged` for the other. In the same way a function of an `on!`
  that waits for a callin itself gets it, and is not dropped by it.

## 7. Show an effect

Effects have names, in [`effects.json`](content/data/effects.json). To start one you say which, where, how large, and
give it a seed. This function gives the place for any effect, at the chest of the unit:

```rust
/// Where an effect starts: at its chest, at normal size, each a little different.
fn at_chest(u: Unit, n: Names) -> effect::At {
    effect::At::new(u.at_bone(n.chest, [0.0; 3]).pos, 1.0, u.seed())
}
```

| Code | Meaning |
|---|---|
| `u.at_bone(n.chest, [0.0; 3])` | Where the unit's chest is now. The second value is an offset from there, in metres. `.pos` is the point in the world |
| `u.seed()` | A random number, another one at every call, so that no two sparks look the same |
| `effect::At::new(pos, scale, seed)` | The place, the size (`1.0`: as in the file) and the seed, together |

There are two kinds of effects.

**Over by itself**, such as sparks. `effect::spawn(tick, effect, at)` starts it, and that is all:

```rust
fn sparks(u: Unit, n: Names) {
    effect::spawn(u.tick(), data::effect_id("damage_sparks"), at_chest(u, n));
}
```

**On until you stop it**, such as smoke or fire. It is marked `"held": true` in the file. `effect::hold` starts it and
gives you a value, and the effect is on for as long as you keep that value. This function for `callin::HIT` lets the unit
smoke for five seconds after the last hit, if it is badly hurt:

```rust
/// Sparks fly when it is hit. With less than half its health it smokes, too.
async fn on_hit(u: Unit, n: Names) {
    sparks(u, n);
    let health = u.get::<Health>();
    if health.hp < health.max / 2 {
        let _smoke = effect::hold(u, data::effect_id("damage_smoke"), at_chest(u, n), 0);
        u.sleep(5_000).await;
    } // `_smoke` ends here, and the smoke with it
}
```

The arguments of `effect::hold(u, effect, at, ms)`:

| Argument | Meaning |
|---|---|
| `u` | The unit whose script holds the effect. When the unit is gone, so is the effect |
| `effect`, `at` | Which and where, as for `spawn` |
| `ms` | 0. Only an effect that builds up to something, such as a wreck's fire before it explodes, needs the time until then |

There is no call to stop it. It ends when the variable does: at the end of the block, when the function is dropped, or
when the unit dies. The name matters: `let _smoke` keeps it, but `let _ = ..` drops it at once. A script can hold
four at a time.

These functions are part of the [complete script](#9-a-complete-script), where you can see them run. The mechs' own
smoke and sparks are in [`damage.rs`](src/damage.rs).

## 8. A new death

When a unit's health is gone, its script is dropped where it stands and a second one starts: its death. The unit no
longer moves, shoots or is shot at, but it is still there until that script ends. This one lets sparks fly for a
second and a half, then blows the unit up. Add it to [`deaths.rs`](src/deaths.rs):

```rust
/// Sparks fly for a second and a half, then it blows up. Nothing is left.
async fn burnout(u: Unit) -> Fate {
    let n = names_of(u);
    let sparks = data::effect_id("damage_sparks");
    for _ in 0..3 {
        let at = u.at_bone(n.spine, [0.0; 3]);
        effect::spawn(u.tick(), sparks, effect::At::new(at.pos, 1.0, u.seed()));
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
cargo run --release --bin ae-client -- --battle --units 300
```

The mechs now leave no wrecks. The deaths that do are `machine` and `beast` in the same file: they play the falling
clip, then `leave(u, how)` puts the wreck in the unit's place.

## 9. A complete script

So far you changed the script that all mechs share. This step makes a new unit with a script of its own: the
**lookout**. It has no gun and stands far out, towards the enemy. It

- looks around while nothing happens,
- turns its head round and round like a warning light, when it or another lookout is shot at,
- throws sparks when it is hit, and smokes when it is badly hurt,
- blows up when it is killed.

![A lookout watches, smokes under fire, and is gone](../../docs/readme/lookout.jpg)

You need one new file and a few lines in two others. It works on the game as it is in the repository, whether or not you
kept the changes of the steps before.

### The script: a new file, `src/lookout.rs`

```rust
//! A lookout: a mech without a gun that keeps watch over its base.

use crate::{CAP_MS, Death, FxSlots, Health, Names, data, effect, explode, names_of};
use ae_sdk::aim::Orientation;
use ae_sdk::anim::{AnimCmd, Axis, BoneAnim, BoneId, Layers, deg};
use ae_sdk::life::{Dying, Fate};
use ae_sdk::nav::{Body, Position, Team};
use ae_sdk::script::{self, Callins, Script, Unit, callin, on, parallel, with_death};
use ae_sdk::weapons::Attacked;
use ae_sdk::{Component, Entity, Run, system};

/// What makes an entity a lookout.
#[repr(C)]
#[derive(Clone, Copy, Component)]
pub struct Lookout {
    /// The shortest rest between two looks around. The longest is twice that.
    pub rests_ms: u32,
}

/// The callin of every lookout of a side when one of them was shot at.
const ALARM: u32 = callin::GAME << 4;

// ---- The systems ----

/// Starts and continues the script of every lookout.
#[system(
    read(Lookout, Position, Body, Layers, Health, Death),
    write(Script, Callins, FxSlots, Orientation),
    get(BoneId, BoneAnim),
    emits(AnimCmd)
)]
pub fn lookouts(run: &Run) {
    script::resume(run, lookout);
}

/// One lookout was shot at in the last tick: all of its side hear of it.
#[system(read(Lookout, Team, Attacked), write(Callins), without(Dying))]
pub fn alarms(run: &Run) {
    let (teams, attacked) = (run.read::<Team>(), run.read::<Attacked>());
    let callins = run.write::<Callins>();
    let shot_at = |i: usize| attacked[i].by != Entity(0) && attacked[i].at + 1 == run.tick();
    for i in run.rows() {
        if run.rows().any(|k| teams[k].ally == teams[i].ally && shot_at(k)) {
            callins[i].post(ALARM);
        }
    }
}

// ---- The script ----

/// A lookout from beginning to end: `lives` until it is killed, then `dies`.
pub async fn lookout(u: Unit) {
    with_death(u, lives, dies, CAP_MS).await;
}

/// It stands there, keeps watch, and shows when it is hurt.
async fn lives(u: Unit) {
    let n = names_of(u);
    u.set(Orientation::IDENTITY); // it faces east
    let _ = u.anim().play(0, n.idle);
    parallel!(
        // What moves its head: it looks around until there is an alarm.
        on! { ALARM => on_alarm(u, n), _ => look_around(u, n) },
        // What shows on it, beside that.
        on! { callin::HIT => on_hit(u, n) },
    )
    .await;
}

/// It rests a while, then turns its head left, right and back.
async fn look_around(u: Unit, n: Names) {
    let rests = u.get::<Lookout>().rests_ms;
    u.sleep(u.random(rests..2 * rests)).await;
    for angle in [50.0, -50.0, 0.0] {
        u.anim().turn(n.head, Axis::UP, deg(angle), deg(90.0)).fade_in(200);
        u.turned(n.head).await;
        u.sleep(500).await;
    }
    u.anim().release(n.head, 200);
}

/// Its head goes round and round, like a warning light, until three seconds after
/// the last alarm.
async fn on_alarm(u: Unit, n: Names) {
    u.anim().spin(n.head, Axis::UP, deg(360.0));
    u.sleep(3_000).await;
    u.anim().release(n.head, 200);
}

/// Sparks fly when it is hit. With less than half its health it smokes, too.
async fn on_hit(u: Unit, n: Names) {
    sparks(u, n);
    let health = u.get::<Health>();
    if health.hp < health.max / 2 {
        let _smoke = effect::hold(u, data::effect_id("damage_smoke"), at_chest(u, n), 0);
        u.sleep(5_000).await;
    } // `_smoke` ends here, and the smoke with it
}

/// Sparks for a second and a half, then it blows up. Nothing is left of it.
async fn dies(u: Unit) -> Fate {
    let n = names_of(u);
    u.anim().release(n.head, 200); // it may have been turning
    for _ in 0..3 {
        sparks(u, n);
        u.sleep(500).await;
    }
    // Its death weapon goes off, to look at (`blast` of deaths.rs, which only that file can call, also
    // hurts and pushes those near).
    let at = u.at_bone(n.spine, [0.0; 3]);
    let (weapon, r) = (u.get::<Death>().weapon, u.get::<Body>().radius);
    explode(u.entity(), Some(weapon), u.tick(), at.pos, r, n.spine);
    Fate::Remove
}

// ---- What the script uses ----

fn sparks(u: Unit, n: Names) {
    effect::spawn(u.tick(), data::effect_id("damage_sparks"), at_chest(u, n));
}

/// Where an effect starts: at its chest, at normal size, each a little different.
fn at_chest(u: Unit, n: Names) -> effect::At {
    effect::At::new(u.at_bone(n.chest, [0.0; 3]).pos, 1.0, u.seed())
}
```

Read it from `lookout` down. Each function does one thing, and each piece is from a step above:

| Function | What to look at | Step |
|---|---|---|
| `lookout` | The whole script. `with_death(u, lives, dies, CAP_MS)` runs `lives` until the unit is killed, drops it, and runs `dies`, for at most `CAP_MS` (8 seconds) | [8](#8-a-new-death) |
| `lives` | What it does once: `play(0, n.idle)` lets it stand and breathe ([Clips and layers](#clips-and-layers)). Then `parallel!` runs two `on!` side by side, for as long as it lives: one for its head, one for its smoke and sparks | [4](#4-when-something-happens) |
| `look_around` | The `_` of the first list. `turn` starts, `turned` waits. The rest comes from the unit's own component `Lookout` | [2](#2-a-first-script), [5](#5-look-at-the-unit) |
| `on_alarm` | `spin` never ends, so it waits for a time instead, then gives the head back. Each new alarm starts it again | [4](#4-when-something-happens) |
| `on_hit` | The smoke is on while `_smoke` exists | [7](#7-show-an-effect) |
| `dies` | Gives the head back first: `lives` may have been dropped in the middle of a turn | [8](#8-a-new-death) |
| `alarms` | A system, not a script: it posts the new callin `ALARM` | [6](#6-tell-a-script-something) |

The two lists run side by side, so they have different callins, and only one of them moves the head.

### The unit: `content/defs/units.json`

Add it to `"defs"`:

```json
"lookout": {
  "extends": "structure",
  "components": {
    "Armor": { "value": 2 },
    "Body": { "radius": 3.0 },
    "Death": { "weapon": "unit_death" },
    "FxSlots": {},
    "Health": { "hp": 1500, "max": 1500 },
    "Layers": { "model": "stan" },
    "Look": { "class": 4 },
    "Lookout": { "rests_ms": 3000 },
    "Orientation": {}
  }
}
```

`structure` is what the factories are made from too: something with health that stands still. The rest gives the lookout a
mech's body and what its script needs:

| Component | Why |
|---|---|
| `Script`, `Callins` (from `structure`) | Every entity with a script has them: where the script is, and the messages for it |
| `FxSlots` | The effects its script holds. Needed for `effect::hold` |
| `Layers`, `Orientation`, `Look` | Its model and the [clips it plays](#clips-and-layers), which way it faces, and which kind of unit it is drawn as |
| `Lookout` | Our own. It makes it a lookout, and has the number that `look_around` reads |

It has no `Weapons`, and the units' system `scripts` asks for those. So that one leaves lookouts alone, and `lookouts`
runs them.

### The rest: `src/lib.rs`

**1. Name the file**, next to the other `pub mod` lines, and its two systems, next to the other `use` lines:

```rust
pub mod lookout;
use lookout::{alarms, lookouts};
```

**2. Make room for the script.** A waiting script needs memory. The game sets it aside once, when it starts, as a row of
equal slots, one for each running script. `script_slots!` says how many slots, and which scripts have to fit:

```rust
ae_sdk::script_slots!(
    SLOTS,                           // how many scripts can run at once: 65,536
    with_death(unit_script::unit, deaths::death), // a unit: `unit` while it lives, then `death`
    deaths::building,                // a factory
    lookout::lookout,                // new: a lookout
    props::burning,                  // a tree on fire
    wreck_scripts::wreck             // a wreck
);
```

- **The first argument is a number.** Every unit, factory, wreck and burning tree takes one slot while its script runs.
  One more than that, and the game stops with `no script slot for entity ..`.
- **The others are the scripts**, each the function that a system gives to `script::resume`. This does not start them:
  the compiler only looks how much memory each needs, and makes the slots as large as the largest (now 544 bytes).
- **`with_death(life, death)`** stands for the pair that the system `scripts` gives to `resume_with_death`. It can be
  there once, as the first script. `lookout` calls `with_death` itself, so it is listed like any other.
- **Only whole scripts are listed.** `on_alarm` and `look_around` are parts of `lookout` and counted with it.

If you forget the line, the game stops with `the script future does not fit a slot`, or it happens to fit and works until
the script grows.

**3. Run the systems.** In `schedule!`, after `buildings`:

```rust
    buildings,
    alarms,
    lookouts,
```

`lookouts` calls `script::resume(run, lookout)`. For every entity with the components in its list, that starts the script
if it is new, and goes on with it if its wait is over.

**4. Put some on the map.** In `start`, below `spawn(faction.factory, ally, bx, by);`:

```rust
// Three lookouts, two thirds of the way to the enemy's base.
let (ex, ey) = at[1 - ally as usize];
for side in [-20.0, 0.0, 20.0] {
    spawn("lookout", ally, bx + (ex - bx) * 0.66, by + (ey - by) * 0.66 + side);
}
```

### See it run

```sh
cargo run --release --bin ae-client -- --battle --units 300 --camera 3631,2084,60,1.2,0.35
```

For half a minute the three look around. Then the enemy's army comes into range, all three heads go round, the first
begins to smoke, and soon they are gone.

### Things that are not units

A script does not need a unit. Trees get one when they catch fire, from a system that adds the components to them
([`props.rs`](src/props.rs)):

```rust
add(e, &Script::default());
add(e, &Callins::default());
add(e, &FxSlots::default());
```

The rest is as for the lookout: a function (`burning`), a line in `script_slots!`, and a system that calls `resume`
(`burning_props`). In these files the script's `Unit` is often called `w` (wood, wreck) instead of `u`. It is the same
thing: the entity that this copy of the script runs for.

## 10. How a unit fights

You need this only to change aiming or firing. The systems and the script take turns:

1. The system `acquire` picks a target, asks the weapon to aim in its direction, and posts `AIM`.
2. The script turns the chest and the gun arm (or the neck) until the gun points there. That is `on_aim`.
3. `on_aim` says that the weapon is aimed.
4. The system `fire` shoots once the weapon is loaded, and posts `FIRED`.
5. The script (`on_fired`) plays the recoil, on a [layer](#clips-and-layers) of its own. When the last target is
   gone `LOST` comes, and `on_lost` lowers the gun.

This `on_aim` turns only the chest, to show the idea (what it lacks comes further down):

```rust
async fn on_aim(u: Unit, n: Names) {
    let request = u.aim_request(0);
    let angle = aim_angle(Axis::UP, Axis::FORWARD, u.to_unit(request.to));
    u.anim().turn(n.chest, Axis::UP, angle, deg(180.0));
    u.turned(n.chest).await;
    u.aimed(request); // it may fire
}
```

- **`u.aim_request(weapon)`** is what the weapon was asked to do. Its `to` is where to point, as a direction in the world.
  `u.to_unit(request.to)` is the same direction as the unit sees it, and `aim_angle` the angle to turn by.
- **`u.aimed(request)`** is the answer: the weapon points there and may fire. Without it the unit aims forever and never
  shoots.

Some things to know:

- **A new request starts it again**, with the new direction. The bones go on from where they are. A unit is asked again
  three times a second, and every tick while its body turns.
- **So first look whether the gun points there already**, as the real `on_aim` does (`points_along`), and answer at once.
  Every turn takes at least a tick, and a unit that is asked every tick would otherwise never answer.
- **To turn two bones at once**, one of which carries the other, use `anim::after_turn(axis, angle, direction)`: the
  direction as the second one sees it when the first has turned.

All this is for the first weapon: the others aim by themselves.

## 11. Check your change

Scripts are part of the simulation, which has to come out the same on every machine. This runs a match on one worker
and on four, and must end with `digests equal at every worker count`:

```sh
cargo run --release --bin ae-headless -- --game skirmish --content games/skirmish/content --nav land \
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
| `u.callin(kinds)` | One of these callins comes. Takes them, and gives those that came |
| <code>u.until(&#124;&#124; condition)</code> | The condition holds. It is checked every tick, so prefer a callin |
| `on! { callin => function, .. }` | Never: it runs the function of each callin as it comes ([step 4](#4-when-something-happens)). `A \| B => ..` is one function for two, `A if condition => ..` only while the condition holds, `_ => ..` while no other runs |
| `parallel!(a, b, ..)` | All of them are done |
| `first!(a, b, ..)` | One is done; the others are dropped. Gives a tuple with `Some` in the place of that one. Up to eight |

### Animation

All start with `u.anim()`, and none of them waits.

| Call | What it does |
|---|---|
| `turn(bone, axis, angle, speed)` | Turns it to an angle from its rest position |
| `turn_by(bone, axis, angle, speed)` | Turns it by an angle from where it is |
| `turn_toward(bone, axis, direction, speed)` | Turns it to point somewhere |
| `spin(bone, axis, speed)`, `stop_spin(bone, slowing)` | Turns it forever |
| `move_to(bone, offset, speed)`, `scale_to(bone, factor, speed)` | Moves it, changes its size |
| `release(bone, ms)` | Gives it back to the clips |
| `play(layer, clip)` | Plays a clip, over and over: see [Clips and layers](#clips-and-layers) |
| `stop(layer, ms)` | Fades that clip out and empties the layer |

- Angles are in radians: write `deg(50.0)`.
- `Axis::UP` turns left (a negative angle: right), `Axis::RIGHT` tips up, `Axis::FORWARD` rolls.
- `.ramp(deg(360.0))` after a movement makes it start and stop softly.
- The simulation does not know how a playing clip moves the bones, only how scripts do.
  [animation.md](../../docs/animation.md) explains why.

### Clips and layers

A **clip** is a movement of the whole body that an artist made. It is stored in the model. Skirmish's units have four:
`Idle` (standing), `Run`, `Shoot` (the recoil) and `Death`. In a script they are `n.idle`, `n.run`, `n.shoot` and
`n.death`.

A unit often needs more than one at a time: it shoots while it runs. So it has four places for a clip, the **layers**
0 to 3, and each holds one clip or none. The first argument of `play` says which layer the clip goes on:

```rust
u.anim().play(SHOOT_LAYER, n.shoot).additive().once();
```

In Skirmish the layers of a living unit are used like this:

| Layer | Clip | Who plays it |
|---|---|---|
| 0 and 1 | `Idle` or `Run` | The system `face`, when the unit stops or starts to move |
| 2 (`SHOOT_LAYER`) | `Shoot` | The script `on_fired` |
| 3 | None | Free for you |

**How they become one pose.** The game starts from the model's rest position and goes through the layers from 0 to 3.
The next layer goes on top of what is there already, in one of two ways:

- **It covers it** (the usual way). The bones that the clip moves follow this clip, and no longer the ones below.
- **It is added to it**, with `.additive()`. The legs go on running, and the jerk of the shot comes on top. Without
  `.additive()` the `Shoot` clip would cover the run, and the unit would slide over the ground while it shoots.

Bones that a script moves, with `turn` for example, come last: no clip on any layer moves them until `release`. That is
why a gun keeps pointing at its target during the recoil.

**Why running and standing need two layers.** A layer holds one clip, so a new clip on the same layer replaces the old
one at once, and the body jumps. With two layers both are there for a moment: `Run` fades in on layer 1 over `Idle` on
layer 0. The next change goes the other way. `crossfade` in [`lib.rs`](src/lib.rs) does this.

These go after `play(..)`:

| Call | What it does |
|---|---|
| `.once()` | Plays it once, then stays on its last frame. Without it the clip repeats. `u.ended(layer)` waits for the end |
| `.additive()` | Adds it to the layers below instead of covering them |
| `.blend_in(ms)` | Fades it in over the layers below |
| `.speed(2.0)` | Plays it twice as fast. A negative number plays it backwards |

Which layer to take:

- **For a living unit, leave 0 and 1 to `face`.** What you play there is replaced when the unit starts or stops.
- **A unit that `face` does not move** has all four to itself. The [lookout](#9-a-complete-script) plays `Idle` on
  layer 0, and that is all it needs.

The component `Layers` holds the four layers, and also which model the unit has. That is why `units.json` sets the model
there: `"Layers": { "model": "stan" }`.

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
| `unit` | [`unit_script.rs`](src/unit_script.rs) | A living unit: runs its recoil and `fights` beside `damaged` or `wounded` |
| `fights` | [`unit_script.rs`](src/unit_script.rs) | The list of what a unit does with its body |
| `on_aim`, `on_lost`, `on_hit`, `on_fired` | [`unit_script.rs`](src/unit_script.rs) | Aims, lowers the gun, flinches, recoils. `on_hit` is short and good to read first |
| `damaged`, `wounded` | [`damage.rs`](src/damage.rs) | A mech sparks, smokes and burns; a beast bleeds |
| `death`: `machine`, `beast` | [`deaths.rs`](src/deaths.rs) | How a unit dies |
| `aircraft`, `dies` | [`air_script.rs`](src/air_script.rs) | An aircraft beats its wings if it has any, smokes and burns; killed, it falls and goes off where it lands |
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
| It does not compile: `unused .. that must be used` | An `.await` is missing there |
| `the script of entity .. never waits` | A `loop` with a way round without an `await` (a `continue` before it, an `if` around it), or an `on!` whose `_` function does not wait. The message begins with the file and line of a call in that loop |
| `the sim hangs: system ..`, after 10 seconds | The same, in a loop that does not use `u` at all. It names only the system that ran the script |
| A bone jerks back and forth | Two scripts move it: see [step 4](#4-when-something-happens) |
| A bone stays bent | It was never given back with `release` |
| A unit aims but never fires | Its `on_aim` lacks `u.aimed(request)`, never gets there, or is started again before it does: see [step 10](#10-how-a-unit-fights) |
| An effect does not show, or only for a moment | `let _ = effect::hold(..)` instead of `let _smoke = ..` |
| `system has no query term for T` | The script uses a component that its system does not declare |
| `the script future does not fit a slot` | The function given to `resume` is not in `script_slots!` |
| `no script slot for entity ..: all .. are in use` | More scripts at once than `SLOTS` |
| `heap_survived_an_await` in the backtrace | A `Vec`, `String` or `Box` was kept across an `await` |
| `a script waits for something that is not the engine's` | An `await` on something else |
| `a script holds more effects than it has slots for` | More than four at once |
| `model .. lacks a clip or bone the script uses` | A new model without one of the names `Names` needs |
