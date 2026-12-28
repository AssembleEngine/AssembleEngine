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
4. [Stop when something happens](#4-stop-when-something-happens)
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
- **Every way round a `loop` needs an `await`.** One without never ends, and the game stops with an error
  ([When it goes wrong](#when-it-goes-wrong)).
- **The world changes while you wait.** What you read before an `await` may be out of date after it: read it again.

## 4. Stop when something happens

The script has a fault. `fights` moves the head too: some mechs aim with it, and all flinch with it when they are hit.
Now two scripts turn the same head, and each undoes the other. A mech should look around only while it has nothing
better to do, and stop at once when it has.

Two more pieces are needed.

**A callin** is a message to a unit's script: "you were hit" (`callin::HIT`), "aim at something" (`callin::AIM`).
`u.callin(kinds).await` waits for one and tells which came. `WAKE` in `lib.rs` holds all those that `fights` waits for.

**`race!(a, b)`** runs things side by side, like `join!`, but only until **one** of them is done. The others are dropped
where they stand. The result has a place for each, in the same order: `Some` of what the finished one gave, `None` for
the rest. So its first place tells whether the first one won.

Together they say "look around until something happens". First undo the change in `unit`, so that it reads
`join!(fights(u, n), damage::damaged(u, n))` again. The place for `look_around` is the loop in `fights`, so read that
first. In its simplest form it would wait for a callin, deal with it, and wait for another:

```rust
loop {
    let c = u.callin(WAKE).await;
    if c & callin::HIT != 0 {
        flinch(u, n).await; // jerks the head up and back
    }
    // ... and so on for the other callins: recoil, aim, lower the gun
}
```

Callins are bits of one number, so several can come at once. `c & callin::HIT != 0` asks whether `HIT` is among them.

This loop has a fault. A flinch takes a moment, and the unit may be hit again before it is over. `flinch` listens for
that: it stops where it is and returns the callin that stopped it, here `HIT`, or 0 if it got to its end. The loop above
throws that answer away. The game does not send the callin a second time, so the second hit is forgotten, and the head
stays bent halfway.

So the real loop has a variable for it, `unhandled`: **the callins that cut the last action short, to be dealt with in
the next round.**

```rust
let mut unhandled = 0; // 0: nothing was cut short
loop {
    let c = match core::mem::take(&mut unhandled) {
        0 => u.callin(WAKE).await, // nothing left from the last round: wait
        c => c,                    // something left: deal with it now, do not wait
    };
    if c & callin::HIT != 0 {
        unhandled |= flinch(u, n).await; // keep what cut the flinch short
    }
    // ...
}
```

`core::mem::take(&mut unhandled)` is plain Rust: it reads `unhandled` and sets it back to 0, so that nothing is dealt
with twice.

A unit that is hit twice, step by step:

| What happens | What the loop does | `unhandled` after it |
|---|---|---|
| The first hit | The wait ends with `HIT`. The flinch starts | 0 |
| The second hit, in the middle of the flinch | `flinch` stops and returns `HIT` | `HIT` |
| The next round starts | It takes `HIT` out of `unhandled` and does not wait. A new flinch starts | 0 |
| No more hits | The flinch gets to its end and returns 0 | 0 |
| The next round starts | `unhandled` is 0: it waits for a callin | 0 |

So the `0 =>` line is where the unit has nothing to do. Let it look around there:

```rust
let c = match core::mem::take(&mut unhandled) {
    0 => {
        let (came, _) = race!(u.callin(WAKE), look_around(u, n)).await;
        u.anim().release(n.head, 200);
        came.unwrap_or(0)
    }
    c => c,
};
```

`came` is `Some` of the callins that came. (It cannot be `None` here: `look_around` never ends by itself.)

When a callin comes, `look_around` is dropped in the middle of whatever it was waiting for. The head may be half turned
then, so whoever drops it gives the head back. `fights` goes on with the callins as before.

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
| `u.set(Orientation::IDENTITY)` | Replaces the unit's own |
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

`get` needs the component under `read` or `write`, `update` and `set` under `write`, and `get_of` under `get`. `Health` is there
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

Effects have names, in [`effects.json`](content/data/effects.json). To start one you say which, where, how large, and
give it a seed. This function does so for any effect, at the chest of the unit:

```rust
/// Where `effect` starts: at its chest, at normal size, each a little different.
fn at_chest(u: Unit, n: Names, effect: u32) -> effect::At {
    let chest = u.at_bone(n.spine2, [0.0; 3]);
    let seed = fx::seed(u.entity(), u.tick(), effect as u64, n.spine2);
    effect::At::new(chest.pos, 1.0, seed)
}
```

| Code | Meaning |
|---|---|
| `u.at_bone(n.spine2, [0.0; 3])` | Where the unit's chest is now. The second value is an offset from there, in metres. `.pos` is the point in the world |
| `fx::seed(entity, tick, effect, salt)` | A number that is different for each unit, tick, effect and `salt`, so that no two sparks look the same |
| `effect::At::new(pos, scale, seed)` | The place, the size (`1.0`: as in the file) and the seed, together |

There are two kinds of effects.

**Over by itself**, such as sparks. `effect::spawn(tick, effect, at)` starts it, and that is all:

```rust
fn sparks(u: Unit, n: Names) {
    let sparks = data::effect_id("damage_sparks");
    effect::spawn(u.tick(), sparks, at_chest(u, n, sparks));
}
```

**On until you stop it**, such as smoke or fire. It is marked `"held": true` in the file. `effect::hold` starts it and
gives you a value, and the effect is on for as long as you keep that value. This script smokes for five seconds after a
hit, if the unit is badly hurt:

```rust
/// Sparks fly when it is hit. With less than half its health it smokes, too.
async fn shows_hits(u: Unit, n: Names) {
    loop {
        u.callin(callin::HIT).await;
        sparks(u, n);
        let health = u.get::<Health>();
        if health.hp < health.max / 2 {
            let smoke = data::effect_id("damage_smoke");
            let _smoke = effect::hold(u, smoke, at_chest(u, n, smoke), 0);
            u.sleep(5_000).await;
        } // `_smoke` ends here, and the smoke with it
    }
}
```

The arguments of `effect::hold(u, effect, at, ms)`:

| Argument | Meaning |
|---|---|
| `u` | The unit whose script holds the effect. When the unit is gone, so is the effect |
| `effect`, `at` | Which and where, as for `spawn` |
| `ms` | 0. Only an effect that builds up to something, such as a wreck's fire before it explodes, needs the time until then |

There is no call to stop it. It ends when the variable does: at the end of the block, when a `race!` drops the script,
or when the unit dies. The name matters: `let _smoke` keeps it, but `let _ = ..` drops it at once. A script can hold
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

use crate::{CAP_MS, Death, FxSlots, Health, Names, between, data, effect, explode, names_of};
use ae_sdk::aim::Orientation;
use ae_sdk::anim::{AnimCmd, Axis, BoneAnim, BoneId, Layers, deg};
use ae_sdk::life::{Dying, Fate};
use ae_sdk::nav::{Body, Position, Team};
use ae_sdk::script::{self, Callins, Script, Unit, callin, join, race, with_death};
use ae_sdk::weapons::Attacked;
use ae_sdk::{Component, Entity, Run, fx, system};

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
    join!(watches(u, n), shows_hits(u, n)).await;
}

/// It looks around, over and over, until there is an alarm.
async fn watches(u: Unit, n: Names) {
    loop {
        let (alarm, _) = race!(u.callin(ALARM), look_around(u, n)).await;
        if alarm.is_some() {
            warns(u, n).await;
        }
    }
}

/// It rests a while, then turns its head left, right and back.
async fn look_around(u: Unit, n: Names) {
    let rests = u.get::<Lookout>().rests_ms;
    u.sleep(between(u, [rests, 2 * rests], 40)).await;
    for angle in [50.0, -50.0, 0.0] {
        u.anim().turn(n.head, Axis::UP, deg(angle), deg(90.0)).fade_in(200);
        u.turned(n.head).await;
        u.sleep(500).await;
    }
    u.anim().release(n.head, 200);
}

/// Its head goes round and round for three seconds, like a warning light.
async fn warns(u: Unit, n: Names) {
    u.anim().spin(n.head, Axis::UP, deg(360.0));
    u.sleep(3_000).await;
    u.anim().release(n.head, 200);
}

/// Sparks fly when it is hit. With less than half its health it smokes, too.
async fn shows_hits(u: Unit, n: Names) {
    loop {
        u.callin(callin::HIT).await;
        sparks(u, n);
        let health = u.get::<Health>();
        if health.hp < health.max / 2 {
            let smoke = data::effect_id("damage_smoke");
            let _smoke = effect::hold(u, smoke, at_chest(u, n, smoke), 0);
            u.sleep(5_000).await;
        } // `_smoke` ends here, and the smoke with it
    }
}

/// Sparks for a second and a half, then it blows up. Nothing is left of it.
async fn dies(u: Unit) -> Fate {
    let n = names_of(u);
    u.anim().release(n.head, 200); // it may have been turning
    for _ in 0..3 {
        sparks(u, n);
        u.sleep(500).await;
    }
    // Its death weapon goes off (this is `blast` of deaths.rs, which only that file can call).
    let at = u.at_bone(n.spine, [0.0; 3]);
    let (weapon, r) = (u.get::<Death>().weapon, u.get::<Body>().radius);
    explode(u.entity(), Some(weapon), u.tick(), at.pos, r, n.spine);
    Fate::Remove
}

// ---- What the script uses ----

fn sparks(u: Unit, n: Names) {
    let sparks = data::effect_id("damage_sparks");
    effect::spawn(u.tick(), sparks, at_chest(u, n, sparks));
}

/// Where `effect` starts: at its chest, at normal size, each a little different.
fn at_chest(u: Unit, n: Names, effect: u32) -> effect::At {
    let chest = u.at_bone(n.spine2, [0.0; 3]);
    let seed = fx::seed(u.entity(), u.tick(), effect as u64, n.spine2);
    effect::At::new(chest.pos, 1.0, seed)
}
```

Read it from `lookout` down. Each function does one thing, and each piece is from a step above:

| Function | What to look at | Step |
|---|---|---|
| `lookout` | The whole script. `with_death(u, lives, dies, CAP_MS)` runs `lives` until the unit is killed, drops it, and runs `dies`, for at most `CAP_MS` (8 seconds) | [8](#8-a-new-death) |
| `lives` | What it does once. Then `join!` runs two parts side by side, for as long as it lives | [2](#2-a-first-script) |
| `watches` | `race!`: look around, but drop that when the alarm comes | [4](#4-stop-when-something-happens) |
| `look_around` | `turn` starts, `turned` waits. The rest comes from the unit's own component `Lookout` | [2](#2-a-first-script), [5](#5-look-at-the-unit) |
| `warns` | `spin` never ends, so it waits for a time instead, then gives the head back | [2](#2-a-first-script) |
| `shows_hits` | Waits for the engine's callin `HIT`; the smoke is on while `_smoke` exists | [7](#7-show-an-effect) |
| `dies` | Gives the head back first: `lives` may have been dropped in the middle of a turn | [8](#8-a-new-death) |
| `alarms` | A system, not a script: it posts the new callin `ALARM` | [6](#6-tell-a-script-something) |

`watches` and `shows_hits` run side by side, so they wait for different callins (`ALARM` and `HIT`) and only one of them
moves the head.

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
| `Layers`, `Orientation`, `Look` | Its model, which way it faces, and which kind of unit it is drawn as |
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
    with_death(unit, deaths::death), // a unit: `unit` while it lives, then `deaths::death`
    deaths::building,                // a factory
    lookout::lookout,                // new: a lookout
    props::burning,                  // a tree on fire
    wreck_scripts::wreck             // a wreck
);
```

- **The first argument is a number.** Every unit, factory, wreck and burning tree takes one slot while its script runs.
  One more than that, and the game stops with `no script slot for entity ..`.
- **The others are the scripts**, each the function that a system gives to `script::resume`. This does not start them:
  the compiler only looks how much memory each needs, and makes the slots as large as the largest (now 528 bytes).
- **`with_death(life, death)`** stands for the pair that the system `scripts` gives to `resume_with_death`. It can be
  there once, as the first script. `lookout` calls `with_death` itself, so it is listed like any other.
- **Only whole scripts are listed.** `watches` and `look_around` are parts of `lookout` and counted with it.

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
cargo run --release -p ae-client -- --battle --units 300 --camera 3631,2084,60,1.2,0.35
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
| `race!(a, b, ..)` | One is done; the others are dropped. Gives a tuple with `Some` in the place of that one. Up to eight |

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
| It does not compile: `unused .. that must be used` | An `.await` is missing there |
| `the script of entity .. never waits` | A `loop` with a way round without an `await` (a `continue` before it, an `if` around it), or with one that is over at once. The message begins with the file and line of a call in that loop |
| `the sim hangs: system ..`, after 10 seconds | The same, in a loop that does not use `u` at all. It names only the system that ran the script |
| A bone jerks to and fro | Two scripts move it: see [step 4](#4-stop-when-something-happens) |
| A bone stays bent | It was never given back with `release` |
| A unit aims but never fires | The script does not answer with `set_aimed` |
| An effect does not show, or only for a moment | `let _ = effect::hold(..)` instead of `let _smoke = ..` |
| `system has no query term for T` | The script uses a component that its system does not declare |
| `the script future does not fit a slot` | The function given to `resume` is not in `script_slots!` |
| `no script slot for entity ..: all .. are in use` | More scripts at once than `SLOTS` |
| `heap_survived_an_await` in the backtrace | A `Vec`, `String` or `Box` was kept across an `await` |
| `a script waits for something that is not the engine's` | An `await` on something else |
| `a script holds more effects than it has slots for` | More than four at once |
| `model .. lacks a clip or bone the script uses` | A new model without one of the names `Names` needs |
