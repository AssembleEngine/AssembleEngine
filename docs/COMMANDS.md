# Unit commands

Skirmish's command system: what a player can order, how an order travels from the client module to
the sim, what each unit does with it, and how orders are drawn. The research behind it is in
`docs/research/` (`commands-recoil-bar-zk.md`, `commands-other-rts.md`,
`commands-commercial-rts.md`); claims there marked unverified are not used as precedent here.

## What it takes from other games

- **Fight** (Recoil `ExecuteFight`): an attack-move that keeps to its way. The unit engages what it
  meets, drops a chase that strays too far from the line it travels, and goes back to the line
  before going on.
- **Chained moves** (Recoil `CalculateCancelDistance`): a waypoint with another behind it is done
  within a few metres, so units cut corners instead of stopping. Shift-clicking a queued point again
  removes it. Space inserts at the front (Zero-K `cmd_commandinsert`).
- **Line moves** (Zero-K/BAR `cmd_customformations2`): places evenly by arc length along the drawn
  line, rows behind it when it is too short; the best assignment for small groups, an uncrossed one
  for large groups. A single unit follows the line as waypoints.
- **Orders on the wire** (0 A.D. `Commands.js`, Homeworld `CommandNetwork.h`): one order for the
  selection with its unit ids, expanded per unit in the sim; the selection stays out of the sim.
- **Patrol** (Recoil `ExecutePatrol`), **guard** (Recoil `ExecuteGuard`, Red Alert's leash), **area
  attack** (Recoil `SelectAttackNet`).
- **Drawing** (Recoil `CommandDrawer`, Zero-K `unit_showallcommands_2`, customformations2's
  preview): queue lines by kind's colour, all own units' while Shift is held, a dot per place of the
  line being drawn, a mark where an order was given.

## Commands

`ae_skirmish_components::command`:

| Kind | Target | What the unit does |
|---|---|---|
| `MOVE` | point | Goes there; its weapons fire at what comes in range on the way, nothing is chased. |
| `FIGHT` | point | Goes there, engaging on its way (below). |
| `ATTACK` | unit | Goes after it until it is gone. |
| `AREA` | circle | Attacks the nearest enemy in the circle, then the next; done when none is left. |
| `GROUND` | point | Goes within range, stops and shoots at the ground there, until told otherwise; about 5 s (`BARRAGE`) with another command behind it. |
| `PATROL` | point | A fight to the point; then the point goes to the back of the queue. |
| `GUARD` | own unit | Stays near it, follows it, attacks what attacked it; done when it is gone. |
| `STOP` | — | Clears the queue and stops. |
| `STANCE` | — | Fire state and hold position; the queue stays. |

Options (`options`, bits): `APPEND` (Shift), `FRONT` (Space: insert before the head, which resumes
after), `TOGGLE` (a Shift-click: remove a queued entry of the same kind within `CANCEL`, 4 m,
instead of adding), `LINE` (the order's points are a drawn line).

Not built: wait, speed matching (nav has no per-unit wanted speed), kiting by a unit with no orders,
target priority beyond the nearest the unit can shoot.

## The wire

Three command streams (`#[component(event, command)]`, each with a `#[field(sender)]`: the runtime
stamps the sender and drops records of the wrong size):

- `Order` (80 bytes): `kind`, `options`, `x`, `y`, `target`, `radius`, the sender's `seq`, `count`
  (units), `points` (of a line), the first `ORDER_UNITS` (4) unit ids inline.
- `OrderUnits` (72 bytes): `seq` and 8 more unit ids.
- `OrderPath` (80 bytes): `seq`, `part` and 8 of the line's points.

A click on up to 4 units is one record; 20 units are 3. The client module sends the parts before the
order; commands of a tick reach the sim in bundle order, so (sender, `seq`) pairs them. The bots
(`ae_bot::order`) send the same records.

`issue` (a row-less system before `orders`) gathers each order with its parts and drops what does
not add up: a missing part, more than `MAX_POINTS` (64) points, more than `MAX_ORDER_UNITS` units, a
point off the map; units that are not the sender's, or have no queue, are left out. It emits one
`UnitOrder` per unit:

- the order as given;
- a `LINE` for one unit: the line as waypoints at least `ROUTE_STEP` (24 m) apart, at most the queue's
  length;
- a `LINE` for more: each unit's place along the line (`formation`), from its position, or with
  `APPEND` from its last queued point.

A `GUARD` of a unit that is not the sender's is dropped.

### Formation

`ae_skirmish_components::formation` is plain Rust over `ae_sdk::math`: it builds in the sim under its
float rules and in the client module, which draws the same places as a preview.

1. Spacing: 2.35 × the group's largest body radius, at least 2 m (nav's formation rule).
2. Places: evenly by arc length along the line when it is long enough; otherwise rows that fit on
   the line, the further rows a spacing behind it on the group's side, a short last row spread along
   the line.
3. Assignment, by straight-line distance from each unit's start:
   - up to `OPTIMAL` (48) units: the least total distance, exactly (Hungarian);
   - more: units in fan order about a focal point behind the line and places in line order, then
     any two within `SWAP_WINDOW` (8) in that order swapped while that shortens their sum, and, up to
     `UNCROSS` (1,024) units, any two whose paths cross swapped until none do. In integers (the sim's
     guest checks every float operation for a NaN), and after the first pass only the pairs with a
     path the last one changed.

The host tests (`client/skirmish/src/formation_tests.rs`) check the exact assignment against every
permutation for small groups, that no two paths cross for 120 and 600 units, and that the paths of
200 to 10,000 units are in all no longer than when the search was tuned (within a thousandth).

`issue` marks each unit's point as its own place (`options::LINE` in its `UnitOrder`,
`entry::PLACE` in its queue), and `orders` gives nav a `MoveOrder::place` for it, all of an
allyteam's of one tick in one group. Nav (`NavService::plan_places`) has each unit stand exactly on
its place, or in the nearest cell it can when that is blocked, and shares routes: the places in one
square of 64 cells (in sight of the one in their middle) have one. A terrain repair plans them again
from the places they hold.

With a group a unit, as first built, each unit needed a route context of its own, and nav builds at
most 24 a tick: units stood without a route for as long as that took. Counts of `line_move_nav_cost`
with `AE_LINE_COUNTS=1` (`ae_services --test skirmish`, both sides' 10,000 units ordered along an
800 m line each, and 1,000 of one side's), which do not depend on the machine:

| | before | now |
|---|---|---|
| Units without a route 2, 10, 50 ticks after, of 20,000 | 14,849, 12,770, 8,821 | 9,986, 5, 34 |
| The same of 1,000 | 270, 0, 0 | 0, 0, 0 |
| Live nav commands (mean), of 20,000 | 17,738 | 2 |
| `issue`'s instructions on the order's tick, 20,000 units | 1,665 M | 132 M |
| The same for 1,000 | 516 M | 126 M |

Times (`line_move_nav_cost`, release, 8 workers, medians over the 450 ticks after the order; before on
2026-12-23, now on 2026-12-24, three runs of each, alternated):

| | line, before | line, now | one point, now |
|---|---|---|---|
| Nav a tick, 20,000 units | 24.4–25.4 ms | 4.2–4.3 ms | 4.1–4.2 ms |
| The whole tick, 20,000 | 34.7–35.1 ms | 12.6–13.2 ms | 13.7–14.2 ms |
| The order's tick, 20,000 | 107–109 ms | 27–29 ms | 19–20 ms |
| Nav a tick, 1,000 | 2.6 ms | 2.1 ms | 2.1–2.2 ms |
| The order's tick, 1,000 | 39–48 ms | 22–23 ms | 16–19 ms |

Single ticks are longer. Nav plans the command on the tick after the order's, and again when terrain
under it changes. For the 20,000 its worst ticks are 24–27 ms, for a line and for one
point alike (the whole tick's worst 42–46 ms). To one point the first took 64–66 ms and the 41st
108–109 ms before the search for the units' places around the point (`generate_slots`) walked only the
rings' own cells, and only on the map (190 M instructions over the run in place of 5,199 M, with the
same results). A line's first tick took 122–129 ms until the search
for a cell for the 4,269 of a side's 10,000 units whose places are on ground they cannot use was made
cheaper (579 M instructions over the run in place of 4,420 M, with the same results).

## The queue

`Queue` (688 bytes, `view = "owner"`) holds `QUEUE` (32) entries: a kind word (bits 0..8 the kind,
8..24 an `AREA`'s radius in whole metres, 24 a place of the unit's own on a line, `entry`), a point and a unit; then the head's state, the
enemy being chased, the last nav order, where the head's way starts (`from_x`, `from_y`) and how short
of its enemy an attacker last arrived.

- **Replace** clears and pushes; **append** pushes (dropped when full); **front** inserts before the
  head (a full queue drops its last entry); **toggle** removes the first entry of the same kind within
  `CANCEL` of the point, or with the same unit, instead of adding.
- A `MOVE`, `FIGHT` or `PATROL` head with another point behind it is done within `CUT` (6 m) of its
  point, or two of the unit's radii if more; the last waits for nav's arrival.
- `FIGHT` looks for the nearest enemy around the unit (every 8 ticks, staggered). While heading on
  its way, the start of the way is where the unit stands, so the line it keeps to follows nav's path
  round obstacles. Within `Engage::a` it holds and fires; beyond, it chases while the enemy is within
  `Engage::b + FIGHT_STRAY` (40 m) of the line from that start to the point (with hold position, never).
  With no enemy left and more than `REJOIN` (24 m) off the line (and not behind its start), it goes back to the line,
  `REJOIN_AHEAD` (16 m) on from its nearest point, then on.
- `PATROL` on arrival goes to the back of the queue. A patrol given without `APPEND` first queues the
  unit's last point (or where it stands) as a patrol point, so the unit goes back and forth.
- `GUARD` stays within `GUARD_NEAR` (16 m, or three of its radii) of its unit and follows it; what hit
  the unit in the last `GUARD_RECENT` (2 s) and is within the guard's reach plus `FIGHT_STRAY` of it is
  attacked.
- `AREA` takes the nearest enemy in the circle that its first weapon can shoot, attacks it as
  `ATTACK` does, then the next; with none, it is popped.
- `GROUND` goes within range of its point as `ATTACK` does of its enemy, by the first slot that can
  shoot at ground (or water, where the point is under it). It is over when the unit cannot get there,
  or when its line of fire has been blocked for the unit's patience by anything but an ally.

The game's `acquire` and `fire` read the queue through `commands::told`: the head's unit, or the enemy
an area or a guard took; and `commands::told_ground`: the head's point, which `acquire` gives every
slot that can shoot at it before any enemy. They aim as high as the ground was when they began (or is,
if that is higher), since the shots dig it.

## Kiting

As in Zero-K, a unit keeps out of reach of what it outranges by itself. It applies to a unit that has
stopped to shoot on `FIGHT`, `PATROL`, `ATTACK`, `AREA` or `GUARD`; not on `MOVE` or `GROUND`, not with
no orders, and not while it holds its position (H), which is how a player turns it off.

- An enemy's reach is its farthest slot's (`Engage::reach`). The unit outranges it when that reach plus
  `KITE_CLEAR` (8 m) is less than 0.9 of the reach of its own first weapon (`Engage::a`). With today's
  units that is mainly `heavy` and `orc`, and `gunner` and `demon`, against `scout` and `alien`.
- Ships and submarines do not (`Standard::engage` gives them `Engage::HOLD_AT`): they stand and shoot. Nav moves
  a unit any way at once, so a 41 m hull that went astern at full speed as it fired looked pushed over ice by its guns.
- Every 8 ticks (staggered) it looks for the nearest such enemy. One nearer than its reach plus
  `KITE_CLEAR` makes the unit back off straight away from it (`state::BACK`): at most 48 m at a time, no
  farther than it still shoots from, and at most 80 m from where it stopped to shoot.
- It runs backwards, facing its target and firing, then stands and shoots until the next one comes near.
  A step that leads nowhere, that nav has no route for at once, or that takes more than 5 s makes it
  stand for 4 s.
- The steps back, and the ways back to a fight's line, are `MoveOrder::place`s, so units bound for the
  same part of the map share a route.
- In a battle of 10,000 a side that starts with the armies in range, where half of the units kite
  (counts, 2026-12-24), the simulation's 1,500 ticks take 1,298 G instructions against 905 G without
  kiting: the battle lasts longer, more units live and they move. Nav is asked for 45 routes a tick more than it
  has built, on average (835 at most; it builds 24 a tick), against 0.3 without. Each step back asks
  for one, though most units walk straight there.
- Timed in the client (2026-12-24, idle PC: Ryzen 9 5900X, RTX 3060 Ti, release): 10,000 a side, bots on
  both sides, the discs starting 50 m apart, maximized window without v-sync, 8 sim workers, ticks 301 to
  about 1,787, two runs each. Without kiting is the same build with it switched off; master is b59c1ee4
  with the wreck fix.

  | | Tick with stream, median | p99 | Ticks over 33.3 ms | Nav, median | Frame, p95 | Frame, p99 | Frames a second |
  |---|---|---|---|---|---|---|---|
  | With kiting | 19.6, 19.7 ms | 40.6, 40.3 | 25, 25 | 8.3, 8.2 ms | 32.1, 34.3 ms | 34.1, 38.1 | 61.9, 52.0 |
  | Without | 20.6, 19.6 ms | 41.9, 40.0 | 25, 25 | 8.3, 8.1 ms | 34.8, 34.9 ms | 38.1, 38.5 | 51.4, 50.6 |
  | Master | 17.9, 17.9 ms | 38.7, 38.2 | 20, 22 | 7.3, 7.3 ms | 34.9, 31.3 ms | 37.7, 33.7 | 50.1, 60.4 |

  Kiting costs nothing measurable here: 76 to 241 units were stepping back at a time (sampled every 200
  ticks). The branch's tick is about 1.8 ms longer than master's, 1.0 of it nav and 0.7 the stream. Frame
  times differ more between two runs of one version than between versions. The longest frames, 20 to 30 ms
  of the render thread's CPU once a tick, are the ones that take a new tick: over half of each was the
  grouping of the zoomed-out icons, since cut to 4.2 ms (`docs/PLAN.md` § Unit commands has
  the tick's and the frame's parts). No longer battle was timed.

## The engine side

Nothing in the engine names a game command.

- `ae-ui-sdk` (`VERSION` 10): `Command::Cursor` shows the pointer as a PNG strip of the package's
  `ui/` (its frames, their time, its size and hot spot), or as the system's. SDL makes it a system
  cursor (`SdlWindow::set_cursor`), so it follows the mouse with no lag; where the platform cannot
  animate one, its first frame shows. `guest::send(stream, bytes)` queues command records for the sim
  (`stream` a component id) with the epoch they were made in; `guest::ground(pixels)` gives the ground
  point under each screen point (the client's ray march on the HUD's camera), or none.
- The client (`bins/ae-client/src/sim.rs`) checks that the stream is a command stream and the records
  fit it, drops records from before an observer change, and splits them into `TickBundle` commands.
- Keys: the camera pans with the arrows and the screen's edge (Ctrl+arrows orbit and tilt); the
  engine's letter keys take Ctrl. Plain letters are the module's.

## The client module

`client/skirmish/src/command.rs` (`Intent`), wired by `ui.rs`:

- **Buttons.** The module claims left and right; middle-drag orbits the camera. Left selects, or
  gives the armed command. Right click gives the smart order: an enemy under the pointer `ATTACK`, an
  own unit `GUARD`, the ground `MOVE` (with Ctrl `FIGHT`). Right-drag draws a line for the armed
  command or `MOVE`; with `ATTACK` armed a click on
  the ground gives `GROUND` and a drag draws an `AREA`'s circle. A right click disarms.
- **Keys** (BAR's): A attack, F fight, M move, P patrol, G guard arm a command; S stops; H toggles
  hold position. Shift queues (and keeps the command armed); Space held puts the order first.
- **Pointer.** While a command is armed the pointer over the world is that command's, animated (12
  frames, 0.84 s a round), in the command's colour: move, fight, attack, patrol, guard. Over a panel
  it is the system's, except during a drag. With units selected and nothing armed, the pointer
  over an enemy is the attack's, as the right button there gives an attack; the enemy under it is
  looked for when the pointer moved or a new tick came, not while a box is being dragged. The
  images are `ui/cursors/*.png`, written by `tools/cursors/draw.py` (chosen from three looks on
  2026-12-24).
- **Command card** (`ui/commands.rml`, bottom middle, while units are selected): the commands, the
  fire states and hold position. Stance orders keep each unit's other half: units that end up alike
  share one order. The module keeps the stances it gave (the sim's `Stance` does not reach it).
- **Drawing** (`orders.rs`, the `orders` pass on the display image after the icons, over
  everything): each selected unit's queue (every own unit's while Shift is held) from the unit
  through its points, targets where the feed has them, a marker at each point, an area's circle, a
  patrol's way back to its first point; a segment shared by many units is drawn once. While a line
  is being drawn: the line and a dot per place the group will stand in. Where an order was given: a
  ring that fades in 0.6 s. Colours by kind: move green, fight violet, attack red, patrol blue, guard
  cyan. A queue's segment is faint at the unit's end and bright at the command's point, with no rim
  (chosen from eight looks in A/B captures on 2026-12-23); the line being drawn, circles and marks
  are even. The units drawn only for Shift get thin, fainter
  lines, bundled: those standing in one square of 16 m with commands of a kind in one square share a
  line, from their middle to the commands', and those commands a marker (a unit alone has its exact
  way). Segments follow the ground in 2, 8 or 32 pieces by length. A frame holds 32,768 items: the line being drawn and the marks first, then
  the selected units' queues, then the rest.
  - **Targets.** Every unit, spot and area the own units are ordered to attack (`ATTACK`, `GROUND`,
    `AREA`, queued ones too) has a red cross-hair on it that opens and closes like the attack pointer,
    until no unit has the order any more, whatever is selected; an area also its circle. On a unit it
    follows the unit, and seen from near it is as large as the unit's body. Targets units pick
    themselves (fight, patrol, guard, idle) have none. The queues are read for it once a tick.
  - `orders.demo=1` draws every own unit's queue, a third of them (by place) as selected, a line
    drawn ahead of those and a cross-hair on every eighth enemy; `orders.demo=2` draws them with none selected (captures, benchmarks).
  - Measured on 2026-12-24 (`ae-client --bench battle-mech --bench-vision`, RTX 3060 Ti, three runs
    of each, alternated), 10,000 own units with queues at tick 300:

    | | `orders` pass | `gpu_total` | render CPU's frame |
    |---|---|---|---|
    | No lines | 5 µs | 1.57–1.58 ms | 0.43–0.44 ms |
    | Shift, none selected (`orders.demo=2`) | 0.36–0.52 ms | 1.93–2.09 ms | 1.64–1.65 ms |
    | Shift, a third selected (`orders.demo=1`) | 0.61–0.65 ms | 2.19–2.22 ms | 1.91–1.93 ms |
    | The same before the bundling | 0.94–0.97 ms | 2.51–2.54 ms | 3.03–3.08 ms |

    In `live-fox`, whose own side has no queues, the pass took 17 µs (2026-12-23, before the bundling).

## Decided (2026-12-23)

- The module takes the right button: right-drag draws a line; middle-drag still orbits.
- Hotkeys are the BAR letters; the camera pans with the arrows and the screen's edge; the engine's
  letter keys take Ctrl.
- The queue holds 32 entries.
- The lines are faint at the unit and bright at the command's point. The other looks tried (a solid
  line in a dark rim, flowing dashes, flowing chevrons, round dots, a glow, and chevrons only on the
  line being drawn) were removed.
- A line move's assignment, its routes in nav and the lines drawn for Shift are made cheap before the
  branch merges.
