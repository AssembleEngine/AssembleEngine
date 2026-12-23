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
| `PATROL` | point | A fight to the point; then the point goes to the back of the queue. |
| `GUARD` | own unit | Stays near it, follows it, attacks what attacked it; done when it is gone. |
| `STOP` | — | Clears the queue and stops. |
| `STANCE` | — | Fire state and hold position; the queue stays. |

Options (`options`, bits): `APPEND` (Shift), `FRONT` (Space: insert before the head, which resumes
after), `TOGGLE` (a Shift-click: remove a queued entry of the same kind within `CANCEL`, 4 m,
instead of adding), `LINE` (the order's points are a drawn line).

Not built: attack ground (`acquire`, the scripts' aim and `fire` need a point target), wait, speed
matching (nav has no per-unit wanted speed), kiting (`Engage::KITE` is held as `HOLD_AT`), target
priority beyond the nearest the unit can shoot.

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
     Hungarian within chunks of `CHUNK` (32), swaps within a window, and, up to `UNCROSS` (1,024)
     units, any two pairs whose paths cross swapped until none do.

The host tests (`client/skirmish/src/formation_tests.rs`) check the exact assignment against every
permutation for small groups and that no two paths cross for 120 and 600 units on lines, arcs and
zigzags.

Each unit goes to its own point, so each gets its own nav group (nav keys a route context by its
goal). Measured on
2026-12-23 (`ae_services --test skirmish line_move_nav_cost`, release, 8 workers, three runs of each, alternated): with both
sides' 10,000 units ordered at once, along an 800 m line each nav takes 24.4–25.4 ms a tick (median
over the 450 ticks after the order) against 4.1–4.2 ms for the same units sent to one point, and
the whole tick 34.7–35.1 ms against 13.9–14.2 ms, past the 33 ms a 30 Hz tick has. Nav's time stays at that level through the 450 ticks (medians
of ticks 1–50, 201–250 and 401–450: 25.2–25.6, 24.0–24.5, 22.9–23.4 ms), not only after the order.
The order's own tick takes 107–109 ms against 18–19 ms, almost all of it in the game's systems
(100–103 ms against 12 ms; nav 1.8–2.6 ms either way). Every order record arrived (2,504 and 2,502,
none dropped). With 1,000 of one side's units ordered (two runs each): nav 2.6 ms a tick against
2.1 ms to one point, the order's tick 39–48 ms against 16–18 ms (the game's systems 33–41 ms
against 10–11 ms).

## The queue

`Queue` (688 bytes, `view = "owner"`) holds `QUEUE` (32) entries: a kind word (bits 0..8 the kind,
8..24 an `AREA`'s radius in whole metres, `entry`), a point and a unit; then the head's state, the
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
  With no enemy left and more than `REJOIN` (24 m) off the line, it goes back to the line,
  `REJOIN_AHEAD` (16 m) on from its nearest point, then on.
- `PATROL` on arrival goes to the back of the queue. A patrol given without `APPEND` first queues the
  unit's last point (or where it stands) as a patrol point, so the unit goes back and forth.
- `GUARD` stays within `GUARD_NEAR` (16 m, or three of its radii) of its unit and follows it; what hit
  the unit in the last `GUARD_RECENT` (2 s) and is within the guard's reach plus `FIGHT_STRAY` of it is
  attacked.
- `AREA` takes the nearest enemy in the circle that its first weapon can shoot, attacks it as
  `ATTACK` does, then the next; with none, it is popped.

The game's `acquire` and `fire` read the queue through `commands::told`: the head's unit, or the enemy
an area or a guard took.

## The engine side

Nothing in the engine names a game command.

- `ae-ui-sdk` (`VERSION` 9): `guest::send(stream, bytes)` queues command records for the sim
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
  command or `MOVE`; a drag with `ATTACK` armed draws an `AREA`'s circle. A right click disarms.
- **Keys** (BAR's): A attack, F fight, M move, P patrol, G guard arm a command; S stops; H toggles
  hold position. Shift queues (and keeps the command armed); Space held puts the order first.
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
  lines. Segments follow the ground in 2, 8 or
  32 pieces by length. A frame holds 32,768 items: the line being drawn and the marks first, then
  the selected units' queues, then the rest.
  - `orders.demo=1` draws every own unit's queue, a third of them (by place) as selected, and a line
    drawn ahead of those (captures).
  - Measured on 2026-12-23 (`ae-client --bench battle-mech --bench-vision`, RTX 3060 Ti, two runs
    of each, alternated): 10,000 own units with queues at tick 300, with `orders.demo=1` (Shift's
    lines for all and a third selected) the `orders` pass takes 0.93 ms (647k triangles, 23M
    fragments) and the render CPU's frame 3.04–3.08 ms against 0.43–0.44 ms without; `gpu_total`
    2.51 ms against 1.57–1.58 ms. In `live-fox`, whose own side has no queues, the pass takes
    17 µs.

## Decided (2026-12-23)

- The module takes the right button: right-drag draws a line; middle-drag still orbits.
- Hotkeys are the BAR letters; the camera pans with the arrows and the screen's edge; the engine's
  letter keys take Ctrl.
- The queue holds 32 entries.
- The lines are faint at the unit and bright at the command's point. The other looks tried (a solid
  line in a dark rim, flowing dashes, flowing chevrons, round dots, a glow, and chevrons only on the
  line being drawn) were removed.
- Nav's cost for a line move's distinct goals and the `orders` pass with Shift held were measured
  before the merge (§ Formation, § The client module).

## Open

- A line move of 10,000 a side puts the tick past 30 Hz (§ Formation); why nav's per-tick cost
  stays high with 20,000 goals is not established. At 1,000 units it adds 0.5 ms a tick.
- A line order's tick spends 25–30 ms more in the game's systems for 1,000 units and about 90 ms
  more for 20,000 (§ Formation): which part of placing and assigning is not measured.
- With `orders.demo=1` (Shift's lines and a third of the units selected, an upper figure for Shift)
  over 10,000 own units with queues the frame costs 2.6 ms more render CPU and 0.93 ms more GPU
  (§ The client module).
