# Unit commands: design (proposed, 2026-12-23)

Skirmish's command system: what a player can order, how an order travels from the client module to
the sim, what each unit does with it, and how orders are drawn. This is a proposal on branch
`commands`; nothing here is built yet. The research behind it is in `docs/research/`
(`commands-recoil-bar-zk.md`, `commands-other-rts.md`, `commands-commercial-rts.md`). Claims there
marked unverified are not used as precedent here.

## What exists today

- The sim (`games/skirmish`, `orders`) keeps a 4-entry `Queue` per unit: move, attack-move
  (`ATTACK`), attack a unit (`ATTACK_UNIT`), stop, and stance (which leaves the queue as it is);
  `append` 0 replaces, 1 appends. An attack-move looks around the *unit* for the nearest enemy
  within its `Engage` reach every 8 ticks, chases or holds, and with none left heads on to its point.
  A move's head pops only on nav's `ARRIVED`/`UNREACHABLE`, so a unit stops at every waypoint.
- The wire is one 40-byte `UnitCommand` per unit. The engine client builds it itself
  (`bins/ae-client/src/play.rs`: right click moves, ctrl attack-moves, shift queues; the module
  names the enemy under the cursor with `Command::Target`) through `ae_bot::unit_command`, so the
  engine knows Skirmish's layout. `docs/PLAN.md` lists "the module's command intents" as not built.
- The module (`client/skirmish`) owns the selection and the left button. Right-drag and
  middle-drag orbit the camera. Nearly every letter is a camera or debug key; only J is free.

## What the games do (the parts this design takes)

- **Fight** (Recoil `ExecuteFight`): an attack-move anchored to its path. The unit keeps the segment
  it travels; it looks for enemies around the *closest point on that segment*, drops a chase once
  the target is more than a leash from the line, and goes back to the line before going on. The
  search and the leash grow with the unit's move state (hold position: only what is in range). A
  group on a fight is not pulled off its route.
- **Chained moves** (Recoil `CalculateCancelDistance`): a waypoint with another move behind it is
  done once the unit is within about 4–6 metres of it (32–45 elmos), so units cut corners instead of
  stopping. Shift-clicking a queued waypoint again removes it (17 elmos, same kind). Space inserts at
  the front (Zero-K `cmd_commandinsert`).
- **Line moves** (Zero-K/BAR `cmd_customformations2`, nav's own `plan_formation`): slots evenly by
  arc length along the drawn path; units ordered by their projection so paths do not cross; ranks
  when the line is too short for the group. Optimal assignment for small groups (Zero-K, under ~20
  units), sorted projection for large ones. A single unit follows the drawn path as waypoints.
  Queued lines are laid out from each unit's last queued point.
- **Orders on the wire** (0 A.D. `Commands.js`, Homeworld `CommandNetwork.h`): one order for the
  selection with its unit ids inline, expanded per unit in the sim; the selection itself stays out
  of the sim (as here). About 9 bytes a unit instead of 40.
- **Patrol** (Recoil `ExecutePatrol`, Red Alert's looping nav queue): a fight to the point, after
  which the point goes to the back of the queue; the first patrol also queues where the unit stood,
  so it loops.
- **Guard** (Recoil `ExecuteGuard`, Generals' guard modes): stay near an ally, engage what attacks
  it, follow it when it moves.
- **Area attack** (Recoil `SelectAttackNet`, Zero-K): attack the enemies in a circle. Recoil expands
  it into units × targets commands; here each unit picks the nearest enemy in the circle in turn,
  which bounds the queue.
- **Drawing** (Recoil `CommandDrawer`, Zero-K `unit_showallcommands_2`, customformations2's preview,
  BAR `gui_commands_fx`, Generals' waypoint buffer): queue lines from each selected unit through its
  waypoints, coloured by kind (move green, fight blue, attack red, patrol cyan); all own units' while
  Shift is held; the formation being drawn shows its path and a dot per slot; a new order flashes.
  Lines are drawn over the terrain, not cut by hills.

## Commands (the game's)

| Kind | Target | What the unit does |
|---|---|---|
| `MOVE` | point | Goes there; enemies on the way are shot at by its weapons as now, never chased. |
| `FIGHT` | point | Replaces `ATTACK` (attack-move): goes there along the segment from the previous entry's point (or where it stood), engaging as above. |
| `ATTACK` | unit | Today's `ATTACK_UNIT`: goes after it until it is gone. |
| `AREA` | circle | Attacks the nearest enemy in the circle, then the next; done when the circle is empty. |
| `PATROL` | point | A fight to the point; then the point goes to the back of the queue. |
| `GUARD` | ally | Stays within a few metres of it; engages its last attacker (`Attacked`), leashed to it. |
| `STOP` | — | Clears the queue and stops. |
| `STANCE` | — | Fire state and flags; the queue stays (as now). |

Not in this branch: attack ground (`target::POINT` exists in `Arms`, but `acquire`, the scripts' aim
and `fire` need a point target), wait, speed matching (nav has no per-unit wanted speed), kiting
(`Engage::KITE` is held as `HOLD_AT`), and target priority beyond the nearest it can shoot.

Options (bits): `APPEND` (shift), `FRONT` (space: insert before the head, which resumes after),
`TOGGLE` (a single shift-click: remove a queued entry of the same kind within `CANCEL` metres instead
of adding), `LINE` (the order's points are a drawn line, not one point).

## The wire

Three command streams, all with a sender field (the runtime stamps it and drops wrong-sized records):

```rust
#[component(event, command)]
pub struct Order {            // one per order
    pub seq: u32,             // the sender's number for it; its parts carry it
    pub kind: u32,
    pub options: u32,         // the bits above; STANCE: fire and flags as today
    pub units: u32,           // how many units its OrderUnits records name
    pub points: u32,          // points in its OrderPath records (0: x, y)
    pub x: f32, pub y: f32,
    pub radius: f32,          // AREA
    pub target: Entity,       // ATTACK, GUARD
    #[field(sender)] pub player: u32,
    pub reserved: u32,
}
#[component(event, command)]
pub struct OrderUnits { pub seq: u32, #[field(sender)] pub player: u32, pub units: [Entity; 8] }
#[component(event, command)]
pub struct OrderPath { pub seq: u32, pub part: u32, pub x: [f32; 8], pub y: [f32; 8],
                       #[field(sender)] pub player: u32, pub reserved: u32 }
```

A 10,000-unit order is about 90 KB (today 400 KB); a click on 20 units is 3 records. The bots
(`ae_bot`) send the same records. Commands of a tick reach the sim in bundle order whatever their
stream, so (player, seq) pairs the parts.

`issue`, a new row-less game system before `orders`, gathers each order with its parts (an order
missing parts, with too many points or with units of another allyteam is dropped, unit by unit) and
expands it into per-unit events `Assigned { entity, kind, options, x, y, radius, target }` in order
of `seq`: one per unit, or, for a `LINE`:

- **one unit:** the path as waypoints at least `ROUTE_STEP` apart (decimated to fit the queue);
- **more:** formation slots (below), each unit its own point.

`orders` then reads `Assigned` where it reads `UnitCommand` now. `UnitCommand` goes.

### Formation slots

A shared module (`ae_skirmish_components::formation`, plain Rust over `ae_sdk::math`, so it builds
in the sim under its float rules and in the client module) computes:

1. Spacing: 2.35 × the largest body radius (nav's `plan_formation` rule).
2. Slots: N evenly by arc length along the path, ends included, when the path is at least
   (N − 1) × spacing long; otherwise rows of `floor(length / spacing) + 1` slots, further rows
   `spacing` behind the line, on the side away from where the group stands (the group's centroid).
3. Assignment from each unit's start: its position, or with `APPEND` its last queued point (the sim
   has it; the module reads `Queue` from the feed). Up to `OPTIMAL` (16) units: the assignment
   with the least sum of squared distances, exactly (Hungarian, O(n³)). More: units sorted by
   projection on the path's chord, slots by row then arc length, paired in order, then any two
   pairs whose straight paths cross are swapped while one crosses (bounded passes).

Ties break by entity id, so the result is deterministic. The module runs the same function for the
preview dots; its placement can differ from the sim's only where the start points it read were a
tick old.

Each unit then moves to its own point, so it gets its own nav group (`Groups::of`). Nav's flow fields
are cached per sector and keyed by gate seeds, so distinct goals should mostly cost their goal
sectors; this has not been measured. If it is too costly, a line given without `APPEND` can be sent
to nav as one `order::FORMATION` group with the path as guide points (nav lays its own slots, its
cohorts share navigation per curve segment), keeping the computed slots for drawing and for
re-issuing after a fight.

## The queue

`Queue` grows from 4 to 32 entries (the user's choice; Red Alert has 10, Warcraft III 35, Recoil
none). An entry is a kind word (bits 0..8 kind, 8..24 an `AREA`'s radius in metres, 24..32 flags), a
point and a unit: 20 bytes, 640 for the queue plus the header (now with the head segment's start,
`from_x`, `from_y`): about 700 bytes a unit against about 120 now. 20,000 units hold 14 MB, and a
player's 10,000 own units are copied to the render world each streamed tick (7 MB).

- **Replace** clears and pushes; **append** pushes (dropped when full); **front** inserts before the
  head and leaves the head's state so it resumes; **toggle** removes the first entry of the same kind
  within `CANCEL` (4 m) of the point, or the same target, instead.
- A `MOVE`, `FIGHT` or `PATROL` head with another of those behind it is done within
  `max(CUT, 2 × radius)` of its point (`CUT` 6 m); the last one waits for nav's arrival as now.
- `FIGHT`: each check (every 8 ticks, staggered, as now) looks for the nearest enemy its first slot
  picks within `Engage::b` of the closest point on the segment `from → point`. Within `Engage::a` of
  the unit it holds; beyond, it chases while the target is within `FIGHT_LEASH` (a multiple of the
  reach) of the segment; with hold position it never chases. With no target left it heads back to
  the segment, to the closest point a step ahead, while it is more than `REJOIN` off it, then on.
- `PATROL` on arrival pops the entry and pushes it at the back; a patrol given without `APPEND`
  first pushes the unit's position as a patrol point.
- `GUARD` holds `target` = the ally: within `GUARD_NEAR` it stands; beyond it moves to it; when the
  ally's `Attacked.by` is recent and within `Engage::b` of the ally, it attacks that one while it
  stays within `GUARD_LEASH` of the ally. Done when the ally is gone.
- `AREA`: the nearest enemy (that its first slot picks) whose point is in the circle becomes the
  queue's `target` and is attacked as `ATTACK` does; none: popped.

## The engine side (generic)

- `ae-ui-sdk` (its `VERSION` goes up):
  - `guest::send(stream, bytes)`: command records for the sim; `stream` a component id. The client
    queues them with the epoch they were made in and splits them by the component's size; the
    runtime checks, stamps the sender and drops what does not fit. Orders from before an observer
    change are dropped as now; the sim refuses units that are not the sender's.
  - `guest::ground(pixels)`: screen points to the ground point under each (the ray march
    `ground_at` does now, on the HUD's camera and height function), or none.
  - No key claims: the engine's own letter keys take Ctrl and its camera keys are the arrows, so
    a plain letter does nothing in the world, and the module already gets every key event.
- The client stops building orders: `UiInput::Move`/`Attack`, `Command::Target` and
  `Hud::target` go; `UiInput::Send { stream, bytes, epoch }` takes their place, into the
  `TickBundle` and `session.order` as now.
- Nothing in the engine names a game command.

## The client module

- **Buttons.** It claims left and right. Left: select (as now), or issue the armed command. Right
  click: the smart order (an enemy under the cursor: `ATTACK`; an own unit: `GUARD`; the ground:
  `MOVE`; ctrl: `FIGHT`). Right-drag: draws a line for the armed command or `MOVE`. Middle-drag
  still orbits the camera. Shift appends (and keeps a command armed), space inserts at the front.
- **Armed command.** A key or a button of a command card (`ui/commands.rml`, shown while own units
  are selected: Move, Fight, Attack, Patrol, Guard, Stop, the fire states, hold position) arms a
  command; the next left click or drag issues it (`ATTACK` dragged: `AREA` with the drag's circle).
- **Drawing** (`client/skirmish/src/orders.rs`, its own pass over the tonemapped image, like the
  icons, fainter behind hills): each selected unit's queue (all own units' with Shift held) as a
  line from the unit through its entries, a marker at each, by kind's colour; a segment shared by
  many units drawn once; the line being drawn and a dot per slot (the shared formation function); a
  marker where an order was given, fading in 0.6 s. The feed reads `Queue` for own units.

## Slices

1. **The module owns orders, nothing else changes in the sim**: the engine plumbing (send, ground,
   the right button), the camera on the arrows and the screen's edge, the engine's letters on Ctrl,
   the module sending today's `UnitCommand`s. The game is untouched, so its digests are too.
2. **The wire and `issue`**: `Order`/`OrderUnits`/`OrderPath`, `Assigned`, `ae_bot` on the new
   records, the 16-entry queue, the options. Digests re-pinned once.
3. **The kinds**: fight on its segment, corner cutting, patrol, guard, area.
4. **Line moves**: the formation module, `LINE`, its tests.
5. **Drawing and the command card.**
6. Docs (`PLAN.md` progress and TODO, `README.md`, `architecture.md`).

Every layout that changes is also read by byte offset or field name in: `ae_bot` (`unit_command`,
`attack_command`, `stance_command`, `queue_len`, `queue_state`), `bins/ae-client/src/sim.rs`,
`bins/ae-headless` (client, replay), `crates/ae_services/tests/input.rs` and `skirmish.rs`. The bot
golden, the snapshot test and the input test's pins change at slice 2.

## Decided (2026-12-23)

- The module takes the right button: right-drag draws a line; middle-drag still orbits.
- Hotkeys are the BAR letters: A attack, F fight, M move, P patrol, G guard, S stop, H hold position,
  Space insert at the front. Plain letters are the game's: the camera pans with the arrows and the
  screen's edge, and the engine's letter keys (tilt, debug toggles) take Ctrl.
- The queue holds 32 entries.
- Nav's cost for a line move's distinct goals is measured before the branch merges, in a window the
  user gives.

## Open

- The look of the lines and markers: A/B captures to rate.
