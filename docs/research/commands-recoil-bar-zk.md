# Unit commands in Recoil (Spring), Beyond All Reason and Zero-K

Research notes for the Skirmish command system (2026-12-23), read from the sources' master branches.
Prefixes: **E** = https://github.com/beyond-all-reason/spring/blob/master/rts/ ,
**ZK** = https://github.com/ZeroK-RTS/Zero-K/blob/master/ ,
**BAR** = https://github.com/beyond-all-reason/Beyond-All-Reason/blob/master/ .
Distances are elmos (8 to a map square); the sim runs at 30 frames a second.

The main finding: a group order is turned into per-unit orders in one of two places. The engine sends
one command for the selection and expands it in the sim (fronts, area attack, ctrl speed matching and
locked formations). BAR and ZK draw lines in the client instead: a Lua widget matches units to slots
and sends one order per unit, which bypasses the engine's group logic.

## Representation and network

- `Command { id[2], timeOut, numParams, tag, options: u8, params[8] }` (E Sim/Units/CommandAI/Command.h).
  The parameter count selects the meaning (ATTACK: 1 = unit, 3 = ground, 4 = circle, 6 = rectangle).
  `timeOut` is an absolute frame after which the head is dropped.
- Option bits: META 4 (space), INTERNAL_ORDER 8 (made by the AI, never repeated), RIGHT_MOUSE 16,
  SHIFT 32 (queued), CONTROL 64, ALT 128 (override).
- The queue is a `std::deque` with no length cap. Each push stamps a tag (wraps at 2^24) so later
  commands can name it (E Sim/Units/CommandAI/CommandQueue.h).
- `GiveAllowedCommand` (E Sim/Units/CommandAI/CommandAI.cpp): without SHIFT, clear then push.
  Shift-giving a command equal to a queued one (same id and arity, same target or within 17 elmos)
  removes it instead: shift-clicking a waypoint deletes it. Patrol inserts a point at the unit's
  position so it loops. Repeat re-appends finished commands except INTERNAL, STOP and PATROL.
- `CMD_INSERT {where, id, opts, params}`: with ALT `where` is an index (negative from the end), else a
  tag. Index 0 aborts the current order. `CMD_REMOVE` removes by tags (with ALT by command ids).
- Lockstep: NETMSG_SELECT (int16 ids, when the selection changes) + NETMSG_COMMAND (one command for
  that selection, expanded in the sim). Lua per-unit orders go as NETMSG_AICOMMANDS: unit ids ×
  commands, `pairwise` gives unit i command i; packets over 8192 bytes are discarded. Gadgets can veto
  or rewrite any command (`AllowCommand`, `CommandFallback`).

## Command semantics (E Sim/Units/CommandAI/MobileCAI.cpp)

The command AI runs on staggered SlowUpdates every 15 frames.

- **Move**: goal radius 8 + the unit's extra radius. When more move-type commands follow it ends
  once within `clamp((turnRadius + 16)², 1024, 2048)`, about 32–45 elmos: units cut corners instead of
  stopping at each waypoint. It stops only when no move follows.
- **Attack a unit**: approach, stop once a weapon can turn onto it; ends when the target dies or is
  lost. **Attack ground**: move within 0.9 × max range, fire.
- **Area attack** (circle/rectangle, E Game/SelectedUnitsAI.cpp `SelectAttackNet`): expanded in the
  sim into one ATTACK per enemy in the area for every selected unit, sorted by distance from the
  group's centre (units × targets commands). CTRL removes those attacks instead.
- **Fight** (the smart attack-move, `ExecuteFight`): the unit keeps a segment `pos1 → pos2` (pos1 the
  closest point on the previous line, or the unit when more than 96 from it). Each update, at fire
  at will, it looks for the closest enemy around the closest point *on the line* within
  `maxRange + 100·moveState²` (hold position 0, maneuver +100, roam +400). On one it pushes a
  "return fight" `{closest point on the line, destination}` and an ATTACK in front of it. The chase is
  dropped once the target is more than `500·moveState + maxRange` from the line (none for roam). Hold
  position cancels a temporary attack unless a weapon can already hit without moving (anti-bait).
  Back on the line it resumes; the way back is itself a fight. The search and the leash are measured
  from the path line, so a group is not pulled far off its path.
- **Idle**: with an empty queue and fire state not hold, it searches `maxRange + 200·moveState²` and
  takes an INTERNAL ATTACK with a 5 s timeout, leashed from where it stood. The engine does not walk it
  back; ZK's tactical AI does.
- **Patrol**: the patrol point goes to the back of the queue; it runs an INTERNAL fight to the point.
- **Guard**: retaliates against the guarded unit's last attacker (within 40 frames), stands beside it
  when it stops, matches its speed or intercepts when it moves.
- **Wait**: toggles a WAIT at the front (with shift, at the end).

## Chaining

- Shift appends; re-clicking a waypoint within 17 with shift removes it.
- Front insert: ZK binds Space to `CMD_INSERT` at 0; Space+Shift inserts each unit's command where it
  adds the least path: `|prev→cmd| + |cmd→next| − |prev→next|` over the queue's positions
  (ZK LuaUI/Widgets/cmd_commandinsert.lua). BAR does the same.
- Queued group orders start each unit from its last queued position (`LastQueuePosition`).

## Line moves and formations

- **Engine front** (`MakeFormationFrontOrder`, E Game/SelectedUnitsAI.cpp): a drag over 30 px gives a
  front {centre, right end}. Under `numUnits + 33` long it is a plain move. Units sorted by
  power / health × range (unarmed to the back), laid out by footprint, rows wrap behind, each row mixed
  from the unit types in proportion; each slot greedily takes the nearest unassigned unit of its type.
  Ctrl: every unit moves at the slowest's speed. Alt+move: a front perpendicular to the approach,
  `100 + 32·sqrt(N)` long. Ctrl without a front keeps relative offsets.
- **customformations2** (ZK LuaUI/Widgets/cmd_customformations2.lua, BAR luaui/Widgets/
  cmd_customformations2.lua), client side, overriding the engine front:
  - The path is traced in world points on every mouse move; under 20 elmos it is a click.
  - N slots evenly by arc length along the freehand polyline, ends included.
  - ZK: ranks 0–3 on parallel lines `rank_gap` (100) apart; "spread types" interleaves unit types.
  - Assignment: **Hungarian** (optimal) while N ≤ `maxHungarianUnits` (starts at 20, auto-tuned so one
    run stays under 10–50 ms, O(n³)); above it **NoX**: sort units and slots along the perpendicular of
    the longest span, then swap any two assignments whose paths cross, until none or out of time.
  - A single unit (or ZK Alt): a shifted waypoint every 50 elmos along the drawn path.
  - Line commands: ZK MOVE, FIGHT, PATROL (ATTACK and Set Target with Alt, else area). BAR: right-drag
    a line, left-drag an area.
  - Queued formations match from each unit's final queued position; Space inserts at the front.
  - Speed: ZK sends `CMD_WANTED_SPEED` (the slowest unit's) with Ctrl, a persistent unit state.
  - Network: ZK one order per unit; BAR batches 100 units per pairwise message (under 8192 bytes).
  - ZK Ctrl+move without a line keeps relative offsets (cmd_raw_move_issue.lua).

## Drawing

- Queue lines only for selected units, always or while Shift is held (E Rendering/WorldDrawer.cpp,
  E Rendering/CommandDrawer.cpp): a polyline from the unit through each queued command, a segment and
  icon each, coloured by type; attacks go to the target's (fog-of-war) position; areas as circles.
  Default colours (cmdcolors.txt): move (0.5, 1, 0.5, 0.7), attack (1, 0.2, 0.2), fight (0.5, 0.5, 1),
  patrol/guard (0.3, 0.3, 1).
- ZK unit_showallcommands_2.lua: modes all / selected (+all with Shift) / selected only / on Shift.
- BAR gui_commands_fx.lua: on each new command its queue lines flash and taper for 0.85 s (caps: 700
  drawn, 1200 tracked).
- Formation preview (customformations2 `DrawWorld`): a stippled line along the drawn path in the
  command's colour and **a dot per slot**, sized by camera distance; it fades after release (2/s).

## Zero-K automation (game code, Lua gadgets inserting INTERNAL orders)

- **Tactical AI** (ZK LuaRules/Gadgets/unit_tactical_ai.lua, LuaRules/Configs/tactical_ai_defs.lua):
  each unit every ~20 frames, staggered; acts on fight, on a user attack on one target, idle, and its
  own moves; never on hold position. Per enemy type: **skirm** (kite: predict the enemy, keep weapon
  range − leeway, more while reloading, move away `skirmOrderDis`, optional sideways jink; not when
  the approach is blocked), **swarm** (jink or circle-strafe while closing on longer-ranged enemies),
  **flee** (to the enemy's range + `fleeDistance`), **hug**. Idle units remember where they stood and
  either commit or go back (a real return to post).
- **Set Target** (ZK LuaRules/Gadgets/unit_target_on_the_move.lua): never enters the queue; sets the
  weapons' preferred target (unit, ground, area: the closest in it) while the unit keeps its orders.
  Ctrl: fire toward. Re-checked every 5 frames. BAR's port adds a target queue.
- **Retreat** (ZK LuaRules/Gadgets/cmd_retreat.lua): health thresholds 30/65/99%; inserts a move to the
  nearest player-placed haven and a WAIT at the front, removes both at full health.
- **Raw move** (ZK LuaRules/Gadgets/cmd_raw_move.lua): straight at the goal when the line is clear,
  else the pathfinder; stuck nudges; units sharing a destination share a growing stop radius (up to
  400) so a blob fills outward instead of pushing to the point.

## Scale and limits

- Selection-relative orders are one message whatever N; per-unit Lua orders cost a packet per unit
  (ZK) or are batched (BAR, 100 a message).
- The engine's front assignment is greedy O(N²) in the sim; the widgets' Hungarian runs on the client,
  time-boxed, with the NoX fallback.
- Area attack multiplies to units × targets; BAR caps it (unit_areaattack_limiter.lua, 2000).
- BAR cmd_limiter.lua: at most 700 shift-queued build orders per 6 s.

Not verified from source: the bodies of swarm and flee, ZK's commands FX, the engine front's preview
geometry, the games' own colour files.
