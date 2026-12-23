# Unit commands in commercial RTS games: C&C Generals, Red Alert, Homeworld and others

Research notes for the Skirmish command system (2026-12-23). Source-level for C&C Generals / Zero
Hour, Red Alert (Remastered) and Homeworld; the Rome II and Dawn of War II manuals were read
first-hand; everything else is marked **[unverified]**.

Prefixes, each pinned to the commit read:
**G** = https://github.com/electronicarts/CnC_Generals_Zero_Hour/blob/0a05454d8574207440a5fb15241b98ad0b435590/GeneralsMD/Code/GameEngine/ ,
**RA** = https://github.com/electronicarts/CnC_Remastered_Collection/blob/f1f0d42bc2dcd06d5d1df943c6150ab34bf307ae/REDALERT/ ,
**HW** = https://github.com/HomeworldSDL/HomeworldSDL/blob/1bed4939385acff7f35403940fceb891fecd8acd/src/Game/
(a mirror of Relic's 2003 source release).

## Commands

- **Generals** (G Include/Common/MessageStream.h L556-572): attack object, force-attack object,
  force-attack ground, move, attack-move, force-move, add waypoint, guard position/object (with a
  guard mode), stop, scatter. The client picks by held modifier in a fixed priority
  (G Source/GameClient/MessageStream/CommandXlat.cpp L878-895). Attack-move
  (`AIAttackMoveToState`, G Source/GameLogic/AI/AIStates.cpp L3575-3660) is a move with a nested attack
  machine: while idle it polls `getNextMoodTarget()`, stops and attacks, re-targets and re-paths.
  Guard modes: normal, without pursuit, air only; inner/outer circles from vision × modifiers, chase
  capped by `GuardChaseUnitsDuration` (G Include/GameLogic/AI.h L161-167).
- **Red Alert** (RA DEFINES.H L1010-1039): ATTACK, MOVE, QMOVE (queued move), GUARD, STICKY,
  GUARD_AREA, HUNT, AMBUSH, STOP, HARMLESS. Guard area (RA FOOT.CPP L1036-1050): not firing, no move,
  and farther than half its threat range from home: drop the target and go home; it looks for targets
  *as if standing at home* (its `Coord` swapped to `ArchiveTarget` for the search).
- **Warcraft III** (https://classic.hiveworkshop.com/war3/basics/unitcommands.shtml): move ignores
  enemies even when attacked; stop still engages and chases attackers; hold position does not chase
  (ranged units fire at what is in range); attack on the ground is attack-move; patrol goes back and
  forth and resumes after a fight; smart right-click follows a friend, moves on the map.
- **Total War** (Rome II manual,
  https://r2encv2.totalwar.com/en/manual/single-player/0092_enc_page_battle_play_interface/index.html):
  fire at will; skirmish mode (missile units keep their distance and avoid melee); melee mode; halt;
  withdraw.
- **Dawn of War II** (manual): attack-moving units engage what they meet and make better use of cover.
- **Sins of a Solar Empire II** [unverified]: a fleet-wide engagement range in three steps, inherited
  by units added to the fleet.
- **Homeworld** (HW ObjTypes.h L243, FormationDefs.h L7-16): tactics evasive / neutral / aggressive;
  formations delta, broad, X, claw, wall, sphere, custom.

## Queues

- **Generals**: waypoint mode queues moves only, onto an unbounded path vector
  (G Source/GameLogic/Object/Update/AIUpdate.cpp L3351); group waypoints never use formation.
- **Red Alert**: `FootClass::NavQueue[10]` (RA FOOT.H L191); queueing the unit itself makes the list a
  loop (`IsNavQueueLoop`, a patrol route from the same queue, RA FOOT.CPP L2363-2394). QMOVE queues,
  any other order clears the list (RA EVENT.CPP L736-770).
- **Warcraft III**: shift queues stop, attack, hold, move, patrol, load; a limit of 35 waypoints.

## Group movement and formations

- **Generals, `AIGroup::groupMoveToPosition`** (G Source/GameLogic/AI/AIGroup.cpp L1552-1760):
  1. A click inside the group's box (scaled by `GroupMoveClickToGatherFactor`) gathers: the units pack
     together.
  2. Column move: a compact group gets **one** shared path from its centroid, 6 cells wide; infantry
     sorted by their offset along the path's normal into 3 columns (vehicles 2 or 3), ordered within a
     column by their offset along the path.
  3. Formation (ctrl, `groupCreateFormation` L2593): offsets from the centroid plus a formation id;
     each goal is the click plus its offset; speed matched to the slowest member, but members slowed by
     damage are **skipped** so they fall behind instead of slowing the group (L402-460).
  4. Fallback: nearest to the goal first (they path first, fewer collisions); offsets from that unit,
     **clamped to 6× its radius** so the group compacts at the goal (L480-525); each spot moved to a
     free cell and reserved.
- **Red Alert** (RA DLLInterface.cpp L7621, DISPLAY.CPP L3935-4075): a control group's formation keeps
  cell offsets from its box's centre (not rotated); used only when the whole group is selected; the
  slowest type's speed; each unit to the click plus its offset.
- **Homeworld** (HW Formation.c): ships sorted biggest first, then nearest to a reference point, fill
  the slots (`compareSizeThenDist` L205-236); travel speed = the slowest ship's × `percentmaxspeed`,
  which falls from 1.0 to 0.7 as the mean squared slot error grows from 100 to 10,000 (L51-54,
  L1190-1215): the formation slows while ships catch up. A move on ships in groups is split per group
  so each keeps its formation (HW CommandLayer.c L4743).
- **Total War** (Rome II manual): right-drag sets a unit's rank and file (width and depth); locked
  groups keep their formation. Facing from the drag and a footprint preview [unverified].
- **Warcraft III**: group moves wait for slower units; alt+right-click moves each at its own speed.
- **Dawn of War II**: right-press at the destination and drag to set the facing.
- **Ashes of the Singularity** [unverified]: armies move and arrive as a whole and reinforce
  themselves from the nearest factory.

## Drawing

- **Generals** (G ../GameEngineDevice/Source/W3DDevice/GameClient/W3dWaypointBuffer.cpp L41-47):
  waypoint lines drawn after the terrain and before the units (a line over a hill is not cut off); only
  for selected units while the waypoint key is held; hover hints drive the cursor before the click.
- **Dawn of War II**: with a unit selected the ground shows cover dots; the move cursor shows the cover
  the squad will get.

## Orders in lockstep

1. **Selection synced into the sim** (Generals, G Source/GameLogic/System/GameLogicDispatch.cpp L1533):
   a selection change sends its 4-byte ids; each order then costs its parameters only (a move 12
   bytes). Packets at most 476 bytes, larger commands split.
2. **One event per unit** (Red Alert, RA EVENT.H L144-157): `MEGAMISSION` {whom, mission, target,
   destination}, about 15 bytes a unit; formation destinations resolved on the client.
3. **One order with the selection inline** (Homeworld, HW CommandNetwork.h L25-100): from, to and
   2-byte ship ids: 24 bytes + 2 a unit; the sim fans it out.

## Automation

- A guard leash anchored at home, searching from home (Red Alert); inner/outer circles, a pursuit time
  limit, no-pursuit and air-only modes (Generals).
- Damaged units leave speed matching (Generals); the formation slows as members drift (Homeworld).
- Click inside one's own group to gather (Generals).
- Skirmish mode for kiting (Total War); attack-move that prefers cover (Dawn of War II).
- Patrol as a looping queue (Red Alert).
