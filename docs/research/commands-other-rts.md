# Unit commands in StarCraft II, Supreme Commander (FAF), 0 A.D., OpenRA and Age of Empires

Research notes for the Skirmish command system (2026-12-23). Tags: **[code]** read in the source,
**[page]** read on the page, **[snippet]** seen only in a search excerpt (unverified),
**[memory]** the researcher's recollection (unchecked).

## Attack-move: when a unit leaves its path, how far, when it comes back

- **StarCraft II** [page] (https://liquipedia.net/starcraft2/Automatic_Targeting): auto-targeting runs on
  stop (idle), hold, patrol, attack-move and follow; not on move, an explicit attack or spells. Scan
  range: weapon range + 0.5, at least 5. Target order: (1) threat (can shoot back), (2) attack target
  priority (most units 20, other buildings 11, larva 10), (3) lets it use its primary weapon, (4)
  distance. A target is kept until it dies, hides or leaves range, or something of a higher key 1–3
  comes into scan range. Hold position does not chase; stop does. An attack-moving unit resumes toward
  its destination from where it is [memory]. Leash fields ("Acquire Leash Radius") [snippet].
- **Supreme Commander / FAF** [code] (https://github.com/FAForever/fa/blob/develop/lua/system/blueprints-units.lua):
  attack-move, patrol and guard scan within `AI.GuardScanRadius`, derived as 1.10 × the primary
  weapon's range (0.8 × for land anti-air), capped by tech level (40 to 160). An attack-moving unit closes
  only to its maximum range. Return leash `AI.GuardReturnRadius` (default 3; engine closed).
- **0 A.D.** [code] (https://github.com/0ad/0ad/blob/master/binaries/data/mods/public/simulation/components/UnitAI.js):
  `WalkAndFight` holds its destination and looks for targets every 1000 ms (lowest "preference"
  first, filtered by `targetClasses`); a chasing stance looks to vision range; it gives up when the
  target leaves sight (or vision, unless "violent"), or under hold-ground when it is too far from the
  post. After a kill: next order, else look again, else walk back to the held post. An idle
  hold-ground unit walks back once more than 10 m away. A "units only" attack-move variant skips
  buildings.

## Queues and chaining

- **0 A.D.** [code]: `AddOrder(type, data, queued, pushFront)`: push front runs it now and resumes the
  old order after; queued appends; otherwise replace. Patrol re-pushes itself and its return leg at
  each waypoint. No length limit.
- **Supreme Commander / FAF** [code] (https://github.com/FAForever/fa/blob/develop/engine/User.lua,
  engine/Sim.lua): every `Issue*` takes a unit list and returns one `SimCommand`; "each player has an
  array that holds all commands for all units, the commandID indexes to that array". A waypoint given
  to a group is one shared object, so dragging it moves it for all (shift+left-drag a waypoint) and
  `GetHighlightCommand` hit-tests waypoints under the cursor. Right-clicking a move waypoint turns it
  into a patrol [page].
- **SC2** [page]: shift queues any command; shift-queued patrol points make multi-point routes.

## Group movement and formations

- **0 A.D.** [code] (simulation/helpers/Commands.js, simulation/components/Formation.js): a formation
  is a controller entity. Selections split into clusters (60 m single-link). Spacing from the members'
  footprints, depth `sqrt(n / WidthDepthRatio)`, rows filled alternately left and right of the centre,
  re-centred. Units bucketed by class (cavalry, then infantry), each class takes a run of slots, each
  unit the nearest free slot. Heading from the centroid to the target. Over 128 m it marches as a column
  of at most 3 files. Speed: the slowest member's. In combat members act alone; the formation waits for
  all and resumes.
- **FAF** [code] (lua/formations.lua, lua/sim/FormationCommands.lua): templates by the group's total
  footprint (2 to 8 rows); each cell lists unit categories by priority (direct fire in front, shields in
  the middle, artillery behind); `moveDelay` = row. `IssueFormMove(units, pos, formation, degrees)`:
  the angle is chosen by rotating the mouse while the right button is held.
- **AoE2** (openage notes,
  https://simonsan.github.io/openage-webdocs/sphinx/doc/reverse_engineering/game_mechanics/formations.html):
  sub-formations front to back: cavalry, melee, ranged, siege; line, box, staggered, flank; a marching
  column for long moves; the slowest unit's speed.
- **Pottinger, "Implementing Coordinated Movement"** (AoE2, 1999,
  https://gamedeveloper.com/programming/implementing-coordinated-movement): fill slots from the inside
  out, picking a unit for each by distance, expected collisions and time; a commander pathfinds for
  the group, members share its path at the slowest speed; around obstacles scale the offsets, break
  and reform, or split.
- **SC2 "magic box"**: a target outside the selection's bounding box keeps relative offsets, inside it
  the group clumps (Brood War's fixed boxes, https://liquipedia.net/starcraft/Magic_Boxes; SC2's rule
  unverified).
- Slot assignment: no shipped game found using Hungarian. Robotics' CAPT (Turpin, Michael, Kumar 2014)
  minimises the sum of squared distances (Hungarian, O(n³)); its straight paths do not collide when
  start and goal points are far enough apart. For a drawn line, sorting units by projection along it
  and slots by arc length and pairing in order is O(n log n) with no crossings [memory].

## Drawing

- **FAF command graph** [code] (lua/ui/game/commandgraphparams.lua): per order type a line texture,
  animation rate, waypoint icon and arrowhead; attack orders red. Three states: normal (alpha 0x33),
  selected (0xdd), highlighted under the cursor (0xff, glow). Attack-move scrolls an arrow texture
  (`orderline_anim_rate = 0.25`).

## Commands in lockstep

- **Age of Empires "1500 Archers"**
  (https://www.gamedeveloper.com/programming/1500-archers-on-a-28-8-network-programming-in-age-of-empires-and-beyond):
  commands, never state; a command of turn N runs at N+2; about one command every 1.5–2 s, 3–4 a second
  in battle; repeated clicks on one spot filtered.
- **0 A.D.** [code] (source/simulation2/system/TurnManager.h, helpers/Commands.js): one JSON command per
  selection `{type, entities[], x, z, target, queued, pushFront, formation, targetClasses}`; the sim
  filters entities the player may not control. `walk-custom` / `attack-walk-custom` carry
  `targetPositions` per entity, so the client lays out lines and formations.
- **OpenRA** [code] (OpenRA.Game/Network/Order.cs, OpenRA.Mods.Common/Orders/UnitOrderGenerator.cs):
  a grouped order is serialised once with its ids, but human input yields one order per actor.
- **SC2** [code] (https://github.com/Blizzard/s2protocol, protocol98745.py): `SCmdEvent` has no unit
  list: the selection is replicated as deltas (`SSelectionDeltaEvent`) and a command applies to it.

## Automation

- **0 A.D. stances** [code]: a table of flags (`targetVisibleEnemies, targetAttackersAlways,
  respondChase, respondChaseBeyondVision, respondHoldGround, respondStandGround, respondFlee`):
  violent, aggressive, defensive (chase, then back to the post), passive, standground. Player orders
  ignore the stance's chase limits.
- **Total Annihilation / Planetary Annihilation** [snippet]: two axes, fire (at will / return / hold)
  and move (hold position / maneuver: chase briefly, then back / roam).
- **Company of Heroes** [snippet]: retreat (T) to HQ, cannot be cancelled; CoH2 reverse move (U).
