# Wrecks and corpses (`ae_wreck`, `ae-tool model wreck`)

An offline tool that makes a model's wreck from the model itself: a dead unit's corpse, a
machine's hulk, a rock's rubble, a felled tree. It reads an `.aemodel` and writes an `.aemodel`
that stands still.

```text
ae-tool model wreck list                                   # the workflows and their recipes
ae-tool model wreck robot_deformation stan.aemodel stan.wreck.aemodel
ae-tool model wreck robot_shred_to_pieces --deform 30 --shred 60 --seed 7 stan.aemodel OUT.aemodel
ae-tool model wreck bloody_organic --set bones=pieces --set break_seconds=1.2 alien.aemodel OUT.aemodel
ae-tool model wreck shot_organic --set sear=0.25 frog.aemodel OUT.aemodel       # bullets: the craters bleed
ae-tool model wreck robot_deformation --set mangle=0.5 --set 'ways=["dent","sever"]' mike.aemodel OUT.aemodel
ae-tool model wreck metal_building_damaged --seed 4 --set warp=0.28 station.aemodel OUT.aemodel   # more crooked
ae-tool model wreck --recipe hulk.json --preview hulk.ppm mike.aemodel OUT.aemodel
ae-tool model wreck rock --degree 0.4 boulder.aemodel OUT.aemodel                # how far gone, 0 to 1
ae-tool model wreck robot --degree 1 --living mike.aemodel mike.wreck.aemodel OUT.aemodel   # a wreck, wrecked again
cargo run -p ae_wreck --example sheet -- MODEL.aemodel SHEET.ppm    # a model and every workflow's wreck, on the CPU
```

- `crates/ae_wreck`: the passes, model in and model out. It depends on `ae_model`, glam
  and meshopt (the simplifying).
- `bins/ae-tool/src/wreck.rs`: the command. It adds the levels of detail
  (`ae_gltf::lod::generate_debris`) and writes the file.

- `tools/wrecks/make.sh`: makes the game's 40 wrecks (see "The game's wrecks").

## What comes out

- The same format, with no clips and no lights. One rigid primitive per material.
- **The same size.** A unit is drawn by its model's footprint. A wreck lies wider than the model
  stood, so its own box would draw it smaller: the wreck's `footprint` is set to the source's,
  and its `stance` is dropped.
- **One bone** (`bones = "collapse"`, the default): every vertex is where it lies. Or **a bone per
  piece** (`bones = "pieces"`): the vertices stay where they were in the pose, and each piece rides a
  bone that rests at its **foot** (its middle where it lies, at its lowest point); the joint's
  inverse bind lays the piece down. A client that moves a bone moves its piece about its foot
  (Skirmish lays each on the ground under it: `docs/PLAN.md` § Wrecks lie on their ground).
  `break_seconds` adds a `Break` clip from the pose to the wreck: each piece is thrown up (0.5 to 1.1
  footprints over the arc its flight needs) while it tumbles a whole turn about an axis of its own on
  top of the turn it lies by, and the body jolts up 0.12 footprints and comes down; 12 keys a
  track. At most `max_pieces` pieces get a bone; the smallest past that ride the body's.
  `break_throw` (1) scales how far the pieces fly; under 0.5 the clip is a gentle one, for what comes apart in
  water: the pieces ease to where they lie, and none tumbles. With `afloat` the clip starts with the pose's
  lowest point on the ground instead of its origin, for a body that died with part of it under its origin: a hull,
  whose origin is at the waterline. The tool prints how far under its origin the pose reaches, in footprints.
  `--centre` moves the feet and the clip's keys with them.
- The source's textures, without those no material uses any more (a dead machine's emission map).
- The same model, recipe and seed give the same bytes.

## The stages

1. **Pose.** The model is skinned into one space in the pose it died in: the last key of the clip
   `pose` names (`Death` by default; the rest pose if the model has no such clip). `bend` of the
   limb bones are turned further, each by up to `bend_degrees` about a random axis. A limb bone is
   one that carries, with everything below it, at most 35% of the surface.
2. **Strip.** `strip` of the cut-out shells (alpha-masked: leaves, twigs) are removed.
3. **Cut.** Three kinds of cut, each along a plane:
   - `chop` cuts everything level, at that share of the height (a felled tree);
   - `slash` planes cut everything, each near the middle and nearer upright than level (a beam);
   - `fracture` planes each cut the largest shell there is at the time, across its length, so the
     largest keeps breaking up: `fracture = 5` makes five more shells. With `rip` they tear
     instead (see "Torn metal").
4. **Divide.** The mesh is divided into parts (`split`):
   - `shells`: triangles joined by shared positions (a plate, a bolt, a chunk between cuts);
   - `joints`: what one joint carries, on one side of every cut;
   - `limbs`: the largest subtree of bones that carries at most `limb` of the surface;
   - `cells`: what lies between the cuts, whatever it is joined to.
5. **Pick.** `deform` of the surface is deformed, and `shred` of the rest is broken off, each
   part a piece. The parts are taken in order of their distance from a point of impact
   (`focus`: 0 picks at random, 1 strictly by distance), the broken ones first. The point is
   random, on the model's bounding sphere and above the ground. A part is taken when that brings
   the sum nearer its share, so the shares are met to within one part. `rooted` keeps the lowest
   part from being broken off (a stump).
6. **Sever.** A part to break off that shares a skin with its neighbours (a creature's arm) is cut
   free with a plane of its own. The line where its triangles meet another part's forms rings;
   each ring gives a plane through its middle, and the cut follows the line that plane draws
   across the skin from the ring. A line that runs farther than 2.5 ring radii is left uncut, and
   a part that stands less than 0.8 ring radii off its ring is not broken off at all (a patch of
   skin would come off as a flat flake).
7. **Shoot.** `holes` shots hit the side that faces the point of impact, each at a point picked by
   area. In a creature each leaves a crater, `hole_radius` footprints wide (give or take a third)
   and at most three quarters as wide as the body is thick there. In anything else it is a
   sphere's cut, at most four tenths of the way through. Six shots in ten go through and leave a
   wider hole on the far side. In a solid thing `chips` pieces, `chip_radius` footprints wide, are
   then broken off the outward edges and corners, more of them on the side that took the blow.
8. **Mangle.** `mangle` of the parts are mangled (see "Torn metal").
9. **Deform.** `dents` dents of `dent_depth` and `dent_radius` (in footprints) are pushed into
   the deformed parts, which are also crumpled by `crumple`. `batter` makes every part uneven,
   so no panel stays flat. `warp` pulls the whole out of true by up to that share of its height,
   each place its own way, and leaves the lowest 12% where it stood. The whole sags by `sag` of its
   height.
10. **Break.** Each piece gets its own vertices. A piece no cut freed parts along its triangles'
   edges, and with `cap` the hole it leaves and its own open end are closed. With `fall`, a shell
   that no longer stands on the ground, or on something that does, becomes a piece too and comes
   down; two shells hold together where they touch, pass through each other (a machine's boxes are
   set into one another at its joints) or one lies in the other's box, unless a tear parted them.
   The machines' and the buildings' workflows fall. (With `cap` as well,
   what the model left open is closed before the cuts: the altar has no underside.)
11. **Stain.** Soot, blood and burns go into the vertex colours (see "Stains"). The materials
    lose their finish (`dull`) and their emission (`lights_out`), and `team_colour = false` takes
    the team's tint off.
12. **Simplify.** Each piece is simplified towards its share of `budget` (a share of the source's
    triangles), no point moving further than `slack` footprints (see "The budget").
13. **Settle.** Each piece tries 16 attitudes (`tumble`: how far from its own) and keeps the one
    that lies lowest, lands up to `scatter` footprints out from where it was, and beds in by
    `sink` of its height. With `topple` it falls over about its base instead (a tree). What is
    left standing leans by `lean` degrees and, with `drop`, comes down to the ground.
14. **Limit.** With `most`, the whole is simplified again until it has at most that share of the
    source's triangles (see "The limit"). Then `rubble` bits are strewn on the ground about the
    breaks, four triangles each: lumps of the interior, or bent scraps of a machine's sheet.

Two rules hold through every stage:

- **A point of the surface moves as one.** Vertices that share a position (a UV seam, a hard
  edge) are one weld, and every pass moves welds, so no crack opens. A part's welds that another
  part shares are not deformed.
- **Normals follow their own triangles.** After a deformation each vertex's normal and tangent
  are turned by the turn of the triangles that use that vertex, so a hard edge stays hard.

## Cuts and wounds

Every cut (a plane, a severing, a hole) is one operation: the mesh is cut where a number given
per weld changes sign. A plane's distance gives a flat cut, a sphere's a round hole, and noise
added to either a ragged one. Each crossed edge gets one point, and the two triangles of a
smooth edge share the vertex made there, so the cut adds no seam of its own.

With `cap`, what a cut opens is closed in the interior material (`interior`: `metal`, `flesh`,
`rock` or `wood`, or `interior_colour`), which is drawn two-sided:

- **A closed surface** leaves a loop on each side, and every loop is filled.
- **A surface that was open** leaves a chain with two ends. Where the ends are within seven
  tenths of the chain's length of each other (a spike with no base, a hand with no wrist), the
  chain is closed across the gap and filled as a loop. Other chains stay open (a plate, a leaf).
- **A shot** is put only where no open edge of the model lies within one and a half of its
  radii, so every hole can be closed.

`wound` picks the face:

| `wound` | The cut | The face |
|---|---|---|
| `cut` | along the plane | flat, as a blade or a beam leaves it |
| `torn` | strays from the plane: by up to three tenths of the ring's radius where a part is severed, by up to a fourteenth of the length for a slash or a fracture | an uneven edge, and a pit 0.35 loop radii deep, darker the deeper |

**In a creature** (`interior = "flesh"`) a face is layered: rings of their own colours for the
lip, the pale layer under the skin, the meat and the dark middle, and a bone in a limb's. A
shot's crater is a lumpy bowl with an outline of a few lobes and a finer unevenness; the skin
about it swells. The colours come from `blood_colour` (or `interior_colour`).

`sear` (0 to 1) burns cuts and holes shut: the layers turn to char and cooked meat, and they bleed
less. A flat cut that is seared is a beam's: its rim rises in a blistered lip, and its burn runs
onto the skin in tongues. `grazes` adds beams that only touched: burnt trenches in the side that
took the blow.

Without `cap` (the machines' workflows) nothing is closed: a hole is a hole, and a torn shell shows
its inner side.

## Torn metal

A machine is made of boxes of a few triangles, which have nothing to bend. So a part is refined
where it will give way, then mangled, and the budget takes the triangles back.

- **`rip`**: the `fracture` cuts jag and wander, and the edges curl in flaps.
- **Sheet metal**: a torn shell gets a dark inner side, 0.014 footprints in, and an edge of bare
  metal where it tore. Both are made after the simplifying, from what is left of the outer side.
- **`cables`**: a strut and two or three cables, bent, hang out of a tear that is wide enough.
- **`mangle`**: the share of the parts that are mangled, each in a way of its own. The `ways` are
  dealt out like cards, the largest part first: the first three in the table in a random order, then
  the others, then again. So a wreck has some of each, and another `seed` deals another hand. What
  broke off and what stayed are dealt to apart.

| Way | What happens |
|---|---|
| `sever` | torn off whole: a ragged stump where it was joined, cables out of it (only a part broken off) |
| `dent` | three to five deep dents, the first the widest, their floors scuffed to bare metal and soot about them |
| `tear` | torn through the middle: a ragged gap, the far half knocked askew by 20° to 50°, cables between them |
| `twist` | wrung by 50° to 130° about its length and collapsed at a hinge; a part broken off is mostly kinked there too, by up to 85° |
| `ditch` | two gouges side by side, down to bare metal |
| `bite` | a piece torn out of an end or a corner, or a hole burst into a face |

A part less than 1.25 times as long as wide is not severed, torn through or twisted while another
way is left for it. A part with less than 0.4% of the surface is left alone.

## Stains

A stain is a vertex colour, so it is as fine as the mesh.

- **A material with no base colour texture is painted**: its base colour is moved into the
  vertex colours and the material's set to white, so a stain can be any colour (blue blood on a
  yellow frog).
- **A textured material can only be darkened**, since vertex colour multiplies the texture. The
  team-colour material (`ae.class_colour`) is treated the same.
- **A scan** (`object_normals`: its normal map holds the model's normals as it stood) loses its normal map: a chunk
  that was turned would be lit as if it had not been.
- **On machines, rocks and trees** soot (`char`) lies in patches, strongest at the dents and the
  cuts. Bare metal keeps most of its light.
- **`ash`** is pale and lies in patches on what faces up, over the soot. It can lighten a textured
  material: the material is made up to eight times lighter and every vertex without ash takes that
  back. `grain` splits the edges longer than that many footprints first, so a large plain face can
  hold a patch.
- **On a creature** (`crates/ae_wreck/src/skin.rs`):
  - Fresh stains have a hard edge: the skin is cut along it. Blood is at the cuts and runs down
    from them; a seared cut has a black band and a cooked one outside it. About a shot the stain
    fades instead.
  - Old ones fade out: `scorch` is the share of the skin in older burns, brown about sooty cores,
    and `crust` how much of it is burnt black. (With hard edges they read as camouflage.)
  - `wear` greys the skin, blotches it and dirties it low down. `pallor` fades it towards grey.
- `char` also darkens every material's base colour (by up to 55%). `dull` moves roughness to 1
  and metallic to 0; above 0.5 it also drops the metallic-roughness texture, which is where a
  machine's shine comes from.

## The budget

Cuts, tears and stain edges cost many triangles (a creature's wreck has 35,000 to 80,000 before this
pass), and a wreck is decor. `meshopt` takes them back, piece by piece:

- On a creature the colours count as much as the shape, and no seam is crossed. All twelve
  wrecks of the four monsters meet their budget, 0.75 of the living model's triangles.
- On a textured model a hard shading edge may be collapsed across, but a border of the materials
  or of the texture's islands only along, or the texture would smear. That sets a floor: the
  mechs and the rocks end above their budget (see "Checked").
- Leaves (alpha-masked cards) and cables are left as they are.
- A piece whose simplified form would open an edge or mix two materials keeps its triangles.

### The limit

The budget is met before a torn sheet gets its inner side and its edge, and it leaves the cables and
the rubble out. `most` counts everything that is drawn. The four building workflows set it to 1.5; the
others leave it off, and their wrecks are the same bytes as before it was there.

- The cables may take 12% of it: the smallest go first.
- Everything else is simplified with one error for all pieces, the smallest that fits (found by
  halving, twelve times), so the triangles go to the pieces whose shape needs them.
- Where the pieces lie is settled before, so a simpler piece lies as the finer one did.
- Where a torn sheet's bright edge was joined to its side, the side is painted dark again.
- What the shells could not be brought down to is taken off the rubble. The texture's seams set a
  floor below that: a limit of 1.0 was missed on a station wrecked twice (1.28).

The levels of detail then come from `ae_gltf::lod::generate_debris`: the ladder every model gets,
but a level may hold as little as 0.4 of its rung's target (0.8 for others), since on loose parts
pruning drops whole parts at once.

## The workflows

| Workflow | For | What it does |
|---|---|---|
| `robot_deformation` | machines | two tears, 88% of the parts mangled, 60% of the surface deformed (7 dents, crumpled), 30% of the limbs bent by up to 40°, 15% of the rest broken off, a 12% sag, what nothing holds up fallen, charred and matt |
| `robot_shred_to_pieces` | machines | six tears with cables, 88% of the parts mangled, 25% of the surface deformed, 70% of the rest scattered up to 1.1 footprints out, what nothing holds up fallen, charred and matt |
| `bloody_organic` | creatures, an explosion | limbs bent, 20% dented, 35% of the rest torn off by limb with ragged wounds, an 18% sag, blood; a crust over 0.72 |
| `shot_organic` | creatures, a blaster (`sear=0.25`: bullets) | whole; eight shots of 0.276 footprints, the craters burnt shut; a crust over 0.9 |
| `seared_organic` | creatures, a beam | one slash, half of what lies between the cuts moved off, three grazes, the cut faces flat and cooked, no blood; a crust over 0.9 |
| `metal_building_damaged` | a machine-like building | it stands: pulled out of true by 15% of its height, 88% of the parts dented, gouged or bitten into, 12 scraps about, charred and matt, its lights dead |
| `metal_building_destroyed` | the same | seven tears with cables, 60% of the rest broken off and scattered up to half a footprint out, what nothing holds up fallen, 35 scraps |
| `stone_building_damaged` | a stone building | it stands: out of true by 10%, 24 chips off its edges, 16 lumps about, soot and ash |
| `stone_building_destroyed` | the same | ten cuts with rough faces, ten chips, 92% broken off and moved by up to 0.3 footprints, 60 lumps, soot and ash |
| `rock_shatter` | rocks | five cuts, every chunk moved and turned a little, the cut faces in the interior colour |
| `tree_fell` | trees | cut at 12% of the height, the top toppled, the stump kept, 40% of the leaves gone |
| `burnt` | anything | nothing moved; charred, dulled, 85% of the cut-out shells gone |

`budget` is 0.75 for creatures and damaged metal buildings, 1.5 for stone buildings and 0.5 for the rest.

The creatures' blood is blue by default (`blood_colour`, linear RGB: `--set
blood_colour=[0.32,0.018,0.015]` for red).

A workflow is a recipe by name. `--deform PCT` and `--shred PCT` set the two shares as
percentages, `--set FIELD=VALUE` sets any field of `ae_wreck::Recipe`, and `--recipe FILE.json`
gives a JSON object of fields (its `"workflow"` names the workflow to start from):

```json
{"workflow": "robot_shred_to_pieces", "seed": 7, "deform": 0.3, "shred": 0.6, "bones": "pieces", "break_seconds": 1.2}
```

Shares are of the surface's area, 0 to 1. Lengths are in footprints, so one recipe fits a small
model and a large one.

## Degrees

`ae-tool model wreck SUBJECT --degree D` takes a kind of thing and how far gone it is, from 0 (worn,
whole) to 1 (a heap), in place of a workflow. The other flags change the recipe as they do a workflow's.

| Subject | 0.5 | 0.75 | 1 |
|---|---|---|---|
| `robot` | `robot_deformation` | `robot_shred_to_pieces` | a heap: nine tears, all of it broken off, a 35% sag |
| `creature` | `bloody_organic` | | nothing but pieces |
| `metal_building` | `metal_building_damaged` | `metal_building_destroyed` | a low heap of scrap |
| `stone_building` | `stone_building_damaged` | `stone_building_destroyed` | a low heap of rubble |
| `rock` | split into six chunks that still stand together | `rock_shatter` | low rubble: 15 chunks or more, bedded in |
| `tree` | `tree_fell` | | the trunk in pieces, no leaves |

Between two of them every number of the recipe is in proportion, and what is no number (a flag, a list) is the
nearer one's (`Recipe::degree`). The workflows themselves are what they were, byte for byte.

**A wreck of a wreck.** The input may be a wreck. `--living FILE` then names the model it was
(`Recipe::again`):

- `budget` and `most` are shares of the living model's triangles.
- Its sheets have their inner sides, its wounds their layers and all of it its stains, so it is not torn,
  mangled, charred or bloodied again. A machine and a creature are cut straight through and come apart there;
  stone is broken as before. Without this a torn mech wrecked again went from 2,770 triangles to 7,658; with it to 4,302.
- A creature is better made from the living model at a degree of 1: cutting its wounds again costs
  10,450 triangles against 5,506.

Three more flags are for a game's content:

- `--content DIR` leaves the textures to the living model: the file names them (`models/stan.aemodel#0`,
  `Model::borrow_textures`) and the client fetches them when it loads the wreck. The renderer keeps one image for equal
  textures, so a wreck costs no texture memory beyond its model's.
- `--centre` puts the wreck's middle over the origin and prints where it was: the units' `Death` clips throw
  the body 1.1 to 2.1 footprints off the place the unit stood.
- `--error SHARE` starts the file at the coarsest level that is on average (RMS) within that share of a
  footprint of the full one. The flat faces of many cuts are in thousands of triangles that show nothing.

`--set heading=DEGREES` is the way a toppling piece falls, from +x toward +z (random by default).

## The game's wrecks

The content's five creature corpses were made before the monsters had a team-coloured part; made again
they break into other pieces. Made again, the orc's heap comes out with a bone at no place (NaN) and the tool
refuses to load it, so a run of the whole script stops there: make the later ones by name.

`tools/wrecks/make.sh` makes all 46 from the content's models, in about a minute, the same files each time, as they
leave their textures to the living models. How the game uses them is in `docs/PLAN.md` § Wrecks by degrees. Those
of units and buildings have a bone per piece (`bones=pieces`). The first wrecks of the machines and the
buildings (leela, stan, george, crawler, mike, station, altar) have a 1.8 s `Break` clip, which Skirmish plays as
they cook off (`docs/PLAN.md` § Wrecks cook off); the creatures' corpses, the aircraft and the heaps have none. The hulls' and the
yards' is a gentle one of 1.5 s, `afloat` (`docs/PLAN.md` § Navies).

Rebuilt on 2026-12-20 with the machines' fall and the bones. The creatures' and the buildings'
triangles stayed as in the table. The mechs' are now leela 3,989, stan 3,223, george 3,328, mike
2,762 and mike's heap 4,328. George's wreck lies differently: its middle moved by 0.28 footprints,
and `wrecks.json`'s `at` was kept, so the sim plays as before and the wreck appears that far off the
dying body.

| | First | Then |
|---|---|---|
| leela, stan, george | `robot` 0.5: 3,884, 3,235, 3,149 triangles | goes |
| crawler | `robot` 0.5: 3,432 | goes |
| crab | `creature` 0.5: 2,717 | goes |
| battleship, galleon, submarine | `robot` 0.5: 8,582, 7,474, 2,516 | goes |
| shark | `creature` 0.5: 1,476 | goes |
| mike | `robot` 0.5: 2,770 | `robot` 1 from it: 4,302 |
| alien, demon, frog | `creature` 0.5: 5,755, 5,031, 3,758 | goes |
| orc | `creature` 0.5: 5,505 | `creature` 1 from the living: 5,506 |
| station | `metal_building` 0.5: 2,068 | `metal_building` 1 from it: 2,142 |
| altar | `stone_building` 0.5: 1,218 | `stone_building` 1 from it: 2,625 |
| shipyard, wharf | `metal_building` 0.5: 2,298, 3,848 | `metal_building` 1 from it: 3,040, 4,839 |
| the boulders, outcrop, cliff | `rock` 0.5: 1,588, 1,854, 1,266, 2,048, 4,041 | `rock` 1 from it: 2,017, 2,374, 1,920, 2,464, 3,639 |
| slab, log | `rock` 1: 870, 1,024 | |
| the four trees | `tree` 0.5, along +x: 2,521, 1,495, 1,276, 750 | |

## Looking at one

`--preview FILE.ppm` (and the `sheet` example) draw the model on the CPU: its full level at rest,
each triangle its material's base colour times the vertex colour, lit from one side, over a
chequered ground that hides what lies under it. Back faces of a one-sided material are left out,
as the renderer leaves them out, so a hole shows as a hole. Textures are not drawn. For the real
picture, load the file in the client: `ae-client --model FILE.aemodel --capture FILE.ppm`.

## Checked

All on 2026-12-20, with a dev build.

- `cargo test -p ae_wreck` (35 tests): closed cuts on a box over 39 seeds and one to three cuts;
  a creature's wounds (torn, shot, cut by a beam) watertight over five seeds, before and after the
  simplifying; a torn shell closed by its inner side and its edge over seven seeds; each way to
  mangle opening no seam, and the six ways dealt to six parts one each over 19 seeds; leaves not
  simplified; a seared cut black and not bleeding; one vertex a side at each
  point of a cut; seams kept through a deformation; the shares on 40 boxes; the same bytes twice;
  a tree felled beside its stump; loops that touch at a point and a chain closed across its gap;
  the `Break` clip's start, middle and end; a box closed after its chips; a warped model's foot in
  its place; what nothing holds up coming down; ash lighter than none; and the content models through
  all twelve workflows, with every shot hole closed, the monsters' budget met, the mechs' wrecks
  together no dearer than the living mechs, and the two buildings' wrecks within 1.5 times the
  living, also when the damaged one is wrecked again.
- The four monsters by the three creature workflows (seed 1), full level and coarsest level. No
  chain is left open in any of the twelve. A file is 0.53 to 0.93 MB.

  | | `bloody_organic` | `shot_organic` | `seared_organic` |
  |---|---|---|---|
  | alien (7,676 triangles) | 5,755 to 136 | 5,757 to 164 | 5,757 to 68 |
  | demon (6,712) | 5,031 to 58 | 5,033 to 40 | 5,033 to 32 |
  | frog (5,016) | 3,758 to 58 | 3,761 to 279 | 3,760 to 62 |
  | orc (7,344) | 5,505 to 72 | 5,508 to 88 | 5,506 to 192 |

- The four mechs, the same way. A file is 2.6 to 3.2 MB, of which 1.9 to 2.0 MB are the source's
  textures again.

  | | `robot_deformation` | `robot_shred_to_pieces` |
  |---|---|---|
  | leela (2,368 triangles) | 3,884 to 608 | 5,276 to 737 |
  | mike (6,062) | 2,770 to 36 | 4,677 to 736 |
  | george (7,864) | 3,149 to 293 | 4,577 to 72 |
  | stan (6,110) | 3,235 to 100 | 4,488 to 250 |
  | all four (22,404) | 13,038 | 19,018 |

- The client drew the twelve creature wrecks and the eight mechs' in place of the live models, at
  the full level from close by, with shadows and no validation message, and the shredded mechs and
  a mix of four wrecks from further off at its own choice of level: `ae-client --no-audio --battle --units 300 --ticks 20 --camera
  1630,2110,38,0.6,0.6 --unit-lod-pixels 0 --model 1=alien_wreck.aemodel --model 2=... --capture FILE.ppm`.
- The two buildings, full level and coarsest level, three recipes a stage. A file is 1.2 to 1.6 MB.
  The client drew all twelve from close by with no validation message.

  | | damaged | destroyed |
  |---|---|---|
  | station (1,622 triangles, metal) | 2,068 to 356, 1,709 to 209, 2,431 to 238 | 2,432 to 140, 2,429 to 108, 2,433 to 642 |
  | altar (816, stone) | 1,218 to 311, 1,025 to 535, 1,220 to 311 | 1,222 to 28, 1,221 to 119, 1,221 to 106 |

  The first of each is the workflow as it is. The others, in order:
  - station damaged: `--seed 4 --set warp=0.28`; `--seed 7 --set fracture=8 --set 'ways=["bite","bite","dent"]'`
  - station destroyed: `--seed 3 --shred 90 --set fracture=9 --set scatter=0.6`; `--seed 5 --shred 40
    --set fracture=5 --set scatter=0.4`
  - altar damaged: `--seed 3 --shred 12` (pillars down); `--seed 5 --set warp=0.2 --set ash=0 --set
    chip_radius=0.15`
  - altar destroyed: `--seed 3 --set fracture=6 --set scatter=0.45`; `--seed 4 --set fracture=13 --set
    scatter=0.7 --set tumble=0.7` (no room is left for its rubble but six lumps)
- The props branch's models, written by the tool but not drawn by the client: the three boulders
  by `rock_shatter` (3,000, 3,000 and 2,000 triangles to 3,046, 3,438 and 2,122), and `tree_a`
  and two dead trees by `tree_fell` and `burnt` (5,080, 2,604 and 1,498 to half of that).

## Limits

- **A wreck's textures are the source's, stored again** unless `--content` leaves them to it.
- **Stains are as fine as the mesh.** The textures are block-compressed and the repository has no
  decoder, so no texture is changed. On a textured material a stain can only darken. There is no
  grain finer than a triangle.
- **A machine of few triangles costs more dead than alive**: leela's shredded wreck has 5,276
  triangles for 2,368. Torn edges and sheets with two sides need a minimum.
- **Some mechs' wrecks stop simplifying early**: the coarsest levels of leela's two and of mike's
  shredded one have 608 to 737 triangles. Loose sheets and cables either stay or all go at once.
- **A rock's wreck costs about what the rock does**: its scan's texture has many islands, whose
  borders stay. (With those borders given up, the three boulders came down to 2,354, 2,374 and
  996 triangles.)
- **`blood`, `wear`, `scorch`, `crust` and `grazes` are a creature's** (`interior = "flesh"`); on
  anything else they do nothing.
- **A severing plane fits a ring that is nearly flat.** A part whose ring is too bent for one
  plane parts along its triangles' edges instead, and that wound's edge follows the mesh.
- **Shots avoid the model's own openings** (an eye socket, a mouth), so a model with many of
  them takes fewer holes than asked.
- **A wreck of a wreck of stone** may miss its limit: the altar's heap has 2,625 triangles, 3.2 times the
  living's. Its seams are its borders.
- **Pieces may overlap.** There is no physics: a piece does not rest on another.
- **"Held" is a test of touch, not of weight**: a limb set into the body stands as it did in the
  pose, wherever it points, and a scrap that touches a held part hangs from it.
- **A dent may push a surface through another.**
- **A loop inside a loop is filled twice.** A cut through a hollow body with an inner wall would
  need the inner loop as a hole in the outer face; both are filled, so the cavity is closed
  over.

## Not built yet

- **A wreck by the weapon that killed**, or by how hard: the three creature workflows could be three files of one
  model, and a kill far past the last hit point could leave the second wreck at once. Nothing picks one.
- **Moss, sand drifts**: an old wreck looks like a new one.
- **Plants** bring their own levels of detail (`--levels`); `ae-tool model wreck` makes a wreck's levels with the
  simplifier, which thins a crown with distance.
- **Texture stains** (scorch and blood in the base colour texture, a darker roughness): needs a
  BC7 decoder, or the source images from the glTF.
- **A decal under the wreck** (a blood pool, a scorch).
