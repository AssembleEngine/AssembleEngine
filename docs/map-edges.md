# What lies past the map's edge: options

The looks below are stand-ins in the terrain's and the water's shaders
(`client/skirmish/shaders/map_edge.glsl`), chosen with `--set edges=N` or in the menu, to rate before
one is designed properly. The comparison sheet is `docs/map-edges/all_looks.jpg`.

## Today

The map is a slab: 1024 x 1024 cells of 8 m (8,192 m a side), heights 5 to 113 m, water at 12 m,
a river that leaves through two opposite edges. The camera's orbit point is clamped to the map,
its pitch goes down to 0.08 rad (about 5°) and its distance out to twice the map's extent
(`bins/ae-client/src/lib.rs`, `steer`). So near an edge, or zoomed out, the view sees past it.

- From inside, looking out, ground and water stop at a straight line against the haze (the sky
  below the horizon is the fog's colour, `atmosphere.glsl`).
- From outside, the land's sides are open; the water's sides are closed by `water_wall.*`.
- Fully zoomed out, the map is a thin square floating in grey.

![today](map-edges/0_today_in.jpg)

## How others do it

Primary sources are thin: most studios do not publish their map edge. The ones found fall into
five families.

| Family | Who | What is built |
|---|---|---|
| Continue the world | Total War, Cities: Skylines II, Call of Duty | Real terrain past the playable area, coarser. Total War: the playable area is the camera's bounds, physics and pathing run in a 2048 m square, and "the Tile Map is rendered up to a distance of 8km from the centre of the battlefield" ([Terry intro](https://wiki.totalwar.com/w/TWW_Assembly_Kit_Terry_Intro)). CS2: an optional "extended world map" with the playable heightmap's resolution, whose "center 1024x1024 area" matches the playable heightmap (so, our reading: 4 times its width at a quarter of its density) ([dev diary 2](https://www.paradoxinteractive.com/games/cities-skylines-ii/modding/dev-diary-2-map-editor)). Call of Duty: a low-resolution "vista terrain" with the playable terrain cut into it, and "vista UVs" (a second, coarser texture tiling blended in with distance) so far ground keeps texture ([Advances 2023](https://advances.realtimerendering.com/s2023/Etienne%28ATVI%29-Large%20Scale%20Terrain%20Rendering%20with%20notes%20%28Advances%202023%29.pdf)). |
| Unplayable buffer of real terrain | StarCraft II, Warcraft III, Company of Heroes 2 | The playable area is smaller than the terrain; the ring between is ordinary terrain units cannot enter. SC2's editor separates map size, playable area and camera bounds ([map properties](https://s2editor-guides.readthedocs.io/New_Tutorials/01_Introduction/008_Map_Properties/)); how SC2 shades the ring was not found. Warcraft III marks a boundary and darkens it with an "edge shadow" (file-format wiki, from a search summary; the page did not load). CoH2 shows a black border where the playable area is smaller than the terrain, and mappers paint an impassable out-of-bounds ring 32-64 m wide, wide enough to fill the view at the edge ([coh2.org](https://www.coh2.org/topic/18826/title/post/190059), [coh2.org](https://www.coh2.org/topic/13780/title/post/118830); forum posts, anecdotal). |
| Mirror the map | Spring / Beyond All Reason (open source, not AAA) | BAR's `map_edge_extension2.lua` draws the heightmap mirrored over each edge, darkened, bent down with distance and faded out at about 0.58 map sizes ([source](https://github.com/beyond-all-reason/Beyond-All-Reason/blob/master/luaui/Widgets/map_edge_extension2.lua)). Tribes 2 mirrored its terrain too, by one forum user's recollection ([forum](https://forums.unrealengine.com/t/landscape-tribes-2/35494), anecdotal). |
| Endless water | Crest, projected grid | Camera-centred LOD rings that double in scale, or a screen-space grid projected onto the water plane, cover the water to the horizon ([Crest](https://crest.readthedocs.io/en/4.20.1/user/system-notes.html), [Johanson 2004](https://fileadmin.cs.lth.se/graphics/theses/projects/projgrid)). |
| Hide with atmosphere and backdrops | Unreal's height fog, Source's 3D skybox, Ghost of Yōtei | Height fog with a start and cutoff distance ([UE docs](https://dev.epicgames.com/documentation/unreal-engine/exponential-height-fog-in-unreal-engine)); a 1/16-scale model of the surroundings drawn as the sky from a camera that follows the player (Valve wiki, from a search summary; the page did not load); distant mountains baked into textures ([Yōtei](https://blog.playstation.com/?p=411201)). |

Stylised edges (Civilization VI's parchment, Planetary Annihilation's spheres with no edge) are
design choices more than rendering techniques; both sources are reviews and forum posts.

No usable source was found for: Age of Empires II DE and IV, Age of Mythology Retold, Company of
Heroes 3, Anno 1800 and 117, Civilization VII, Northgard, Stormgate, Tempest Rising, Homeworld 3,
Halo Wars 2, Manor Lords, Frostpunk, the diorama games (Townscaper, Bad North, Dorfromantik),
Far Cry, Horizon, Battlefield, Flight Simulator and Assassin's Creed IV's ocean. Adrian
Courrèges' Supreme Commander study does not cover the map's edge.

Of the sources found, the AAA answer is the first family: real, coarser terrain far past the
playable area, with the playable bounds shown some other way (the camera's bounds, a darker ring,
the minimap). Three documented games out of about twenty searched; treat it as a lead, not a
survey.

## The sketch

The shapes off the map are analytic. In the terrain's resolve (`terrain.frag`) every pixel tests
its ray against them, up to the surface the visibility buffer holds there (or without end over the
sky), and shades what it meets first; the water's surface and wall drop fragments that lie behind
them. No new pass, mesh or texture. The first round shaded only the sky's pixels, so from outside,
through the cut a hill makes at the edge, the map's far ground showed where the cut side should be
(and the map's water showed through the shapes); the second round fixed that. Today's look keeps
that defect: it is the game's own. The look is chosen with `--set edges=N` or in the menu
(the frame's flags carry it to the shaders); slab (3) is the default. The captures were made
with the release client, `--units 0`, at 1600x900.

| `edges=` | Look | What it draws |
|---|---|---|
| 0 | none | nothing (the game today) |
| 1 | mirror | The map mirrored over each edge, with its own tileset materials, ray-marched (up to 240 steps), a little darker past 400 m. It reaches 1.5 map sizes; it fades into the haze from 2.5 km off the map, or from 0.35 of the camera's distance to the map's centre when that is farther, to twice that. Water at the water level where the mirrored ground is lower. The water wall's far sides are off. |
| 2 | sea | Endless water at the water level; the land's sides cut as cliffs in the edge's own material down to the sea. |
| 3 | slab (default) | A diorama: the land's sides cut down to 80 m below the lowest ground, darker down the cut, nothing around it. |
| 4 | dark | The map's last 300 m dimmed to 15% at the edge, near-black ground beyond, dark sides. |
| 5 | clouds | A deck of cloud 40 m under the lowest ground; the sides cut down into it, mist at its top. |

Earlier rounds also sketched a mirror bent down with distance (as BAR does) and a generated
outfield (terraced noise hills past the mirror's first few hundred metres, with a dark band
inside or outside the map's edge). They were dropped before the merge.

### Cameras

`in`: inside, looking out over the river's exit (`--camera 400,7700,1500,1.571,0.3`).
`out`: the same exit from outside (`…,0,0.3`). `low`: a corner at the lowest pitch
(`300,300,600,0.785,0.08`). `far`: the whole map at twice its extent (`4096,4096,16384,0.785,0.6`).
`cut`: from outside, low, at a corner hill the edge cuts (`150,150,700,3.93,0.12`).
The sheet has a row per look (0 at the top) and a column per camera.

To fly one: `cargo run --release --bin ae-client -- --units 0 --set edges=N`. The menu changes it during a match
(Graphics, Ground, "Map's end"), at once.
`tools/map_edges/capture.sh` captures all six looks at the five cameras with the release client
into `target/map-edges/` and puts them on one sheet there (`all_looks.jpg`, copied here by hand);
`tools/map_edges/capture.sh N NAME` captures one look.

![all looks](map-edges/all_looks.jpg)

### What the captures show

- **Mirror** holds best at a low camera: the corner view shows mirrored mesas, and you cannot tell
  where the map ends. That is also its fault: the edge no longer reads, and mirrored features
  repeat (the river forks back at the edge; zoomed out, mesas repeat symmetrically on each side).
  The stand-in water does not match the river's surface. Bent down with distance, as BAR does, it
  drowned on this map, whose low ground sits a few metres above the water: past about 1 km it
  became islands in a sea.
- **Sea** is the most coherent with the river, which now runs into something. The land's cut
  sides are low here because the edge is near the water level. Zoomed out, the sea fogs to a flat
  blue-grey. The stand-in water does not match the river's surface exactly (it is not the water
  pass).
- **Slab** changes nothing from inside. From outside and zoomed out the cut sides, in the map's
  own cliff rock, make the floating square read as a deliberate model.
- **Dark** reads clearly as a boundary, but at a low camera the black ground meets the haze in a
  dark band at the horizon, and the river (the water pass is not dimmed) stays bright to the
  edge.
- **Clouds** gives a horizon at every camera and suits mesas; the river ends at a cliff into
  cloud.

## Building one for real

All of it is game code in `client/skirmish`, under the engine boundary rule; nothing changes the
sim, nav or digests. The sketch has no depth, shadows, reflections or refraction for what it
draws, and its water is not the water pass's.

| Option | Real build | Low camera | Zoomed out | The river | Boundary reads | Cost |
|---|---|---|---|---|---|---|
| Continue (mirror, or a generated outfield) | A coarse ring of terrain around the map: the LEB domain grown, or a second ring mesh, sampling a folded or generated height; vista UVs for far texture. Not a per-pixel march. | best | needs a reach past 0.6 map sizes or a fade into fog | continues | needs a cue (dim band, line) | a ring of terrain to draw; unmeasured |
| Sea | The water pass's surface (today one quad over the map, and the wave patch's CBT mesh around the camera's focus) extended past the map with camera-centred rings; the cut sides as geometry, like `water_wall`. | good | good | runs out to sea | yes, a coast | a water ring; unmeasured |
| Slab | Four side quads per edge with the edge's heights on top, `water_wall` as the template. | unchanged | good | its wall already closes it | yes | small |
| Dark | A dim factor in the terrain and water shading; dark ground or nothing beyond. | poor | good | must be dimmed too | strongest | small |
| Clouds | A cloud deck at a fixed height, from the cloud layer's noise; cut sides as with the slab. | good | good | ends at a cliff | yes | small; unmeasured |

A playable area smaller than the terrain (SC2, CoH2, Total War) is the only option that touches
the map format, the camera clamp and the sim: nav and the sim would have to keep units in the
inner area. It is listed for completeness, not sketched.

GPU costs are not measured: the per-pass times the captures print are not benchmarks, and the
mirror's march (up to 160 height reads and a full tileset lookup a pixel) would be the wrong way to
build it.

## Open

- Which look to take further. The sheets vary the look, not the amount; within a look, the
  amounts (bend, dim width, deck height, reach) are first guesses.
- Combinations: the commercial answer pairs continued terrain with a boundary cue, so mirror +
  a narrow dim band, or sea + slab sides, are natural pairs to capture next.
