# Zoomed-out unit icons: how other RTS games do it (2026-12-21)

Research, written before the prototype was built (`client/skirmish/src/icons.rs`, its
settings `--set icons.*`); nothing here is measured. It covers how RTS games and engines replace units
with icons as the camera zooms out, then what AssembleEngine has today and the choices open to it.

**How far to trust each claim.** Each one carries a tag:

- **[code]**: read in the source at the commit listed under [Sources](#sources).
- **[dev]**: published by the developer, or a developer quoted in the press.
- **[press]**, **[player]**: a journalist's or a player's description, not checked in the game.
- **[inferred]**: our reading of the evidence.

The open-source games (Beyond All Reason, Zero-K, Forged Alliance Forever's scripts) are well covered.
The closed ones (Sins, Ashes, Homeworld, Planetary Annihilation, WARNO, Total War) are thin, and
several of their forums refused automated reading.

## Findings

1. **Icons keep a roughly constant size on screen**, multiplied by a per-type factor (mostly 0.4 to 5
   in Beyond All Reason). They do not shrink with the world.
2. **The best switch rule compares sizes on screen**: drop the model once it is smaller than its icon.
   A plain distance threshold is simpler, but switches large and small units at the same moment.
3. **Few games really cross-fade.** Beyond All Reason switches hard, by its own choice of settings.
   Zero-K fades the icon in while the model is still drawn.
4. **Team colour fills the icon**, and selected units turn white. Shape carries the unit's type.
5. **Icon type is information.** An unidentified radar contact gets a generic icon, and becomes typed
   only once it has been seen.
6. **Draw order is a design decision**, set per type so that important units stay on top of crowds.
7. **Grouping is where the evidence is weakest and where we need it most.** Ashes and Homeworld 3
   merge icons, but neither publishes its rule. The open-source games do not group at all.

## Comparison

| Game | Model to icon | Icon size | Colour | Grouping |
|---|---|---|---|---|
| Beyond All Reason [code] | Hard switch past a zoom, and only when the model is smaller than its icon | Share of the screen × type factor | Team; selected white | None in the engine's icon drawing |
| Zero-K [code] | Icon fades in and grows ahead of the switch distance | World size growing with √distance × type factor | Team; selected white | None in the icon widget |
| Supreme Commander: FA (FAF) [code] | A fade-in zoom per mesh | Fixed art with 1×, 1.5×, 2× options | Not found | None found |
| Ashes: Escalation [press] | Icons by unit class, then armies, then a height map | Not found | Not found | Units merge into an army |
| Homeworld 3 [dev] | A tactical overlay; ship models are also enlarged with distance | Not found | Not found | On in the Modern preset, off in Legacy |
| Sins of a Solar Empire 2 [player] | Switches after a small zoom out | Not found | Not found | Not found |
| Planetary Annihilation [player] | Not found | 52 px atlas cells; the size on screen not found | Primary and outline colours mapped from the art | Not found |

## Blending icons with models

**Recoil, the engine of Beyond All Reason and Zero-K, has two modes** [code]
(`UnitDrawerData.cpp`, `UnitDrawer.cpp`).

- **World mode** (the default). A unit becomes an icon past a distance:
  `d² > UnitIconDist² × 750 × typeDistance²`. The default of 200 gives about 5,477 world units. The
  model stops on the same frame the icon starts.
- **Screen mode** (`UnitIconsAsUI`). The model is dropped when both hold:
  - the zoom distance, divided by the type's size factor, is past `UnitIconFadeStart`;
  - the unit's radius on screen is under 0.9 of the icon's half-size.

  Between `FadeVanish` and `FadeStart` the icon is drawn over the model, its alpha going from 64 to
  255 of 255. A comment says icons are unrecognisable below 64, so the fade never starts from zero.

Screen mode has a useful consequence: a very large unit keeps its model under its icon long after
small ones have lost theirs.

**Beyond All Reason** runs screen mode with both fade distances set to 3,300, and its options slider
moves the two together [code] (`springconfig.lua`, `options/rows/ui.lua`). The fade never happens, so
the icon appears in one step. Players choose the distance, not the softness. (It also sets a
`UnitIconFadeAmount`, which nothing we searched in the game or the engine reads.)

**Zero-K** draws its own icons and does fade [code] (`gui_radar_icons_gl4.lua`):

- The fade covers the last 35% of the distance before the engine's switch, about 0.6 of a doubling.
- Over that range alpha goes from 0 to 1 and the size eases from 40% to 100%.
- The model is drawn throughout, so nothing disappears before its icon is solid.
- Radar-only contacts skip the fade: they have no model to blend with.
- Two older widgets, off by default, treat all units alike, by camera height. `gui_iconheight` switches
  them at one height, so that at a low camera far units stay models. `gui_icontransition` draws icons
  over the models between two heights (350 and 4,500), growing them from 6 to 58 as the camera rises
  to meet the engine's own icons.

**Forged Alliance** gives each mesh an `IconFadeInZoom`, documented as the "zoom level at which to
start fading in the strategic icon" [code]. It is 130 in all 15 unit blueprints we sampled, from
scout to experimental. The fade itself is in the closed engine. An option shows icons at every zoom.

**Complaints.** Sins 2 players say icons replace ships after the smallest zoom out, and ask for a
distance setting or a way to turn them off [player]. Homeworld 3's enlargement of distant ships
(NLIPS) can also be turned off [dev].

## Size

- **Recoil, screen mode** [code]: full width = 0.5% of the view's long side × the user's scale ×
  `(0.75 × type size + 0.25)`. The last term pulls sizes toward 1, so types differ less than their
  data says.
- **Beyond All Reason** corrects that for the display [code] (`options/upkeep.lua`): 1.5× at 1080p
  falling to 1× at 4K, and no growth on ultra-wide screens. With its 1.15 default, a size-1 icon is
  about **17 px at 1920×1080** and **22 px at 3840×2160** (computed from the formulas).
- **Recoil, world mode** [code]: half-size = `0.4 × √distance × type size` in world units, with
  distance capped at 8,000. On screen the icon still shrinks as the camera leaves, but only as
  1/√distance. A type can also scale with its unit's radius.
- **Forged Alliance Forever** [code]: a user scale of 1×, 1.5× or 2×, the 1.5× labelled "may cause
  distortions", probably because the icons are small bitmaps [inferred]. Units, projectiles
  and resource deposits have separate scales.

Type size says how important a unit is, not only how big. Beyond All Reason's own code uses it that
way: 1.3, 1.8 and 2.9 are where a mobile unit counts as medium, heavy and super.

## Team colours and shapes

**Colour** [code]

- Recoil multiplies the icon's image by the team colour, one colour per player, so light areas take
  the colour and dark outlines stay dark. Its minimap can use own, ally and enemy colours instead.
- **Selected units are drawn white**, in the engine and in Zero-K's widget. It costs nothing, but
  hides the team colour, which is harmless while only one's own units can be selected.
- Remembered buildings out of sight are dimmed: to 0.8 of their colour by engine default.
- Forged Alliance ships a separate image per state: rest, over, selected and selected-over.
- Planetary Annihilation's shader maps colours in the art to the player's primary colour and an
  outline [player]. The page calls most of its internals speculation.

**Shape.** Beyond All Reason's guide [dev] encodes three things, each its own way:

| What | How |
|---|---|
| Kind of unit | Outline: circle for bots, diamond for vehicles, triangle for aircraft, square for structures, shield for defences, rounded square for ships |
| Tech level | Dots at the bottom: none, two or three |
| Role | The symbol inside, "the weapon symbol determines exactly what unit this is" |

Forged Alliance uses the same scheme in its file names, such as `icon_land1_directfire` or
`icon_bot3_antiair`: kind, tech level, role [code]. Commanders and experimentals get shapes of their
own.

## Draw order

Icons are drawn without a depth test, so something must decide who is on top.

- **Beyond All Reason** gives each type an order [code] (`gamedata/icontypes.lua`). From the bottom:
  walls and mines, buildings, defences, strategic structures, ground units, aircraft, commanders.
  Ground units and aircraft are ordered by icon size within their band, "so a big unit stays readable
  inside a swarm".
- Units of equal order sort by depth. The engine leaves this off by default, because it "makes overlap
  stacking change as units and the camera move". Beyond All Reason turns it on.
- **A decoy takes the order of the unit it imitates**, "or the stacking gives it away".
- **Forged Alliance** has `StrategicIconSortPriority` per unit: 0 for a commander, 45 for an
  experimental, 135 for a light tank, 210 for a wall [code]. Lower appears to be on top [inferred]: the
  scripts we read use the number only to order the build menu, and the link to drawing rests on a
  2015 changelog line about some icons appearing "above other building icons when zoomed out".

## Grouping

- **Ashes: Escalation** [press]: past a further zoom "individual units are merged together into an
  army". Stardock's Brad Wardell said they "didn't want the game to turn into a 'sea of icons'" and
  took Sins as the guide [dev]. The rule for who merges was not found.
- **Homeworld 3** [dev]: "icon amalgamation" merges icons in a small area. The Modern preset has it on.
  The Legacy preset turns it off "so you can see every unit icon". It shipped as an option, so
  expect players to disagree.
- **Recoil, Beyond All Reason, Zero-K**: no grouping in the icon drawing we read. They rely on draw
  order and size.

**Map software has a published algorithm.** Mapbox's Supercluster [code]:

1. Take each unvisited point, find its neighbours within a radius (40 px by default) and merge them.
2. Put the cluster at the average position, weighted by the number of points.
3. Repeat for each zoom level out, on the previous level's clusters, so clusters nest.

It is built for points that stand still. Nothing we read covers keeping clusters stable while units
move. Merging in list order would let groups flicker as units pass each other [inferred].

## Visibility

Recoil's rules [code] (`GetUnitIconIndex`, `DrawUnitIconsScreen`):

| What the player knows | Icon |
|---|---|
| In line of sight | The unit's own icon |
| On radar, seen earlier and tracked without a break | The unit's own icon |
| On radar, never identified or contact lost since | The default icon |
| A building seen before, now out of sight | Its icon, dimmed |
| Otherwise | None |

- A radar contact is always an icon, however close the camera is.
- A radar icon stands at the position radar reports, error included, not at the true one.
- In Beyond All Reason the default icon sorts among ground units, as unknown contacts are "usually
  mobiles".
- In screen mode, units under construction and dead ones never give up their model.
- Beyond All Reason hides icons along with the UI, for screenshots.

**Clicking** has to follow the icon. Recoil stores each icon's size as a world radius on the unit, "used
for clicking on iconified units".

## General-purpose engines

- **Unreal's Mass** switches each entity between a high-detail actor, a low-detail actor, an instanced
  mesh and nothing, by distance and visibility [dev]. We found no icon step: a game adds its own.
- We found nothing equivalent for other general engines, and did not search them in depth. Icons
  appear to be game code everywhere, which agrees with our own boundary.

## What AssembleEngine has today

- **Minimum size.** `sizeUnit` keeps a unit at least `units.min_pixels` wide. The default went from
  7 px to 1 px because crowds swelled into one another in `--battle2`.
- **Radar dots** (`client/skirmish/src/radar.rs`): a red disc per contact, 3.2 to 8.5 px in radius on a
  900-pixel-high screen, moved out of ground in sight. This is most of an icon pass already.
- **Colour.** A unit takes its side's colour, the icons', but only on the material
  `ae.class_colour`, where its base colour's alpha says (docs/models.md). Of Skirmish's models only
  George has that material.
- **What a contact reveals.** A radar row carries `Team` and `Position` and no `Look`, so the client
  cannot know its type. We found no memory of a unit having been identified before.
- **Remembered units.** The client has a `Ghost` state, labelled "Last known", but the sim sends none
  yet. It is the place for Recoil's dimmed buildings.
- **Picking** tests a ray against the unit's volume first. On a miss, own units and radar contacts
  within 24 px of the click still count. An enemy in sight must be hit exactly, which is hard once it
  is a few pixels wide.

## Choices for Skirmish

These are proposals for the user to decide. All of it is game code in `client/skirmish`, beside the
radar dots; `ae_render` needs no new pass.

| Question | Suggestion | Why |
|---|---|---|
| When to switch | Compare the unit's size on screen with its icon's | Handles 2.5 m units and 20 m factories with one rule |
| How to blend | Zero-K's: fade the icon in over the model, then drop the model | No gap; 0.6 of a doubling is about 3 to 4 wheel notches here |
| Size | Constant pixels scaled to the display, a small per-type factor, a user slider | What Beyond All Reason arrived at |
| Colour | Side colour fill, dark rim, white when selected | The rim is what keeps the dots readable today |
| Where to draw | After the tonemap (not checked that the module can add a pass there) | Colours stay exact; the radar dots go through the tonemap |
| Order | A fixed order per type; ties by entity id | Stable while the camera moves |
| Clicking | Nearest icon within its drawn size, topmost first | Matches what the player sees |
| Radar contacts | Keep one generic icon | Typed ones need a new rule in `view.rs` and a memory of what each side has seen |

**Grouping cannot be left for later.** At 10,000 units a side, 17 px icons would cover 2.9 million
pixels per side if none overlapped; a 1920×1080 screen has 2.1 million. Icons alone would bring back
the solid carpet that the 7 px minimum was reduced to avoid. Three ways to group:

- **A. Cells fixed to the ground (suggested first try).** Count units per side and kind in square
  cells whose size doubles with zoom. Draw one icon per cell at its units' average position, with its
  size or a number showing the count. Panning cannot change the groups, and the cost is one pass over
  the units. Cells may cut an army in two, and units crossing an edge need smoothing.
- **B. Nearest-neighbour clusters**, as Supercluster does. Better shapes, but costlier each frame, and
  they need extra work to stay stable.
- **C. Armies the game knows about**, such as units under one order. The most meaningful, but only for
  one's own side: enemy orders must never be revealed.

Whichever is chosen, count only units the player can see, or a group would leak hidden ones.

**Limits to respect.** Selection stays in the client. An icon atlas must be block-compressed; shapes
computed in the shader would avoid one. Recoil's and Zero-K's code is GPL, so ideas can be reused but
not code. Beyond All Reason's icons have their own licence list.

**Suggested next step:** labelled A/B captures of the 10,000-a-side battle at three zooms: icons
alone, icons with A, and the present look.

## Sources

Code, each at the commit read on 2026-12-21:

- [Recoil engine](https://github.com/beyond-all-reason/RecoilEngine) `1a07bd5`:
  `rts/Rendering/Units/UnitDrawer.cpp`, `UnitDrawerData.cpp`, `UnitDrawerData.h`,
  `rts/Rendering/IconHandler.cpp`
- [Beyond All Reason](https://github.com/beyond-all-reason/Beyond-All-Reason) `34b5956`:
  `gamedata/icontypes.lua`, `luaintro/springconfig.lua`, `luaui/Include/options/upkeep.lua`,
  `luaui/Include/options/rows/ui.lua`
- [Zero-K](https://github.com/ZeroK-RTS/Zero-K) `00bf1db`: `LuaUI/Widgets/gui_radar_icons_gl4.lua`,
  `gui_icontransition.lua`, `gui_iconheight.lua`
- [Forged Alliance Forever](https://github.com/FAForever/fa) `41f2df8`:
  `engine/Core/Blueprints/MeshBlueprint.lua`, `lua/options/options.lua`, 15 blueprints under `units/`,
  `docs/_posts/2015-06-12-3641.md`, `docs/_posts/2026-05-15-3836.md`
- [Supercluster](https://github.com/mapbox/supercluster) `main`: `index.js`, `README.md`

Pages read:

- [Beyond All Reason: strategic icons](https://beyondallreason.info/guide/strategic-icons)
- [Gameranx on Ashes: Escalation](https://gameranx.com/features/id/77514/article/ashes-of-the-singularity-escalation-moves-closer-to-supreme-commander/) (2016)
- [Homeworld 3: War Games feedback](https://homeworlduniverse.com/war-games-feedback)
- [Sins 2: "Zoom out ship icons"](https://steamcommunity.com/app/1575940/discussions/1/7026264603291328807) (first 15 of 34 comments)
- [Planetary Annihilation wiki: Strategic Icon Internals](https://wiki.palobby.com/wiki/Strategic_Icon_Internals)
- [Unreal: Overview of Mass Gameplay](https://dev.epicgames.com/documentation/en-us/unreal-engine/overview-of-mass-gameplay-in-unreal-engine) (search excerpt only)

Refused automated reading (HTTP 403), worth opening by hand:

- [Sins: distance and model size for the 2D overlay](https://forums.sinsofasolarempire2.com/530732/distancemodel-size-for-appearance-of-2d-overlay-for-units), the closest title to our question
- [Ashes: representing units at strategic zoom](https://forums.ashesofthesingularity.com/474731)
- [Ashes: Extreme Zoom-OUT](https://forums.sinsofasolarempire2.com/470288)
- [Sins: Visual Clarity when zooming out](https://forums.sinsofasolarempire2.com/472689)
- [Planetary Annihilation: strategic icons readability](https://forums.planetaryannihilation.com/threads/strategic-icons-readibilty.48682/)
- [Homeworld Remastered: Tactical Overlay Upgrade mod](https://catalogue.smods.ru/archives/44418)
- [Planetary Annihilation: strategic icons reference](https://forums.planetaryannihilation.com/posts/798436)
- [Mapbox: how Supercluster works](https://blog.mapbox.com/clustering-millions-of-points-on-a-map-with-supercluster-272046ec5c97)

Searched with nothing usable on icon rules: WARNO, Steel Division 2, Broken Arrow, Total War, Hearts
of Iron 4, Company of Heroes 3.
