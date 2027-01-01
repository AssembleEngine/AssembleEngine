# Writing a game's UI

The HUD is RmlUi documents in the game's content and Rust in its client module.

A game defines its HUD in RML documents and RCSS styles under its package's `ui/` directory,
and its logic in the UI half of its client module, the one WASM that also renders its scene,
declared with `"client_module": "client/module.wasm"` in its `manifest.json`. RmlUi reads
documents, style sheets and templates through the package and refuses any path outside `ui/`. The
UI half, built with [`ae-ui-sdk`](../sdk/ae-ui-sdk/src/lib.rs), exports `init()` and
`update(view, events)`:

- `init()` declares data models: typed fields (bool, int, float, string, structs and lists)
  and the names of event callbacks. Documents bind them with RmlUi data bindings such as
  `{{clock}}`, `data-if`, `data-for` and `data-class-*`.
- `update(view, events)` receives `Started`, `Observer { ally }` when the observer changes (the
  rows' ids are new; the module is not restarted), `Players { players }` in a network game (each
  player's and spectator's connection, ping, load and lag), `View { tick }` for each published observer view,
  `Ui { name, args }` when markup calls a callback (`data-event-click="page(1)"`), `Changed`
  when a two-way binding (`data-value`, `data-checked`) writes a field, and `Failed` for a
  refused command. It returns `Open`, `Close`, `Show`, `Hide` and `Set` commands, applied in
  order. A `Set` that does not match the declared type is refused. `Claim` takes mouse buttons
  (and the wheel) from the world, and `Select` sets the player's selection by view row id.

The module reads only the selected observer's filtered view. The client step runs it on the render
thread at the top of each frame, before the scene half's `frame`: the main thread only pumps SDL
and sends the input there over a channel. A click, drag or wheel turn that starts on an element with `pointer-events: auto`, a panel
background included, never reaches the world. A focused text field takes the keyboard until
Escape or a click on the map. RmlUi's default is `auto`, so a document's `body`
sets `pointer-events: none` unless it means to cover the whole screen. The `ui/` namespace is excluded from the synced
content hash.

Try the Skirmish HUD from the repository root.

```sh
cargo run --release --bin ae-client -- --game skirmish
```

The left panel shows match time and friendly and visible contact counts. In **Intelligence**,
**Sensors** charts the confirmed and radar-only shares of the observer's tracked contacts.
**Roster** lists them eight to a page with **Previous** and **Next**, and **Filter** cycles
between all, friendly, and opposition contacts. **Close** and **Hide intelligence** hide the
panel; **Show intelligence** shows it again. `I` does the same as the button. The left button
belongs to the module: a click selects the own unit whose volume (a box around its model, tilted
with it) the click's ray meets first, else the nearest within 24 px; a drag selects own units
whose volume's centre is in the box it draws, and Shift adds to the selection; the panel counts the selected units. The right button
is the module's too: a click orders the selection onto the enemy under the cursor, to guard the own
unit there, or to the ground point (Ctrl: a fight), and a drag draws a line the selection stands
along. A, F, M, P and G arm attack, fight, move, patrol and guard for the left button (a drag with
attack armed takes the enemies in its circle), S stops, H holds position; Shift queues, Space puts
the order first. The command card at the bottom does the same and sets the fire state. The
selection's queues are drawn over the scene (every own unit's while Shift is held), with the places
a drawn line will give and a ring where an order was given. The middle drag turns the camera. Launch with `--observer 1` to see the other team's view.

Skirmish's documents are [`games/skirmish/content/ui/`](../games/skirmish/content/ui/) and its UI
half is [`client/skirmish/src/ui.rs`](../client/skirmish/src/ui.rs). `cargo run` builds the
module along with the client. Capture the HUD offscreen with the same command.

```sh
cargo run --release --bin ae-client -- \
  --ticks 120 --capture-frames 4 --capture /tmp/skirmish-ui.ppm
```

While the client is open, edit a document, style sheet, image or font under `ui/`. The windowed
client notices the change within half a second and reloads the open documents in place: each keeps
its stacking and its shown or hidden state, and the data models keep their values. With
`cargo game --watch` running, an edit of the module's sources builds it again and the client swaps the
new instance in: the UI starts again from its
declaration, which resets the models. A module that fails to compile or load keeps the running
one; one whose UI declaration RmlUi refuses runs its scene with the UI stopped.

For a distributable game, pack the documents with the built module:
`ae-tool pack games/skirmish/content OUT --module skirmish --client-module skirmish` adds it as
`client/module.wasm` and declares `client_module`.

## The menu

A game may have a menu: a second WASM module that is a UI and no scene, over the same documents under
`ui/`. It is `client/<game>_menu` in the source tree, `"menu_module": "client/menu.wasm"` in a
package's `manifest.json` (`ae-tool pack --menu-module NAME`), or what `--menu-module` names. It is
built with `ae-ui-sdk` and its `heap` feature, exports `init()` and `update()` like the HUD, and is
swapped in when its file changes (`cargo game --watch` builds it at every edit). It has its own memory and its own RmlUi context (data
models, focus, events); the two share the fonts, the glyph atlas and the render pass, the menu
drawn over the HUD. A menu that traps stops until its module is built again: in a match the client closes it
and gives the input back to the HUD, and at the start the screen stays empty. The client binds nothing
to Escape itself: while a match or its menu loads, after a trap, and in a game without a menu the key
does nothing, and the window's close button (or the desktop's shortcut for it) ends the client.

**The start menu.** `ae-client --menu` opens the module as `start` over an empty screen, before any
map or content is loaded. `Start` begins a match with the settings as they are, and the menu stays on the
screen while the match loads. `Leave` in a match comes back to it. A match that cannot start comes back
too, with `Failed { action: Start, target: why }`.

What is behind the start menu is the game's: the client clears the screen and draws the menu module's
document, nothing else. Skirmish's ([`art.rs`](../client/skirmish_menu/src/art.rs)) is a field of the
engine's logo's pieces with the logo in the lower left. The module lays it out as boxes on whole pixels
for the window it is told of, so edges are sharp at any size, and only the logo's name is an image
(`ui/images/assemble-engine.png`, 464x92). The open panel takes the place of whole pieces, 3 columns for
the first page and 7 for the others, and the field is centred on it; a larger window shows more of the
field. The logo is left out where the panel leaves it no room. Another game's menu has its own document,
and with it another background.

**The maps.** `Maps { maps }` lists what a match can be played on: each map's name, a line about it, its
size, its number of starts, its picture and whether it is the one the settings name. They are the game's
own maps and the map packages it was given or that lie beside it. `Configure` the setting `map` with a
name, then `Start`. A map's picture is `ui/preview.png` in its package (square; it is no part of the
content's hash), and a document shows it by the path the event gives, `maps/<name>.png`. Skirmish's
**New game** page offers the maps, four kinds of game (play, watch, and two battles that begin with the
armies close), the side and the units a side; all of them are settings.

**Saved matches.** `SaveMatch { save }` writes the running match under a name and is answered with
`Saved { save }`; `LoadMatch { save }` begins it again, from the start menu or from another match;
`DeleteSave { save }` removes it. `Saves { saves }` lists them as they change: the name, how long the
match had run, how old the save is, its settings, and in `refused` why this client cannot load it. What
cannot be done is answered with `Failed` and the reason.

- A name has letters, digits, spaces and `-_.,`, at most 60 characters. A save under a name that exists
  replaces it; asking first is the game's.
- A save is the world's image (`NAME.aesnap`) and what the match was made of (`NAME.json`: the
  settings that make the world, the camera, the tick). They lie in `--saves DIR`, else in
  `assemble-engine/saves/<game>/` of the user's data directory.
- A match can be saved while it is paused. The sim's thread takes the image, another compresses
  and writes it.
- A load is a match of its own with the save's settings. The image is checked against them while the
  running match goes on; one that does not fit is refused, and the settings and the match stay.
- **A save loads only into the build that wrote it**: the same engine build, game module, content and
  map ([SNAPSHOT_PROBE.md](SNAPSHOT_PROBE.md)).
- What only the client has is not in it: burn marks on the ground, smoke and shots' effects of the
  moment, the selection.
- A network game is neither saved nor loaded from the menu: its save is `ae-relay --resume`'s.

**Another match from within a match.** `Start` in a match begins the next one with the settings as they
are. They are read before the running match ends: settings no match can begin with (a package that is
gone, say) are answered with `Failed { action: Start, .. }` and the match goes on. A match that fails
later, while its content loads, comes back to the start menu, or ends a client that has none.

**The menu in a match.** The HUD opens it with `Command::OpenMenu { name, pause }`; Skirmish's does on
Escape. The name is the game's own. While the menu is open it alone gets the input (the HUD goes on
under it), and `CloseMenu` closes it.

**What stands still is the game's decision.** `pause` has two parts, `sim` and `scene`, and every
`OpenMenu` says both: the client has no default. `SetPause` changes them while the menu is open.

- `sim`: no tick runs, and every animation clock stands. A pause of the player's own (the Pause key)
  outlasts the menu.
- `scene`: the last picture stays behind the UI and the scene module does not run. A resize or a
  change of the display's levels draws it once more.

One client cannot stop a network game, so its sim goes on whatever is asked; `Menu` and `Paused`
say what does stand still. Skirmish stops both under its menu, lets the scene go on under its settings,
and stops nothing in a network game.

**The settings** are declared once, and a menu needs to know none of them. `Settings` lists them all, the
client's and the game's alike, each with:

| | |
|---|---|
| `name` | What `Configure` calls it: `volume-music`, `icons.size` |
| `label`, `help` | What the player reads: a name and a line |
| `tab`, `section`, `subsection` | Where it stands, each a name to show; the last two may be empty. The list has those of one place together |
| `kind` | A switch; a number with its least and most, step, unit and how it goes along a lever; a choice with each value's label; text; a list |
| `value`, `default` | As text, as on the command line |
| `applies` | At once, or with the next match |
| `idle` | Why it changes nothing as things are, if so: Skirmish's page greys it out and says this in place of `help` |

`Configure { setting, value }` gives one another value, checked as the command line would be, and an empty
value its default. The answer is `Configured` or `Failed` with the reason. The HUD may use it too. Skirmish's settings
page is made from this list alone: its tabs, headings, levers and choices.

- **The client's** are the options of its command line that say how to play. Their table is in
  [`settings.rs`](../bins/ae-client/src/settings.rs); tests hold it against the option parser and see that each
  has a label and a place. At once: the volumes, `vsync`, `hdr`, `paper-white`, `peak`, `native-resolution`,
  `fullscreen` and `sim-speed`. The keys that change one of these change the setting. `fullscreen` is a window without
  borders at the desktop's resolution: the display's mode stays as it is, and Alt+Tab goes to other windows.
  F11 and Alt+Enter switch it; they are the window's keys, which no module hears.
- **The game's** are declared by its client module with `ae_render_sdk::settings!`, and read by the same
  declaration, so a default or a range is written in one place. Skirmish's are in
  [`options.rs`](../client/skirmish/src/options.rs):

  ```rust
  ae_render_sdk::settings! {
      "Interface/Unit icons" {                    // tab/section, or tab/section/subsection
          /// How wide an icon is, on a screen 1080 high
          pub ICON_SIZE = number("icons.size", "Size", 16.0 in 4.0..=64.0 step 1.0, "px");
      }
  }
  // where the scene is declared:
  let size = env.get(&options::ICON_SIZE);
  ```

  There are `switch`, `number`, `whole` and `choice`. The declarations are a section of the module's WASM
  (`ae.settings`), which the client reads without running it: the start menu has them before there is a match, a moment
  after it opens where the module has to be built. `--set icons.size=22` gives one on the command line. A match does not
  begin with a value a setting does not have. They take effect with the next match, but for one declared
  `at_once`: `pub UI_SCALE = choice("ui.scale", ...) at_once;`. When the menu gives that another value, the HUD hears it
  as `Configured { setting, value }`, and again if its module restarts. It passes the value on with
  `ae_render_sdk::settings::choose`. From then on `env.get` says that value, also when the scene is declared again with
  what the match began with (a resize). The scene asks `settings::changed()` once a frame and then reads its settings
  again (`Scene::configure` in `client/skirmish/src/lib.rs`). A setting that decides what is declared (a pass, a
  pipeline, a shader's constant, a buffer's size) cannot be `at_once`. In a match the menu says of each setting whether
  it changes at once or from the next match.

**What the player changes stays for the next run**, whether the menu, a key or the HUD changed it (Skirmish's volume
levers; its Music dropdown sends `Configure`). It is kept in `assemble-engine/<game>/settings.json` of the user's
configuration directory (`$XDG_CONFIG_HOME`, else `~/.config`; `%LOCALAPPDATA%` on Windows), or in `--settings FILE`:
a JSON object with a value by each setting's name, which may be edited by hand
([`kept.rs`](../bins/ae-client/src/kept.rs)).

- Kept are the client's settings of the tabs Sound, Display and Graphics, its number of threads, and all of the game's.
  Not kept are those of one match (map, units, speed, camera, a network game), the packages, the ground's textures, which
  go with the map, and the advanced tab.
- A default is not written, so a build with another default brings it.
- An option on the command line goes before the kept value, for that run alone.
- A setting may be renamed or get another range from one build to the next. A kept value that is none any more is
  named in the terminal and the setting has its default. It stays in the file until the player changes that setting:
  another build may know it. The game's are checked when the client has read what its module declares.
- `hdr10` and `scrgb` come back as `auto`, as they are an error on a screen without them.
- A capture, a benchmark, a probe, and a run nobody sits at (`--seconds`, `--exercise`, `AE_INPUT`) read and write no file
  unless `--settings` names one (the first three take none). `--settings none` is a run without it.

A key the scene reads with `env.setting` and does not declare is a developer's: it is in no menu, and goes
through `--set`, or the **Render settings** line of the advanced tab.

Not built yet: a network game from the menu (Skirmish's **Multiplayer** page says how to join one from the
command line), a choice between games (a menu belongs to one), sounds in the menu, and a menu in the effect editor.

## Limits

The client module is trusted game code. Wasmtime caps its linear memory at 1 GiB and stops a call
that runs 2 seconds (an epoch deadline, which unlike fuel costs the frame path almost nothing), so a
runaway loop stops the module rather than freezing the client. The UI half also gets the input no panel took (pointer, buttons, wheel, keys while
no text field has focus, focus loss and the viewport size), in drawable pixels and in order with
the markup events. A module can claim buttons and the wheel, which the world then never sees, and
reads where each view row stands on the screen to pick units. The selection stays in the client:
the scene half draws it (selected units lightened halfway to white), and a right-click order carries
its ids to the sim, which moves only the observer's own units among them. Not built yet: a
selection outline and other overlays, and font effects, gradients and filters
(see the
[game UI design](PLAN.md#game-ui-design) and the
[game client interaction design](PLAN.md#game-client-interaction-design)).
The host imports supply observer views and bounded client-local message inboxes. The Vulkan pass
composites solid geometry, package images (PNG or JPEG under `ui/`, up to 4096 pixels a side) and
the existing Parley, Fontique and Glyphux MSDF text after scene post-processing and before HDR
encoding. It draws through the global bindless set, and a stencil clip mask clips rounded and
transformed `overflow: hidden` boxes. Fonts in `ui/fonts/` (`.ttf`, `.otf`, `.ttc`) are
registered when the UI starts, so documents can name their families.

To measure the MSDF renderer or check Vulkan readback, pass a regular outline font.

```sh
cargo run --release -p ae_render --example text_renderers -- /path/to/DejaVuSans.ttf --verify
cargo run --release -p ae_render --example text_renderers -- /path/to/DejaVuSans.ttf
```

Add `--mixed SANS_BOLD.ttf SERIF_REGULAR.ttf SERIF_ITALIC.ttf` after the regular sans font
to measure two 4K mixed-style scenes. The renderer shares each MSDF tile across sizes of
a face and variation instance. It draws OpenType outlines. The retired renderer designs and three-way results are
recorded in [Text rendering comparison](text-rendering-comparison.txt).

## Size on the screen

RmlUi's own unit for this is the `dp`: a length in `dp` is that many pixels times one ratio of the
context, which can change at any time; a `px` stays one pixel of the drawable. `vw`, `vh` and media
queries (`min-width`, `resolution`) work too. The engine picks no ratio:

- `Viewport { width, height, desktop }` tells the module the drawable's size and the desktop's scale
  setting (`SDL_GetWindowDisplayScale`), at the start and whenever either changes.
- `Command::Scale { scale }` sets the pixels of a `dp`. A module starts with 1.
- `ae_ui_sdk::scale_for` works a scale out from the two, the screen the layout is made for, the
  smallest one it fits, and the player's own factor.

The desktop's scale is 1 where the desktop enlarges the window's picture itself. That is the case on
Wayland, as the client does not ask for the display's own pixels by default: on a KDE desktop at 125%, `desktop`
is 1.0 for its window, and 1.25 through X11. With `--native-resolution`, or "Use display native resolution" in the
menu, it does: the drawable has the display's pixels (56% more at 125%), the desktop's scale is 1.25, and the UI
keeps its size on the screen. It switches at once: SDL gives a Wayland window a viewport as large as the window,
to which the compositor fits a picture of any size, so only the swapchain's size changes. X11 and Windows
windows have the display's pixels anyway; there, and on a desktop at 100%, the setting is `idle`.

Skirmish ([`scale.rs`](../client/skirmish/src/scale.rs)) writes its style sheets in `dp` for 1920x1080
and fits 1152x640. The UI keeps its share of a larger window, is never smaller than the desktop's
scale asks for, and shrinks when the window is too small. The player's factor is the setting `ui.scale`
(**Interface**, 75% to 200%). The menu's module has the same file, so its panels are as large as the
HUD's. Both take another factor at once.

| Drawable | Desktop | Pixels of a dp |
| --- | --- | --- |
| 1280x720 | 1 | 1 |
| 1920x1080 | 1 | 1 |
| 1920x1080 | 1.25 | 1.25 |
| 3072x1208 | 1 | 1.12 |
| 3840x2160 | 1 or 2 | 2 |
| 640x360 | 1 | 0.56 |

Pointer positions are in pixels, so a module divides them by its scale before it compares them with
its layout, and writes `px` for what follows the pointer (the drag box). RmlUi cuts a font's size to
whole pixels, so at a scale such as 1.12 text grows in steps, slightly behind its box.

## Text

Text uses installed fonts. On Linux, the default font discovery build uses Fontconfig.
Application code can register bundled fonts through `ae_text::TextSystem::fonts`, retain a Parley
layout for measurement or rewrapping, and append it to a glyph atlas for drawing. The optional
`ae_text/complex-scripts` feature enables dictionary-based line breaking. The Vulkan renderer
uploads an immutable atlas and accepts either a screen transform or a world-plane projection
(`parley_text_renders_in_screen_and_world_space` in `ae_render`'s GPU tests draws both, in MSDF).
