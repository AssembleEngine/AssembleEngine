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
cargo run --release -p ae-client -- --game skirmish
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
half is [`client/skirmish/src/ui.rs`](../client/skirmish/src/ui.rs). The client builds the module
when it launches the game from source. Capture the HUD offscreen with the same command.

```sh
cargo run --release -p ae-client -- \
  --ticks 120 --capture-frames 4 --capture /tmp/skirmish-ui.ppm
```

While the client is open, edit a document, style sheet, image or font under `ui/`. The windowed
client notices the change within half a second and reloads the open documents in place: each keeps
its stacking and its shown or hidden state, and the data models keep their values. An edit of the
module's sources rebuilds it and swaps the new instance in: the UI starts again from its
declaration, which resets the models. A module that fails to compile or load keeps the running
one; one whose UI declaration RmlUi refuses runs its scene with the UI stopped.

For a distributable game, pack the documents with the built module:
`ae-tool pack games/skirmish/content OUT --module skirmish --client-module skirmish` adds it as
`client/module.wasm` and declares `client_module`.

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

## Text

Text uses installed fonts. On Linux, the default font discovery build uses Fontconfig.
Application code can register bundled fonts through `ae_text::TextSystem::fonts`, retain a Parley
layout for measurement or rewrapping, and append it to a glyph atlas for drawing. The optional
`ae_text/complex-scripts` feature enables dictionary-based line breaking. The Vulkan renderer
uploads an immutable atlas and accepts either a screen transform or a world-plane projection
(`parley_text_renders_in_screen_and_world_space` in `ae_render`'s GPU tests draws both, in MSDF).
