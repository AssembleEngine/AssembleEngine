//! The input router: SDL's ordered input goes to the game UI first, and
//! what the UI does not take becomes the world's clicks, drags, wheel and
//! keys. A button belongs to whoever took its press until it is released, so
//! a drag that starts on the world stays the world's over a panel, and a
//! press on a panel never turns into a world click. The game's UI module
//! sees the same unclaimed input, in order, through [`Panels::unclaimed`].

use ae_render::window::{Click, Input, WindowEvents, mods, ui_keys};

/// A press whose pointer never gets this far from where it went down
/// (window units, summed over both axes) is a click, not a drag.
const CLICK_SLOP: f32 = 6.0;

/// Take the presses of F11 and Alt+Enter out of `inputs`: they are the
/// window's, whatever has the keyboard. Returns whether they ask for the
/// other of fullscreen and a window (a key held down asks once).
pub fn take_fullscreen(inputs: &mut Vec<Input>) -> bool {
    let mut other = false;
    inputs.retain(|input| match *input {
        Input::Key {
            key,
            down: true,
            repeat,
            mods,
            ..
        } if key == ui_keys::F11 || key == ui_keys::RETURN && mods & mods::ALT != 0 => {
            other ^= !repeat;
            false
        }
        _ => true,
    });
    other
}

/// The UI side of routing. Positions are window fractions.
pub trait Panels {
    /// Move the pointer, or take it off the window with `None`.
    fn pointer(&mut self, at: Option<(f32, f32)>, mods: u8);
    /// Returns true when the UI took the press. Every release is sent.
    fn button(&mut self, button: u8, down: bool, mods: u8) -> bool;
    /// Returns true when the UI took the wheel steps.
    fn wheel(&mut self, dx: f32, dy: f32, mods: u8) -> bool;
    fn key(&mut self, key: u8, down: bool, mods: u8);
    fn text(&mut self, text: &str);
    /// A UI text field has focus and takes the keyboard.
    fn typing(&self) -> bool;
    fn blur(&mut self);
    /// Input no panel took, in order, for the game's UI module.
    fn unclaimed(&mut self, input: Unclaimed);
    /// What the module claimed from the world.
    fn claims(&self) -> Claims {
        Claims::default()
    }
}

/// What the game's UI module took from the world: presses of these buttons
/// (bit per SDL button number) and wheel steps no panel takes go to it
/// only. A new `generation` (a module restart) ends the module's presses
/// without their release.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Claims {
    pub buttons: u8,
    pub wheel: bool,
    pub generation: u64,
}

/// Input the panels did not take. Positions are window fractions.
#[derive(Clone, Debug, PartialEq)]
pub enum Unclaimed {
    /// Every pointer move, over a panel or not.
    Pointer {
        x: f32,
        y: f32,
        mods: u8,
    },
    PointerLeft,
    /// A press no panel took, and its release wherever it happens. `click`
    /// on a release: the pointer stayed within [`CLICK_SLOP`].
    Button {
        button: u8,
        down: bool,
        x: f32,
        y: f32,
        mods: u8,
        click: bool,
    },
    Wheel {
        x: f32,
        y: f32,
        dx: f32,
        dy: f32,
        mods: u8,
    },
    /// A key while no text field has focus; a release only after its press.
    Key {
        key: u8,
        down: bool,
        repeat: bool,
        mods: u8,
    },
    FocusLost,
}

/// No game UI: everything goes to the world.
impl Panels for () {
    fn pointer(&mut self, _: Option<(f32, f32)>, _: u8) {}
    fn button(&mut self, _: u8, _: bool, _: u8) -> bool {
        false
    }
    fn wheel(&mut self, _: f32, _: f32, _: u8) -> bool {
        false
    }
    fn key(&mut self, _: u8, _: bool, _: u8) {}
    fn text(&mut self, _: &str) {}
    fn typing(&self) -> bool {
        false
    }
    fn blur(&mut self) {}
    fn unclaimed(&mut self, _: Unclaimed) {}
}

#[derive(Clone, Copy, Default)]
struct Press {
    offset: (f32, f32),
    farthest: f32,
}

#[derive(Default)]
pub struct Router {
    /// Each world-owned button's press: the pointer's offset from where it
    /// went down, and the farthest it has been.
    world: [Option<Press>; 8],
    /// Buttons whose press the UI took (bit per SDL button number).
    ui: u8,
    /// Unclaimed presses the module claimed: tracked in `world`, but not
    /// the world's.
    module: u8,
    /// The module generation `module` belongs to.
    generation: u64,
    /// Keys whose press went to the module, so their release does too.
    keys: [u64; 4],
    /// Escape is the module's (it has a menu to open or to leave) and does
    /// not quit.
    pub keeps_escape: bool,
}

impl Router {
    /// Route `events.inputs` and fill the world fields of `events`.
    pub fn route(&mut self, events: &mut WindowEvents, ui: &mut dyn Panels) {
        events.wheel = 0.0;
        events.drag = (0.0, 0.0);
        events.pressed = 0;
        events.clicks = [None; 4];
        let claims = ui.claims();
        if claims.generation != self.generation {
            for button in 0..8 {
                if self.module & (1 << button) != 0 {
                    self.world[button] = None;
                }
            }
            self.module = 0;
            self.generation = claims.generation;
        }
        for input in &events.inputs {
            match *input {
                Input::Motion { x, y, dx, dy, mods } => {
                    ui.pointer(Some((x, y)), mods);
                    ui.unclaimed(Unclaimed::Pointer { x, y, mods });
                    if self.held(Click::RIGHT) || self.held(Click::MIDDLE) {
                        events.drag.0 += dx;
                        events.drag.1 += dy;
                    }
                    for press in self.world.iter_mut().flatten() {
                        press.offset.0 += dx;
                        press.offset.1 += dy;
                        press.farthest = press.farthest.max(press.offset.0.abs() + press.offset.1.abs());
                    }
                }
                Input::Button {
                    button,
                    down: true,
                    x,
                    y,
                    mods,
                } => {
                    ui.pointer(Some((x, y)), mods);
                    let Some(slot) = self.world.get_mut(button as usize) else {
                        continue;
                    };
                    if ui.button(button, true, mods) {
                        self.ui |= 1 << button;
                    } else {
                        // A press on the world takes focus from a text field.
                        ui.blur();
                        *slot = Some(Press::default());
                        if claims.buttons & (1 << button) != 0 {
                            self.module |= 1 << button;
                        }
                        ui.unclaimed(Unclaimed::Button {
                            button,
                            down: true,
                            x,
                            y,
                            mods,
                            click: false,
                        });
                    }
                }
                Input::Button {
                    button,
                    down: false,
                    x,
                    y,
                    mods,
                } => {
                    ui.pointer(Some((x, y)), mods);
                    ui.button(button, false, mods);
                    self.ui &= !(1u8.checked_shl(button.into()).unwrap_or(0));
                    let Some(press) = self.world.get_mut(button as usize).and_then(Option::take) else {
                        continue;
                    };
                    let module = self.module & (1 << button) != 0;
                    self.module &= !(1 << button);
                    ui.unclaimed(Unclaimed::Button {
                        button,
                        down: false,
                        x,
                        y,
                        mods,
                        click: press.farthest < CLICK_SLOP,
                    });
                    if !module
                        && press.farthest < CLICK_SLOP
                        && let Some(slot) = events.clicks.iter_mut().find(|c| c.is_none())
                    {
                        *slot = Some(Click {
                            button,
                            x,
                            y,
                            shift: mods & mods::SHIFT != 0,
                            ctrl: mods & mods::CTRL != 0,
                        });
                    }
                }
                Input::Wheel { x, y, dx, dy, mods } => {
                    ui.pointer(Some((x, y)), mods);
                    if !ui.wheel(dx, dy, mods) {
                        if !claims.wheel {
                            events.wheel += dy;
                        }
                        ui.unclaimed(Unclaimed::Wheel { x, y, dx, dy, mods });
                    }
                }
                Input::Key {
                    key,
                    toggle,
                    down,
                    repeat,
                    mods,
                } => {
                    let (word, bit) = (key as usize / 64, 1u64 << (key % 64));
                    let pressed = self.keys[word] & bit != 0;
                    if down {
                        self.keys[word] |= bit;
                    } else {
                        self.keys[word] &= !bit;
                    }
                    if ui.typing() {
                        if down {
                            self.keys[word] &= !bit;
                        } else if pressed {
                            ui.unclaimed(Unclaimed::Key {
                                key,
                                down,
                                repeat,
                                mods,
                            });
                        }
                        // Escape leaves the field instead of quitting.
                        if key == ui_keys::ESCAPE {
                            if down {
                                ui.blur();
                            }
                        } else {
                            ui.key(key, down, mods);
                        }
                        continue;
                    }
                    ui.key(key, down, mods);
                    if down || pressed {
                        ui.unclaimed(Unclaimed::Key {
                            key,
                            down,
                            repeat,
                            mods,
                        });
                    }
                    if down && !repeat {
                        events.quit |= key == ui_keys::ESCAPE && !self.keeps_escape;
                        events.pressed |= toggle;
                    }
                }
                Input::Text(ref text) => {
                    if ui.typing() {
                        ui.text(text);
                    }
                }
                Input::Left => {
                    ui.pointer(None, 0);
                    ui.unclaimed(Unclaimed::PointerLeft);
                }
                Input::FocusLost => {
                    // The releases may never arrive: let go of everything.
                    for button in 0..8u8 {
                        if self.ui & (1 << button) != 0 || self.world[button as usize].is_some() {
                            ui.button(button, false, 0);
                        }
                    }
                    self.ui = 0;
                    self.module = 0;
                    self.world = [None; 8];
                    self.keys = [0; 4];
                    ui.pointer(None, 0);
                    ui.unclaimed(Unclaimed::FocusLost);
                }
            }
        }
        events.typing = ui.typing();
    }

    /// The world holds this button.
    fn held(&self, button: u8) -> bool {
        self.world[button as usize].is_some() && self.module & (1 << button) == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ae_render::window::keys;

    /// A panel over the top-left quarter with a text field in its corner.
    #[derive(Default)]
    struct Fake {
        at: Option<(f32, f32)>,
        focused: bool,
        calls: Vec<String>,
        unclaimed: Vec<Unclaimed>,
        claims: Claims,
    }

    impl Fake {
        fn over_panel(&self) -> bool {
            self.at.is_some_and(|(x, y)| x < 0.5 && y < 0.5)
        }
    }

    impl Panels for Fake {
        fn pointer(&mut self, at: Option<(f32, f32)>, _: u8) {
            self.at = at;
        }
        fn button(&mut self, button: u8, down: bool, _: u8) -> bool {
            self.calls.push(format!("button {button} {down}"));
            if down && self.at.is_some_and(|(x, y)| x < 0.1 && y < 0.1) {
                self.focused = true;
            }
            down && self.over_panel()
        }
        fn wheel(&mut self, _: f32, dy: f32, _: u8) -> bool {
            self.calls.push(format!("wheel {dy}"));
            self.over_panel()
        }
        fn key(&mut self, key: u8, down: bool, _: u8) {
            self.calls.push(format!("key {key} {down}"));
        }
        fn text(&mut self, text: &str) {
            self.calls.push(format!("text {text}"));
        }
        fn typing(&self) -> bool {
            self.focused
        }
        fn blur(&mut self) {
            self.focused = false;
        }
        fn unclaimed(&mut self, input: Unclaimed) {
            self.unclaimed.push(input);
        }
        fn claims(&self) -> Claims {
            self.claims
        }
    }

    fn button(button: u8, down: bool, (x, y): (f32, f32)) -> Input {
        Input::Button {
            button,
            down,
            x,
            y,
            mods: 0,
        }
    }

    fn motion((x, y): (f32, f32), dx: f32) -> Input {
        Input::Motion {
            x,
            y,
            dx,
            dy: 0.0,
            mods: 0,
        }
    }

    fn key(key: u8, toggle: u32, down: bool) -> Input {
        Input::Key {
            key,
            toggle,
            down,
            repeat: false,
            mods: 0,
        }
    }

    fn route(router: &mut Router, ui: &mut Fake, inputs: Vec<Input>) -> WindowEvents {
        let mut events = WindowEvents {
            inputs,
            ..WindowEvents::default()
        };
        router.route(&mut events, ui);
        events
    }

    #[test]
    fn f11_and_alt_enter_are_the_window_s() {
        let press = |key, down, repeat, mods| Input::Key {
            key,
            toggle: 0,
            down,
            repeat,
            mods,
        };
        let f11 = press(ui_keys::F11, true, false, 0);
        let alt_enter = press(ui_keys::RETURN, true, false, mods::ALT | mods::NUM_LOCK);
        let held = press(ui_keys::F11, true, true, 0);
        let enter = press(ui_keys::RETURN, true, false, 0);
        for (inputs, other, left) in [
            (vec![f11.clone()], true, vec![]),
            (vec![alt_enter.clone(), enter.clone()], true, vec![enter.clone()]),
            (vec![held], false, vec![]),
            (vec![f11, alt_enter], false, vec![]),
            (vec![enter.clone()], false, vec![enter]),
        ] {
            let mut rest = inputs.clone();
            assert_eq!((take_fullscreen(&mut rest), rest), (other, left), "{inputs:?}");
        }
    }

    const PANEL: (f32, f32) = (0.3, 0.3);
    const WORLD: (f32, f32) = (0.8, 0.8);

    #[test]
    fn the_module_gets_what_the_panels_leave_in_order() {
        let (mut router, mut ui) = (Router::default(), Fake::default());
        let wheel = |(x, y): (f32, f32)| Input::Wheel {
            x,
            y,
            dx: 0.0,
            dy: 1.0,
            mods: 0,
        };
        let field = (0.05, 0.05);
        route(
            &mut router,
            &mut ui,
            vec![
                // Taken by a panel: no button, no wheel.
                button(Click::LEFT, true, PANEL),
                motion(WORLD, 30.0),
                button(Click::LEFT, false, WORLD),
                wheel(PANEL),
                // The world's press is the module's until its release, which
                // lands on a panel.
                button(Click::RIGHT, true, WORLD),
                motion(PANEL, 40.0),
                button(Click::RIGHT, false, PANEL),
                wheel(WORLD),
                key(31, keys::T, true),
                // A field takes focus while T is held: its release still
                // reaches the module, a key pressed in the field does not.
                button(Click::LEFT, true, field),
                button(Click::LEFT, false, field),
                key(32, 0, true),
                key(31, keys::T, false),
                key(32, 0, false),
                Input::Left,
                Input::FocusLost,
            ],
        );
        let pointer = |(x, y): (f32, f32)| Unclaimed::Pointer { x, y, mods: 0 };
        let press = |down, (x, y): (f32, f32), click| Unclaimed::Button {
            button: Click::RIGHT,
            down,
            x,
            y,
            mods: 0,
            click,
        };
        let key = |key, down| Unclaimed::Key {
            key,
            down,
            repeat: false,
            mods: 0,
        };
        assert_eq!(
            ui.unclaimed,
            [
                pointer(WORLD),
                press(true, WORLD, false),
                pointer(PANEL),
                press(false, PANEL, false),
                Unclaimed::Wheel {
                    x: WORLD.0,
                    y: WORLD.1,
                    dx: 0.0,
                    dy: 1.0,
                    mods: 0
                },
                key(31, true),
                key(31, false),
                Unclaimed::PointerLeft,
                Unclaimed::FocusLost,
            ]
        );
    }

    #[test]
    fn a_claimed_press_is_the_modules_until_its_release() {
        let (mut router, mut ui) = (Router::default(), Fake::default());
        let wheel = Input::Wheel {
            x: WORLD.0,
            y: WORLD.1,
            dx: 0.0,
            dy: 1.0,
            mods: 0,
        };
        ui.claims = Claims {
            buttons: 1 << Click::LEFT | 1 << Click::RIGHT,
            wheel: true,
            generation: 0,
        };
        // A claimed left click and right drag: no world click, drag or
        // zoom, and the module gets both halves of each with `click`.
        let events = route(
            &mut router,
            &mut ui,
            vec![
                button(Click::LEFT, true, WORLD),
                button(Click::LEFT, false, WORLD),
                button(Click::RIGHT, true, WORLD),
                motion(WORLD, 30.0),
                button(Click::RIGHT, false, WORLD),
                wheel.clone(),
            ],
        );
        assert_eq!((events.clicks[0], events.drag, events.wheel), (None, (0.0, 0.0), 0.0));
        let halves: Vec<_> = ui
            .unclaimed
            .iter()
            .filter_map(|input| match *input {
                Unclaimed::Button {
                    button, down, click, ..
                } => Some((button, down, click)),
                _ => None,
            })
            .collect();
        assert_eq!(
            halves,
            [
                (Click::LEFT, true, false),
                (Click::LEFT, false, true),
                (Click::RIGHT, true, false),
                (Click::RIGHT, false, false),
            ]
        );
        assert!(
            ui.unclaimed
                .iter()
                .any(|input| matches!(input, Unclaimed::Wheel { .. }))
        );
        // A press panels take is never claimed.
        let events = route(
            &mut router,
            &mut ui,
            vec![button(Click::LEFT, true, PANEL), button(Click::LEFT, false, PANEL)],
        );
        assert!(events.clicks[0].is_none() && !ui.calls.is_empty());

        // A claim dropped mid-press: the press stays the module's.
        route(&mut router, &mut ui, vec![button(Click::RIGHT, true, WORLD)]);
        ui.claims = Claims::default();
        let events = route(
            &mut router,
            &mut ui,
            vec![motion(WORLD, 30.0), button(Click::RIGHT, false, WORLD)],
        );
        assert_eq!((events.clicks[0], events.drag), (None, (0.0, 0.0)));
        // Unclaimed now: the world's again.
        let events = route(
            &mut router,
            &mut ui,
            vec![
                button(Click::RIGHT, true, WORLD),
                motion(WORLD, 30.0),
                button(Click::RIGHT, false, WORLD),
                wheel,
            ],
        );
        assert_eq!((events.drag.0, events.wheel), (30.0, 1.0));

        // A restart ends a claimed press: its release reaches no one.
        ui.claims.buttons = 1 << Click::LEFT;
        route(&mut router, &mut ui, vec![button(Click::LEFT, true, WORLD)]);
        ui.claims.generation = 1;
        ui.unclaimed.clear();
        let events = route(&mut router, &mut ui, vec![button(Click::LEFT, false, WORLD)]);
        assert!(events.clicks[0].is_none() && ui.unclaimed.is_empty());
        // Focus loss ends one too, and the next press starts afresh.
        route(
            &mut router,
            &mut ui,
            vec![button(Click::LEFT, true, WORLD), Input::FocusLost],
        );
        ui.claims.buttons = 0;
        let events = route(
            &mut router,
            &mut ui,
            vec![button(Click::LEFT, true, WORLD), button(Click::LEFT, false, WORLD)],
        );
        assert_eq!(events.clicks[0].map(|click| click.button), Some(Click::LEFT));
    }

    #[test]
    fn a_button_belongs_to_whoever_took_its_press() {
        let (mut router, mut ui) = (Router::default(), Fake::default());
        // Pressed on a panel, dragged and released over the world: the
        // world sees neither the drag nor a click.
        let events = route(
            &mut router,
            &mut ui,
            vec![
                button(Click::RIGHT, true, PANEL),
                motion(WORLD, 40.0),
                button(Click::RIGHT, false, WORLD),
                button(Click::LEFT, true, PANEL),
                button(Click::LEFT, false, PANEL),
            ],
        );
        assert_eq!(events.drag, (0.0, 0.0));
        assert_eq!(events.clicks, [None; 4]);
        assert_eq!(
            ui.calls,
            ["button 3 true", "button 3 false", "button 1 true", "button 1 false"]
        );

        // Pressed on the world, the drag stays the world's over a panel, and
        // the release still reaches the UI so RmlUi lets go.
        ui.calls.clear();
        let events = route(
            &mut router,
            &mut ui,
            vec![
                button(Click::RIGHT, true, WORLD),
                motion(PANEL, 25.0),
                motion(WORLD, 5.0),
                button(Click::RIGHT, false, WORLD),
                button(Click::LEFT, true, WORLD),
                motion((0.801, 0.8), 1.0),
                button(Click::LEFT, false, (0.801, 0.8)),
            ],
        );
        assert_eq!(events.drag, (30.0, 0.0));
        assert_eq!(
            ui.calls,
            ["button 3 true", "button 3 false", "button 1 true", "button 1 false"]
        );
        // The right press went too far for a click, though it was released
        // where it started; the left one is a click.
        let clicks: Vec<_> = events.clicks.iter().flatten().collect();
        assert_eq!(clicks.len(), 1);
        assert_eq!((clicks[0].button, clicks[0].x), (Click::LEFT, 0.801));
    }

    #[test]
    fn a_shaky_press_is_still_a_click() {
        let (mut router, mut ui) = (Router::default(), Fake::default());
        let mut inputs = vec![button(Click::LEFT, true, WORLD)];
        for step in [2.0, -2.0, 2.0, -2.0, 2.0, -2.0] {
            inputs.push(motion(WORLD, step));
        }
        inputs.push(button(Click::LEFT, false, WORLD));
        let events = route(&mut router, &mut ui, inputs);
        assert!(events.clicks[0].is_some());
    }

    #[test]
    fn a_press_is_judged_at_its_own_position_after_earlier_motion() {
        let (mut router, mut ui) = (Router::default(), Fake::default());
        // The last motion left the pointer over the world, but the press is
        // on the panel: the UI takes it.
        let events = route(
            &mut router,
            &mut ui,
            vec![
                motion(WORLD, 0.0),
                button(Click::LEFT, true, PANEL),
                button(Click::LEFT, false, PANEL),
                motion(WORLD, 0.0),
            ],
        );
        assert_eq!(events.clicks, [None; 4]);
        assert_eq!(ui.at, Some(WORLD));
    }

    #[test]
    fn a_wheel_turn_over_a_panel_never_reaches_the_world() {
        let (mut router, mut ui) = (Router::default(), Fake::default());
        let wheel = |(x, y): (f32, f32), dy| Input::Wheel {
            x,
            y,
            dx: 0.0,
            dy,
            mods: 0,
        };
        let events = route(&mut router, &mut ui, vec![wheel(PANEL, 3.0), wheel(WORLD, -1.0)]);
        assert_eq!(events.wheel, -1.0);
        assert_eq!(ui.calls, ["wheel 3", "wheel -1"]);
    }

    #[test]
    fn a_focused_text_field_takes_the_keyboard_until_escape_or_a_world_press() {
        let (mut router, mut ui) = (Router::default(), Fake::default());
        // Without focus, keys toggle and Escape quits; text is ignored.
        let events = route(
            &mut router,
            &mut ui,
            vec![key(31, keys::T, true), Input::Text("t".into())],
        );
        assert_eq!(events.pressed, keys::T);
        assert!(!events.typing);
        assert_eq!(ui.calls, ["key 31 true"]);

        // A press on the field focuses it: keys and text go to the UI only.
        ui.calls.clear();
        let field = (0.05, 0.05);
        let events = route(
            &mut router,
            &mut ui,
            vec![
                button(Click::LEFT, true, field),
                button(Click::LEFT, false, field),
                key(31, keys::T, true),
                Input::Text("t".into()),
                key(31, keys::T, false),
            ],
        );
        assert_eq!(events.pressed, 0);
        assert!(events.typing);
        assert_eq!(
            ui.calls,
            [
                "button 1 true",
                "button 1 false",
                "key 31 true",
                "text t",
                "key 31 false"
            ]
        );

        // Escape leaves the field and does not quit.
        let events = route(&mut router, &mut ui, vec![key(ui_keys::ESCAPE, 0, true)]);
        assert!(!events.quit && !events.typing);
        let events = route(&mut router, &mut ui, vec![key(ui_keys::ESCAPE, 0, true)]);
        assert!(events.quit);

        // A press on the world takes focus from the field.
        ui.focused = true;
        let events = route(&mut router, &mut ui, vec![button(Click::LEFT, true, WORLD)]);
        assert!(!events.typing);
    }

    #[test]
    fn losing_focus_releases_held_buttons() {
        let (mut router, mut ui) = (Router::default(), Fake::default());
        route(
            &mut router,
            &mut ui,
            vec![
                button(Click::LEFT, true, PANEL),
                button(Click::RIGHT, true, WORLD),
                Input::FocusLost,
            ],
        );
        assert_eq!(
            ui.calls,
            ["button 1 true", "button 3 true", "button 1 false", "button 3 false"]
        );
        assert_eq!(ui.at, None);
        // The world's press is forgotten: no drag and no click afterwards.
        let events = route(
            &mut router,
            &mut ui,
            vec![motion(WORLD, 10.0), button(Click::RIGHT, false, WORLD)],
        );
        assert_eq!(events.drag, (0.0, 0.0));
        assert_eq!(events.clicks, [None; 4]);
    }
}
