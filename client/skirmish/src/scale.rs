//! How large the UI is drawn: the pixels of a `dp`, the unit of its style
//! sheets. It keeps its share of the screen, as the icons and the orders'
//! lines do, but is never smaller than the desktop's scale asks for, nor
//! larger than fits the window (`ae_ui_sdk::scale_for`). `ui.scale`
//! ([`KEY`]) is the player's own factor.
//!
//! The menu's module (`client/skirmish_menu`) has this file too, so that its
//! panels are as large as the HUD's.

use ae_ui_sdk::{Command, Event, scale_for};
use std::cell::RefCell;

/// The setting (`options::UI_SCALE`).
pub const KEY: &str = "ui.scale";
/// The screen the style sheets are laid out for, dp.
const DESIGN: [f32; 2] = [1920.0, 1080.0];
/// The smallest their panels fit (the effect editor's timeline sets the
/// width).
const LEAST: [f32; 2] = [1152.0, 640.0];

struct Scale {
    player: f32,
    /// The player chose it in this match.
    chosen: bool,
    /// The window's size and its desktop's scale, once told.
    window: Option<([u32; 2], f32)>,
    /// What the host draws a dp with.
    pixels: f32,
}

thread_local! {
    static SCALE: RefCell<Scale> = const { RefCell::new(Scale { player: 1.0, chosen: false, window: None, pixels: 1.0 }) };
}

/// The setting's value; the next [`ask`] applies it.
pub fn set(value: &str) {
    let player = value.parse().ok().filter(|v: &f32| *v > 0.0 && v.is_finite());
    SCALE.with_borrow_mut(|s| s.player = player.unwrap_or(1.0));
}

/// The value the scene is declared with, which is the match's first: one
/// chosen since goes before it.
pub fn declared(value: &str) {
    if !SCALE.with_borrow(|s| s.chosen) {
        set(value);
    }
}

/// What the host says of the window and the setting.
pub fn hear(events: &[Event]) {
    for event in events {
        if let Event::Configured { setting, value } = event
            && setting == KEY
        {
            set(value);
            SCALE.with_borrow_mut(|s| s.chosen = true);
        }
    }
    SCALE.with_borrow_mut(|s| {
        for event in events {
            match event {
                // The host starts with 1.
                Event::Started => s.pixels = 1.0,
                Event::Viewport { width, height, desktop } => s.window = Some(([*width, *height], *desktop)),
                _ => {}
            }
        }
    });
}

/// What to ask of the host for that, when it is another scale.
pub fn ask() -> Option<Command> {
    SCALE.with_borrow_mut(|s| {
        let (size, desktop) = s.window?;
        let scale = scale_for(size, desktop, DESIGN, LEAST, s.player).clamp(0.1, 10.0);
        (std::mem::replace(&mut s.pixels, scale) != scale).then_some(Command::Scale { scale })
    })
}

/// The pixels of a dp.
pub fn pixels() -> f32 {
    SCALE.with_borrow(|s| s.pixels)
}

/// The window's width, dp (0 until the host has told it).
pub fn width() -> f32 {
    SCALE.with_borrow(|s| s.window.map_or(0.0, |([width, _], _)| width as f32 / s.pixels))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A resize declares the scene again with the value the match began with,
    /// which is not to undo the player's choice.
    #[test]
    fn a_chosen_scale_outlasts_another_declaration() {
        let asked = || match ask() {
            Some(Command::Scale { scale }) => Some(scale),
            _ => None,
        };
        let window = |width, height| Event::Viewport {
            width,
            height,
            desktop: 1.0,
        };
        declared("1.25");
        hear(&[Event::Started, window(1920, 1080)]);
        assert_eq!((asked(), asked()), (Some(1.25), None));
        let (setting, value) = (KEY.to_string(), "0.75".to_string());
        hear(&[Event::Configured { setting, value }]);
        assert_eq!(asked(), Some(0.75));
        declared("1.25");
        hear(&[window(3840, 2160)]);
        assert_eq!((asked(), pixels(), width()), (Some(1.5), 1.5, 2560.0));
    }
}
