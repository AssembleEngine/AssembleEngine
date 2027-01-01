//! The settings a client module has: declared once with [`settings!`], read
//! with [`Env::get`](crate::scene::Env::get), and listed by the client in the
//! game's menu (`Event::Settings` of `ae-ui-sdk`) beside its own.
//!
//! ```
//! ae_render_sdk::settings! {
//!     // The tab, the section and, if wanted, the subsection it stands in.
//!     "Interface/Unit icons" {
//!         /// What it does, in a line for the player.
//!         pub ICONS = switch("icons", "Icons", true);
//!         /// How wide an icon is.
//!         pub SIZE = number("icons.size", "Size", 16.0 in 4.0..=64.0 step 1.0, "px");
//!         /// The most icons in a crowd.
//!         pub CROWD = whole("icons.crowd", "Crowd", 8 in 0..=255 step 1, "");
//!         /// What an icon shows.
//!         pub LOOK = choice("icons.look", "Look", "role", "role" = "The role", "unit" = "The unit");
//!     }
//! }
//! ```
//!
//! The key is that of the render settings, so `--set icons.size=22` gives one
//! on the command line. A key the client itself writes (`msaa`,
//! `clouds.cover`, ...) is a setting of the client's and is not declared
//! again. They take effect with the next match, but for those declared
//! `at_once` after the bracket: `Event::Configured` tells the module's UI half
//! of another value, which it passes on to [`choose`]. From then on
//! [`Env::get`](crate::scene::Env::get) says that one, also when the scene is
//! declared again with what the match began with (a resize). The scene asks
//! [`changed`] once a frame, and reads its settings again when they have.
//! A value that is none of a setting's reads as the default, a number
//! out of its range as the nearest end.

use std::cell::{Cell, RefCell};

thread_local! {
    /// What the player chose in this match, by key (the render thread's, where
    /// both halves of the module run).
    static CHOSEN: RefCell<Vec<(String, String)>> = const { RefCell::new(Vec::new()) };
    static CHANGED: Cell<bool> = const { Cell::new(false) };
}

/// The player gave the setting `key` this value in the running match.
pub fn choose(key: &str, value: &str) {
    CHOSEN.with_borrow_mut(|c| match c.iter_mut().find(|(k, _)| k == key) {
        Some((_, v)) => *v = value.into(),
        None => c.push((key.into(), value.into())),
    });
    CHANGED.set(true);
}

/// Another match begins: what was chosen in the last one is in what it is
/// declared with (`Event::Started`, which comes before the match's choices).
pub fn forget() {
    CHOSEN.with_borrow_mut(Vec::clear);
    CHANGED.set(true);
}

/// Whether the player chose anything since this was last asked.
pub fn changed() -> bool {
    CHANGED.take()
}

/// The value the player chose for `key` in this match.
pub(crate) fn chosen(key: &str) -> Option<String> {
    CHOSEN.with_borrow(|c| c.iter().find(|(k, _)| k == key).map(|(_, v)| v.clone()))
}

/// On or off.
#[derive(Clone, Copy, Debug)]
pub struct Switch {
    pub key: &'static str,
    pub default: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Number {
    pub key: &'static str,
    pub default: f32,
    pub min: f32,
    pub max: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Whole {
    pub key: &'static str,
    pub default: u32,
    pub min: u32,
    pub max: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct Choice {
    pub key: &'static str,
    pub default: &'static str,
    pub of: &'static [&'static str],
}

/// What [`Env::get`](crate::scene::Env::get) reads.
pub trait Declared {
    type Value;
    fn key(&self) -> &'static str;
    /// The value `given` says.
    fn read(&self, given: Option<&str>) -> Self::Value;
}

impl Declared for Switch {
    type Value = bool;
    fn key(&self) -> &'static str {
        self.key
    }
    fn read(&self, given: Option<&str>) -> bool {
        given.and_then(ae_render_abi::settings::switch).unwrap_or(self.default)
    }
}

impl Declared for Number {
    type Value = f32;
    fn key(&self) -> &'static str {
        self.key
    }
    fn read(&self, given: Option<&str>) -> f32 {
        let given = given.and_then(|v| v.parse().ok()).filter(|v: &f32| !v.is_nan());
        given.unwrap_or(self.default).clamp(self.min, self.max)
    }
}

impl Declared for Whole {
    type Value = u32;
    fn key(&self) -> &'static str {
        self.key
    }
    fn read(&self, given: Option<&str>) -> u32 {
        let given = given.and_then(|v| v.parse().ok());
        given.unwrap_or(self.default).clamp(self.min, self.max)
    }
}

impl Declared for Choice {
    type Value = &'static str;
    fn key(&self) -> &'static str {
        self.key
    }
    fn read(&self, given: Option<&str>) -> &'static str {
        let given = given.and_then(|v| self.of.iter().find(|of| **of == v));
        given.copied().unwrap_or(self.default)
    }
}

/// Declare the module's settings (see the [module](self)). Once in a module:
/// they are listed in this order.
#[macro_export]
macro_rules! settings {
    ($($place:literal {
        $($(#[doc = $help:literal])+ $vis:vis $name:ident = $kind:ident($($of:tt)*) $($when:ident)?;)+
    })+) => {
        $($($crate::__setting!(@const [$(#[doc = $help])+ $vis] $name $kind $($of)*);)+)+
        const _: () = {
            const TEXT: &str = concat!($($(
                $crate::__setting!(@line $place, [$($help)+], [$($when)?], $kind $($of)*),
            )+)+);
            #[used]
            #[cfg_attr(target_family = "wasm", unsafe(link_section = "ae.settings"))]
            static SECTION: [u8; TEXT.len()] = $crate::settings::bytes(TEXT);
        };
    };
}

/// [`settings!`]'s: what a setting is read by (`@const`), and its line of the
/// section (`@line`, `ae_render_abi::settings`).
#[doc(hidden)]
#[macro_export]
macro_rules! __setting {
    (@when) => { "" };
    (@when at_once) => { " at_once" };
    (@const [$($head:tt)*] $name:ident switch $key:literal, $label:literal, $default:literal) => {
        $($head)* const $name: $crate::settings::Switch = $crate::settings::Switch { key: $key, default: $default };
    };
    (@const [$($head:tt)*] $name:ident number $key:literal, $label:literal,
        $default:literal in $min:literal ..= $max:literal step $step:literal, $unit:literal) => {
        $($head)* const $name: $crate::settings::Number =
            $crate::settings::Number { key: $key, default: $default, min: $min, max: $max };
    };
    (@const [$($head:tt)*] $name:ident whole $key:literal, $label:literal,
        $default:literal in $min:literal ..= $max:literal step $step:literal, $unit:literal) => {
        $($head)* const $name: $crate::settings::Whole =
            $crate::settings::Whole { key: $key, default: $default, min: $min, max: $max };
    };
    (@const [$($head:tt)*] $name:ident choice $key:literal, $label:literal, $default:literal,
        $($value:literal = $says:literal),+ $(,)?) => {
        $($head)* const $name: $crate::settings::Choice =
            $crate::settings::Choice { key: $key, default: $default, of: &[$($value),+] };
    };
    (@line $place:literal, [$($help:literal)+], [$($when:ident)?], switch $key:literal, $label:literal, $default:literal) => {
        concat!($key, "\t", $label, "\t", $place, "\t", $($help,)+ "\tswitch", $crate::__setting!(@when $($when)?), "\t", $default, "\n")
    };
    (@line $place:literal, [$($help:literal)+], [$($when:ident)?], choice $key:literal, $label:literal, $default:literal,
        $($value:literal = $says:literal),+ $(,)?) => {
        concat!($key, "\t", $label, "\t", $place, "\t", $($help,)+ "\tchoice", $crate::__setting!(@when $($when)?), "\t", $default,
            $("\t", $value, "\t", $says,)+ "\n")
    };
    (@line $place:literal, [$($help:literal)+], [$($when:ident)?], $kind:ident $key:literal, $label:literal,
        $default:literal in $min:literal ..= $max:literal step $step:literal, $unit:literal) => {
        concat!($key, "\t", $label, "\t", $place, "\t", $($help,)+ "\t", stringify!($kind), $crate::__setting!(@when $($when)?), "\t", $default,
            "\t", $min, "\t", $max, "\t", $step, "\t", $unit, "\n")
    };
}

#[doc(hidden)]
pub const fn bytes<const N: usize>(text: &str) -> [u8; N] {
    let (mut out, from, mut i) = ([0; N], text.as_bytes(), 0);
    while i < N {
        out[i] = from[i];
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use ae_render_abi::settings::{Kind, parse};

    settings! {
        "Graphics/Ground/Relief" {
            /// Pebbles and ripples throw shadows,
            /// near the camera.
            RELIEF = switch("relief", "Shadows", true);
            /// How far.
            REACH = number("reach", "Reach", 16.5 in -4.0..=64.0 step 0.5, "m");
        }
        "Interface" {
            /// How many.
            MOST = whole("most", "Most", 8 in 1..=255 step 1, "");
            /// Which one.
            LOOK = choice("look", "Look", "b", "a" = "The first", "b" = "The second") at_once;
        }
    }

    /// A line of the section says what the constants do, and a value the
    /// setting does not have reads as one it has.
    #[test]
    fn a_setting_is_declared_once() {
        let line = |text: &str| parse(text.as_bytes()).unwrap().remove(0);
        let relief = line(crate::__setting!(@line "Graphics/Ground/Relief",
            [" Pebbles and ripples throw shadows," " near the camera."], [], switch "relief", "Shadows", true));
        let reach = line(crate::__setting!(@line "Graphics", [" How far."], [],
            number "reach", "Reach", 16.5 in -4.0..=64.0 step 0.5, "m"));
        assert!(reach.takes("64") && !reach.takes("64.5") && !reach.takes("far"));
        let look = line(crate::__setting!(@line "Interface", [" Which one."], [at_once],
            choice "look", "Look", "b", "a" = "The first", "b" = "The second"));
        assert!(look.takes("a") && !look.takes("c"));
        assert!(look.at_once && !relief.at_once && !reach.at_once);
        assert_eq!(relief.place, "Graphics/Ground/Relief");
        assert_eq!(relief.help, "Pebbles and ripples throw shadows, near the camera.");
        assert_eq!((relief.kind, &relief.default[..]), (Kind::Switch, "true"));
        assert!(RELIEF.read(None) && RELIEF.read(Some("yes")) && !RELIEF.read(Some("0")));
        assert_eq!(
            [None, Some("80"), Some("-9"), Some("x")].map(|v| REACH.read(v)),
            [16.5, 64.0, -4.0, 16.5]
        );
        assert_eq!([None, Some("0"), Some("9")].map(|v| MOST.read(v)), [8, 1, 9]);
        assert_eq!([None, Some("a"), Some("c")].map(|v| LOOK.read(v)), ["b", "a", "b"]);
        assert_eq!(LOOK.key(), "look");
        for bad in [
            "a\tA\tT\t\tswitch\ttrue",
            "a\tA\tT\th\tswitch\t2",
            "a\tA\tT\th\tnumber\t5\t0\t4\t1\t",
        ] {
            assert!(parse(bad.as_bytes()).is_err(), "{bad:?}");
        }
    }
}
