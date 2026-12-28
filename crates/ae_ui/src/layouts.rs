//! Texts already shaped. RmlUi measures every word of an element again when
//! anything in its document moves, and most of them have not changed.

use ae_text::{Layout, TextSystem};
use std::collections::HashMap;
use std::rc::Rc;

use crate::TextStyle;

/// How many layouts are kept for sure; as many again may be.
const KEPT: usize = 4096;

type Texts = HashMap<Box<str>, Rc<Layout>>;

/// A [`TextStyle`] of its own.
struct Style {
    family: String,
    language: String,
    /// The rest of it, with no names.
    rest: TextStyle<'static>,
}

impl Style {
    fn is(&self, style: &TextStyle<'_>) -> bool {
        self.family == style.family && self.language == style.language && self.rest == style.unnamed()
    }
}

#[derive(Default)]
pub(crate) struct Layouts {
    /// A few: one a face, size and spacing the documents use.
    styles: Vec<(Style, Texts)>,
    /// What was used since `styles` was last full, and what was before.
    before: Vec<(Style, Texts)>,
    count: usize,
}

impl Layouts {
    /// `text` in `style`, shaped by `shape` unless it is here.
    pub fn get(
        &mut self,
        system: &mut TextSystem,
        text: &str,
        style: &TextStyle<'_>,
        shape: impl FnOnce(&mut TextSystem, &str, &TextStyle<'_>) -> Layout,
    ) -> Rc<Layout> {
        let at = self.styles.iter().position(|(s, _)| s.is(style));
        if let Some(layout) = at.and_then(|k| self.styles[k].1.get(text)) {
            return layout.clone();
        }
        let old = (self.before.iter().find(|(s, _)| s.is(style))).and_then(|(_, texts)| texts.get(text).cloned());
        let layout = old.unwrap_or_else(|| Rc::new(shape(system, text, style)));
        if self.count >= KEPT {
            self.before = std::mem::take(&mut self.styles);
            self.count = 0;
        }
        let at = (self.styles.iter().position(|(s, _)| s.is(style))).unwrap_or_else(|| {
            let style = Style {
                family: style.family.into(),
                language: style.language.into(),
                rest: style.unnamed(),
            };
            self.styles.push((style, HashMap::new()));
            self.styles.len() - 1
        });
        self.styles[at].1.insert(text.into(), layout.clone());
        self.count += 1;
        layout
    }

    /// Forget all: the fonts have changed.
    pub fn clear(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_text_is_shaped_once_in_each_style_and_what_is_not_used_goes() {
        let (mut system, mut layouts, mut shaped) = (TextSystem::new(true), Layouts::default(), 0);
        let small = TextStyle::plain("sans-serif", 12.0);
        let large = TextStyle::plain("sans-serif", 24.0);
        let mut width = |text: &str, style: &TextStyle<'_>, shaped: &mut usize| {
            let get = |system: &mut TextSystem, text: &str, style: &TextStyle<'_>| {
                *shaped += 1;
                crate::shape_new(system, text, style)
            };
            layouts.get(&mut system, text, style, get).full_width()
        };
        let first = width("Laser", &small, &mut shaped);
        assert_eq!(width("Laser", &small, &mut shaped), first);
        assert_eq!(shaped, 1);
        assert!(width("Laser", &large, &mut shaped) > first);
        assert_eq!(shaped, 2);
        // In use all along it stays, whatever comes and goes.
        for k in 0..3 * KEPT {
            width(&format!("{k}"), &small, &mut shaped);
            width("Laser", &small, &mut shaped);
        }
        assert_eq!(shaped, 2 + 3 * KEPT);
        width("Laser", &large, &mut shaped);
        assert_eq!(shaped, 3 + 3 * KEPT, "out of use, it had gone");
        assert!(layouts.count <= KEPT);
    }
}
