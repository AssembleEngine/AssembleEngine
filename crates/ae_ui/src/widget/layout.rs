//! Translate the bounded widget declaration to engine-owned RML. All guest
//! strings reach RmlUi as data model values, never as markup or CSS.

use ae_ui_sdk::{Anchor, Document, Kind, MAX_ITEMS, MAX_WIDGETS, Text};
use anyhow::{Context, Result, ensure};
use std::collections::{HashMap, HashSet};
use std::ffi::CString;
use std::fmt::Write as _;

const STYLE: &str = include_str!("widget.rcss");
const MAX_FIELDS: usize = MAX_ITEMS + 4;
const MAX_MODEL_BYTES: usize = 2048;

pub struct Layout {
    panels: Vec<Panel>,
    values: Vec<String>,
    items: HashMap<u32, (usize, Kind)>,
}

struct Panel {
    anchor: Anchor,
    items: Vec<(u32, Kind)>,
}

impl Layout {
    pub(super) fn new(document: Document) -> Result<Self> {
        ensure!(document.panels.len() <= 4, "too many UI panels");
        let mut anchors = HashSet::new();
        let mut items = HashMap::new();
        let mut values = Vec::new();
        let mut panels = Vec::new();
        for panel in document.panels {
            ensure!(anchors.insert(panel.anchor), "multiple UI panels at one anchor");
            ensure!(panel.items.len() <= 12, "too many items in a UI panel");
            validate_text(&panel.title)?;
            values.push(panel.title);
            let mut panel_items = Vec::new();
            for item in panel.items {
                ensure!(items.len() < MAX_ITEMS && item.id != 0, "invalid UI item count or ID");
                let slot = values.len();
                ensure!(
                    items.insert(item.id, (slot, item.kind)).is_none(),
                    "duplicate UI item ID"
                );
                validate_value(item.kind, &item.text)?;
                values.push(item.text);
                panel_items.push((item.id, item.kind));
            }
            panels.push(Panel {
                anchor: panel.anchor,
                items: panel_items,
            });
        }
        ensure!(
            values.iter().map(String::len).sum::<usize>() <= MAX_MODEL_BYTES,
            "UI model exceeds text budget"
        );
        Ok(Self { panels, values, items })
    }

    /// Fixed host model slots let a replacement widget change its own IDs
    /// or layout without rebinding existing pointers inside RmlUi.
    pub fn model_fields() -> Vec<CString> {
        (0..MAX_FIELDS * MAX_WIDGETS)
            .map(|slot| CString::new(format!("value{slot}")).unwrap())
            .collect()
    }

    pub fn field_offset(slot: usize) -> usize {
        slot * MAX_FIELDS
    }

    /// Compose widget panels into a document with disjoint model and action IDs.
    pub fn compose<'a>(widgets: impl IntoIterator<Item = (usize, u32, &'a Self)>) -> String {
        let mut rml = format!("<rml><head><style>{STYLE}</style></head><body data-model=\"hud\">");
        for (slot, widget, layout) in widgets {
            let mut field = Self::field_offset(slot);
            for panel in &layout.panels {
                let class = match panel.anchor {
                    Anchor::TopLeft => "top-left",
                    Anchor::TopRight => "top-right",
                    Anchor::BottomLeft => "bottom-left",
                    Anchor::BottomRight => "bottom-right",
                };
                write!(
                    rml,
                    "<div class=\"panel {class}\"><h1 data-if=\"value{field} != ''\">{{{{value{field}}}}}</h1>"
                )
                .unwrap();
                field += 1;
                for &(id, kind) in &panel.items {
                    match kind {
                        Kind::Label | Kind::Heading | Kind::Metric => {
                            let class = match kind {
                                Kind::Heading => "section-title",
                                Kind::Metric => "metric",
                                _ => "",
                            };
                            write!(
                                rml,
                                "<p class=\"{class}\" data-if=\"value{field} != ''\">{{{{value{field}}}}}</p>"
                            )
                            .unwrap();
                        }
                        Kind::Meter => {
                            write!(rml, "<progress max=\"100\" data-if=\"value{field} != ''\" data-attr-value=\"value{field}\"></progress>").unwrap();
                        }
                        Kind::Button | Kind::Tab => {
                            let action = u64::from(widget) << 32 | u64::from(id);
                            let class = if kind == Kind::Tab { "tab" } else { "" };
                            write!(rml, "<button class=\"{class}\" data-if=\"value{field} != ''\" data-widget-action=\"{action}\">{{{{value{field}}}}}</button>").unwrap();
                        }
                    }
                    field += 1;
                }
                rml.push_str("</div>");
            }
        }
        rml.push_str("</body></rml>");
        rml
    }

    pub fn values(&self) -> &[String] {
        &self.values
    }

    pub fn is_button(&self, id: u32) -> bool {
        self.items
            .get(&id)
            .is_some_and(|&(_, kind)| matches!(kind, Kind::Button | Kind::Tab))
    }

    /// Validate the entire delta before committing any model values.
    pub fn apply(&mut self, update: Vec<Text>) -> Result<bool> {
        ensure!(update.len() <= MAX_ITEMS, "too many UI model changes");
        let mut slots = HashSet::new();
        let mut size = self.values.iter().map(String::len).sum::<usize>();
        let mut values = Vec::with_capacity(update.len());
        for change in update {
            let &(slot, kind) = self.items.get(&change.id).context("unknown UI item ID")?;
            ensure!(slots.insert(slot), "duplicate UI text update");
            validate_value(kind, &change.text)?;
            size = size - self.values[slot].len() + change.text.len();
            values.push((slot, change.text));
        }
        ensure!(size <= MAX_MODEL_BYTES, "UI model exceeds text budget");
        let mut changed = false;
        for (slot, text) in values {
            if self.values[slot] != text {
                self.values[slot] = text;
                changed = true;
            }
        }
        Ok(changed)
    }
}

fn validate_text(text: &str) -> Result<()> {
    ensure!(
        text.len() <= 480 && text.chars().count() <= 160 && !text.chars().any(char::is_control),
        "UI text exceeds limits or contains control characters"
    );
    Ok(())
}

fn validate_value(kind: Kind, value: &str) -> Result<()> {
    validate_text(value)?;
    if kind == Kind::Meter && !value.is_empty() {
        ensure!(
            value.parse::<u8>().is_ok_and(|n| n <= 100),
            "meter needs a percentage from 0 through 100"
        );
    }
    Ok(())
}
