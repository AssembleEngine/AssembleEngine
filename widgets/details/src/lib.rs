#![cfg(target_arch = "wasm32")]

use ae_ui_sdk::{Anchor, Document, Item, Kind, Panel, Row, RowState, Text, Update, guest::View};
use std::cell::Cell;

const SENSORS: u32 = 1;
const ROSTER: u32 = 2;
const SECTION: u32 = 3;
const CLOSE: u32 = 4;
const PRIMARY: u32 = 5;
const PRIMARY_METER: u32 = 6;
const SECONDARY: u32 = 7;
const SECONDARY_METER: u32 = 8;
const TERTIARY: u32 = 9;
const FILTER: u32 = 10;
const PREVIOUS: u32 = 11;
const NEXT: u32 = 12;

#[derive(Clone, Copy, Default)]
enum Filter {
    #[default]
    All,
    Friendly,
    Opposition,
}

impl Filter {
    fn next(self) -> Self {
        match self {
            Self::All => Self::Friendly,
            Self::Friendly => Self::Opposition,
            Self::Opposition => Self::All,
        }
    }

    fn includes(self, row: &Row) -> bool {
        match self {
            Self::All => true,
            Self::Friendly => row.state == RowState::Own,
            Self::Opposition => row.state != RowState::Own,
        }
    }

    fn caption(self) -> &'static str {
        match self {
            Self::All => "Filter · All",
            Self::Friendly => "Filter · Friendly",
            Self::Opposition => "Filter · Opposition",
        }
    }
}

thread_local! {
    static SHOW_ROSTER: Cell<bool> = const { Cell::new(false) };
    static FILTER_MODE: Cell<Filter> = const { Cell::new(Filter::All) };
    static FOCUSED: Cell<Option<u32>> = const { Cell::new(None) };
}

fn declare() -> Document {
    Document {
        panels: vec![Panel {
            anchor: Anchor::TopRight,
            title: "Intelligence".into(),
            items: [
                (SENSORS, Kind::Tab, "Sensors"),
                (ROSTER, Kind::Tab, "Roster"),
                (SECTION, Kind::Heading, ""),
                (PRIMARY, Kind::Label, ""),
                (PRIMARY_METER, Kind::Meter, ""),
                (SECONDARY, Kind::Label, ""),
                (SECONDARY_METER, Kind::Meter, ""),
                (TERTIARY, Kind::Label, ""),
                (FILTER, Kind::Button, ""),
                (PREVIOUS, Kind::Tab, ""),
                (NEXT, Kind::Tab, ""),
                (CLOSE, Kind::Button, "Close intelligence"),
            ]
            .map(|(id, kind, text)| Item {
                id,
                kind,
                text: text.into(),
            })
            .into(),
        }],
    }
}

fn update(view: Option<View>, click: Option<u32>) -> Update {
    let roster = SHOW_ROSTER.with(|state| {
        match click {
            Some(SENSORS) => state.set(false),
            Some(ROSTER) => state.set(true),
            _ => {}
        }
        state.get()
    });
    let values = if roster {
        roster_values(view.as_ref(), click)
    } else {
        sensor_values(view.as_ref())
    };
    Update {
        text: [
            (SECTION, values.section),
            (PRIMARY, values.primary),
            (PRIMARY_METER, values.primary_meter),
            (SECONDARY, values.secondary),
            (SECONDARY_METER, values.secondary_meter),
            (TERTIARY, values.tertiary),
            (FILTER, values.filter),
            (PREVIOUS, values.previous),
            (NEXT, values.next),
        ]
        .map(|(id, text)| Text { id, text })
        .into(),
        events: Vec::new(),
    }
}

#[derive(Default)]
struct PanelValues {
    section: String,
    primary: String,
    primary_meter: String,
    secondary: String,
    secondary_meter: String,
    tertiary: String,
    filter: String,
    previous: String,
    next: String,
}

fn sensor_values(view: Option<&View>) -> PanelValues {
    let mut values = PanelValues {
        section: "CONTACT COVERAGE".into(),
        ..PanelValues::default()
    };
    let Some(view) = view else {
        values.primary = "Observer feed unavailable".into();
        return values;
    };
    let mut counts = [0u32; 4];
    for row in view.rows() {
        counts[row.state as usize] += 1;
    }
    let [own, seen, radar, ghosts] = counts;
    let confirmed = own + seen;
    let total = (confirmed + radar + ghosts).max(1);
    values.primary = format!("Confirmed positions · {confirmed}");
    values.primary_meter = (confirmed * 100 / total).to_string();
    values.secondary = format!("Radar only · {radar}");
    values.secondary_meter = (radar * 100 / total).to_string();
    values.tertiary = format!("Last known · {ghosts}");
    values
}

fn roster_values(view: Option<&View>, click: Option<u32>) -> PanelValues {
    let filter = FILTER_MODE.with(|state| {
        if click == Some(FILTER) {
            state.set(state.get().next());
            FOCUSED.with(|id| id.set(None));
        }
        state.get()
    });
    let mut values = PanelValues {
        section: "OBSERVER ROSTER".into(),
        ..PanelValues::default()
    };
    let Some(view) = view else {
        values.primary = "Observer feed unavailable".into();
        return values;
    };
    values.filter = filter.caption().into();
    let rows: Vec<_> = view.rows().filter(|row| filter.includes(row)).collect();
    if rows.is_empty() {
        values.primary = "No contacts in this filter".into();
        return values;
    }
    let index = FOCUSED.with(|focused| {
        let current = focused
            .get()
            .and_then(|id| rows.binary_search_by_key(&id, |row| row.id).ok())
            .unwrap_or(0);
        let index = match click {
            Some(PREVIOUS) => (current + rows.len() - 1) % rows.len(),
            Some(NEXT) => (current + 1) % rows.len(),
            _ => current,
        };
        focused.set(Some(rows[index].id));
        index
    });
    let row = rows[index];
    let status = match row.state {
        RowState::Own => "Friendly",
        RowState::Seen => "In sight",
        RowState::Blip => "Radar only",
        RowState::Ghost => "Last known",
    };
    values.primary = format!("Contact {} of {}", index + 1, rows.len());
    values.secondary = format!("#{}  ·  {status}", row.id);
    if rows.len() > 1 {
        values.previous = "Previous".into();
        values.next = "Next".into();
    }
    values
}

ae_ui_sdk::export!(declare, update);
