#![cfg(target_arch = "wasm32")]

use ae_ui_sdk::{
    Anchor, Document, Item, Kind, Message, Panel, Text, Update,
    guest::{View, messages},
};
use std::cell::Cell;

const TICK: u32 = 1;
const CONTACTS: u32 = 2;
const TOGGLE: u32 = 3;
const DETAILS: u32 = 4;

thread_local! {
    static SHOW_CONTACTS: Cell<bool> = const { Cell::new(true) };
    static DETAILS_ENABLED: Cell<bool> = const { Cell::new(false) };
}

fn declare() -> Document {
    Document {
        panels: vec![Panel {
            anchor: Anchor::TopLeft,
            title: "AssembleEngine".into(),
            items: vec![
                Item {
                    id: TICK,
                    kind: Kind::Label,
                    text: String::new(),
                },
                Item {
                    id: CONTACTS,
                    kind: Kind::Label,
                    text: String::new(),
                },
                Item {
                    id: TOGGLE,
                    kind: Kind::Button,
                    text: String::new(),
                },
                Item {
                    id: DETAILS,
                    kind: Kind::Button,
                    text: String::new(),
                },
            ],
        }],
    }
}

fn update(view: Option<View>, click: Option<u32>) -> Update {
    let enabled = DETAILS_ENABLED.with(|state| {
        for message in messages() {
            if message.topic == 1 {
                state.set(message.data == "enabled");
            }
        }
        state.get()
    });
    let visible = SHOW_CONTACTS.with(|state| {
        if click == Some(TOGGLE) {
            state.set(!state.get());
        }
        state.get()
    });
    let tick = view
        .as_ref()
        .map_or_else(|| "No observer view".into(), |view| format!("Tick {}", view.tick()));
    let mut contacts = String::new();
    if visible && let Some(view) = view {
        let mut counts = [0u32; 4];
        for row in view.rows() {
            counts[row.state as usize] += 1;
        }
        let [own, seen, blips, ghosts] = counts;
        contacts = format!("{own} own · {seen} seen · {blips} radar · {ghosts} ghosts");
    }
    Update {
        text: vec![
            Text { id: TICK, text: tick },
            Text {
                id: CONTACTS,
                text: contacts,
            },
            Text {
                id: TOGGLE,
                text: if visible { "Hide contacts" } else { "Show contacts" }.into(),
            },
            Text {
                id: DETAILS,
                text: if enabled { "Open match details" } else { "" }.into(),
            },
        ],
        events: if click == Some(DETAILS) && enabled {
            vec![Message {
                topic: 2,
                data: "open".into(),
            }]
        } else {
            Vec::new()
        },
    }
}

ae_ui_sdk::export!(declare, update);
