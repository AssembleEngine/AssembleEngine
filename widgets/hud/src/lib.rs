#![cfg(target_arch = "wasm32")]

use ae_ui_sdk::{
    Anchor, Document, Item, Kind, Message, Panel, RowState, Text, Update,
    guest::{View, messages},
};
use std::cell::Cell;

const CLOCK_LABEL: u32 = 1;
const CLOCK: u32 = 2;
const FRIENDLY: u32 = 3;
const INTEL: u32 = 4;
const CONTACTS: u32 = 5;
const TICKS_PER_SECOND: u64 = 30;

thread_local! {
    static INTEL_OPEN: Cell<Option<bool>> = const { Cell::new(None) };
}

fn declare() -> Document {
    Document {
        panels: vec![Panel {
            anchor: Anchor::TopLeft,
            title: "Skirmish".into(),
            items: [
                (CLOCK_LABEL, Kind::Heading, "MATCH TIME"),
                (CLOCK, Kind::Metric, "—"),
                (FRIENDLY, Kind::Label, ""),
                (CONTACTS, Kind::Label, ""),
                (INTEL, Kind::Button, ""),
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
    let open = INTEL_OPEN.with(|state| {
        for message in messages().into_iter().filter(|message| message.topic == 1) {
            state.set(Some(message.data == "open"));
        }
        state.get()
    });
    let (clock, friendly, contacts) = view.map_or_else(
        || ("—".into(), "Observer feed unavailable".into(), String::new()),
        |view| {
            let seconds = view.tick() / TICKS_PER_SECOND;
            let (mut own, mut seen, mut radar) = (0, 0, 0);
            for row in view.rows() {
                match row.state {
                    RowState::Own => own += 1,
                    RowState::Seen => seen += 1,
                    RowState::Blip => radar += 1,
                    RowState::Ghost => {}
                }
            }
            (
                format!("{:02}:{:02}", seconds / 60, seconds % 60),
                format!("{own} friendly units"),
                format!("{seen} in sight  ·  {radar} radar contacts"),
            )
        },
    );
    let caption = match open {
        Some(true) => "Hide intelligence",
        Some(false) => "Show intelligence",
        None => "",
    };
    Update {
        text: [
            (CLOCK, clock),
            (FRIENDLY, friendly),
            (CONTACTS, contacts),
            (INTEL, caption.into()),
        ]
        .map(|(id, text)| Text { id, text })
        .into(),
        events: if click == Some(INTEL) && open.is_some() {
            vec![Message {
                topic: 2,
                data: "toggle".into(),
            }]
        } else {
            Vec::new()
        },
    }
}

ae_ui_sdk::export!(declare, update);
