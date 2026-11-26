#![cfg(target_arch = "wasm32")]

use ae_ui_sdk::{
    Anchor, Document, Item, Kind, Panel, Text, Update,
    guest::{View, messages},
};

fn declare() -> Document {
    Document {
        panels: vec![Panel {
            anchor: Anchor::TopRight,
            title: "Match details".into(),
            items: vec![
                Item {
                    id: 1,
                    kind: Kind::Label,
                    text: "Waiting for match details".into(),
                },
                Item {
                    id: 4,
                    kind: Kind::Button,
                    text: "Close".into(),
                },
            ],
        }],
    }
}

fn update(_view: Option<View>, _click: Option<u32>) -> Update {
    let text = messages()
        .into_iter()
        .rfind(|message| message.topic == 3)
        .map(|message| Text {
            id: 1,
            text: message.data,
        });
    Update {
        text: text.into_iter().collect(),
        events: Vec::new(),
    }
}

ae_ui_sdk::export!(declare, update);
