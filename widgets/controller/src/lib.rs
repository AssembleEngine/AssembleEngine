#![cfg(target_arch = "wasm32")]

use ae_ui_sdk::{Action, Command, Event, Message, guest::View};
use std::cell::Cell;

const HUD: u32 = 1;
const DETAILS: u32 = 2;

thread_local! {
    static STARTED: Cell<bool> = const { Cell::new(false) };
    static DETAILS_OPEN: Cell<bool> = const { Cell::new(false) };
}

fn update(view: Option<View>, events: Vec<Event>) -> Vec<Command> {
    let mut commands = Vec::new();
    if !STARTED.with(|started| started.replace(true)) {
        commands.push(Command::Load {
            id: HUD,
            path: "ui/hud.wasm".into(),
        });
    }
    DETAILS_OPEN.with(|open| {
        for event in events {
            match event {
                Event::Loaded { id: HUD } => {
                    commands.push(Command::Send {
                        id: HUD,
                        message: Message {
                            topic: 1,
                            data: "enabled".into(),
                        },
                    });
                }
                Event::Message { id: HUD, message } if message.topic == 2 && message.data == "open" && !open.get() => {
                    open.set(true);
                    commands.push(Command::Load {
                        id: DETAILS,
                        path: "ui/details.wasm".into(),
                    });
                }
                Event::Loaded { id: DETAILS } => {
                    let data = view.as_ref().map_or_else(
                        || "No observer selected".into(),
                        |view| format!("Observer view at tick {}", view.tick()),
                    );
                    commands.push(Command::Send {
                        id: DETAILS,
                        message: Message { topic: 3, data },
                    });
                }
                Event::Click { id: DETAILS, button: 4 } if open.replace(false) => {
                    commands.push(Command::Unload { id: DETAILS });
                }
                Event::Failed {
                    id: DETAILS,
                    action: Action::Load,
                } => open.set(false),
                _ => {}
            }
        }
    });
    commands
}

ae_ui_sdk::export_controller!(update);
