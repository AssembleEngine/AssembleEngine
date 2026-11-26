#![cfg(target_arch = "wasm32")]

use ae_ui_sdk::{Action, Command, Event, Message, guest::View};
use std::cell::Cell;

const HUD: u32 = 1;
const INTEL: u32 = 2;
const CLOSE: u32 = 4;

thread_local! {
    static STARTED: Cell<bool> = const { Cell::new(false) };
    static INTEL_OPEN: Cell<bool> = const { Cell::new(false) };
}

fn update(_view: Option<View>, events: Vec<Event>) -> Vec<Command> {
    let mut commands = Vec::new();
    INTEL_OPEN.with(|open| {
        if !STARTED.with(|started| started.replace(true)) {
            commands.push(Command::Load {
                id: HUD,
                path: "ui/hud.wasm".into(),
            });
            commands.push(load_intel());
            open.set(true);
        }
        for event in events {
            match event {
                Event::Loaded { id: HUD } => commands.push(hud_status(open.get())),
                Event::Message { id: HUD, message } if message.topic == 2 && message.data == "toggle" => {
                    if open.replace(!open.get()) {
                        commands.push(Command::Unload { id: INTEL });
                    } else {
                        commands.push(load_intel());
                    }
                    commands.push(hud_status(open.get()));
                }
                Event::Click {
                    id: INTEL,
                    button: CLOSE,
                } if open.replace(false) => {
                    commands.push(Command::Unload { id: INTEL });
                    commands.push(hud_status(false));
                }
                Event::Failed {
                    id: INTEL,
                    action: Action::Load,
                } => {
                    open.set(false);
                    commands.push(hud_status(false));
                }
                _ => {}
            }
        }
    });
    commands
}

fn load_intel() -> Command {
    Command::Load {
        id: INTEL,
        path: "ui/details.wasm".into(),
    }
}

fn hud_status(open: bool) -> Command {
    Command::Send {
        id: HUD,
        message: Message {
            topic: 1,
            data: if open { "open" } else { "closed" }.into(),
        },
    }
}

ae_ui_sdk::export_controller!(update);
