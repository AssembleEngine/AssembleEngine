//! The pages of the saves: to save the match under a name, and to go on with a
//! saved one or delete it.

use crate::game::map_title;
use ae_ui_sdk::{Command, Save, Type, Value, json};

/// The model's field a save's name is typed in.
pub const NAME: &str = "save_name";

#[derive(Default)]
pub struct Saves {
    all: Vec<Save>,
    pub name: String,
    /// A save is being written.
    pub busy: bool,
    /// The save that is deleted when asked once more.
    pub doomed: String,
}

pub fn fields() -> [(&'static str, Type); 5] {
    let save = Type::record([
        ("name", Type::String),
        ("about", Type::String),
        ("refused", Type::Bool),
        ("doomed", Type::Bool),
    ]);
    [
        ("saves", Type::list(save)),
        ("no_saves", Type::Bool),
        (NAME, Type::String),
        ("save_replaces", Type::Bool),
        ("save_busy", Type::Bool),
    ]
}

/// `754.2` as "12:34", with the hours if there are any.
fn clock(seconds: f32) -> String {
    let s = seconds as u64;
    match s / 3600 {
        0 => format!("{}:{:02}", s / 60, s % 60),
        h => format!("{h}:{:02}:{:02}", s / 60 % 60, s % 60),
    }
}

fn ago(seconds: u64) -> String {
    let (n, unit) = match seconds {
        0..60 => return "just now".into(),
        60..3600 => (seconds / 60, "minute"),
        3600..86_400 => (seconds / 3600, "hour"),
        _ => (seconds / 86_400, "day"),
    };
    format!("{n} {unit}{} ago", if n == 1 { "" } else { "s" })
}

impl Saves {
    pub fn take(&mut self, saves: Vec<Save>) {
        self.all = saves;
        self.doomed.clear();
    }

    fn has(&self, name: &str) -> bool {
        self.all.iter().any(|s| s.name == name)
    }

    /// Offer a name no save has yet.
    pub fn suggest(&mut self, map: &str) {
        let map = if map.is_empty() { "Save" } else { map };
        let free = (1..).map(|n| format!("{map} {n}")).find(|name| !self.has(name));
        self.name = free.unwrap_or_default();
    }

    pub fn save(&mut self) -> Option<Command> {
        if self.busy {
            return None;
        }
        self.busy = true;
        self.name = self.name.trim().into();
        Some(Command::SaveMatch {
            save: self.name.clone(),
        })
    }

    /// Delete a save the second time it is asked.
    pub fn delete(&mut self, name: &str) -> Option<Command> {
        if self.doomed != name {
            self.doomed = name.into();
            return None;
        }
        self.doomed.clear();
        Some(Command::DeleteSave { save: name.into() })
    }

    pub fn values(&self) -> Vec<(&'static str, Value)> {
        let saves: Vec<Value> = (self.all.iter())
            .map(|s| {
                let map = s
                    .settings
                    .get("map")
                    .map(|map| map_title(map.rsplit('/').next().unwrap_or(map)));
                let map = map.map_or_else(String::new, |map| format!("{map} · "));
                let about = match &s.refused {
                    Some(why) => format!("Cannot be loaded: {why}"),
                    None => format!("{map}{} played · {}", clock(s.seconds), ago(s.age)),
                };
                json!({
                    "name": s.name,
                    "about": about,
                    "refused": s.refused.is_some(),
                    "doomed": s.name == self.doomed,
                })
            })
            .collect();
        vec![
            ("no_saves", json!(saves.is_empty())),
            ("saves", json!(saves)),
            (NAME, json!(self.name)),
            ("save_replaces", json!(self.has(self.name.trim()))),
            ("save_busy", json!(self.busy)),
        ]
    }
}
