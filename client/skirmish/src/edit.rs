//! The effects' file, and the weapons' that says which hit is whose, as the
//! effect editor changes them ([`crate::stage`]): the edits, back and forth, and
//! the texts to save.
//!
//! The files are written by hand too, so what is saved is their own text with
//! only what changed written anew ([`patched`]).

use crate::effects::PIECE;
use serde_json::Value;

/// The most edits that can be undone.
const MOST_STEPS: usize = 200;
/// Edits of the same thing no further apart than this (seconds) are one: a
/// lever on its way.
const ONE_EDIT: f32 = 1.0;

/// Where in the editor an edit was made: undone, it is shown there.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct View {
    /// What was open, as [`crate::stage::Stage::choose`] takes it.
    pub effect: String,
    /// What is once the edit is made, where that is another.
    pub then: Option<String>,
    /// The end of a line that was open: its layer, and where in that it is.
    pub end: Option<(usize, &'static str)>,
}

/// What an edit changed, as it was.
#[derive(Debug)]
struct Step {
    /// Where `was` is among the files: the names (and places in lists) to it.
    path: Vec<String>,
    /// `None`: someone else wrote the file.
    view: Option<View>,
    was: Value,
}

/// The files a document has, by their places in it.
pub const EFFECTS: usize = 0;
pub const WEAPONS: usize = 1;

/// The value at `path` in `file`.
fn at_path<'a>(file: &'a mut Value, path: &[String]) -> Option<&'a mut Value> {
    path.iter().try_fold(file, |v, key| match v {
        Value::Array(a) => a.get_mut(key.parse::<usize>().ok()?),
        v => v.get_mut(key),
    })
}

/// A file as it is written, and what that says.
#[derive(Debug)]
struct File {
    text: String,
    saved: Value,
}

#[derive(Debug)]
pub struct Document {
    files: Vec<File>,
    /// What each is edited to say: a list.
    now: Value,
    undo: Vec<Step>,
    redo: Vec<Step>,
    /// What the last edit was of, and when.
    last: Option<(String, f32)>,
}

impl Document {
    /// Of the effects' file.
    pub fn new(text: String) -> Result<Self, String> {
        let mut new = Self {
            files: Vec::new(),
            now: Value::Array(Vec::new()),
            undo: Vec::new(),
            redo: Vec::new(),
            last: None,
        };
        new.take(EFFECTS, text)?;
        Ok(new)
    }

    /// The effects' file as edited.
    pub fn now(&self) -> &Value {
        &self.now[EFFECTS]
    }

    /// The weapons' file as edited (`null`: there is none).
    pub fn weapons(&self) -> &Value {
        &self.now[WEAPONS]
    }

    fn effect(&self, name: &str) -> Option<usize> {
        self.now()["effects"].as_array()?.iter().position(|e| e["name"] == name)
    }

    /// Where the layers of the effect or the piece `name` are.
    fn layers_of(&self, name: &str) -> Option<[String; 3]> {
        let path = match name.strip_prefix(PIECE) {
            Some(piece) => ["pieces", piece, "layers"].map(String::from),
            None => ["effects".into(), self.effect(name)?.to_string(), "layers".into()],
        };
        Some(path)
    }

    /// The layers of the effect or the piece `name`.
    pub fn layers(&self, name: &str) -> &[Value] {
        let layers = match name.strip_prefix(PIECE) {
            Some(piece) => &self.now()["pieces"][piece]["layers"],
            None => match self.effect(name) {
                Some(e) => &self.now()["effects"][e]["layers"],
                None => &Value::Null,
            },
        };
        layers.as_array().map_or(&[], |l| l)
    }

    /// Whether a script holds the effect `name`, or all that have the piece.
    pub fn held(&self, name: &str) -> bool {
        let is = |e: &Value| e["held"] == true;
        let Some(piece) = name.strip_prefix(PIECE) else {
            return self.effect(name).is_some_and(|e| is(&self.now()["effects"][e]));
        };
        let has = |e: &&Value| {
            e["layers"]
                .as_array()
                .is_some_and(|l| l.iter().any(|l| l["piece"] == piece))
        };
        let mut by = (self.now()["effects"].as_array().into_iter().flatten())
            .filter(has)
            .peekable();
        by.peek().is_some() && by.all(is)
    }

    /// The particle kind `name`.
    pub fn kind(&self, name: &str) -> Option<&Value> {
        self.now()["particles"].as_array()?.iter().find(|k| k["name"] == name)
    }

    /// The entry `name` of `section`.
    pub fn entry(&self, section: &str, name: &str) -> Option<&Value> {
        self.now()[section].get(name)
    }

    /// The curves that the file names.
    pub fn curves(&self) -> &Value {
        &self.now()["curves"]
    }

    /// The names under `section`: a list's or an object's.
    pub fn names(&self, section: &str) -> Vec<String> {
        match &self.now()[section] {
            Value::Object(all) => all.keys().cloned().collect(),
            Value::Array(all) => all.iter().filter_map(|k| Some(k["name"].as_str()?.into())).collect(),
            _ => Vec::new(),
        }
    }

    /// Edit the layers of the effect or the piece `name`; `what` names the thing
    /// changed, at `at` seconds, and `open` what is open. Whether that changed
    /// anything.
    pub fn edit(&mut self, name: &str, open: String, what: &str, at: f32, edit: impl FnOnce(&mut Vec<Value>)) -> bool {
        let Some(path) = self.layers_of(name) else { return false };
        let view = View {
            effect: open,
            ..View::default()
        };
        let path = path.each_ref().map(|p| p.as_str());
        self.edit_at(&path, view, &format!("{name} {what}"), at, |layers| {
            if let Some(layers) = layers.as_array_mut() {
                edit(layers);
            }
        })
    }

    /// The same of the value at `path` of the effects' file (none: all of it),
    /// edited in `view`.
    pub fn edit_at(&mut self, path: &[&str], view: View, what: &str, at: f32, edit: impl FnOnce(&mut Value)) -> bool {
        let file = EFFECTS.to_string();
        let path = std::iter::once(file.as_str()).chain(path.iter().copied());
        self.edit_in(path.map(String::from).collect(), view, what, at, edit)
    }

    /// Have the last edit do this too, to the effects' file: one of it all.
    pub fn amend(&mut self, edit: impl FnOnce(&mut Value)) {
        let Some(step) = self.undo.last_mut() else { return };
        // (The step has it all as it was from now on.)
        let mut was = self.now.clone();
        if let Some(v) = at_path(&mut was, &step.path) {
            *v = std::mem::take(&mut step.was);
        }
        (step.path, step.was) = (Vec::new(), was);
        edit(&mut self.now[EFFECTS]);
        self.last = None;
    }

    /// The same of both files at once: `edit` gets the effects' and the weapons'.
    pub fn edit_both(&mut self, view: View, what: &str, at: f32, edit: impl FnOnce(&mut Value, &mut Value)) -> bool {
        self.edit_in(Vec::new(), view, what, at, |files| {
            if let Some([effects, weapons]) = files.as_array_mut().map(Vec::as_mut_slice) {
                edit(effects, weapons);
            }
        })
    }

    fn edit_in(&mut self, path: Vec<String>, view: View, what: &str, at: f32, edit: impl FnOnce(&mut Value)) -> bool {
        let Some(v) = at_path(&mut self.now, &path) else {
            return false;
        };
        let was = v.clone();
        edit(v);
        if *v == was {
            return false;
        }
        let what = what.to_owned();
        let goes_on = self
            .last
            .as_ref()
            .is_some_and(|(w, t)| *w == what && at - t <= ONE_EDIT);
        if !goes_on || self.undo.is_empty() {
            self.step(Step {
                path,
                view: Some(view),
                was,
            });
        }
        self.redo.clear();
        self.last = Some((what, at));
        true
    }

    fn step(&mut self, step: Step) {
        if self.undo.len() == MOST_STEPS {
            self.undo.remove(0);
        }
        self.undo.push(step);
    }

    /// Undo the last edit (`back`), or do the last one undone again: where it
    /// was made, or `Some(None)` where someone else wrote the file.
    pub fn go(&mut self, back: bool) -> Option<Option<View>> {
        self.last = None;
        let from = if back { &mut self.undo } else { &mut self.redo };
        let Step { path, view, was } = from.pop()?;
        let there = view.clone().map(|v| View {
            effect: v.then.filter(|_| !back).unwrap_or(v.effect),
            then: None,
            ..v
        });
        // (Steps go back in order: what one was of is there.)
        let was = std::mem::replace(at_path(&mut self.now, &path)?, was);
        let to = if back { &mut self.redo } else { &mut self.undo };
        to.push(Step { path, view, was });
        Some(there)
    }

    /// Take the last edit back as if it had not been.
    pub fn refuse(&mut self) {
        self.go(true);
        self.redo.pop();
    }

    pub fn can_go(&self, back: bool) -> bool {
        !if back { &self.undo } else { &self.redo }.is_empty()
    }

    /// The file `file` is `text` now, written by someone else. What was edited and
    /// not saved is an undo away.
    pub fn take(&mut self, file: usize, text: String) -> Result<(), String> {
        let new: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        let saved = new.clone();
        match self.now.as_array_mut() {
            Some(all) if all.len() == file => {
                all.push(new);
                self.files.push(File { text, saved });
                // (Steps of all the files are of as many as there were.)
                self.undo.clear();
                self.redo.clear();
                return Ok(());
            }
            _ => {}
        }
        if new != self.now[file] {
            let was = std::mem::replace(&mut self.now[file], new);
            self.step(Step {
                path: vec![file.to_string()],
                view: None,
                was,
            });
            self.redo.clear();
            self.last = None;
        }
        self.files[file] = File { text, saved };
        Ok(())
    }

    /// The file `file` is `text` now, which [`Self::text`] gave: edits since then
    /// go on.
    pub fn wrote(&mut self, file: usize, text: String) {
        let saved = serde_json::from_str(&text).unwrap_or_default();
        self.files[file] = File { text, saved };
    }

    /// Whether there is anything to save in the file `file`.
    pub fn unsaved(&self, file: usize) -> bool {
        self.files.get(file).is_some_and(|f| f.saved != self.now[file])
    }

    /// What the file `file` says on the disk.
    pub fn saved(&self, file: usize) -> &Value {
        self.files.get(file).map_or(&Value::Null, |f| &f.saved)
    }

    /// The text of the file `file` to save.
    pub fn text(&self, file: usize) -> String {
        patched(&self.files[file].text, &self.now[file])
    }
}

/// Where a value of a JSON text is, and what is in it.
struct Node<'a> {
    text: &'a str,
    start: usize,
    end: usize,
    /// Of an object or a list: each member's start (its name's, in an object),
    /// its name and its value.
    members: Vec<(usize, String, Node<'a>)>,
}

impl<'a> Node<'a> {
    /// The value of `text` (which is JSON) that starts at or after `at`.
    fn read(text: &'a str, at: usize) -> Self {
        let bytes = text.as_bytes();
        let skip = |mut i: usize, over: &[u8]| {
            while over.contains(&bytes[i]) {
                i += 1;
            }
            i
        };
        let string = |start: usize| {
            let mut i = start + 1;
            while bytes[i] != b'"' {
                i += if bytes[i] == b'\\' { 2 } else { 1 };
            }
            i + 1
        };
        const BLANK: &[u8] = b" \t\r\n";
        let start = skip(at, BLANK);
        let mut members = Vec::new();
        let end = match bytes[start] {
            b'"' => string(start),
            open @ (b'{' | b'[') => {
                let mut i = skip(start + 1, BLANK);
                while !b"}]".contains(&bytes[i]) {
                    let (from, mut name) = (i, String::new());
                    if open == b'{' {
                        let end = string(i);
                        name = serde_json::from_str(&text[i..end]).unwrap_or_default();
                        i = skip(end, b" \t\r\n:");
                    }
                    let value = Node::read(text, i);
                    i = skip(value.end, b" \t\r\n,");
                    members.push((from, name, value));
                }
                i + 1
            }
            _ => {
                let rest = &bytes[start..];
                start
                    + rest
                        .iter()
                        .position(|b| b",]} \t\r\n".contains(b))
                        .unwrap_or(rest.len())
            }
        };
        Self {
            text,
            start,
            end,
            members,
        }
    }

    fn value(&self) -> Value {
        serde_json::from_str(&self.text[self.start..self.end]).unwrap_or_default()
    }

    /// The members written as `parts`, between this one's brackets, set apart as
    /// they are here.
    fn around(&self, parts: Vec<String>) -> String {
        let (Some(first), Some(last)) = (self.members.first(), self.members.last()) else {
            let (open, close) = (&self.text[self.start..=self.start], &self.text[self.end - 1..self.end]);
            return format!("{open}{}{close}", parts.join(", "));
        };
        if parts.is_empty() {
            return format!(
                "{}{}",
                &self.text[self.start..=self.start],
                &self.text[self.end - 1..self.end]
            );
        }
        let (open, close) = (&self.text[self.start..first.0], &self.text[last.2.end..self.end]);
        let apart = match self.members.get(1) {
            Some(second) => self.text[first.2.end..second.0].to_owned(),
            None => match &open[1..] {
                "" => ", ".into(),
                blank => format!(",{blank}"),
            },
        };
        format!("{open}{}{close}", parts.join(&apart))
    }

    /// The blanks before what starts at `at`, where it is the first of its line.
    fn indent(&self, at: usize) -> Option<&'a str> {
        let line = &self.text[self.text[..at].rfind('\n')? + 1..at];
        line.bytes().all(|b| b == b' ').then_some(line)
    }

    /// The text of this one as it is to say `new`.
    fn patched(&self, new: &Value) -> String {
        let own = &self.text[self.start..self.end];
        let old = self.value();
        match (&old, new) {
            _ if old == *new => own.into(),
            (Value::Object(old), Value::Object(new)) => {
                let mut more: Vec<_> = new.iter().filter(|(k, _)| !old.contains_key(*k)).collect();
                more.sort_by_key(|(k, _)| order(k));
                let indent = self.members.first().and_then(|m| self.indent(m.0));
                let more = more.iter().map(|(k, v)| {
                    let v = indent.map_or_else(|| fresh(v), |indent| laid(v, indent));
                    format!("{}: {v}", Value::from(k.as_str()))
                });
                // Those that stay, each with what is before it here: a line may
                // have several.
                let (mut kept, mut before) = (String::new(), None);
                for (from, name, node) in &self.members {
                    if let Some(new) = new.get(name) {
                        if let (false, Some(before)) = (kept.is_empty(), before) {
                            kept += &self.text[before..*from];
                        }
                        kept += &self.text[*from..node.start];
                        kept += &node.patched(new);
                    }
                    before = Some(node.end);
                }
                let kept = (!kept.is_empty()).then_some(kept);
                self.around(kept.into_iter().chain(more).collect())
            }
            (Value::Array(old), Value::Array(new)) => {
                // Each from the one here that says the same, or else (as many
                // are left on both sides, in order) from one that is alike.
                let mut free: Vec<bool> = vec![true; old.len()];
                let mut from: Vec<Option<usize>> = vec![None; new.len()];
                for (n, from) in new.iter().zip(&mut from) {
                    *from = (0..old.len()).find(|k| free[*k] && old[*k] == *n);
                    if let Some(k) = *from {
                        free[k] = false;
                    }
                }
                for (n, from) in new.iter().zip(&mut from) {
                    if from.is_none() {
                        *from = (0..old.len()).find(|k| free[*k] && alike(&old[*k], n));
                        if let Some(k) = *from {
                            free[k] = false;
                        }
                    }
                }
                if old.is_empty() {
                    let line = &self.text[self.text[..self.start].rfind('\n').map_or(0, |n| n + 1)..];
                    return laid(
                        &Value::Array(new.clone()),
                        &line[..line.len() - line.trim_start_matches(' ').len()],
                    );
                }
                let indent = self.members.first().and_then(|m| self.indent(m.0));
                let parts = new.iter().zip(from).map(|(n, k)| match k {
                    Some(k) => self.members[k].2.patched(n),
                    None => indent.map_or_else(|| fresh(n), |indent| laid(n, indent)),
                });
                self.around(parts.collect())
            }
            _ => fresh(new),
        }
    }
}

/// Whether one may be the other after an edit.
fn alike(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Object(a), Value::Object(b)) => {
            let main = a.keys().find(|k| MAIN.contains(&k.as_str()));
            main.is_none_or(|k| {
                b.contains_key(k) && (!["piece", "particles", "picture"].contains(&k.as_str()) || a[k] == b[k])
            }) && a.get("name") == b.get("name")
        }
        (Value::Object(_), _) | (_, Value::Object(_)) => false,
        _ => true,
    }
}

/// What a layer is.
const MAIN: [&str; 10] = [
    "piece",
    "particles",
    "picture",
    "scar",
    "blast",
    "stain",
    "line",
    "fire",
    "burns",
    "engine",
];

/// The most letters of a line written anew, where there is a choice.
const WIDE: usize = 116;

/// `v` as [`fresh`] writes it, an object or a list of them that is too long for
/// one line on several, its own set in by `indent` and two.
fn laid(v: &Value, indent: &str) -> String {
    let one = fresh(v);
    if one.len() + indent.len() <= WIDE {
        return one;
    }
    let o = match v {
        Value::Object(o) => o,
        Value::Array(a) if a.iter().any(Value::is_object) => {
            let inner = format!("{indent}  ");
            let all = a.iter().map(|v| format!("{inner}{}", laid(v, &inner)));
            return format!("[\n{}\n{indent}]", all.collect::<Vec<_>>().join(",\n"));
        }
        _ => return one,
    };
    let mut all: Vec<_> = o.iter().collect();
    all.sort_by_key(|(k, _)| order(k));
    let inner = format!("{indent}  ");
    let mut lines: Vec<String> = Vec::new();
    for (k, v) in all {
        let part = format!("{}: {}", Value::from(k.as_str()), laid(v, &inner));
        match lines.last_mut() {
            Some(line) if !part.contains('\n') && line.len() + part.len() + 3 <= WIDE => {
                *line += ", ";
                *line += &part;
            }
            _ => lines.push(format!("{inner}{part}")),
        }
    }
    format!("{{\n{}\n{indent}}}", lines.join(",\n"))
}

/// Where a name goes among those written anew: what a layer is, how much of it,
/// then the rest.
fn order(key: &str) -> (usize, &str) {
    const NEXT: [&str; 11] = [
        "count", "rate", "duration", "scale", "scaled", "delay", "seed", "y", "on", "aim", "cone",
    ];
    /// Of a burst and what it is made of.
    const ENDS: [&str; 12] = [
        "like", "flare", "sprays", "vapors", "heat", "part", "colors", "nits", "of", "radius", "stretch", "core",
    ];
    let all = (["name", "sounds"].iter().chain(&MAIN).chain(&ENDS))
        .chain(&NEXT)
        .chain(&crate::effects::LOOK_KEYS);
    (all.clone().position(|k| *k == key).unwrap_or(all.count()), key)
}

/// A value on one line.
fn fresh(v: &Value) -> String {
    match v {
        Value::Object(o) => {
            let mut all: Vec<_> = o.iter().collect();
            all.sort_by_key(|(k, _)| order(k));
            let all = all
                .iter()
                .map(|(k, v)| format!("{}: {}", Value::from(k.as_str()), fresh(v)));
            format!("{{{}}}", all.collect::<Vec<_>>().join(", "))
        }
        Value::Array(a) => format!("[{}]", a.iter().map(fresh).collect::<Vec<_>>().join(", ")),
        v => v.to_string(),
    }
}

/// `text`, a JSON text, changed to say `new`: what says the same stays as it is
/// written.
pub fn patched(text: &str, new: &Value) -> String {
    let node = Node::read(text, 0);
    format!("{}{}{}", &text[..node.start], node.patched(new), &text[node.end..])
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn game() -> String {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../games/skirmish/content/");
        std::fs::read_to_string(format!("{dir}{}", crate::effects::FILE)).unwrap()
    }

    /// The lines of `a` that are not in `b`, in order, and the other way round.
    fn lines(a: &str, b: &str) -> (Vec<String>, Vec<String>) {
        let (a, b): (Vec<_>, Vec<_>) = (a.lines().collect(), b.lines().collect());
        let start = a.iter().zip(&b).take_while(|(a, b)| a == b).count();
        let most = a.len().min(b.len()) - start;
        let end = (a.iter().rev().zip(b.iter().rev()))
            .take(most)
            .take_while(|(a, b)| a == b);
        let end = end.count();
        let cut = |v: &[&str]| v[start..v.len() - end].iter().map(|l| l.trim().to_owned()).collect();
        (cut(&a), cut(&b))
    }

    #[test]
    fn saving_writes_only_what_changed() {
        let text = game();
        let mut d = Document::new(text.clone()).unwrap();
        assert_eq!((d.text(EFFECTS), d.unsaved(EFFECTS)), (text.clone(), false));
        assert!(
            d.edit("piece:shell_hit", "impact".into(), "count", 0.0, |l| l[0]["count"] =
                9.into())
        );
        assert_eq!(
            lines(&text, &d.text(EFFECTS)),
            (
                vec![r#""name": "fire", "picture": "puff", "count": 6, "size": [3, 6.6], "life": [0.35, 0.9],"#.into()],
                vec![r#""name": "fire", "picture": "puff", "count": 9, "size": [3, 6.6], "life": [0.35, 0.9],"#.into()]
            )
        );
        d.edit("piece:shell_hit", "impact".into(), "own", 0.0, |l| {
            l[0]["gravity"] = json!(-3.0);
            l[0]["life"] = json!([0.2, 0.5]);
        });
        let (_, new) = lines(&text, &d.text(EFFECTS));
        assert_eq!(
            new,
            [
                r#""name": "fire", "picture": "puff", "count": 9, "size": [3, 6.6], "life": [0.2, 0.5],"#,
                r#""speed": [1.8, 8.4], "up": 0.55, "spread": 1.8, "gravity": -3.0, "drag": 2, "gamut": "p3","#
            ]
        );
        // Through every kind of edit it says what the document does.
        d.edit("piece:shell_hit", "impact".into(), "copy", 0.0, |l| {
            l.push(json!({"picture": "smoke", "count": 3, "seed": 7}))
        });
        d.edit("piece:shell_hit", "impact".into(), "turn", 0.0, |l| l.swap(0, 2));
        d.edit("explosion", "explosion".into(), "less", 0.0, |l| drop(l.drain(1..3)));
        d.edit("explosion", "explosion".into(), "on", 0.0, |l| {
            l[1]["on"] = json!(["ground", "water"])
        });
        d.edit("laser_muzzle", "laser_muzzle".into(), "first", 0.0, |l| {
            l.push(json!({"scar": 1.0}))
        });
        d.edit("muzzle_flash", "muzzle_flash".into(), "none", 0.0, |l| l.clear());
        let new = d.text(EFFECTS);
        assert_eq!(serde_json::from_str::<Value>(&new).unwrap(), *d.now());
        assert!(new.contains(r#"{"picture": "smoke", "count": 3, "seed": 7}"#));
        // What it does not touch stays as written, the beams' long lines too.
        let head = text.find("\"effects\": [").unwrap();
        assert_eq!(new[..head], text[..head]);
        d.take(EFFECTS, new.clone()).unwrap();
        assert_eq!((d.text(EFFECTS), d.unsaved(EFFECTS)), (new, false));
    }

    #[test]
    fn a_burst_and_a_spark_keep_their_lines() {
        let text = game();
        let mut d = Document::new(text.clone()).unwrap();
        let view = View {
            effect: "laser_flash".into(),
            ..View::default()
        };
        let mut change = |path: &[&str], edit: &dyn Fn(&mut Value)| {
            assert!(d.edit_at(path, view.clone(), "", 0.0, edit));
            let changed = lines(&text, &d.text(EFFECTS));
            assert_eq!(serde_json::from_str::<Value>(&d.text(EFFECTS)).unwrap(), *d.now());
            d.go(true);
            changed
        };
        let burst = ["bursts", "blaster_impact"];
        let (was, is) = change(&burst, &|b| b["flare"]["corona"]["nits"] = json!(1700.0));
        assert_eq!((was.len(), is.len()), (1, 1), "{is:?}");
        let (was, is) = change(&["sparks", "fine"], &|s| s["gravity"] = json!(3.0));
        assert_eq!((was.len(), is.len()), (1, 1), "{is:?}");
        // One gone from within a line, one new.
        let (was, is) = change(&["bursts", "beam_impact"], &|b| {
            b["flare"].as_object_mut().unwrap().remove("waves");
        });
        assert_eq!((was.len(), is.len()), (1, 1), "{is:?}");
        let (was, is) = change(&["bursts", "beam_impact"], &|b| b["flare"]["amount"] = json!(0.5));
        assert_eq!((was.len(), is.len()), (1, 1), "{is:?}");
        // The first gone: the next is where it was.
        let (was, is) = change(&["bursts", "beam_impact"], &|b| {
            b["flare"].as_object_mut().unwrap().remove("radius");
        });
        assert_eq!((was.len(), is.len()), (1, 1), "{is:?}");
    }

    #[test]
    fn odd_texts_are_patched_too() {
        for (text, new) in [
            (
                " {\"a\\\"b\": [1,2 , 3], \"c\":{} }\n",
                json!({"a\"b": [1, 3], "c": {"d": null}}),
            ),
            ("[]", json!([1, {"b": "x, ]"}])),
            ("{ \"a\": \"]}\" }", json!({"b": true})),
            ("[[1.0], {\"a\": 1}]", json!([[2.5, 1.0]])),
            ("3", json!([1])),
        ] {
            let out = patched(text, &new);
            assert_eq!(serde_json::from_str::<Value>(&out).unwrap(), new, "{text} to {out}");
        }
    }

    #[test]
    fn edits_go_back_and_forth() {
        let mut d = Document::new(game()).unwrap();
        let count = |d: &Document| d.layers("piece:shell_hit")[0]["count"].clone();
        // A lever on its way is one edit; the next lever another.
        for (at, n) in [(1.0, 7), (1.1, 8), (1.2, 9)] {
            d.edit("piece:shell_hit", "impact".into(), "0 count", at, |l| {
                l[0]["count"] = n.into()
            });
        }
        d.edit("piece:shell_hit", "impact".into(), "0 scale", 1.3, |l| {
            l[0]["scale"] = 0.5.into()
        });
        assert!(
            !d.edit("piece:shell_hit", "impact".into(), "0 scale", 1.3, |l| l[0]["scale"] =
                0.5.into())
        );
        let there = View {
            effect: "impact".into(),
            ..View::default()
        };
        assert_eq!(d.go(true), Some(Some(there)));
        assert_eq!(count(&d), 9);
        d.go(true);
        assert_eq!(
            (count(&d), d.unsaved(EFFECTS), d.can_go(true)),
            (6.into(), false, false)
        );
        assert_eq!(d.go(true), None);
        d.go(false);
        assert_eq!(count(&d), 9);
        // The file changed under it: what was not saved is an undo away.
        let theirs = game().replace("\"life\": 1.5", "\"life\": 1.25");
        d.take(EFFECTS, theirs.clone()).unwrap();
        assert_eq!(
            (count(&d), d.unsaved(EFFECTS), d.can_go(false)),
            (6.into(), false, false)
        );
        assert_eq!(d.go(true), Some(None));
        assert_eq!((count(&d), d.unsaved(EFFECTS)), (9.into(), true));
        d.go(false);
        assert_eq!(d.text(EFFECTS), theirs);
        // One that is refused leaves no trace.
        d.edit("piece:shell_hit", "impact".into(), "bad", 9.0, |l| l.clear());
        d.refuse();
        assert_eq!((count(&d), d.can_go(false)), (6.into(), false));
    }

    #[test]
    fn both_files_go_back_as_one_edit() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../games/skirmish/content/");
        let weapons = std::fs::read_to_string(format!("{dir}data/weapons.json")).unwrap();
        let mut d = Document::new(game()).unwrap();
        assert!(d.weapons().is_null());
        d.take(WEAPONS, weapons.clone()).unwrap();
        let view = View {
            effect: "impact".into(),
            then: Some("new".into()),
            end: None,
        };
        let hit = ["weapons", "heavy_gun", "explosion", "effect", "ground"].map(String::from);
        assert!(d.edit_both(view, "own", 0.0, |effects, weapons| {
            effects["effects"]
                .as_array_mut()
                .unwrap()
                .push(json!({"name": "new", "layers": []}));
            *at_path(weapons, &hit).unwrap() = "new".into();
        }));
        assert_eq!((d.unsaved(EFFECTS), d.unsaved(WEAPONS)), (true, true));
        let (was, is) = lines(&weapons, &d.text(WEAPONS));
        assert_eq!((was.len(), is.len()), (1, 1), "{is:?}");
        assert_eq!(d.go(true).unwrap().unwrap().effect, "impact");
        assert_eq!((d.text(EFFECTS), d.text(WEAPONS)), (game(), weapons));
        assert_eq!(d.go(false).unwrap().unwrap().effect, "new");
        assert!(d.unsaved(WEAPONS));
    }

    #[test]
    fn a_piece_is_written_a_layer_a_line_or_more() {
        let mut d = Document::new(game()).unwrap();
        let layer = |n: u32| {
            json!({"picture": "smoke", "count": n, "color_start": [0.1, 0.1, 0.1, 1.0],
                "color_end": [0.3, 0.3, 0.3, 0.0], "life": [1.0, 2.0], "size": [1.0, 4.0], "spin": [-20.0, 20.0]})
        };
        d.edit_at(&[], View::default(), "new", 0.0, |f| {
            f["pieces"] = json!({"burst": {"layers": []}});
        });
        d.take(EFFECTS, d.text(EFFECTS)).unwrap();
        for n in 1..4 {
            assert!(d.edit("piece:burst", "piece:burst".into(), "add", n as f32 * 9.0, |l| {
                l.push(layer(n))
            }));
            let text = d.text(EFFECTS);
            assert_eq!(serde_json::from_str::<Value>(&text).unwrap(), *d.now());
            let mut new = text.lines().filter(|l| l.contains("\"picture\""));
            assert!(new.all(|l| l.len() <= WIDE + 2), "{text}");
            if n == 2 {
                d.take(EFFECTS, text).unwrap();
            }
        }
        assert_eq!(d.layers("piece:burst").len(), 3);
    }
}
