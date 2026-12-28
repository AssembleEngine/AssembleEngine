//! What happens at the ends of the lasers (`bursts` of the effects' file), as
//! the effect editor changes it ([`crate::stage`]): the parts one is made of,
//! and what an edit of a part does to its entry in the file.
//!
//! An entry with a `like` has only what is its own ([`crate::effects`] lays it
//! over the other's): objects key by key, lists whole. An edit keeps to that:
//! what is as the other has it goes from the entry again.

use crate::effects::look;
use crate::knobs::Of;
use serde_json::{Value, json};

/// A part of a burst: its place in the lists of the whole burst.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Flare,
    Spray(usize),
    Vapor(usize),
    Heat,
}

impl Part {
    pub fn of(self) -> Of {
        match self {
            Self::Flare => Of::Flare,
            Self::Spray(_) => Of::Spray,
            Self::Vapor(_) => Of::Vapor,
            Self::Heat => Of::Heat,
        }
    }

    /// The list of the burst it is in, and its place there.
    fn listed(self) -> Option<(&'static str, usize)> {
        match self {
            Self::Spray(k) => Some(("sprays", k)),
            Self::Vapor(k) => Some(("vapors", k)),
            _ => None,
        }
    }
}

/// A burst of the file: its own entry, what it is like, and the two together.
pub struct Burst {
    own: Value,
    base: Option<Value>,
    whole: Value,
}

/// The burst `name` of `file` with all that it is like laid under it.
pub fn whole(file: &Value, name: &str) -> Option<Value> {
    look(&|n| file["bursts"].get(n), name, 0).ok()
}

/// What the burst `name` is like.
pub fn like<'a>(file: &'a Value, name: &str) -> Option<&'a str> {
    file["bursts"][name]["like"].as_str()
}

/// The bursts of `file` that are like `name`, and those like them.
pub fn builds_on(file: &Value, name: &str) -> Vec<String> {
    let all = file["bursts"].as_object().into_iter().flat_map(|b| b.keys());
    all.filter(|n| {
        let mut of = like(file, n);
        // (A ring of them is refused: this ends all the same.)
        for _ in 0..8 {
            match of {
                Some(o) if o == name => return true,
                Some(o) => of = like(file, o),
                None => return false,
            }
        }
        false
    })
    .cloned()
    .collect()
}

/// The bursts of `file` that send off the spark `spark`.
pub fn sends(file: &Value, spark: &str) -> Vec<String> {
    let all = file["bursts"].as_object().into_iter().flat_map(|b| b.keys());
    let has = |n: &&String| {
        let b = whole(file, n).unwrap_or_default();
        let mut sprays = b["sprays"].as_array().into_iter().flatten();
        sprays.any(|s| s["of"] == spark)
    };
    all.filter(has).cloned().collect()
}

/// `name`, or with a number that no entry of `all` has.
pub fn unused(all: &Value, name: &str) -> String {
    let free = |n: &String| all.get(n).is_none();
    let more = (2..).map(|k| format!("{name}_{k}"));
    std::iter::once(name.to_owned())
        .chain(more)
        .find(free)
        .expect("there is always another")
}

impl Burst {
    pub fn read(file: &Value, name: &str) -> Option<Self> {
        Some(Self {
            own: file["bursts"].get(name)?.clone(),
            base: like(file, name).and_then(|n| whole(file, n)),
            whole: whole(file, name)?,
        })
    }

    pub fn parts(&self) -> Vec<Part> {
        let n = |key: &str| self.whole[key].as_array().map_or(0, Vec::len);
        let mut all = vec![Part::Flare];
        all.extend((0..n("sprays")).map(Part::Spray));
        all.extend((0..n("vapors")).map(Part::Vapor));
        all.extend(self.whole["heat"].is_object().then_some(Part::Heat));
        all
    }

    /// `part` in a few words, of a beam that stays on (`held`) or a shot.
    pub fn describe(&self, part: Part, held: bool) -> String {
        let Some((key, k)) = part.listed() else {
            return if part == Part::Flare { "glow" } else { "burn mark" }.into();
        };
        let v = &self.whole[key][k];
        let of = v["of"].as_str().unwrap_or("?").replace('_', " ");
        let mut text = format!("{} ({of})", if key == "sprays" { "sparks" } else { "vapour" });
        let many = |key: &str| v[key].as_f64().unwrap_or(0.0);
        text += &match held {
            true => format!(" · {} a second", many("rate")),
            false => format!(" · {}", many("count")),
        };
        if let Some(on) = v["on"].as_array() {
            let on: Vec<_> = on.iter().filter_map(|s| s.as_str()).collect();
            text += &format!(" · {}", on.join(", "));
        }
        text
    }

    /// What the panel edits of `part`, and what that is of where it says
    /// nothing. A spray has its spark's values (`spark`) with it.
    pub fn edited(&self, part: Part, file: &Value) -> (Value, Option<Value>) {
        match part.listed() {
            Some((key, k)) => {
                let mut v = self.whole[key][k].clone();
                if let (Part::Spray(_), Some(of)) = (part, v["of"].as_str()) {
                    v["spark"] = file["sparks"][of].clone();
                }
                (v, None)
            }
            None => {
                let key = if part == Part::Flare { "flare" } else { "heat" };
                let own = self.own.get(key).filter(|v| v.is_object());
                let base = self.base.as_ref().map(|b| b[key].clone());
                (own.cloned().unwrap_or(json!({})), base.filter(Value::is_object))
            }
        }
    }

    /// Whether it says itself what is in the list of `part`; `None`: that is
    /// no list's, or there is nothing it could be like.
    pub fn own_list(&self, part: Part) -> Option<bool> {
        let (key, _) = part.listed()?;
        self.base.as_ref()?.get(key)?;
        Some(self.own.get(key).is_some())
    }

    /// Its entry with `key` as `v`: nothing where the one it is like has that.
    fn say(&self, key: &str, v: Value) -> Value {
        let mut own = self.own.clone();
        let base = self.base.as_ref().map_or(&Value::Null, |b| &b[key]);
        let nothing = match &v {
            Value::Object(v) => v.is_empty(),
            Value::Array(v) => v.is_empty() && base.is_null(),
            v => v.is_null() && base.is_null(),
        };
        match nothing || v == *base {
            true => drop(own.as_object_mut().map(|o| o.remove(key))),
            false => own[key] = v,
        }
        own
    }

    /// Its entry with `part` as `v` (of [`Self::edited`], without the spark).
    pub fn with(&self, part: Part, v: Value) -> Value {
        match part.listed() {
            Some((key, k)) => {
                let mut list = self.whole[key].clone();
                list[k] = v;
                self.say(key, list)
            }
            None if part == Part::Flare => self.say("flare", v),
            None => self.say("heat", v),
        }
    }

    /// Its entry with the list of `part` as the one it is like has it.
    pub fn without_list(&self, part: Part) -> Option<Value> {
        let (key, _) = part.listed()?;
        Some(self.say(key, self.base.as_ref()?[key].clone()))
    }

    /// Its entry with `v` one more in the list `key`, at `at`.
    fn insert(&self, key: &str, at: usize, v: Value) -> Value {
        let mut list = self.whole[key].as_array().cloned().unwrap_or_default();
        list.insert(at.min(list.len()), v);
        self.say(key, list.into())
    }

    /// Its entry with one more part, `what` of [`more`], and which that is.
    pub fn add(&self, what: &str, after: Part) -> Option<(Value, Part)> {
        let next = |of: &str| match after.listed() {
            Some((key, k)) if key == of => k + 1,
            _ => self.whole[of].as_array().map_or(0, Vec::len),
        };
        if what == MARK {
            if self.whole["heat"].is_object() {
                return None;
            }
            let base = self.base.as_ref().map_or(&Value::Null, |b| &b["heat"]);
            let mut own = self.own.clone();
            match base.is_object() {
                // (Its `null` hid the other's.)
                true => drop(own.as_object_mut()?.remove("heat")),
                false => own["heat"] = json!({"radius": 0.9, "shot": 0.7, "rate": 0.6, "cools": 1.5, "stays": 6.0}),
            }
            return Some((own, Part::Heat));
        }
        if let Some(of) = what.strip_suffix(SPARKS) {
            let k = next("sprays");
            let v = json!({"of": of, "count": 6, "rate": 60.0});
            return Some((self.insert("sprays", k, v), Part::Spray(k)));
        }
        let (of, k) = (what.strip_suffix(VAPOR)?, next("vapors"));
        let v = json!({"of": of, "count": 2, "rate": 14.0, "scale": 0.7});
        Some((self.insert("vapors", k, v), Part::Vapor(k)))
    }

    /// Its entry with `part` twice, and which the new one is.
    pub fn twice(&self, part: Part) -> Option<(Value, Part)> {
        let (key, k) = part.listed()?;
        let new = match part {
            Part::Spray(k) => Part::Spray(k + 1),
            _ => Part::Vapor(k + 1),
        };
        Some((self.insert(key, k + 1, self.whole[key][k].clone()), new))
    }

    /// Its entry without `part`. (The glow is always there.)
    pub fn remove(&self, part: Part) -> Option<Value> {
        if part == Part::Heat {
            return Some(self.say("heat", Value::Null));
        }
        let (key, k) = part.listed()?;
        let mut list = self.whole[key].as_array()?.clone();
        list.remove(k);
        Some(self.say(key, list.into()))
    }
}

/// The names of what can be added: a spark's or a particle kind's with one of
/// these after it, and the mark.
const SPARKS: &str = " sparks";
const VAPOR: &str = " vapour";
const MARK: &str = "burn mark";

/// What can be added to a burst.
pub fn more(sparks: &[String], kinds: &[String]) -> Vec<String> {
    let sparks = sparks.iter().map(|n| format!("{n}{SPARKS}"));
    let kinds = kinds.iter().map(|n| format!("{n}{VAPOR}"));
    sparks.chain([MARK.to_owned()]).chain(kinds).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn game() -> Value {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../games/skirmish/content/");
        serde_json::from_slice(&std::fs::read(format!("{dir}{}", crate::effects::FILE)).unwrap()).unwrap()
    }

    #[test]
    fn a_burst_says_only_what_the_one_it_is_like_does_not() {
        let mut file = game();
        file["bursts"]["steady_impact"] = json!({
            "like": "beam_impact",
            "flare": {"hot": [0.25, 0.9, 0.2]},
            "sprays": file["bursts"]["beam_impact"]["sprays"],
        });
        file["bursts"]["steady_impact"]["sprays"][5]["count"] = json!(6);
        let b = Burst::read(&file, "steady_impact").unwrap();
        let parts = b.parts();
        assert_eq!((parts.len(), parts[0], parts[9]), (10, Part::Flare, Part::Heat));
        // Nothing changed: nothing is written, or goes.
        for part in &parts {
            let (mut v, _) = b.edited(*part, &file);
            v.as_object_mut().unwrap().remove("spark");
            assert_eq!(b.with(*part, v), b.own, "{part:?}");
        }
        // Its own sprays, the other's vapours: a list is one's own whole.
        assert_eq!(b.own_list(Part::Spray(0)), Some(true));
        assert_eq!(b.own_list(Part::Vapor(0)), Some(false));
        let less = b.remove(Part::Vapor(1)).unwrap();
        assert_eq!(less["vapors"].as_array().unwrap().len(), 1);
        assert!(b.without_list(Part::Spray(0)).unwrap().get("sprays").is_none());
        // The mark is hidden, and comes back as it was.
        file["bursts"]["steady_impact"] = b.remove(Part::Heat).unwrap();
        assert!(file["bursts"]["steady_impact"]["heat"].is_null());
        let bare = Burst::read(&file, "steady_impact").unwrap();
        assert_eq!(bare.parts().len(), 9);
        let (back, part) = bare.add(MARK, Part::Flare).unwrap();
        assert_eq!((back, part), (b.own.clone(), Part::Heat));
        assert!(b.add(MARK, Part::Flare).is_none() && b.remove(Part::Flare).is_none());
    }

    #[test]
    fn who_shares_a_burst_and_a_spark_is_known() {
        let file = game();
        assert_eq!(
            builds_on(&file, "blaster_impact"),
            ["beam_impact", "laser_touch", "steady_impact"]
        );
        assert_eq!(builds_on(&file, "beam_impact"), ["laser_touch", "steady_impact"]);
        assert!(builds_on(&file, "steady_impact").is_empty());
        assert_eq!(sends(&file, "blue_shreds"), ["beam_impact", "beam_muzzle"]);
        assert_eq!(sends(&file, "streaks"), ["beam_impact", "blaster_impact"]);
        assert_eq!(unused(&file["bursts"], "a"), "a");
        assert_eq!(unused(&file["bursts"], "beam_impact"), "beam_impact_2");
    }
}
