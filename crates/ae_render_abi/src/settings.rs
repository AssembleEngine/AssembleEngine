//! The settings a client module declares (`ae_render_sdk::settings!`), in the
//! custom section [`SECTION`] of its WASM: the client reads them without
//! running the module, so that a menu can list them before there is a match.
//!
//! The section is text, a line for each setting, its fields apart by tabs:
//! key, label, place (`Tab/Section/Subsection`, the last two may be left
//! out), help, kind, default, and what the kind has:
//!
//! | Kind | Then |
//! |---|---|
//! | `switch` | nothing; its values are `true` and `false` |
//! | `number`, `whole` | least, most, step, unit |
//! | `choice` | for each value: the value, its label |
//!
//! A kind with [`AT_ONCE`] after it takes effect in a running match.

/// The name of the section.
pub const SECTION: &str = "ae.settings";
/// What follows the kind of a setting that takes effect at once.
pub const AT_ONCE: &str = " at_once";

#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    Switch,
    Number {
        whole: bool,
        min: f64,
        max: f64,
        step: f64,
        unit: String,
    },
    /// The values with their labels.
    Choice(Vec<(String, String)>),
}

/// A setting as its module declares it.
#[derive(Clone, Debug, PartialEq)]
pub struct Declared {
    /// Its key among the render settings (`--set KEY=VALUE`).
    pub key: String,
    pub label: String,
    /// `Tab/Section/Subsection`.
    pub place: String,
    pub help: String,
    pub kind: Kind,
    pub default: String,
    /// Its UI half takes another value in a running match.
    pub at_once: bool,
}

impl Declared {
    fn parse(line: &str) -> Option<Self> {
        let mut fields = line.split('\t').map(|f| f.trim().to_string());
        let (key, label, place, help) = (fields.next()?, fields.next()?, fields.next()?, fields.next()?);
        let (kind, default) = (fields.next()?, fields.next()?);
        let rest: Vec<String> = fields.collect();
        let (kind, at_once) = match kind.strip_suffix(AT_ONCE) {
            Some(kind) => (kind, true),
            None => (kind.as_str(), false),
        };
        let kind = match (kind, rest.as_slice()) {
            ("switch", []) => Kind::Switch,
            ("number" | "whole", [min, max, step, unit]) => Kind::Number {
                whole: kind == "whole",
                min: min.parse().ok()?,
                max: max.parse().ok()?,
                step: step.parse().ok()?,
                unit: unit.clone(),
            },
            ("choice", of) if !of.is_empty() && of.len().is_multiple_of(2) => {
                Kind::Choice(of.chunks(2).map(|c| (c[0].clone(), c[1].clone())).collect())
            }
            _ => return None,
        };
        // (A default is written as a value is: 16, not 16.0.)
        let default = match kind {
            Kind::Number { .. } => default.parse::<f64>().ok()?.to_string(),
            _ => default,
        };
        let declared = Self {
            key,
            label,
            place,
            help,
            kind,
            default,
            at_once,
        };
        let named = [&declared.key, &declared.label, &declared.place, &declared.help];
        (named.iter().all(|s| !s.is_empty()) && declared.takes(&declared.default)).then_some(declared)
    }

    /// Whether `value` is one of its values.
    pub fn takes(&self, value: &str) -> bool {
        match &self.kind {
            Kind::Switch => switch(value).is_some(),
            Kind::Number { whole, min, max, .. } => value
                .parse::<f64>()
                .is_ok_and(|v| (*min..=*max).contains(&v) && (!whole || v.fract() == 0.0)),
            Kind::Choice(of) => of.iter().any(|(v, _)| v == value),
        }
    }
}

/// What a switch's value says: `1` and `0`, or `true` and `false`.
pub fn switch(value: &str) -> Option<bool> {
    match value {
        "1" | "true" => Some(true),
        "0" | "false" => Some(false),
        _ => None,
    }
}

/// The settings of a section's bytes, or the line that is none.
pub fn parse(section: &[u8]) -> Result<Vec<Declared>, String> {
    let text = core::str::from_utf8(section).map_err(|e| e.to_string())?;
    text.lines()
        .map(|line| Declared::parse(line).ok_or_else(|| format!("{line:?} declares no setting")))
        .collect()
}
