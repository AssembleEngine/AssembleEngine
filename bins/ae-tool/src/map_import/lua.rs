//! A Recoil map's Lua tables (`mapinfo.lua`, the feature placer's lists)
//! read as data. Nothing is run, so what a file computes is not seen: a
//! value that is a call or a sum is as if it were not there.

use std::collections::BTreeMap;

/// Most tables inside each other.
const DEPTH: u32 = 64;

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Number(f64),
    Text(String),
    Bool(bool),
    Table(Table),
}

/// A table. Its names are in lower case, as Recoil reads them, and its
/// numbers in decimal (a list's from "1").
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Table(pub BTreeMap<String, Value>);

impl Table {
    /// The value at `path`, names between dots.
    pub fn get(&self, path: &str) -> Option<&Value> {
        let (first, rest) = match path.split_once('.') {
            Some((first, rest)) => (first, Some(rest)),
            None => (path, None),
        };
        match (self.0.get(first)?, rest) {
            (v, None) => Some(v),
            (Value::Table(t), Some(rest)) => t.get(rest),
            _ => None,
        }
    }

    pub fn number(&self, path: &str) -> Option<f64> {
        match self.get(path)? {
            Value::Number(n) => Some(*n),
            _ => None,
        }
    }

    pub fn text(&self, path: &str) -> Option<&str> {
        match self.get(path)? {
            Value::Text(s) => Some(s),
            _ => None,
        }
    }

    pub fn table(&self, path: &str) -> Option<&Table> {
        match self.get(path)? {
            Value::Table(t) => Some(t),
            _ => None,
        }
    }

    /// Lua's truth, but for numbers also not 0 (both are written for flags).
    pub fn flag(&self, path: &str) -> bool {
        match self.get(path) {
            Some(Value::Bool(b)) => *b,
            Some(Value::Number(n)) => *n != 0.0,
            _ => false,
        }
    }

    /// The list part, in order.
    pub fn list(&self) -> impl Iterator<Item = &Value> {
        (1..).map_while(|i: u32| self.0.get(&i.to_string()))
    }

    /// The values at whole numbers, in their order.
    pub fn numbered(&self) -> Vec<(i64, &Value)> {
        let mut all: Vec<(i64, &Value)> = (self.0.iter())
            .filter_map(|(k, v)| Some((k.parse().ok()?, v)))
            .collect();
        all.sort_by_key(|e| e.0);
        all
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Token {
    Name(String),
    Number(f64),
    Text(String),
    Mark(char),
}

fn tokens(source: &[u8]) -> Vec<Token> {
    // Latin-1: a byte a character, and no file is refused.
    let s: Vec<char> = source.iter().map(|&b| b as char).collect();
    let mut out = Vec::new();
    let mut i = 0;
    let at = |i: usize| s.get(i).copied().unwrap_or('\0');
    // What `[[` opens at `i` ends after this.
    let long = |i: usize| {
        (i + 2..s.len())
            .find(|&j| at(j) == ']' && at(j + 1) == ']')
            .unwrap_or(s.len())
    };
    while i < s.len() {
        let c = s[i];
        if c.is_whitespace() {
            i += 1;
        } else if c == '-' && at(i + 1) == '-' {
            i = match (at(i + 2), at(i + 3)) {
                ('[', '[') => long(i + 2) + 2,
                _ => (i..s.len()).find(|&j| s[j] == '\n').unwrap_or(s.len()),
            };
        } else if c == '[' && at(i + 1) == '[' {
            let end = long(i);
            out.push(Token::Text(s[i + 2..end.max(i + 2).min(s.len())].iter().collect()));
            i = end + 2;
        } else if c == '"' || c == '\'' {
            let mut text = String::new();
            i += 1;
            while i < s.len() && s[i] != c {
                i += (s[i] == '\\') as usize;
                text.push(at(i));
                i += 1;
            }
            out.push(Token::Text(text));
            i += 1;
        } else if c.is_ascii_digit() || (c == '.' && at(i + 1).is_ascii_digit()) {
            let start = i;
            let hex = c == '0' && matches!(at(i + 1), 'x' | 'X');
            i += if hex { 2 } else { 1 };
            while at(i).is_ascii_alphanumeric()
                || at(i) == '.'
                || (!hex && matches!(at(i), '+' | '-') && matches!(at(i - 1), 'e' | 'E'))
            {
                i += 1;
            }
            let text: String = s[start..i].iter().collect();
            let number = match hex {
                true => u64::from_str_radix(&text[2..], 16).ok().map(|n| n as f64),
                false => text.parse().ok(),
            };
            out.push(number.map_or(Token::Mark('?'), Token::Number));
        } else if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            while at(i).is_ascii_alphanumeric() || at(i) == '_' {
                i += 1;
            }
            out.push(Token::Name(s[start..i].iter().collect()));
        } else {
            out.push(Token::Mark(c));
            i += 1;
        }
    }
    out
}

struct Reader {
    tokens: Vec<Token>,
    at: usize,
}

impl Reader {
    fn is(&self, ahead: usize, mark: char) -> bool {
        self.tokens.get(self.at + ahead) == Some(&Token::Mark(mark))
    }

    /// A value, up to the `,`, `;` or `}` after it.
    fn value(&mut self, depth: u32) -> Option<Value> {
        let negative = self.is(0, '-') && matches!(self.tokens.get(self.at + 1), Some(Token::Number(_)));
        self.at += negative as usize;
        let mut v = match self.tokens.get(self.at)? {
            Token::Number(n) => Some(Value::Number(if negative { -n } else { *n })),
            Token::Text(s) => Some(Value::Text(s.clone())),
            Token::Name(n) if n == "true" || n == "false" => Some(Value::Bool(n == "true")),
            Token::Mark('{') if depth < DEPTH => Some(Value::Table(self.table(depth + 1))),
            _ => None,
        };
        // (A table has read its own end.)
        self.at += (v.is_some() && !matches!(v, Some(Value::Table(_)))) as usize;
        let mut open = 0u32;
        while let Some(t) = self.tokens.get(self.at) {
            match t {
                Token::Mark(',' | ';' | '}') if open == 0 => break,
                Token::Mark('(' | '{' | '[') => open += 1,
                Token::Mark(')' | '}' | ']') => open = open.saturating_sub(1),
                _ => {}
            }
            v = None;
            self.at += 1;
        }
        v
    }

    /// The table that opens here.
    fn table(&mut self, depth: u32) -> Table {
        let mut out = Table::default();
        let mut next = 1u32;
        self.at += 1;
        while self.at < self.tokens.len() && !self.is(0, '}') {
            if self.is(0, ',') || self.is(0, ';') {
                self.at += 1;
                continue;
            }
            let key = match (&self.tokens[self.at], self.tokens.get(self.at + 1)) {
                (Token::Name(n), Some(Token::Mark('='))) if !self.is(2, '=') => Some((n.to_lowercase(), 2)),
                (Token::Mark('['), Some(k)) if self.is(2, ']') && self.is(3, '=') => match k {
                    Token::Number(n) => Some((n.to_string(), 4)),
                    Token::Text(s) => Some((s.to_lowercase(), 4)),
                    _ => None,
                },
                _ => None,
            };
            let key = match key {
                Some((key, skip)) => {
                    self.at += skip;
                    key
                }
                None => {
                    next += 1;
                    (next - 1).to_string()
                }
            };
            let before = self.at;
            if let Some(v) = self.value(depth) {
                out.0.insert(key, v);
            }
            if self.at == before && !self.is(0, '}') && !self.is(0, ',') && !self.is(0, ';') {
                self.at += 1;
            }
        }
        self.at += 1;
        out
    }
}

/// The table that `source` gives to `name`, or else the one it returns.
pub fn read(source: &[u8], name: &str) -> Option<Table> {
    let mut r = Reader {
        tokens: tokens(source),
        at: 0,
    };
    let named =
        |w: &[Token]| matches!(w, [Token::Name(n), Token::Mark('='), Token::Mark('{')] if n.eq_ignore_ascii_case(name));
    let returned = |w: &[Token]| matches!(w, [Token::Name(n), Token::Mark('{')] if n == "return");
    r.at = match r.tokens.windows(3).position(named) {
        Some(at) => at + 2,
        None => r.tokens.windows(2).position(returned)? + 1,
    };
    Some(r.table(0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mapinfo_is_read_without_running_it() {
        let t = read(
            br#"
            -- a comment = { 1 }
            --[[ another,
            local mapinfo = { name = "wrong" } ]]
            local mapinfo = {
                name = "Two \"Hills\"", voidWater = false, ["Author"] = 'me';
                smf = { minHeight = -12.5, maxheight = 1e2, smtFileName0 = [[maps/a.smt]], },
                computed = 3 * 4, called = f({ 1, 2 }, "x"), after = 0x10,
                teams = { [0] = { startPos = { x = 10, z = 20 } }, [10] = { startPos = { x = 1, z = 2 } }, [2] = {} },
                list = { 1, 2; 3, },
            }
            return mapinfo"#,
            "mapinfo",
        )
        .unwrap();
        assert_eq!(t.text("name"), Some("Two \"Hills\""));
        assert_eq!(t.text("author"), Some("me"));
        assert!(!t.flag("voidwater"));
        assert_eq!(
            (t.number("smf.minheight"), t.number("smf.maxheight")),
            (Some(-12.5), Some(100.0))
        );
        assert_eq!(t.text("smf.smtfilename0"), Some("maps/a.smt"));
        assert_eq!(
            (t.get("computed"), t.get("called")),
            (None, None),
            "not run, so not seen"
        );
        assert_eq!(t.number("after"), Some(16.0), "and what comes after is");
        assert_eq!(t.number("teams.0.startpos.z"), Some(20.0));
        let order: Vec<i64> = t.table("teams").unwrap().numbered().iter().map(|e| e.0).collect();
        assert_eq!(order, [0, 2, 10]);
        let list: Vec<&Value> = t.table("list").unwrap().list().collect();
        assert_eq!(list, [&Value::Number(1.0), &Value::Number(2.0), &Value::Number(3.0)]);
    }

    #[test]
    fn broken_files_end() {
        for source in [
            "return {",
            "return { a = ",
            "return { ) } ]",
            "return { [[",
            "return { \"",
            "return {{{{",
            "x = {1e, ..5}",
        ] {
            read(source.as_bytes(), "x");
        }
        read("return ".repeat(3).as_bytes(), "x");
        read(format!("return {}", "{".repeat(100_000)).as_bytes(), "x").unwrap();
        assert_eq!(read(b"local a = 1", "x"), None);
    }
}
