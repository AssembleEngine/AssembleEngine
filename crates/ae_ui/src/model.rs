//! Data model values owned by Rust. RmlUi reaches them through the node
//! callbacks below, resolving each access from a bound top-level variable.

use ae_ui_sdk::{Declaration, Type, Value};
use anyhow::{Context as _, Result, bail, ensure};
use std::collections::BTreeMap;
use std::ffi::c_void;

const MAX_MODELS: usize = 32;
const MAX_FIELDS: usize = 256;
const MAX_EVENTS: usize = 256;
const MAX_DEPTH: usize = 8;
const MAX_LIST: usize = 4096;
const MAX_TEXT: usize = 64 * 1024;
/// Names RmlUi reserves in data expressions.
const RESERVED: [&str; 7] = ["it", "it_index", "ev", "true", "false", "size", "literal"];

pub(crate) struct Model {
    pub name: String,
    pub native: u32,
    /// Sorted by name. Each root node keeps its address for RmlUi's binding.
    pub fields: Vec<(String, Box<Node>)>,
    pub events: Vec<String>,
}

pub(crate) struct Node {
    ty: Type,
    value: Data,
    /// Where a two-way binding reports a change: model and root field.
    model: u32,
    root: u32,
}

enum Data {
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(String),
    List(Vec<Node>),
    Struct(BTreeMap<String, Box<Node>>),
}

/// Native callbacks queue here; [`crate::Context`] turns them into events.
#[derive(Default)]
pub(crate) struct Inbox {
    pub pending: Vec<Pending>,
    /// Whether arguments go to the last queued UI event.
    collecting: bool,
}

pub(crate) enum Pending {
    Ui {
        model: u32,
        event: u32,
        document: String,
        args: Vec<Value>,
    },
    Changed {
        model: u32,
        root: u32,
    },
}

const MAX_PENDING: usize = 4096;

pub(crate) fn validate(declaration: &Declaration) -> Result<()> {
    ensure!(declaration.models.len() <= MAX_MODELS, "too many UI data models");
    let mut names = std::collections::BTreeSet::new();
    for model in &declaration.models {
        name(&model.name).context("UI data model name")?;
        ensure!(names.insert(&model.name), "duplicate UI data model {:?}", model.name);
        ensure!(
            model.fields.len() <= MAX_FIELDS && model.events.len() <= MAX_EVENTS,
            "UI data model {:?} declares too many fields or events",
            model.name
        );
        for (field, ty) in &model.fields {
            name(field).with_context(|| format!("field of UI data model {:?}", model.name))?;
            check_type(ty, 0).with_context(|| format!("type of {}.{field}", model.name))?;
        }
        let mut events = std::collections::BTreeSet::new();
        for event in &model.events {
            name(event).with_context(|| format!("event of UI data model {:?}", model.name))?;
            ensure!(
                !model.fields.contains_key(event) && events.insert(event),
                "UI event {:?} repeats a field or event name",
                event
            );
        }
    }
    Ok(())
}

fn name(name: &str) -> Result<()> {
    let mut chars = name.chars();
    ensure!(
        name.len() <= 64
            && chars.next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
            && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
            && !RESERVED.contains(&name),
        "{:?} is not an identifier or is reserved by RmlUi",
        name.escape_debug().to_string()
    );
    Ok(())
}

fn check_type(ty: &Type, depth: usize) -> Result<()> {
    ensure!(depth < MAX_DEPTH, "UI type nests too deeply");
    match ty {
        Type::List(item) => check_type(item, depth + 1),
        Type::Struct(fields) => {
            ensure!(fields.len() <= MAX_FIELDS, "UI struct has too many fields");
            for (field, ty) in fields {
                name(field)?;
                check_type(ty, depth + 1)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

impl Model {
    pub fn new(native: u32, declaration: &ae_ui_sdk::Model) -> Self {
        let fields = declaration
            .fields
            .iter()
            .enumerate()
            .map(|(root, (name, ty))| (name.clone(), Box::new(Node::default_of(ty, native, root as u32))))
            .collect();
        Self {
            name: declaration.name.clone(),
            native,
            fields,
            events: declaration.events.clone(),
        }
    }

    pub fn field(&self, name: &str) -> Option<&Node> {
        let index = self
            .fields
            .binary_search_by(|(field, _)| field.as_str().cmp(name))
            .ok()?;
        Some(&self.fields[index].1)
    }

    /// Replace the value at `path`. Returns the root field to dirty when the
    /// value changed. A value that does not match the declared type is refused.
    pub fn set(&mut self, path: &str, value: &Value) -> Result<Option<&str>> {
        let mut parts = path.split('.');
        let root = parts.next().unwrap_or_default();
        let index = self
            .fields
            .binary_search_by(|(field, _)| field.as_str().cmp(root))
            .ok()
            .with_context(|| format!("model {:?} has no field {root:?}", self.name))?;
        let mut node = &mut *self.fields[index].1;
        for part in parts {
            node = match &mut node.value {
                Data::List(items) => {
                    let item: usize = part.parse().with_context(|| format!("{path}: list index {part:?}"))?;
                    items
                        .get_mut(item)
                        .with_context(|| format!("{path}: index {item} is out of range"))?
                }
                Data::Struct(fields) => &mut **fields
                    .get_mut(part)
                    .with_context(|| format!("{path}: no member {part:?}"))?,
                _ => bail!("{path}: {part:?} is inside a scalar"),
            };
        }
        if node.to_json() == *value {
            return Ok(None);
        }
        *node = Node::build(&node.ty, value, node.model, node.root, 0).with_context(|| path.to_string())?;
        Ok(Some(&self.fields[index].0))
    }
}

impl Node {
    fn default_of(ty: &Type, model: u32, root: u32) -> Self {
        let value = match ty {
            Type::Bool => Data::Bool(false),
            Type::Int => Data::Int(0),
            Type::Float => Data::Float(0.0),
            Type::String => Data::Text(String::new()),
            Type::List(_) => Data::List(Vec::new()),
            Type::Struct(fields) => Data::Struct(
                fields
                    .iter()
                    .map(|(name, ty)| (name.clone(), Box::new(Self::default_of(ty, model, root))))
                    .collect(),
            ),
        };
        Self {
            ty: ty.clone(),
            value,
            model,
            root,
        }
    }

    fn build(ty: &Type, value: &Value, model: u32, root: u32, depth: usize) -> Result<Self> {
        ensure!(depth < MAX_DEPTH, "value nests too deeply");
        let data = match (ty, value) {
            (Type::Bool, Value::Bool(b)) => Data::Bool(*b),
            (Type::Int, Value::Number(n)) => Data::Int(n.as_i64().context("expected an integer")?),
            (Type::Float, Value::Number(n)) => {
                Data::Float(n.as_f64().filter(|f| f.is_finite()).context("expected a number")?)
            }
            (Type::String, Value::String(s)) => {
                ensure!(s.len() <= MAX_TEXT, "string exceeds {MAX_TEXT} bytes");
                Data::Text(s.clone())
            }
            (Type::List(item), Value::Array(items)) => {
                ensure!(items.len() <= MAX_LIST, "list exceeds {MAX_LIST} items");
                Data::List(
                    items
                        .iter()
                        .enumerate()
                        .map(|(i, v)| Self::build(item, v, model, root, depth + 1).with_context(|| format!("item {i}")))
                        .collect::<Result<_>>()?,
                )
            }
            (Type::Struct(fields), Value::Object(values)) => {
                for key in values.keys() {
                    ensure!(fields.contains_key(key), "unknown member {key:?}");
                }
                Data::Struct(
                    fields
                        .iter()
                        .map(|(name, ty)| {
                            let node = match values.get(name) {
                                Some(v) => Self::build(ty, v, model, root, depth + 1).with_context(|| name.clone())?,
                                None => Self::default_of(ty, model, root),
                            };
                            Ok((name.clone(), Box::new(node)))
                        })
                        .collect::<Result<_>>()?,
                )
            }
            (ty, value) => bail!("expected {ty:?}, got {value}"),
        };
        Ok(Self {
            ty: ty.clone(),
            value: data,
            model,
            root,
        })
    }

    pub fn to_json(&self) -> Value {
        match &self.value {
            Data::Bool(b) => Value::Bool(*b),
            Data::Int(i) => Value::from(*i),
            Data::Float(f) => Value::from(*f),
            Data::Text(s) => Value::String(s.clone()),
            Data::List(items) => Value::Array(items.iter().map(|item| item.to_json()).collect()),
            Data::Struct(fields) => Value::Object(fields.iter().map(|(k, v)| (k.clone(), v.to_json())).collect()),
        }
    }

    pub(crate) fn kind(&self) -> i32 {
        match self.value {
            Data::List(_) => 1,
            Data::Struct(_) => 2,
            _ => 0,
        }
    }

    /// A value written by a two-way binding, converted to the declared type.
    /// A scalar's value for comparison; `None` for a list or struct.
    fn scalar(&self) -> Option<(u8, i64, u64, String)> {
        match &self.value {
            Data::Bool(b) => Some((1, (*b).into(), 0, String::new())),
            Data::Int(i) => Some((2, *i, 0, String::new())),
            Data::Float(f) => Some((3, 0, f.to_bits(), String::new())),
            Data::Text(t) => Some((4, 0, 0, t.clone())),
            Data::List(_) | Data::Struct(_) => None,
        }
    }

    fn assign(&mut self, value: &Scalar) -> bool {
        let text = || value.text().map(str::trim);
        self.value = match (&self.value, value.tag) {
            (Data::Bool(_), 1 | 2) => Data::Bool(value.integer != 0),
            (Data::Bool(_), 4) => match text() {
                Some("true") => Data::Bool(true),
                Some("false") => Data::Bool(false),
                _ => return false,
            },
            (Data::Int(_), 1 | 2) => Data::Int(value.integer),
            (Data::Int(_), 3) if value.number.is_finite() => Data::Int(value.number.round() as i64),
            (Data::Int(_), 4) => match text().and_then(|t| t.parse().ok()) {
                Some(i) => Data::Int(i),
                None => return false,
            },
            (Data::Float(_), 1 | 2) => Data::Float(value.integer as f64),
            (Data::Float(_), 3) if value.number.is_finite() => Data::Float(value.number),
            (Data::Float(_), 4) => match text().and_then(|t| t.parse::<f64>().ok()).filter(|f| f.is_finite()) {
                Some(f) => Data::Float(f),
                None => return false,
            },
            (Data::Text(_), 1) => Data::Text((value.integer != 0).to_string()),
            (Data::Text(_), 2) => Data::Text(value.integer.to_string()),
            (Data::Text(_), 3) => Data::Text(value.number.to_string()),
            (Data::Text(_), 4) => match value.text() {
                Some(t) if t.len() <= MAX_TEXT => Data::Text(t.into()),
                _ => return false,
            },
            _ => return false,
        };
        true
    }
}

#[repr(C)]
pub(crate) struct Scalar {
    tag: u32,
    integer: i64,
    number: f64,
    text: *const u8,
    len: usize,
}

impl Scalar {
    fn text(&self) -> Option<&str> {
        if self.tag != 4 {
            return None;
        }
        let bytes = unsafe { std::slice::from_raw_parts(self.text, self.len) };
        std::str::from_utf8(bytes).ok()
    }

    pub(crate) fn to_json(&self) -> Value {
        match self.tag {
            1 => Value::Bool(self.integer != 0),
            2 => Value::from(self.integer),
            // RmlUi parses every number literal as a double. JSON draws no
            // line between them, so an integral value arrives as an integer.
            3 if self.number.fract() == 0.0 && self.number.abs() < 9.0e15 => Value::from(self.number as i64),
            3 if self.number.is_finite() => Value::from(self.number),
            4 => self.text().map_or(Value::Null, |t| Value::String(t.into())),
            _ => Value::Null,
        }
    }
}

// RmlUi calls these synchronously while Rust holds no reference into the
// models: only from `ae_ui_render` and the input calls of `Context`.

#[unsafe(no_mangle)]
unsafe extern "C" fn ae_ui_node_kind(node: *mut c_void) -> i32 {
    unsafe { &*node.cast::<Node>() }.kind()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn ae_ui_node_get(node: *mut c_void, out: *mut Scalar) -> bool {
    let node = unsafe { &*node.cast::<Node>() };
    let (tag, integer, number, text, len) = match &node.value {
        Data::Bool(b) => (1, i64::from(*b), 0.0, std::ptr::null(), 0),
        Data::Int(i) => (2, *i, 0.0, std::ptr::null(), 0),
        Data::Float(f) => (3, 0, *f, std::ptr::null(), 0),
        Data::Text(s) => (4, 0, 0.0, s.as_ptr(), s.len()),
        _ => return false,
    };
    unsafe {
        out.write(Scalar {
            tag,
            integer,
            number,
            text,
            len,
        })
    };
    true
}

#[unsafe(no_mangle)]
unsafe extern "C" fn ae_ui_node_set(inbox: *mut c_void, node: *mut c_void, value: *const Scalar) -> bool {
    let node = unsafe { &mut *node.cast::<Node>() };
    let before = node.scalar();
    if !node.assign(unsafe { &*value }) {
        return false;
    }
    // A control writes its value back when it binds, as when a document
    // opens or reloads: only a real change reaches the module.
    if node.scalar() == before {
        return true;
    }
    let inbox = unsafe { &mut *inbox.cast::<Inbox>() };
    let change = (node.model, node.root);
    let queued = inbox
        .pending
        .iter()
        .any(|p| matches!(p, Pending::Changed { model, root } if (*model, *root) == change));
    if !queued && inbox.pending.len() < MAX_PENDING {
        inbox.collecting = false;
        inbox.pending.push(Pending::Changed {
            model: change.0,
            root: change.1,
        });
    }
    true
}

#[unsafe(no_mangle)]
unsafe extern "C" fn ae_ui_node_size(node: *mut c_void) -> i32 {
    match &unsafe { &*node.cast::<Node>() }.value {
        Data::List(items) => items.len() as i32,
        Data::Struct(fields) => fields.len() as i32,
        _ => 0,
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn ae_ui_node_child(node: *mut c_void, name: *const u8, len: usize, index: i32) -> *mut c_void {
    let node = unsafe { &mut *node.cast::<Node>() };
    let child = match &mut node.value {
        Data::List(items) => usize::try_from(index).ok().and_then(|i| items.get_mut(i)),
        Data::Struct(fields) => {
            let name = std::str::from_utf8(unsafe { std::slice::from_raw_parts(name, len) }).unwrap_or_default();
            fields.get_mut(name).map(|child| &mut **child)
        }
        _ => None,
    };
    child.map_or(std::ptr::null_mut(), |child| (child as *mut Node).cast())
}

#[unsafe(no_mangle)]
unsafe extern "C" fn ae_ui_event_begin(inbox: *mut c_void, model: u32, event: u32, document: *const u8, len: usize) {
    let inbox = unsafe { &mut *inbox.cast::<Inbox>() };
    inbox.collecting = inbox.pending.len() < MAX_PENDING;
    if !inbox.collecting {
        return;
    }
    let document = String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(document, len) }).into_owned();
    inbox.pending.push(Pending::Ui {
        model,
        event,
        document,
        args: Vec::new(),
    });
}

#[unsafe(no_mangle)]
unsafe extern "C" fn ae_ui_event_arg(inbox: *mut c_void, value: *const Scalar) {
    let inbox = unsafe { &mut *inbox.cast::<Inbox>() };
    if inbox.collecting
        && let Some(Pending::Ui { args, .. }) = inbox.pending.last_mut()
        && args.len() < 64
    {
        args.push(unsafe { &*value }.to_json());
    }
}
