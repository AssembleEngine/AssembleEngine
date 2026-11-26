//! Retained RML/RCSS on the client thread. Vulkan consumes owned snapshots
//! of the ordered UI triangles and the engine's MSDF atlas.

mod model;
pub mod module;

pub use ae_ui_sdk::{Command, Declaration, Event, Value};
use model::{Inbox, Model, Node, Pending};

use ae_text::parley::{BaseDirection, FontStyle, FontWeight, layout::FontMetrics, style::StyleProperty};
use ae_text::{Atlas, Layout, TextSystem};
use anyhow::{Context as _, Result, bail, ensure};
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_void};
use std::ops::Range;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex, MutexGuard};

static RUNTIME: Mutex<()> = Mutex::new(());

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Vertex {
    /// Homogeneous window coordinates, before conversion to clip space.
    pub position: [f32; 4],
    pub uv: [f32; 2],
    /// Premultiplied sRGB bytes packed from least to most significant.
    pub color: u32,
    pub msdf: u32,
}
const _: () = assert!(size_of::<Vertex>() == 32);

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Clip {
    pub min: [i32; 2],
    pub max: [i32; 2],
}

pub struct Draw {
    pub vertices: Range<u32>,
    pub clip: Option<Clip>,
}

pub struct AtlasImage {
    pub size: [u32; 2],
    pub rgba: Box<[u8]>,
}

pub struct Frame {
    pub extent: [u32; 2],
    pub vertices: Vec<Vertex>,
    pub draws: Vec<Draw>,
    pub atlas: Arc<AtlasImage>,
}

/// Only the latest snapshot is needed. The UI can update independently of
/// how many frames Vulkan has in flight.
pub type Feed = Arc<Mutex<Option<Arc<Frame>>>>;

/// Check a module's declaration without touching any context: names,
/// counts and type nesting.
pub fn validate(declaration: &Declaration) -> Result<()> {
    model::validate(declaration)
}

/// Reads a package file by its `ui/` path, already validated.
pub type Files = Box<dyn FnMut(&str) -> Result<Vec<u8>>>;

/// Mouse buttons in RmlUi's numbering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Button {
    Left = 0,
    Right = 1,
    Middle = 2,
}

/// One RmlUi context with the game's documents and data models.
pub struct Context {
    native: NonNull<c_void>,
    state: NonNull<State>,
    inbox: NonNull<Inbox>,
    files: NonNull<FileStore>,
    models: Vec<Model>,
    _runtime: MutexGuard<'static, ()>,
}

struct State {
    text: TextSystem,
    atlas: Atlas,
    image: Option<(u64, Arc<AtlasImage>)>,
    vertices: Vec<Vertex>,
    draws: Vec<Draw>,
    error: Option<anyhow::Error>,
}

struct FileStore {
    read: Files,
    open: HashMap<u64, Vec<u8>>,
    next: u64,
}

impl Context {
    /// Start the process-wide RmlUi runtime. All C++ work stays on the
    /// creating thread. `files` serves RML, RCSS and templates by path.
    pub fn new(files: Files) -> Result<Self> {
        let runtime = RUNTIME
            .try_lock()
            .map_err(|_| anyhow::anyhow!("RmlUi is already in use"))?;
        let state = leak(State {
            text: TextSystem::new(true),
            atlas: Atlas::new(2048)?,
            image: None,
            vertices: Vec::new(),
            draws: Vec::new(),
            error: None,
        });
        let inbox = leak(Inbox::default());
        let files = leak(FileStore {
            read: files,
            open: HashMap::new(),
            next: 1,
        });
        // Each allocation keeps its address for every native callback.
        let native = unsafe { ae_ui_create(state.as_ptr().cast(), inbox.as_ptr().cast(), files.as_ptr().cast()) };
        let Some(native) = NonNull::new(native) else {
            unsafe {
                drop(Box::from_raw(state.as_ptr()));
                drop(Box::from_raw(inbox.as_ptr()));
                drop(Box::from_raw(files.as_ptr()));
            }
            bail!("initialize RmlUi");
        };
        Ok(Self {
            native,
            state,
            inbox,
            files,
            models: Vec::new(),
            _runtime: runtime,
        })
    }

    /// Close every document, drop every model and forget cached styles.
    pub fn reset(&mut self) {
        unsafe { ae_ui_reset(self.native) };
        self.models.clear();
        unsafe { &mut *self.inbox.as_ptr() }.pending.clear();
    }

    /// Create the declared data models. Call before opening documents.
    pub fn declare(&mut self, declaration: &Declaration) -> Result<()> {
        ensure!(self.models.is_empty(), "UI data models are already declared");
        model::validate(declaration)?;
        for declared in &declaration.models {
            let name = CString::new(declared.name.as_str())?;
            let native = unsafe { ae_ui_model_create(self.native, name.as_ptr()) };
            ensure!(native != u32::MAX, "create UI data model {:?}", declared.name);
            let mut model = Model::new(native, declared);
            for (field, node) in &mut model.fields {
                let field = CString::new(field.as_str())?;
                let node: *mut Node = &mut **node;
                ensure!(
                    unsafe { ae_ui_model_bind(self.native, native, field.as_ptr(), node.cast()) },
                    "bind {}.{field:?}",
                    declared.name
                );
            }
            for (index, event) in model.events.iter().enumerate() {
                let event = CString::new(event.as_str())?;
                ensure!(
                    unsafe { ae_ui_model_event(self.native, native, event.as_ptr(), index as u32) },
                    "bind UI event {}.{event:?}",
                    declared.name
                );
            }
            self.models.push(model);
        }
        Ok(())
    }

    /// Apply one module command. Returns false for a `Set` that changed nothing.
    pub fn apply(&mut self, command: &Command) -> Result<bool> {
        let (op, document) = match command {
            Command::Open { document } => (0, document),
            Command::Close { document } => (1, document),
            Command::Show { document } => (2, document),
            Command::Hide { document } => (3, document),
            Command::Set { model, field, value } => return self.set(model, field, value),
        };
        ae_vfs::check_ui_path(document)?;
        ensure!(
            unsafe { ae_ui_document(self.native, op, document.as_ptr(), document.len()) },
            "{} {document:?}",
            if op == 0 {
                "open document (already open, missing or invalid)"
            } else {
                "no open document"
            }
        );
        Ok(true)
    }

    /// Replace a model value. Only a changed top-level variable is dirtied;
    /// returns whether the value changed.
    pub fn set(&mut self, model: &str, field: &str, value: &Value) -> Result<bool> {
        let target = self
            .models
            .iter_mut()
            .find(|m| m.name == model)
            .with_context(|| format!("no UI data model {model:?}"))?;
        let Some(root) = target.set(field, value)? else {
            return Ok(false);
        };
        let root = CString::new(root)?;
        unsafe { ae_ui_model_dirty(self.native, target.native, root.as_ptr()) };
        Ok(true)
    }

    /// A top-level model value, as the module last set it or a binding wrote it.
    pub fn get(&self, model: &str, field: &str) -> Option<Value> {
        let model = self.models.iter().find(|m| m.name == model)?;
        Some(model.field(field)?.to_json())
    }

    /// Events from markup callbacks and two-way bindings since the last call.
    pub fn take_events(&mut self) -> Vec<Event> {
        let pending = std::mem::take(&mut unsafe { &mut *self.inbox.as_ptr() }.pending);
        pending
            .into_iter()
            .filter_map(|pending| match pending {
                Pending::Ui {
                    model,
                    event,
                    document,
                    args,
                } => {
                    let model = self.models.iter().find(|m| m.native == model)?;
                    Some(Event::Ui {
                        document,
                        model: model.name.clone(),
                        name: model.events.get(event as usize)?.clone(),
                        args,
                    })
                }
                Pending::Changed { model, root } => {
                    let model = self.models.iter().find(|m| m.native == model)?;
                    let (field, node) = model.fields.get(root as usize)?;
                    Some(Event::Changed {
                        model: model.name.clone(),
                        field: field.clone(),
                        value: node.to_json(),
                    })
                }
            })
            .collect()
    }

    /// Move the pointer to `position` in window pixels, or off the window
    /// with `None`. Returns true if the hovered element changed, so its
    /// style may have.
    pub fn pointer(&mut self, position: Option<[i32; 2]>, mods: u8) -> bool {
        let [x, y] = position.unwrap_or([-1, -1]);
        unsafe { ae_ui_pointer(self.native, x, y, mods.into()) }
    }

    /// Press or release a button where the pointer is. A press returns true
    /// when an element under the pointer took it, so the world must not see
    /// it. Send every release, also of a press the world took.
    pub fn button(&mut self, button: Button, down: bool, mods: u8) -> bool {
        unsafe { ae_ui_button(self.native, button as i32, down, mods.into()) }
    }

    /// Wheel steps where the pointer is, positive `y` away from the user as
    /// SDL reports them. Returns true when an element under the pointer took them.
    pub fn wheel(&mut self, [x, y]: [f32; 2], mods: u8) -> bool {
        unsafe { ae_ui_wheel(self.native, x, -y, mods.into()) }
    }

    /// Press or release a key, numbered as RmlUi's `KeyIdentifier`.
    pub fn key(&mut self, key: u8, down: bool, mods: u8) {
        unsafe { ae_ui_key(self.native, key.into(), down, mods.into()) }
    }

    /// Type text into the focused element.
    pub fn text(&mut self, text: &str) {
        unsafe { ae_ui_text(self.native, text.as_ptr(), text.len()) }
    }

    /// A text field or text area has focus and takes the keyboard.
    pub fn typing(&self) -> bool {
        unsafe { ae_ui_text_focus(self.native) }
    }

    /// Take focus from the focused element.
    pub fn blur(&mut self) {
        unsafe { ae_ui_blur(self.native) }
    }

    /// Move, press and release: a whole click. Returns true when an element took it.
    pub fn click(&mut self, position: [i32; 2], button: Button) -> bool {
        self.pointer(Some(position), 0);
        let taken = self.button(button, true, 0);
        self.button(button, false, 0);
        taken
    }

    /// The border box `[x, y, width, height]` of an element by its `id`.
    pub fn element_rect(&mut self, document: &str, id: &str) -> Option<[f32; 4]> {
        let id = CString::new(id).ok()?;
        let mut rect = [0.0; 4];
        unsafe {
            ae_ui_element_rect(
                self.native,
                document.as_ptr(),
                document.len(),
                id.as_ptr(),
                rect.as_mut_ptr(),
            )
        }
        .then_some(rect)
    }

    /// Begin a fresh glyph cache and invalidate retained geometry using its UVs.
    pub fn reset_atlas(&mut self) -> Result<()> {
        let state = unsafe { &mut *self.state.as_ptr() };
        state.atlas = Atlas::new(2048)?;
        state.image = None;
        unsafe { ae_ui_invalidate_fonts() };
        Ok(())
    }

    pub fn render(&mut self, extent: [u32; 2]) -> Result<Frame> {
        match self.render_once(extent) {
            // A full atlas starts over once: the next layout packs only the
            // glyphs the open documents use.
            Err(error) if error.is::<ae_text::AtlasFull>() => {
                self.reset_atlas()?;
                self.render_once(extent)
            }
            result => result,
        }
    }

    fn render_once(&mut self, extent: [u32; 2]) -> Result<Frame> {
        let [width, height] = extent;
        ensure!(width > 0 && height > 0, "empty UI viewport");
        let rendered = unsafe { ae_ui_render(self.native, i32::try_from(width)?, i32::try_from(height)?) };
        // Native callbacks have returned and cannot access State here.
        let state = unsafe { &mut *self.state.as_ptr() };
        let vertices = std::mem::take(&mut state.vertices);
        let draws = std::mem::take(&mut state.draws);
        if let Some(error) = state.error.take() {
            return Err(error);
        }
        ensure!(rendered, "render RmlUi document");
        let atlas = &state.atlas;
        let revision = atlas.revision();
        let (old, image) = state
            .image
            .get_or_insert_with(|| (revision, Arc::new(atlas_image(atlas))));
        if *old != revision {
            *old = revision;
            *image = Arc::new(atlas_image(atlas));
        }
        Ok(Frame {
            extent,
            vertices,
            draws,
            atlas: image.clone(),
        })
    }
}

fn leak<T>(value: T) -> NonNull<T> {
    NonNull::from(Box::leak(Box::new(value)))
}

fn atlas_image(atlas: &Atlas) -> AtlasImage {
    AtlasImage {
        size: atlas.size(),
        rgba: atlas.rgba().into(),
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // Shutdown releases RmlUi's meshes, files and model bindings while
        // the Rust side they point into still exists.
        unsafe {
            ae_ui_destroy(self.native);
            self.models.clear();
            drop(Box::from_raw(self.state.as_ptr()));
            drop(Box::from_raw(self.inbox.as_ptr()));
            drop(Box::from_raw(self.files.as_ptr()));
        }
    }
}

unsafe extern "C" {
    fn ae_ui_create(state: *mut c_void, inbox: *mut c_void, files: *mut c_void) -> *mut c_void;
    fn ae_ui_model_create(ui: NonNull<c_void>, name: *const c_char) -> u32;
    fn ae_ui_model_bind(ui: NonNull<c_void>, model: u32, field: *const c_char, node: *mut c_void) -> bool;
    fn ae_ui_model_event(ui: NonNull<c_void>, model: u32, name: *const c_char, event: u32) -> bool;
    fn ae_ui_model_dirty(ui: NonNull<c_void>, model: u32, field: *const c_char);
    fn ae_ui_reset(ui: NonNull<c_void>);
    fn ae_ui_document(ui: NonNull<c_void>, op: i32, path: *const u8, len: usize) -> bool;
    fn ae_ui_render(ui: NonNull<c_void>, width: i32, height: i32) -> bool;
    fn ae_ui_pointer(ui: NonNull<c_void>, x: i32, y: i32, modifiers: i32) -> bool;
    fn ae_ui_button(ui: NonNull<c_void>, button: i32, down: bool, modifiers: i32) -> bool;
    fn ae_ui_wheel(ui: NonNull<c_void>, dx: f32, dy: f32, modifiers: i32) -> bool;
    fn ae_ui_key(ui: NonNull<c_void>, key: i32, down: bool, modifiers: i32);
    fn ae_ui_text(ui: NonNull<c_void>, text: *const u8, len: usize);
    fn ae_ui_text_focus(ui: NonNull<c_void>) -> bool;
    fn ae_ui_blur(ui: NonNull<c_void>);
    fn ae_ui_element_rect(ui: NonNull<c_void>, path: *const u8, len: usize, id: *const c_char, out: *mut f32) -> bool;
    fn ae_ui_invalidate_fonts();
    fn ae_ui_destroy(ui: NonNull<c_void>);
    fn ae_ui_add_quad(mesh: *mut c_void, bounds: *const [f32; 4], uv: *const [f32; 4], color: u32);
}

/// Largest package file RmlUi may read: a document, style sheet or template.
pub const MAX_FILE_BYTES: usize = 16 * 1024 * 1024;

#[unsafe(no_mangle)]
unsafe extern "C" fn ae_ui_file_load(
    files: *mut c_void,
    path: *const u8,
    len: usize,
    data: *mut *const u8,
    size: *mut usize,
    handle: *mut u64,
) -> bool {
    let files = unsafe { &mut *files.cast::<FileStore>() };
    let path = String::from_utf8_lossy(unsafe { std::slice::from_raw_parts(path, len) }).into_owned();
    let bytes = ae_vfs::check_ui_path(&path)
        .and_then(|()| (files.read)(&path))
        .and_then(|bytes| {
            ensure!(bytes.len() <= MAX_FILE_BYTES, "UI file exceeds {MAX_FILE_BYTES} bytes");
            Ok(bytes)
        });
    let bytes = match bytes {
        Ok(bytes) => bytes,
        Err(error) => {
            eprintln!(
                "UI file {}: {}",
                path.escape_debug(),
                format!("{error:#}").escape_debug()
            );
            return false;
        }
    };
    let id = files.next;
    files.next += 1;
    let bytes = files.open.entry(id).or_insert(bytes);
    unsafe {
        data.write(bytes.as_ptr());
        size.write(bytes.len());
        handle.write(id);
    }
    true
}

#[unsafe(no_mangle)]
unsafe extern "C" fn ae_ui_file_release(files: *mut c_void, handle: u64) {
    unsafe { &mut *files.cast::<FileStore>() }.open.remove(&handle);
}

// The callbacks are only called synchronously by bridge.cpp, with State
// alive and the string, mesh and vertex pointers valid for the callback.
#[unsafe(no_mangle)]
unsafe extern "C" fn ae_ui_triangles(
    state: *mut c_void,
    vertices: *const Vertex,
    count: usize,
    scissor: *const [i32; 4],
) {
    if count == 0 {
        return;
    }
    let state = unsafe { &mut *state.cast::<State>() };
    let start = state.vertices.len();
    let Ok(end) = u32::try_from(start + count) else {
        state.error = Some(anyhow::anyhow!("too many UI vertices"));
        return;
    };
    state
        .vertices
        .extend_from_slice(unsafe { std::slice::from_raw_parts(vertices, count) });
    let clip = unsafe { scissor.as_ref() }.map(|&[left, top, right, bottom]| Clip {
        min: [left, top],
        max: [right, bottom],
    });
    if let Some(draw) = state.draws.last_mut().filter(|draw| draw.clip == clip) {
        draw.vertices.end = end;
    } else {
        state.draws.push(Draw {
            vertices: start as u32..end,
            clip,
        });
    }
}

struct TextStyle<'a> {
    family: &'a str,
    size: f32,
    weight: FontWeight,
    style: FontStyle,
    language: &'a str,
    direction: BaseDirection,
    kerning: bool,
    spacing: f32,
}

fn shape(system: &mut TextSystem, text: &str, style: &TextStyle<'_>) -> Layout {
    let mut builder = system.builder(text, true);
    builder.set_base_direction(style.direction);
    builder.push_default(StyleProperty::FontFamily(style.family.into()));
    builder.push_default(StyleProperty::FontSize(style.size));
    builder.push_default(StyleProperty::FontWeight(style.weight));
    builder.push_default(StyleProperty::FontStyle(style.style));
    builder.push_default(StyleProperty::Locale(style.language.parse().ok()));
    builder.push_default(StyleProperty::LetterSpacing(style.spacing));
    if !style.kerning {
        builder.push_default(StyleProperty::FontFeatures("kern=0".into()));
    }
    let mut layout = builder.build(text);
    layout.break_all_lines(None);
    layout
}

#[unsafe(no_mangle)]
unsafe extern "C" fn ae_ui_font_metrics(
    state: *mut c_void,
    family: *const c_char,
    size: i32,
    weight: i32,
    italic: bool,
    out: *mut [f32; 6],
) {
    let state = unsafe { &mut *state.cast::<State>() };
    let family = unsafe { CStr::from_ptr(family) }.to_str().unwrap_or("sans-serif");
    let style = TextStyle {
        family,
        size: size as f32,
        weight: FontWeight::new(weight as f32),
        style: if italic { FontStyle::Italic } else { FontStyle::Normal },
        language: "",
        direction: BaseDirection::Auto,
        kerning: true,
        spacing: 0.0,
    };
    let layout = shape(&mut state.text, "x", &style);
    let metrics = layout
        .get(0)
        .and_then(|line| line.runs().next())
        .map(|run| *run.font_metrics())
        .unwrap_or_else(|| FontMetrics::fallback(style.size));
    unsafe {
        out.write([
            metrics.ascent,
            metrics.descent,
            metrics.ascent + metrics.descent + metrics.leading,
            metrics.x_height.unwrap_or(style.size * 0.5),
            -metrics.underline_offset,
            metrics.underline_size,
        ]);
    }
}

#[unsafe(no_mangle)]
unsafe extern "C" fn ae_ui_layout(
    state: *mut c_void,
    family: *const c_char,
    size: i32,
    weight: i32,
    italic: bool,
    text: *const u8,
    len: usize,
    language: *const c_char,
    direction: i32,
    kerning: bool,
    spacing: f32,
    prior: u32,
    mesh: *mut c_void,
    x: f32,
    y: f32,
    color: u32,
) -> i32 {
    if len == 0 {
        return 0;
    }
    let state = unsafe { &mut *state.cast::<State>() };
    let text = unsafe { std::slice::from_raw_parts(text, len) };
    let Ok(text) = std::str::from_utf8(text) else {
        return 0;
    };
    let family = unsafe { CStr::from_ptr(family) }.to_str().unwrap_or("sans-serif");
    let language = unsafe { CStr::from_ptr(language) }.to_str().unwrap_or("");
    let style = TextStyle {
        family,
        size: size as f32,
        weight: FontWeight::new(weight as f32),
        style: if italic { FontStyle::Italic } else { FontStyle::Normal },
        language,
        direction: match direction {
            1 => BaseDirection::Ltr,
            -1 => BaseDirection::Rtl,
            _ => BaseDirection::Auto,
        },
        kerning,
        spacing,
    };
    if mesh.is_null()
        && kerning
        && prior != 0
        && let Some(prior) = char::from_u32(prior)
    {
        let mut prefix = [0; 4];
        let prefix = prior.encode_utf8(&mut prefix);
        let prior_width = shape(&mut state.text, prefix, &style).full_width();
        let mut combined = String::with_capacity(prefix.len() + text.len());
        combined.push_str(prefix);
        combined.push_str(text);
        return (shape(&mut state.text, &combined, &style).full_width() - prior_width).round() as i32;
    }
    let layout = shape(&mut state.text, text, &style);
    if !mesh.is_null()
        && let Err(error) = emit_quads(state, &layout, mesh, x, y, color)
    {
        state.error = Some(error);
    }
    layout.full_width().round() as i32
}

fn emit_quads(state: &mut State, layout: &Layout, mesh: *mut c_void, x: f32, y: f32, color: u32) -> Result<()> {
    let Some(baseline) = layout.first_baseline() else {
        return Ok(());
    };
    let quads = state.atlas.prepare_quads(layout)?;
    if quads.len() > i32::MAX as usize / 4 {
        bail!("too many glyphs in a UI line");
    }
    let y = y - baseline;
    for quad in quads {
        let [left, top, right, bottom] = quad.bounds;
        let bounds = [left + x, top + y, right + x, bottom + y];
        unsafe { ae_ui_add_quad(mesh, &bounds, &quad.uv, color) };
    }
    Ok(())
}
