//! Retained RML/RCSS on the client thread. Vulkan consumes owned snapshots
//! of the ordered UI triangles, the engine's MSDF atlas and the images the
//! documents use.

mod layouts;
mod model;
pub mod module;

pub use ae_ui_sdk::{Command, Declaration, Event, MouseButton, Value};
use model::{Inbox, Model, Node, Pending};

use ae_text::parley::{BaseDirection, FontStyle, FontWeight, layout::FontMetrics, style::StyleProperty};
use ae_text::{Atlas, Layout, TextSystem};
use anyhow::{Context as _, Result, bail, ensure};
use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, CString, c_char, c_void};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::ops::Range;
use std::ptr::NonNull;
use std::rc::Rc;
use std::sync::{Arc, Mutex, MutexGuard, TryLockError};

static RUNTIME: Mutex<()> = Mutex::new(());

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Vertex {
    /// Homogeneous window coordinates, before conversion to clip space.
    pub position: [f32; 4],
    pub uv: [f32; 2],
    /// Premultiplied sRGB bytes packed from least to most significant.
    pub color: u32,
    pub pad: u32,
}
const _: () = assert!(size_of::<Vertex>() == 32);

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Clip {
    pub min: [i32; 2],
    pub max: [i32; 2],
}

/// What a painted triangle list samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fill {
    /// Vertex colour only.
    Color,
    /// MSDF coverage from [`Frame::atlas`]; UVs are atlas texels.
    Text,
    /// An index into [`Frame::images`]; UVs are 0..1.
    Image(u32),
}

/// How a mask draw changes the clip mask (RmlUi's `ClipMaskOperation`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaskOp {
    /// The mask becomes the geometry's area.
    Set,
    /// The mask becomes everything outside the geometry.
    SetInverse,
    /// The mask keeps only what the geometry also covers.
    Intersect,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    /// Draw colour. With `mask` above 0, only where the clip mask's
    /// counter equals `mask`.
    Paint { fill: Fill, mask: u8 },
    /// Write the clip mask, not colour.
    Mask(MaskOp),
}

pub struct Draw {
    pub vertices: Range<u32>,
    pub clip: Option<Clip>,
    pub op: Op,
}

/// Straight-alpha RGBA8 pixels. The MSDF atlas is linear data; images are
/// sRGB-encoded colour.
pub struct Image {
    pub size: [u32; 2],
    pub rgba: Box<[u8]>,
    pub srgb: bool,
    /// The MSDF atlas's revision, which grows as glyphs join it (0: an image).
    pub revision: u64,
}

pub struct Frame {
    pub extent: [u32; 2],
    pub vertices: Vec<Vertex>,
    pub draws: Vec<Draw>,
    pub atlas: Arc<Image>,
    /// The images the draws use. An image keeps its `Arc` while RmlUi
    /// holds its texture, so the renderer uploads it once.
    pub images: Vec<Arc<Image>>,
    /// The atlas's start-over its text is laid out for
    /// ([`Context::glyphs`]).
    pub glyphs: u64,
}

impl Frame {
    /// `above` drawn over this frame: both of one runtime, of one size and
    /// laid out for the same glyphs (else `above` alone).
    pub fn under(&self, above: &Frame) -> Frame {
        let fits = self.extent == above.extent && self.glyphs == above.glyphs;
        let mut out = Frame {
            extent: above.extent,
            vertices: Vec::new(),
            draws: Vec::new(),
            atlas: above.atlas.clone(),
            images: Vec::new(),
            glyphs: above.glyphs,
        };
        for frame in [fits.then_some(self), Some(above)].into_iter().flatten() {
            let (vertices, images) = (out.vertices.len() as u32, out.images.len() as u32);
            out.vertices.extend_from_slice(&frame.vertices);
            out.images.extend(frame.images.iter().cloned());
            out.draws.extend(frame.draws.iter().map(|draw| Draw {
                vertices: draw.vertices.start + vertices..draw.vertices.end + vertices,
                clip: draw.clip,
                op: match draw.op {
                    Op::Paint {
                        fill: Fill::Image(image),
                        mask,
                    } => Op::Paint {
                        fill: Fill::Image(image + images),
                        mask,
                    },
                    op => op,
                },
            }));
        }
        // An atlas only grows between start-overs, so the later one has the
        // glyphs of both.
        if fits && self.atlas.revision > above.atlas.revision {
            out.atlas = self.atlas.clone();
        }
        out
    }
}

/// The largest image side the UI decodes or accepts: every Vulkan 1.3
/// device supports 4096.
pub const MAX_IMAGE_SIDE: u32 = 4096;
/// The pixels a `dp` may have ([`Context::set_scale`]).
const SCALES: std::ops::RangeInclusive<f32> = 0.1..=10.0;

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

/// One RmlUi context with a module's documents and data models. Contexts
/// made from one another ([`Context::beside`]) share the package's files, the
/// fonts and the glyph atlas, and nothing else.
pub struct Context {
    native: NonNull<c_void>,
    inbox: NonNull<Inbox>,
    models: Vec<Model>,
    /// Dropped after the native context above it.
    runtime: Rc<Runtime>,
}

/// RmlUi's runtime, one a process: what its contexts share.
struct Runtime {
    native: NonNull<c_void>,
    state: NonNull<State>,
    files: NonNull<FileStore>,
    _one: MutexGuard<'static, ()>,
}

struct State {
    text: TextSystem,
    layouts: layouts::Layouts,
    atlas: Atlas,
    image: Option<(u64, Arc<Image>)>,
    /// RmlUi's live textures by handle. Handles are never reused; 1 is the
    /// atlas (`msdf_texture` in the bridge).
    textures: HashMap<u64, Arc<Image>>,
    next_texture: u64,
    /// This render's images and their indices in it.
    images: Vec<Arc<Image>>,
    image_index: HashMap<u64, u32>,
    /// Hashes of the fonts registered, so a restart does not register a
    /// font twice.
    fonts: HashSet<u64>,
    /// How often the atlas started over.
    glyphs: u64,
    vertices: Vec<Vertex>,
    draws: Vec<Draw>,
    error: Option<anyhow::Error>,
}

/// The atlas's texture handle, the bridge's `msdf_texture`.
const ATLAS_TEXTURE: u64 = 1;

struct FileStore {
    read: Files,
    open: HashMap<u64, Vec<u8>>,
    next: u64,
}

impl Context {
    /// Start the process-wide RmlUi runtime. All C++ work stays on the
    /// creating thread. `files` serves RML, RCSS and templates by path.
    pub fn new(files: Files) -> Result<Self> {
        // (Poisoned, it was let go of by a thread that panicked, whose runtime
        // is gone.)
        let runtime = match RUNTIME.try_lock() {
            Ok(one) => one,
            Err(TryLockError::Poisoned(one)) => one.into_inner(),
            Err(TryLockError::WouldBlock) => bail!("RmlUi is already in use (`Context::beside` adds a context)"),
        };
        let state = leak(State {
            text: TextSystem::new(true),
            layouts: Default::default(),
            atlas: Atlas::new(2048)?,
            image: None,
            textures: HashMap::new(),
            next_texture: ATLAS_TEXTURE + 1,
            images: Vec::new(),
            image_index: HashMap::new(),
            fonts: HashSet::new(),
            glyphs: 0,
            vertices: Vec::new(),
            draws: Vec::new(),
            error: None,
        });
        let files = leak(FileStore {
            read: files,
            open: HashMap::new(),
            next: 1,
        });
        // Each allocation keeps its address for every native callback.
        let native = unsafe { ae_ui_runtime_create(state.as_ptr().cast(), files.as_ptr().cast()) };
        let Some(native) = NonNull::new(native) else {
            unsafe {
                drop(Box::from_raw(state.as_ptr()));
                drop(Box::from_raw(files.as_ptr()));
            }
            bail!("initialize RmlUi");
        };
        Self::of(Rc::new(Runtime {
            native,
            state,
            files,
            _one: runtime,
        }))
    }

    /// Another context of this one's runtime, for another module: documents,
    /// data models, focus and events of its own, from the same package.
    pub fn beside(&self) -> Result<Self> {
        Self::of(self.runtime.clone())
    }

    fn of(runtime: Rc<Runtime>) -> Result<Self> {
        let inbox = leak(Inbox::default());
        let native = unsafe { ae_ui_create(runtime.native, inbox.as_ptr().cast()) };
        let Some(native) = NonNull::new(native) else {
            unsafe { drop(Box::from_raw(inbox.as_ptr())) };
            bail!("create an RmlUi context");
        };
        Ok(Self {
            native,
            inbox,
            models: Vec::new(),
            runtime,
        })
    }

    /// The state the native callbacks share; no native call may run while it
    /// is held.
    #[allow(clippy::mut_from_ref)]
    fn state(&self) -> &mut State {
        // SAFETY: the runtime and its contexts stay on one thread
        // (`NonNull`), and no method keeps this over a native call.
        unsafe { &mut *self.runtime.state.as_ptr() }
    }

    /// Counts the glyph atlas's start-overs, whichever context caused them:
    /// text rendered at another count ([`Frame::glyphs`]) has to be rendered
    /// again to be drawn with the atlas there is now.
    pub fn glyphs(&self) -> u64 {
        self.state().glyphs
    }

    /// Close every document, drop every model and forget cached styles.
    pub fn reset(&mut self) {
        unsafe { ae_ui_reset(self.native) };
        self.models.clear();
        unsafe { &mut *self.inbox.as_ptr() }.pending.clear();
    }

    /// Load the open documents again from the package, with fresh style
    /// sheets, templates and images, each in its place and shown or hidden
    /// as before. The data models and their values stay; focus does not.
    /// If a document cannot be read, the open documents stay as they were.
    /// RmlUi loads malformed markup or styles as far as it can, with
    /// warnings, so only a missing or unreadable document fails.
    pub fn reload(&mut self) -> Result<()> {
        ensure!(
            unsafe { ae_ui_reload(self.native) },
            "a document failed to load; the open documents stay"
        );
        Ok(())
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
            Command::Scale { scale } => return self.set_scale(*scale),
            Command::Claim { .. }
            | Command::Select { .. }
            | Command::Cursor { .. }
            | Command::Leave
            | Command::Rematch
            | Command::Zoom { .. }
            | Command::Save { .. }
            | Command::OpenMenu { .. }
            | Command::SetPause { .. }
            | Command::CloseMenu
            | Command::Configure { .. }
            | Command::Start
            | Command::SaveMatch { .. }
            | Command::LoadMatch { .. }
            | Command::DeleteSave { .. }
            | Command::Quit => {
                bail!("not a document command; the client applies it")
            }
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

    /// Draw a `dp` of the style sheets `scale` pixels large (1 until this is
    /// called, and again after a reset); returns whether that changed.
    pub fn set_scale(&mut self, scale: f32) -> Result<bool> {
        ensure!(SCALES.contains(&scale), "a UI scale of {scale}, not in {SCALES:?}");
        Ok(unsafe { ae_ui_scale(self.native, scale) })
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

    /// An element of an open document is under the pointer, so a press or
    /// the wheel there would be the UI's.
    pub fn hovering(&self) -> bool {
        unsafe { ae_ui_hovering(self.native) }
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
        let state = self.state();
        state.atlas = Atlas::new(2048)?;
        state.image = None;
        state.glyphs += 1;
        unsafe { ae_ui_invalidate_fonts() };
        Ok(())
    }

    /// Forget every package font: text shapes from the system fonts alone
    /// until [`Self::add_font`] registers others. Starts a fresh glyph cache.
    pub fn clear_fonts(&mut self) -> Result<()> {
        let state = self.state();
        state.text = TextSystem::new(true);
        state.layouts.clear();
        state.fonts.clear();
        self.reset_atlas()
    }

    /// Register a package font (TrueType, OpenType or a collection) so
    /// documents can name its families. Returns them. Registering the same
    /// bytes again does nothing and returns no families.
    pub fn add_font(&mut self, bytes: Vec<u8>) -> Result<Vec<String>> {
        let state = self.state();
        let mut hash = DefaultHasher::new();
        bytes.hash(&mut hash);
        if !state.fonts.insert(hash.finish()) {
            return Ok(Vec::new());
        }
        let collection = &mut state.text.fonts.collection;
        let families = collection.register_fonts(ae_text::parley::fontique::Blob::new(Arc::new(bytes)), None);
        let names: Vec<String> = families
            .iter()
            .filter_map(|(id, _)| collection.family_name(*id).map(str::to_owned))
            .collect();
        ensure!(!names.is_empty(), "not a font file");
        // Faces already resolved fell back to another family.
        state.layouts.clear();
        unsafe { ae_ui_invalidate_fonts() };
        Ok(names)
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
        let state = self.state();
        let vertices = std::mem::take(&mut state.vertices);
        let draws = std::mem::take(&mut state.draws);
        let images = std::mem::take(&mut state.images);
        state.image_index.clear();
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
            images,
            glyphs: state.glyphs,
        })
    }
}

fn leak<T>(value: T) -> NonNull<T> {
    NonNull::from(Box::leak(Box::new(value)))
}

fn atlas_image(atlas: &Atlas) -> Image {
    Image {
        size: atlas.size(),
        rgba: atlas.rgba().into(),
        srgb: false,
        revision: atlas.revision(),
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // The native side lets go of the model bindings while the Rust nodes
        // they point into still exist.
        unsafe {
            ae_ui_destroy(self.native);
            self.models.clear();
            drop(Box::from_raw(self.inbox.as_ptr()));
        }
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        // Shutdown releases RmlUi's meshes, textures and files while the Rust
        // side they point into still exists.
        unsafe {
            ae_ui_runtime_destroy(self.native);
            drop(Box::from_raw(self.state.as_ptr()));
            drop(Box::from_raw(self.files.as_ptr()));
        }
    }
}

unsafe extern "C" {
    fn ae_ui_runtime_create(state: *mut c_void, files: *mut c_void) -> *mut c_void;
    fn ae_ui_runtime_destroy(runtime: NonNull<c_void>);
    fn ae_ui_create(runtime: NonNull<c_void>, inbox: *mut c_void) -> *mut c_void;
    fn ae_ui_model_create(ui: NonNull<c_void>, name: *const c_char) -> u32;
    fn ae_ui_model_bind(ui: NonNull<c_void>, model: u32, field: *const c_char, node: *mut c_void) -> bool;
    fn ae_ui_model_event(ui: NonNull<c_void>, model: u32, name: *const c_char, event: u32) -> bool;
    fn ae_ui_model_dirty(ui: NonNull<c_void>, model: u32, field: *const c_char);
    fn ae_ui_reset(ui: NonNull<c_void>);
    fn ae_ui_reload(ui: NonNull<c_void>) -> bool;
    fn ae_ui_document(ui: NonNull<c_void>, op: i32, path: *const u8, len: usize) -> bool;
    fn ae_ui_render(ui: NonNull<c_void>, width: i32, height: i32) -> bool;
    fn ae_ui_scale(ui: NonNull<c_void>, pixels: f32) -> bool;
    fn ae_ui_pointer(ui: NonNull<c_void>, x: i32, y: i32, modifiers: i32) -> bool;
    fn ae_ui_button(ui: NonNull<c_void>, button: i32, down: bool, modifiers: i32) -> bool;
    fn ae_ui_wheel(ui: NonNull<c_void>, dx: f32, dy: f32, modifiers: i32) -> bool;
    fn ae_ui_hovering(ui: NonNull<c_void>) -> bool;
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
/// `op`: 0 paints (`mask` above 0 tests the clip mask), 1 sets the clip
/// mask, 2 sets its inverse, 3 intersects it.
#[unsafe(no_mangle)]
unsafe extern "C" fn ae_ui_triangles(
    state: *mut c_void,
    vertices: *const Vertex,
    count: usize,
    scissor: *const [i32; 4],
    texture: u64,
    op: i32,
    mask: i32,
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
    let op = match op {
        1 => Op::Mask(MaskOp::Set),
        2 => Op::Mask(MaskOp::SetInverse),
        3 => Op::Mask(MaskOp::Intersect),
        _ => Op::Paint {
            fill: match texture {
                0 => Fill::Color,
                ATLAS_TEXTURE => Fill::Text,
                id => match state.textures.get(&id) {
                    Some(image) => {
                        let next = state.images.len() as u32;
                        let index = *state.image_index.entry(id).or_insert(next);
                        if index == next {
                            state.images.push(image.clone());
                        }
                        Fill::Image(index)
                    }
                    // A texture RmlUi released or never had: skip the draw.
                    None => return,
                },
            },
            mask: u8::try_from(mask).unwrap_or(u8::MAX),
        },
    };
    state
        .vertices
        .extend_from_slice(unsafe { std::slice::from_raw_parts(vertices, count) });
    let clip = unsafe { scissor.as_ref() }.map(|&[left, top, right, bottom]| Clip {
        min: [left, top],
        max: [right, bottom],
    });
    if let Some(draw) = state.draws.last_mut().filter(|draw| draw.clip == clip && draw.op == op) {
        draw.vertices.end = end;
    } else {
        state.draws.push(Draw {
            vertices: start as u32..end,
            clip,
            op,
        });
    }
}

/// Keep `image` as a new texture; 0 when it is refused.
fn add_texture(state: &mut State, image: Result<Image>) -> u64 {
    match image {
        Ok(image) => {
            let id = state.next_texture;
            state.next_texture += 1;
            state.textures.insert(id, Arc::new(image));
            id
        }
        Err(error) => {
            eprintln!("UI image: {}", format!("{error:#}").escape_debug());
            missing_texture(state)
        }
    }
}

/// A handle with no image: draws with it are skipped. RmlUi keeps a failed
/// load (handle 0) failed until shutdown, but forgets a handle when the
/// package reloads, so the file is read again then.
fn missing_texture(state: &mut State) -> u64 {
    state.next_texture += 1;
    state.next_texture - 1
}

/// An image the bridge could not read through the file interface.
#[unsafe(no_mangle)]
unsafe extern "C" fn ae_ui_texture_missing(state: *mut c_void) -> u64 {
    missing_texture(unsafe { &mut *state.cast::<State>() })
}

fn decode_image(bytes: &[u8]) -> Result<Image> {
    let mut reader = image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format()?;
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_SIDE);
    limits.max_image_height = Some(MAX_IMAGE_SIDE);
    // The decoded RGBA8 image and the decoder's own copy.
    limits.max_alloc = Some(2 * 4 * u64::from(MAX_IMAGE_SIDE) * u64::from(MAX_IMAGE_SIDE));
    reader.limits(limits);
    let rgba = reader.decode()?.into_rgba8();
    let (width, height) = rgba.dimensions();
    ensure!(width > 0 && height > 0, "empty image");
    Ok(Image {
        size: [width, height],
        rgba: rgba.into_raw().into(),
        srgb: true,
        revision: 0,
    })
}

/// Decode a package image (PNG or JPEG) RmlUi read through the file
/// interface. Writes its size; returns its texture handle, which has no
/// image if decoding failed.
#[unsafe(no_mangle)]
unsafe extern "C" fn ae_ui_texture_load(
    state: *mut c_void,
    bytes: *const u8,
    len: usize,
    width: *mut i32,
    height: *mut i32,
) -> u64 {
    let state = unsafe { &mut *state.cast::<State>() };
    let image = decode_image(unsafe { std::slice::from_raw_parts(bytes, len) });
    if let Ok(image) = &image {
        unsafe {
            width.write(image.size[0] as i32);
            height.write(image.size[1] as i32);
        }
    }
    add_texture(state, image)
}

/// An image RmlUi made: premultiplied RGBA8, `width` by `height`.
#[unsafe(no_mangle)]
unsafe extern "C" fn ae_ui_texture_generate(
    state: *mut c_void,
    bytes: *const u8,
    len: usize,
    width: i32,
    height: i32,
) -> u64 {
    let state = unsafe { &mut *state.cast::<State>() };
    let pixels = unsafe { std::slice::from_raw_parts(bytes, len) };
    let image = (|| {
        let (width, height) = (u32::try_from(width)?, u32::try_from(height)?);
        ensure!(
            (1..=MAX_IMAGE_SIDE).contains(&width) && (1..=MAX_IMAGE_SIDE).contains(&height),
            "generated image is {width}x{height}"
        );
        ensure!(
            pixels.len() == 4 * width as usize * height as usize,
            "generated image size"
        );
        Ok(Image {
            size: [width, height],
            rgba: unpremultiply(pixels),
            srgb: true,
            revision: 0,
        })
    })();
    add_texture(state, image)
}

/// RmlUi hands over premultiplied pixels; the renderer premultiplies in
/// linear light after decoding sRGB, so it needs straight alpha.
fn unpremultiply(pixels: &[u8]) -> Box<[u8]> {
    pixels
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|&[r, g, b, alpha]| {
            let a = u32::from(alpha);
            let straight = |c: u8| {
                (u32::from(c) * 255 + a / 2)
                    .checked_div(a)
                    .map_or(0, |c| c.min(255) as u8)
            };
            [straight(r), straight(g), straight(b), alpha]
        })
        .collect()
}

#[unsafe(no_mangle)]
unsafe extern "C" fn ae_ui_texture_release(state: *mut c_void, texture: u64) {
    unsafe { &mut *state.cast::<State>() }.textures.remove(&texture);
}

#[derive(Clone, Copy, PartialEq)]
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

impl<'a> TextStyle<'a> {
    fn plain(family: &'a str, size: f32) -> Self {
        Self {
            family,
            size,
            weight: FontWeight::NORMAL,
            style: FontStyle::Normal,
            language: "",
            direction: BaseDirection::Auto,
            kerning: true,
            spacing: 0.0,
        }
    }

    fn unnamed(self) -> TextStyle<'static> {
        TextStyle {
            family: "",
            language: "",
            ..self
        }
    }
}

/// `text` in `style`, shaped now or before.
fn shape(state: &mut State, text: &str, style: &TextStyle<'_>) -> Rc<Layout> {
    state.layouts.get(&mut state.text, text, style, shape_new)
}

fn shape_new(system: &mut TextSystem, text: &str, style: &TextStyle<'_>) -> Layout {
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
        weight: FontWeight::new(weight as f32),
        style: if italic { FontStyle::Italic } else { FontStyle::Normal },
        ..TextStyle::plain(family, size as f32)
    };
    let layout = shape(state, "x", &style);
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
        let prior_width = shape(state, prefix, &style).full_width();
        let mut combined = String::with_capacity(prefix.len() + text.len());
        combined.push_str(prefix);
        combined.push_str(text);
        return (shape(state, &combined, &style).full_width() - prior_width).round() as i32;
    }
    let layout = shape(state, text, &style);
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
