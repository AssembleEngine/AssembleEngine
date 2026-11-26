//! Retained RML/RCSS on the client thread. Vulkan consumes owned snapshots
//! of the ordered UI triangles and the engine's MSDF atlas.

pub mod widget;

use ae_text::parley::{BaseDirection, FontStyle, FontWeight, layout::FontMetrics, style::StyleProperty};
use ae_text::{Atlas, Layout, TextSystem};
use anyhow::{Result, bail, ensure};
use std::ffi::{CStr, c_char, c_void};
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

pub struct Document {
    native: NonNull<c_void>,
    state: NonNull<State>,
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

impl Document {
    /// Start the process-wide RmlUi runtime and bind read-only string fields
    /// under the `hud` data model. All C++ work stays on the creating thread.
    pub fn new(fields: &[&CStr]) -> Result<Self> {
        let runtime = RUNTIME
            .try_lock()
            .map_err(|_| anyhow::anyhow!("RmlUi is already in use"))?;
        let state = Box::new(State {
            text: TextSystem::new(true),
            atlas: Atlas::new(2048)?,
            image: None,
            vertices: Vec::new(),
            draws: Vec::new(),
            error: None,
        });
        let fields: Vec<_> = fields.iter().map(|name| name.as_ptr()).collect();
        // Keep the same allocation and pointer for every native callback.
        let state = NonNull::from(Box::leak(state));
        let native = unsafe { ae_ui_create(state.as_ptr().cast(), fields.as_ptr(), fields.len()) };
        let Some(native) = NonNull::new(native) else {
            unsafe { drop(Box::from_raw(state.as_ptr())) };
            bail!("initialize RmlUi");
        };
        Ok(Self {
            native,
            state,
            _runtime: runtime,
        })
    }

    /// Replace the document with trusted RML from memory. Styles can be embedded.
    pub fn load(&mut self, rml: &str) -> Result<()> {
        ensure!(
            unsafe { ae_ui_load(self.native, rml.as_ptr(), rml.len()) },
            "load RML document"
        );
        Ok(())
    }

    pub fn set(&mut self, field: &CStr, value: &str) -> Result<()> {
        ensure!(
            unsafe { ae_ui_set(self.native, field.as_ptr(), value.as_ptr(), value.len()) },
            "unknown UI field {field:?}"
        );
        Ok(())
    }

    /// Update the window-space hover target. Returns true if its style may change.
    pub fn pointer(&mut self, position: Option<[i32; 2]>) -> bool {
        let [x, y] = position.unwrap_or([-1, -1]);
        unsafe { ae_ui_pointer(self.native, x, y) }
    }

    /// Send a completed left click and return the document's action ID.
    pub fn click(&mut self, [x, y]: [i32; 2]) -> Option<u64> {
        let action = unsafe { ae_ui_click(self.native, x, y) };
        (action != 0).then_some(action)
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

fn atlas_image(atlas: &Atlas) -> AtlasImage {
    AtlasImage {
        size: atlas.size(),
        rgba: atlas.rgba().into(),
    }
}

impl Drop for Document {
    fn drop(&mut self) {
        // Shutdown releases RmlUi's meshes and callbacks while State still exists.
        unsafe {
            ae_ui_destroy(self.native);
            drop(Box::from_raw(self.state.as_ptr()));
        }
    }
}

unsafe extern "C" {
    fn ae_ui_create(state: *mut c_void, fields: *const *const c_char, count: usize) -> *mut c_void;
    fn ae_ui_load(ui: NonNull<c_void>, rml: *const u8, len: usize) -> bool;
    fn ae_ui_set(ui: NonNull<c_void>, name: *const c_char, value: *const u8, len: usize) -> bool;
    fn ae_ui_render(ui: NonNull<c_void>, width: i32, height: i32) -> bool;
    fn ae_ui_pointer(ui: NonNull<c_void>, x: i32, y: i32) -> bool;
    fn ae_ui_click(ui: NonNull<c_void>, x: i32, y: i32) -> u64;
    fn ae_ui_invalidate_fonts();
    fn ae_ui_destroy(ui: NonNull<c_void>);
    fn ae_ui_add_quad(mesh: *mut c_void, bounds: *const [f32; 4], uv: *const [f32; 4], color: u32);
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
