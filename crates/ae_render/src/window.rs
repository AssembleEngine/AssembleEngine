//! SDL3 window and event pump (main thread only), and the Vulkan surface
//! factory behind `SurfaceSource` (§3.6). SDL never owns the Vulkan device or
//! swapchain; the render thread does. Resize, minimize and close are
//! reported as events for the caller to forward to the render thread.

use anyhow::{Result, anyhow, bail, ensure};
use ash::vk;
use sdl3_sys::everything as sdl;
use std::ffi::{CStr, CString, c_char};
use std::sync::Arc;

/// Creates the presentation surface for an instance. Implemented by the
/// windowing layer, so the decision for SDL3 stays reversible.
pub trait SurfaceSource {
    /// Instance extensions the surface needs.
    fn instance_extensions(&self) -> Result<Vec<*const c_char>>;
    fn create_surface(&self, entry: &ash::Entry, instance: &ash::Instance) -> Result<vk::SurfaceKHR>;
}

fn sdl_error() -> String {
    unsafe {
        let error = sdl::SDL_GetError();
        if error.is_null() {
            "unknown SDL error".to_string()
        } else {
            CStr::from_ptr(error).to_string_lossy().into_owned()
        }
    }
}

/// What the event pump saw since the last call.
///
/// `pump` fills the window fields and `inputs`. The world fields (`wheel`,
/// `drag`, `pressed`, `clicks`, `typing`) start empty: a router fills them
/// from the inputs the game UI did not take (`ae-client`'s `input::Router`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WindowEvents {
    pub quit: bool,
    /// The drawable size changed (pixels).
    pub resized: Option<(u32, u32)>,
    pub minimized: bool,
    /// Visible again (restored, shown, exposed, resized, focused), after
    /// the last minimize in this batch.
    pub restored: bool,
    /// SDL's HDR state for the window changed (`SDL_EVENT_WINDOW_HDR_STATE_CHANGED`).
    pub hdr_changed: bool,
    /// The window moved to another display, or the display list changed.
    pub display_changed: bool,
    /// Pointer, button, wheel, key and text input, in the order SDL saw it.
    pub inputs: Vec<Input>,
    /// Mouse wheel steps (positive: away from the user).
    pub wheel: f32,
    /// Mouse motion in window units while the right or middle button is held.
    pub drag: (f32, f32),
    /// Keys pressed in this batch (`keys::*` bits).
    pub pressed: u32,
    /// Mouse clicks (released within a few pixels of where pressed, so
    /// not a drag), in order; at most four per batch.
    pub clicks: [Option<Click>; 4],
    /// A UI text field has the keyboard: movement keys and toggles are off.
    pub typing: bool,
}

/// One input event. Positions are fractions of the window (0..1 from the
/// top-left), so they map onto drawable pixels at any pixel density.
/// `mods` holds [`mods`] bits.
#[derive(Clone, Debug, PartialEq)]
pub enum Input {
    /// The pointer moved; `dx`, `dy` in window units.
    Motion { x: f32, y: f32, dx: f32, dy: f32, mods: u8 },
    /// `button` in SDL numbering ([`Click::LEFT`], 2 middle, [`Click::RIGHT`]).
    Button {
        button: u8,
        down: bool,
        x: f32,
        y: f32,
        mods: u8,
    },
    /// Wheel steps at the pointer; `dy` positive away from the user.
    Wheel { x: f32, y: f32, dx: f32, dy: f32, mods: u8 },
    /// `key` is numbered as RmlUi's `KeyIdentifier` ([`ui_keys`]); `toggle`
    /// is the key's [`keys`] bit, or 0.
    Key {
        key: u8,
        toggle: u32,
        down: bool,
        repeat: bool,
        mods: u8,
    },
    /// Text typed while text input is on ([`SdlWindow::set_text_input`]).
    Text(String),
    /// The pointer left the window.
    Left,
    /// The window lost keyboard focus; buttons and keys held now are lost.
    FocusLost,
}

/// Modifier bits in [`Input`], numbered as RmlUi's `KeyModifier`.
pub mod mods {
    pub const CTRL: u8 = 1 << 0;
    pub const SHIFT: u8 = 1 << 1;
    pub const ALT: u8 = 1 << 2;
    pub const META: u8 = 1 << 3;
    pub const CAPS_LOCK: u8 = 1 << 4;
    pub const NUM_LOCK: u8 = 1 << 5;
}

/// Key numbers in [`Input::Key`] that callers test for.
pub mod ui_keys {
    pub const UNKNOWN: u8 = 0;
    pub const A: u8 = 12;
    pub const W: u8 = 34;
    pub const RETURN: u8 = 72;
    pub const ESCAPE: u8 = 81;
    pub const F11: u8 = 117;
}

/// A click: the button (`LEFT`, `RIGHT`, ...) and where, as fractions of
/// the window (0..1 from the top-left), independent of pixel density, and
/// whether shift or ctrl was held when it was released.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Click {
    pub button: u8,
    pub x: f32,
    pub y: f32,
    pub shift: bool,
    pub ctrl: bool,
}

impl Click {
    pub const LEFT: u8 = 1;
    pub const MIDDLE: u8 = 2;
    pub const RIGHT: u8 = 3;
}

/// Toggle keys reported in [`WindowEvents::pressed`].
pub mod keys {
    pub const T: u32 = 1 << 0;
    pub const L: u32 = 1 << 1;
    pub const G: u32 = 1 << 2;
    pub const C: u32 = 1 << 3;
    pub const PLUS: u32 = 1 << 4;
    pub const MINUS: u32 = 1 << 5;
    pub const P: u32 = 1 << 6;
    pub const V: u32 = 1 << 7;
    pub const M: u32 = 1 << 8;
    pub const B: u32 = 1 << 9;
    pub const LBRACKET: u32 = 1 << 10;
    pub const RBRACKET: u32 = 1 << 11;
    pub const N: u32 = 1 << 12;
    pub const O: u32 = 1 << 13;
    pub const H: u32 = 1 << 14;
    pub const X: u32 = 1 << 15;
    pub const PAUSE: u32 = 1 << 16;
    pub const Z: u32 = 1 << 17;
    pub const U: u32 = 1 << 18;
    pub const Y: u32 = 1 << 19;
    pub const F6: u32 = 1 << 20;
    pub const F7: u32 = 1 << 21;
    pub const F8: u32 = 1 << 22;
    pub const F9: u32 = 1 << 23;
}

/// Movement keys currently held: the arrows pan, with Ctrl Left/Right orbit
/// and Up/Down tilt; Page Up/Page Down raise and lower the orbit point, Home
/// returns it to the ground, Shift is faster. Letters are left to the game
/// (its client module gets every key event).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeldKeys {
    pub forward: bool,
    pub back: bool,
    pub left: bool,
    pub right: bool,
    pub orbit_left: bool,
    pub orbit_right: bool,
    pub tilt_up: bool,
    pub tilt_down: bool,
    pub raise: bool,
    pub lower: bool,
    pub ground: bool,
    pub fast: bool,
}

/// The application icon, embedded so a built binary needs no asset files:
/// `assets/icon.png` at 256 pixels a side. (KWin fails to pass the full
/// 1254 on to Plasma's taskbar, which then shows an empty slot.)
const ICON_PNG: &[u8] = include_bytes!("../../../assets/icon-256.png");

/// Sets `window`'s icon from the embedded PNG. A window without an icon is
/// still usable, so a broken icon only prints why it was skipped.
unsafe fn set_window_icon(window: *mut sdl::SDL_Window) {
    let stream = unsafe { sdl::SDL_IOFromConstMem(ICON_PNG.as_ptr().cast(), ICON_PNG.len()) };
    if stream.is_null() {
        eprintln!("window icon: {}", sdl_error());
        return;
    }
    let surface = unsafe { sdl::SDL_LoadPNG_IO(stream, true) };
    if surface.is_null() {
        eprintln!("window icon: {}", sdl_error());
        return;
    }
    unsafe {
        sdl::SDL_SetWindowIcon(window, surface);
        sdl::SDL_DestroySurface(surface);
    }
}

/// A pointer image: a PNG of `frames` square frames side by side, each
/// shown for `frame_ms`, `size` window units a side, clicking at `hot`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CursorSheet {
    pub png: Vec<u8>,
    pub frames: u32,
    pub frame_ms: u32,
    pub size: u32,
    pub hot: [u32; 2],
}

/// The most frames of a [`CursorSheet`], and the largest side of one.
const MAX_CURSOR_FRAMES: u32 = 64;
const MAX_CURSOR_SIDE: u32 = 256;

/// An SDL surface, destroyed when dropped.
struct Surface(*mut sdl::SDL_Surface);

impl Surface {
    fn new(raw: *mut sdl::SDL_Surface) -> Result<Self> {
        match raw.is_null() {
            true => bail!("{}", sdl_error()),
            false => Ok(Self(raw)),
        }
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        unsafe { sdl::SDL_DestroySurface(self.0) };
    }
}

/// `sheet`'s frames: each at its size in window units, with the image's own
/// pixels as its alternate when those are more (a scaled desktop's).
fn cursor_frames(sheet: &CursorSheet) -> Result<Vec<Surface>> {
    let CursorSheet { frames, size, hot, .. } = *sheet;
    ensure!((1..=MAX_CURSOR_FRAMES).contains(&frames), "{frames} frames");
    ensure!((1..=MAX_CURSOR_SIDE).contains(&size), "a size of {size}");
    ensure!(hot[0] < size && hot[1] < size, "a hot spot outside the image");
    let image = unsafe {
        let stream = sdl::SDL_IOFromConstMem(sheet.png.as_ptr().cast(), sheet.png.len());
        ensure!(!stream.is_null(), "{}", sdl_error());
        Surface::new(sdl::SDL_LoadPNG_IO(stream, true))?
    };
    let image = Surface::new(unsafe { sdl::SDL_ConvertSurface(image.0, sdl::SDL_PIXELFORMAT_ARGB8888) })?;
    let (w, h) = unsafe { ((*image.0).w, (*image.0).h) };
    ensure!(
        w == h * frames as i32 && (1..=MAX_CURSOR_SIDE as i32).contains(&h),
        "{w}x{h} pixels are not {frames} square frames of at most {MAX_CURSOR_SIDE}"
    );
    unsafe { sdl::SDL_SetSurfaceBlendMode(image.0, sdl::SDL_BLENDMODE_NONE) };
    (0..frames as i32)
        .map(|k| {
            let own = Surface::new(unsafe { sdl::SDL_CreateSurface(h, h, sdl::SDL_PIXELFORMAT_ARGB8888) })?;
            let from = sdl::SDL_Rect {
                x: k * h,
                y: 0,
                w: h,
                h,
            };
            ensure!(
                unsafe { sdl::SDL_BlitSurface(image.0, &from, own.0, std::ptr::null()) },
                "{}",
                sdl_error()
            );
            if h == size as i32 {
                return Ok(own);
            }
            let shown = Surface::new(unsafe {
                sdl::SDL_ScaleSurface(own.0, size as i32, size as i32, sdl::SDL_SCALEMODE_LINEAR)
            })?;
            // (The surface keeps its own reference.)
            if h > size as i32 {
                ensure!(
                    unsafe { sdl::SDL_AddSurfaceAlternateImage(shown.0, own.0) },
                    "{}",
                    sdl_error()
                );
            }
            Ok(shown)
        })
        .collect()
}

/// The SDL video subsystem plus one Vulkan-capable window. Not `Send`: SDL
/// requires window creation and event pumping on the main thread.
pub struct SdlWindow {
    window: *mut sdl::SDL_Window,
    /// Print window events (AE_RENDER_TRACE_EVENTS=1).
    trace: bool,
    /// SDL text input is on.
    text_input: bool,
    /// See [`Self::set_native_resolution`].
    native_resolution: bool,
    /// The drawable's size is another since the last pump, by our own doing.
    resized: bool,
    /// The pointer images made so far (null: one that failed).
    cursors: Vec<(Arc<CursorSheet>, *mut sdl::SDL_Cursor)>,
    _not_send: std::marker::PhantomData<*mut ()>,
}

impl SdlWindow {
    pub fn new(title: &str, width: u32, height: u32) -> Result<Self> {
        unsafe {
            if !sdl::SDL_Init(sdl::SDL_INIT_VIDEO) {
                bail!("SDL_Init failed: {}", sdl_error());
            }
            let title = CString::new(title)?;
            // (The last is fixed for the window's life, and lets it have the
            // display's own pixels; whether it takes them: `pixel_size`.)
            let flags = sdl::SDL_WINDOW_VULKAN | sdl::SDL_WINDOW_RESIZABLE | sdl::SDL_WINDOW_HIGH_PIXEL_DENSITY;
            let window = sdl::SDL_CreateWindow(title.as_ptr(), width as i32, height as i32, flags);
            if window.is_null() {
                let error = sdl_error();
                sdl::SDL_Quit();
                bail!("SDL_CreateWindow failed: {error}");
            }
            set_window_icon(window);
            Ok(Self {
                window,
                trace: std::env::var("AE_RENDER_TRACE_EVENTS").is_ok_and(|raw| raw.trim() == "1"),
                text_input: false,
                native_resolution: false,
                resized: false,
                cursors: Vec::new(),
                _not_send: std::marker::PhantomData,
            })
        }
    }

    /// The drawable's size: the display's own pixels, or the window's size in
    /// window units where the desktop is to enlarge the picture.
    pub fn pixel_size(&self) -> (u32, u32) {
        let (mut width, mut height) = (0, 0);
        unsafe {
            if !self.native_resolution && self.fitted() {
                sdl::SDL_GetWindowSize(self.window, &mut width, &mut height);
            } else {
                sdl::SDL_GetWindowSizeInPixels(self.window, &mut width, &mut height);
            }
        }
        (width.max(0) as u32, height.max(0) as u32)
    }

    /// Draw with the display's own pixels on a Wayland desktop scaled above
    /// 100%. Off, at first: draw at the window's size in window units, which
    /// the desktop enlarges. Elsewhere a window always has the display's own.
    /// The next [`Self::pump`] reports the new size.
    pub fn set_native_resolution(&mut self, on: bool) {
        self.resized |= on != self.native_resolution;
        self.native_resolution = on;
    }

    /// Whether the desktop fits a picture of any size to the window. (SDL
    /// gives a Wayland window a viewport as large as the window where the
    /// compositor has them; no other window has one.)
    fn fitted(&self) -> bool {
        unsafe {
            let props = sdl::SDL_GetWindowProperties(self.window);
            let viewport = sdl::SDL_PROP_WINDOW_WAYLAND_VIEWPORT_POINTER;
            !sdl::SDL_GetPointerProperty(props, viewport, std::ptr::null_mut()).is_null()
        }
    }

    /// The display's pixels to one of the picture's without the native
    /// resolution: 1.25 on a Wayland desktop at 125%. At 1 the native
    /// resolution changes nothing.
    pub fn native_scale(&self) -> f32 {
        if !self.fitted() {
            return 1.0;
        }
        // (0: SDL cannot tell.)
        match unsafe { sdl::SDL_GetWindowPixelDensity(self.window) } {
            density if density > 0.0 => density,
            _ => 1.0,
        }
    }

    /// The window size in window units (SDL's logical size, the units of
    /// motion deltas).
    pub fn size(&self) -> (f32, f32) {
        let (mut width, mut height) = (0, 0);
        unsafe { sdl::SDL_GetWindowSize(self.window, &mut width, &mut height) };
        (width.max(1) as f32, height.max(1) as f32)
    }

    /// How many of the drawable's pixels the desktop's scale setting makes
    /// of one at 100%: 1.5 for 150%. 1 where the desktop enlarges the
    /// window's picture itself ([`Self::enlarged`]).
    pub fn desktop_scale(&self) -> f32 {
        // (0: SDL cannot tell.)
        match unsafe { sdl::SDL_GetWindowDisplayScale(self.window) } {
            scale if scale > 0.0 => scale / self.enlarged(),
            _ => 1.0,
        }
    }

    /// How many times larger than drawn the desktop shows the window's
    /// picture: 1.25 on a Wayland desktop at 125%, without the native
    /// resolution. 1 where the drawable has the display's pixels.
    pub fn enlarged(&self) -> f32 {
        match self.native_resolution {
            true => 1.0,
            false => self.native_scale(),
        }
    }

    /// The mouse cursor's position as fractions of the window (0..1 from the
    /// top-left, in the same units as [`Click`]). A position is available only
    /// when this window has mouse focus and the cursor is within its bounds.
    pub fn cursor(&self) -> Option<(f32, f32)> {
        if unsafe { sdl::SDL_GetMouseFocus() } != self.window {
            return None;
        }
        let (mut x, mut y) = (0.0, 0.0);
        unsafe { sdl::SDL_GetMouseState(&mut x, &mut y) };
        let (mut width, mut height) = (0, 0);
        if !unsafe { sdl::SDL_GetWindowSize(self.window, &mut width, &mut height) } {
            return None;
        }
        let (width, height) = (width as f32, height as f32);
        ((0.0..width).contains(&x) && (0.0..height).contains(&y)).then(|| (x / width, y / height))
    }

    /// The SDL window handle, for display queries (`crate::display`).
    pub(crate) fn raw(&self) -> *mut sdl::SDL_Window {
        self.window
    }

    /// Request a window size (logical units). Used by the exercise mode.
    pub fn set_size(&mut self, width: u32, height: u32) {
        unsafe { sdl::SDL_SetWindowSize(self.window, width as i32, height as i32) };
    }

    pub fn set_title(&mut self, title: &str) {
        if let Ok(title) = CString::new(title) {
            unsafe { sdl::SDL_SetWindowTitle(self.window, title.as_ptr()) };
        }
    }

    pub fn minimize(&mut self) {
        unsafe { sdl::SDL_MinimizeWindow(self.window) };
    }

    pub fn restore(&mut self) {
        unsafe { sdl::SDL_RestoreWindow(self.window) };
    }

    /// Maximize the window (the desktop's work area).
    pub fn maximize(&mut self) {
        unsafe {
            sdl::SDL_MaximizeWindow(self.window);
            sdl::SDL_SyncWindow(self.window);
        }
    }

    /// Cover the whole screen, or be a window again (maximized, if it was).
    /// It stays a window without borders at the desktop's resolution: the
    /// display's mode is left alone, so other windows can come in front of it
    /// (Alt+Tab) and SDL does not minimize it when it loses the focus.
    pub fn set_fullscreen(&mut self, on: bool) {
        unsafe {
            if !sdl::SDL_SetWindowFullscreen(self.window, on) {
                eprintln!("window: fullscreen {on}: {}", sdl_error());
            }
            sdl::SDL_SyncWindow(self.window);
        }
    }

    /// Whether the window covers the whole screen now, whoever asked for it.
    pub fn fullscreen(&self) -> bool {
        unsafe { sdl::SDL_GetWindowFlags(self.window) }.0 & sdl::SDL_WINDOW_FULLSCREEN.0 != 0
    }

    /// Movement keys held now.
    pub fn held(&self) -> HeldKeys {
        let mut count = 0;
        let state = unsafe { sdl::SDL_GetKeyboardState(&mut count) };
        if state.is_null() {
            return HeldKeys::default();
        }
        let state = unsafe { std::slice::from_raw_parts(state, count.max(0) as usize) };
        let down = |code: sdl::SDL_Scancode| state.get(code.0 as usize).copied().unwrap_or(false);
        let ctrl = down(sdl::SDL_SCANCODE_LCTRL) || down(sdl::SDL_SCANCODE_RCTRL);
        let (up, below) = (down(sdl::SDL_SCANCODE_UP), down(sdl::SDL_SCANCODE_DOWN));
        let (left, right) = (down(sdl::SDL_SCANCODE_LEFT), down(sdl::SDL_SCANCODE_RIGHT));
        HeldKeys {
            forward: up && !ctrl,
            back: below && !ctrl,
            left: left && !ctrl,
            right: right && !ctrl,
            orbit_left: left && ctrl,
            orbit_right: right && ctrl,
            tilt_up: up && ctrl,
            tilt_down: below && ctrl,
            raise: down(sdl::SDL_SCANCODE_PAGEUP),
            lower: down(sdl::SDL_SCANCODE_PAGEDOWN),
            ground: down(sdl::SDL_SCANCODE_HOME),
            fast: down(sdl::SDL_SCANCODE_LSHIFT) || down(sdl::SDL_SCANCODE_RSHIFT),
        }
    }

    /// Show the pointer as `sheet` (`None`: the system's). One that cannot
    /// be shown is reported once and leaves the system's.
    pub fn set_cursor(&mut self, sheet: Option<&Arc<CursorSheet>>) {
        let cursor = sheet.map_or(std::ptr::null_mut(), |sheet| self.cursor_of(sheet));
        unsafe {
            sdl::SDL_SetCursor(match cursor.is_null() {
                true => sdl::SDL_GetDefaultCursor(),
                false => cursor,
            });
        }
    }

    fn cursor_of(&mut self, sheet: &Arc<CursorSheet>) -> *mut sdl::SDL_Cursor {
        if let Some((_, cursor)) = self.cursors.iter().find(|(made, _)| Arc::ptr_eq(made, sheet)) {
            return *cursor;
        }
        let made = cursor_frames(sheet).and_then(|surfaces| {
            let mut frames: Vec<_> = surfaces
                .iter()
                .map(|surface| sdl::SDL_CursorFrameInfo {
                    surface: surface.0,
                    duration: sheet.frame_ms.max(1),
                })
                .collect();
            let [x, y] = sheet.hot.map(|v| v as i32);
            let cursor = unsafe { sdl::SDL_CreateAnimatedCursor(frames.as_mut_ptr(), frames.len() as i32, x, y) };
            ensure!(!cursor.is_null(), "{}", sdl_error());
            Ok(cursor)
        });
        let cursor = made.unwrap_or_else(|error| {
            eprintln!("cursor: {error:#}");
            std::ptr::null_mut()
        });
        self.cursors.push((sheet.clone(), cursor));
        cursor
    }

    /// Turn SDL text input (and an IME, where there is one) on or off. On
    /// while a UI text field has focus, so other typing stays plain keys.
    pub fn set_text_input(&mut self, on: bool) {
        if on != self.text_input {
            self.text_input = on;
            unsafe {
                if on {
                    sdl::SDL_StartTextInput(self.window);
                } else {
                    sdl::SDL_StopTextInput(self.window);
                }
            }
        }
    }

    /// Drain pending events without blocking.
    pub fn pump(&mut self) -> WindowEvents {
        let mut events = WindowEvents::default();
        let mut resized = std::mem::take(&mut self.resized);
        let mut event = std::mem::MaybeUninit::<sdl::SDL_Event>::zeroed();
        let (width, height) = self.size();
        let mods = || modifiers(unsafe { sdl::SDL_GetModState() });
        unsafe {
            while sdl::SDL_PollEvent(event.as_mut_ptr()) {
                let event = event.assume_init_ref();
                let kind = sdl::SDL_EventType(event.r#type);
                if self.trace && (0x200..0x300).contains(&event.r#type) {
                    eprintln!(
                        "[window] event {:#x} data {} {}",
                        event.r#type, event.window.data1, event.window.data2
                    );
                }
                if kind == sdl::SDL_EVENT_QUIT || kind == sdl::SDL_EVENT_WINDOW_CLOSE_REQUESTED {
                    events.quit = true;
                } else if kind == sdl::SDL_EVENT_KEY_DOWN || kind == sdl::SDL_EVENT_KEY_UP {
                    events.inputs.push(Input::Key {
                        key: ui_key(event.key.key),
                        toggle: toggle(event.key.key, modifiers(event.key.r#mod)),
                        down: event.key.down,
                        repeat: event.key.repeat,
                        mods: modifiers(event.key.r#mod),
                    });
                } else if kind == sdl::SDL_EVENT_TEXT_INPUT {
                    if !event.text.text.is_null() {
                        let text = CStr::from_ptr(event.text.text).to_string_lossy().into_owned();
                        events.inputs.push(Input::Text(text));
                    }
                } else if kind == sdl::SDL_EVENT_MOUSE_BUTTON_DOWN || kind == sdl::SDL_EVENT_MOUSE_BUTTON_UP {
                    events.inputs.push(Input::Button {
                        button: event.button.button,
                        down: event.button.down,
                        x: event.button.x / width,
                        y: event.button.y / height,
                        mods: mods(),
                    });
                } else if kind == sdl::SDL_EVENT_MOUSE_WHEEL {
                    events.inputs.push(Input::Wheel {
                        x: event.wheel.mouse_x / width,
                        y: event.wheel.mouse_y / height,
                        dx: event.wheel.x,
                        dy: event.wheel.y,
                        mods: mods(),
                    });
                } else if kind == sdl::SDL_EVENT_MOUSE_MOTION {
                    events.inputs.push(Input::Motion {
                        x: event.motion.x / width,
                        y: event.motion.y / height,
                        dx: event.motion.xrel,
                        dy: event.motion.yrel,
                        mods: mods(),
                    });
                } else if kind == sdl::SDL_EVENT_WINDOW_MOUSE_LEAVE {
                    events.inputs.push(Input::Left);
                } else if kind == sdl::SDL_EVENT_WINDOW_FOCUS_LOST {
                    events.inputs.push(Input::FocusLost);
                } else if kind == sdl::SDL_EVENT_WINDOW_HDR_STATE_CHANGED {
                    events.hdr_changed = true;
                } else if kind == sdl::SDL_EVENT_WINDOW_DISPLAY_CHANGED
                    || kind == sdl::SDL_EVENT_DISPLAY_ADDED
                    || kind == sdl::SDL_EVENT_DISPLAY_REMOVED
                    || kind == sdl::SDL_EVENT_DISPLAY_MOVED
                    || kind == sdl::SDL_EVENT_DISPLAY_DESKTOP_MODE_CHANGED
                    || kind == sdl::SDL_EVENT_DISPLAY_CURRENT_MODE_CHANGED
                {
                    events.display_changed = true;
                } else if kind == sdl::SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED || kind == sdl::SDL_EVENT_WINDOW_RESIZED {
                    // (Either one: the drawable's size may be in either's units.)
                    resized = true;
                    events.restored = true;
                } else if kind == sdl::SDL_EVENT_WINDOW_MINIMIZED {
                    events.minimized = true;
                    events.restored = false;
                } else if kind == sdl::SDL_EVENT_WINDOW_RESTORED
                    || kind == sdl::SDL_EVENT_WINDOW_SHOWN
                    || kind == sdl::SDL_EVENT_WINDOW_EXPOSED
                    || kind == sdl::SDL_EVENT_WINDOW_MAXIMIZED
                    || kind == sdl::SDL_EVENT_WINDOW_FOCUS_GAINED
                {
                    // Wayland never reports RESTORED after a minimize; any
                    // sign that the window is visible again counts.
                    events.restored = true;
                }
            }
        }
        events.resized = resized.then(|| self.pixel_size());
        events
    }
}

fn modifiers(state: sdl::SDL_Keymod) -> u8 {
    let held = |mask: sdl::SDL_Keymod| state.0 & mask.0 != 0;
    let mut bits = 0;
    for (mask, bit) in [
        (sdl::SDL_KMOD_CTRL, mods::CTRL),
        (sdl::SDL_KMOD_SHIFT, mods::SHIFT),
        (sdl::SDL_KMOD_ALT, mods::ALT),
        (sdl::SDL_KMOD_GUI, mods::META),
        (sdl::SDL_KMOD_CAPS, mods::CAPS_LOCK),
        (sdl::SDL_KMOD_NUM, mods::NUM_LOCK),
    ] {
        if held(mask) {
            bits |= bit;
        }
    }
    bits
}

/// The [`keys`] bit of a toggle key, or 0. A letter toggles only with Ctrl
/// (`held`, [`mods`]): plain letters are the game's.
fn toggle(key: sdl::SDL_Keycode, held: u8) -> u32 {
    let letter = (sdl::SDLK_A.0..=sdl::SDLK_Z.0).contains(&key.0);
    if letter && held & mods::CTRL == 0 {
        return 0;
    }
    match key {
        sdl::SDLK_T => keys::T,
        sdl::SDLK_L => keys::L,
        sdl::SDLK_G => keys::G,
        sdl::SDLK_C => keys::C,
        sdl::SDLK_P => keys::P,
        sdl::SDLK_V => keys::V,
        sdl::SDLK_M => keys::M,
        sdl::SDLK_B => keys::B,
        sdl::SDLK_N => keys::N,
        sdl::SDLK_O => keys::O,
        sdl::SDLK_Y => keys::Y,
        sdl::SDLK_F6 => keys::F6,
        sdl::SDLK_F7 => keys::F7,
        sdl::SDLK_F8 => keys::F8,
        sdl::SDLK_F9 => keys::F9,
        sdl::SDLK_H => keys::H,
        sdl::SDLK_X => keys::X,
        sdl::SDLK_PAUSE => keys::PAUSE,
        sdl::SDLK_Z => keys::Z,
        sdl::SDLK_U => keys::U,
        sdl::SDLK_EQUALS | sdl::SDLK_PLUS | sdl::SDLK_KP_PLUS => keys::PLUS,
        sdl::SDLK_MINUS | sdl::SDLK_KP_MINUS => keys::MINUS,
        sdl::SDLK_LEFTBRACKET => keys::LBRACKET,
        sdl::SDLK_RIGHTBRACKET => keys::RBRACKET,
        _ => 0,
    }
}

/// An SDL key in RmlUi's `KeyIdentifier` numbering, after RmlUi's own SDL
/// backend (`RmlSDL::ConvertKey`).
fn ui_key(key: sdl::SDL_Keycode) -> u8 {
    let code = key.0;
    let offset = |first: sdl::SDL_Keycode, base: u8| base + (code - first.0) as u8;
    match key {
        _ if (sdl::SDLK_A.0..=sdl::SDLK_Z.0).contains(&code) => offset(sdl::SDLK_A, ui_keys::A),
        _ if (sdl::SDLK_0.0..=sdl::SDLK_9.0).contains(&code) => offset(sdl::SDLK_0, 2),
        _ if (sdl::SDLK_KP_1.0..=sdl::SDLK_KP_9.0).contains(&code) => offset(sdl::SDLK_KP_1, 52),
        _ if (sdl::SDLK_F1.0..=sdl::SDLK_F12.0).contains(&code) => offset(sdl::SDLK_F1, 107),
        _ if (sdl::SDLK_F13.0..=sdl::SDLK_F15.0).contains(&code) => offset(sdl::SDLK_F13, 119),
        sdl::SDLK_SPACE => 1,
        sdl::SDLK_SEMICOLON => 38,
        sdl::SDLK_PLUS | sdl::SDLK_EQUALS => 39,
        sdl::SDLK_COMMA => 40,
        sdl::SDLK_MINUS => 41,
        sdl::SDLK_PERIOD => 42,
        sdl::SDLK_SLASH => 43,
        sdl::SDLK_GRAVE => 44,
        sdl::SDLK_LEFTBRACKET => 45,
        sdl::SDLK_BACKSLASH => 46,
        sdl::SDLK_RIGHTBRACKET => 47,
        sdl::SDLK_APOSTROPHE | sdl::SDLK_DBLAPOSTROPHE => 48,
        sdl::SDLK_KP_0 => 51,
        sdl::SDLK_KP_ENTER => 61,
        sdl::SDLK_KP_MULTIPLY => 62,
        sdl::SDLK_KP_PLUS => 63,
        sdl::SDLK_KP_MINUS => 65,
        sdl::SDLK_KP_PERIOD => 66,
        sdl::SDLK_KP_DIVIDE => 67,
        sdl::SDLK_KP_EQUALS => 68,
        sdl::SDLK_BACKSPACE => 69,
        sdl::SDLK_TAB => 70,
        sdl::SDLK_CLEAR => 71,
        sdl::SDLK_RETURN => ui_keys::RETURN,
        sdl::SDLK_PAUSE => 73,
        sdl::SDLK_CAPSLOCK => 74,
        sdl::SDLK_ESCAPE => ui_keys::ESCAPE,
        sdl::SDLK_PAGEUP => 86,
        sdl::SDLK_PAGEDOWN => 87,
        sdl::SDLK_END => 88,
        sdl::SDLK_HOME => 89,
        sdl::SDLK_LEFT => 90,
        sdl::SDLK_UP => 91,
        sdl::SDLK_RIGHT => 92,
        sdl::SDLK_DOWN => 93,
        sdl::SDLK_INSERT => 98,
        sdl::SDLK_DELETE => 99,
        sdl::SDLK_HELP => 100,
        sdl::SDLK_NUMLOCKCLEAR => 131,
        sdl::SDLK_SCROLLLOCK => 132,
        sdl::SDLK_LSHIFT => 138,
        sdl::SDLK_RSHIFT => 139,
        sdl::SDLK_LCTRL => 140,
        sdl::SDLK_RCTRL => 141,
        sdl::SDLK_LALT => 142,
        sdl::SDLK_RALT => 143,
        sdl::SDLK_LGUI => 175,
        sdl::SDLK_RGUI => 176,
        _ => ui_keys::UNKNOWN,
    }
}

impl SurfaceSource for SdlWindow {
    fn instance_extensions(&self) -> Result<Vec<*const c_char>> {
        let mut count = 0u32;
        let names = unsafe { sdl::SDL_Vulkan_GetInstanceExtensions(&mut count) };
        if names.is_null() {
            bail!("SDL_Vulkan_GetInstanceExtensions failed: {}", sdl_error());
        }
        // SDL owns the array for the lifetime of the video subsystem.
        Ok(unsafe { std::slice::from_raw_parts(names, count as usize) }.to_vec())
    }

    fn create_surface(&self, _entry: &ash::Entry, instance: &ash::Instance) -> Result<vk::SurfaceKHR> {
        let mut surface = vk::SurfaceKHR::null();
        let ok =
            unsafe { sdl::SDL_Vulkan_CreateSurface(self.window, instance.handle(), std::ptr::null(), &mut surface) };
        if !ok {
            return Err(anyhow!("SDL_Vulkan_CreateSurface failed: {}", sdl_error()));
        }
        Ok(surface)
    }
}

impl Drop for SdlWindow {
    fn drop(&mut self) {
        unsafe {
            sdl::SDL_DestroyWindow(self.window);
            sdl::SDL_Quit();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A strip is cut into its frames, shown at their size with the
    /// image's own pixels as the alternate; one that does not fit its
    /// numbers is refused.
    #[test]
    fn a_cursor_strip_is_cut_into_frames() {
        // Three frames of 8 pixels, each of one colour.
        let colors = [[255u8, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 128]];
        let image = image::RgbaImage::from_fn(24, 8, |x, _| image::Rgba(colors[x as usize / 8]));
        let mut png = std::io::Cursor::new(Vec::new());
        image.write_to(&mut png, image::ImageFormat::Png).unwrap();
        let sheet = CursorSheet {
            png: png.into_inner(),
            frames: 3,
            frame_ms: 70,
            size: 4,
            hot: [2, 2],
        };
        let frames = cursor_frames(&sheet).unwrap();
        assert_eq!(frames.len(), 3);
        for (frame, color) in frames.iter().zip(colors) {
            let mut count = 0;
            let images = unsafe { sdl::SDL_GetSurfaceImages(frame.0, &mut count) };
            let sides: Vec<i32> = (0..count as usize).map(|k| unsafe { (**images.add(k)).w }).collect();
            unsafe { sdl::SDL_free(images.cast()) };
            assert_eq!(sides, [4, 8]);
            let mut c = [0u8; 4];
            let [r, g, b, a] = &mut c;
            assert!(unsafe { sdl::SDL_ReadSurfacePixel(frame.0, 1, 1, r, g, b, a) });
            assert_eq!(c, color);
        }
        for bad in [
            CursorSheet {
                frames: 2,
                ..sheet.clone()
            },
            CursorSheet {
                frames: 0,
                ..sheet.clone()
            },
            CursorSheet {
                hot: [4, 0],
                ..sheet.clone()
            },
            CursorSheet {
                png: vec![1, 2, 3],
                ..sheet.clone()
            },
        ] {
            assert!(cursor_frames(&bad).is_err());
        }
    }

    #[test]
    fn sdl_keys_and_modifiers_map_to_rmlui_numbers() {
        for (key, id) in [
            (sdl::SDLK_A, 12),
            (sdl::SDLK_Z, 37),
            (sdl::SDLK_0, 2),
            (sdl::SDLK_9, 11),
            (sdl::SDLK_KP_0, 51),
            (sdl::SDLK_KP_1, 52),
            (sdl::SDLK_KP_9, 60),
            (sdl::SDLK_F1, 107),
            (sdl::SDLK_F12, 118),
            (sdl::SDLK_F13, 119),
            (sdl::SDLK_ESCAPE, ui_keys::ESCAPE),
            (sdl::SDLK_RETURN, ui_keys::RETURN),
            (sdl::SDLK_BACKSPACE, 69),
            (sdl::SDLK_LEFT, 90),
            (sdl::SDLK_RGUI, 176),
            (sdl::SDLK_CAPSLOCK, 74),
        ] {
            assert_eq!(ui_key(key), id, "keycode {:#x}", key.0);
        }
        assert_eq!(toggle(sdl::SDLK_T, mods::CTRL), keys::T);
        assert_eq!(toggle(sdl::SDLK_T, 0), 0);
        assert_eq!(toggle(sdl::SDLK_W, mods::CTRL), 0);
        assert_eq!(toggle(sdl::SDLK_F8, 0), keys::F8);
        assert_eq!(toggle(sdl::SDLK_PAUSE, 0), keys::PAUSE);
        let state = sdl::SDL_Keymod(sdl::SDL_KMOD_LCTRL.0 | sdl::SDL_KMOD_RSHIFT.0 | sdl::SDL_KMOD_CAPS.0);
        assert_eq!(modifiers(state), mods::CTRL | mods::SHIFT | mods::CAPS_LOCK);
    }
}
