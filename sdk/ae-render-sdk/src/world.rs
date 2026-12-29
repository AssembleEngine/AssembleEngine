//! The render world as a client module reads it: R, the newest frame the
//! sim's stream system published, in the module's own memory (the engine's
//! `ae_world` imports; `ae_store::render` on the host).
//!
//! ```ignore
//! if let Some(frame) = world::acquire() {
//!     let units = world::Query::new(&[POSITION, POSITION_PREV]);
//!     for chunk in units.chunks() {
//!         let (now, prev) = unsafe { (chunk.column::<[f32; 2]>(0), chunk.column::<[f32; 2]>(1)) };
//!         // ...
//!     }
//! }
//! ```
//!
//! [`acquire`] once per frame moves R to the newest published frame; until
//! the next acquire, every query reads that same frame. Components are named
//! by their stable ids (`name_id` of the type name; an interpolated
//! component's previous-tick shadow is `name_id("<Name>.prev")`).

/// The frame R holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Frame {
    /// The sim tick it was streamed after.
    pub tick: u64,
    /// Microseconds since it was published, at the acquire.
    pub age_us: u64,
    /// The sim's tick in wall-time microseconds at its speed: interpolate
    /// over it (0: no interpolation).
    pub period_us: u64,
    /// The observer it was streamed for (the game's meaning).
    pub observer: u32,
}

impl Frame {
    /// How far the drawn time is from the previous tick to this one (0..1).
    pub fn alpha(&self) -> f32 {
        if self.period_us == 0 {
            return 1.0;
        }
        (self.age_us as f64 / self.period_us as f64).clamp(0.0, 1.0) as f32
    }
}

/// Make the newest published frame R; `None` before the first (or with no
/// render world).
pub fn acquire() -> Option<Frame> {
    let mut header = [0u64; 4];
    let got = unsafe { host::acquire(header.as_mut_ptr() as usize as u32) };
    (got != 0).then_some(Frame {
        tick: header[0],
        age_us: header[1],
        period_us: header[2],
        observer: header[3] as u32,
    })
}

/// Which of the render world's stores ([`STORES`]) the frame read is in. The
/// worker ([`crate::scene_ahead!`]) and, once it has acquired the frame, the
/// render thread get the same one, and nobody else has it meanwhile: a place
/// per store hands over what the worker made of the frame.
pub fn store() -> usize {
    unsafe { host::store() as usize }
}

/// The render world's stores.
pub const STORES: usize = 4;

/// The worker may take its next frame: what it made of the one acquired is
/// taken. Said when the frame's `update` and passes are done if not before.
/// `ahead`: the tick is drawn from that, not from what the render thread made
/// itself (the engine counts both).
pub fn go_on(ahead: bool) {
    unsafe { host::go_on(ahead as u32) }
}

/// Most components a query names.
pub const MAX_COMPONENTS: usize = 16;

/// A query of R: the rows holding every one of its components.
#[derive(Clone, Debug)]
pub struct Query {
    handle: u32,
    ids: [u64; MAX_COMPONENTS],
    len: usize,
}

impl Query {
    /// A query for `ids` (at most [`MAX_COMPONENTS`]); its chunks' columns
    /// come in this order. One naming a component the world does not have
    /// matches nothing.
    pub fn new(ids: &[u64]) -> Self {
        assert!(!ids.is_empty() && ids.len() <= MAX_COMPONENTS, "1..=16 components");
        let mut own = [0u64; MAX_COMPONENTS];
        own[..ids.len()].copy_from_slice(ids);
        let handle = unsafe { host::query(own.as_ptr() as usize as u32, ids.len() as u32) };
        Self {
            handle,
            ids: own,
            len: ids.len(),
        }
    }

    /// R's chunks this query matches (one page of one archetype each).
    pub fn chunks(&self) -> Vec<Chunk> {
        if self.handle == 0 {
            return Vec::new();
        }
        let words = 2 + self.len;
        let mut cap = 64usize;
        loop {
            let mut buf = vec![0u32; cap * words];
            let total = unsafe {
                host::chunks(
                    self.handle,
                    self.ids.as_ptr() as usize as u32,
                    self.len as u32,
                    buf.as_mut_ptr() as usize as u32,
                    cap as u32,
                )
            } as usize;
            if total > cap {
                cap = total;
                continue;
            }
            return buf
                .chunks_exact(words)
                .take(total)
                .map(|r| {
                    let mut columns = [0u32; MAX_COMPONENTS];
                    columns[..self.len].copy_from_slice(&r[2..]);
                    Chunk {
                        rows: r[0] as usize,
                        entities: r[1],
                        columns,
                        len: self.len,
                    }
                })
                .collect();
        }
    }
}

/// Rows of one archetype on one page of R.
#[derive(Clone, Copy, Debug)]
pub struct Chunk {
    pub rows: usize,
    entities: u32,
    columns: [u32; MAX_COMPONENTS],
    len: usize,
}

impl Chunk {
    /// The rows' entity ids (the stream system's: sim ids or its own).
    pub fn entities(&self) -> &[u64] {
        unsafe { core::slice::from_raw_parts(self.entities as usize as *const u64, self.rows) }
    }

    /// Column `k` of the query's components.
    ///
    /// # Safety
    ///
    /// `T` must be the component's layout. The column stays valid until the
    /// next [`acquire`].
    pub unsafe fn column<T: Copy>(&self, k: usize) -> &[T] {
        assert!(k < self.len, "the query has {} components", self.len);
        unsafe { core::slice::from_raw_parts(self.columns[k] as usize as *const T, self.rows) }
    }
}

/// The frame's value of singleton `id` (a world's one value of no entity:
/// `ae_sdk::Singleton::ID`), copied out; `None` when the frame has none.
///
/// # Safety
///
/// `T` must be the singleton's layout.
pub unsafe fn single<T: Copy>(id: u64) -> Option<T> {
    match unsafe { host::single(id) } {
        0 => None,
        at => Some(unsafe { *(at as usize as *const T) }),
    }
}

/// Each of `ids`' parent in R (0: a root, or not in R), in order.
pub fn parents(ids: &[u64]) -> Vec<u64> {
    let mut out = vec![0u64; ids.len()];
    if !ids.is_empty() {
        unsafe {
            host::parents(
                ids.as_ptr() as usize as u32,
                ids.len() as u32,
                out.as_mut_ptr() as usize as u32,
            )
        };
    }
    out
}

/// `entity`'s children in R.
pub fn children(entity: u64) -> Vec<u64> {
    let mut cap = 8usize;
    loop {
        let mut out = vec![0u64; cap];
        let n = unsafe { host::children(entity, out.as_mut_ptr() as usize as u32, cap as u32) } as usize;
        if n <= cap {
            out.truncate(n);
            return out;
        }
        cap = n;
    }
}

#[cfg(target_family = "wasm")]
mod host {
    #[link(wasm_import_module = "ae_world")]
    unsafe extern "C" {
        pub fn acquire(out: u32) -> u32;
        pub fn store() -> u32;
        pub fn go_on(ahead: u32);
        pub fn query(ids: u32, n: u32) -> u32;
        pub fn chunks(query: u32, ids: u32, n: u32, out: u32, cap: u32) -> u32;
        pub fn single(id: u64) -> u32;
        pub fn parents(ids: u32, n: u32, out: u32);
        pub fn children(entity: u64, out: u32, cap: u32) -> u32;
    }
}

/// Outside the engine (a module's host tests) there is no render world.
#[cfg(not(target_family = "wasm"))]
#[allow(clippy::missing_safety_doc)]
mod host {
    pub unsafe fn acquire(_: u32) -> u32 {
        0
    }
    pub unsafe fn store() -> u32 {
        0
    }
    pub unsafe fn go_on(_: u32) {}
    pub unsafe fn query(_: u32, _: u32) -> u32 {
        0
    }
    pub unsafe fn chunks(_: u32, _: u32, _: u32, _: u32, _: u32) -> u32 {
        0
    }
    pub unsafe fn single(_: u64) -> u32 {
        0
    }
    pub unsafe fn parents(_: u32, _: u32, _: u32) {}
    pub unsafe fn children(_: u64, _: u32, _: u32) -> u32 {
        0
    }
}
