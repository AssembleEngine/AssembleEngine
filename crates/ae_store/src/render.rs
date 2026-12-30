//! The render world: one `ae_ecs` world with three stores used as a triple
//! buffer between a writer (the sim thread, after each tick) and a reader
//! (the render thread, at the start of each frame), so neither ever waits
//! for the other's work.
//!
//! * **W** is being written: [`Writer::begin`] clears it and hands out a
//!   [`Frame`] that copies rows in ([`Frame::copy`], [`Frame::push`]).
//! * **M** holds the last finished frame: [`Frame::publish`] swaps W and M.
//! * **R** is being read: [`Reader::acquire`] swaps R and M when M is newer
//!   and hands out a [`View`] of R until the next acquire.
//!
//! ```text
//!  publish n     acquire        publish n+1    acquire
//!  W ⇄ M         R ⇄ M          W ⇄ M          R ⇄ M
//! ```
//!
//! **Work ahead of the reader.** With an [`Ahead`] taken, a third party (the
//! client module's worker) works on each frame before the reader gets it,
//! in a fourth store, **A**: [`Ahead::next`] swaps A and M, [`Ahead::done`]
//! says its work is ready, and the reader's next refresh swaps R and A. One
//! at a time: A takes no newer frame until the reader took this one and let
//! it go on ([`Reader::go_on`]), so none of its work is ever dropped (it may
//! be a difference from the work before). What the writer publishes
//! meanwhile waits in M, the newest only. The writer waits for neither.
//!
//! ```text
//!  publish n     next           done, acquire  go_on
//!  W ⇄ M         A ⇄ M          R ⇄ A
//! ```
//!
//! The columns, entity ids included, take pages from the [`PageSource`]
//! the world is made with: in the client, the client module's page pool,
//! so the module reads R in its own memory. What goes into W is the
//! writer's choice (the sim's stream program: which rows, which
//! components, and made-up rows such as radar blips); entity ids are
//! whatever the writer gives, unique and non-zero within a frame.
//!
//! **Parent links.** A frame carries the links its writer gives
//! ([`Frame::link`], the sim's streamer: each streamed row's parent in the
//! sim), applied when it is published to the rows both ends of which are
//! in it; the reader asks a row's parent ([`View::parents`]) or children
//! ([`View::children`]). A cleared W has none.
//!
//! Guest-chosen data never panics the writer: a full pool, a duplicate or
//! null entity id, an unknown component or a wrong size is an error, and
//! the row batch it was in is left out.

use crate::ComponentId;
use ae_ecs::{ArchetypeId, EntityColumns, PageSource, QueryDesc, QueryId, ReadGuard};
use anyhow::{Context, Result, ensure};
use std::alloc::Layout;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Rows per page in every column of the render world (as the sim's, so a
/// sim page copies into whole render pages).
pub const PAGE_ROWS: usize = crate::backend::PAGE_ROWS;

/// When a frame was published, for which sim tick and observer, and how
/// long the sim's tick lasts in wall time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stamp {
    pub tick: u64,
    pub published: Instant,
    /// The tick's length in wall time at the sim's speed: a reader
    /// interpolates over it (zero: no interpolation).
    pub period: Duration,
    /// The observer the frame was streamed for (the writer's meaning).
    pub observer: u32,
}

#[derive(Debug)]
struct Roles {
    write: usize,
    middle: usize,
    read: usize,
    /// The store worked on ahead of the reader (empty without an [`Ahead`]).
    ahead: usize,
    /// M holds a frame R (with an [`Ahead`]: A) has not seen.
    fresh: bool,
    stage: Stage,
}

/// What A holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    /// There is no [`Ahead`]: the reader takes M.
    Off,
    /// Nothing: it takes the next frame.
    Idle,
    Working,
    /// A frame whose work is done, for the reader.
    Ready,
    /// Nothing: the reader took its frame and has not said to go on.
    Held,
}

/// A query of the render world ([`RenderWorld::query`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Query(QueryId);

/// Rows of one archetype on one page of R: the entity ids and a column per
/// requested component, in the order asked for.
#[derive(Clone, Debug)]
pub struct Chunk {
    pub rows: usize,
    /// `rows` raw entity ids.
    pub entities: *const u64,
    /// `rows` values per requested component.
    pub columns: Vec<*const u8>,
}

/// A component of the render world: its stable id and layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderComponent {
    pub name: String,
    pub id: u64,
    pub size: u32,
    pub align: u32,
}

/// The render world (see the module docs). Share it as an `Arc`; take its
/// one [`Writer`] and one [`Reader`].
/// Highest entity index (an id's low 32 bits) a frame takes, plus one:
/// the store's entity table is dense by index.
pub const MAX_ENTITY_INDEX: u32 = 1 << 20;

pub struct RenderWorld {
    ecs: ae_ecs::World,
    sizes: HashMap<ComponentId, usize>,
    roles: Mutex<Roles>,
    /// For [`Ahead::next`]: a frame was published, A is free, or it is over.
    work: Condvar,
    stamps: [Mutex<Option<Stamp>>; 4],
    /// [`Writer::hold_age`]'s, microseconds; [`WALL`]: the wall clock's.
    age: AtomicU64,
    writer_taken: AtomicBool,
    reader_taken: AtomicBool,
}

const WALL: u64 = u64::MAX;

impl RenderWorld {
    /// An empty render world over `pages` with `components` registered.
    pub fn new(pages: Box<dyn PageSource>, components: &[RenderComponent]) -> Result<Self> {
        let mut ecs = ae_ecs::World::with_page_source(PAGE_ROWS, 4, pages, EntityColumns::Pages);
        let mut sizes = HashMap::new();
        for c in components {
            ensure!(c.size > 0, "component {} has no bytes", c.name);
            ensure!(
                c.align <= crate::backend::MAX_ALIGN,
                "component {}: alignment {} is above the supported {}",
                c.name,
                c.align,
                crate::backend::MAX_ALIGN
            );
            let layout = Layout::from_size_align(c.size as usize, c.align as usize)
                .with_context(|| format!("component {}: bad layout {} / {}", c.name, c.size, c.align))?;
            let id = ComponentId(c.id);
            ensure!(
                !sizes.contains_key(&id) && ecs.component_by_name(&c.name).is_none(),
                "component {} ({:#x}) is registered twice",
                c.name,
                c.id
            );
            let got = ecs
                .register_dynamic(ae_ecs::ComponentDesc::new(&c.name, layout).id(ae_ecs::ComponentId::from_raw(c.id)));
            ensure!(got.raw() == c.id, "component {} registered as {:#x}", c.name, got.raw());
            sizes.insert(id, c.size as usize);
        }
        Ok(Self {
            ecs,
            sizes,
            roles: Mutex::new(Roles {
                write: 0,
                middle: 1,
                read: 2,
                ahead: 3,
                fresh: false,
                stage: Stage::Off,
            }),
            work: Condvar::new(),
            stamps: Default::default(),
            age: AtomicU64::new(WALL),
            writer_taken: AtomicBool::new(false),
            reader_taken: AtomicBool::new(false),
        })
    }

    /// The world's one writer (`None` once taken).
    pub fn writer(self: &Arc<Self>) -> Option<Writer> {
        (!self.writer_taken.swap(true, Ordering::AcqRel)).then(|| Writer { world: self.clone() })
    }

    /// The world's one reader (`None` once taken).
    pub fn reader(self: &Arc<Self>) -> Option<Reader> {
        (!self.reader_taken.swap(true, Ordering::AcqRel)).then(|| Reader { world: self.clone() })
    }

    /// Work ahead of the reader from now on (`None` while there is another).
    /// Dropped, the reader takes the frames from the writer again.
    pub fn ahead(self: &Arc<Self>) -> Option<Ahead> {
        let mut roles = self.roles.lock().unwrap();
        (roles.stage == Stage::Off).then(|| {
            roles.stage = Stage::Idle;
            Ahead { world: self.clone() }
        })
    }

    /// Byte size of `component`, if registered.
    pub fn component_size(&self, component: ComponentId) -> Option<usize> {
        self.sizes.get(&component).copied()
    }

    /// A query for the rows holding every one of `all` (registered).
    pub fn query(&self, all: &[ComponentId]) -> Result<Query> {
        ensure!(!all.is_empty(), "a query needs a component");
        let mut ids = Vec::with_capacity(all.len());
        for &c in all {
            ensure!(self.sizes.contains_key(&c), "unknown component {:#x}", c.0);
            ids.push(ae_ecs::ComponentId::from_raw(c.0));
        }
        Ok(Query(self.ecs.create_query_desc(QueryDesc::all(&ids))))
    }
}

/// Writes W and publishes it.
pub struct Writer {
    world: Arc<RenderWorld>,
}

impl Writer {
    /// From now on the reader's frame is `age` old, whatever the wall clock
    /// says (a capture's, so that every run shows the same moments between two
    /// ticks); `None`: the time since it was published again.
    pub fn hold_age(&mut self, age: Option<Duration>) {
        let age = age.map_or(WALL, |a| a.as_micros() as u64);
        self.world.age.store(age, Ordering::Relaxed);
    }

    /// Start a frame: W, cleared.
    pub fn begin(&mut self) -> Frame<'_> {
        let index = self.world.roles.lock().unwrap().write;
        let mut store = self.world.ecs.write(index);
        store.clear();
        Frame {
            world: &self.world,
            store,
            index,
            archetypes: HashMap::new(),
            rows: 0,
            links: Vec::new(),
        }
    }

    pub fn world(&self) -> &Arc<RenderWorld> {
        &self.world
    }
}

/// Where the reserved rows of a [`Reserved`] lie in W. Several threads may
/// fill different rows of one reservation through it ([`Spans::write`]).
#[derive(Debug)]
pub struct Spans {
    total: usize,
    /// Bytes a row of each column (`ids` order).
    sizes: Vec<usize>,
    /// Per page: first row, rows, spans (entity ids, then the columns).
    pages: Vec<(usize, usize, Vec<*mut u8>)>,
}

// SAFETY: addresses and sizes only; every write through them is unsafe, and
// its caller promises that no other thread touches the same rows.
unsafe impl Send for Spans {}
unsafe impl Sync for Spans {}

impl Spans {
    /// Rows reserved.
    pub fn rows(&self) -> usize {
        self.total
    }

    /// Bytes a row of `column` (`None`: the entity ids, 8).
    pub fn size(&self, column: Option<usize>) -> Result<usize> {
        match column {
            None => Ok(8),
            Some(k) => self
                .sizes
                .get(k)
                .copied()
                .with_context(|| format!("no column {k} of {}", self.sizes.len())),
        }
    }

    /// Copy `rows` values from `src` (contiguous) into `column` (`None`:
    /// the entity ids) from reserved row `row`, across page ends.
    ///
    /// # Safety
    ///
    /// The [`Reserved`] these spans came from must not be committed or
    /// dropped yet, and no other thread may write the same rows of the
    /// column meanwhile. `src` must be readable for `rows` values of the
    /// column, valid values of its component, not overlapping W.
    pub unsafe fn write(&self, column: Option<usize>, row: usize, src: *const u8, rows: usize) -> Result<()> {
        let size = self.size(column)?;
        let span = column.map_or(0, |k| k + 1);
        ensure!(
            row.checked_add(rows).is_some_and(|end| end <= self.total),
            "rows {row}+{rows} past the {} reserved",
            self.total
        );
        let mut done = 0;
        // The page holding `row`, then the ones after it.
        let mut page = self.pages.partition_point(|p| p.0 + p.1 <= row);
        while done < rows {
            let (first, count, ref spans) = self.pages[page];
            let at = row + done - first;
            let n = (rows - done).min(count - at);
            // SAFETY: the caller's promise for `src`; `at + n` rows lie in
            // this page of the reservation.
            unsafe { std::ptr::copy_nonoverlapping(src.add(done * size), spans[span].add(at * size), n * size) };
            done += n;
            page += 1;
        }
        Ok(())
    }
}

/// Rows of W reserved by [`Frame::reserve`], not yet visible.
pub struct Reserved<'f> {
    reservation: Option<ae_ecs::Reservation<'f>>,
    rows: &'f mut usize,
    spans: Arc<Spans>,
}

impl Reserved<'_> {
    /// Where the rows lie, to fill them from several threads.
    pub fn spans(&self) -> &Arc<Spans> {
        &self.spans
    }

    /// Make the rows visible in the frame: the entity ids are checked
    /// (unique in the frame, non-zero, an index below
    /// [`MAX_ENTITY_INDEX`]); on an error nothing of the reservation shows.
    ///
    /// # Safety
    ///
    /// Every row of every column must have been written.
    pub unsafe fn commit(mut self) -> Result<()> {
        for (_, count, spans) in &self.spans.pages {
            for k in 0..*count {
                // SAFETY: the ids were written (the caller's promise).
                let id = unsafe { spans[0].cast::<u64>().add(k).read_unaligned() };
                ensure!(
                    (id as u32) < MAX_ENTITY_INDEX,
                    "entity {id:#x}: index {} past the render world's {MAX_ENTITY_INDEX}",
                    id as u32
                );
            }
        }
        let reservation = self.reservation.take().expect("committed once");
        // SAFETY: the caller's promise: every byte written.
        unsafe { reservation.try_commit() }.map_err(|e| anyhow::anyhow!("render world: {e}"))?;
        *self.rows += self.spans.total;
        Ok(())
    }
}

/// Where [`Frame::copy_runs`] takes a column's values.
#[derive(Clone, Copy, Debug)]
pub enum Source {
    /// A column indexed by source row (the runs pick the rows).
    Rows(*const u8),
    /// The copied rows' values, already in destination order.
    Packed(*const u8),
}

/// W while it is written ([`Writer::begin`]).
pub struct Frame<'a> {
    world: &'a RenderWorld,
    store: ae_ecs::WriteGuard<'a>,
    index: usize,
    /// Archetype by its components, sorted.
    archetypes: HashMap<Vec<u64>, ArchetypeId>,
    rows: usize,
    /// `(child, parent)` links to apply at publication.
    links: Vec<(u64, u64)>,
}

// SAFETY: the guard has its store to itself, by an atomic flag that any
// thread may release, and nothing in the store belongs to a thread. Only the
// guard's reference to the store's cell keeps it from being `Send` by itself.
// The rest of a frame is `Send`.
unsafe impl Send for Frame<'_> {}

impl Frame<'_> {
    /// The archetype holding exactly `ids` (registered, distinct), sorted.
    fn archetype(&mut self, ids: &[ComponentId]) -> Result<(ArchetypeId, Vec<usize>)> {
        let mut sorted: Vec<u64> = ids.iter().map(|c| c.0).collect();
        sorted.sort_unstable();
        ensure!(!sorted.is_empty(), "a row needs a component");
        ensure!(sorted.windows(2).all(|w| w[0] != w[1]), "a component is listed twice");
        let mut sizes = Vec::with_capacity(ids.len());
        for c in ids {
            sizes.push(
                self.world
                    .component_size(*c)
                    .with_context(|| format!("unknown component {:#x}", c.0))?,
            );
        }
        let archetype = match self.archetypes.get(&sorted) {
            Some(&a) => a,
            None => {
                let ecs_ids: Vec<_> = sorted.iter().map(|&id| ae_ecs::ComponentId::from_raw(id)).collect();
                let a = self.store.find_or_create_archetype(&ecs_ids);
                self.archetypes.insert(sorted, a);
                a
            }
        };
        Ok((archetype, sizes))
    }

    /// Copy `rows` rows into W: entity ids from `entities` (raw `u64`s,
    /// unique and non-zero in the frame) and component `ids[k]` from
    /// `columns[k]` (`rows` values each). On an error nothing of the batch
    /// is kept.
    ///
    /// # Safety
    ///
    /// `entities` must be readable for `rows` ids and each `columns[k]` for
    /// `rows` values of `ids[k]`, all valid values, not overlapping W.
    pub unsafe fn copy(
        &mut self,
        ids: &[ComponentId],
        rows: usize,
        entities: *const u64,
        columns: &[*const u8],
    ) -> Result<()> {
        let sources: Vec<Source> = columns.iter().map(|&c| Source::Rows(c)).collect();
        // SAFETY: the caller's promise, as one run.
        unsafe { self.copy_runs(ids, &[(0, rows)], entities, &sources) }
    }

    /// Copy the rows of `runs` (`(first, count)` source rows, in order) into
    /// one archetype of W: their entity ids from `entities` (indexed by
    /// source row) and component `ids[k]` from `columns[k]`, either the
    /// source rows of a column ([`Source::Rows`]) or values already in the
    /// destination order ([`Source::Packed`]: one per copied row). One
    /// reservation for all of them; on an error nothing is kept.
    ///
    /// # Safety
    ///
    /// `entities` and every [`Source::Rows`] column must be readable for
    /// each run's rows, every [`Source::Packed`] column for the total rows,
    /// all valid values of their component, not overlapping W.
    pub unsafe fn copy_runs(
        &mut self,
        ids: &[ComponentId],
        runs: &[(usize, usize)],
        entities: *const u64,
        columns: &[Source],
    ) -> Result<()> {
        ensure!(
            columns.len() == ids.len(),
            "{} columns for {} components",
            columns.len(),
            ids.len()
        );
        let rows: usize = runs.iter().map(|r| r.1).sum();
        if rows == 0 {
            return Ok(());
        }
        let reserved = self.reserve(ids, rows)?;
        let spans = reserved.spans();
        let mut at = 0;
        for &(first, count) in runs {
            // SAFETY: the caller's promise for the sources; `at + count`
            // rows are within the reservation.
            unsafe {
                spans.write(None, at, entities.add(first).cast(), count)?;
                for (k, column) in columns.iter().enumerate() {
                    let size = spans.size(Some(k))?;
                    let from = match *column {
                        Source::Rows(p) => p.add(first * size),
                        Source::Packed(p) => p.add(at * size),
                    };
                    spans.write(Some(k), at, from, count)?;
                }
            }
            at += count;
        }
        // SAFETY: every row of every column was written above.
        unsafe { reserved.commit() }
    }

    /// Reserve `rows` rows of W in the archetype of exactly `ids` (in that
    /// order for [`Spans::write`]'s column indices), to fill with
    /// [`Spans::write`] ([`Reserved::spans`]) and then [`Reserved::commit`]. Dropped without a
    /// commit, nothing of it shows.
    pub fn reserve(&mut self, ids: &[ComponentId], rows: usize) -> Result<Reserved<'_>> {
        let (archetype, sizes) = self.archetype(ids)?;
        let reservation = self
            .store
            .try_reserve(archetype, rows)
            .map_err(|e| anyhow::anyhow!("render world: {e}"))?;
        // Per page: its first row in the reservation, and its spans (the
        // entity ids, then the columns in `ids` order).
        let mut pages = Vec::with_capacity(reservation.segments().len());
        let mut first = 0;
        for segment in reservation.segments() {
            let mut spans = Vec::with_capacity(ids.len() + 1);
            spans.push(segment.entities.as_ptr());
            for id in ids {
                spans.push(
                    segment
                        .column(ae_ecs::ComponentId::from_raw(id.0))
                        .context("a reserved column is missing")?
                        .as_ptr(),
                );
            }
            pages.push((first, segment.rows, spans));
            first += segment.rows;
        }
        Ok(Reserved {
            reservation: Some(reservation),
            rows: &mut self.rows,
            spans: Arc::new(Spans {
                total: rows,
                sizes,
                pages,
            }),
        })
    }

    /// One row: `entity` with `values` (component and its bytes).
    pub fn push(&mut self, entity: u64, values: &[(ComponentId, &[u8])]) -> Result<()> {
        let ids: Vec<ComponentId> = values.iter().map(|v| v.0).collect();
        for &(c, bytes) in values {
            let size = self
                .world
                .component_size(c)
                .with_context(|| format!("unknown component {:#x}", c.0))?;
            ensure!(
                bytes.len() == size,
                "component {:#x} is {size} bytes, got {}",
                c.0,
                bytes.len()
            );
        }
        let columns: Vec<*const u8> = values.iter().map(|v| v.1.as_ptr()).collect();
        // SAFETY: one row from slices checked above.
        unsafe { self.copy(&ids, 1, &entity, &columns) }
    }

    /// The frame's value of singleton `component`, once a frame: a frame
    /// begins with none.
    pub fn set_single(&mut self, component: ComponentId, bytes: &[u8]) -> Result<()> {
        let size = self
            .world
            .component_size(component)
            .with_context(|| format!("unknown component {:#x}", component.0))?;
        ensure!(
            bytes.len() == size,
            "component {:#x} is {size} bytes, got {}",
            component.0,
            bytes.len()
        );
        let id = ae_ecs::ComponentId::from_raw(component.0);
        ensure!(
            !self.store.has_singleton_id(id),
            "the frame's singleton {:#x} was sent twice",
            component.0
        );
        self.store
            .try_set_singleton_bytes(id, bytes)
            .map_err(|e| anyhow::anyhow!("render world: {e}"))
    }

    /// Rows written so far.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Link each `(child, parent)` when the frame is published, where both
    /// are rows of it then (a parent the writer left out drops the link).
    pub fn link(&mut self, links: &[(u64, u64)]) {
        self.links.extend_from_slice(links);
    }

    /// Finish the frame for sim tick `tick` (no interpolation, observer 0):
    /// it becomes M, the newest frame the reader can take.
    pub fn publish(self, tick: u64) {
        self.publish_as(tick, Duration::ZERO, 0);
    }

    /// [`Self::publish`] with the tick's wall-time length and the observer.
    pub fn publish_as(self, tick: u64, period: Duration, observer: u32) {
        self.publish_stamp(Stamp {
            tick,
            published: Instant::now(),
            period,
            observer,
        });
    }

    /// [`Self::publish`] with a whole stamp (its publication time the
    /// caller's: a test's fixed interpolation).
    pub fn publish_stamp(self, stamp: Stamp) {
        let Self {
            world,
            mut store,
            index,
            links,
            ..
        } = self;
        if !links.is_empty() {
            let (children, parents): (Vec<_>, Vec<_>) = links
                .iter()
                .map(|&(c, p)| (ae_ecs::Entity::from_raw(c), ae_ecs::Entity::from_raw(p)))
                .unzip();
            store.set_parents(&children, &parents);
        }
        drop(store);
        *world.stamps[index].lock().unwrap() = Some(stamp);
        let mut guard = world.roles.lock().unwrap();
        let roles = &mut *guard;
        debug_assert_eq!(roles.write, index);
        std::mem::swap(&mut roles.write, &mut roles.middle);
        roles.fresh = true;
        let wake = roles.stage == Stage::Idle;
        drop(guard);
        if wake {
            world.work.notify_all();
        }
    }
}

/// Works on each frame before the reader takes it (see the module docs).
pub struct Ahead {
    world: Arc<RenderWorld>,
}

impl Ahead {
    /// Wait for a frame to work on (at most `patience`: `None`) and take it
    /// into A; its stamp.
    pub fn next(&mut self, patience: Duration) -> Option<Stamp> {
        let roles = self.world.roles.lock().unwrap();
        let (mut roles, _) = (self.world.work)
            .wait_timeout_while(roles, patience, |r| !(r.fresh && r.stage == Stage::Idle))
            .unwrap();
        if !(roles.fresh && roles.stage == Stage::Idle) {
            return None;
        }
        let r = &mut *roles;
        std::mem::swap(&mut r.ahead, &mut r.middle);
        (r.fresh, r.stage) = (false, Stage::Working);
        let index = r.ahead;
        drop(roles);
        *self.world.stamps[index].lock().unwrap()
    }

    /// The frame in A, while it is worked on.
    pub fn current(&self) -> Option<View<'_>> {
        let index = {
            let roles = self.world.roles.lock().unwrap();
            (roles.stage == Stage::Working).then_some(roles.ahead)?
        };
        let stamp = (*self.world.stamps[index].lock().unwrap())?;
        Some(View {
            store: self.world.ecs.read(index),
            stamp,
            index,
        })
    }

    /// The work on A's frame is done: the reader may take it. It counts as
    /// published now, so that the reader's interpolation starts where the
    /// last frame's ended and not the work's time into it.
    pub fn done(&mut self) {
        let mut roles = self.world.roles.lock().unwrap();
        if roles.stage == Stage::Working {
            if let Some(stamp) = &mut *self.world.stamps[roles.ahead].lock().unwrap() {
                stamp.published = Instant::now();
            }
            roles.stage = Stage::Ready;
        }
    }

    pub fn world(&self) -> &Arc<RenderWorld> {
        &self.world
    }
}

impl Drop for Ahead {
    fn drop(&mut self) {
        let mut roles = self.world.roles.lock().unwrap_or_else(|p| p.into_inner());
        roles.stage = Stage::Off;
    }
}

/// Reads R.
pub struct Reader {
    world: Arc<RenderWorld>,
}

impl Reader {
    /// The newest published frame (`None` before the first), valid until
    /// the next acquire.
    pub fn acquire(&mut self) -> Option<View<'_>> {
        self.refresh();
        self.current()
    }

    /// Make the newest published frame R; its stamp (`None` before the
    /// first).
    pub fn refresh(&mut self) -> Option<Stamp> {
        let index = {
            let mut guard = self.world.roles.lock().unwrap();
            let roles = &mut *guard;
            match roles.stage {
                Stage::Off if roles.fresh => {
                    std::mem::swap(&mut roles.read, &mut roles.middle);
                    roles.fresh = false;
                }
                Stage::Ready => {
                    std::mem::swap(&mut roles.read, &mut roles.ahead);
                    roles.stage = Stage::Held;
                }
                _ => {}
            }
            roles.read
        };
        *self.world.stamps[index].lock().unwrap()
    }

    /// How long ago the frame of `stamp` was published, or what
    /// [`Writer::hold_age`] says.
    pub fn age(&self, stamp: &Stamp) -> Duration {
        match self.world.age.load(Ordering::Relaxed) {
            WALL => stamp.published.elapsed(),
            held => Duration::from_micros(held),
        }
    }

    /// Whether a frame newer than R was published: the next
    /// [`refresh`](Self::refresh) moves R to it.
    pub fn pending(&self) -> bool {
        let roles = self.world.roles.lock().unwrap();
        match roles.stage {
            Stage::Off => roles.fresh,
            stage => stage == Stage::Ready,
        }
    }

    /// The [`Ahead`] may take its next frame: what the reader took from it
    /// is in use. Without a frame just taken, nothing.
    pub fn go_on(&self) {
        let mut roles = self.world.roles.lock().unwrap();
        if roles.stage == Stage::Held {
            roles.stage = Stage::Idle;
            drop(roles);
            self.world.work.notify_all();
        }
    }

    /// R as the last [`refresh`](Self::refresh) left it (`None` before the
    /// first frame). Only the reader moves R, so it stays the same frame
    /// between refreshes, however many views are taken.
    pub fn current(&self) -> Option<View<'_>> {
        let index = self.world.roles.lock().unwrap().read;
        let stamp = (*self.world.stamps[index].lock().unwrap())?;
        Some(View {
            store: self.world.ecs.read(index),
            stamp,
            index,
        })
    }

    pub fn world(&self) -> &Arc<RenderWorld> {
        &self.world
    }
}

/// R, one published frame.
pub struct View<'a> {
    store: ReadGuard<'a>,
    stamp: Stamp,
    index: usize,
}

impl View<'_> {
    pub fn stamp(&self) -> Stamp {
        self.stamp
    }

    /// The index of the store the frame is in (0..4).
    pub fn store_index(&self) -> usize {
        self.index
    }

    /// Rows in the frame.
    pub fn rows(&self) -> usize {
        self.store.entity_count()
    }

    /// The frame's singleton of `component`, if it has one.
    pub fn single(&self, component: ComponentId) -> Option<*const u8> {
        self.store.singleton_ptr(ae_ecs::ComponentId::from_raw(component.0))
    }

    /// The parent of each of `ids` into `out` (same length): its id, or 0
    /// for a row without one or not in the frame.
    pub fn parents(&self, ids: &[u64], out: &mut [u64]) {
        assert_eq!(ids.len(), out.len(), "one parent per id");
        let none = self.store.store().hierarchy_len() == 0;
        for (&id, slot) in ids.iter().zip(out) {
            let e = ae_ecs::Entity::from_raw(id);
            *slot = match none || id == 0 || !self.store.is_alive(e) {
                true => 0,
                false => self.store.parent(e).map_or(0, |p| p.id()),
            };
        }
    }

    /// The children of `entity` appended to `out`, in link order.
    pub fn children(&self, entity: u64, out: &mut Vec<u64>) {
        let e = ae_ecs::Entity::from_raw(entity);
        if entity != 0 && self.store.is_alive(e) {
            out.extend(self.store.children(e).map(|c| c.id()));
        }
    }

    /// The rows `query` matches, as chunks (one page each) with a column
    /// per `ids` entry, each of which the query must require.
    pub fn chunks(&self, query: Query, ids: &[ComponentId]) -> Result<Vec<Chunk>> {
        let ecs_ids: Vec<_> = ids.iter().map(|c| ae_ecs::ComponentId::from_raw(c.0)).collect();
        let mut out = Vec::new();
        for m in self.store.matches(query.0) {
            if m.rows == 0 {
                continue;
            }
            for segment in self.store.segments(m.archetype, &ecs_ids) {
                let columns = ecs_ids
                    .iter()
                    .map(|&id| {
                        segment
                            .column(id)
                            .map(|span| span.as_ptr().cast_const())
                            .with_context(|| format!("the query's rows have no component {:#x}", id.raw()))
                    })
                    .collect::<Result<_>>()?;
                out.push(Chunk {
                    rows: segment.rows,
                    entities: segment.entities.as_ptr().cast::<u64>().cast_const(),
                    columns,
                });
            }
        }
        Ok(out)
    }
}
