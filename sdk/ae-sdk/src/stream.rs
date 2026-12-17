//! Filling a player's render world from a stream system
//! (`#[system(stream, ..)]`). The engine only copies: it tells the system
//! what its range's archetype holds ([`Run::stream_columns`]) and carries
//! out one batch of reservations and copies ([`Batch`], one host call).
//! What to copy is decided here, on the game's side:
//!
//! * [`Run::stream_view`]: the usual way. The system gives each row a
//!   [`level`]; every column whose view class (`#[component(view = ..)]`)
//!   [`shows`] at that level is copied, a shadow (`<Name>.prev`) with its
//!   component's class, and radar-only rows take `radar` components from
//!   the [`Degraded`] values the system made (a wobbled position).
//! * [`Batch`]: any other rule, by hand.
//!
//! The world's singletons go on their own: [`Run::stream_singles`] sends
//! every `always` one, [`Run::stream_single`] a value the system made.

use crate::abi::stream::{Column, Copy, ENTITIES, Reservation, SubmitHeader, TableHeader};
use crate::abi::{VIEW_ALWAYS, VIEW_GHOST, VIEW_LOS, VIEW_NEVER, VIEW_OWNER_ONLY, VIEW_RADAR_DEGRADED};
use crate::{Component, Run, Singleton, abi, host};

/// How well a stream system's observer sees a row ([`Run::stream_view`]).
pub mod level {
    /// Not sent.
    pub const HIDDEN: u8 = 0;
    /// On radar only: `always` components, and `radar` ones as the system
    /// degrades them.
    pub const RADAR: u8 = 1;
    /// In line of sight: `always`, `los`, `ghost` and `radar` components.
    pub const SIGHT: u8 = 2;
    /// The observer's own: every component but `never` ones.
    pub const OWN: u8 = 3;
}

/// What a row at `level` shows of a component of view class `class`:
/// `None` nothing, `Some(false)` its value, `Some(true)` a value the stream
/// system degrades (a `radar` component on a radar-only row).
pub fn shows(class: u32, level: u8) -> Option<bool> {
    use level::{HIDDEN, OWN, RADAR, SIGHT};
    match (class, level) {
        (_, HIDDEN) | (VIEW_NEVER, _) => None,
        (VIEW_ALWAYS, _) => Some(false),
        (VIEW_RADAR_DEGRADED, RADAR) => Some(true),
        (VIEW_RADAR_DEGRADED | VIEW_LOS | VIEW_GHOST, SIGHT | OWN) => Some(false),
        (VIEW_OWNER_ONLY, OWN) => Some(false),
        _ => None,
    }
}

/// Degraded values of a `radar` component for [`Run::stream_view`]'s
/// radar-only rows, one per such row in row order: [`Degraded::of`] for
/// the component, [`Degraded::prev`] for an interpolated one's previous
/// tick.
pub struct Degraded<'a> {
    component: u64,
    bytes: &'a [u8],
}

impl<'a> Degraded<'a> {
    pub fn of<T: Component>(values: &'a [T]) -> Self {
        Self {
            component: T::ID,
            bytes: Self::bytes(values),
        }
    }

    /// The previous tick's values of an interpolated component (its
    /// `<Name>.prev` shadow).
    pub fn prev<T: Component>(values: &'a [T]) -> Self {
        Self {
            component: abi::name_id_from(abi::name_id(T::NAME), ".prev"),
            bytes: Self::bytes(values),
        }
    }

    fn bytes<T: Component>(values: &'a [T]) -> &'a [u8] {
        // SAFETY: components are plain `repr(C)` values.
        unsafe { core::slice::from_raw_parts(values.as_ptr().cast::<u8>(), core::mem::size_of_val(values)) }
    }
}

/// One stream system call's reservations and copies, sent to the engine
/// in one host call ([`Batch::submit`]): the engine checks that every copy
/// lies in the sim's memory and that the copies cover every row of every
/// reserved column (and the entity ids) once. It keeps the system's own
/// values then, and once every range ran it reserves the rows, copies, and
/// makes them visible, in range order.
#[derive(Default)]
pub struct Batch {
    reservations: Vec<Reservation>,
    ids: Vec<u64>,
    copies: Vec<Copy>,
}

impl Batch {
    pub fn new() -> Self {
        Self::default()
    }

    /// A batch with room for this many reservations, component ids (of all
    /// reservations) and copies. Every worker allocates from one heap, so a
    /// batch that does not grow waits less.
    pub fn with_capacity(reservations: usize, ids: usize, copies: usize) -> Self {
        Self {
            reservations: Vec::with_capacity(reservations),
            ids: Vec::with_capacity(ids),
            copies: Vec::with_capacity(copies),
        }
    }

    /// `rows` rows in the render archetype of exactly `components`; the
    /// reservation's index, for [`Batch::copy`] (whose column indices are
    /// positions in `components`).
    pub fn reserve(&mut self, components: &[u64], rows: usize) -> u32 {
        self.reserve_each(components.iter().copied(), rows)
    }

    fn reserve_each(&mut self, components: impl Iterator<Item = u64>, rows: usize) -> u32 {
        let first = self.ids.len();
        self.ids.extend(components);
        self.reservations.push(Reservation {
            first_id: first as u32,
            id_count: (self.ids.len() - first) as u32,
            rows: rows as u32,
            reserved: 0,
        });
        self.reservations.len() as u32 - 1
    }

    /// `rows` values from `src` (contiguous, in this module's memory) into
    /// `column` of `reservation` (a position in its components, or
    /// `abi::stream::ENTITIES` for the entity ids) from row `dst_row`. The
    /// source must stay as it is until [`Batch::submit`].
    pub fn copy(&mut self, reservation: u32, column: u32, dst_row: usize, src: *const u8, rows: usize) {
        if rows == 0 {
            return;
        }
        self.copies.push(Copy {
            reservation,
            column,
            dst_row: dst_row as u32,
            rows: rows as u32,
            src: src as usize as u32,
            reserved: 0,
        });
    }

    /// Send the batch (one host call).
    pub fn submit(self) {
        if self.reservations.is_empty() {
            return;
        }
        let header = SubmitHeader {
            reservations: self.reservations.len() as u32,
            ids: self.ids.len() as u32,
            copies: self.copies.len() as u32,
            reserved: 0,
        };
        let mut record = Vec::with_capacity(
            size_of::<SubmitHeader>()
                + size_of::<Reservation>() * self.reservations.len()
                + 8 * self.ids.len()
                + size_of::<Copy>() * self.copies.len(),
        );
        fn put<T>(record: &mut Vec<u8>, values: &[T]) {
            // SAFETY: plain `repr(C)` records and ids.
            record.extend_from_slice(unsafe {
                core::slice::from_raw_parts(values.as_ptr().cast::<u8>(), core::mem::size_of_val(values))
            });
        }
        put(&mut record, &[header]);
        put(&mut record, &self.reservations);
        put(&mut record, &self.ids);
        put(&mut record, &self.copies);
        unsafe { host::ae_stream_submit(record.as_ptr() as usize as u32, record.len() as u32) }
    }
}

impl Run {
    /// From a stream system with no query terms: every singleton the world
    /// has whose view class is `always`, as it is. One such system in the
    /// game sends them all.
    pub fn stream_singles(&self) {
        assert!(
            self.desc.term_count == 0,
            "`stream_singles` is for a stream system with no query terms"
        );
        for c in self.stream_columns().iter().filter(|c| c.view == VIEW_ALWAYS) {
            unsafe { host::ae_stream_single(c.id, c.offset, c.size) }
        }
    }

    /// From a stream system: the observer's value of singleton `T`, which
    /// may differ from the world's (a score it may not know). Each singleton
    /// goes once a frame.
    pub fn stream_single<T: Singleton>(&self, value: &T) {
        let (at, size) = (value as *const T as usize as u32, core::mem::size_of::<T>() as u32);
        unsafe { host::ae_stream_single(T::ID, at, size) }
    }

    /// From a stream system: the first entity index above every live sim
    /// entity's, as the tick left them. A made-up row (one of no sim
    /// entity: an effect, a ghost) takes an index from here on, so that
    /// no two rows of the frame share one.
    pub fn spare_index(&self) -> u32 {
        let mut out = [0u8; 4];
        let op = abi::name_id(abi::query::STREAM_SPARE);
        let n = unsafe { host::ae_query(op, 0, 0, out.as_mut_ptr() as usize as u32, 4) };
        assert!(
            n == 4,
            "`{}` is a stream system's (`ae_query` {n})",
            abi::query::STREAM_SPARE
        );
        u32::from_le_bytes(out)
    }

    /// From a stream system: every column of this range's archetype (the
    /// system's terms and all the others, shadows included) with where it
    /// starts, its size and its view class.
    pub fn stream_columns(&self) -> &[Column] {
        let at = self.desc.stream_table as usize;
        assert!(at != 0, "only a stream system has an archetype table");
        // SAFETY: the host wrote a header and `count` columns there, 8-byte
        // aligned.
        unsafe {
            let header = &*(at as *const TableHeader);
            core::slice::from_raw_parts((at + size_of::<TableHeader>()) as *const Column, header.count as usize)
        }
    }

    /// From a stream system: this range's rows into the render world, one
    /// [`level`] per row (`levels.len() == self.len()`). Each row's entity
    /// id and every column of its archetype that [`shows`] at its level
    /// are copied (one reservation per level, one copy per run of rows and
    /// column, all in one host call); radar-only rows take `radar`
    /// components from `degraded`: one [`Degraded`] per such column (and
    /// its shadow), a value per radar-only row in row order.
    pub fn stream_view(&self, levels: &[u8], degraded: &[Degraded<'_>]) {
        use level::{OWN, RADAR, SIGHT};
        assert_eq!(levels.len(), self.len(), "one level per row");
        let columns = self.stream_columns();
        let entities = self.entities().as_ptr().cast::<u8>();
        assert!(degraded.len() <= 64, "at most 64 degraded columns");
        let mut used = 0u64;
        // The runs of rows at one level, and what each level takes in the
        // batch: counted first, so that nothing below grows.
        let mut runs: Vec<(u8, usize, usize)> = Vec::with_capacity(levels.chunk_by(|a, b| a == b).count());
        let (mut rows, mut pieces) = ([0usize; 256], [0usize; 256]);
        let mut at = 0;
        for run in levels.chunk_by(|a, b| a == b) {
            runs.push((run[0], at, run.len()));
            at += run.len();
            rows[run[0] as usize] += run.len();
            pieces[run[0] as usize] += 1;
        }
        let plan = |level: u8| {
            columns
                .iter()
                .filter_map(move |c| shows(c.view, level).map(|degrade| (c, degrade)))
        };
        let shown = [OWN, SIGHT, RADAR].map(|level| match rows[level as usize] {
            0 => (level, 0),
            _ => (level, plan(level).count()),
        });
        let mut batch = Batch::with_capacity(
            shown.iter().filter(|s| s.1 > 0).count(),
            shown.iter().map(|s| s.1).sum(),
            shown
                .iter()
                .map(|&(l, n)| if n > 0 { pieces[l as usize] * (n + 1) } else { 0 })
                .sum(),
        );
        for (level, count) in shown {
            if count == 0 {
                continue;
            }
            let rows = rows[level as usize];
            let runs = || {
                runs.iter()
                    .filter(|r| r.0 == level)
                    .map(|&(_, first, count)| (first, count))
            };
            let r = batch.reserve_each(plan(level).map(|(c, _)| c.id), rows);
            let mut at = 0;
            for (first, count) in runs() {
                batch.copy(r, ENTITIES, at, entities.wrapping_add(first * 8), count);
                at += count;
            }
            for (k, (c, degrade)) in plan(level).enumerate() {
                if degrade {
                    let Some(d) = degraded.iter().position(|d| d.component == c.id) else {
                        panic!("radar-only rows need degraded values of component {:#x}", c.id)
                    };
                    assert_eq!(
                        degraded[d].bytes.len(),
                        rows * c.size as usize,
                        "degraded values of {:#x}: one per radar-only row",
                        c.id
                    );
                    used |= 1 << d;
                    batch.copy(r, k as u32, 0, degraded[d].bytes.as_ptr(), rows);
                    continue;
                }
                let mut at = 0;
                for (first, count) in runs() {
                    let src = (c.offset as usize + first * c.size as usize) as *const u8;
                    batch.copy(r, k as u32, at, src, count);
                    at += count;
                }
            }
        }
        for (k, d) in degraded.iter().enumerate() {
            assert!(
                used & (1 << k) != 0 || d.bytes.is_empty(),
                "degraded values of {:#x}, which no radar-only row shows degraded",
                d.component
            );
        }
        batch.submit();
    }
}
