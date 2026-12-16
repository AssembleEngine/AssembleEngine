//! A stream run's copies into the render world (`ae_stream_submit`), in
//! two steps, so that the stream systems' ranges run on several workers and
//! the frame is the same at any worker count:
//!
//! 1. **Take** ([`take`]), on the worker inside the host call: the batch is
//!    checked (every row of every column written once, every source inside
//!    the sim's memory) and becomes a [`Part`] per reservation. Sources in
//!    the range's own columns stay where they are, as nothing writes the
//!    sim's columns during a stream run; the bytes of any other (the
//!    worker's entity id buffer, the system's own arrays) are kept in the
//!    part, as the next range reuses them.
//! 2. **Place** ([`place`]), after all ranges ran: the parts, in the order
//!    of `(system, range, submit)`, go into one reservation per component
//!    set. Where each part's rows start follows from that order alone; the
//!    copies then run on the crew ([`Fill`]), a part per job.

use ae_abi::stream::{Copy, ENTITIES, Reservation, SubmitHeader};
use ae_store::ComponentId;
use ae_store::render::{Frame, Spans};
use anyhow::{Context, Result, ensure};
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Bytes of one reservation under which the calling thread copies alone:
/// waking the crew costs about as much.
const FILL_ALONE_BYTES: usize = 128 << 10;

/// One reservation of a batch, checked: the rows it adds to the render
/// archetype of exactly `components`.
#[derive(Debug)]
pub struct Part {
    components: Vec<ComponentId>,
    /// Bytes a row of each component, by which the sources were checked.
    sizes: Vec<usize>,
    rows: usize,
    pieces: Vec<Piece>,
    /// The values that had to be kept.
    kept: Vec<u8>,
    /// `(child, parent)` in the sim of the rows that have a parent there.
    pub links: Vec<(u64, u64)>,
}

#[derive(Clone, Copy, Debug)]
struct Piece {
    /// `None`: the entity ids.
    column: Option<usize>,
    row: usize,
    rows: usize,
    source: Source,
}

#[derive(Clone, Copy, Debug)]
enum Source {
    /// An offset in the sim's memory.
    Sim(usize),
    /// An offset in the part's `kept`.
    Kept(usize),
}

impl Part {
    /// The rows' entity ids, as submitted.
    ///
    /// # Safety
    ///
    /// `sim` is the start of the memory given to [`take`].
    pub unsafe fn ids(&self, sim: *const u8) -> Vec<u64> {
        let mut out = vec![0u64; self.rows];
        for p in self.pieces.iter().filter(|p| p.column.is_none()) {
            // SAFETY: `take` checked the source, and that the pieces' rows
            // lie in `0..self.rows`.
            unsafe {
                let from = self.source(sim, p.source);
                std::ptr::copy_nonoverlapping(from, out.as_mut_ptr().add(p.row).cast(), p.rows * 8);
            }
        }
        out
    }

    /// # Safety
    ///
    /// As [`Part::ids`].
    unsafe fn source(&self, sim: *const u8, source: Source) -> *const u8 {
        match source {
            // SAFETY: in bounds, checked by `take`.
            Source::Sim(at) => unsafe { sim.add(at) },
            Source::Kept(at) => self.kept[at..].as_ptr(),
        }
    }
}

fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

/// Check one `ae_stream_submit` batch (`ae_abi::stream`) and append its
/// parts to `out`; an error adds none. `stays` are the ranges of the sim's
/// memory, sorted and apart, whose values stay as they are until the parts
/// are placed; `bytes_of` gives a component's bytes a row.
///
/// # Safety
///
/// `sim` is the sim's memory: readable, though other workers may write
/// parts of it that the batch does not name.
pub unsafe fn take(
    sim: *const [u8],
    record: &[u8],
    stays: &[Range<usize>],
    bytes_of: impl Fn(ComponentId) -> Result<usize>,
    out: &mut Vec<Part>,
) -> Result<()> {
    const HEADER: usize = size_of::<SubmitHeader>();
    const RESERVATION: usize = size_of::<Reservation>();
    const COPY: usize = size_of::<Copy>();
    ensure!(record.len() >= HEADER, "stream batch truncated");
    let (reservations, ids, copies) = (
        u32_at(record, 0) as usize,
        u32_at(record, 4) as usize,
        u32_at(record, 8) as usize,
    );
    let ids_at = HEADER + reservations * RESERVATION;
    let copies_at = ids_at + ids * 8;
    ensure!(
        record.len() == copies_at + copies * COPY,
        "stream batch of {} bytes for {reservations} reservations, {ids} ids, {copies} copies",
        record.len()
    );
    let id = |k: usize| {
        ComponentId(u64::from_le_bytes(
            record[ids_at + k * 8..ids_at + k * 8 + 8].try_into().unwrap(),
        ))
    };
    // Copies by reservation, in the order given.
    let mut by_reservation = vec![Vec::new(); reservations];
    for k in 0..copies {
        let at = copies_at + k * COPY;
        let c = Copy {
            reservation: u32_at(record, at),
            column: u32_at(record, at + 4),
            dst_row: u32_at(record, at + 8),
            rows: u32_at(record, at + 12),
            src: u32_at(record, at + 16),
            reserved: 0,
        };
        ensure!(
            (c.reservation as usize) < reservations,
            "copy {k}: reservation {} of {reservations}",
            c.reservation
        );
        by_reservation[c.reservation as usize].push(c);
    }
    let mut parts = Vec::with_capacity(reservations);
    for (r, copies) in by_reservation.iter_mut().enumerate() {
        let at = HEADER + r * RESERVATION;
        let (first, count, rows) = (
            u32_at(record, at) as usize,
            u32_at(record, at + 4) as usize,
            u32_at(record, at + 8) as usize,
        );
        ensure!(
            first.checked_add(count).is_some_and(|end| end <= ids),
            "reservation {r}: ids {first}+{count} of {ids}"
        );
        if rows == 0 {
            ensure!(copies.is_empty(), "reservation {r}: copies into no rows");
            continue;
        }
        let components: Vec<ComponentId> = (first..first + count).map(id).collect();
        let sizes = components
            .iter()
            .map(|&c| bytes_of(c))
            .collect::<Result<Vec<_>>>()
            .with_context(|| format!("reservation {r}"))?;
        // Each column (the ids, then `count` components) must be covered
        // once, rows 0..rows with no gap or overlap: checked before any
        // value is read.
        copies.sort_by_key(|c| (c.column, c.dst_row));
        let mut columns_seen = 0;
        for group in copies.chunk_by(|a, b| a.column == b.column) {
            let column = group[0].column;
            ensure!(
                column == ENTITIES || (column as usize) < count,
                "reservation {r}: column {column} of {count}"
            );
            let mut row = 0u64;
            for c in group {
                ensure!(
                    c.dst_row as u64 == row,
                    "reservation {r}, column {column}: rows from {} where {row} was next (a gap or an overlap)",
                    c.dst_row
                );
                row += c.rows as u64;
            }
            ensure!(
                row == rows as u64,
                "reservation {r}, column {column}: {row} rows written of {rows}"
            );
            columns_seen += 1;
        }
        ensure!(
            columns_seen == count + 1,
            "reservation {r}: {columns_seen} columns written of {} (the ids and each component)",
            count + 1
        );
        let mut part = Part {
            components,
            sizes,
            rows,
            pieces: Vec::with_capacity(copies.len()),
            kept: Vec::new(),
            links: Vec::new(),
        };
        for c in copies.iter() {
            let column = (c.column != ENTITIES).then_some(c.column as usize);
            let bytes = column.map_or(8, |k| part.sizes[k]) * c.rows as usize;
            let src = c.src as usize;
            ensure!(
                src.checked_add(bytes).is_some_and(|end| end <= sim.len()),
                "reservation {r}: source {src:#x}+{bytes} outside the sim's memory"
            );
            // The range starting last at or before `src`.
            let near = stays.partition_point(|s| s.start <= src).checked_sub(1);
            let source = if near.is_some_and(|k| src + bytes <= stays[k].end) {
                Source::Sim(src)
            } else {
                let at = part.kept.len();
                part.kept.reserve(bytes);
                // SAFETY: the source is inside the sim's memory (checked)
                // and the calling system's to read; the room was reserved.
                unsafe {
                    std::ptr::copy_nonoverlapping(sim.cast::<u8>().add(src), part.kept.as_mut_ptr().add(at), bytes);
                    part.kept.set_len(at + bytes);
                }
                Source::Kept(at)
            };
            part.pieces.push(Piece {
                column,
                row: c.dst_row as usize,
                rows: c.rows as usize,
                source,
            });
        }
        parts.push(part);
    }
    out.append(&mut parts);
    Ok(())
}

/// The copies of one reservation, as the crew runs them: a part per job.
pub struct Fill {
    /// The sim's memory.
    sim: *const u8,
    parts: Arc<Vec<Part>>,
    /// `(part, its first row in the reservation)`.
    jobs: Vec<(usize, usize)>,
    spans: Arc<Spans>,
    next: AtomicUsize,
}

// SAFETY: `sim` is only read, at the parts' checked sources, while `place`
// waits; the sim's columns do not change during a stream run.
unsafe impl Send for Fill {}
unsafe impl Sync for Fill {}

impl Fill {
    pub fn jobs(&self) -> usize {
        self.jobs.len()
    }

    /// Run jobs until none is left.
    pub fn run(&self) -> Result<()> {
        while let Some(&(part, first)) = self.jobs.get(self.next.fetch_add(1, Ordering::Relaxed)) {
            let part = &self.parts[part];
            for p in &part.pieces {
                // SAFETY: the source was checked in `take` and is unchanged
                // (a column of the sim, or kept); each job has its own rows
                // of the reservation, which `place` commits only after the
                // crew is done.
                unsafe {
                    let from = part.source(self.sim, p.source);
                    self.spans.write(p.column, first + p.row, from, p.rows)?;
                }
            }
        }
        Ok(())
    }
}

/// Put `parts` into `frame`, in their order: a reservation per component
/// list. `together` runs a large one's copies on several threads and
/// returns when all are done. The rows added.
///
/// # Safety
///
/// `sim` is the start of the memory given to [`take`], and the columns the parts name have not changed
/// since.
pub unsafe fn place(
    frame: &mut Frame<'_>,
    together: &mut dyn FnMut(Arc<Fill>) -> Result<()>,
    sim: *const u8,
    mut parts: Vec<Part>,
) -> Result<usize> {
    for part in &mut parts {
        frame.link(&std::mem::take(&mut part.links));
    }
    let parts = Arc::new(parts);
    // Component lists in the order first seen.
    let mut lists: Vec<Vec<usize>> = Vec::new();
    let mut list_of: HashMap<&[ComponentId], usize> = HashMap::new();
    for (k, part) in parts.iter().enumerate() {
        let list = *list_of.entry(&part.components).or_insert(lists.len());
        if list == lists.len() {
            lists.push(Vec::new());
        }
        lists[list].push(k);
    }
    let mut total = 0;
    for list in lists {
        let mut rows = 0;
        let jobs: Vec<(usize, usize)> = list
            .iter()
            .map(|&k| {
                let first = rows;
                rows += parts[k].rows;
                (k, first)
            })
            .collect();
        let Part { components, sizes, .. } = &parts[list[0]];
        let reserved = frame.reserve(components, rows)?;
        // The copies go by the render world's sizes, the sources were
        // checked by the sim's.
        for (k, &size) in sizes.iter().enumerate() {
            let there = reserved.spans().size(Some(k))?;
            ensure!(
                there == size,
                "component {:#x} is {size} bytes in the sim and {there} in the render world",
                components[k].0
            );
        }
        let bytes = rows * (8 + sizes.iter().sum::<usize>());
        let fill = Fill {
            sim,
            parts: parts.clone(),
            jobs,
            spans: reserved.spans().clone(),
            next: AtomicUsize::new(0),
        };
        if bytes < FILL_ALONE_BYTES {
            fill.run()?;
        } else {
            together(Arc::new(fill))?;
        }
        // SAFETY: the parts cover every row of every column once (`take`),
        // and the fill ran them all.
        unsafe { reserved.commit() }?;
        total += rows;
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ae_store::pages::PagePool;
    use ae_store::render::{RenderComponent, RenderWorld};

    const HP: u64 = 0x20;

    fn render_world() -> Arc<RenderWorld> {
        let pages = Box::new(Arc::new(PagePool::reserved(16 << 20)));
        let hp = RenderComponent {
            name: "Hp".into(),
            id: HP,
            size: 4,
            align: 4,
        };
        Arc::new(RenderWorld::new(pages, &[hp]).unwrap())
    }

    fn size_of_hp(c: ComponentId) -> Result<usize> {
        ensure!(c.0 == HP, "unknown component");
        Ok(4)
    }

    /// Take one batch and place it on this thread alone.
    fn submit(frame: &mut Frame<'_>, sim: &[u8], record: &[u8], stays: &[Range<usize>]) -> Result<usize> {
        let mut parts = Vec::new();
        unsafe { take(sim, record, stays, size_of_hp, &mut parts)? };
        unsafe { place(frame, &mut |fill: Arc<Fill>| fill.run(), sim.as_ptr(), parts) }
    }

    /// `(entity, hp)` of the rows of the newest frame, in row order.
    fn rows(world: &Arc<RenderWorld>) -> Vec<(u64, u32)> {
        let mut reader = world.reader().unwrap();
        let view = reader.acquire().unwrap();
        let q = world.query(&[ComponentId(HP)]).unwrap();
        let mut got = Vec::new();
        for c in view.chunks(q, &[ComponentId(HP)]).unwrap() {
            let ids = unsafe { std::slice::from_raw_parts(c.entities, c.rows) };
            let hp = unsafe { std::slice::from_raw_parts(c.columns[0].cast::<u32>(), c.rows) };
            got.extend(ids.iter().copied().zip(hp.iter().copied()));
        }
        got
    }

    fn record(reservations: &[Reservation], ids: &[u64], copies: &[Copy]) -> Vec<u8> {
        fn put<T>(out: &mut Vec<u8>, v: &[T]) {
            out.extend_from_slice(unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), size_of_val(v)) });
        }
        let mut out = Vec::new();
        put(
            &mut out,
            &[SubmitHeader {
                reservations: reservations.len() as u32,
                ids: ids.len() as u32,
                copies: copies.len() as u32,
                reserved: 0,
            }],
        );
        put(&mut out, reservations);
        put(&mut out, ids);
        put(&mut out, copies);
        out
    }

    fn copy(column: u32, dst_row: u32, rows: u32, src: u32) -> Copy {
        Copy {
            reservation: 0,
            column,
            dst_row,
            rows,
            src,
            reserved: 0,
        }
    }

    /// A batch fills its rows exactly; a gap, an overlap, a missing column,
    /// a source outside the sim's memory or a bad id is an error and shows
    /// nothing.
    #[test]
    fn a_batch_copies_exactly_or_not_at_all() {
        let world = render_world();
        let mut writer = world.writer().unwrap();
        // The "sim memory": ids 1..=4 at 0, hp 10, 20, 30, 40 at 32.
        let mut sim = Vec::new();
        for e in 1..=4u64 {
            sim.extend_from_slice(&e.to_le_bytes());
        }
        for hp in [10u32, 20, 30, 40] {
            sim.extend_from_slice(&hp.to_le_bytes());
        }
        // Zeros at 48.
        sim.extend_from_slice(&[0; 32]);
        let reservation = |rows| Reservation {
            first_id: 0,
            id_count: 1,
            rows,
            reserved: 0,
        };
        let bad = [
            // A gap in the ids.
            vec![copy(ENTITIES, 0, 1, 0), copy(ENTITIES, 2, 2, 16), copy(0, 0, 4, 32)],
            // An overlap.
            vec![copy(ENTITIES, 0, 4, 0), copy(0, 0, 3, 32), copy(0, 2, 2, 40)],
            // No hp column.
            vec![copy(ENTITIES, 0, 4, 0)],
            // A source past the memory.
            vec![copy(ENTITIES, 0, 4, 0), copy(0, 0, 4, 76)],
            // A column the reservation lacks.
            vec![copy(ENTITIES, 0, 4, 0), copy(0, 0, 4, 32), copy(1, 0, 4, 32)],
            // Entity id 0 (the zeros).
            vec![copy(ENTITIES, 0, 1, 0), copy(ENTITIES, 1, 3, 48), copy(0, 0, 4, 32)],
        ];
        for (k, copies) in bad.iter().enumerate() {
            let mut frame = writer.begin();
            let r = record(&[reservation(4)], &[HP], copies);
            assert!(submit(&mut frame, &sim, &r, &[]).is_err(), "bad batch {k} was taken");
            assert_eq!(frame.rows(), 0, "bad batch {k} left rows");
        }
        // Two copies for the ids (rows 0..2, 2..4), one for the hp.
        let mut frame = writer.begin();
        let good = record(
            &[reservation(4)],
            &[HP],
            &[copy(0, 0, 4, 32), copy(ENTITIES, 2, 2, 16), copy(ENTITIES, 0, 2, 0)],
        );
        assert_eq!(submit(&mut frame, &sim, &good, &[]).unwrap(), 4);
        frame.publish(1);
        assert_eq!(rows(&world), [(1, 10), (2, 20), (3, 30), (4, 40)]);
    }

    /// Values outside the columns that stay are kept when the batch is
    /// taken: the memory may hold something else by the time the parts are
    /// placed. Parts of one component list share a reservation, in order.
    #[test]
    fn passing_values_are_kept_and_parts_keep_their_order() {
        let world = render_world();
        let mut writer = world.writer().unwrap();
        // A range's ids at 0 (reused by each), the hp column at 16.
        let mut sim = vec![0u8; 16];
        for hp in [10u32, 20, 30, 40] {
            sim.extend_from_slice(&hp.to_le_bytes());
        }
        let two = Reservation {
            first_id: 0,
            id_count: 1,
            rows: 2,
            reserved: 0,
        };
        let mut parts = Vec::new();
        for range in 0..2u32 {
            for k in 0..2 {
                let id = (range * 2 + k + 1) as u64;
                sim[k as usize * 8..][..8].copy_from_slice(&id.to_le_bytes());
            }
            let r = record(&[two], &[HP], &[copy(ENTITIES, 0, 2, 0), copy(0, 0, 2, 16 + range * 8)]);
            let sim: *const [u8] = sim.as_slice();
            unsafe { take(sim, &r, std::slice::from_ref(&(16..32)), size_of_hp, &mut parts) }.unwrap();
        }
        assert!(parts.iter().all(|p| p.kept.len() == 16), "the ids, not the column");
        let mut frame = writer.begin();
        let placed = unsafe { place(&mut frame, &mut |fill: Arc<Fill>| fill.run(), sim.as_ptr(), parts) };
        assert_eq!(placed.unwrap(), 4);
        frame.publish(1);
        assert_eq!(rows(&world), [(1, 10), (2, 20), (3, 30), (4, 40)]);
    }
}
