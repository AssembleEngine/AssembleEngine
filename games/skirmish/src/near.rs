//! The searches for enemies near a place ([`Near`]), over this tick's
//! [`Seen`]. `ae_services --test near` compiles this file on the host and
//! compares every search with one that looks at each `Seen`.

use super::{ALLIES, Seen};
use ae_sdk::Entity;
use ae_sdk::math::{floor, sqrt};

/// How many of the enemies in its range a wary slot looks at for a clear
/// line at a time ([`Near::look`]), every `SEARCH_EVERY`.
pub const PROBES: usize = 8;

/// Side of [`Near`]'s cells, metres. A power of two: a cell's edges are exact.
pub const CELL: f32 = 32.0;

/// The cell 0 m is in: the order of cells is the order of coordinates
/// (20 bits: ±16,000 km).
const ORIGIN: i32 = 1 << 19;

/// This tick's `Presence`s by allyteam and [`CELL`] ([`Seen`], sorted once a
/// tick), for the nearest-enemy searches: the same answer as checking every
/// one in event order (the nearest; of equals, the first seen), at a cost
/// that follows how many are near rather than how many there are.
pub struct Near<'a> {
    /// Ascending by ([`Near::key`], `seq`): a row of cells is one run.
    seen: &'a [Seen],
    /// The rows of cells that hold any, ascending: a search finds its rows
    /// here and reads `seen` only where they reach it.
    rows: Vec<Row>,
    /// By `Seen::ally`: each allyteam's units, then each one's shots.
    sides: [Side; 2 * ALLIES as usize],
}

/// One allyteam's row of cells: its run in [`Near::seen`].
struct Row {
    /// [`Near::key`] without the column.
    row: u64,
    start: usize,
    end: usize,
    /// The keys of its first and last cell.
    first: u64,
    last: u64,
    /// Its lower edge and its ends, metres.
    y0: f32,
    x0: f32,
    x1: f32,
}

/// The rows of one `Seen::ally` and the box around their cells. Most
/// searches have no enemy near, and end at the box.
#[derive(Clone, Copy, Default)]
struct Side {
    start: usize,
    end: usize,
    low: [f32; 2],
    high: [f32; 2],
}

/// The best found yet: its squared distance, `seq` and index.
type Best = Option<(f32, u32, usize)>;

/// How far `v` is outside `low..high`.
fn gap(v: f32, low: f32, high: f32) -> f32 {
    if v < low {
        low - v
    } else if v > high {
        v - high
    } else {
        0.0
    }
}

/// `r` padded: a point the distance test takes is always in a cell searched,
/// whatever the rounding.
fn padded(r: f32) -> f32 {
    r * 1.001 + 0.01
}

impl<'a> Near<'a> {
    /// `seen` as [`order`] left it.
    pub fn new(seen: &'a [Seen]) -> Self {
        let mut rows: Vec<Row> = Vec::new();
        let mut sides = [Side::default(); 2 * ALLIES as usize];
        let mut start = 0;
        while let Some(p) = seen.get(start) {
            let (row, end) = (p.key >> 20, p.next_row as usize);
            let (first, last, y0) = (p.key, seen[end - 1].key, Self::edge(row));
            let (x0, x1) = (Self::edge(first), Self::edge(last) + CELL);
            if let Some(s) = sides.get_mut(p.ally as usize) {
                if s.start == s.end {
                    (s.start, s.low, s.high) = (rows.len(), [x0, y0], [x1, y0]);
                }
                s.end = rows.len() + 1;
                s.low[0] = if x0 < s.low[0] { x0 } else { s.low[0] };
                s.high = [if x1 > s.high[0] { x1 } else { s.high[0] }, y0 + CELL];
            }
            rows.push(Row {
                row,
                start,
                end,
                first,
                last,
                y0,
                x0,
                x1,
            });
            start = end;
        }
        Near { seen, rows, sides }
    }

    fn cell(v: f32) -> u32 {
        ((floor(v / CELL) as i32).wrapping_add(ORIGIN) as u32) & 0xF_FFFF
    }

    /// The lower edge of the cell in the low 20 bits of `key`, metres.
    fn edge(key: u64) -> f32 {
        ((key & 0xF_FFFF) as i32 - ORIGIN) as f32 * CELL
    }

    /// The order of [`Seen`]: by allyteam, row of cells and column.
    pub fn key(ally: u32, x: f32, y: f32) -> u64 {
        (ally as u64) << 40 | (Self::cell(y) as u64) << 20 | Self::cell(x) as u64
    }

    /// The nearest `Presence` of another allyteam than `me` within `r` of
    /// `(x, y)` that `skip` does not pass over, with its squared distance.
    pub fn nearest_enemy(&self, me: u32, x: f32, y: f32, r: f32, skip: impl Fn(&Seen) -> bool) -> Option<(f32, Seen)> {
        let mut best: Best = None;
        self.enemies(me, x, y, r, |d2, at, limit| {
            let p = &self.seen[at];
            // Of equals, the first `scan` emitted.
            if best.is_none_or(|(bd, bseq, _)| d2 < bd || (d2 == bd && p.seq < bseq)) && !skip(p) {
                best = Some((d2, p.seq, at));
                *limit = d2;
            }
        });
        best.map(|(d2, _, at)| (d2, self.seen[at]))
    }

    /// [`Self::nearest_enemy`] that `doomed` does not pass over either; with
    /// none, the nearest that `skip` alone does not.
    pub fn nearest_spared(
        &self,
        me: u32,
        x: f32,
        y: f32,
        r: f32,
        skip: impl Fn(&Seen) -> bool,
        doomed: impl Fn(&Seen) -> bool,
    ) -> Option<Seen> {
        // The nearest, and the nearest not doomed, which is never nearer. Only
        // the second narrows the search: the first counts where there is no
        // second.
        let (mut any, mut spared): (Best, Best) = (None, None);
        self.enemies(me, x, y, r, |d2, at, limit| {
            let p = &self.seen[at];
            let nearer = |b: Best| b.is_none_or(|(bd, bseq, _)| d2 < bd || (d2 == bd && p.seq < bseq));
            if !nearer(spared) || skip(p) {
                return;
            }
            if nearer(any) {
                any = Some((d2, p.seq, at));
            }
            if !doomed(p) {
                spared = Some((d2, p.seq, at));
                *limit = d2;
            }
        });
        spared.or(any).map(|(.., at)| self.seen[at])
    }

    /// Look number `turn` of a slot at the enemies within `r` that `skip`
    /// does not pass over: [`PROBES`] of them, nearest first; with more, the
    /// next ones each turn, and round again.
    pub fn look(&self, me: u32, x: f32, y: f32, r: f32, turn: u64, skip: impl Fn(&Seen) -> bool) -> Vec<Seen> {
        let mut all: Vec<(f32, u32, usize)> = Vec::new();
        self.enemies(me, x, y, r, |d2, at, _| {
            if !skip(&self.seen[at]) {
                all.push((d2, self.seen[at].seq, at));
            }
        });
        all.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let turns = all.len().div_ceil(PROBES).max(1);
        let from = (turn % turns as u64) as usize * PROBES;
        all.iter().skip(from).take(PROBES).map(|k| self.seen[k.2]).collect()
    }

    /// `e`, an enemy of allyteam `me` that stands at `(x, y)` this tick.
    pub fn find(&self, me: u32, e: Entity, x: f32, y: f32) -> Option<&Seen> {
        (0..ALLIES).filter(|&a| a != me).find_map(|ally| {
            let key = Self::key(ally, x, y);
            let at = self.rows.binary_search_by_key(&(key >> 20), |r| r.row).ok()?;
            self.from(&self.rows[at], key, key)?
                .1
                .iter()
                .take_while(|p| p.key == key)
                .find(|p| p.entity == e)
        })
    }

    /// The enemy shots that can be shot down within `r` of `at` (its `up`
    /// counts) and that those on their way will not shoot down: `held` first,
    /// while it is one, then the nearest, at most [`PROBES`]. Into `out`, by way
    /// of `all`: the caller keeps both from unit to unit, as every allocation
    /// waits for the heap's one lock.
    pub fn shots(
        &self,
        me: u32,
        at: [f32; 3],
        r: f32,
        held: Entity,
        all: &mut Vec<(bool, f32, u32, usize)>,
        out: &mut Vec<Seen>,
    ) {
        all.clear();
        let mut limit = r * r;
        for ally in (0..ALLIES).filter(|&a| a != me) {
            self.of_side(ALLIES + ally, at[0], at[2], &mut limit, |d2, k, _| {
                let p = &self.seen[k];
                let d2 = d2 + (p.up - at[1]) * (p.up - at[1]);
                if d2 <= r * r && p.due < 1.0 {
                    all.push((p.entity != held, d2, p.seq, k));
                }
            });
        }
        all.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)).then(a.2.cmp(&b.2)));
        out.clear();
        out.extend(all.iter().take(PROBES).map(|k| self.seen[k.3]));
    }

    /// The rows of `me`'s own side within `r` of a place (itself too), in no
    /// order that a result may go by but the one they are sorted in.
    #[allow(dead_code)]
    pub fn allies(&self, me: u32, x: f32, y: f32, r: f32, mut found: impl FnMut(&Seen)) {
        let mut limit = r * r;
        self.of_side(me, x, y, &mut limit, |_, at, _| found(&self.seen[at]));
    }

    /// What enemy `e` is seen as, wherever it is: slower than [`Near::find`].
    #[allow(dead_code)]
    pub fn any(&self, me: u32, e: Entity) -> Option<&Seen> {
        self.seen
            .iter()
            .find(|p| p.entity == e && p.ally < ALLIES && p.ally != me)
    }

    /// The `Presence`s of another allyteam than `me` within `r` of `(x, y)`,
    /// as [`Self::of_side`] gives them.
    fn enemies(&self, me: u32, x: f32, y: f32, r: f32, mut found: impl FnMut(f32, usize, &mut f32)) {
        let mut limit = r * r;
        for ally in (0..ALLIES).filter(|&a| a != me) {
            self.of_side(ally, x, y, &mut limit, &mut found);
        }
    }

    /// `r`'s run from the cell `lo` on (to the row's end, and where in `seen`
    /// it starts), if the row reaches the cells `lo` to `hi`.
    fn from(&self, r: &Row, lo: u64, hi: u64) -> Option<(usize, &'a [Seen])> {
        if r.last < lo || r.first > hi {
            return None;
        }
        let run = &self.seen[r.start..r.end];
        let skipped = match r.first >= lo {
            true => 0,
            false => run.partition_point(|p| p.key < lo),
        };
        Some((r.start + skipped, &run[skipped..]))
    }

    /// Every `Presence` with `ally` whose squared distance from `(x, y)` is at
    /// most `limit`: that distance and its index, in no order. `found` may
    /// lower the limit; the rows of cells come nearest first, so that a low
    /// one ends the search early.
    fn of_side(&self, ally: u32, x: f32, y: f32, limit: &mut f32, mut found: impl FnMut(f32, usize, &mut f32)) {
        let side = &self.sides[ally as usize];
        let rows = &self.rows[side.start..side.end];
        let (mut within, mut reach) = (*limit, padded(sqrt(*limit)));
        let (gx, gy) = (gap(x, side.low[0], side.high[0]), gap(y, side.low[1], side.high[1]));
        if rows.is_empty() || gx * gx + gy * gy > reach * reach {
            return;
        }
        // The rows below `y` and the others, from it outwards.
        let mut above = rows.partition_point(|r| r.y0 + CELL <= y);
        let mut below = above;
        loop {
            let under = (below > 0).then(|| y - (rows[below - 1].y0 + CELL));
            let over = rows.get(above).map(|r| gap(y, r.y0, r.y0 + CELL));
            let (row, gy) = match (under, over) {
                (Some(u), o) if o.is_none_or(|o| u < o) => {
                    below -= 1;
                    (&rows[below], u)
                }
                (_, Some(o)) => {
                    above += 1;
                    (&rows[above - 1], o)
                }
                _ => return,
            };
            if gy > reach {
                return;
            }
            let gx = gap(x, row.x0, row.x1);
            if gx * gx + gy * gy > reach * reach {
                continue;
            }
            // Of the row, what the circle covers.
            let half = sqrt(reach * reach - gy * gy);
            let (lo, hi) = (Self::cell(x - half) as u64, Self::cell(x + half) as u64);
            let (lo, hi) = (row.row << 20 | lo, row.row << 20 | hi);
            let Some((from, run)) = self.from(row, lo, hi) else {
                continue;
            };
            for (at, p) in run.iter().enumerate() {
                if p.key > hi {
                    break;
                }
                let (dx, dy) = (p.x - x, p.y - y);
                let d2 = dx * dx + dy * dy;
                if d2 <= *limit {
                    found(d2, from + at, limit);
                }
            }
            if *limit < within {
                (within, reach) = (*limit, padded(sqrt(*limit)));
            }
        }
    }
}

/// Tell each of `sorted` (by key, then `seq`) where the next row of cells
/// starts: [`Near::new`] runs once a row range and goes from row to row.
pub fn order(sorted: &mut [Seen]) {
    let mut next = sorted.len();
    for k in (0..sorted.len()).rev() {
        if k + 1 < next && sorted[k].key >> 20 != sorted[k + 1].key >> 20 {
            next = k + 1;
        }
        sorted[k].next_row = next as u32;
    }
}
