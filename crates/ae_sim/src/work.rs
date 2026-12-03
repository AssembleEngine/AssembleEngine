//! Work ranges: the unit of parallel system execution.

use ae_store::backend::{Query, World};
use ae_store::pages::PagePool;
use ae_store::{Access, MAX_QUERY_TERMS, Term};
use ae_wasm::GuestMemory;
use anyhow::{Result, ensure};

/// A slice of one table matched by a query, at most `range_rows` long.
#[derive(Clone, Copy, Debug)]
pub struct WorkRange {
    /// Position in the system's range list: table order, then row order.
    pub index: u32,
    /// Host pointer to the range's entity ids (on the host heap: guests never
    /// see the entity columns).
    pub entities: *const u64,
    pub count: u32,
    /// Guest offset of each term's column at the first row of the range.
    pub columns: [u32; MAX_QUERY_TERMS],
}

unsafe impl Send for WorkRange {}
unsafe impl Sync for WorkRange {}

/// Every range of a query, in a deterministic order (archetype creation
/// order, then row order). The ranges are valid until the next structural
/// change. Every column must lie in `columns`, inside `memory`.
pub fn ranges(
    world: &World,
    query: Query,
    terms: &[Term],
    range_rows: usize,
    memory: GuestMemory,
    columns: &PagePool,
) -> Result<Vec<WorkRange>> {
    ensure!(range_rows > 0, "range_rows must be positive");
    // A NOT term has no column: the readable terms keep their relative
    // order (the guest's `RunDesc` and a host chunk index that list).
    let readable: Vec<(usize, usize)> = {
        let mut sizes = Vec::new();
        let mut skipped = 0;
        for (index, t) in terms.iter().enumerate() {
            if t.access == Access::Without {
                skipped += 1;
                continue;
            }
            sizes.push((index, world.component_size(t.component)?));
        }
        let _ = skipped;
        sizes
    };
    let mut out = Vec::new();
    // SAFETY: the offsets stay inside the chunk's columns (`count` rows).
    unsafe {
        world.for_each_chunk(query, terms, |chunk| {
            for &(term, _) in &readable {
                ensure!(
                    columns.contains(chunk.fields[term]),
                    "a column is outside the page pool"
                );
            }
            let mut first = 0;
            while first < chunk.count {
                let count = range_rows.min(chunk.count - first);
                let mut columns = [0u32; MAX_QUERY_TERMS];
                for (slot, &(term, size)) in readable.iter().enumerate() {
                    columns[slot] = memory.offset(chunk.fields[term].add(first * size));
                }
                out.push(WorkRange {
                    index: out.len() as u32,
                    entities: chunk.entities.add(first),
                    count: count as u32,
                    columns,
                });
                first += count;
            }
            Ok(())
        })?;
    }
    Ok(out)
}
