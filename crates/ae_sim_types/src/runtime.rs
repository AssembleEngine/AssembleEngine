//! A runtime's settings and its worlds' digests. The runtime itself is
//! `ae_sim`'s.

use serde::{Deserialize, Serialize};

/// A worker's stack in the guest memory, unless the settings say otherwise.
pub const DEFAULT_STACK_BYTES: u32 = 256 << 10;

/// What a sim module run is measured with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Metering {
    /// Release: no per-instruction cost. Nothing stops a call that never
    /// ends; `ae_sim::watch` reports it and ends the process.
    None,
    /// Dev and bench: wasmtime fuel as a deterministic per-call cost counter
    /// (a counter only: the tank never runs empty).
    Fuel,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct RuntimeConfig {
    /// Instances (and so the most workers a tick may use).
    pub max_workers: usize,
    /// Rows per work range; it divides a column page
    /// (`ae_store::backend::PAGE_ROWS`), so no range crosses a page.
    pub range_rows: usize,
    /// A parallel system with fewer rows than this in total runs as one
    /// job. Row counts are world state, so the choice is deterministic; it
    /// never changes results, only cost.
    pub parallel_min_rows: usize,
    /// The guest memory's size when created, in 64 KiB pages (at least
    /// [`RuntimeConfig::module_pages`]). On Windows it is committed at once; elsewhere untouched pages
    /// take no physical memory.
    pub memory_pages: u64,
    /// The size the guest memory may grow to, in pages; only the page pool
    /// grows it, as it hands out more. The module's maximum must allow it
    /// (sim guests link with `--max-memory=4294967296`).
    pub max_memory_pages: u64,
    /// The module's part of the memory, in pages from offset 0: its static
    /// data and stack, then a small region for wasi-libc's own malloc (its
    /// `sbrk`, which never passes this end). The page pool follows, up to
    /// one page below [`RuntimeConfig::max_memory_pages`]: the guest heap
    /// (`ae-sdk`'s allocator), the host's ranges (event staging, script
    /// slots, worker stacks) and every world's component columns.
    pub module_pages: u64,
    /// The most the guest heap may hold of the pool at once, in bytes
    /// (`None`: no limit beyond the pool's). With none, the heap and the
    /// columns share the pool first come, first served; a limit keeps a
    /// leaking system from starving the columns (its allocation fails
    /// instead).
    pub guest_heap_limit: Option<usize>,
    /// Per-layer event staging area in guest memory, in pages.
    pub event_pages: u64,
    pub stack_bytes: u32,
    /// Pages the pool sets aside before anything else, so every address in
    /// it is that much higher. Tests use it to check that no result depends
    /// on an address.
    #[doc(hidden)]
    pub pool_skew_pages: u64,
    pub metering: Metering,
    /// Run a layer's host systems on the coordinating thread while the
    /// crew's helpers start on its module systems, then join them
    /// (otherwise: module systems first, then host systems). Never changes
    /// results: commands and events are keyed by schedule position.
    pub overlap_hosts: bool,
    /// Ticks a second. Published to modules (`ae_abi::sim::TICK_HZ`) and
    /// host plugins (`HostInit::tick_hz`); a world's results depend on it.
    pub tick_hz: u32,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            max_workers: 1,
            range_rows: 1024,
            parallel_min_rows: 2048,
            memory_pages: 16384,
            max_memory_pages: 65536,
            module_pages: 256,
            guest_heap_limit: None,
            event_pages: 64,
            stack_bytes: DEFAULT_STACK_BYTES,
            pool_skew_pages: 0,
            metering: Metering::None,
            overlap_hosts: true,
            tick_hz: 30,
        }
    }
}

/// Digest of a world: total and per component (by name), plus held events.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Digest {
    pub total: u128,
    pub parts: Vec<(String, u128, u64)>,
}

impl Digest {
    /// Low 64 bits, for printing and pinning.
    pub fn short(&self) -> u64 {
        self.total as u64
    }
}
