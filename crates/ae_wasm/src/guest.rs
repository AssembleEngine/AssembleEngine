//! What every module over a host-made shared memory gets, sim or client:
//! the memory's layout ([`GuestSpace`]: the module's part, then one page
//! pool), the guest heap's pages ([`GuestPages`], for `ae-heap`'s
//! allocator), libc's small `sbrk` region ([`GuestHeap`]) and the few WASI
//! calls Rust's std makes ([`link_io`]).
//!
//! | Import | What it does |
//! |---|---|
//! | `env.ae_pages_alloc(bytes) -> addr` | whole pool pages for the guest heap; 0 when there are none |
//! | `env.ae_pages_free(addr, bytes)` | give them back (traps on pages the heap does not hold) |
//! | `env.ae_sbrk(increment) -> old` | wasi-libc's malloc's break, inside its region; `u32::MAX` past it |
//! | `wasi_snapshot_preview1::sched_yield()` | yield the thread (the guest heap's lock waits with it) |
//! | `wasi_snapshot_preview1::environ_sizes_get`, `environ_get` | an empty environment |
//! | `wasi_snapshot_preview1::fd_write` | stdout and stderr kept for the next error (at most [`OUTPUT_BYTES`] per call) |

use ae_ecs::{Grow, PagePool, PageSource};
use anyhow::{Context, Result, ensure};
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use wasmtime::{Caller, Linker, SharedMemory};

use crate::{GuestMemory, PAGE_BYTES};

/// Guest output kept per call (`fd_write` to fd 1 or 2); the rest is dropped.
pub const OUTPUT_BYTES: usize = 4096;

/// wasi-libc's malloc's region `[start, end)` of guest memory, handed out by
/// `env.ae_sbrk` (the `sbrk` of `ae-heap`) from any instance. The break only
/// grows or shrinks inside the region; a request past either end fails.
#[derive(Debug)]
pub struct GuestHeap {
    start: u32,
    end: u32,
    brk: AtomicU32,
}

impl GuestHeap {
    /// A region from the end of the module's initial memory (`start`, where
    /// wasi-libc's malloc stops taking memory on its own) to `end`.
    pub fn new(start: u32, end: u32) -> Self {
        assert!(start <= end, "heap region {start:#x}..{end:#x}");
        Self {
            start,
            end,
            brk: AtomicU32::new(start),
        }
    }

    /// `sbrk(increment)`: the old break, or `u32::MAX` when the new one would
    /// leave the region.
    pub fn sbrk(&self, increment: i32) -> u32 {
        let mut old = self.brk.load(Ordering::Relaxed);
        loop {
            let new = old as i64 + increment as i64;
            if new < self.start as i64 || new > self.end as i64 {
                return u32::MAX;
            }
            match self
                .brk
                .compare_exchange_weak(old, new as u32, Ordering::AcqRel, Ordering::Relaxed)
            {
                Ok(_) => return old,
                Err(now) => old = now,
            }
        }
    }

    /// The current break: guest memory below it is the module's (static
    /// data, stack, heap).
    pub fn brk(&self) -> u32 {
        self.brk.load(Ordering::Relaxed)
    }

    pub fn end(&self) -> u32 {
        self.end
    }
}

/// The guest heap's pages: `ae-heap`'s allocator (dlmalloc) takes them from
/// the memory's [`PagePool`] (`env.ae_pages_alloc`) and gives them back
/// (`env.ae_pages_free`), from any instance, beside the worlds' columns.
///
/// It knows which pages the heap holds, so a guest can give back only those
/// (never a column's), and it refuses pages past an optional limit on what
/// the heap holds at once.
pub struct GuestPages {
    pool: Arc<PagePool>,
    /// The pool's base, in bytes from the memory's start (never 0, so 0 can
    /// mean no pages).
    at: u32,
    page: usize,
    held: AtomicUsize,
    limit: usize,
    /// A bit per pool page the heap holds.
    owned: Box<[AtomicU64]>,
}

impl GuestPages {
    /// Pages of `pool`, whose base is `at` bytes into the memory; the heap
    /// holds at most `limit` bytes of them at once (`None`: as many as the
    /// pool has).
    pub fn new(pool: Arc<PagePool>, at: u32, limit: Option<usize>) -> Self {
        assert!(at > 0, "the pool starts past the module's data");
        let page = PageSource::page_bytes(&*pool);
        let words = (pool.capacity() / page).div_ceil(64);
        Self {
            pool,
            at,
            page,
            held: AtomicUsize::new(0),
            limit: limit.unwrap_or(usize::MAX),
            owned: (0..words).map(|_| AtomicU64::new(0)).collect(),
        }
    }

    /// `bytes` rounded up to whole pages: their address, or 0 when the pool
    /// has no room or the limit would be passed.
    pub fn alloc(&self, bytes: u32) -> u32 {
        let Some(size) = (bytes as usize).max(1).checked_next_multiple_of(self.page) else {
            return 0;
        };
        let held = self.held.fetch_add(size, Ordering::Relaxed);
        if held.checked_add(size).is_none_or(|h| h > self.limit) {
            self.held.fetch_sub(size, Ordering::Relaxed);
            return 0;
        }
        let Some(offset) = self.pool.alloc(size) else {
            self.held.fetch_sub(size, Ordering::Relaxed);
            return 0;
        };
        for page in offset / self.page..(offset + size) / self.page {
            self.owned[page / 64].fetch_or(1 << (page % 64), Ordering::Relaxed);
        }
        self.at + offset as u32
    }

    /// Give back `bytes` at `addr`: whole pages, every one held by the heap.
    pub fn free(&self, addr: u32, bytes: u32) -> Result<()> {
        let (offset, size) = ((addr as usize).wrapping_sub(self.at as usize), bytes as usize);
        ensure!(
            addr >= self.at
                && offset.is_multiple_of(self.page)
                && size > 0
                && size.is_multiple_of(self.page)
                && offset + size <= self.pool.capacity(),
            "the guest heap gave back {bytes} bytes at {addr:#x}, not whole pages of the pool"
        );
        let pages = offset / self.page..(offset + size) / self.page;
        let held = |page: usize| self.owned[page / 64].load(Ordering::Relaxed) & (1 << (page % 64)) != 0;
        ensure!(
            pages.clone().all(held),
            "the guest heap gave back pages it does not hold ({bytes} bytes at {addr:#x})"
        );
        for page in pages {
            self.owned[page / 64].fetch_and(!(1 << (page % 64)), Ordering::Relaxed);
        }
        self.held.fetch_sub(size, Ordering::Relaxed);
        self.pool.free(offset, size);
        Ok(())
    }

    /// Bytes of pages the heap holds.
    pub fn held(&self) -> usize {
        self.held.load(Ordering::Relaxed)
    }
}

/// How a host-made shared memory is laid out.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    /// The module's own initial memory (static data and stack), in 64 KiB
    /// pages: libc's `sbrk` region starts there.
    pub initial_pages: u64,
    /// The module's part (static data, stack, libc's region), in 64 KiB
    /// pages; the pool starts there.
    pub module_pages: u64,
    /// The memory's maximum, in 64 KiB pages.
    pub max_memory_pages: u64,
    /// The pool's page size, in bytes.
    pub pool_page_bytes: usize,
    /// Most bytes the guest heap holds at once (`None`: no limit).
    pub heap_limit: Option<usize>,
}

/// A host-made shared memory laid out as the module's part, then one page
/// pool for everything else (the guest heap, the host's ranges and the
/// worlds' columns), which grows the memory as its top passes the end.
/// Nothing else grows it: a module built against `ae-heap` contains no
/// `memory.grow`.
pub struct GuestSpace {
    pub memory: SharedMemory,
    pub pool: Arc<PagePool>,
    /// The pool's base, in bytes from the memory's start.
    pub pool_at: u32,
    /// libc's `sbrk` region.
    pub heap: Arc<GuestHeap>,
    /// The guest heap's pages.
    pub pages: Arc<GuestPages>,
}

impl GuestSpace {
    /// Lay out `memory`, which must already hold the module's part.
    pub fn new(memory: SharedMemory, layout: Layout) -> Result<Self> {
        let Layout {
            initial_pages,
            module_pages,
            max_memory_pages,
            pool_page_bytes,
            heap_limit,
        } = layout;
        ensure!(
            initial_pages < module_pages,
            "the module's initial memory ({initial_pages} pages) leaves no room for libc's heap below {module_pages} pages"
        );
        ensure!(
            memory.data_size() as u64 >= module_pages * PAGE_BYTES,
            "the memory is smaller than the module's part"
        );
        let heap = Arc::new(GuestHeap::new(
            (initial_pages * PAGE_BYTES) as u32,
            (module_pages * PAGE_BYTES) as u32,
        ));
        // The last page stays unused: a column ending at 4 GiB would have a
        // one-past-the-end address that wraps to 0.
        let pool_pages = max_memory_pages.saturating_sub(module_pages + 1);
        ensure!(
            pool_pages > 0,
            "a memory of at most {max_memory_pages} pages leaves no room after the module's {module_pages} pages"
        );
        let pool_at = module_pages * PAGE_BYTES;
        let grow_memory = memory.clone();
        let grow: Grow = Box::new(move |len| {
            let end = pool_at + len as u64;
            let have = grow_memory.data_size() as u64;
            end <= have || grow_memory.grow((end - have).div_ceil(PAGE_BYTES)).is_ok()
        });
        let usable = (memory.data_size() as u64).saturating_sub(pool_at) as usize;
        let base = NonNull::new(GuestMemory::of(&memory).ptr(pool_at as u32)).context("null guest memory")?;
        // SAFETY: the range is the pool's alone (the layout above), a shared
        // memory never moves (its whole maximum is reserved), `grow` makes
        // pages usable before the pool hands them out, and the memory lives
        // as long as the pool (its owner).
        // Free pages read as zeros (a fresh memory's are, and the pool keeps
        // them so): what a page held before it was freed never shows, so a
        // world filled from an image of the occupied pages reads everywhere
        // as the one the image was taken of.
        let pool = Arc::new(
            unsafe {
                PagePool::new(
                    base,
                    (pool_pages * PAGE_BYTES) as usize,
                    pool_page_bytes,
                    usable,
                    Some(grow),
                    Box::new(memory.clone()),
                )
            }
            .zero_freed(),
        );
        let pages = Arc::new(GuestPages::new(pool.clone(), pool_at as u32, heap_limit));
        Ok(Self {
            memory,
            pool,
            pool_at: pool_at as u32,
            heap,
            pages,
        })
    }

    /// `bytes` from the pool for the host's own use: their guest offset.
    pub fn take(&self, bytes: u64, what: &str) -> Result<u32> {
        let offset = self
            .pool
            .alloc(bytes as usize)
            .with_context(|| format!("no room in guest memory for {what} ({bytes} bytes)"))?;
        Ok(self.pool_at + offset as u32)
    }
}

/// Store data that answers [`link_io`]'s imports.
pub trait GuestIo: 'static {
    fn memory(&self) -> &SharedMemory;
    /// libc's region (`None`: `ae_sbrk` fails).
    fn heap(&self) -> Option<&GuestHeap>;
    /// The guest heap's pages (`None`: `ae_pages_alloc` fails).
    fn pages(&self) -> Option<&GuestPages>;
    /// What the guest wrote to stdout and stderr during the current call.
    fn output(&mut self) -> &mut Vec<u8>;
}

static YIELDS: AtomicU64 = AtomicU64::new(0);

/// Times any guest instance in this process waited on a lock with
/// `sched_yield` (the guest heap's lock, or wasi-libc's malloc's, under
/// contention).
pub fn sched_yields() -> u64 {
    YIELDS.load(Ordering::Relaxed)
}

fn trap(error: anyhow::Error) -> wasmtime::Error {
    wasmtime::Error::msg(format!("{error:#}"))
}

/// Define the guest heap's imports and the WASI calls Rust's std makes (see
/// the module docs). Every other WASI import is the caller's to refuse or
/// trap.
pub fn link_io<T: GuestIo>(linker: &mut Linker<T>) -> Result<()> {
    // The guest heap's lock (and wasi-libc's malloc's) calls this while it
    // waits for another instance to release the heap. Yielding has no effect
    // on results, only on how the wait is spent.
    linker.func_wrap("wasi_snapshot_preview1", "sched_yield", || -> i32 {
        YIELDS.fetch_add(1, Ordering::Relaxed);
        std::thread::yield_now();
        0
    })?;
    linker.func_wrap("env", "ae_pages_alloc", |caller: Caller<'_, T>, bytes: u32| -> u32 {
        caller.data().pages().map_or(0, |pages| pages.alloc(bytes))
    })?;
    linker.func_wrap(
        "env",
        "ae_pages_free",
        |caller: Caller<'_, T>, addr: u32, bytes: u32| -> wasmtime::Result<()> {
            caller
                .data()
                .pages()
                .context("the guest heap gave back pages it never had")
                .and_then(|pages| pages.free(addr, bytes))
                .map_err(trap)
        },
    )?;
    linker.func_wrap("env", "ae_sbrk", |caller: Caller<'_, T>, increment: i32| -> u32 {
        caller.data().heap().map_or(u32::MAX, |heap| heap.sbrk(increment))
    })?;
    // An empty environment: Rust's panic hook reads `RUST_BACKTRACE` before
    // it prints. The same (empty) for every guest, so it cannot reach results.
    linker.func_wrap(
        "wasi_snapshot_preview1",
        "environ_sizes_get",
        |caller: Caller<'_, T>, count: u32, bytes: u32| -> i32 {
            const EFAULT: i32 = 21;
            let memory = caller.data().memory();
            match write_guest(memory, count, &0u32.to_le_bytes()).and(write_guest(memory, bytes, &0u32.to_le_bytes())) {
                Ok(()) => 0,
                Err(_) => EFAULT,
            }
        },
    )?;
    linker.func_wrap("wasi_snapshot_preview1", "environ_get", |_: u32, _: u32| -> i32 { 0 })?;
    // Rust's panic and out-of-memory messages go to stderr. They are kept for
    // the error the trap that follows becomes; nothing else sees them, so
    // they cannot reach results. Other descriptors fail with EBADF.
    linker.func_wrap(
        "wasi_snapshot_preview1",
        "fd_write",
        |mut caller: Caller<'_, T>, fd: u32, iovs: u32, iovs_len: u32, nwritten: u32| -> i32 {
            const EBADF: i32 = 8;
            const EFAULT: i32 = 21;
            const EINVAL: i32 = 28;
            if fd != 1 && fd != 2 {
                return EBADF;
            }
            if iovs_len > 1024 {
                return EINVAL;
            }
            let ctx = caller.data_mut();
            let memory = ctx.memory().clone();
            let Ok(list) = read_guest(&memory, iovs, iovs_len as usize * 8) else {
                return EFAULT;
            };
            let mut written = 0u32;
            for iov in list.as_chunks::<8>().0 {
                let ptr = u32::from_le_bytes([iov[0], iov[1], iov[2], iov[3]]);
                let len = u32::from_le_bytes([iov[4], iov[5], iov[6], iov[7]]);
                let output = ctx.output();
                let room = OUTPUT_BYTES.saturating_sub(output.len());
                let Ok(bytes) = read_guest(&memory, ptr, (len as usize).min(room)) else {
                    return EFAULT;
                };
                output.extend_from_slice(&bytes);
                written = written.saturating_add(len);
            }
            let Ok(()) = write_guest(&memory, nwritten, &written.to_le_bytes()) else {
                return EFAULT;
            };
            0
        },
    )?;
    Ok(())
}

/// One instance's view of a shared guest memory, for host calls' bounds
/// checks: its base and the largest size it has seen. A shared memory never
/// moves or shrinks, so a range within that size is in bounds without
/// asking the memory, whose size sits behind a lock every instance takes
/// (`SharedMemory::data_size`): about 7% of a 10,000-a-side battle's sim
/// threads when every host call asked it. Only a range past the size seen
/// asks, and keeps the answer.
pub struct GuestView {
    memory: SharedMemory,
    base: GuestMemory,
    seen: AtomicUsize,
}

impl GuestView {
    pub fn new(memory: SharedMemory) -> Self {
        Self {
            base: GuestMemory::of(&memory),
            seen: AtomicUsize::new(memory.data_size()),
            memory,
        }
    }

    pub fn shared(&self) -> &SharedMemory {
        &self.memory
    }

    /// The host pointer of guest range `ptr..ptr + len`, or an error when
    /// the range is outside the memory.
    pub fn range(&self, ptr: u32, len: usize) -> Result<*mut u8> {
        let end = ptr as usize + len;
        if end > self.seen.load(Ordering::Relaxed) {
            let size = self.memory.data_size();
            self.seen.store(size, Ordering::Relaxed);
            ensure!(end <= size, "guest range {ptr:#x}+{len} is out of bounds");
        }
        Ok(self.base.ptr(ptr))
    }

    /// Copy `len` bytes at guest offset `ptr`, bounds-checked.
    pub fn read(&self, ptr: u32, len: usize) -> Result<Vec<u8>> {
        let src = self.range(ptr, len)?;
        let mut out = vec![0u8; len];
        // SAFETY: as `read_guest`.
        unsafe { std::ptr::copy_nonoverlapping(src, out.as_mut_ptr(), len) };
        Ok(out)
    }
}

/// Copy `len` bytes at guest offset `ptr`, bounds-checked.
pub fn read_guest(memory: &SharedMemory, ptr: u32, len: usize) -> Result<Vec<u8>> {
    let end = ptr as usize + len;
    ensure!(end <= memory.data_size(), "guest range {ptr:#x}+{len} is out of bounds");
    let mut out = vec![0u8; len];
    // SAFETY: in bounds. Shared memory may be written by other instances
    // concurrently; callers read ranges nothing else writes meanwhile.
    unsafe {
        std::ptr::copy_nonoverlapping(
            (memory.data().as_ptr() as *const u8).add(ptr as usize),
            out.as_mut_ptr(),
            len,
        )
    };
    Ok(out)
}

/// Copy `bytes` to guest offset `ptr`, bounds-checked.
pub fn write_guest(memory: &SharedMemory, ptr: u32, bytes: &[u8]) -> Result<()> {
    let end = ptr as usize + bytes.len();
    ensure!(
        end <= memory.data_size(),
        "guest range {ptr:#x}+{} is out of bounds",
        bytes.len()
    );
    // SAFETY: in bounds; the guest passed this location for the result.
    unsafe {
        std::ptr::copy_nonoverlapping(
            bytes.as_ptr(),
            (memory.data().as_ptr() as *mut u8).add(ptr as usize),
            bytes.len(),
        )
    };
    Ok(())
}

pub use snapshot::HeapImage;
mod snapshot {
    use super::*;
    /// Host-side ownership of heap pages. The allocator itself lives in WASM.
    #[derive(serde::Serialize, serde::Deserialize)]
    pub struct HeapImage {
        brk: u32,
        owned: Vec<u64>,
        held: usize,
    }

    impl GuestPages {
        pub fn validate_image(&self, heap: &GuestHeap, saved: &HeapImage) -> Result<Vec<(usize, usize)>> {
            ensure!(
                (heap.start..=heap.end).contains(&saved.brk)
                    && saved.owned.len() == self.owned.len()
                    && saved.held <= self.limit,
                "invalid heap bounds"
            );
            let mut pages = Vec::new();
            for (i, &bits) in saved.owned.iter().enumerate() {
                let mut word = bits;
                while word != 0 {
                    let offset = (i * 64 + word.trailing_zeros() as usize) * self.page;
                    ensure!(offset < self.pool.capacity(), "heap page outside pool");
                    pages.push((offset, self.page));
                    word &= word - 1;
                }
            }
            ensure!(pages.len() * self.page == saved.held, "incorrect heap byte count");
            Ok(pages)
        }

        pub fn image(&self, heap: &GuestHeap) -> HeapImage {
            HeapImage {
                brk: heap.brk(),
                owned: self.owned.iter().map(|word| word.load(Ordering::Relaxed)).collect(),
                held: self.held.load(Ordering::Relaxed),
            }
        }

        /// # Safety
        /// Restore only together with the matching pool and linear memory into
        /// a quiescent runtime with the same configuration.
        pub unsafe fn restore_image(&self, heap: &GuestHeap, image: &HeapImage) {
            assert_eq!(self.owned.len(), image.owned.len());
            for (word, &value) in self.owned.iter().zip(&image.owned) {
                word.store(value, Ordering::Relaxed);
            }
            self.held.store(image.held, Ordering::Relaxed);
            heap.brk.store(image.brk, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_view_follows_the_memory_as_it_grows() {
        let engine = wasmtime::Engine::new(&crate::sim_config(crate::Metering::None)).unwrap();
        let memory = SharedMemory::new(&engine, wasmtime::MemoryType::shared(1, 4).unwrap()).unwrap();
        let view = GuestView::new(memory.clone());
        let page = 65536;
        assert!(view.range(0, page).is_ok());
        assert!(view.range(1, page).is_err(), "past the one page");
        memory.grow(1).unwrap();
        assert!(view.range(1, page).is_ok(), "the second page, seen once asked");
        assert!(view.range(page as u32, page + 1).is_err(), "past the two pages");
        assert_eq!(view.range(8, 4).unwrap(), unsafe { view.base.base().add(8) });
    }

    #[test]
    fn the_guest_heap_gives_back_only_its_own_pages() {
        let pool = Arc::new(PagePool::reserved(64 << 12));
        let column = pool.alloc(4096).unwrap();
        let pages = GuestPages::new(pool.clone(), 0x10_0000, Some(8 << 12));
        let a = pages.alloc(5000);
        assert_eq!(
            (a, pages.held()),
            (0x10_0000 + 4096, 2 << 12),
            "whole pages, past the column's"
        );
        let b = pages.alloc(6 << 12);
        assert_ne!(b, 0);
        assert_eq!(pages.alloc(1), 0, "the limit");
        assert_eq!(pages.held(), 8 << 12);

        assert!(pages.free(0x10_0000 + column as u32, 4096).is_err(), "a column's page");
        assert!(pages.free(a + 1, 4096).is_err(), "not a page");
        assert!(pages.free(b, 7 << 12).is_err(), "past what it holds");
        pages.free(a + 4096, 4096).unwrap();
        assert!(pages.free(a + 4096, 4096).is_err(), "twice");
        pages.free(a, 4096).unwrap();
        pages.free(b, 6 << 12).unwrap();
        assert_eq!((pages.held(), pool.stats().used), (0, 4096));
        assert_eq!(pages.alloc(4096), a, "freed pages are reused");

        let none = GuestPages::new(pool, 0x10_0000, None);
        assert_eq!(none.alloc(64 << 12), 0, "more than the pool has");
    }
}
