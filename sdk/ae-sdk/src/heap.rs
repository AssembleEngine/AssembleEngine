//! The sim module's heap: its global allocator, installed by this crate:
//! [`ae_heap`]'s page heap, with the script arenas in front.
//!
//! A sim module shares one memory with the engine, which lays it out: the
//! module's static data and stack, then one page pool for everything else
//! (every world's component columns, the host's ranges and this heap). The
//! heap is dlmalloc (the `dlmalloc` crate, the allocator of Rust's own
//! `wasm32-unknown-unknown` std), which takes whole pages from the pool
//! (`env.ae_pages_alloc`) wherever they are free and gives back the pages it
//! no longer needs (`env.ae_pages_free`). The memory grows only when the pool
//! does, never from the guest.
//!
//! Every instance (worker) shares the heap, behind a lock: a waiting
//! instance spins briefly, then yields its thread (`sched_yield`). A block
//! may be freed by another instance than the one that allocated it.
//!
//! wasi-libc's own malloc (for libc's internal needs only, since Rust
//! allocations come here) runs in a small region of the module's part
//! through this crate's `sbrk`.
//!
//! With the `script` feature, a coroutine's poll allocates from its
//! instance's bump arena instead ([`crate::script`]).
//!
//! Installed on `wasm32-wasip1-threads` with the `heap` feature (a
//! default): a client module that shares the component types turns it off
//! and keeps its own allocator; a native build forwards to
//! [`std::alloc::System`].

use core::alloc::{GlobalAlloc, Layout};

/// The module's global allocator (installed by this crate on the sim
/// target; a module does not declare one).
pub struct Heap;

unsafe impl GlobalAlloc for Heap {
    #[inline]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        #[cfg(feature = "script")]
        if let Some(p) = crate::script::bump_alloc(layout) {
            return p;
        }
        unsafe { alloc(layout) }
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        #[cfg(feature = "script")]
        if let Some(p) = crate::script::bump_alloc(layout) {
            unsafe { core::ptr::write_bytes(p, 0, layout.size()) };
            return p;
        }
        unsafe { alloc_zeroed(layout) }
    }

    #[inline]
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        #[cfg(feature = "script")]
        if crate::script::bump_owns(ptr) {
            return;
        }
        unsafe { dealloc(ptr, layout) }
    }

    #[inline]
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        #[cfg(feature = "script")]
        if crate::script::bump_owns(ptr) {
            // SAFETY: the caller's layout rules hold for the new size.
            let new = unsafe { self.alloc(Layout::from_size_align_unchecked(new_size, layout.align())) };
            if !new.is_null() {
                unsafe { core::ptr::copy_nonoverlapping(ptr, new, layout.size().min(new_size)) };
            }
            return new;
        }
        unsafe { realloc(ptr, layout, new_size) }
    }
}

#[cfg(all(feature = "heap", target_family = "wasm", target_os = "wasi"))]
#[global_allocator]
static HEAP: Heap = Heap;

pub(crate) use ae_heap::{alloc, alloc_zeroed, dealloc, realloc};
