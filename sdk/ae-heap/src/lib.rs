//! The guest heap of AssembleEngine modules (sim and client): dlmalloc (the
//! `dlmalloc` crate, the allocator of Rust's own `wasm32-unknown-unknown`
//! std) over pages of the engine's page pool.
//!
//! A module shares its memory with the engine, which lays it out: the
//! module's static data and stack, then one page pool for everything else
//! (the render or sim world's columns, the host's ranges and this heap).
//! The heap takes whole pages from the pool (`env.ae_pages_alloc`) wherever
//! they are free and gives back the pages it no longer needs
//! (`env.ae_pages_free`). The memory grows only when the pool does, never
//! from the guest.
//!
//! Every instance shares the heap, behind a lock: a waiting instance spins
//! briefly, then yields its thread (`sched_yield`). A block may be freed by
//! another instance than the one that allocated it.
//!
//! wasi-libc's own malloc (for libc's internal needs only, since Rust
//! allocations come here) runs in a small region of the module's part
//! through this crate's `sbrk` (`env.ae_sbrk`).
//!
//! The SDKs install it: `ae-sdk` as `ae_sdk::heap::Heap` (with its script
//! arenas in front), `ae-render-sdk` as [`PageHeap`]. Only for the wasi
//! targets: elsewhere the functions forward to [`std::alloc::System`].

use core::alloc::{GlobalAlloc, Layout};

/// The page heap as a global allocator.
pub struct PageHeap;

unsafe impl GlobalAlloc for PageHeap {
    #[inline]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        unsafe { alloc(layout) }
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        unsafe { alloc_zeroed(layout) }
    }

    #[inline]
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { dealloc(ptr, layout) }
    }

    #[inline]
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        unsafe { realloc(ptr, layout, new_size) }
    }
}

#[cfg(all(target_family = "wasm", target_os = "wasi"))]
pub use pages::{alloc, alloc_zeroed, dealloc, realloc};

#[cfg(not(all(target_family = "wasm", target_os = "wasi")))]
pub use system::{alloc, alloc_zeroed, dealloc, realloc};

#[cfg(not(all(target_family = "wasm", target_os = "wasi")))]
mod system {
    use core::alloc::{GlobalAlloc, Layout};
    use std::alloc::System;

    /// # Safety
    ///
    /// As [`core::alloc::GlobalAlloc`]'s method of the same name.
    pub unsafe fn alloc(layout: Layout) -> *mut u8 {
        unsafe { System.alloc(layout) }
    }

    /// # Safety
    ///
    /// As [`core::alloc::GlobalAlloc`]'s method of the same name.
    pub unsafe fn alloc_zeroed(layout: Layout) -> *mut u8 {
        unsafe { System.alloc_zeroed(layout) }
    }

    /// # Safety
    ///
    /// As [`core::alloc::GlobalAlloc`]'s method of the same name.
    pub unsafe fn dealloc(ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    /// # Safety
    ///
    /// As [`core::alloc::GlobalAlloc`]'s method of the same name.
    pub unsafe fn realloc(ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[cfg(all(target_family = "wasm", target_os = "wasi"))]
mod pages {
    use core::alloc::Layout;
    use core::cell::UnsafeCell;
    use core::sync::atomic::{AtomicBool, Ordering};
    use dlmalloc::Dlmalloc;

    #[link(wasm_import_module = "env")]
    unsafe extern "C" {
        /// `bytes` rounded up to whole pool pages: their address, or 0 when
        /// there are none.
        fn ae_pages_alloc(bytes: u32) -> u32;
        /// Give back pages from `ae_pages_alloc` (traps on any others).
        fn ae_pages_free(addr: u32, bytes: u32);
        /// The old break, or `u32::MAX` when the request falls outside
        /// libc's region.
        fn ae_sbrk(increment: i32) -> u32;
    }

    /// The pool's page size.
    const PAGE: usize = 4096;

    /// dlmalloc's system allocator: pool pages from the host.
    struct Pages;

    // SAFETY: regions are whole pages the host hands out once and takes back
    // only through `free` / `free_part`.
    unsafe impl dlmalloc::Allocator for Pages {
        fn alloc(&self, size: usize) -> (*mut u8, usize, u32) {
            let Some(size) = size.checked_next_multiple_of(PAGE) else {
                return (core::ptr::null_mut(), 0, 0);
            };
            match unsafe { ae_pages_alloc(size as u32) } {
                0 => (core::ptr::null_mut(), 0, 0),
                addr => (addr as usize as *mut u8, size, 0),
            }
        }

        fn remap(&self, _: *mut u8, _: usize, _: usize, _: bool) -> *mut u8 {
            core::ptr::null_mut()
        }

        fn free_part(&self, ptr: *mut u8, oldsize: usize, newsize: usize) -> bool {
            // dlmalloc trims in multiples of its granularity (whole pages).
            if newsize >= oldsize || !newsize.is_multiple_of(PAGE) || !oldsize.is_multiple_of(PAGE) {
                return false;
            }
            unsafe { ae_pages_free(ptr as usize as u32 + newsize as u32, (oldsize - newsize) as u32) };
            true
        }

        fn free(&self, ptr: *mut u8, size: usize) -> bool {
            unsafe { ae_pages_free(ptr as usize as u32, size as u32) };
            true
        }

        fn can_release_part(&self, _flags: u32) -> bool {
            true
        }

        fn allocates_zeros(&self) -> bool {
            // Pages come back to the pool with whatever was in them.
            false
        }

        fn page_size(&self) -> usize {
            PAGE
        }
    }

    struct Shared {
        locked: AtomicBool,
        heap: UnsafeCell<Dlmalloc<Pages>>,
    }

    // SAFETY: the heap is reached only while `locked` is held.
    unsafe impl Sync for Shared {}

    static SHARED: Shared = Shared {
        locked: AtomicBool::new(false),
        heap: UnsafeCell::new(Dlmalloc::new_with_allocator(Pages)),
    };

    struct Guard;

    impl Drop for Guard {
        fn drop(&mut self) {
            SHARED.locked.store(false, Ordering::Release);
        }
    }

    #[inline]
    fn with<R>(f: impl FnOnce(&mut Dlmalloc<Pages>) -> R) -> R {
        if SHARED
            .locked
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            contend();
        }
        let _guard = Guard;
        // SAFETY: the lock is held until `_guard` drops.
        f(unsafe { &mut *SHARED.heap.get() })
    }

    #[cold]
    fn contend() {
        loop {
            for _ in 0..32 {
                core::hint::spin_loop();
                if !SHARED.locked.load(Ordering::Relaxed)
                    && SHARED
                        .locked
                        .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
                        .is_ok()
                {
                    return;
                }
            }
            std::thread::yield_now();
        }
    }

    /// # Safety
    ///
    /// As [`core::alloc::GlobalAlloc`]'s method of the same name.
    pub unsafe fn alloc(layout: Layout) -> *mut u8 {
        with(|h| unsafe { h.malloc(layout.size(), layout.align()) })
    }

    /// # Safety
    ///
    /// As [`core::alloc::GlobalAlloc`]'s method of the same name.
    pub unsafe fn alloc_zeroed(layout: Layout) -> *mut u8 {
        with(|h| unsafe { h.calloc(layout.size(), layout.align()) })
    }

    /// # Safety
    ///
    /// As [`core::alloc::GlobalAlloc`]'s method of the same name.
    pub unsafe fn dealloc(ptr: *mut u8, layout: Layout) {
        with(|h| unsafe { h.free(ptr, layout.size(), layout.align()) })
    }

    /// # Safety
    ///
    /// As [`core::alloc::GlobalAlloc`]'s method of the same name.
    pub unsafe fn realloc(ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        with(|h| unsafe { h.realloc(ptr, layout.size(), layout.align(), new_size) })
    }

    /// libc's `sbrk`, in place of wasi-libc's (which grows the memory):
    /// wasi-libc's malloc, for libc's own needs, takes a small region of the
    /// module's part that the host hands out (`env.ae_sbrk`), and returns
    /// null when it is full.
    ///
    /// # Safety
    ///
    /// As libc's `sbrk`; wasi-libc's malloc is its only caller.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn sbrk(increment: isize) -> *mut core::ffi::c_void {
        // `u32::MAX` becomes `(void*)-1`, sbrk's failure value.
        unsafe { ae_sbrk(increment as i32) as usize as *mut core::ffi::c_void }
    }
}
