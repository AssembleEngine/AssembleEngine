//! Runtime for sim modules.
//!
//! A sim module is a `wasm32-wasip1-threads` module that imports a shared
//! `env.memory`. The engine instantiates it once per worker thread, all over
//! the same [`SharedMemory`], so systems can run on several cores at once
//! and work in place on component columns.
//!
//! Rules every instance set follows (established by the M0 spikes):
//! * Instance 0 owns the guest heap: it runs `__wasm_call_ctors`. The other
//!   instances' stacks and TLS blocks come from the host's allocator when the
//!   builder has one ([`InstanceSetBuilder::alloc`]: the sim's page pool),
//!   else from instance 0's `malloc`.
//! * Every other instance gets a private shadow stack (`__stack_pointer`)
//!   and TLS block (`__wasm_init_tls`) before its first call. Without that it
//!   shares instance 0's stack and has no TLS block at all.
//! * The sim creates the memory at a set size, growable to a set maximum
//!   ([`SimModule::new_memory_pages`]), and hands everything past the
//!   module's part out from one page pool: the guest heap's pages (`ae-sdk`'s
//!   allocator), its own ranges and the component columns. Only the pool
//!   grows the memory, from the host. A module without the SDK keeps a
//!   growable memory ([`SimModule::new_memory`]), and the host claims ranges
//!   by growing it ([`claim_pages`]); the guest allocator then grows around
//!   them.

pub mod guest;
pub mod snapshot;

use anyhow::{Context, Result, bail, ensure};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use wasmtime::{
    Config, Engine, ExternType, Instance as WasmInstance, Linker, MemoryType, Module, SharedMemory, Store, TypedFunc,
    Val, WasmParams, WasmResults,
};

/// The source tree games and client modules are built from: the current
/// directory or the nearest one above it that is a checkout or the SDK
/// archive unpacked (it holds `sdk/ae-sdk` and `games`), else the checkout
/// this program was built in. A released program was built on another
/// machine, so there only the first applies.
pub fn source_root() -> PathBuf {
    std::env::current_dir()
        .ok()
        .and_then(|dir| root_above(&dir))
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))
}

fn root_above(dir: &Path) -> Option<PathBuf> {
    dir.ancestors()
        .find(|d| d.join("sdk/ae-sdk/Cargo.toml").is_file() && d.join("games").is_dir())
        .map(Path::to_path_buf)
}

pub const PAGE_BYTES: u64 = 65536;
pub const DEFAULT_STACK_BYTES: u32 = 256 << 10;

/// What a sim module run is measured with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Metering {
    /// Release: no per-instruction cost. Nothing stops a call that never
    /// ends; `ae_sim::watch` reports it and ends the process.
    None,
    /// Dev and bench: wasmtime fuel as a deterministic per-call cost counter
    /// (a counter only: the tank never runs empty).
    Fuel,
}

/// wasmtime settings every sim module runs with. Disabled relaxed SIMD keeps
/// float results identical on every platform. A NaN is a bug: every float
/// operation that makes one traps (`Trap::FloatNaN`, at the same instruction
/// on every platform), so no NaN's platform-dependent bits reach the sim. The
/// trap replaces NaN canonicalization; wasmtime refuses both at once. GC and
/// exceptions (on by default since wasmtime 47) are off: sim guests use
/// neither, and the sim's state lives in the one shared linear memory.
pub fn sim_config(metering: Metering) -> Config {
    let mut config = Config::new();
    config.wasm_threads(true);
    config.shared_memory(true);
    config.memory_may_move(false);
    config.wasm_relaxed_simd(false);
    config.wasm_gc(false);
    config.wasm_exceptions(false);
    config.cranelift_nan_canonicalization(false);
    config.cranelift_nan_trap(true);
    config.consume_fuel(metering == Metering::Fuel);
    config
}

/// The last module compiled in this process: its bytes, its engine and the
/// compiled code.
///
/// Compiling is most of what loading a module costs, and a test binary loads
/// one module for each of its worlds or scenes (a Skirmish scene's 5.8 MB,
/// hundreds of times). Compiled code is immutable and holds no state of an
/// instance, so a load of the same bytes on the same engine shares it. One
/// entry: a process runs one module, and a hot reload's new bytes replace it.
pub struct LastCompiled(Mutex<Option<(Vec<u8>, Engine, Module)>>);

impl LastCompiled {
    #[allow(clippy::new_without_default)]
    pub const fn new() -> Self {
        Self(Mutex::new(None))
    }

    /// `bytes` compiled on `engine`, or the code kept from the last call when
    /// both are the same. Other threads wait, and then share the result.
    pub fn get(&self, engine: &Engine, bytes: &[u8]) -> Result<Module> {
        let mut last = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((kept, on, module)) = &*last
            && Engine::same(on, engine)
            && kept == bytes
        {
            return Ok(module.clone());
        }
        let module = ae_threads::loading(|| Module::new(engine, bytes))?;
        *last = Some((bytes.to_vec(), engine.clone(), module.clone()));
        Ok(module)
    }
}

/// The engine for sim modules of `metering`, one per process and kind.
fn sim_engine(metering: Metering) -> Result<Engine> {
    static ENGINES: [Mutex<Option<Engine>>; 2] = [const { Mutex::new(None) }; 2];
    let mut engine = ENGINES[metering as usize]
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if engine.is_none() {
        *engine = Some(Engine::new(&sim_config(metering))?);
    }
    Ok(engine.clone().expect("made above"))
}

pub struct SimModule {
    pub engine: Engine,
    pub module: Module,
    pub metering: Metering,
}

impl SimModule {
    pub fn new(bytes: &[u8], metering: Metering) -> Result<Self> {
        static LAST: LastCompiled = LastCompiled::new();
        let engine = sim_engine(metering)?;
        let module = LAST.get(&engine, bytes).context("compile sim module")?;
        Ok(Self {
            engine,
            module,
            metering,
        })
    }

    fn memory_type(&self) -> Result<MemoryType> {
        let ty = self
            .module
            .imports()
            .find_map(|import| match import.ty() {
                ExternType::Memory(ty) if import.module() == "env" && import.name() == "memory" => Some(ty),
                _ => None,
            })
            .context("sim module does not import env.memory")?;
        ensure!(
            ty.is_shared(),
            "sim module's env.memory is not shared (build for wasm32-wasip1-threads)"
        );
        Ok(ty)
    }

    /// The module's memory: its initial size and its maximum, in pages.
    pub fn memory_limits(&self) -> Result<(u64, u64)> {
        let ty = self.memory_type()?;
        Ok((ty.minimum(), ty.maximum().unwrap_or(ty.minimum())))
    }

    /// Whether the module imports function `module.name`.
    pub fn imports_func(&self, module: &str, name: &str) -> bool {
        self.module
            .imports()
            .any(|i| i.module() == module && i.name() == name && matches!(i.ty(), ExternType::Func(_)))
    }

    /// A new shared memory of the type the module imports as `env.memory`,
    /// which grows on demand.
    pub fn new_memory(&self) -> Result<SharedMemory> {
        Ok(SharedMemory::new(&self.engine, self.memory_type()?)?)
    }

    /// A new shared memory of `pages` pages that may grow to `max_pages`.
    /// The module's limits must allow both (sim guests link with
    /// `--max-memory=4294967296`).
    pub fn new_memory_pages(&self, pages: u64, max_pages: u64) -> Result<SharedMemory> {
        let (initial, maximum) = self.memory_limits()?;
        ensure!(
            initial <= pages && pages <= max_pages && max_pages <= maximum,
            "the sim needs a memory of {pages} pages growing to {max_pages}, but the module allows \
             {initial} to {maximum}; sim guests link with --max-memory=4294967296 (see games/sandbox/build.rs)"
        );
        let (pages, max_pages) = (
            u32::try_from(pages).context("memory size")?,
            u32::try_from(max_pages).context("memory size")?,
        );
        Ok(SharedMemory::new(&self.engine, MemoryType::shared(pages, max_pages)?)?)
    }
}

/// Host view of a shared memory: guest offsets <-> host pointers.
#[derive(Clone, Copy, Debug)]
pub struct GuestMemory {
    base: *mut u8,
}

// The base of a shared memory never moves (`memory_may_move(false)`), and
// shared memory is meant to be accessed from many threads.
unsafe impl Send for GuestMemory {}
unsafe impl Sync for GuestMemory {}

impl GuestMemory {
    pub fn of(memory: &SharedMemory) -> Self {
        Self {
            base: memory.data().as_ptr() as *mut u8,
        }
    }

    pub fn base(&self) -> *mut u8 {
        self.base
    }

    /// Host pointer for a guest offset. The caller must have checked bounds.
    pub fn ptr(&self, offset: u32) -> *mut u8 {
        unsafe { self.base.add(offset as usize) }
    }

    /// Guest offset of a host pointer into this memory.
    pub fn offset(&self, ptr: *const u8) -> u32 {
        let delta = ptr as usize - self.base as usize;
        debug_assert!(delta <= u32::MAX as usize);
        delta as u32
    }
}

/// Claim `pages` fresh pages for the host. Returns the guest offset of the
/// first byte. No guest allocator will ever hand out memory in this range.
pub fn claim_pages(memory: &SharedMemory, pages: u64) -> Result<u32> {
    let first = memory
        .grow(pages)
        .map_err(anyhow::Error::from)
        .with_context(|| format!("grow shared memory by {pages} pages"))?;
    let offset = first * PAGE_BYTES;
    ensure!(
        offset + pages * PAGE_BYTES <= u32::MAX as u64 + 1,
        "claim exceeds the 32-bit address space"
    );
    Ok(offset as u32)
}

pub struct Instance<T: 'static> {
    pub store: Store<T>,
    pub instance: WasmInstance,
}

impl<T: 'static> Instance<T> {
    pub fn func<P: WasmParams, R: WasmResults>(&mut self, name: &str) -> Result<TypedFunc<P, R>> {
        self.instance
            .get_typed_func(&mut self.store, name)
            .map_err(anyhow::Error::from)
            .with_context(|| format!("sim module export `{name}`"))
    }

    pub fn global_i32(&mut self, name: &str) -> Result<i32> {
        let global = self
            .instance
            .get_global(&mut self.store, name)
            .with_context(|| format!("sim module does not export `{name}`"))?;
        global
            .get(&mut self.store)
            .i32()
            .with_context(|| format!("`{name}` is not an i32"))
    }

    /// Assign a non-owner instance a fresh stack and TLS block. May also
    /// be used to relocate a newly constructed worker before its first call.
    pub fn init_worker(&mut self, stack_bytes: u32, mut take: impl FnMut(u32) -> Result<u32>) -> Result<()> {
        let stack = take(stack_bytes)?;
        self.set_global_i32("__stack_pointer", ((stack + stack_bytes) & !15) as i32)?;
        let size = self.global_i32("__tls_size")? as u32;
        let align = (self.global_i32("__tls_align")? as u32).max(1);
        if size > 0 {
            let raw = take(size + align)?;
            self.func::<u32, ()>("__wasm_init_tls")?
                .call(&mut self.store, raw.next_multiple_of(align))?;
        }
        Ok(())
    }

    pub fn set_global_i32(&mut self, name: &str, value: i32) -> Result<()> {
        let global = self
            .instance
            .get_global(&mut self.store, name)
            .with_context(|| format!("sim module does not export `{name}`"))?;
        global.set(&mut self.store, Val::I32(value))?;
        Ok(())
    }
}

/// N instances of one sim module over one shared memory.
pub struct InstanceSet<T: 'static> {
    pub memory: SharedMemory,
    pub instances: Vec<Instance<T>>,
    malloc: TypedFunc<u32, u32>,
}

/// How to build an [`InstanceSet`].
pub struct InstanceSetBuilder<'a, T: 'static> {
    pub module: &'a SimModule,
    pub count: usize,
    pub stack_bytes: u32,
    /// Defines the module's host imports (except `env.memory`).
    pub link: &'a dyn Fn(&mut Linker<T>) -> Result<()>,
    /// Allocates `bytes` of guest memory, 16-byte aligned, for the other
    /// instances' stacks and TLS blocks; `None` takes them from instance 0's
    /// `malloc`.
    pub alloc: Option<&'a dyn Fn(u32) -> Result<u32>>,
    /// Per-instance store data.
    pub data: &'a dyn Fn(usize) -> T,
}

impl<T: 'static> InstanceSetBuilder<'_, T> {
    /// Instantiate. `after_heap_owner` runs once instance 0 has run its
    /// constructors and before any other allocation: the place to claim
    /// host ranges.
    pub fn build(
        self,
        memory: SharedMemory,
        after_heap_owner: impl FnOnce(&SharedMemory, &mut Instance<T>) -> Result<()>,
    ) -> Result<InstanceSet<T>> {
        ensure!(self.count >= 1, "an instance set needs at least one instance");
        let mut owner = self.instantiate(&memory, 0)?;
        owner.func::<(), ()>("__wasm_call_ctors")?.call(&mut owner.store, ())?;
        let malloc: TypedFunc<u32, u32> = owner.func("malloc")?;
        after_heap_owner(&memory, &mut owner)?;

        let mut instances = vec![owner];
        for index in 1..self.count {
            let mut instance = self.instantiate(&memory, index)?;
            let take = |instances: &mut Vec<Instance<T>>, bytes: u32| match self.alloc {
                Some(alloc) => alloc(bytes),
                None => guest_malloc(&malloc, &mut instances[0], bytes),
            };
            instance.init_worker(self.stack_bytes, |bytes| take(&mut instances, bytes))?;
            instances.push(instance);
        }
        Ok(InstanceSet {
            memory,
            instances,
            malloc,
        })
    }

    fn instantiate(&self, memory: &SharedMemory, index: usize) -> Result<Instance<T>> {
        let engine = &self.module.engine;
        let mut store = Store::new(engine, (self.data)(index));
        if self.module.metering == Metering::Fuel {
            store.set_fuel(u64::MAX)?;
        }
        let mut linker = Linker::new(engine);
        linker.define(&store, "env", "memory", memory.clone())?;
        (self.link)(&mut linker)?;
        // Sim modules get no WASI: clocks, randomness and files would break
        // determinism. Anything still imported traps if called.
        linker.define_unknown_imports_as_traps(&self.module.module)?;
        let instance = linker
            .instantiate(&mut store, &self.module.module)
            .map_err(anyhow::Error::from)
            .context("instantiate sim module")?;
        Ok(Instance { store, instance })
    }
}

fn guest_malloc<T: 'static>(malloc: &TypedFunc<u32, u32>, owner: &mut Instance<T>, bytes: u32) -> Result<u32> {
    let offset = malloc.call(&mut owner.store, bytes)?;
    if offset == 0 {
        bail!("guest malloc({bytes}) failed");
    }
    Ok(offset)
}

impl<T: 'static> InstanceSet<T> {
    pub fn guest_memory(&self) -> GuestMemory {
        GuestMemory::of(&self.memory)
    }

    /// Allocate from the guest heap (through instance 0).
    pub fn malloc(&mut self, bytes: u32) -> Result<u32> {
        guest_malloc(&self.malloc, &mut self.instances[0], bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_source_root_is_the_nearest_tree_above() {
        let base = std::env::temp_dir().join(format!("ae-source-root-{}", std::process::id()));
        let deep = base.join("games/skirmish/src");
        std::fs::create_dir_all(&deep).unwrap();
        assert_ne!(root_above(&deep).as_deref(), Some(&*base), "no SDK there yet");
        std::fs::create_dir_all(base.join("sdk/ae-sdk")).unwrap();
        std::fs::write(base.join("sdk/ae-sdk/Cargo.toml"), "").unwrap();
        assert_eq!(root_above(&deep).as_deref(), Some(&*base));
        assert_eq!(root_above(&base).as_deref(), Some(&*base));
        std::fs::remove_dir_all(base).unwrap();
    }
}
