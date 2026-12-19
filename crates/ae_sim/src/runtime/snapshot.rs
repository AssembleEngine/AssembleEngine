//! Same-build simulation saves. The schema and the guest ABI must match.
//! The checksum detects damage, it does not authenticate a producer.
//! Only accept snapshots from a trusted source with matching host content.
use super::*;
use serde::{Deserialize, Serialize};
use xxhash_rust::xxh3::xxh3_128;

const MAGIC: &[u8; 8] = b"AESNAP\0\x03";
const PREFIX: usize = 24;
pub const MAX_BYTES: usize = 512 << 20;

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct Header {
    pub module_hash: u128,
    pub schema_hash: u128,
    pub tick: u64,
    pub params: [u64; 2],
    pub cfg: RuntimeConfig,
    pub digest: u128,
    events_at: u32,
    scripts: Option<(u32, u32, u32)>,
    accessible: usize,
}

#[derive(Serialize, Deserialize)]
struct WorkerImage {
    stack: u32,
    tls: u32,
    desc: u32,
    ids: u32,
    table: u32,
}

#[derive(Serialize, Deserialize)]
struct Metadata {
    workers: Vec<WorkerImage>,
    heap: guest::HeapImage,
    store: backend::StoreImage,
    events: EventStore,
    /// The host systems' names in schedule order. Their states follow the
    /// metadata ([`split`]).
    hosts: Vec<String>,
}

/// A body's metadata, host states and memory.
type Parts<'a> = (Metadata, Vec<&'a [u8]>, &'a [u8]);

/// An image's body: the metadata, each host system's state as a length
/// (u64, little endian) and that many bytes, then the memory. The states
/// are not inside the metadata's encoding: that writes a byte string one
/// byte at a time, and nav's alone is tens of MB.
fn split(body: &[u8]) -> Result<Parts<'_>> {
    let (m, mut rest) = postcard::take_from_bytes::<Metadata>(body)?;
    let mut hosts = Vec::new();
    for _ in &m.hosts {
        let (len, tail) = rest.split_first_chunk::<8>().context("truncated host state")?;
        let len = usize::try_from(u64::from_le_bytes(*len)).ok();
        let len = len.filter(|&n| n <= tail.len()).context("truncated host state")?;
        hosts.push(&tail[..len]);
        rest = &tail[len..];
    }
    Ok((m, hosts, rest))
}

fn payload(bytes: &[u8]) -> Result<&[u8]> {
    ensure!(
        (PREFIX..=MAX_BYTES).contains(&bytes.len()) && &bytes[..8] == MAGIC,
        "invalid snapshot version or length"
    );
    let data = &bytes[PREFIX..];
    ensure!(xxh3_128(data).to_le_bytes() == bytes[8..PREFIX], "damaged snapshot");
    Ok(data)
}

/// A frozen tick. No pointers into the live runtime cross the thread boundary.
/// It holds what only the sim thread could take: the memory's copy, the
/// layout and the first step of each host system's save. The rest of the
/// work ([`Self::encode`]) can run on any thread.
pub struct Capture {
    header: Header,
    meta: Metadata,
    hosts: Vec<crate::host::Frozen>,
    memory: Vec<u8>,
    /// What taking it cost on the caller's thread.
    pub cost: Cost,
}

type Time = std::time::Duration;

fn ms(d: &Time) -> f64 {
    d.as_secs_f64() * 1e3
}

/// Where a capture's time went on the thread that took it (the sim's).
#[derive(Clone, Debug, Default)]
pub struct Cost {
    /// The first step of each host system's save ([`HostSystem::freeze`]).
    pub hosts: Vec<(String, Time)>,
    /// The ECS store's layout, the heap's and a copy of the events.
    pub layout: Time,
    /// The proof that each occupied byte has one owner.
    pub check: Time,
    /// The copy of the occupied memory, and its bytes.
    pub memory: Time,
    pub memory_bytes: usize,
}

impl std::fmt::Display for Cost {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "memory {:.1} ms for {:.1} MB, layout {:.1} ms, range check {:.1} ms, hosts",
            ms(&self.memory),
            self.memory_bytes as f64 / 1e6,
            ms(&self.layout),
            ms(&self.check)
        )?;
        for (name, time) in self.hosts.iter().filter(|h| h.1.as_micros() >= 50) {
            write!(f, " {name} {:.1} ms", ms(time))?;
        }
        Ok(())
    }
}

/// What turning a capture into an image cost, on the thread that did it,
/// and the bytes of each part before compression.
#[derive(Clone, Debug, Default)]
pub struct Work {
    /// The second step of each host system's save: its name, the time and
    /// its bytes.
    pub hosts: Vec<(String, Time, usize)>,
    /// The metadata's encoding, and its bytes.
    pub meta: Time,
    pub meta_bytes: usize,
    pub compression: Time,
}

impl std::fmt::Display for Work {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "compression {:.1} ms, metadata {:.1} ms for {:.1} MB, hosts",
            ms(&self.compression),
            ms(&self.meta),
            self.meta_bytes as f64 / 1e6
        )?;
        for (name, time, bytes) in self.hosts.iter().filter(|h| h.2 >= 50_000) {
            write!(f, " {name} {:.1} ms for {:.1} MB", ms(time), *bytes as f64 / 1e6)?;
        }
        Ok(())
    }
}

/// A capture with its host systems' states encoded: an image before
/// compression. `front` is the metadata and the states ([`split`]).
struct Body {
    header: Header,
    front: Vec<u8>,
    memory: Vec<u8>,
}

impl Body {
    fn encode(&self) -> Result<Vec<u8>> {
        use std::io::Write;
        let mut out = MAGIC.to_vec();
        out.resize(PREFIX, 0);
        out.extend(postcard::to_allocvec(&self.header)?);
        ensure!(
            out.len() + self.front.len() + self.memory.len() <= MAX_BYTES,
            "snapshot exceeds size limit"
        );
        let mut encoder = zstd::stream::Encoder::new(out, 1)?;
        encoder.write_all(&self.front)?;
        encoder.write_all(&self.memory)?;
        let mut out = encoder.finish()?;
        ensure!(out.len() <= MAX_BYTES, "compressed image exceeds size limit");
        let checksum = xxh3_128(&out[PREFIX..]);
        out[8..PREFIX].copy_from_slice(&checksum.to_le_bytes());
        Ok(out)
    }

    /// A replay delta stores the full front and the XOR of occupied memory
    /// against one independent keyframe. Keep the full frame if smaller.
    fn relative(mut self, base: &Anchor) -> Result<Vec<u8>> {
        use std::io::{Read, Write};
        let full = self.encode()?;
        let mut check = xxhash_rust::xxh3::Xxh3::new();
        check.update(&self.front);
        check.update(&self.memory);
        let (base_memory_at, bytes) = base.image.get().context("base frame still being encoded")?;
        let (_, compressed) = postcard::take_from_bytes::<Header>(payload(bytes)?)?;
        let mut source = zstd::stream::Decoder::with_buffer(compressed)?;
        std::io::copy(&mut source.by_ref().take(*base_memory_at as u64), &mut std::io::sink())?;
        let mut scratch = [0; 64 << 10];
        let mut memory = &mut self.memory[..];
        while !memory.is_empty() {
            let n = source.read(&mut scratch)?;
            if n == 0 {
                break;
            }
            xor_memory(memory, &scratch[..n]);
            let consumed = n.min(memory.len());
            memory = &mut memory[consumed..];
        }
        let mut delta = DIFF.to_vec();
        delta.resize(PREFIX, 0);
        delta.extend(postcard::to_allocvec(&(
            &self.header,
            base.tick,
            self.front.len(),
            check.digest128(),
        ))?);
        let mut encoder = zstd::stream::Encoder::new(delta, 1)?;
        encoder.write_all(&self.front)?;
        encoder.write_all(&self.memory)?;
        let mut delta = encoder.finish()?;
        if delta.len() >= full.len() {
            return Ok(full);
        }
        let checksum = xxh3_128(&delta[PREFIX..]);
        delta[8..PREFIX].copy_from_slice(&checksum.to_le_bytes());
        Ok(delta)
    }
}

impl Capture {
    /// The second step of every host system's save, and the metadata.
    fn body(self) -> Result<(Body, Work)> {
        let mut work = Work::default();
        let t0 = std::time::Instant::now();
        let mut front = postcard::to_allocvec(&self.meta)?;
        (work.meta, work.meta_bytes) = (t0.elapsed(), front.len());
        for (name, host) in self.meta.hosts.iter().zip(self.hosts) {
            let t0 = std::time::Instant::now();
            let state = host().with_context(|| format!("save {name}"))?;
            front.extend_from_slice(&(state.len() as u64).to_le_bytes());
            front.extend_from_slice(&state);
            work.hosts.push((name.clone(), t0.elapsed(), state.len()));
        }
        let body = Body {
            header: self.header,
            front,
            memory: self.memory,
        };
        Ok((body, work))
    }

    fn encode_timed(self) -> Result<(Vec<u8>, Work)> {
        let (body, mut work) = self.body()?;
        let t0 = std::time::Instant::now();
        let bytes = body.encode()?;
        work.compression = t0.elapsed();
        Ok((bytes, work))
    }

    pub fn encode(self) -> Result<Vec<u8>> {
        Ok(self.encode_timed()?.0)
    }

    pub fn background(self) -> Result<Pending> {
        Ok(Pending(
            std::thread::Builder::new()
                .name("snapshot".into())
                .spawn(move || self.encode_timed())?,
        ))
    }
}

const DIFF: &[u8; 8] = b"AEDIFF\0\x02";

fn xor_memory(bytes: &mut [u8], base: &[u8]) {
    for (x, y) in bytes.iter_mut().zip(base) {
        *x ^= *y;
    }
}

struct Anchor {
    tick: u64,
    /// Where the memory starts in the image's body, and the image: known
    /// once its thread has encoded the host systems' states.
    image: std::sync::OnceLock<(usize, Vec<u8>)>,
}

/// At most seven deltas reference one full frame. Seeking never walks a chain.
#[derive(Default)]
pub struct Keyframes {
    base: Option<Arc<Anchor>>,
    remaining: u8,
}
impl Keyframes {
    pub fn encode(&mut self, capture: Capture) -> Result<Pending> {
        let builder = std::thread::Builder::new().name("keyframe".into());
        if self.remaining > 0
            && let Some(base) = self.base.clone()
        {
            self.remaining -= 1;
            return Ok(Pending(builder.spawn(move || {
                let (body, work) = capture.body()?;
                Ok((body.relative(&base)?, work))
            })?));
        }
        let base = Arc::new(Anchor {
            tick: capture.header.tick,
            image: Default::default(),
        });
        let job = builder.spawn({
            let base = Arc::clone(&base);
            move || {
                let (body, work) = capture.body()?;
                let bytes = body.encode()?;
                base.image.get_or_init(|| (body.front.len(), bytes.clone()));
                Ok((bytes, work))
            }
        })?;
        self.base = Some(base);
        self.remaining = 7;
        Ok(Pending(job))
    }
}

type DeltaHeader = (Header, u64, usize, u128);
fn diff_parts(bytes: &[u8]) -> Result<(DeltaHeader, &[u8])> {
    ensure!(
        (PREFIX..=MAX_BYTES).contains(&bytes.len()) && bytes.starts_with(DIFF),
        "invalid delta"
    );
    ensure!(
        xxh3_128(&bytes[PREFIX..]).to_le_bytes() == bytes[8..PREFIX],
        "damaged delta"
    );
    Ok(postcard::take_from_bytes(&bytes[PREFIX..])?)
}

/// A hint for indexing a replay file without reading entire frames.
/// Always check frame_header on the complete record before use.
pub fn frame_hint(prefix: &[u8]) -> Option<Header> {
    if !prefix.starts_with(MAGIC) && !prefix.starts_with(DIFF) {
        return None;
    }
    Some(postcard::take_from_bytes(prefix.get(PREFIX..)?).ok()?.0)
}

/// Read the frame and its optional base tick without decompressing either.
pub fn frame_header(bytes: &[u8]) -> Result<(Header, Option<u64>)> {
    if !bytes.starts_with(DIFF) {
        return Ok((Header::read(bytes)?, None));
    }
    let ((h, t, _, _), _) = diff_parts(bytes)?;
    ensure!(t < h.tick, "invalid base tick");
    Ok((h, Some(t)))
}

/// Reconstruct a standalone image from a replay delta and its full base.
pub fn expand_frame(delta: &[u8], base: &[u8]) -> Result<Vec<u8>> {
    let ((h, t, at, check), rest) = diff_parts(delta)?;
    let (anchor, compressed) = postcard::take_from_bytes::<Header>(payload(base)?)?;
    ensure!(
        anchor.tick == t && t < h.tick && anchor.module_hash == h.module_hash && anchor.schema_hash == h.schema_hash,
        "wrong base frame"
    );
    let body = decode_body(compressed)?;
    let (_, _, memory) = split(&body)?;
    let mut front = decode_body(rest)?;
    xor_memory(front.get_mut(at..).context("bad delta offset")?, memory);
    ensure!(xxh3_128(&front) == check, "delta reconstruction failed");
    let memory = front.split_off(at);
    Body {
        header: h,
        front,
        memory,
    }
    .encode()
}

pub struct Pending(std::thread::JoinHandle<Result<(Vec<u8>, Work)>>);
impl Pending {
    pub fn ready(&self) -> bool {
        self.0.is_finished()
    }
    pub fn finish(self) -> Result<Vec<u8>> {
        Ok(self.finish_timed()?.0)
    }
    /// The image, and what encoding it cost on its thread.
    pub fn finish_timed(self) -> Result<(Vec<u8>, Work)> {
        self.0
            .join()
            .map_err(|_| anyhow::anyhow!("snapshot encoder panicked"))?
    }
}

fn decode_body(rest: &[u8]) -> Result<Vec<u8>> {
    use std::io::Read;
    let mut decoder = zstd::stream::Decoder::with_buffer(rest)?;
    decoder.window_log_max(27)?;
    let mut body = Vec::new();
    decoder.take(MAX_BYTES as u64 + 1).read_to_end(&mut body)?;
    ensure!(body.len() <= MAX_BYTES, "expanded image exceeds size limit");
    Ok(body)
}

/// Bound file input before allocating space for its contents.
pub fn read_file(path: impl AsRef<std::path::Path>) -> Result<Vec<u8>> {
    use std::io::Read;
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(MAX_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    ensure!(bytes.len() <= MAX_BYTES, "snapshot exceeds size limit");
    Ok(bytes)
}

/// Publish a complete save, keeping the previous file on write failure.
pub fn write_file(path: impl AsRef<std::path::Path>, bytes: &[u8]) -> Result<()> {
    use std::io::Write;
    let path = path.as_ref();
    let mut name = path.as_os_str().to_owned();
    name.push(format!(".{}.tmp", std::process::id()));
    let mut file = std::fs::File::create_new(&name)?;
    let result = (|| -> Result<()> {
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&name, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&name);
    }
    result
}

impl Header {
    pub fn read(bytes: &[u8]) -> Result<Self> {
        Ok(postcard::take_from_bytes(payload(bytes)?)?.0)
    }
}

fn pages(bytes: usize) -> usize {
    bytes.next_multiple_of(POOL_PAGE_BYTES)
}

impl Runtime {
    fn check_world(&self, w: &World) -> Result<()> {
        ensure!(
            Arc::ptr_eq(&w.identity, &self.identity) && Arc::strong_count(&self.identity) == 2,
            "snapshot needs this runtime's only live world"
        );
        ensure!(
            self.cfg.metering == Metering::None,
            "fuel-metered runtimes do not support snapshots"
        );
        if let Err(reason) = self
            .snapshot_check
            .get_or_init(|| ae_wasm::snapshot::check(&self.module_bytes).map_err(|e| e.to_string()))
        {
            anyhow::bail!("unsupported snapshot guest: {reason}");
        }
        ensure!(
            self.owner_globals.is_some(),
            "snapshot requires __tls_base and __stack_pointer"
        );
        ensure!(
            self.cfg.stack_bytes.is_multiple_of(16) && self.cfg.max_workers <= 64,
            "unsupported worker layout"
        );
        Ok(())
    }

    fn script_layout(&self) -> Option<(u32, u32, u32)> {
        self.scripts.as_ref().map(|s| (s.offset, s.slot_bytes, s.slots))
    }

    // Prove that each occupied byte of the pool belongs to exactly one
    // owner, including buddy fragments, before handing pointers to the ECS.
    fn ranges_for(&self, w: &World, h: &Header, m: &Metadata) -> Result<Vec<(usize, usize)>> {
        let base = (self.cfg.module_pages * PAGE_BYTES) as usize;
        ensure!(
            h.accessible >= base
                && h.accessible <= self.cfg.max_memory_pages as usize * PAGE_BYTES as usize
                && h.accessible.is_multiple_of(PAGE_BYTES as usize),
            "bad memory size"
        );
        ensure!(
            m.workers.len() == h.cfg.max_workers && !m.workers.is_empty() && m.workers.len() <= self.cfg.max_workers,
            "worker capacity too small"
        );
        let mut ext = self.pages.validate_image(&self.heap, &m.heap)?;
        let fixed_end = self
            .scripts
            .as_ref()
            .map_or(self.events_at as usize + self.events_len, |a| {
                a.offset as usize + a.len()
            });
        if fixed_end > base {
            ext.push((0, pages(fixed_end - base)));
        }
        let mut take = |at: u32, n: usize| -> Result<()> {
            ext.push((
                (at as usize).checked_sub(base).context("worker outside pool")?,
                pages(n),
            ));
            Ok(())
        };
        self.crew.visit_workers(|i, slot| {
            let Some(worker) = m.workers.get(i) else { return Ok(()) };
            if i == 0 {
                ensure!(
                    Some((worker.stack, worker.tls)) == self.owner_globals,
                    "wrong owner globals"
                );
            } else {
                take(
                    worker
                        .stack
                        .checked_sub(self.cfg.stack_bytes)
                        .context("bad stack pointer")?,
                    self.cfg.stack_bytes as usize,
                )?;
                let size = slot.instance.global_i32("__tls_size")? as u32;
                let align = slot.instance.global_i32("__tls_align")?.max(1) as u32;
                ensure!(
                    align.is_power_of_two() && align <= POOL_PAGE_BYTES as u32,
                    "unsupported TLS alignment"
                );
                if size > 0 {
                    take(worker.tls, size as usize + align as usize)?;
                }
            }
            take(worker.desc, RUN_DESC_BYTES)?;
            take(worker.ids, slot.ids_cap as usize * 8)?;
            take(worker.table, ae_abi::stream::TABLE_BYTES)?;
            Ok(())
        })?;
        let mut ranges = w
            .world
            .validate_store_image(&self.pool, &m.store, &ext, h.accessible - base)?;
        for (at, _) in &mut ranges {
            *at += base;
        }
        ranges.insert(0, (0, base));
        Ok(ranges)
    }

    /// A tick-boundary image. Copies the module region and occupied runs
    /// only. The recipient derives the runs again from the ownership records.
    pub fn snapshot(&self, w: &World) -> Result<Vec<u8>> {
        self.capture(w)?.encode()
    }

    /// Freeze on the simulation thread. Encoding and I/O can run elsewhere.
    pub fn capture(&self, w: &World) -> Result<Capture> {
        self.check_world(w)?;
        self.capture_at(w, self.digest(w)?.total)
    }
    /// Reuse the digest computed for this exact tick before any more changes.
    pub fn capture_at(&self, w: &World, digest: u128) -> Result<Capture> {
        self.check_world(w)?;
        ensure!(self.at_boundary, "cannot snapshot a failed tick");
        let h = Header {
            module_hash: self.module_hash,
            schema_hash: self.schema_hash,
            tick: w.tick,
            params: [w.param, w.param2],
            cfg: self.cfg,
            digest,
            events_at: self.events_at,
            scripts: self.script_layout(),
            accessible: self.shared.data_size(),
        };
        let mut workers = Vec::new();
        self.crew.visit_workers(|_, slot| {
            workers.push(WorkerImage {
                stack: slot.instance.global_i32("__stack_pointer")? as u32,
                tls: slot.instance.global_i32("__tls_base")? as u32,
                desc: slot.desc,
                ids: slot.ids_buf,
                table: slot.table_buf,
            });
            Ok(())
        })?;
        // What the game waits for. Only what needs the world as it stands
        // is done here: every encoding is left to `Capture::encode`.
        let mut cost = Cost::default();
        let (mut names, mut hosts) = (Vec::new(), Vec::new());
        for (s, system) in self.hosts.iter().zip(&w.hosts) {
            let t0 = std::time::Instant::now();
            hosts.push(system.freeze().with_context(|| format!("save {}", s.decl.name))?);
            cost.hosts.push((s.decl.name.clone(), t0.elapsed()));
            names.push(s.decl.name.clone());
        }
        let t0 = std::time::Instant::now();
        let meta = Metadata {
            workers,
            heap: self.pages.image(&self.heap),
            store: w.world.store_image(&self.pool)?,
            events: w.events.clone(),
            hosts: names,
        };
        cost.layout = t0.elapsed();
        let t0 = std::time::Instant::now();
        let ranges = self.ranges_for(w, &h, &meta)?;
        cost.check = t0.elapsed();
        let len = ranges.iter().map(|r| r.1).sum::<usize>();
        // The whole image's size is known, and checked, once the host
        // systems' states are encoded (`Body::encode`).
        ensure!(len <= MAX_BYTES, "snapshot exceeds size limit");
        let t0 = std::time::Instant::now();
        let mut memory = Vec::new();
        memory.try_reserve_exact(len)?;
        for (at, len) in ranges {
            // SAFETY: validated against the current memory extent above.
            // No worker can enter the guest while this runtime is borrowed.
            memory.extend_from_slice(unsafe { std::slice::from_raw_parts(self.memory.ptr(at as u32), len) });
        }
        (cost.memory, cost.memory_bytes) = (t0.elapsed(), len);
        Ok(Capture {
            header: h,
            meta,
            hosts,
            memory,
            cost,
        })
    }

    /// Restore in the existing memory and Wasmtime stores. The recipient
    /// needs at least the saved instance capacity, but can tick on fewer.
    /// Host systems are staged together to preserve their shared objects.
    /// Only load trusted images. If a late error (such as a checkpoint mismatch)
    /// occurs after applying the image, restore a known good image or discard
    /// the runtime. Use join_snapshot for an atomic join from tick zero.
    pub fn restore(&mut self, w: &mut World, bytes: &[u8]) -> Result<()> {
        self.check_world(w)?;
        let (h, rest) = postcard::take_from_bytes::<Header>(payload(bytes)?)?;
        ensure!(
            h.module_hash == self.module_hash && h.schema_hash == self.schema_hash,
            "snapshot module or schema mismatch"
        );
        ensure!(
            h.events_at == self.events_at && h.scripts == self.script_layout(),
            "snapshot arena mismatch"
        );
        ensure!(
            h.params == [w.param, w.param2]
                && RuntimeConfig {
                    max_workers: self.cfg.max_workers,
                    ..h.cfg
                } == self.cfg,
            "snapshot configuration mismatch"
        );
        let body = decode_body(rest)?;
        let (m, states, raw) = split(&body)?;
        let ranges = self.ranges_for(w, &h, &m)?;
        ensure!(
            ranges.iter().map(|r| r.1).sum::<usize>() == raw.len(),
            "snapshot memory length mismatch"
        );
        let mut next = self.empty_world(h.params, self.cfg.max_workers, false)?;
        ensure!(h.tick < u64::MAX, "invalid tick");
        if h.tick >= 2 {
            for (i, s) in self.systems.iter().enumerate() {
                if s.decl.cadence == Cadence::Once {
                    next.events.retire(i);
                }
            }
        }
        m.events.validate(&next.events)?;
        ensure!(next.hosts.len() == m.hosts.len(), "host count mismatch");
        for (((slot, host), name), state) in self.hosts.iter().zip(&mut next.hosts).zip(&m.hosts).zip(states) {
            ensure!(slot.decl.name == *name, "host mismatch");
            host.load(state, &mut next.shared)
                .with_context(|| format!("load {name}"))?;
        }
        next.tick = h.tick;
        next.events = m.events;

        // Preflight expansion against the donor free list before releasing
        // the old world. Reproduce the pool's first-fit allocation order.
        let mut need = Vec::new();
        self.crew.visit_workers(|i, slot| {
            if i >= m.workers.len() {
                let size = slot.instance.global_i32("__tls_size")? as u32;
                let align = slot.instance.global_i32("__tls_align")?.max(1) as u32;
                need.push(self.cfg.stack_bytes as usize);
                if size > 0 {
                    need.push((size + align) as usize);
                }
                need.extend([RUN_DESC_BYTES, slot.ids_cap as usize * 8, ae_abi::stream::TABLE_BYTES]);
            }
            Ok(())
        })?;
        let base = (self.cfg.module_pages * PAGE_BYTES) as usize;
        let end = base + m.store.preflight(&self.pool, &need)?;
        let target = h.accessible.max(end.next_multiple_of(PAGE_BYTES as usize));
        let have = self.shared.data_size();
        if target > have {
            self.shared.grow((target - have) as u64 / PAGE_BYTES)?;
        }
        // The old world must return its pages to the OLD allocator first.
        self.at_boundary = false;
        *w = next;
        let mut data = raw;
        for (at, len) in ranges {
            guest::write_guest(&self.shared, at as u32, &data[..len])?;
            data = &data[len..];
        }
        // SAFETY: all offsets, alignments, lengths, entity locations and
        // ownership were checked above. Only this empty world uses the pool.
        unsafe {
            self.pages.restore_image(&self.heap, &m.heap);
            w.world.restore_store_image(&self.pool, &m.store);
        }
        let take = |bytes: u32| {
            let at = self.pool.alloc(bytes as usize).context("no room for extra worker")?;
            Ok((base + at) as u32)
        };
        self.crew.visit_workers(|i, slot| {
            if let Some(saved) = m.workers.get(i) {
                slot.desc = saved.desc;
                slot.ids_buf = saved.ids;
                slot.table_buf = saved.table;
                slot.instance.set_global_i32("__stack_pointer", saved.stack as i32)?;
                slot.instance.set_global_i32("__tls_base", saved.tls as i32)?;
            } else {
                slot.instance.init_worker(self.cfg.stack_bytes, take)?;
                slot.desc = take(RUN_DESC_BYTES as u32)?;
                slot.ids_buf = take(slot.ids_cap * 8)?;
                slot.table_buf = take(ae_abi::stream::TABLE_BYTES as u32)?;
            }
            Ok(())
        })?;
        ensure!(
            self.digest(w)?.total == h.digest,
            "restored state differs from checkpoint"
        );
        self.at_boundary = true;
        self.channels.clear();
        for host in &w.hosts {
            host.restored();
        }
        Ok(())
    }
}

/// Local state retained while viewing a speculative join. The world must
/// drop before its backing runtime. Keep the pair together across threads.
pub struct LocalReplay {
    world: World,
    runtime: Runtime,
}

impl LocalReplay {
    pub fn advance(&mut self, bundle: &crate::input::TickBundle) -> Result<u64> {
        ensure!(
            self.world.tick == bundle.tick,
            "missing command history at tick {}",
            self.world.tick
        );
        // A pool admits only one tick leader and is shared by worker
        // count. Using the foreground width here lets a tight replay loop
        // repeatedly reacquire that lock and starve the network client.
        // Use half the local width during replay. One worker runs inline.
        let workers = self.runtime.max_workers().div_ceil(2);
        self.runtime.tick_with(&mut self.world, workers, bundle)?;
        Ok(self.world.tick)
    }

    pub fn digest(&self) -> Result<Digest> {
        self.runtime.digest(&self.world)
    }
}

impl Runtime {
    /// Join atomically. A rejected remote image must leave a pristine world
    /// for catch-up from the command log, including after a digest failure.
    pub fn join_snapshot(&mut self, w: &mut World, bytes: &[u8]) -> Result<()> {
        ensure!(w.tick == 0, "join requires a fresh world");
        self.stage_join(w, bytes).map(drop)
    }

    /// Retain the original local state for independent command replay.
    pub fn stage_join(&mut self, w: &mut World, bytes: &[u8]) -> Result<LocalReplay> {
        self.check_world(w)?;
        let header = Header::read(bytes)?;
        ensure!(header.tick >= w.tick, "snapshot older than local replay");
        ensure!((1..=64).contains(&header.cfg.max_workers), "bad donor capacity");
        let cfg = RuntimeConfig {
            max_workers: self.cfg.max_workers.max(header.cfg.max_workers),
            ..self.cfg
        };
        let mut rt = Runtime::with_hosts(&self.module_bytes, cfg, self.plugins.clone())?;
        let mut staged = rt.world_with([w.param, w.param2], self.cfg.max_workers)?;
        rt.restore(&mut staged, bytes)?;
        rt.set_channels(self.channels.clone());
        rt.channels.clear();
        self.set_channels(Default::default());
        for host in &mut w.hosts {
            host.replaying(true);
        }
        let old = std::mem::replace(w, staged);
        Ok(LocalReplay {
            world: old,
            runtime: std::mem::replace(self, rt),
        })
    }

    /// Replace speculative guest state, including bytes outside the digest.
    pub fn adopt_replay(&mut self, w: &mut World, mut replay: LocalReplay) -> Result<()> {
        self.check_world(w)?;
        let LocalReplay { runtime: local, world } = &mut replay;
        local.check_world(world)?;
        ensure!(
            world.tick == w.tick && self.module_hash == local.module_hash && self.digest(w)? == local.digest(world)?,
            "snapshot diverged from command replay at tick {}",
            w.tick
        );
        local.set_channels(self.channels.clone());
        local.channels.clear();
        for host in &mut world.hosts {
            host.replaying(false);
            host.restored();
        }
        *w = replay.world;
        *self = replay.runtime;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_preflight_rejections() -> Result<()> {
        let wasm = crate::build::game("sandbox")?;
        let cfg = RuntimeConfig {
            max_workers: 1,
            memory_pages: 256,
            ..Default::default()
        };
        let params = [32, 0];
        let donor = Runtime::new(&wasm, cfg)?;
        let world = donor.world_with(params, 1)?;
        donor.pool.set_limit(donor.pool.stats().top);
        let bytes = donor.snapshot(&world)?;
        let mut bigger = Runtime::new(&wasm, RuntimeConfig { max_workers: 2, ..cfg })?;
        let mut dest = bigger.world_with(params, 2)?;
        let before = bigger.snapshot(&dest)?;
        let err = bigger.restore(&mut dest, &bytes).unwrap_err();
        assert!(err.to_string().contains("no room"), "{err}");
        assert!(before == bigger.snapshot(&dest)?);
        bigger.tick(&mut dest, 2)?;

        let mut receiver = Runtime::new(&wasm, cfg)?;
        let mut fresh = receiver.world_with(params, 1)?;
        let before = receiver.snapshot(&fresh)?;
        for overlap in [true, false] {
            let (mut h, rest) = postcard::take_from_bytes::<Header>(payload(&bytes)?)?;
            let body = decode_body(rest)?;
            let (mut m, raw) = postcard::take_from_bytes::<Metadata>(&body)?;
            if overlap {
                m.workers[0].ids = m.workers[0].desc;
            } else {
                h.digest ^= 1;
            }
            let mut forged = bytes[..PREFIX].to_vec();
            forged.extend(postcard::to_allocvec(&h)?);
            let mut data = postcard::to_allocvec(&m)?;
            data.extend_from_slice(raw);
            zstd::stream::copy_encode(&data[..], &mut forged, 1)?;
            let checksum = xxh3_128(&forged[PREFIX..]);
            forged[8..PREFIX].copy_from_slice(&checksum.to_le_bytes());
            let err = receiver.join_snapshot(&mut fresh, &forged).unwrap_err();
            assert_eq!(err.to_string().contains("differs from checkpoint"), !overlap, "{err}");
            assert!(before == receiver.snapshot(&fresh)?);
        }
        let metered = Runtime::new(
            &wasm,
            RuntimeConfig {
                metering: Metering::Fuel,
                ..cfg
            },
        )?;
        let world = metered.world_with(params, 1)?;
        assert!(metered.snapshot(&world).is_err());
        Ok(())
    }

    #[test]
    fn snapshot_delta_requires_matching_base() -> Result<()> {
        let wasm = crate::build::game("sandbox")?;
        let mut rt = Runtime::new(
            &wasm,
            RuntimeConfig {
                max_workers: 1,
                memory_pages: 256,
                ..Default::default()
            },
        )?;
        let mut world = rt.world(128)?;
        rt.tick(&mut world, 1)?;
        let mut frames = Keyframes::default();
        let base = frames.encode(rt.capture(&world)?)?.finish()?;
        rt.tick(&mut world, 1)?;
        let digest = rt.digest(&world)?;
        let delta = frames.encode(rt.capture(&world)?)?.finish()?;
        assert_eq!(frame_header(&delta)?.1, Some(1));
        let wrong = rt.snapshot(&world)?;
        assert!(expand_frame(&delta, &wrong).is_err());
        rt.tick(&mut world, 1)?;
        rt.restore(&mut world, &expand_frame(&delta, &base)?)?;
        assert_eq!(rt.digest(&world)?, digest);
        Ok(())
    }

    #[test]
    fn snapshot_one_worker_linear_memory() -> Result<()> {
        let wasm = crate::build::game("alloc")?;
        let cfg = RuntimeConfig {
            max_workers: 1,
            memory_pages: 512,
            ..Default::default()
        };
        let mut donor = Runtime::new(&wasm, cfg)?;
        let mut receiver = Runtime::new(&wasm, cfg)?;
        let mut a = donor.world(128)?;
        let mut b = receiver.world(128)?;
        for _ in 0..4 {
            donor.tick(&mut a, 1)?;
        }
        let image = donor.snapshot(&a)?;
        receiver.restore(&mut b, &image)?;
        fn bytes(rt: &Runtime) -> &[u8] {
            // SAFETY: the entire accessible memory is initialized and no guest is running.
            unsafe { std::slice::from_raw_parts(rt.memory.ptr(0), rt.shared.data_size()) }
        }
        for _ in 0..6 {
            donor.tick(&mut a, 1)?;
            receiver.tick(&mut b, 1)?;
            let (left, right) = (bytes(&donor), bytes(&receiver));
            assert_eq!(left.len(), right.len());
            assert!(
                left == right,
                "tick {} first difference {:?}",
                a.tick,
                left.iter().zip(right).position(|(x, y)| x != y)
            );
        }
        Ok(())
    }

    #[test]
    fn snapshot_replay_advances_while_foreground_leads() -> Result<()> {
        let runtime = Runtime::new(
            &crate::build::game("sandbox")?,
            RuntimeConfig {
                max_workers: 4,
                memory_pages: 256,
                ..Default::default()
            },
        )?;
        let world = runtime.world(32)?;
        let mut replay = LocalReplay { world, runtime };
        // Hold the live team's leadership until the replay tick completes.
        // Return the timeout before joining so a regression cannot deadlock.
        let (send, recv) = std::sync::mpsc::channel();
        let (worker, advanced) = ae_threads::shared(4).lead(move |_| {
            let worker = std::thread::spawn(move || {
                let result = replay.advance(&crate::input::TickBundle::new(0));
                let _ = send.send(result);
            });
            (worker, recv.recv_timeout(std::time::Duration::from_secs(10)))
        });
        worker.join().expect("replay thread");
        assert_eq!(advanced.context("replay waited for foreground leadership")??, 1);
        Ok(())
    }

    #[test]
    fn snapshot_replay_replaces_hidden_state() -> Result<()> {
        let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/snapshot_guest/Cargo.toml");
        let wasm = crate::build::build_guest(&manifest, "ae_sim_tests_snapshot_guest")?;
        let cfg = RuntimeConfig {
            max_workers: 1,
            memory_pages: 256,
            ..Default::default()
        };
        let mut donor = Runtime::new(&wasm, cfg)?;
        let mut wrong = donor.world_with([0, 456], 1)?;
        donor.tick(&mut wrong, 1)?;
        let mut image = donor.capture(&wrong)?;
        // The heap still contains 456. Neither the digest nor the checksum
        // detects this producer substituting another world's parameters.
        image.header.params[1] = 123;
        let mut rt = Runtime::new(&wasm, cfg)?;
        let mut world = rt.world_with([0, 123], 1)?;
        let mut original = rt.stage_join(&mut world, &image.encode()?)?;
        original.advance(&crate::input::TickBundle::new(0))?;
        assert_eq!(rt.digest(&world)?, original.digest()?);
        rt.adopt_replay(&mut world, original)?;
        while world.tick < 13 {
            rt.tick(&mut world, 1)?;
            donor.tick(&mut wrong, 1)?;
        }
        assert_eq!(rt.rows(&world, "Revealed")?[0].1, (123u64 ^ 0xfeed).to_le_bytes());
        assert_ne!(rt.digest(&world)?, donor.digest(&wrong)?);
        Ok(())
    }

    #[test]
    fn snapshot_worker_local_caches() -> Result<()> {
        fn probe(rt: &Runtime, first: bool) -> Result<Vec<u64>> {
            let mut pointers = Vec::new();
            rt.crew.visit_workers(|i, slot| {
                let count = if first { i + 1 } else { rt.cfg.max_workers };
                let f = slot.instance.func::<u32, u64>("probe_tls")?;
                pointers.push(f.call(&mut slot.instance.store, count as u32)?);
                Ok(())
            })?;
            for shift in [0, 32] {
                let set = pointers
                    .iter()
                    .map(|&p| (p >> shift) as u32)
                    .collect::<std::collections::BTreeSet<_>>();
                assert!(!set.contains(&0));
                assert_eq!(set.len(), pointers.len());
            }
            Ok(pointers)
        }
        let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/snapshot_guest/Cargo.toml");
        let wasm = crate::build::build_guest(&manifest, "ae_sim_tests_snapshot_guest")?;
        let cfg = RuntimeConfig {
            max_workers: 1,
            memory_pages: 512,
            ..Default::default()
        };
        let donor = Runtime::new(&wasm, cfg)?;
        let world = donor.world_with([0, 0], 1)?;
        let original = probe(&donor, true)?;
        let image = donor.snapshot(&world)?;
        let mut rt = Runtime::new(&wasm, RuntimeConfig { max_workers: 4, ..cfg })?;
        let mut w = rt.world_with([0, 0], 4)?;
        for _ in 0..3 {
            rt.restore(&mut w, &image)?;
            let expanded = probe(&rt, true)?;
            assert_eq!(original[0], expanded[0]);
            let all = rt.snapshot(&w)?;
            rt.restore(&mut w, &all)?;
            assert_eq!(expanded, probe(&rt, false)?);
        }
        Ok(())
    }
}
