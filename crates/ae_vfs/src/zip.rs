//! Zip archives: the subset content packages need, so any zip tool can
//! make or open one.
//!
//! Reading takes stored (0) and deflated (8) entries, checks each entry's
//! CRC-32 and size, and refuses encryption, zip64, multi-disk archives,
//! duplicate paths and paths that are not content paths. Directory entries
//! are skipped.
//!
//! [`Archive::open`] maps the file. A stored entry is read in place, as a
//! slice of the mapping that keeps it alive; its CRC is checked the first
//! time it is read. A deflated one is inflated into memory of its own on
//! every read.
//!
//! [`write`] stores every entry, so that all of them are read in place, and
//! is deterministic: entries sorted by path, a fixed timestamp (1980-01-01
//! 00:00), and each entry's data at a multiple of [`ALIGN`], by an extra
//! field in its local header. The same files always give the same bytes.

use anyhow::{Context, Result, bail, ensure};
use bytes::Bytes;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

const LOCAL: u32 = 0x0403_4b50;
const CENTRAL: u32 = 0x0201_4b50;
const END: u32 = 0x0605_4b50;
const STORED: u16 = 0;
const DEFLATED: u16 = 8;
/// DOS date of 1980-01-01 (time 00:00 is 0).
const DOS_DATE: u16 = 0x21;
/// Largest uncompressed entry accepted (a corrupt size must not allocate
/// without bound).
const MAX_ENTRY: usize = 1 << 31;
/// Where [`write`] puts an entry's data, from the start of the file and so
/// of its mapping: a multiple of this (a cache line).
pub const ALIGN: usize = 64;
/// The extra field that aligns an entry's data, as Android's `zipalign`
/// writes it: this id, a size, the alignment, then zeros.
const ALIGN_EXTRA: u16 = 0xD935;

#[derive(Debug)]
struct Entry {
    method: u16,
    crc: u32,
    compressed: usize,
    size: usize,
    local: usize,
    /// A read found the stored data's CRC right.
    checked: AtomicBool,
}

/// An opened archive: its bytes and its entries by content path. A clone
/// shares both.
#[derive(Clone, Debug)]
pub struct Archive {
    bytes: Bytes,
    entries: Arc<BTreeMap<String, Entry>>,
}

fn u16_at(b: &[u8], at: usize) -> Result<u16> {
    Ok(u16::from_le_bytes(
        b.get(at..at + 2).context("truncated zip")?.try_into().unwrap(),
    ))
}

fn u32_at(b: &[u8], at: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(
        b.get(at..at + 4).context("truncated zip")?.try_into().unwrap(),
    ))
}

impl Archive {
    pub fn parse(bytes: impl Into<Bytes>) -> Result<Self> {
        let bytes = bytes.into();
        let b = &bytes[..];
        // The end record: 22 bytes plus a comment of up to 64 KiB.
        ensure!(b.len() >= 22, "not a zip archive (too short)");
        let lowest = b.len().saturating_sub(22 + 0xFFFF);
        let end = (lowest..=b.len() - 22)
            .rev()
            .find(|&i| u32_at(b, i).is_ok_and(|s| s == END))
            .context("not a zip archive (no end record)")?;
        ensure!(
            u16_at(b, end + 4)? == 0 && u16_at(b, end + 6)? == 0,
            "multi-disk zip archives are not supported"
        );
        let count = u16_at(b, end + 10)? as usize;
        let (cd_size, cd_at) = (u32_at(b, end + 12)? as usize, u32_at(b, end + 16)? as usize);
        ensure!(
            count != 0xFFFF && cd_at != 0xFFFF_FFFF,
            "zip64 archives are not supported"
        );
        ensure!(cd_at + cd_size <= end, "zip central directory out of range");
        let mut entries = BTreeMap::new();
        let mut at = cd_at;
        for _ in 0..count {
            ensure!(u32_at(b, at)? == CENTRAL, "bad zip central directory entry at {at}");
            let flags = u16_at(b, at + 8)?;
            let method = u16_at(b, at + 10)?;
            let crc = u32_at(b, at + 16)?;
            let compressed = u32_at(b, at + 20)? as usize;
            let size = u32_at(b, at + 24)? as usize;
            let (n, x, c) = (
                u16_at(b, at + 28)? as usize,
                u16_at(b, at + 30)? as usize,
                u16_at(b, at + 32)? as usize,
            );
            let local = u32_at(b, at + 42)? as usize;
            let name = std::str::from_utf8(b.get(at + 46..at + 46 + n).context("truncated zip")?)
                .context("zip entry name is not UTF-8")?
                .to_owned();
            at += 46 + n + x + c;
            if name.ends_with('/') {
                continue;
            }
            crate::check_path(&name).with_context(|| format!("zip entry {name:?}"))?;
            ensure!(flags & 1 == 0, "{name}: encrypted zip entries are not supported");
            ensure!(
                method == STORED || method == DEFLATED,
                "{name}: zip method {method} (only stored and deflated)"
            );
            ensure!(size <= MAX_ENTRY && compressed != 0xFFFF_FFFF, "{name}: too large");
            if entries
                .insert(
                    name.clone(),
                    Entry {
                        method,
                        crc,
                        compressed,
                        size,
                        local,
                        checked: AtomicBool::new(false),
                    },
                )
                .is_some()
            {
                bail!("{name} is in the archive twice");
            }
        }
        Ok(Self {
            bytes,
            entries: Arc::new(entries),
        })
    }

    /// Map the archive at `path`. The mapping lasts as long as the archive,
    /// its clones and what was read from them.
    ///
    /// Nobody may write into the file meanwhile: a changed byte would show in
    /// what was read, and a page cut off or that the disk cannot give ends the
    /// process (SIGBUS). To replace an archive, write another and rename it
    /// over this one, as [`write_file`] does.
    pub fn open(path: &Path) -> Result<Self> {
        let map = || -> Result<memmap2::Mmap> {
            let file = std::fs::File::open(path)?;
            // SAFETY: packages are not written in place while they are open
            // (above); `write_file` renames.
            Ok(unsafe { memmap2::Mmap::map(&file)? })
        };
        let map = map().with_context(|| format!("map {}", path.display()))?;
        Self::parse(Bytes::from_owner(map)).with_context(|| format!("archive {}", path.display()))
    }

    /// Every file path, sorted.
    pub fn paths(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    pub fn contains(&self, path: &str) -> bool {
        self.entries.contains_key(path)
    }

    /// The file's bytes (checked against its size and CRC), or `None`: a
    /// slice of the archive if it is stored.
    pub fn read(&self, path: &str) -> Option<Result<Bytes>> {
        self.read_limited(path, usize::MAX)
    }

    pub(crate) fn read_limited(&self, path: &str, limit: usize) -> Option<Result<Bytes>> {
        let e = self.entries.get(path)?;
        Some(
            (|| {
                ensure!(e.size <= limit, "file exceeds the {limit}-byte limit");
                self.extract(e)
            })()
            .with_context(|| format!("{path} in the archive")),
        )
    }

    fn extract(&self, e: &Entry) -> Result<Bytes> {
        let b = &self.bytes[..];
        ensure!(u32_at(b, e.local)? == LOCAL, "bad local header");
        let start = e.local + 30 + u16_at(b, e.local + 26)? as usize + u16_at(b, e.local + 28)? as usize;
        let data = b.get(start..start + e.compressed).context("data out of range")?;
        if e.method == STORED {
            ensure!(data.len() == e.size, "stored data size disagrees with its directory");
            if !e.checked.load(Ordering::Relaxed) {
                ensure!(crc32fast::hash(data) == e.crc, "CRC mismatch (corrupt archive)");
                e.checked.store(true, Ordering::Relaxed);
            }
            return Ok(self.bytes.slice(start..start + e.size));
        }
        let out = miniz_oxide::inflate::decompress_to_vec_with_limit(data, e.size)
            .map_err(|err| anyhow::anyhow!("inflate: {err:?}"))?;
        ensure!(
            out.len() == e.size,
            "size {} where the directory says {}",
            out.len(),
            e.size
        );
        ensure!(crc32fast::hash(&out) == e.crc, "CRC mismatch (corrupt archive)");
        Ok(out.into())
    }
}

/// The extra field of a local header at `local` whose name has `name` bytes,
/// for data at a multiple of [`ALIGN`].
fn align_extra(local: usize, name: usize) -> Vec<u8> {
    const HEAD: usize = 6;
    let start = local + 30 + name;
    if start.is_multiple_of(ALIGN) {
        return Vec::new();
    }
    let len = (start + HEAD).next_multiple_of(ALIGN) - start;
    let mut extra = Vec::with_capacity(len);
    extra.extend_from_slice(&ALIGN_EXTRA.to_le_bytes());
    extra.extend_from_slice(&(len as u16 - 4).to_le_bytes());
    extra.extend_from_slice(&(ALIGN as u16).to_le_bytes());
    extra.resize(len, 0);
    extra
}

/// A zip of `files` (content paths and bytes), deterministic.
pub fn write(files: &BTreeMap<String, Vec<u8>>) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut central = Vec::new();
    ensure!(files.len() < 0xFFFF, "too many files for a zip without zip64");
    for (name, data) in files {
        crate::check_path(name)?;
        ensure!(data.len() < 0xFFFF_FFFF, "{name} is too large for a zip without zip64");
        let crc = crc32fast::hash(data);
        ensure!(out.len() < 0xFFFF_FFFF, "archive too large for a zip without zip64");
        let local = out.len() as u32;
        let extra = align_extra(out.len(), name.len());
        let header = |sig: u32, out: &mut Vec<u8>, central: bool| {
            out.extend_from_slice(&sig.to_le_bytes());
            if central {
                out.extend_from_slice(&20u16.to_le_bytes()); // made by
            }
            out.extend_from_slice(&20u16.to_le_bytes()); // needed
            out.extend_from_slice(&0x0800u16.to_le_bytes()); // flags: UTF-8 names
            out.extend_from_slice(&STORED.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes()); // time
            out.extend_from_slice(&DOS_DATE.to_le_bytes());
            out.extend_from_slice(&crc.to_le_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(name.len() as u16).to_le_bytes());
            let extra: &[u8] = if central { &[] } else { &extra };
            out.extend_from_slice(&(extra.len() as u16).to_le_bytes());
            if central {
                out.extend_from_slice(&[0; 6]); // comment length, disk, internal attributes
                out.extend_from_slice(&0u32.to_le_bytes()); // external attributes
                out.extend_from_slice(&local.to_le_bytes());
            }
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(extra);
        };
        header(LOCAL, &mut out, false);
        out.extend_from_slice(data);
        header(CENTRAL, &mut central, true);
    }
    let cd_at = out.len();
    ensure!(cd_at < 0xFFFF_FFFF, "archive too large for a zip without zip64");
    out.extend_from_slice(&central);
    out.extend_from_slice(&END.to_le_bytes());
    out.extend_from_slice(&[0; 4]); // disks
    out.extend_from_slice(&(files.len() as u16).to_le_bytes());
    out.extend_from_slice(&(files.len() as u16).to_le_bytes());
    out.extend_from_slice(&(central.len() as u32).to_le_bytes());
    out.extend_from_slice(&(cd_at as u32).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // comment
    Ok(out)
}

/// [`write`] `files` to the archive at `path`, and its size. A file already
/// there is replaced whole, by a rename: who has it open keeps the old one.
/// (Windows refuses to replace a file that is open.)
pub fn write_file(path: &Path, files: &BTreeMap<String, Vec<u8>>) -> Result<usize> {
    let zip = write(files)?;
    let mut new = path.as_os_str().to_owned();
    new.push(format!(".new-{}", std::process::id()));
    let new = Path::new(&new);
    std::fs::write(new, &zip)
        .and_then(|()| std::fs::rename(new, path))
        .inspect_err(|_| drop(std::fs::remove_file(new)))
        .with_context(|| format!("write {}", path.display()))?;
    Ok(zip.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_is_deterministic_and_checked() {
        let mut files = BTreeMap::new();
        files.insert("defs/units.json".to_string(), b"{\"a\": 1}\n".repeat(50));
        files.insert("maps/x.bin".to_string(), vec![7u8, 1, 200]);
        files.insert("empty".to_string(), Vec::new());
        let zip = write(&files).unwrap();
        assert_eq!(write(&files).unwrap(), zip, "same files, same bytes");
        let a = Archive::parse(zip.clone()).unwrap();
        assert_eq!(
            a.paths().collect::<Vec<_>>(),
            ["defs/units.json", "empty", "maps/x.bin"]
        );
        for (p, data) in &files {
            let read = a.read(p).unwrap().unwrap();
            assert_eq!(&read[..], &data[..], "{p}");
            // In place, at an aligned offset.
            if !data.is_empty() {
                let at = (read.as_ptr() as usize).wrapping_sub(a.bytes.as_ptr() as usize);
                assert!(at < zip.len() && at.is_multiple_of(ALIGN), "{p} at {at}");
            }
        }
        assert!(a.read("none").is_none());
        // A flipped byte in an entry's data fails its CRC, on every read.
        let mut bad = zip.clone();
        bad[ALIGN + 3] ^= 0x55;
        let bad = Archive::parse(bad).unwrap();
        for _ in 0..2 {
            assert!(bad.read("defs/units.json").unwrap().is_err());
        }
        assert!(bad.read("maps/x.bin").unwrap().is_ok());
        // A path that is not a content path is refused.
        let mut evil = BTreeMap::new();
        evil.insert("../x".to_string(), vec![1]);
        assert!(write(&evil).is_err());
        assert!(Archive::parse(b"not a zip at all, just some bytes".to_vec()).is_err());
    }

    /// Another tool's archive, deflated (Python's `zipfile`).
    #[test]
    fn a_deflated_entry_is_inflated_and_checked() {
        const ZIP: &[u8] = b"PK\x03\x04\x14\0\0\0\x08\0\0\0\x21\0\xbf\xe2\x59\x2e\x0a\0\0\0\xc8\0\0\0\x05\0\0\0\
            a.txt\x2b\xcd\xcb\x2c\x51\x28\x1d\xfa\x04\0\
            PK\x01\x02\x14\0\x14\0\0\0\x08\0\0\0\x21\0\xbf\xe2\x59\x2e\x0a\0\0\0\xc8\0\0\0\x05\0\0\0\
            \0\0\0\0\0\0\0\0\x80\x01\0\0\0\0a.txt\
            PK\x05\x06\0\0\0\0\x01\0\x01\0\x33\0\0\0\x2d\0\0\0\0\0";
        let a = Archive::parse(ZIP).unwrap();
        assert_eq!(a.read("a.txt").unwrap().unwrap(), b"unit ".repeat(40));
        assert!(a.read_limited("a.txt", 199).unwrap().is_err());
        let mut bad = ZIP.to_vec();
        bad[14] ^= 1; // the local CRC is not the one read
        assert!(Archive::parse(bad.clone()).unwrap().read("a.txt").unwrap().is_ok());
        bad[38] ^= 0x55; // its data
        assert!(Archive::parse(bad).unwrap().read("a.txt").unwrap().is_err());
    }

    /// Replacing an archive leaves the old one to whoever has it open, and
    /// what was read outlives the archive.
    #[test]
    #[cfg(unix)]
    fn a_replaced_archive_stays_readable() {
        let path = std::env::temp_dir().join(format!("ae-vfs-{}-replaced.aepkg", std::process::id()));
        let of = |text: &[u8]| BTreeMap::from([("a.txt".to_string(), text.repeat(5000))]);
        write_file(&path, &of(b"old ")).unwrap();
        let old = Archive::open(&path).unwrap();
        let size = write_file(&path, &of(b"n")).unwrap();
        assert_eq!(path.metadata().unwrap().len(), size as u64);
        let read = old.read("a.txt").unwrap().unwrap();
        drop(old);
        assert_eq!(read, b"old ".repeat(5000));
        let new = Archive::open(&path).unwrap();
        assert_eq!(new.read("a.txt").unwrap().unwrap(), b"n".repeat(5000));
        std::fs::remove_file(path).unwrap();
    }
}
