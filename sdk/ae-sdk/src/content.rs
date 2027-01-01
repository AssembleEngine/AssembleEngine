//! The game's content files (`ae_abi::query::CONTENT_READ`): the bytes of a
//! file under the content's `data/`, for game code to parse. The engine
//! never reads them; they are in the content hash, so every peer reads the
//! same.

use crate::abi;

/// The bytes of content file `path` (such as `data/effects.json`); `None`
/// when the sim has no content (no catalogue service). A file the content
/// lacks traps.
pub fn read(path: &str) -> Option<Vec<u8>> {
    const PAGE: usize = 4096;
    let op = abi::name_id(abi::query::CONTENT_READ);
    let mut out: Vec<u8> = Vec::new();
    let mut input = Vec::with_capacity(8 + path.len());
    loop {
        input.clear();
        input.extend_from_slice(&(out.len() as u64).to_le_bytes());
        input.extend_from_slice(path.as_bytes());
        out.reserve(PAGE);
        // SAFETY: the host writes at most `PAGE` bytes into the spare
        // capacity; `set_len` covers only what it wrote.
        let n = unsafe {
            let at = out.as_mut_ptr().add(out.len());
            crate::host::ae_query(
                op,
                input.as_ptr() as usize as u32,
                input.len() as u32,
                at as usize as u32,
                PAGE as u32,
            )
        };
        if n == abi::query::MISSING {
            return None;
        }
        // SAFETY: see above.
        unsafe { out.set_len(out.len() + n as usize) };
        if (n as usize) < PAGE {
            return Some(out);
        }
    }
}

/// Whether the content has the file `path`, for one it may leave out; `false`
/// too when the sim has no content.
pub fn has(path: &str) -> bool {
    let mut out = [0u8; 4];
    // SAFETY: the host reads `path` and writes at most the four bytes.
    let n = unsafe {
        crate::host::ae_query(
            abi::name_id(abi::query::CONTENT_HAS),
            path.as_ptr() as usize as u32,
            path.len() as u32,
            out.as_mut_ptr() as usize as u32,
            out.len() as u32,
        )
    };
    n != abi::query::MISSING && u32::from_le_bytes(out) != 0
}
