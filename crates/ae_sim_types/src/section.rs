//! A module's custom sections, read without a WASM runtime.

use anyhow::{Context, Result, ensure};

/// Payloads of every custom section named `name`, concatenated in file order.
pub fn custom_sections(wasm: &[u8], name: &str) -> Result<Vec<u8>> {
    ensure!(wasm.len() >= 8 && &wasm[..4] == b"\0asm", "not a wasm module");
    let mut at = 8;
    let mut out = Vec::new();
    let leb = |at: &mut usize| -> Result<usize> {
        let (mut v, mut shift) = (0usize, 0);
        loop {
            let b = *wasm.get(*at).context("truncated wasm")?;
            *at += 1;
            v |= ((b & 0x7f) as usize) << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
            shift += 7;
            ensure!(shift < 35, "bad LEB128 in wasm");
        }
    };
    while at < wasm.len() {
        let id = wasm[at];
        at += 1;
        let size = leb(&mut at)?;
        let end = at
            .checked_add(size)
            .filter(|&e| e <= wasm.len())
            .context("wasm section runs past the end")?;
        if id == 0 {
            let mut p = at;
            let len = leb(&mut p)?;
            let section_name = wasm.get(p..p + len).context("truncated custom section name")?;
            if section_name == name.as_bytes() {
                out.extend_from_slice(&wasm[p + len..end]);
            }
        }
        at = end;
    }
    Ok(out)
}
