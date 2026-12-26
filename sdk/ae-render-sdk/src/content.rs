//! The game's content files (`ae_content`): bytes for the module to
//! parse; the engine never reads them.

use ae_render_abi::module::channel::MISSING;

/// The bytes of content file `path` (such as `data/effects.json`); `None`
/// when there is no such file or no content.
pub fn read(path: &str) -> Option<Vec<u8>> {
    whole(|out, cap| unsafe { host::read(path.as_ptr() as usize as u32, path.len() as u32, out, cap) })
}

/// The paths of the content files under directory `dir` (`audio/music`), at
/// any depth, sorted; none when there is no such directory or no content.
pub fn list(dir: &str) -> Vec<String> {
    let files = whole(|out, cap| unsafe { host::list(dir.as_ptr() as usize as u32, dir.len() as u32, out, cap) });
    let files = String::from_utf8(files.unwrap_or_default()).unwrap_or_default();
    files.lines().map(String::from).collect()
}

/// What `ask(out, cap)` writes, asked again with the room it needs (`None`:
/// `MISSING`).
pub(crate) fn whole(ask: impl Fn(u32, u32) -> u32) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let n = ask(out.as_mut_ptr() as usize as u32, out.len() as u32);
        if n == MISSING {
            return None;
        }
        if n as usize <= out.len() {
            out.truncate(n as usize);
            return Some(out);
        }
        out = vec![0u8; n as usize];
    }
}

#[cfg(target_family = "wasm")]
mod host {
    #[link(wasm_import_module = "ae_content")]
    unsafe extern "C" {
        pub fn read(path: u32, len: u32, out: u32, cap: u32) -> u32;
        pub fn list(dir: u32, len: u32, out: u32, cap: u32) -> u32;
    }
}

/// Outside the engine (a module's host tests) there is no content.
#[cfg(not(target_family = "wasm"))]
#[allow(clippy::missing_safety_doc)]
mod host {
    pub unsafe fn read(_: u32, _: u32, _: u32, _: u32) -> u32 {
        super::MISSING
    }
    pub unsafe fn list(_: u32, _: u32, _: u32, _: u32) -> u32 {
        super::MISSING
    }
}
