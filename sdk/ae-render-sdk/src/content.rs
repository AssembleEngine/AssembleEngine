//! The game's content files (`ae_content::read`): bytes for the module to
//! parse; the engine never reads them.

use ae_render_abi::module::channel::MISSING;

/// The bytes of content file `path` (such as `data/effects.json`); `None`
/// when there is no such file or no content.
pub fn read(path: &str) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let n = unsafe {
            host::read(
                path.as_ptr() as usize as u32,
                path.len() as u32,
                out.as_mut_ptr() as usize as u32,
                out.len() as u32,
            )
        };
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
    }
}

/// Outside the engine (a module's host tests) there is no content.
#[cfg(not(target_family = "wasm"))]
#[allow(clippy::missing_safety_doc)]
mod host {
    pub unsafe fn read(_: u32, _: u32, _: u32, _: u32) -> u32 {
        super::MISSING
    }
}
