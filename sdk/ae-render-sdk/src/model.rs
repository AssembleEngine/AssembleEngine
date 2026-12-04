//! The models the engine loaded, as a client module reads them (the
//! engine's `ae_model` imports, `ae_render_abi::module::model`; the
//! encoding is `ae_model::api`'s, the same the sim's guests get). A model
//! is named by its id (`ae_sdk::anim::model_id` of its name). Outside the
//! engine (a module's host tests) there are no models.

pub use ae_render_abi::module::model::{BONE, CHAIN, CLIP, INFO, TRACK};

/// Ask `op` about model `model` with `args` (the words after the id): the
/// answer's words (`None`: no such model). An answer longer than `cap`
/// words is cut at `cap`.
pub fn query(op: u32, model: u64, args: &[u32], cap: usize) -> Option<Vec<u32>> {
    let mut input = Vec::with_capacity(2 + args.len());
    input.extend([model as u32, (model >> 32) as u32]);
    input.extend_from_slice(args);
    let mut out = vec![0u32; cap];
    let n = unsafe {
        host::query(
            op,
            input.as_ptr() as usize as u32,
            4 * input.len() as u32,
            out.as_mut_ptr() as usize as u32,
            4 * cap as u32,
        )
    };
    if n == ae_render_abi::module::model::MISSING {
        return None;
    }
    out.truncate(n as usize / 4);
    Some(out)
}

#[cfg(target_family = "wasm")]
mod host {
    #[link(wasm_import_module = "ae_model")]
    unsafe extern "C" {
        pub fn query(op: u32, at: u32, len: u32, out: u32, cap: u32) -> u32;
    }
}

#[cfg(not(target_family = "wasm"))]
#[allow(clippy::missing_safety_doc)]
mod host {
    pub unsafe fn query(_: u32, _: u32, _: u32, _: u32, _: u32) -> u32 {
        ae_render_abi::module::model::MISSING
    }
}
