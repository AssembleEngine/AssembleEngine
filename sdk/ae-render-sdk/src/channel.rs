//! The module's side of the sim's channels (`ae_render_abi::module::channel`):
//! a turn on a channel's shared buffer, which the sim's stream systems keep
//! (`ae-sdk`'s `channel`). What the buffer holds is the game's; the engine
//! never reads it.

use ae_render_abi::module::channel::MISSING;

/// The render side's turn on a channel ([`begin`]). Dropping it without
/// [`Turn::commit`] ends the turn with the buffer as it was (the sim's
/// stream pass waits while a turn is open: end it soon).
pub struct Turn {
    /// The shared buffer, to edit and commit.
    pub shared: Vec<u8>,
    open: bool,
}

impl Drop for Turn {
    fn drop(&mut self) {
        if self.open {
            unsafe { host::release() }
        }
    }
}

impl Turn {
    /// End the turn with [`Turn::shared`] as the buffer.
    pub fn commit(mut self) {
        self.open = false;
        unsafe { host::commit(self.shared.as_ptr() as usize as u32, self.shared.len() as u32) }
    }
}

/// Take the render side's turn on `channel` (a `name_id`; waits while the
/// sim's stream pass holds it). `None`: the process has no such channel.
pub fn begin(channel: u64) -> Option<Turn> {
    let n = unsafe { host::begin(channel) };
    if n == MISSING {
        return None;
    }
    let mut shared = vec![0u8; n as usize];
    unsafe { host::read(shared.as_mut_ptr() as usize as u32) };
    Some(Turn { shared, open: true })
}

#[cfg(target_family = "wasm")]
mod host {
    #[link(wasm_import_module = "ae_channel")]
    unsafe extern "C" {
        pub fn begin(channel: u64) -> u32;
        pub fn read(out: u32);
        pub fn commit(ptr: u32, len: u32);
        pub fn release();
    }
}

/// Outside the engine (a module's host tests) there are no channels.
#[cfg(not(target_family = "wasm"))]
#[allow(clippy::missing_safety_doc)]
mod host {
    pub unsafe fn begin(_: u64) -> u32 {
        super::MISSING
    }
    pub unsafe fn read(_: u32) {}
    pub unsafe fn commit(_: u32, _: u32) {}
    pub unsafe fn release() {}
}
