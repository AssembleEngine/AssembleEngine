//! Channels to render (`ae_abi::channel`): content-blind connections from
//! the sim to the client module, by name.
//!
//! A system in the tick [`send`]s records (they wait in the channel's
//! outbox, merged in key order); a `serial` stream system takes the sim's turn
//! ([`begin`]), reads the outbox and the shared buffer, and [`Turn::commit`]s
//! the new buffer, which the client module then takes its own turns on
//! (`ae-render-sdk`'s `channel`). What a record holds is the game's.
//!
//! A send is dropped when the process has no such channel (headless runs,
//! replays); nothing of the sim depends on it.

use crate::abi;

/// Append `bytes` to channel `channel`'s outbox (`channel`: a `name_id`).
/// From a system in the tick; a stream system only reads.
pub fn send(channel: u64, bytes: &[u8]) {
    unsafe { crate::host::ae_channel_send(channel, bytes.as_ptr() as usize as u32, bytes.len() as u32) }
}

/// [`send`] a plain value's bytes (a `#[repr(C)]` record with no padding
/// the game cares about).
pub fn send_value<T: Copy>(channel: u64, value: &T) {
    let (ptr, len) = crate::bytes_of(value);
    unsafe { crate::host::ae_channel_send(channel, ptr, len) }
}

/// The sim's turn on a channel ([`begin`]): what the systems sent since the
/// last turn and the shared buffer. Dropping it without [`Turn::commit`]
/// ends the turn with the buffer and the outbox as they were.
pub struct Turn {
    sent: Vec<u8>,
    /// The shared buffer, to edit and commit.
    pub shared: Vec<u8>,
    open: bool,
}

impl Drop for Turn {
    fn drop(&mut self) {
        if self.open {
            unsafe { crate::host::ae_channel_release() }
        }
    }
}

impl Turn {
    /// The records sent since the last turn, in key order.
    pub fn sent(&self) -> impl Iterator<Item = &[u8]> {
        let sent = &self.sent;
        let mut at = 0;
        std::iter::from_fn(move || {
            let len = u32::from_le_bytes(sent.get(at..at + 4)?.try_into().ok()?) as usize;
            let r = sent.get(at + 4..at + 4 + len)?;
            at += 4 + len;
            Some(r)
        })
    }

    /// The sent records of type `T` (records of another size are skipped).
    pub fn sent_values<T: Copy>(&self) -> impl Iterator<Item = T> + '_ {
        self.sent()
            .filter(|r| r.len() == size_of::<T>())
            // SAFETY: `size_of::<T>()` bytes; the sender's `T` (plain data).
            .map(|r| unsafe { std::ptr::read_unaligned(r.as_ptr().cast::<T>()) })
    }

    /// End the turn with [`Turn::shared`] as the buffer; the outbox records
    /// this turn read are dropped.
    pub fn commit(mut self) {
        self.open = false;
        unsafe { crate::host::ae_channel_commit(self.shared.as_ptr() as usize as u32, self.shared.len() as u32) }
    }
}

/// Take the sim's turn on `channel` (from a `#[system(stream, serial, ..)]`,
/// any other traps: ranges of a plain one run at once; waits while the
/// client module holds it). `None`: the process has no such channel.
pub fn begin(channel: u64) -> Option<Turn> {
    let n = unsafe { crate::host::ae_channel_begin(channel) };
    if n == abi::channel::MISSING {
        return None;
    }
    let mut staged = vec![0u8; n as usize];
    unsafe { crate::host::ae_channel_read(staged.as_mut_ptr() as usize as u32) };
    let sent_len = u32::from_le_bytes(staged[..4].try_into().unwrap()) as usize;
    let shared = staged.split_off(4 + sent_len);
    staged.drain(..4);
    Some(Turn {
        sent: staged,
        shared,
        open: true,
    })
}
