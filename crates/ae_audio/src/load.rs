//! The sounds by path and the loader thread that decodes them.
//!
//! A sound's id is valid as soon as it is asked for; the loader thread
//! reads the file through the client's content reader, decodes it and
//! publishes the samples. The cache is shared by every module instance's
//! sink, so a reload decodes nothing again. The loader also frees what the
//! audio thread lets go of (`Hub::retired`), so the callback never frees.

use crate::Reader;
use crate::decode::{Sound, decode};
use crate::mix::Hub;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

pub use ae_render_abi::module::audio::MISSING;

/// What `ready` answers.
pub const LOADING: u32 = 0;
pub const READY: u32 = 1;

struct Slot {
    path: String,
    /// `Some(None)`: absent or undecodable.
    sound: OnceLock<Option<Arc<Sound>>>,
    /// A stereo sound was played with a position and downmixed (warned
    /// once).
    downmixed: AtomicBool,
}

#[derive(Default)]
struct Table {
    ids: HashMap<String, u32>,
    slots: Vec<Arc<Slot>>,
}

/// The sounds by path, decoded on the loader thread.
pub struct Sounds {
    table: Mutex<Table>,
    jobs: Mutex<mpsc::Sender<Arc<Slot>>>,
}

/// How often the loader looks for what the audio thread let go of.
const SWEEP: Duration = Duration::from_millis(100);

impl Sounds {
    /// The cache and its loader thread, which reads through `reader` and
    /// frees `hub`'s retired links. The thread ends when the cache is
    /// dropped.
    pub(crate) fn start(reader: Reader, hub: Arc<Hub>) -> Arc<Self> {
        let (jobs, queue) = mpsc::channel::<Arc<Slot>>();
        std::thread::Builder::new()
            .name("audio-loader".into())
            .spawn(move || {
                ae_threads::place(ae_threads::Role::Background);
                // The `hrtf` processor for the audio thread, built once.
                hub.give_spatial();
                loop {
                    match queue.recv_timeout(SWEEP) {
                        Ok(slot) => {
                            let sound = match reader(&slot.path) {
                                None => {
                                    eprintln!("[audio] {}: no such file", slot.path);
                                    None
                                }
                                Some(bytes) => match decode(&slot.path, bytes) {
                                    Ok(s) => Some(Arc::new(s)),
                                    Err(e) => {
                                        eprintln!("[audio] {e:#}");
                                        None
                                    }
                                },
                            };
                            let _ = slot.sound.set(sound);
                        }
                        Err(RecvTimeoutError::Timeout) => {}
                        Err(RecvTimeoutError::Disconnected) => break,
                    }
                    hub.sweep();
                }
            })
            .expect("the audio loader thread");
        Arc::new(Self {
            table: Mutex::new(Table::default()),
            jobs: Mutex::new(jobs),
        })
    }

    /// The id of the sound at `path`; the first call queues its decoding.
    pub fn id(&self, path: &str) -> u32 {
        let mut table = self.table.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(&id) = table.ids.get(path) {
            return id;
        }
        let id = table.slots.len() as u32;
        if id == MISSING {
            return MISSING;
        }
        let slot = Arc::new(Slot {
            path: path.into(),
            sound: OnceLock::new(),
            downmixed: AtomicBool::new(false),
        });
        table.ids.insert(path.into(), id);
        table.slots.push(slot.clone());
        drop(table);
        let sent = self.jobs.lock().unwrap_or_else(|p| p.into_inner()).send(slot.clone());
        if sent.is_err() {
            let _ = slot.sound.set(None);
        }
        id
    }

    fn slot(&self, id: u32) -> Option<Arc<Slot>> {
        let table = self.table.lock().unwrap_or_else(|p| p.into_inner());
        table.slots.get(id as usize).cloned()
    }

    /// [`READY`], [`LOADING`] or [`MISSING`] (also for an id never given).
    pub fn ready(&self, id: u32) -> u32 {
        match self.slot(id).map(|s| s.sound.get().cloned()) {
            Some(None) => LOADING,
            Some(Some(Some(_))) => READY,
            _ => MISSING,
        }
    }

    /// The decoded sound, once ready.
    pub fn get(&self, id: u32) -> Option<Arc<Sound>> {
        self.slot(id)?.sound.get()?.clone()
    }

    /// The sound's length in seconds (0 until ready).
    pub fn length(&self, id: u32) -> f32 {
        self.get(id).map_or(0.0, |s| s.seconds())
    }

    /// Note that stereo sound `id` is played with a position, so mixed
    /// down to mono: the first time, a warning names the file (a
    /// positioned sound should be authored mono). Returns whether this
    /// call warned.
    pub(crate) fn downmix(&self, id: u32) -> bool {
        let Some(slot) = self.slot(id) else { return false };
        let first = !slot.downmixed.swap(true, Ordering::Relaxed);
        if first {
            eprintln!(
                "[audio] {}: stereo, played with a position: mixed down to mono (author it mono)",
                slot.path
            );
        }
        first
    }

    /// Whether stereo sound `id` was played with a position (and warned
    /// about).
    pub fn downmixed(&self, id: u32) -> bool {
        self.slot(id).is_some_and(|s| s.downmixed.load(Ordering::Relaxed))
    }
}
