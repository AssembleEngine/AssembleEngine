//! Client module hot reload: a thread that watches a module's `.wasm` file
//! and hands the new bytes to the render thread when it changes, which swaps
//! modules at its next frame (or keeps the running one if the new one is
//! rejected). It builds nothing: `ae-tool build --watch` writes the file when
//! the module's sources change.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, SystemTime};

pub struct ModuleWatch {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

fn modified(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

impl ModuleWatch {
    /// Watch module `name` (as `ae_render::module::built` takes it); the
    /// running module came from `current`.
    pub fn start(name: String, current: Vec<u8>, reload: Arc<Mutex<Option<Vec<u8>>>>) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        let path = ae_render::module::wasm_path(&name);
        let handle = std::thread::Builder::new()
            .name("module watch".into())
            .spawn(move || {
                // (What is there now may be newer than `current` already.)
                let mut seen = None;
                let mut last = current;
                while !stop2.load(Ordering::Acquire) {
                    let now = modified(&path);
                    // (No file, or none to read yet: a build is replacing it.)
                    if now.is_some()
                        && now != seen
                        && let Ok(bytes) = std::fs::read(&path)
                    {
                        seen = now;
                        if bytes != last {
                            eprintln!("client module `{name}`: {} bytes, reloading", bytes.len());
                            last = bytes.clone();
                            *reload.lock().unwrap_or_else(|p| p.into_inner()) = Some(bytes);
                        }
                    }
                    std::thread::park_timeout(Duration::from_millis(400));
                }
            })
            .expect("spawn the module watcher");
        Self {
            stop,
            handle: Some(handle),
        }
    }
}

impl Drop for ModuleWatch {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(handle) = self.handle.take() {
            handle.thread().unpark();
            ae_render::startup::phase("end: module watcher", || {
                let _ = handle.join();
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    /// A new file is handed over once, a file that goes away for a moment is
    /// waited for, and stopping does not wait for the next look.
    #[test]
    fn a_changed_file_is_handed_over() {
        let path = std::env::temp_dir().join(format!("ae-watch-{}.wasm", std::process::id()));
        std::fs::write(&path, b"one").unwrap();
        let reload = Arc::new(Mutex::new(None));
        let watch = ModuleWatch::start(path.to_str().unwrap().into(), b"one".to_vec(), reload.clone());
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(*reload.lock().unwrap(), None, "the running module's own bytes");
        std::fs::remove_file(&path).unwrap();
        std::thread::sleep(Duration::from_millis(500));
        std::fs::write(&path, b"two").unwrap();
        let since = Instant::now();
        let got = loop {
            if let Some(bytes) = reload.lock().unwrap().take() {
                break bytes;
            }
            assert!(since.elapsed() < Duration::from_secs(10), "not handed over");
            std::thread::sleep(Duration::from_millis(10));
        };
        assert_eq!(got, b"two");
        let since = Instant::now();
        drop(watch);
        assert!(since.elapsed() < Duration::from_millis(300));
        std::fs::remove_file(&path).unwrap();
    }
}
