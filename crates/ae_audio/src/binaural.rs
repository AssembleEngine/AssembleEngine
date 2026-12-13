//! The HRIR set and the `hrtf` processor the mixer's nearest voices go
//! through (docs/PLAN.md § Sound, The mix).
//!
//! The set is SADIE II's D1 (the KU100 dummy head), converted by `ae-tool
//! hrir` and embedded: `assets/hrtf/SADIE_II_D1_48k_15+cube.bin`, its
//! licence and notice beside it (`THIRD_PARTY.md`). The loader thread
//! builds the processor once and hands it to the audio thread, which alone
//! uses it: `process_samples` takes `&mut self`. Each slot keeps its own
//! convolution history.

use crate::{FRAME, RATE};
use std::sync::OnceLock;

/// The embedded HRIR set.
pub static SET: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../assets/hrtf/SADIE_II_D1_48k_15+cube.bin"
));

/// The processor and its HRIR length.
#[derive(Clone)]
pub struct Binaural {
    pub processor: hrtf::HrtfProcessor,
    /// Taps per HRIR as loaded.
    pub taps: usize,
}

impl Binaural {
    /// A slot's convolution history, sized so `process_samples` never
    /// allocates: 2·(L − 1).
    pub fn history(&self) -> Vec<f32> {
        vec![0.0; 2 * (self.taps - 1)]
    }
}

/// The embedded set loaded at the mix rate (`hrtf` resamples every HRIR,
/// even at the same rate).
pub fn sphere() -> hrtf::HrirSphere {
    hrtf::HrirSphere::new(std::io::Cursor::new(SET), RATE).expect("the embedded HRIR set loads")
}

/// The processor for [`FRAME`]-sample blocks. Built once per process
/// (loading resamples and transforms 404 HRIRs), then cloned.
pub fn load() -> Binaural {
    static BUILT: OnceLock<Binaural> = OnceLock::new();
    BUILT
        .get_or_init(|| {
            let sphere = sphere();
            let taps = sphere.len();
            Binaural {
                processor: hrtf::HrtfProcessor::new(sphere, FRAME),
                taps,
            }
        })
        .clone()
}
