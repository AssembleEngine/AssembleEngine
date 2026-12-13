//! What the mixer's frames cost: with a clock ([`Mixer::set_clock`], which
//! the device sets) each frame's time goes into a histogram, with the
//! voices and the `hrtf` convolutions it mixed. The audio thread adds with
//! relaxed atomics, from the clock readings the voice limit already takes;
//! [`Audio::timing`] reads them (`ae-client` with `AE_AUDIO_STATS=S`).
//!
//! [`Mixer::set_clock`]: crate::Mixer::set_clock
//! [`Audio::timing`]: crate::Audio::timing

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::time::Duration;

/// A histogram bin's width.
const BIN: Duration = Duration::from_micros(10);
/// Bins up to 11 ms, past a frame's 10.67 ms; the last also takes
/// everything longer.
const BINS: usize = 1100;

/// What one frame mixed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Load {
    /// `hrtf` calls: the direct voices, the tails, the voices leaving the
    /// nearest and the field's speakers.
    pub calls: u32,
    /// Positioned voices mixed, tails included, and those of them in the
    /// field only.
    pub positioned: u32,
    pub field: u32,
}

/// The audio thread's side.
pub(crate) struct Recorder {
    bins: Vec<AtomicU32>,
    nanos: AtomicU64,
    max: AtomicU64,
    /// Each of [`Load`]'s counts: the sum over the frames, and the most in
    /// one.
    loads: [(AtomicU64, AtomicU32); 3],
}

impl Recorder {
    pub fn new() -> Self {
        Self {
            bins: (0..BINS).map(|_| AtomicU32::new(0)).collect(),
            nanos: AtomicU64::new(0),
            max: AtomicU64::new(0),
            loads: Default::default(),
        }
    }

    /// A frame took `took` to mix `load`.
    pub fn add(&self, took: Duration, load: Load) {
        let nanos = took.as_nanos() as u64;
        let bin = (nanos / BIN.as_nanos() as u64).min(BINS as u64 - 1) as usize;
        self.bins[bin].fetch_add(1, Relaxed);
        self.nanos.fetch_add(nanos, Relaxed);
        self.max.fetch_max(nanos, Relaxed);
        for ((sum, max), n) in self.loads.iter().zip([load.calls, load.positioned, load.field]) {
            sum.fetch_add(n as u64, Relaxed);
            max.fetch_max(n, Relaxed);
        }
    }

    /// The frames since the last `reset`. A frame that ends meanwhile may
    /// be split between this read and the next.
    pub fn read(&self, reset: bool) -> Timing {
        let wide = |a: &AtomicU64| if reset { a.swap(0, Relaxed) } else { a.load(Relaxed) };
        let narrow = |a: &AtomicU32| if reset { a.swap(0, Relaxed) } else { a.load(Relaxed) };
        let [calls, positioned, field] = std::array::from_fn(|i| {
            let (sum, max) = &self.loads[i];
            Count {
                sum: wide(sum),
                max: narrow(max),
            }
        });
        Timing {
            bins: self.bins.iter().map(narrow).collect(),
            total: Duration::from_nanos(wide(&self.nanos)),
            max: Duration::from_nanos(wide(&self.max)),
            calls,
            positioned,
            field,
        }
    }
}

/// A count summed over the frames, and the most in one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Count {
    pub sum: u64,
    pub max: u32,
}

/// The frames of one span, timed.
#[derive(Clone, Debug, Default)]
pub struct Timing {
    bins: Vec<u32>,
    pub total: Duration,
    pub max: Duration,
    /// `hrtf` calls a frame.
    pub calls: Count,
    /// Positioned voices a frame, and those of them in the field only.
    pub positioned: Count,
    pub field: Count,
}

impl Timing {
    pub fn frames(&self) -> u64 {
        self.bins.iter().map(|&n| n as u64).sum()
    }

    pub fn mean(&self) -> Duration {
        Duration::from_nanos(self.total.as_nanos() as u64 / self.frames().max(1))
    }

    /// The time a share `q` of the frames stayed within, rounded up to
    /// 10 µs (at most the longest frame's).
    pub fn quantile(&self, q: f64) -> Duration {
        let want = (self.frames() as f64 * q).ceil().max(1.0) as u64;
        let mut seen = 0;
        for (i, &n) in self.bins.iter().enumerate() {
            seen += n as u64;
            if seen >= want {
                let edge = if i + 1 == BINS { self.max } else { BIN * (i as u32 + 1) };
                return edge.min(self.max);
            }
        }
        self.max
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_histogram_gives_the_mean_the_quantiles_and_the_longest() {
        let r = Recorder::new();
        let load = Load {
            calls: 40,
            positioned: 100,
            field: 68,
        };
        for _ in 0..98 {
            r.add(Duration::from_micros(105), load);
        }
        r.add(Duration::from_micros(2000), Load { calls: 64, ..load });
        r.add(Duration::from_millis(30), Load::default());
        let t = r.read(true);
        assert_eq!(t.frames(), 100);
        assert_eq!(t.mean(), Duration::from_nanos(422_900));
        assert_eq!(t.quantile(0.5), Duration::from_micros(110));
        assert_eq!(t.quantile(0.99), Duration::from_micros(2010));
        assert_eq!(t.quantile(1.0), Duration::from_millis(30), "past the last bin");
        assert_eq!(t.max, Duration::from_millis(30));
        assert_eq!((t.calls.sum, t.calls.max), (98 * 40 + 64, 64));
        assert_eq!((t.positioned.max, t.field.max), (100, 68));
        assert_eq!(r.read(false).frames(), 0, "reset");
        assert_eq!(r.read(false).max, Duration::ZERO);
    }
}
