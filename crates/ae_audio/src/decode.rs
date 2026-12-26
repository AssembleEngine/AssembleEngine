//! Sound files to samples: WAV (PCM 8/16/24/32-bit, float, A-law, mu-law,
//! MS and IMA ADPCM) and Ogg Vorbis through `symphonia`, resampled once to
//! the mix rate with `rubato`, as interleaved `f32`.

use crate::RATE;
use anyhow::{Context as _, Result, bail, ensure};
use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{Fft, FixedSync, Indexing, Resampler as _};
use symphonia::core::codecs::audio::{AudioDecoder, AudioDecoderOptions};
use symphonia::core::errors::Error;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, FormatReader, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::{MetadataOptions, StandardTag};

/// The rates a file may have (others are refused): what audio files use,
/// and a bound on what a tiny file's header can make the resampler
/// allocate.
pub const RATES: std::ops::RangeInclusive<u32> = 8_000..=192_000;

/// The largest block, in input frames, the resampler may work on
/// (`rate / gcd(rate, RATE)`). Every usual rate is far below (147 from
/// 44.1, 88.2 or 176.4 kHz); a rate nearly prime to 48,000 would make a
/// block of most of a second, and is refused.
pub const MAX_BLOCK: u32 = 1_000;

/// Whether a file at `rate` plays.
pub fn rate_plays(rate: u32) -> bool {
    RATES.contains(&rate) && rate / gcd(rate, RATE) <= MAX_BLOCK
}

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// A decoded sound: interleaved samples at [`RATE`].
#[derive(Debug, PartialEq)]
pub struct Sound {
    /// 1 (mono) or 2 (stereo).
    pub channels: usize,
    pub samples: Vec<f32>,
}

impl Sound {
    /// Sample frames (one sample per channel).
    pub fn frames(&self) -> usize {
        self.samples.len() / self.channels
    }

    pub fn seconds(&self) -> f32 {
        self.frames() as f32 / RATE as f32
    }
}

/// Decode a sound file's bytes and resample it to [`RATE`]. `name` only
/// names it in errors and picks the format by its extension.
///
/// Mono and stereo files decode; more channels are refused. A file at
/// [`RATE`] is not resampled; one at another rate that plays
/// ([`rate_plays`]: the usual rates from 8 to 192 kHz) comes out
/// `ceil(frames · RATE / rate)` frames long, the resampler's delay
/// trimmed.
pub fn decode(name: &str, bytes: impl Into<bytes::Bytes>) -> Result<Sound> {
    let (rate, sound) = read(name, bytes)?;
    if rate == RATE {
        return Ok(sound);
    }
    let samples = resample(rate, sound.channels, &sound.samples).with_context(|| format!("{name}: resampling"))?;
    Ok(Sound {
        channels: sound.channels,
        samples,
    })
}

/// Decode at the file's own rate: the rate and the samples.
pub(crate) fn read(name: &str, bytes: impl Into<bytes::Bytes>) -> Result<(u32, Sound)> {
    let mut packets = Packets::open(name, bytes)?;
    let mut samples = Vec::new();
    while packets.next(&mut samples)? {}
    let Some((rate, channels)) = packets.spec() else {
        bail!("{name}: no samples");
    };
    ensure!(!samples.is_empty(), "{name}: no samples");
    Ok((rate, Sound { channels, samples }))
}

/// What a file's tags call it (empty: they do not).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Tags {
    pub title: String,
    pub artist: String,
}

/// A sound file decoded packet by packet, at its own rate.
pub(crate) struct Packets {
    name: String,
    format: Box<dyn FormatReader>,
    decoder: Box<dyn AudioDecoder>,
    track: u32,
    spec: Option<(u32, usize)>,
    packet: Vec<f32>,
}

impl Packets {
    /// The file `bytes`; `name` as in [`decode`].
    pub fn open(name: &str, bytes: impl Into<bytes::Bytes>) -> Result<Self> {
        let source = MediaSourceStream::new(Box::new(std::io::Cursor::new(bytes.into())), Default::default());
        let mut hint = Hint::new();
        if let Some(ext) = name.rsplit_once('.').map(|(_, e)| e) {
            hint.with_extension(ext);
        }
        let format = symphonia::default::get_probe()
            .probe(&hint, source, FormatOptions::default(), MetadataOptions::default())
            .with_context(|| format!("{name}: not a sound file this build reads (WAV, Ogg Vorbis)"))?;
        let track = format
            .default_track(TrackType::Audio)
            .with_context(|| format!("{name}: no audio track"))?;
        let track_id = track.id;
        let params = track
            .codec_params
            .as_ref()
            .and_then(|p| p.audio())
            .with_context(|| format!("{name}: no audio parameters"))?
            .clone();
        // Gapless is on by default: an Ogg file's priming and padding are
        // trimmed, so it decodes to the frames it was encoded from.
        let decoder = symphonia::default::get_codecs()
            .make_audio_decoder(&params, &AudioDecoderOptions::default())
            .with_context(|| format!("{name}: no decoder for its codec"))?;
        Ok(Self {
            name: name.into(),
            format,
            decoder,
            track: track_id,
            spec: None,
            packet: Vec::new(),
        })
    }

    /// The file's tags, each on one line.
    pub fn tags(&mut self) -> Tags {
        let mut tags = Tags::default();
        let mut metadata = self.format.metadata();
        let Some(all) = metadata.skip_to_latest() else {
            return tags;
        };
        let line = |s: &str| {
            let words: Vec<&str> = s.split(|c: char| c.is_control() || c.is_whitespace()).collect();
            words.join(" ").trim().to_owned()
        };
        let tracks = all.per_track.iter().flat_map(|t| &t.metadata.tags);
        for tag in all.media.tags.iter().chain(tracks) {
            match &tag.std {
                Some(StandardTag::TrackTitle(s)) if tags.title.is_empty() => tags.title = line(s),
                Some(StandardTag::Artist(s)) if tags.artist.is_empty() => tags.artist = line(s),
                _ => {}
            }
        }
        tags
    }

    /// The rate ([`rate_plays`]) and the channels (1 or 2), once a packet
    /// was decoded.
    pub fn spec(&self) -> Option<(u32, usize)> {
        self.spec
    }

    /// Append the next packet's samples (interleaved) to `out`; false at
    /// the file's end.
    pub fn next(&mut self, out: &mut Vec<f32>) -> Result<bool> {
        let name = &self.name;
        let packet = loop {
            match self.format.next_packet() {
                Ok(Some(p)) if p.track_id == self.track => break p,
                Ok(Some(_)) => {}
                Ok(None) => return Ok(false),
                Err(Error::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(false),
                Err(e) => return Err(e).with_context(|| format!("{name}: reading")),
            }
        };
        let buffer = self
            .decoder
            .decode(&packet)
            .with_context(|| format!("{name}: decoding"))?;
        let (rate, channels) = (buffer.spec().rate(), buffer.spec().channels().count());
        match self.spec {
            None => {
                ensure!(
                    rate_plays(rate),
                    "{name}: {rate} Hz (the usual rates from {} to {} Hz play)",
                    RATES.start(),
                    RATES.end()
                );
                ensure!(
                    (1..=2).contains(&channels),
                    "{name}: {channels} channels (mono or stereo only)"
                );
                self.spec = Some((rate, channels));
            }
            Some(s) => ensure!(s == (rate, channels), "{name}: its format changes part way"),
        }
        self.packet.resize(buffer.samples_interleaved(), 0.0f32);
        buffer.copy_to_slice_interleaved(&mut self.packet);
        out.extend_from_slice(&self.packet);
        Ok(true)
    }
}

/// A sound file decoded piece by piece at [`RATE`] in stereo (a mono one
/// on both sides): the samples [`decode`] gives, without holding them all.
pub(crate) struct Stream {
    packets: Packets,
    /// Once the rate is known to be another than [`RATE`].
    resampler: Option<Blocks>,
    raw: Vec<f32>,
    ready: Vec<f32>,
}

impl Stream {
    pub fn open(name: &str, bytes: impl Into<bytes::Bytes>) -> Result<Self> {
        Ok(Self {
            packets: Packets::open(name, bytes)?,
            resampler: None,
            raw: Vec::new(),
            ready: Vec::new(),
        })
    }

    /// [`Packets::tags`].
    pub fn tags(&mut self) -> Tags {
        self.packets.tags()
    }

    /// Hand `out` the next piece's sample frames (maybe none); false once
    /// the file ended, with its last.
    pub fn next(&mut self, mut out: impl FnMut(f32, f32)) -> Result<bool> {
        self.raw.clear();
        let more = self.packets.next(&mut self.raw)?;
        let Some((rate, channels)) = self.packets.spec() else {
            return Ok(more);
        };
        let samples = if rate == RATE {
            &self.raw
        } else {
            let blocks = match &mut self.resampler {
                Some(b) => b,
                none => none.insert(Blocks::new(rate, channels)?),
            };
            self.ready.clear();
            blocks.push(&self.raw, !more, &mut self.ready)?;
            &self.ready
        };
        match channels {
            1 => samples.iter().for_each(|&s| out(s, s)),
            _ => samples.as_chunks::<2>().0.iter().for_each(|&[l, r]| out(l, r)),
        }
        Ok(more)
    }
}

/// [`resample`] in steps: the resampler's blocks as the input comes, its
/// delay trimmed off the start and its tail flushed at the end.
struct Blocks {
    fft: Fft<f32>,
    rate: u32,
    channels: usize,
    /// Input short of a block.
    pending: Vec<f32>,
    block: Vec<f32>,
    /// Output frames still to trim (the filter's delay).
    trim: usize,
    /// Input frames taken and output frames given.
    taken: u64,
    given: u64,
}

impl Blocks {
    fn new(rate: u32, channels: usize) -> Result<Self> {
        let fft = Fft::<f32>::new(rate as usize, RATE as usize, 1024, channels, FixedSync::Input)?;
        Ok(Self {
            trim: fft.output_delay(),
            block: vec![0.0; fft.output_frames_max() * channels],
            fft,
            rate,
            channels,
            pending: Vec::new(),
            taken: 0,
            given: 0,
        })
    }

    /// Take `samples` and append what they make to `out`; with `last`, the
    /// rest too.
    fn push(&mut self, samples: &[f32], last: bool, out: &mut Vec<f32>) -> Result<()> {
        self.pending.extend_from_slice(samples);
        self.taken += (samples.len() / self.channels) as u64;
        let mut at = 0;
        while (self.pending.len() - at) / self.channels >= self.fft.input_frames_next() {
            at += self.step(at, None, u64::MAX, out)? * self.channels;
        }
        self.pending.drain(..at);
        if last {
            let want = (self.taken * RATE as u64).div_ceil(self.rate as u64);
            let mut left = self.pending.len() / self.channels;
            while self.given < want {
                self.step(0, Some(left), want, out)?;
                left = 0;
            }
        }
        Ok(())
    }

    /// One block from `pending` at sample `at` (`part`: only so many
    /// frames of it, zeros after them), at most `want` frames given in
    /// all; the input frames it took.
    fn step(&mut self, at: usize, part: Option<usize>, want: u64, out: &mut Vec<f32>) -> Result<usize> {
        let input = &self.pending[at..];
        let input = InterleavedSlice::new(input, self.channels, input.len() / self.channels)?;
        let frames = self.block.len() / self.channels;
        let mut output = InterleavedSlice::new_mut(&mut self.block, self.channels, frames)?;
        let indexing = Indexing {
            input_offset: 0,
            output_offset: 0,
            active_channels_mask: None,
            partial_len: part,
        };
        let (took, made) = self.fft.process_into_buffer(&input, &mut output, Some(&indexing))?;
        let skip = self.trim.min(made);
        self.trim -= skip;
        let keep = ((made - skip) as u64).min(want - self.given) as usize;
        self.given += keep as u64;
        out.extend_from_slice(&self.block[skip * self.channels..(skip + keep) * self.channels]);
        Ok(took)
    }
}

/// `samples` (interleaved, `channels`) from `rate` ([`rate_plays`]) to
/// [`RATE`] with `rubato`'s FFT resampler, which works on blocks of a
/// multiple of `rate / gcd(rate, RATE)` input frames. The output is
/// `ceil(frames · RATE / rate)` frames, aligned with the input (the
/// filter's delay, a whole number of output frames, trimmed).
pub(crate) fn resample(rate: u32, channels: usize, samples: &[f32]) -> Result<Vec<f32>> {
    let frames = samples.len() / channels;
    let mut resampler = Fft::<f32>::new(rate as usize, RATE as usize, 1024, channels, FixedSync::Input)?;
    let input = InterleavedSlice::new(samples, channels, frames)?;
    let mut output = resampler.process_all(&input, frames, None)?.take_data();
    // `rubato` takes the ceiling in f64, one frame long where the length
    // is a whole number (147 frames from 44.1 kHz: 160.00000000000003).
    let want = (frames as u64 * RATE as u64).div_ceil(rate as u64) as usize;
    ensure!(
        output.len() >= want * channels,
        "{} frames, not {want}",
        output.len() / channels
    );
    output.truncate(want * channels);
    Ok(output)
}

/// A PCM WAV file's bytes: `channels` interleaved `i16` frames at `rate`.
/// For tests and for writing fixtures.
pub fn wav_i16(rate: u32, channels: u16, samples: &[i16]) -> Vec<u8> {
    let data = samples.len() as u32 * 2;
    let mut out = Vec::with_capacity(44 + data as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * channels as u32 * 2).to_le_bytes());
    out.extend_from_slice(&(channels * 2).to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data.to_le_bytes());
    for s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pcm_wav_decodes_to_its_samples() {
        let samples: Vec<i16> = (0..1000).map(|i| ((i % 64) as i16 - 32) * 512).collect();
        let sound = decode("audio/t.wav", wav_i16(RATE, 1, &samples)).unwrap();
        assert_eq!(sound.channels, 1);
        assert_eq!(sound.frames(), 1000);
        for (got, want) in sound.samples.iter().zip(&samples) {
            assert_eq!(*got, *want as f32 / 32768.0);
        }
        let stereo = decode("audio/s.wav", wav_i16(RATE, 2, &[16384, -16384, 0, 8192])).unwrap();
        assert_eq!((stereo.channels, stereo.frames()), (2, 2));
        assert_eq!(stereo.samples, [0.5, -0.5, 0.0, 0.25]);
    }

    #[test]
    fn an_odd_rate_more_channels_or_garbage_is_refused() {
        let slow = decode("audio/t.wav", wav_i16(4_000, 1, &[0; 100])).unwrap_err();
        assert!(format!("{slow:#}").contains("4000 Hz"), "{slow:#}");
        let fast = decode("audio/t.wav", wav_i16(384_000, 1, &[0; 100])).unwrap_err();
        assert!(format!("{fast:#}").contains("384000 Hz"), "{fast:#}");
        // Prime to 48,000: a block of 44,099 frames.
        let odd = decode("audio/t.wav", wav_i16(44_099, 1, &[0; 100])).unwrap_err();
        assert!(format!("{odd:#}").contains("44099 Hz"), "{odd:#}");
        assert!(rate_plays(44_100) && rate_plays(11_025) && rate_plays(176_400));
        assert!(decode("audio/t.wav", b"not a sound".to_vec()).is_err());
        assert!(decode("audio/t.ogg", b"OggS but not really".to_vec()).is_err());
        let three = decode("audio/t.wav", wav_i16(RATE, 3, &[0; 300])).unwrap_err();
        assert!(format!("{three:#}").contains("3 channels"), "{three:#}");
    }

    /// `fixtures/make.sh` wrote these with ffmpeg, and each one's
    /// reference (`.f32`) is ffmpeg's decoding of it.
    struct Fixture {
        name: &'static str,
        bytes: &'static [u8],
        reference: &'static [u8],
        rate: u32,
        channels: usize,
        /// What symphonia decodes: the 50 ms encoded, or the ADPCM files'
        /// last block padded with what the encoder wrote.
        frames: usize,
        /// The largest difference from the reference (decoders in float,
        /// possibly SIMD: no bit-exact check).
        tolerance: f32,
    }

    macro_rules! fixture {
        ($name:literal, $rate:expr, $channels:expr, $frames:expr, $tolerance:expr) => {
            Fixture {
                name: $name,
                bytes: include_bytes!(concat!("../fixtures/", $name)),
                reference: include_bytes!(concat!("../fixtures/", $name, ".f32")),
                rate: $rate,
                channels: $channels,
                frames: $frames,
                tolerance: $tolerance,
            }
        };
    }

    fn fixtures() -> [Fixture; 11] {
        [
            fixture!("u8_48k_mono.wav", 48_000, 1, 2400, 1e-6),
            fixture!("s16_48k_mono.wav", 48_000, 1, 2400, 1e-6),
            fixture!("s24_48k_stereo.wav", 48_000, 2, 2400, 1e-6),
            fixture!("f32_48k_mono.wav", 48_000, 1, 2400, 1e-6),
            fixture!("alaw_48k_mono.wav", 48_000, 1, 2400, 1e-6),
            fixture!("mulaw_48k_mono.wav", 48_000, 1, 2400, 1e-6),
            // ffmpeg's IMA decoder rounds a step differently.
            fixture!("ima_adpcm_48k_mono.wav", 48_000, 1, 4082, 1e-3),
            fixture!("ms_adpcm_48k_mono.wav", 48_000, 1, 4072, 1e-6),
            fixture!("s16_44k_stereo.wav", 44_100, 2, 2205, 1e-6),
            fixture!("vorbis_48k_stereo.ogg", 48_000, 2, 2400, 1e-4),
            fixture!("vorbis_44k_mono.ogg", 44_100, 1, 2205, 1e-4),
        ]
    }

    fn floats(bytes: &[u8]) -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    }

    #[test]
    fn each_fixture_decodes_to_its_reference() {
        for f in fixtures() {
            let (rate, sound) = read(f.name, f.bytes.to_vec()).unwrap();
            assert_eq!(
                (rate, sound.channels, sound.frames()),
                (f.rate, f.channels, f.frames),
                "{}",
                f.name
            );
            // ffmpeg drops a Vorbis file's last 128 frames: its reference
            // is a prefix there, the whole file elsewhere.
            let reference = floats(f.reference);
            assert!(reference.len() <= sound.samples.len(), "{}", f.name);
            assert!(reference.len() + 128 * f.channels >= sound.samples.len(), "{}", f.name);
            let worst = reference
                .iter()
                .zip(&sound.samples)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(worst <= f.tolerance, "{}: {worst} off the reference", f.name);
            if rate == RATE {
                assert_eq!(decode(f.name, f.bytes.to_vec()).unwrap(), sound, "{}", f.name);
            }
        }
    }

    /// The fixtures' tones, at time `t` (`make.sh`).
    fn tone(channels: usize, channel: usize, t: f64) -> f32 {
        use std::f64::consts::TAU;
        let s = match (channels, channel) {
            (1, _) => 0.4 * (TAU * 440.0 * t).sin() + 0.2 * (TAU * 1000.0 * t).sin(),
            (_, 0) => 0.4 * (TAU * 440.0 * t).sin(),
            _ => 0.3 * (TAU * 1000.0 * t).sin(),
        };
        s as f32
    }

    #[test]
    fn a_44_1_khz_file_comes_out_at_48_khz_with_its_length_scaled() {
        for f in fixtures().into_iter().filter(|f| f.rate == 44_100) {
            let sound = decode(f.name, f.bytes.to_vec()).unwrap();
            assert_eq!(sound.channels, f.channels);
            let frames = (f.frames as u64 * RATE as u64).div_ceil(44_100) as usize;
            assert_eq!(sound.frames(), frames, "{}", f.name);
            // The tones where they are, not shifted by the filter's delay;
            // the ends, where the 50 ms starts and stops, left out.
            let mut worst = 0.0f32;
            for at in 256..frames - 256 {
                for c in 0..f.channels {
                    let want = tone(f.channels, c, at as f64 / RATE as f64);
                    worst = worst.max((sound.samples[at * f.channels + c] - want).abs());
                }
            }
            // Vorbis is lossy: its tolerance is the codec's.
            let tolerance = if f.name.ends_with(".ogg") { 0.02 } else { 1e-3 };
            assert!(worst < tolerance, "{}: {worst} off the tones", f.name);
        }
    }

    #[test]
    fn a_clip_shorter_than_the_resamplers_block_keeps_its_scaled_length() {
        // 147 frames from 44.1 kHz are exactly 160 at 48 kHz.
        for frames in [1usize, 2, 50, 147, 148, 4410] {
            let sound = decode("audio/t.wav", wav_i16(44_100, 2, &vec![8192; frames * 2])).unwrap();
            let want = (frames as u64 * RATE as u64).div_ceil(44_100) as usize;
            assert_eq!((sound.channels, sound.frames()), (2, want), "{frames} frames");
            assert!(sound.samples.iter().all(|s| s.is_finite()), "{frames} frames");
        }
    }

    #[test]
    fn the_usual_rates_come_out_at_48_khz_aligned() {
        for rate in [
            8_000u32, 11_025, 16_000, 22_050, 24_000, 32_000, 88_200, 96_000, 176_400, 192_000,
        ] {
            let frames = rate as usize / 10;
            let samples: Vec<i16> = (0..frames)
                .map(|i| (tone(1, 0, i as f64 / rate as f64) * 32767.0).round() as i16)
                .collect();
            let sound = decode("audio/t.wav", wav_i16(rate, 1, &samples)).unwrap();
            let want = (frames as u64 * RATE as u64).div_ceil(rate as u64) as usize;
            assert_eq!(sound.frames(), want, "{rate} Hz");
            let worst = (256..want - 256)
                .map(|at| (sound.samples[at] - tone(1, 0, at as f64 / RATE as f64)).abs())
                .fold(0.0f32, f32::max);
            assert!(worst < 2e-3, "{rate} Hz: {worst} off the tones");
        }
    }
}
