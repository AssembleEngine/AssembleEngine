#!/usr/bin/env python3
"""Skirmish's placeholder sounds, synthesised: no recording and no one
else's work, so they carry no licence terms. Not tuned by ear.

Writes 48 kHz mono 16-bit WAV files into games/skirmish/content/audio/
(the paths in audio/sounds.json). The same numpy (a seeded PCG64) gives the
same bytes. hum.wav and rumble.wav are seamless loops (no fade at their ends). click.wav,
shot.wav and explosion.wav came earlier from ffmpeg (docs/PLAN.md § Sound,
steps 1 and 3) and are not made here.

    python3 games/skirmish/sounds/make.py
"""

import pathlib
import wave

import numpy as np

RATE = 48_000
OUT = pathlib.Path(__file__).resolve().parent.parent / "content" / "audio"


def t(seconds):
    return np.arange(int(round(seconds * RATE))) / RATE


def noise(n, seed):
    return np.random.default_rng(seed).uniform(-1.0, 1.0, n)


def one_pole(x, fc, high=False):
    """A one-pole low-pass at fc Hz (or the high-pass left over)."""
    a = 1.0 - np.exp(-2.0 * np.pi * fc / RATE)
    y = np.empty_like(x)
    s = 0.0
    for i, v in enumerate(x):
        s += a * (v - s)
        y[i] = s
    return x - y if high else y


def fade(x, seconds=0.004):
    """Short ramps at both ends so nothing starts or stops on a step."""
    n = min(len(x) // 2, int(seconds * RATE))
    ramp = np.linspace(0.0, 1.0, n)
    x = x.copy()
    x[:n] *= ramp
    x[-n:] *= ramp[::-1]
    return x


def write(name, x, peak, looped=False):
    """A loop (`looped`) keeps its ends as they are: it plays on from its
    last sample into its first."""
    if not looped:
        x = fade(x)
    x = x / np.max(np.abs(x)) * peak
    pcm = np.round(np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(OUT / name), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


def shot_b():
    # A sharper, higher variant of shot.wav: a noise crack and a 190 Hz
    # thump.
    s = t(0.22)
    crack = noise(len(s), 11) * np.exp(-s * 45.0)
    thump = np.sin(2 * np.pi * 190.0 * s) * np.exp(-s * 34.0)
    return one_pole(0.5 * crack + 0.4 * thump, 110.0, high=True)


def impact(seed, partials):
    # A hit on metal: a noise tick, a few inharmonic partials ringing
    # out over about 0.2 s, and a low thud under them (95 Hz falling to
    # 60) so a far hit, its highs taken by the air, is still heard.
    s = t(0.35)
    tick = noise(len(s), seed) * np.exp(-s * 90.0)
    ring = sum(a * np.sin(2 * np.pi * f * s) * np.exp(-s * d) for f, a, d in partials)
    f = 60.0 + 35.0 * np.exp(-s * 12.0)
    thud = np.sin(2 * np.pi * np.cumsum(f) / RATE) * np.exp(-s * 16.0)
    return 0.6 * tick + 0.5 * ring + 0.7 * thud


def wreck_smoke():
    # A burning wreck: low rumbling noise with sparse crackles.
    s = t(1.0)
    n = len(s)
    rumble = one_pole(noise(n, 31), 400.0) * 3.0
    rng = np.random.default_rng(32)
    crackle = np.zeros(n)
    for at in rng.integers(0, n - 480, 26):
        k = np.arange(480)
        crackle[at : at + 480] += rng.uniform(0.3, 1.0) * rng.uniform(-1, 1, 480) * np.exp(-k / 40.0)
    env = np.minimum(1.0, s / 0.15) * np.minimum(1.0, (1.0 - s) / 0.4)
    return (0.6 * rumble + 0.5 * crackle) * env


def water_hit():
    # A splash: a low thump, then band-limited noise falling over 0.5 s.
    s = t(0.8)
    thump = np.sin(2 * np.pi * 70.0 * s) * np.exp(-s * 18.0)
    wash = one_pole(one_pole(noise(len(s), 41), 2500.0), 250.0, high=True)
    wash *= np.minimum(1.0, s / 0.03) * np.exp(-s * 5.0)
    return 0.5 * thump + 1.2 * wash


def select():
    # Two soft blips, 880 then 1320 Hz.
    s = t(0.05)
    blip = lambda f: np.sin(2 * np.pi * f * s) * np.exp(-s * 60.0)
    return np.concatenate([blip(880.0), blip(1320.0)])


def order():
    # A short rising chirp, 600 to 950 Hz.
    s = t(0.12)
    f = 600.0 + (950.0 - 600.0) * s / s[-1]
    phase = 2 * np.pi * np.cumsum(f) / RATE
    return np.sin(phase) * np.exp(-s * 18.0)


def hum():
    # A unit's movement hum, a seamless 2 s loop: a 50 Hz drone with its
    # second to fourth harmonics, swelling 3 times a loop, over low noise
    # shaped in the frequency domain (so it wraps too). Every partial and
    # the swell make whole periods in the loop, so its last sample runs
    # on into its first.
    s = t(2.0)
    n = len(s)
    partials = [(50.0, 1.0, 0.0), (100.0, 0.5, 0.7), (150.0, 0.3, 1.9), (200.0, 0.15, 2.6)]
    drone = sum(a * np.sin(2 * np.pi * f * s + ph) for f, a, ph in partials)
    drone *= 1.0 + 0.2 * np.sin(2 * np.pi * 1.5 * s)
    spectrum = np.fft.rfft(noise(n, 51))
    f = np.fft.rfftfreq(n, 1.0 / RATE)
    spectrum *= (f > 60.0) / (1.0 + (f / 400.0) ** 4)
    rumble = np.fft.irfft(spectrum, n)
    rumble /= np.max(np.abs(rumble))
    return drone + 0.5 * rumble


def rumble():
    # A battle far off, a seamless 4 s loop: low noise (30 to 250 Hz,
    # falling toward the top, shaped in the frequency domain so it wraps)
    # swelling with three slow sines of whole periods in the loop, and
    # six distant thuds (55 Hz falling to 35, each placed by a roll, so
    # one near the end runs on into the start).
    s = t(4.0)
    n = len(s)
    spectrum = np.fft.rfft(noise(n, 61))
    f = np.fft.rfftfreq(n, 1.0 / RATE)
    spectrum *= (f > 30.0) / (1.0 + (f / 90.0) ** 2) / (1.0 + (f / 250.0) ** 6)
    bed = np.fft.irfft(spectrum, n)
    bed /= np.max(np.abs(bed))
    swell = 1.0 + 0.25 * np.sin(2 * np.pi * 0.25 * s) + 0.15 * np.sin(2 * np.pi * 0.75 * s + 1.3)
    swell += 0.1 * np.sin(2 * np.pi * 1.25 * s + 0.4)
    thuds = np.zeros(n)
    k = t(1.2)
    fk = 35.0 + 20.0 * np.exp(-k * 6.0)
    thud = np.sin(2 * np.pi * np.cumsum(fk) / RATE) * np.exp(-k * 4.0) * np.minimum(1.0, k / 0.01)
    rng = np.random.default_rng(62)
    for at, a in zip(rng.integers(0, n, 6), rng.uniform(0.4, 1.0, 6)):
        one = np.zeros(n)
        one[: len(thud)] = a * thud
        thuds += np.roll(one, at)
    return 0.7 * bed * swell + 0.6 * thuds


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    write("shot_b.wav", shot_b(), 0.8)
    write("impact.wav", impact(21, [(1130.0, 1.0, 22.0), (2710.0, 0.6, 30.0), (4390.0, 0.4, 40.0)]), 0.8)
    write("impact_b.wav", impact(22, [(940.0, 1.0, 20.0), (2330.0, 0.7, 28.0), (3870.0, 0.4, 36.0)]), 0.8)
    write("wreck_smoke.wav", wreck_smoke(), 0.6)
    write("water_hit.wav", water_hit(), 0.8)
    write("select.wav", select(), 0.5)
    write("order.wav", order(), 0.5)
    write("hum.wav", hum(), 0.5, looped=True)
    write("rumble.wav", rumble(), 0.7, looped=True)


if __name__ == "__main__":
    main()
