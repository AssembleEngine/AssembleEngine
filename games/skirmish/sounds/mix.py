#!/usr/bin/env python3
"""Skirmish's weapon sounds, mixed from recordings in the public domain (CC0;
SOURCES.md lists them with their pages).

Writes 48 kHz mono 16-bit WAV files into games/skirmish/content/audio/ from
the sources unpacked under the folder given. Needs numpy and ffmpeg.

    python3 games/skirmish/sounds/mix.py FOLDER
"""

import pathlib
import subprocess
import sys

import numpy as np

from make import RATE, write

# laser_bolts' three bolts (data/effects.json, their `delay`).
BOLTS = [0.0, 0.067, 0.133]


def load(name, start=0.0, seconds=None):
    """A source at 48 kHz mono, its peak 1, from `start` for `seconds`."""
    path = pathlib.Path(sys.argv[1]) / name
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"],
        check=True,
        capture_output=True,
    ).stdout
    x = np.frombuffer(raw, "<f4").astype(float)
    x = x[int(start * RATE) :]
    if seconds is not None:
        x = x[: int(seconds * RATE)]
    return x / np.max(np.abs(x))


def ease(x, attack, release):
    """Ramps over `attack` and `release` seconds."""
    x = x.copy()
    for n, part in ((int(attack * RATE), slice(None)), (int(release * RATE), slice(None, None, -1))):
        n = min(n, len(x))
        if n:
            x[part][:n] *= np.sin(np.linspace(0.0, np.pi / 2, n)) ** 2
    return x


def mix(*parts):
    """Each (gain, seconds in, sound), summed."""
    end = max(int(at * RATE) + len(x) for _, at, x in parts)
    out = np.zeros(end)
    for gain, at, x in parts:
        k = int(at * RATE)
        out[k : k + len(x)] += gain * x
    return out


def blaster(order):
    # One burst: three falling shots, each a little quieter.
    shots = [ease(load(f"kenney/Audio/laserSmall_00{k}.ogg"), 0.0, 0.05) for k in order]
    return mix(*[(g, at, x) for g, at, x in zip([1.0, 0.85, 0.75], BOLTS, shots)])


def laser(k):
    # The zap, its long quiet tail cut short.
    return ease(load(f"kenney/Audio/laserLarge_00{k}.ogg", seconds=0.45), 0.0, 0.25)


def rocket_launch(whoosh, start, kick):
    # A kick as it leaves the tube, then the motor going away.
    motor = ease(load(whoosh, start, 1.8), 0.03, 1.0)
    return mix((0.55, 0.0, ease(load(kick, seconds=0.4), 0.0, 0.35)), (0.9, 0.02, motor))


def rocket_hit(k):
    return ease(load(f"kenney/Audio/explosionCrunch_00{k}.ogg", seconds=1.2), 0.0, 0.8)


def beam():
    # A hum with a low tone under it, a seamless loop of about 4 s: what is
    # past its end fades out over its start, its length the one at which the
    # low tone meets itself in step (else it would dip there).
    low = 0.45 * load("kenney/Audio/spaceEngineSmall_000.ogg", 0.2, 4.7)
    x = 0.8 * load("sfx60/sfx_11a.ogg", 0.5, 4.7) + low
    over = RATE // 2
    n = max(range(4 * RATE, 4 * RATE + RATE // 20), key=lambda n: np.dot(low[:over], low[n : n + over]))
    up = np.linspace(0.0, 1.0, over)
    up = up / np.sqrt(up**2 + (1.0 - up) ** 2)
    tone = np.linspace(0.0, 1.0, over)
    high = x - low
    loop = x[:n].copy()
    loop[:over] = high[:over] * up + high[n : n + over] * up[::-1]
    loop[:over] += low[:over] * tone + low[n : n + over] * tone[::-1]
    return loop


def main():
    write("blaster.wav", blaster([0, 1, 0]), 0.7)
    write("blaster_b.wav", blaster([1, 0, 2]), 0.7)
    write("laser.wav", laser(0), 0.8)
    write("laser_b.wav", laser(1), 0.8)
    write("laser_c.wav", laser(3), 0.8)
    write("laser_hit.wav", ease(load("sfx60/sfx_09a.ogg"), 0.0, 0.03), 0.6)
    write("laser_hit_b.wav", ease(load("sfx60/sfx_09b.ogg"), 0.0, 0.03), 0.6)
    write("beam.wav", beam(), 0.6, looped=True)
    write("rocket.wav", rocket_launch("missile/missile.wav", 0.35, "kenney/Audio/explosionCrunch_000.ogg"), 0.8)
    write("rocket_b.wav", rocket_launch("sfx60/sfx_06.ogg", 0.1, "kenney/Audio/explosionCrunch_000.ogg"), 0.8)
    write("rocket_hit.wav", rocket_hit(2), 0.85)
    write("rocket_hit_b.wav", rocket_hit(4), 0.85)


if __name__ == "__main__":
    main()
