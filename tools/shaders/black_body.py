#!/usr/bin/env python3
"""The coefficients of `blackBody` in client/skirmish/shaders/terrain_decals.glsl.

Planck's law seen by the CIE 1931 observer, in linear Rec. 709 at unit
luminance, fitted per channel by a cubic in 1000 / T. Needs numpy.
"""
import numpy as np

FIT = np.arange(1000.0, 4501.0, 10.0)  # kelvin
NM = np.arange(360.0, 831.0)


def lobe(a, mean, below, above):
    return a * np.exp(-0.5 * ((NM - mean) * np.where(NM < mean, below, above)) ** 2)


# Wyman, Sloan, Shirley, "Simple Analytic Approximations to the CIE XYZ Color
# Matching Functions", JCGT 2(2), 2013: the multi-lobe fit.
OBSERVER = np.array(
    [
        lobe(0.362, 442.0, 0.0624, 0.0374) + lobe(1.056, 599.8, 0.0264, 0.0323) + lobe(-0.065, 501.1, 0.0490, 0.0382),
        lobe(0.821, 568.8, 0.0213, 0.0247) + lobe(0.286, 530.9, 0.0613, 0.0322),
        lobe(1.217, 437.0, 0.0845, 0.0278) + lobe(0.681, 459.0, 0.0385, 0.0725),
    ]
)


def xyz(x, y):
    return np.array([x / y, 1.0, (1.0 - x - y) / y])


# Linear Rec. 709 from XYZ, from its primaries and D65.
PRIMARIES = np.array([xyz(0.64, 0.33), xyz(0.30, 0.60), xyz(0.15, 0.06)]).T
TO_RGB = np.linalg.inv(PRIMARIES * np.linalg.solve(PRIMARIES, xyz(0.3127, 0.3290)))


def colour(kelvin):
    radiance = NM**-5.0 / np.expm1(1.438777e7 / (NM * kelvin))
    v = OBSERVER @ radiance
    return TO_RGB @ (v / v[1])


exact = np.array([colour(t) for t in FIT])
m = 1000.0 / FIT
fit = np.round([np.polyfit(m, channel, 3, w=(FIT / 2500.0) ** 2) for channel in exact.T], 3)
for power, c in enumerate(fit.T[::-1]):
    print(f"m^{power}: vec3({c[0]:g}, {c[1]:g}, {c[2]:g})")
got = np.array([np.polyval(c, m) for c in fit]).T.clip(0.0)
error = np.abs(got - exact.clip(0.0)) / exact.max(1)[:, None]
print(f"largest error from 1500 K, of the brightest channel: {error[FIT >= 1500].max():.2%}")
