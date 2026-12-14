"""Synchronized grill Foley and low-frequency accents. Times are on the 48 fps picture edit."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from functools import lru_cache
from math import pi

import numpy as np
import scipy.signal as sg
import soundfile as sf

F = 48000
DURATION = 30
N = F * DURATION
FPS = 48

rng = np.random.default_rng(67431)


def sec(n):
    return np.arange(round(F * n)) / F


def sin(ph):
    return np.sin(2 * pi * ph)


def phase(freq):
    return np.cumsum(freq) / F


def filt(a, band, kind="lowpass", order=2):
    if isinstance(band, tuple):
        kind = "bandpass"
    return sg.sosfilt(sg.butter(order, band, fs=F, btype=kind, output="sos"), a, axis=0)


def hp(a, f):
    return filt(a, f, "highpass")


def rms(x):
    return np.sqrt(np.mean(x * x) + 1.0e-12)


def normal(a):
    return a / (np.max(np.abs(a)) + 1.0e-9)


def pink(n, band):
    c = filt(rng.standard_normal(n), band)
    return c / rms(c)


def sw(t, a, b):
    return np.clip((t - a) / (b - a), 0, 1) ** 2 * (3.0 - 2.0 * np.clip((t - a) / (b - a), 0, 1))


def env(t, A=0.0002, D=0.12, R=0.017):
    return sw(t, 0, A) * np.exp(-t / D) * sw(t, t[-1], t[-1] - R)


D, FX, TOP = [np.zeros((N, 2), np.float64) for _ in range(3)]


def put(buf, t, a, g=1.0, pan=0.0, echo=0.0, fall=0.0):
    if a.ndim == 1:
        a = np.column_stack((a, a))
    a = a * g * np.sqrt([1 - pan, 1 + pan])
    start = int(round(t * F))
    b = max(0, -start)
    hi = min(len(a), N - start)
    if hi > b:
        buf[start + b : start + hi] += a[b:hi]
    if echo > 0.0:
        for i in range(1, 4):
            q = start + int((echo * i) * F)
            lo = max(0, -q)
            hi = min(len(a), N - q)
            if hi > lo:
                buf[q + lo : q + hi] += (a[lo:hi, ::-1] if i % 2 else a[lo:hi]) * (fall**i)


def swoosh(at, dur, g, pitch=1.0, pan=0.7, tail=0.27):
    t = sec(dur)
    cen = 0.68 * dur
    v = np.where(t < cen, (t / cen) ** 2.8, np.exp(-(t - cen) / (dur * tail)))
    v *= sw(t, 0, 0.05) * sw(t, dur, 0.88 * dur)
    wo = pink(len(t), (201 * pitch, 911 * pitch))
    hi = pink(len(t), (786 * pitch, 4440 * pitch))
    lo = pink(len(t), (77, 363))
    sound = (0.52 * wo + 0.31 * hi * v + 0.49 * lo) * v
    ster = pan * np.tanh((t - cen) / (0.19 * dur))
    put(FX, at - cen, sound[:, None] * np.sqrt(np.column_stack((1.0 - ster, 1.0 + ster))), 0.178 * g)


def subdrop(at, gg):
    t = sec(0.82)
    p = phase(33.0 + 62.0 * np.exp(-t / 0.105))
    y = sin(p) + 0.2 * sin(2 * p)
    put(D, at, y * env(t, 0.003, 0.306, 0.121), gg * 0.26)


@lru_cache(maxsize=16)
def asset(id, speed):
    x, sr = sf.read("local/sources/" + str(id) + ".wav", always_2d=True)
    ratio = F / (speed * sr)
    return sg.resample_poly(x, int(round(ratio * 500)), 500, axis=0)


def live(
    buf, id, time, start, dur, g, speed=1.0, pan=0.0, fade=0.009, out=0.048, limit=None, reverse=False
):
    a = asset(id, speed)
    i = round(start * F / speed)
    a = a[i : i + round(dur * F)].copy()
    if not len(a):
        return
    if limit:
        a = filt(a, limit)
    if reverse:
        a = a[::-1]
    t = np.arange(len(a)) / F
    a *= sw(t, 0, fade)[:, None] * sw(t, t[-1], t[-1] - out)[:, None]
    put(buf, time, normal(a), g, pan)


def pat(at, g, pan):
    t = sec(0.067)
    freq = rng.uniform(1070, 4890)
    w = sin(phase(freq * (0.9 + 0.39 * np.exp(-t / 0.002)))) + 0.68 * pink(len(t), (3610, 11520))
    put(TOP, at, w * env(t, 0.00012, 0.006), g, pan)


def atf(f):
    return f / FPS


def grain(at, dur, g, pan=0):
    t = sec(dur)
    n = pink(len(t), (1302, 10234))
    m = pink(len(t), (305, 2360))
    put(TOP, at, (0.63 * n + 0.43 * m) * env(t, 0.004, dur * 0.45, 0.05), 0.112 * g, pan)


def reverberate(x, dur=0.82):
    t = sec(dur)
    ir = np.zeros((len(t), 2))
    for side in range(2):
        noise = pink(len(t), (310, 6130)) * sw(t, 0, 0.027) * np.exp(-t / (dur * 0.215))
        for u in [0.012, 0.024, 0.035, 0.053, 0.077, 0.105, 0.139]:
            noise[int(F * u * rng.uniform(0.94, 1.08))] += rng.uniform(-1, 1) * 17
        ir[:, side] = noise / np.sqrt(np.sum(noise**2))
    return np.column_stack([sg.fftconvolve(x[:, i], ir[:, i])[:N] for i in range(2)])


# Short board and knife contacts.
def impact_meat(f, g, pan):
    t = sec(0.175)
    v = sin(phase(rng.uniform(105, 172) * (1.0 + 0.931 * np.exp(-t / 0.017)))) * env(t, 0.00152, 0.053)
    v += 0.83 * pink(len(t), (114, 1355)) * env(t, 0.00051, 0.0174)
    v += 0.27 * pink(len(t), (2511, 7610)) * env(t, 0.00032, 0.021)
    put(FX, f / 48, np.tanh(v), g * 0.241, pan)
    pat(f / 48 + 0.016, 0.028 * g, pan)


def peel(f, d, g=1.0, pan=-0.09):
    t = sec(d)
    a = pink(len(t), (319, 2460))
    b = pink(len(t), (846, 7600))
    mod = pink(len(t), (13, 41))
    v = (0.64 * a + 0.41 * b) * (0.47 + 0.32 * mod + 0.12 * sg.sawtooth(2 * pi * t * 51.0))
    put(FX, f / 48, v * sw(t, 0.0, 0.029) * sw(t, d, d - 0.061), 0.101 * g, pan)
    for j in range(int(d * 46)):
        start = f / 48 + rng.uniform(0.0, d)
        z = sec(rng.uniform(0.018, 0.063))
        a = pink(len(z), (750, 6720)) * env(z, 0.00028, rng.uniform(0.0023, 0.0076), 0.012)
        put(FX, start, a, rng.uniform(0.009, 0.047) * g, pan + rng.uniform(-0.16, 0.16))
