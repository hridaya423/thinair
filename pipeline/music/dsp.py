"""Shared DSP: file loading, f0 tracking, envelopes, filters."""

from math import gcd

import numpy as np
import soundfile as sf
from scipy import signal

SR = 48000


def load(path, mono=True):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1) if mono else x[:, :2]
    if sr != SR:
        g = gcd(sr, SR)
        x = signal.resample_poly(x, SR // g, sr // g, axis=0).astype(np.float32)
    return x


def db(a):
    return 20 * np.log10(np.maximum(np.abs(a), 1e-12))


def gain(decibels):
    return 10 ** (np.asarray(decibels) / 20)


def midi_hz(midi):
    return 440.0 * 2 ** ((np.asarray(midi) - 69) / 12)


def hz_midi(hz):
    return 69 + 12 * np.log2(np.maximum(hz, 1e-6) / 440.0)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + 1e-20))


def f0_track(x, fmin=60.0, fmax=1500.0, hop_s=0.01, sr=SR):
    """YIN. Returns (f0 in Hz, aperiodicity 0..1, frame rms) per hop; frame i is centred on i * hop."""
    y = signal.resample_poly(x, 1, 2) if sr == SR else x
    fs = sr // 2 if sr == SR else sr
    tau_max = int(fs / fmin) + 2
    tau_min = max(2, int(fs / fmax))
    w = max(2 * tau_max, int(0.025 * fs))
    hop = hop_s * fs
    n = int(len(y) / hop) + 1
    span = w + tau_max
    padded = np.concatenate([np.zeros(w // 2), y.astype(np.float64), np.zeros(span)])
    starts = np.round(np.arange(n) * hop).astype(int)
    nfft = 1 << int(np.ceil(np.log2(span + w)))
    f0 = np.zeros(n)
    ap = np.ones(n)
    level = np.zeros(n)
    for block in range(0, n, 512):
        s = starts[block:block + 512]
        frames = padded[s[:, None] + np.arange(span)[None, :]]
        head = frames[:, :w]
        corr = np.fft.irfft(np.conj(np.fft.rfft(head, nfft)) * np.fft.rfft(frames, nfft), nfft)[:, :tau_max]
        energy = np.cumsum(np.concatenate([np.zeros((len(s), 1)), frames**2], axis=1), axis=1)
        e_tau = energy[:, w:w + tau_max] - energy[:, :tau_max]
        d = np.maximum(e_tau[:, :1] + e_tau - 2 * corr, 0)
        norm = d[:, 1:] * np.arange(1, tau_max) / np.maximum(np.cumsum(d[:, 1:], axis=1), 1e-12)
        norm = np.concatenate([np.ones((len(s), 1)), norm], axis=1)
        for k in range(len(s)):
            row = norm[k]
            region = row[tau_min:tau_max - 1]
            below = np.flatnonzero(region < 0.12)
            if len(below):
                tau = tau_min + below[0]
                while tau + 1 < tau_max - 1 and row[tau + 1] < row[tau]:
                    tau += 1
            else:
                tau = tau_min + int(np.argmin(region))
            a, b, c = row[tau - 1], row[tau], row[tau + 1]
            curve = a - 2 * b + c
            shift = 0.5 * (a - c) / curve if curve > 1e-12 else 0.0
            f0[block + k] = fs / (tau + shift)
            ap[block + k] = b
            level[block + k] = np.sqrt(np.mean(head[k] ** 2))
    return f0, ap, level


def butter(x, freq, kind, order=2, axis=0):
    sos = signal.butter(order, freq, kind, fs=SR, output="sos")
    return signal.sosfilt(sos, x, axis=axis).astype(np.float32)


def peaking(x, freq, q, gain_db, axis=0):
    a = 10 ** (gain_db / 40)
    w = 2 * np.pi * freq / SR
    alpha = np.sin(w) / (2 * q)
    b = [1 + alpha * a, -2 * np.cos(w), 1 - alpha * a]
    den = [1 + alpha / a, -2 * np.cos(w), 1 - alpha / a]
    return signal.lfilter(np.array(b) / den[0], np.array(den) / den[0], x, axis=axis).astype(np.float32)


def shelf(x, freq, gain_db, high=True, axis=0):
    a = 10 ** (gain_db / 40)
    w = 2 * np.pi * freq / SR
    cos, alpha = np.cos(w), np.sin(w) / 2 * np.sqrt(2)
    s = 1 if high else -1
    b = [a * ((a + 1) + s * (a - 1) * cos + 2 * np.sqrt(a) * alpha),
         -2 * s * a * ((a - 1) + s * (a + 1) * cos),
         a * ((a + 1) + s * (a - 1) * cos - 2 * np.sqrt(a) * alpha)]
    den = [(a + 1) - s * (a - 1) * cos + 2 * np.sqrt(a) * alpha,
           2 * s * ((a - 1) - s * (a + 1) * cos),
           (a + 1) - s * (a - 1) * cos - 2 * np.sqrt(a) * alpha]
    return signal.lfilter(np.array(b) / den[0], np.array(den) / den[0], x, axis=axis).astype(np.float32)


def smooth_noise(rng, n, rate_hz):
    """Unit-variance random curve with movement slower than rate_hz, sampled at SR."""
    step = SR / max(rate_hz, 1e-3)
    knots = rng.standard_normal(int(n / step) + 4)
    pos = np.arange(n) / step
    i = pos.astype(int)
    t = pos - i
    t = t * t * (3 - 2 * t)
    return (knots[i] * (1 - t) + knots[i + 1] * t).astype(np.float32)


def fade(x, fade_in=0.005, fade_out=0.02):
    y = x.copy()
    a, b = min(int(fade_in * SR), len(y)), min(int(fade_out * SR), len(y))
    shape = (-1,) + (1,) * (y.ndim - 1)
    if a:
        y[:a] *= (np.sin(np.linspace(0, np.pi / 2, a)) ** 2).reshape(shape).astype(np.float32)
    if b:
        y[-b:] *= (np.cos(np.linspace(0, np.pi / 2, b)) ** 2).reshape(shape).astype(np.float32)
    return y


def filtered(x, loop, fn):
    """Run a causal filter; on a loop, warm it up on the loop's own tail so the seam stays continuous."""
    if not loop:
        return fn(x)
    warm = min(2 * SR, len(x))
    return fn(np.concatenate([x[-warm:], x]))[warm:]


def add_at(out, start, x, wrap):
    """Mix x into out at sample index start; wrap=True folds the overflow round the loop."""
    n = len(out)
    start = int(start)
    if not wrap:
        x = x[max(0, -start):max(0, n - start)]
        start = max(0, start)
    start %= n
    while len(x):
        k = min(n - start, len(x))
        out[start:start + k] += x[:k]
        x, start = x[k:], 0
