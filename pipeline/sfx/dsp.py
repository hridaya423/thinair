"""Small signal helpers on float arrays of shape (n, 2) or (n,) at 48 kHz."""
import subprocess
from fractions import Fraction

import numpy as np
from scipy import ndimage, signal

from paths import RATE


def load(path, channels=2):
    raw = subprocess.run(
        ["ffmpeg", "-v", "quiet", "-i", str(path), "-ac", str(channels), "-ar", str(RATE), "-f", "f32le", "-"],
        stdout=subprocess.PIPE, check=False).stdout
    x = np.frombuffer(raw, np.float32).copy()
    return x if channels == 1 else x.reshape(-1, channels)


def mono(x):
    return x if x.ndim == 1 else x.mean(axis=1)


def db(v):
    return 20 * np.log10(np.maximum(v, 1e-9))


def levels(x, seconds):
    """RMS level in dB of consecutive frames."""
    n = int(seconds * RATE)
    m = mono(x)
    frames = m[: len(m) // n * n].reshape(-1, n)
    return db(np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-18))


def band(x, lo=None, hi=None, order=4):
    """Zero-phase Butterworth high-, low- or band-pass."""
    kind, freq = (("bandpass", (lo, hi)) if lo and hi else ("highpass", lo) if lo else ("lowpass", hi))
    sos = signal.butter(order, freq, kind, fs=RATE, output="sos")
    return signal.sosfiltfilt(sos, x, axis=0).astype(np.float32)


def envelope(x, ms=5.0):
    n = max(1, int(RATE * ms / 1000))
    return np.sqrt(np.maximum(ndimage.uniform_filter1d(mono(x).astype(np.float64) ** 2, n), 0) + 1e-18)


def events(x, max_len, min_gap=0.15, rise_db=15.0, fall_db=35.0):
    """(start, end, peak_db, snr_db) sample spans of the separate sounds in a recording, loudest first."""
    env = db(envelope(x))[::48]
    floor = np.percentile(env, 10)
    top = env.max()
    active = env > max(floor + rise_db, top - 30)
    out, i, n = [], 0, len(env)
    while i < n:
        if not active[i]:
            i += 1
            continue
        j = i
        peak = env[i]
        quiet = 0
        while j < n and j - i < max_len * 1000:
            peak = max(peak, env[j])
            quiet = quiet + 1 if env[j] < max(peak - fall_db, floor + 4) else 0
            if quiet > min_gap * 1000:
                break
            j += 1
        start = i
        while start > 0 and i - start < 150 and env[start - 1] > max(peak - 40, floor + 3):
            start -= 1
        start = max(0, start - 4)
        out.append((start * 48, min(j * 48, len(x)), float(peak), float(peak - floor)))
        i = j + int(min_gap * 500)
        while i < n and active[i] and env[i] > peak - 12:
            i += 1
    return sorted(out, key=lambda e: -(e[2] + 0.5 * e[3]))


def steady_windows(x, seconds, count=3, hop=1.0, skip=0.0):
    """Start samples of the most even windows (no bumps, clicks or dropouts), best first."""
    lv = levels(x, 0.05)
    size = int(seconds / 0.05)
    step = max(1, int(hop / 0.05))
    first = int(skip / 0.05)
    typical = np.median(lv)
    scored = []
    for i in range(first, max(first + 1, len(lv) - size + 1), step):
        w = lv[i:i + size]
        if len(w) < size * 0.9:
            continue
        cost = np.std(w) + 0.6 * max(0, w.max() - np.median(w) - 6) + 0.6 * max(0, typical - np.median(w) - 6)
        scored.append((cost, i))
    picked = []
    for _, i in sorted(scored):
        if all(abs(i - j) >= size * 0.7 for j in picked):
            picked.append(i)
        if len(picked) == count:
            break
    return [int(i * 0.05 * RATE) for i in picked]


def resample(x, rate):
    """Play `x` `rate` times faster (pitch and length together)."""
    if rate == 1:
        return x
    up, down = Fraction(1 / rate).limit_denominator(200).as_integer_ratio()
    return signal.resample_poly(x, up, down, axis=0).astype(np.float32)


def denoise(x, amount, floor_db=-18.0):
    """Spectral gate against the steady noise of the recording (its quietest tenth, per bin)."""
    if not amount:
        return x
    if x.ndim == 2:
        return np.stack([denoise(c, amount, floor_db) for c in x.T], axis=1)
    _, _, spec = signal.stft(x, RATE, nperseg=2048, noverlap=1536)
    power = np.abs(spec) ** 2
    noise = np.percentile(power, 12, axis=-1, keepdims=True) * 2.0
    gain = np.sqrt(np.clip(1 - amount * noise / (power + 1e-20), 10 ** (floor_db / 10), 1))
    _, y = signal.istft(spec * ndimage.uniform_filter(gain, size=(3, 5)), RATE, nperseg=2048, noverlap=1536)
    return y[: len(x)].astype(np.float32)


def calm(x, above):
    """Spectral repair of stray chirps and ticks: above `above` Hz no bin may stand far over its half-second median."""
    if not above:
        return x
    if x.ndim == 2:
        return np.stack([calm(c, above) for c in x.T], axis=1)
    f, _, spec = signal.stft(x, RATE, nperseg=1024, noverlap=768)
    size = np.abs(spec)
    usual = ndimage.median_filter(size, size=(1, 95))
    gain = np.where(f[:, None] >= above, np.minimum(1.0, 3.0 * usual / (size + 1e-12)), 1.0)
    _, y = signal.istft(spec * gain, RATE, nperseg=1024, noverlap=768)
    return y[: len(x)].astype(np.float32)


def fade(x, fade_in, fade_out):
    y = x.copy()
    for seconds, edge in ((fade_in, slice(None)), (fade_out, slice(None, None, -1))):
        n = min(len(y), int(seconds * RATE))
        if n:
            ramp = np.sin(np.linspace(0, np.pi / 2, n)) ** 2
            view = y[edge]
            view[:n] *= ramp.reshape((-1,) + (1,) * (y.ndim - 1))
    return y


def seamless(x, length, overlap):
    """Fold the `overlap` that follows the loop back over its head, so the last sample runs into the first."""
    n, o = int(length * RATE), int(overlap * RATE)
    out = x[:n].copy()
    theta = np.linspace(0, np.pi / 2, o, endpoint=False).reshape((-1,) + (1,) * (x.ndim - 1))
    tail = x[n:n + o]
    a, b = mono(out[:o]), mono(tail)
    corr = float(np.clip(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12), 0, 1))
    up, down = np.sin(theta), np.cos(theta)
    out[:o] = (out[:o] * up + tail * down) / np.sqrt(1 + corr * 2 * up * down)
    return out.astype(np.float32)


def level_out(x, strength, window=1.5):
    """Flatten slow swells of a looped bed; circular, so the seam survives."""
    if not strength:
        return x
    n = int(window * RATE)
    power = ndimage.uniform_filter1d(mono(x).astype(np.float64) ** 2, n, mode="wrap")
    gain = (np.median(power) / (power + 1e-18)) ** (strength / 2)
    gain = np.clip(gain, 0.4, 2.5)
    return (x * gain.reshape((-1,) + (1,) * (x.ndim - 1))).astype(np.float32)


K_WEIGHT = (([1.53512485958697, -2.69169618940638, 1.19839281085285], [1.0, -1.69065929318241, 0.73248077421585]),
            ([1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621]))


def _blocks(x, hop):
    y = x.reshape(len(x), -1).astype(np.float64)
    for b, a in K_WEIGHT:
        y = signal.lfilter(b, a, y, axis=0)
    size = int(0.4 * RATE)
    total = np.concatenate([[0], np.cumsum(np.sum(y ** 2, axis=1))])
    starts = np.arange(0, max(1, len(y) - size + 1), int(hop * RATE))
    return (total[np.minimum(starts + size, len(y))] - total[starts]) / size


def loudness_integrated(x):
    """BS.1770 gated loudness. The buffer is read twice over so that a loop is measured as it plays."""
    p = _blocks(np.concatenate([x, x]), 0.1)
    p = p[p > 10 ** ((-70 + 0.691) / 10)]
    p = p[p > 0.1 * p.mean()]
    return float(-0.691 + 10 * np.log10(p.mean() + 1e-20))


def loudness_momentary_max(x):
    """Loudest 400 ms, the usual measure of how heavy a one-shot feels."""
    pad = np.zeros((int(0.4 * RATE),) + x.shape[1:], np.float32)
    return float(-0.691 + 10 * np.log10(_blocks(np.concatenate([pad, x, pad]), 0.01).max() + 1e-20))


def true_peak(x):
    return float(db(np.abs(signal.resample_poly(x, 4, 1, axis=0)).max()))


def limit(x, ceiling_db, wrap):
    """Look-ahead peak limiter on the 4x oversampled signal. `wrap` keeps a loop continuous."""
    over = np.abs(signal.resample_poly(x, 4, 1, axis=0)).reshape(len(x), 4, -1).max(axis=(1, 2))
    need = np.minimum(1.0, 10 ** (ceiling_db / 20) / (over + 1e-12))
    if need.min() >= 1:
        return x
    mode = "wrap" if wrap else "nearest"
    held = ndimage.minimum_filter1d(need, 241, mode=mode)
    gain = np.minimum(need, ndimage.uniform_filter1d(held, 241, mode=mode))
    return (x * gain.reshape((-1,) + (1,) * (x.ndim - 1))).astype(np.float32)
