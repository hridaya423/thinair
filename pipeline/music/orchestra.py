"""Orchestral sample player over VSCO 2 CE, VCSL and the Karoryfer/bigcat cello (all CC0)."""

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import ndimage

import dsp
from dsp import SR

VSCO = "VSCO-2-CE"
VCSL = "VCSL"
CELLO = "karoryfer-bigcat.cello/Samples"
MEMBRANE = f"{VCSL}/Membranophones/Struck Membranophones"
IDIO = f"{VCSL}/Idiophones"

# name: (folder, filename pattern, sustained)
INSTRUMENTS = {
    "violins": (f"{VSCO}/Strings/Violin Section/susVib", r".*", True),
    "violas": (f"{VSCO}/Strings/Viola Section/susvib", r".*", True),
    "celli": (f"{VSCO}/Strings/Cello Section/susvib", r".*", True),
    "basses": (f"{VSCO}/Strings/Solo Contrabass/SusNV", r".*", True),
    "violins_spic": (f"{VSCO}/Strings/Violin Section/Spic", r".*", False),
    "violas_spic": (f"{VSCO}/Strings/Viola Section/spic", r".*", False),
    "celli_spic": (f"{VSCO}/Strings/Cello Section/spic", r".*", False),
    "celli_pizz": (f"{VSCO}/Strings/Cello Section/pizzT", r".*", False),
    "basses_pizz": (f"{VSCO}/Strings/Solo Contrabass/Pizz", r".*", False),
    "horn": (f"{VSCO}/Brass/F Horn/sus", r".*", True),
    "tuba": (f"{VSCO}/Brass/Tuba/sus", r".*", True),
    "trombone": (f"{VSCO}/Brass/Tenor Trombone/sus", r".*", True),
    "solo_violin": (f"{VSCO}/Strings/Solo Violin/Arco Vib", r".*", True),
    "harp": (f"{VCSL}/Chordophones/Composite Chordophones/Concert Harp", r".*", False),
    "piano": (f"{VCSL}/Chordophones/Zithers/Upright Piano, Knight/Sustains", r".*", False),
    "glock": (f"{IDIO}/Struck Idiophones/Glockenspiel", r".*", False),
    "bells": (f"{IDIO}/Struck Idiophones/Tubular Bells 1", r".*", False),
    "glass": (f"{IDIO}/Friction Idiophones/Wine Glasses/Sustains", r".*", True),
    "solo_cello": (f"{CELLO}/sus", r".*", True),
}
UNPITCHED = {
    "frame_hit": (f"{MEMBRANE}/Frame Drum", r"HDrumL_Hit_.*"),
    "frame_muted": (f"{MEMBRANE}/Frame Drum", r"HDrumL_HitMuted_.*"),
    "frame_small": (f"{MEMBRANE}/Frame Drum", r"HDrumS_Hit(Muted)?_.*"),
    "drum_deep": (f"{MEMBRANE}/Bass Drum 2", r"bassdrum_hit_(mf|mp)\d.*"),
    "drum_soft": (f"{MEMBRANE}/Bass Drum 2", r"bassdrum_hit_(pp|mp)\d.*"),
    "key_noise": (f"{VCSL}/Chordophones/Zithers/Upright Piano, Knight/Releases", r".*"),
}

NAME = re.compile(r"(?:^|_)([A-Ga-g]#?)(-?\d)(?=_|\.|$)")
STEPS = {"C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5, "F#": 6, "G": 7, "G#": 8, "A": 9, "A#": 10, "B": 11}
LAYER = {"v1": 0, "v2": 1, "v3": 2, "v4": 3, "vl1": 0, "vl2": 1, "pp": 0, "p": 0, "mp": 1, "mf": 1, "f": 2,
         "ff": 3, "fff": 3, "soft": 0, "medium": 1, "loud": 2}


def layer_of(stem):
    for token in re.split(r"[_.]", stem):
        key = re.sub(r"\d+$", "", token) if token[:1] in "pmf" else token
        if key in LAYER:
            return LAYER[key]
    return 1


def trim_onset(x, floor_db=-42):
    env = np.abs(x).max(axis=1) if x.ndim == 2 else np.abs(x)
    above = np.flatnonzero(env > env.max() * dsp.gain(floor_db))
    start = max(0, above[0] - int(0.004 * SR)) if len(above) else 0
    return x[start:]


def attack_time(x):
    """Seconds from the start of a trimmed sample to the moment it is heard to begin (half its early peak)."""
    env = ndimage.uniform_filter1d(np.abs(x[:int(0.3 * SR)]).max(axis=1), int(0.004 * SR))
    return float(np.argmax(env >= 0.5 * env.max()) / SR)


def detect_midi(x, sustained, named):
    mono = x.mean(axis=1)
    lo, hi = (int(0.4 * SR), int(2.4 * SR)) if sustained else (int(0.03 * SR), int(0.6 * SR))
    part = mono[lo:hi] if len(mono) > lo + SR // 4 else mono
    expected = dsp.midi_hz(named)
    f0, ap, level = dsp.f0_track(part, fmin=max(27.0, expected / 5), fmax=min(4500.0, expected * 6))
    good = (ap < 0.25) & (level > level.max() * 0.2)
    if good.sum() < 5:
        return None
    return float(np.median(dsp.hz_midi(f0[good])))


class Orchestra:
    def __init__(self, source):
        self.source = Path(source)
        self.turn = {}

    def files(self, folder, pattern):
        found = sorted(p for p in (self.source / folder).rglob("*.wav") if re.fullmatch(pattern, p.name))
        if not found:
            raise FileNotFoundError(f"no samples match {folder}/{pattern}")
        return found

    @lru_cache(maxsize=None)
    def index(self, name):
        folder, pattern, sustained = INSTRUMENTS[name]
        rows = []
        for path in self.files(folder, pattern):
            m = NAME.search(path.stem)
            if not m:
                continue
            key = STEPS[m[1].upper()] + 12 * (int(m[2]) + 1)
            x = trim_onset(dsp.load(path, mono=False))
            if x.shape[1] == 1:
                x = np.repeat(x, 2, axis=1)
            rows.append({"path": path, "named": key, "audio": x, "layer": layer_of(path.stem),
                         "heard": detect_midi(x, sustained, key)})
        offsets = [round((r["heard"] - r["named"]) / 12) * 12 for r in rows
                   if r["heard"] is not None and abs((r["heard"] - r["named"] + 6) % 12 - 6) < 0.7]
        offset = int(np.median(offsets)) if offsets else 0
        for r in rows:
            expected = r["named"] + offset
            fine = None if r["heard"] is None else (r["heard"] - expected + 6) % 12 - 6
            r["midi"] = expected + (fine if fine is not None and abs(fine) < 0.6 else 0.0)
            level = dsp.rms(r["audio"][:SR * 2])
            r["audio"] = r["audio"] * (0.1 / max(level, 1e-4))
            r["attack"] = attack_time(r["audio"])
        return rows

    @lru_cache(maxsize=None)
    def hits(self, name):
        folder, pattern = UNPITCHED[name]
        hits = []
        for path in self.files(folder, pattern):
            x = trim_onset(dsp.load(path, mono=False), -36)
            if x.shape[1] == 1:
                x = np.repeat(x, 2, axis=1)
            hits.append(x * (0.5 / np.abs(x).max()))
        return hits

    def round_robin(self, name, items):
        i = self.turn.get(name, 0)
        self.turn[name] = i + 1
        return items[i % len(items)]

    def pick(self, name, midi, layer):
        rows = self.index(name)
        nearest = min(abs(r["midi"] - midi) for r in rows)
        close = [r for r in rows if abs(r["midi"] - midi) <= nearest + 0.5]
        best = min(abs(r["layer"] - layer) for r in close)
        return self.round_robin((name, round(midi), layer), [r for r in close if abs(r["layer"] - layer) == best])

    def note(self, name, midi, seconds, layer=1, attack=0.01, release=0.3, cents=0.0):
        """Stereo note, about `seconds` long plus its release. `cents` is a detune, or a curve over the note."""
        row = self.pick(name, midi, layer)
        self.last_attack = row["attack"]
        length = int((seconds + release) * SR)
        curve = np.broadcast_to(np.asarray(cents, dtype=np.float64), (length,)) if np.ndim(cents) == 0 else cents
        ratio = 2 ** ((midi - row["midi"] + curve[:length] / 100) / 12)
        source = row["audio"]
        if INSTRUMENTS[name][2]:
            source = loop_to(source, int(ratio.sum()) + 8)
        out = resample(source, ratio)
        return envelope(out, attack, seconds)

    def hit(self, name, semitones=0.0):
        x = self.round_robin(name, self.hits(name))
        if not semitones:
            return x
        return resample(x, np.full(int(len(x) / 2 ** (semitones / 12)), 2 ** (semitones / 12)))


def resample(x, ratio):
    """Cubic Hermite read of x; ratio[n] is how many input samples output sample n advances."""
    pos = 1 + np.cumsum(ratio) - ratio[0]
    pos = pos[pos < len(x) - 2]
    i = pos.astype(int)
    t = (pos - i).astype(np.float32)[:, None]
    xm, x0, x1, x2 = x[i - 1], x[i], x[i + 1], x[i + 2]
    c1 = 0.5 * (x1 - xm)
    c2 = xm - 2.5 * x0 + 2 * x1 - 0.5 * x2
    c3 = 0.5 * (x2 - xm) + 1.5 * (x0 - x1)
    return ((c3 * t + c2) * t + c1) * t + x0


def loop_to(x, length, crossfade=0.3):
    """Extend a sustain by repeating its steady middle with phase-matched equal-power joins."""
    if len(x) >= length:
        return x[:length]
    n = min(int(crossfade * SR), len(x) // 8)
    a, b = int(len(x) * 0.3), int(len(x) * 0.82)
    out = x[:b].copy()
    probe = 2048
    ramp = np.sin(np.linspace(0, np.pi / 2, n))[:, None].astype(np.float32)
    while len(out) < length:
        tail = out[-n:][:probe].mean(axis=1)
        region = x[a:a + min(int(0.25 * SR), b - a - n - probe)].mean(axis=1)
        match = np.correlate(np.concatenate([region, x[a + len(region):a + len(region) + probe].mean(axis=1)]), tail, "valid")
        norm = np.sqrt(np.convolve(x[a:a + len(match) + probe - 1].mean(axis=1) ** 2, np.ones(probe), "valid")[:len(match)])
        start = a + int(np.argmax(match / (norm + 1e-9)))
        segment = x[start:b]
        out[-n:] = out[-n:] * ramp[::-1] + segment[:n] * ramp
        out = np.concatenate([out, segment[n:]])
    return out[:length]


def envelope(x, attack, seconds):
    y = x.copy()
    n = len(y)
    a = min(int(attack * SR), n)
    if a:
        y[:a] *= (np.linspace(0, 1, a, dtype=np.float32) ** 1.5)[:, None]
    start = min(int(seconds * SR), n)
    m = n - start
    if m:
        y[start:] *= (np.cos(np.linspace(0, np.pi / 2, m, dtype=np.float32)) ** 2)[:, None]
    return y


def pan(x, position, width=1.0):
    """Place a stereo source: position -1 (left) .. 1 (right), width 0 (mono) .. 1 (as recorded)."""
    mid = 0.5 * (x[:, 0] + x[:, 1])
    side = 0.5 * (x[:, 0] - x[:, 1]) * width
    angle = (position + 1) * np.pi / 4
    left, right = np.cos(angle) * np.sqrt(2), np.sin(angle) * np.sqrt(2)
    return np.stack([(mid + side) * left, (mid - side) * right], axis=1).astype(np.float32)
