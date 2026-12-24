"""Cut VocalSet into steady sung notes and real breaths. Writes <source>/vocal_index.json and vocal_tracks.npz."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage

import dsp
from dsp import SR

HOP = 0.01
TAKES = {
    "long_tones": ("straight", "pp", "forte", "messa"),
    "scales": ("slow_forte", "slow_piano", "straight", "vibrato", "breathy"),
    "arpeggios": ("slow_forte", "slow_piano", "straight", "vibrato", "breathy"),
}
VOWELS = ("a", "o", "u")


def catalogue(source):
    root = Path(source) / "vocalset" / "FULL"
    for path in sorted(root.rglob("*.wav")):
        singer, family, technique = path.relative_to(root).parts[:3]
        if family in TAKES and technique in TAKES[family] and path.stem.split("_")[-1] in VOWELS:
            yield path, singer, family, technique, path.stem.split("_")[-1]
        elif family == "excerpts" and technique in ("straight", "vibrato"):
            yield path, singer, family, technique, ""


def track(x):
    f0, ap, level = dsp.f0_track(x, fmin=60, fmax=1400, hop_s=HOP)
    loud = np.percentile(level, 95)
    voiced = (ap < 0.22) & (level > loud * 0.04)
    voiced = ndimage.binary_opening(voiced, np.ones(3))
    return f0, ap, level, voiced


def note_spans(f0, level, voiced):
    """Frame spans of steady pitch: (start, end, starts_from_silence, ends_in_silence)."""
    semis = dsp.hz_midi(np.where(f0 > 0, f0, 1))
    spans = []
    labels, count = ndimage.label(voiced)
    for k in range(1, count + 1):
        run = np.flatnonzero(labels == k)
        first, last = run[0], run[-1] + 1
        if last - first < 25:
            continue
        smooth = ndimage.median_filter(semis[first:last], size=17, mode="nearest")
        start = 0
        for i in range(1, len(smooth) + 1):
            anchor = np.median(smooth[start:max(start + 1, min(i, start + 40))])
            if i == len(smooth) or abs(smooth[i] - anchor) > 0.65:
                spans.append((first + start, first + i, start == 0, i == len(smooth)))
                start = i
    cores = []
    for a, b, onset, offset in spans:
        a2 = a + (4 if onset else 9)
        b2 = b - (8 if offset else 9)
        if b2 - a2 >= 30:
            body = level[a2:b2]
            if body.min() > body.max() * 0.2:
                cores.append((a2, b2, onset and a2 - a < 6, offset))
    return cores


def breaths(x, voiced, level):
    """Unvoiced, quiet, noisy stretches that lead straight into singing."""
    out = []
    loud = np.percentile(level, 95)
    labels, count = ndimage.label(~voiced)
    for k in range(1, count + 1):
        run = np.flatnonzero(labels == k)
        a, b = run[0], run[-1] + 1
        if b >= len(voiced) - 1:
            continue
        audible = np.flatnonzero((level[a:b] > loud * 0.008) & (level[a:b] < loud * 0.25))
        if len(audible) < 18:
            continue
        lo, hi = a + audible[0], a + audible[-1] + 1
        if hi - lo > 90 or b - hi > 15 or len(audible) < 0.8 * (hi - lo):
            continue
        part = x[int(lo * HOP * SR):int(hi * HOP * SR)]
        spectrum = np.abs(np.fft.rfft(part)) ** 2 + 1e-12
        freqs = np.fft.rfftfreq(len(part), 1 / SR)
        band = (freqs > 300) & (freqs < 6000)
        flatness = np.exp(np.mean(np.log(spectrum[band]))) / np.mean(spectrum[band])
        if flatness > 0.12 and spectrum[band].sum() > 0.5 * spectrum[freqs > 60].sum():
            out.append((round(float(lo * HOP), 3), round(float(hi * HOP), 3), float(flatness)))
    return out


def analyse(job):
    path, singer, family, technique, vowel = job
    x = dsp.load(path)
    name = "/".join(path.parts[-4:])
    f0, ap, level, voiced = track(x)
    notes = []
    if family != "excerpts":
        semis = dsp.hz_midi(np.where(f0 > 0, f0, 1))
        for a, b, onset, offset in note_spans(f0, level, voiced):
            midi = float(np.median(semis[a:b]))
            cents = 100 * (semis[a:b] - midi)
            cents = np.clip(cents, -150, 150)
            slow = ndimage.uniform_filter1d(cents, size=60, mode="nearest")
            notes.append({
                "path": name, "singer": singer, "family": family, "technique": technique, "vowel": vowel,
                "start": round(float(a * HOP), 3), "end": round(float(b * HOP), 3), "midi": round(midi, 3),
                "rms": dsp.rms(x[int(a * HOP * SR):int(b * HOP * SR)]),
                "vibrato": round(float(np.std(cents - slow)), 1), "drift": round(float(np.std(slow)), 1),
                "noise": round(float(np.mean(ap[a:b])), 4), "onset": bool(onset), "offset": bool(offset),
            })
    air = [{"path": name, "singer": singer, "start": a, "end": b, "flatness": f}
           for a, b, f in breaths(x, voiced, level)]
    return name, notes, air, np.where(voiced, f0, 0).astype(np.float32)


def main():
    source = Path(sys.argv[1])
    jobs = list(catalogue(source))
    notes, air, tracks = [], [], {}
    with ProcessPoolExecutor(8) as pool:
        for path, found, breathy, f0 in pool.map(analyse, jobs, chunksize=4):
            notes += found
            air += breathy
            tracks[path] = f0
    (source / "vocal_index.json").write_text(json.dumps({"notes": notes, "breaths": air}), encoding="utf-8")
    np.savez_compressed(source / "vocal_tracks.npz", **tracks)
    print(len(jobs), "files,", len(notes), "notes,", len(air), "breaths")


if __name__ == "__main__":
    main()
