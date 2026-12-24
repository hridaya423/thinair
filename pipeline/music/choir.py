"""A multi-singer sampler: VocalSet notes re-performed by pitch-synchronous overlap-add.

PSOLA moves pitch-period grains without resampling them, so vowel formants stay where the singer put them while
pitch, timing, legato glides and length follow the score. The singer's own vibrato is carried across.
"""

import json
import zlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import ndimage, signal

import dsp
from dsp import SR

HOP = 0.01
MAX_SHIFT = 3


@dataclass(frozen=True)
class Chair:
    singer: str
    detune: float = 0.0
    delay: float = 0.0
    level: float = 0.0
    depth: float = 1.0
    formant: float = 1.0
    pan: float = 0.0


@dataclass(frozen=True)
class Style:
    vowels: tuple = ("a",)
    techniques: tuple = ("slow_piano", "straight", "slow_forte")
    attack: float = 0.14
    release: float = 0.28
    glide: float = 0.1
    dip_db: float = -2.5
    vibrato: float = 1.0
    vib_cents: float = 32.0
    breath_db: float = -27.0
    phrase_bars: tuple = (2, 4)
    swell_db: float = 2.0
    scoop: float = -35.0


def section(singers, seed, spread_cents=12.0, spread_s=0.075, depth=(0.9, 1.3), width=0.5, centre=0.0):
    """Seat a section: every chair gets its own pitch, timing, level, vibrato and place."""
    rng = np.random.default_rng(seed)
    n = len(singers)
    detune = rng.permutation(np.linspace(-1, 1, n)) * spread_cents if n > 1 else np.zeros(1)
    delay = rng.permutation(np.linspace(-0.4, 0.6, n)) * spread_s if n > 1 else np.zeros(1)
    place = np.linspace(-1, 1, n) * width if n > 1 else np.zeros(1)
    chairs, seen = [], {}
    for k, singer in enumerate(singers):
        again = seen.get(singer, 0)
        seen[singer] = again + 1
        chairs.append(Chair(singer, float(detune[k]), float(delay[k]), float(rng.uniform(-1.5, 1.5)),
                            float(rng.uniform(*depth)) if n > 1 else 1.0,
                            (1.0, 1.04, 0.962, 1.02, 0.981)[again % 5], float(centre + place[k])))
    return chairs


def shift(note, midi):
    """Semitones between the note the singer aimed at and the written one."""
    return abs(round(note["midi"]) - midi)


class Library:
    def __init__(self, source):
        source = Path(source)
        self.root = source / "vocalset" / "FULL"
        index = json.loads((source / "vocal_index.json").read_text(encoding="utf-8"))
        self.tracks = np.load(source / "vocal_tracks.npz")
        self.notes, self.air = {}, {}
        for note in index["notes"]:
            self.notes.setdefault(note["singer"], []).append(note)
        for breath in index["breaths"]:
            self.air.setdefault(breath["singer"], []).append(breath)
        self.used = {}

    def can(self, singer, midi, style):
        return any(shift(n, midi) <= MAX_SHIFT and n["vowel"] in style.vowels for n in self.notes[singer])

    @lru_cache(maxsize=None)
    def audio(self, path):
        return dsp.butter(dsp.load(self.root / path), 55, "highpass", order=4)

    @lru_cache(maxsize=None)
    def segment(self, path, start, end):
        return Segment(self.audio(path), self.tracks[path], start, end)

    def pick(self, chair, midi, seconds, style, rng):
        """The best of this singer's notes for the pitch, length, vowel and manner; None if all are too far."""
        recent = self.used.setdefault(chair.singer, [])
        best, cost_of_best = None, np.inf
        for note in self.notes[chair.singer]:
            if shift(note, midi) > MAX_SHIFT:
                continue
            distance = abs(note["midi"] - midi)
            length = note["end"] - note["start"]
            cost = distance + (0.6 if distance > 1.5 else 0.0)
            cost += 0.7 * min(3.0, max(0.0, seconds - length) / max(length, 0.3))
            if note["vowel"] not in style.vowels:
                continue
            cost += 0.0 if note["vowel"] == style.vowels[0] else 0.8
            cost += 0.3 * style.techniques.index(note["technique"]) if note["technique"] in style.techniques else 1.6
            cost += 25 * note["noise"] + abs(note["vibrato"] - style.vib_cents) / 70 + note["drift"] / 80
            key = (note["path"], note["start"])
            cost += 0.9 if key in recent else 0.0
            cost += rng.uniform(0, 0.35)
            if cost < cost_of_best:
                best, cost_of_best = note, cost
        if best is None:
            return None
        recent.append((best["path"], best["start"]))
        del recent[:-8]
        return best

    def breath(self, singer, rng):
        sex = singer.rstrip("0123456789")
        pool = [b for s, items in sorted(self.air.items()) if s.rstrip("0123456789") == sex for b in items]
        take = pool[rng.integers(len(pool))]
        x = self.audio(take["path"])[int(take["start"] * SR):int(take["end"] * SR)]
        x = dsp.butter(x, 250, "highpass")
        return dsp.fade(x, 0.12, 0.06) / max(dsp.rms(x), 1e-5)


class Segment:
    """One steady sung note with its pitch marks, vibrato curve and level."""

    def __init__(self, audio, track, start, end):
        pad = 0.1
        lo = max(0, int((start - pad) * SR))
        hi = min(len(audio), int((end + pad) * SR))
        self.x = audio[lo:hi].astype(np.float64)
        self.start = start - lo / SR
        self.length = end - start
        first, last = int(start / HOP), int(end / HOP)
        core = track[first:last]
        median = float(np.median(core[core > 0]))
        below = signal.butter(4, 0.65 * median, "highpass", fs=SR, output="sos")
        self.x = signal.sosfiltfilt(below, self.x)
        frames = track[int(lo / SR / HOP):int(hi / SR / HOP) + 1].astype(np.float64)
        times = np.arange(len(frames)) * HOP + int(lo / SR / HOP) * HOP - lo / SR
        voiced = (frames > median * 0.8) & (frames < median * 1.25)
        frames = np.interp(times, times[voiced], frames[voiced])
        cents = 1200 * np.log2(frames / median)
        inside = (times >= self.start) & (times <= self.start + self.length)
        slope = np.polyfit(times[inside], cents[inside], 1)
        self.cents = np.clip(cents - np.polyval(slope, times), -130, 130)
        self.times = times
        self.rms = max(dsp.rms(self.x[int(self.start * SR):int((self.start + self.length) * SR)]), 1e-4)
        self.marks, self.periods = pitch_marks(self.x, times, frames)
        self.leads = fundamental_leads(self.x, self.marks, self.periods)

    def vibrato(self, position):
        return float(np.interp(position, self.times, self.cents))

    def grain(self, position, formant):
        """Two windowed periods around the pitch mark nearest `position` (seconds), their half length, and the delay
        that brings the fundamental's peak to the synthesis instant."""
        i = int(np.searchsorted(self.marks, position * SR))
        i = min(max(i, 1), len(self.marks) - 1)
        if position * SR - self.marks[i - 1] < self.marks[i] - position * SR:
            i -= 1
        half = self.periods[i]
        n = int(round(half / formant))
        offsets = np.arange(-n, n + 1) * formant
        at = np.clip(self.marks[i] + offsets, 1, len(self.x) - 3)
        k = at.astype(int)
        t = at - k
        xm, x0, x1, x2 = self.x[k - 1], self.x[k], self.x[k + 1], self.x[k + 2]
        value = x0 + 0.5 * t * (x1 - xm + t * (2 * xm - 5 * x0 + 4 * x1 - x2 + t * (3 * (x0 - x1) + x2 - xm)))
        return value * (0.5 + 0.5 * np.cos(np.pi * offsets / (offsets[-1] + formant))), n, self.leads[i] / formant


def pitch_marks(x, times, f0):
    """One mark per period, each placed where the waveform best matches the period before it."""
    def period(sample):
        return SR / np.interp(sample / SR, times, f0)

    middle = len(x) // 2
    p = int(period(middle))
    seed = middle - p + int(np.argmax(x[middle - p:middle + p]))
    marks = [float(seed)]
    for direction in (1, -1):
        current = float(seed)
        while True:
            p = period(current)
            half = int(p / 2)
            reach = int(0.16 * p) + 1
            centre = int(round(current))
            target = int(round(current + direction * p))
            if target - reach - half < 0 or target + reach + half >= len(x) or centre - half < 0 or centre + half >= len(x):
                break
            template = x[centre - half:centre + half]
            search = x[target - reach - half:target + reach + half]
            score = np.correlate(search, template, "valid")
            score = score / np.sqrt(np.convolve(search**2, np.ones(len(template)), "valid") + 1e-12)
            k = int(np.argmax(score))
            shift = 0.0
            if 0 < k < len(score) - 1:
                curve = score[k - 1] - 2 * score[k] + score[k + 1]
                shift = 0.5 * (score[k - 1] - score[k + 1]) / curve if curve < 0 else 0.0
            current = target - reach + k + shift + (current - centre)
            marks.append(current)
    marks = np.sort(np.array(marks))
    return marks, np.array([int(round(period(m))) for m in marks])


def fundamental_leads(x, marks, periods):
    """How far each pitch mark sits after the nearest peak of the fundamental, so that grains from different takes
    add in phase."""
    phasors = np.empty(len(marks), dtype=complex)
    for i, (mark, period) in enumerate(zip(marks, periods)):
        n = np.arange(-period, period + 1)
        centre = int(round(mark))
        grain = x[np.clip(centre + n, 0, len(x) - 1)] * np.hanning(len(n))
        turn = np.exp(-2j * np.pi * n / period)
        phasors[i] = np.sum(grain * turn) * np.exp(2j * np.pi * (mark - centre) / period)
    phasors /= np.abs(phasors) + 1e-12
    steady = ndimage.uniform_filter1d(phasors.real, 9) + 1j * ndimage.uniform_filter1d(phasors.imag, 9)
    return np.angle(steady) / (2 * np.pi) * periods


def smooth(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


class Reader:
    """Where in the source note to read at each moment, jumping back inside the steady part to sustain it."""

    def __init__(self, segment, begin, seconds, from_onset, rng):
        self.segment = segment
        a, b = segment.start, segment.start + segment.length
        self.cross = min(0.14, segment.length * 0.25)
        position = a - 0.05 if from_onset else a
        clock = begin
        self.heads = [(clock, position)]
        while clock + (b - position) < begin + seconds:
            clock += max(b - self.cross - position, self.cross)
            position = a + rng.uniform(0.02, 0.45) * segment.length
            self.heads.append((clock, position))

    def read(self, t):
        for i in range(len(self.heads) - 1, -1, -1):
            clock, position = self.heads[i]
            if t >= clock or i == 0:
                break
        here = position + (t - clock)
        if i and t - clock < self.cross:
            w = smooth((t - clock) / self.cross)
            old_clock, old_position = self.heads[i - 1]
            return [(old_position + (t - old_clock), 1 - w), (here, w)]
        return [(here, 1.0)]


def phrases(notes, breaths):
    """Split [(midi, on, off, accent)] at rests and at this singer's breathing points."""
    pieces = []
    for midi, on, off, accent in notes:
        cuts = [b for b in breaths if on + 0.3 < b < off - 0.3]
        edges = [on, *cuts, off]
        pieces += [(midi, a, b, accent) for a, b in zip(edges, edges[1:])]
    out = [[pieces[0]]]
    for piece in pieces[1:]:
        previous = out[-1][-1]
        gap = piece[1] - previous[2]
        if gap > 0.02 or any(abs(piece[1] - b) < 0.02 for b in breaths):
            out.append([piece])
        else:
            out[-1].append(piece)
    return out


def sing_phrase(library, chair, style, notes, lift, rng):
    """One breath of one singer. Returns (audio, start time in seconds)."""
    on, off = notes[0][1] + chair.delay, notes[-1][2] + chair.delay
    off -= lift
    bounds = [on] + [n[1] + chair.delay + rng.uniform(-0.012, 0.012) for n in notes[1:]]
    ahead = 0.5 * style.glide + 0.008
    begin = on - style.attack / 2 - 0.02
    end = off + style.release * 0.5
    readers, gains = [], []
    for k, (midi, a, b, _) in enumerate(notes):
        source = library.pick(chair, midi, b - a, style, rng)
        segment = library.segment(source["path"], source["start"], source["end"])
        from_t = begin if k == 0 else bounds[k] - ahead
        until = end if k == len(notes) - 1 else bounds[k + 1] + style.glide
        readers.append(Reader(segment, from_t, until - from_t, k == 0 and source["onset"], rng))
        gains.append(float(np.clip(0.1 / segment.rms, 0.1, 10)))
    out = np.zeros(int((end - begin) * SR) + 4096)
    drift = dsp.smooth_noise(rng, len(out), 1.4) * 3.5
    t = begin
    k = 0
    while t < end:
        while k + 1 < len(notes) and t >= bounds[k + 1] - ahead:
            k += 1
        w = smooth((t - (bounds[k] - ahead)) / style.glide) if k else 1.0
        voices = [(k, w)] + ([(k - 1, 1 - w)] if w < 1 else [])
        midi = sum(notes[j][0] * wj for j, wj in voices)
        main = max(voices, key=lambda v: v[1])[0]
        position = readers[main].read(t)[-1][0]
        sample = min(int((t - begin) * SR), len(out) - 1)
        cents = chair.detune + drift[sample] + chair.depth * style.vibrato * readers[main].segment.vibrato(position)
        cents += style.scoop * (1 - smooth((t - begin) / 0.22))
        f0 = dsp.midi_hz(midi + cents / 100)
        level_match = SR / f0
        for j, wj in voices:
            for position, weight in readers[j].read(t):
                total = wj * weight
                if total < 0.03:
                    continue
                grain, half, lead = readers[j].segment.grain(position, chair.formant)
                at = (t - begin) * SR - half + 2048 + lead
                first = int(np.floor(at))
                frac = at - first
                shifted = np.empty(len(grain) + 1)
                shifted[0] = grain[0] * (1 - frac)
                shifted[1:-1] = grain[1:] * (1 - frac) + grain[:-1] * frac
                shifted[-1] = grain[-1] * frac
                a, b = max(0, first), min(len(out), first + len(shifted))
                scale = total * gains[j] * min(1.5, level_match / max(half * chair.formant, 1))
                out[a:b] += shifted[a - first:b - first] * scale
        t += 1.0 / f0
    out = out[2048:2048 + int((end - begin) * SR)]
    return (out * loudness_curve(style, notes, bounds, begin, on, off, len(out), rng)).astype(np.float32), begin


def loudness_curve(style, notes, bounds, begin, on, off, n, rng):
    t = begin + np.arange(n) / SR
    rise = np.clip((t - (on - style.attack / 2)) / style.attack, 0, 1)
    fall = np.clip((off + style.release * 0.5 - t) / style.release, 0, 1)
    gain_db = np.zeros(n)
    arch = np.sin(np.pi * np.clip((t - on) / max(off - on, 0.1), 0, 1))
    gain_db += style.swell_db * (arch - 0.6)
    for k, (_, a, b, accent) in enumerate(notes):
        start = bounds[k]
        stop = bounds[k + 1] if k + 1 < len(notes) else off
        inside = (t >= start - 0.05) & (t < stop + 0.05)
        ramp = np.clip((t[inside] - (start - 0.05)) / 0.1, 0, 1) * np.clip((stop + 0.05 - t[inside]) / 0.1, 0, 1)
        u = np.clip((t[inside] - start) / max(stop - start, 0.1), 0, 1)
        long = min(1.0, max(0.0, (b - a - 0.8) / 1.6))
        gain_db[inside] += ramp * (accent + 1.6 * long * (np.sin(np.pi * u) - 0.5))
        if k:
            near = np.abs(t - start) < 0.09
            gain_db[near] += style.dip_db * np.cos(np.pi * (t[near] - start) / 0.18) ** 2
    gain_db += dsp.smooth_noise(rng, n, 2.5) * 0.5
    return np.sin(rise * np.pi / 2) ** 2 * np.sin(fall * np.pi / 2) ** 2 * dsp.gain(gain_db)


def breathing_points(style, bars, bar_seconds, fixed, rng):
    if fixed is not None:
        return [b * bar_seconds for b in fixed]
    low, high = style.phrase_bars
    bar = int(rng.integers(0, high))
    points = []
    while bar < bars:
        points.append(bar * bar_seconds)
        bar += int(rng.integers(low, high + 1))
    return points


def sing(library, chair, notes, style, samples, wrap, rng, breaths=()):
    """One singer through a whole line. notes: [(midi, on, off, accent_db)] in seconds, rests omitted."""
    out = np.zeros(samples, dtype=np.float32)
    if wrap and breaths:
        loop = samples / SR
        start = breaths[0]
        rotated = []
        for midi, on, off, accent in notes:
            if on < start < off:
                rotated += [(midi, start, off, accent), (midi, on + loop, start + loop, accent)]
            else:
                shift = loop if on < start else 0.0
                rotated.append((midi, on + shift, off + shift, accent))
        notes = sorted(rotated, key=lambda n: n[1])
        breaths = [b + (loop if b < start else 0.0) for b in breaths] + [start + loop]
    notes = [n for n in notes if library.can(chair.singer, n[0], style)]
    for phrase in phrases(notes, list(breaths)) if notes else []:
        breathes = any(abs(phrase[-1][2] - b) < 0.02 for b in breaths)
        lift = rng.uniform(0.22, 0.34) if breathes else 0.0
        audio, begin = sing_phrase(library, chair, style, phrase, lift, rng)
        level = float(dsp.gain(chair.level))
        dsp.add_at(out, round(begin * SR), audio * level, wrap)
        if style.breath_db is not None and phrase[0][2] - phrase[0][1] > 0.45:
            air = library.breath(chair.singer, rng) * float(0.1 * dsp.gain(style.breath_db + chair.level))
            at = round((phrase[0][1] + chair.delay - style.attack / 2 - 0.02) * SR) - len(air)
            if wrap or at >= 0:
                dsp.add_at(out, at, air, wrap)
    return out


def seeded(*parts):
    return np.random.default_rng(zlib.crc32("|".join(map(str, parts)).encode()))
