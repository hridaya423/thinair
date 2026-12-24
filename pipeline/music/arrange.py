"""Casting, the choir's eight stems and the orchestration around the written score."""

import numpy as np

import choir
import dsp
import orchestra
import score
from choir import Style, section
from dsp import SR
from score import BAR, BARS, BEAT, midi


def at(bar, beat=1.0):
    return (bar - 1) * BAR + (beat - 1) * BEAT


SOPRANOS = ["female5", "female7", "female9", "female2", "female3"]
CASTING = {
    1: ["female8"],
    2: ["female1", "female3", "female4", "female6", "female9", "female7"],
    3: ["male9", "male7", "male6", "male3", "male4", "male5"],
    4: ["male8", "male11", "male8", "male1", "male8", "male2", "male10"],
    5: SOPRANOS,
    6: ["female1", "female4", "female6", "female2", "female7", "female8"],
    7: ["male9", "male7", "male6", "male3", "male5", "male2"],
    8: ["male8", "male8", "male8", "male8", "male8", "male11", "male1"],
}
SOFT = ("slow_piano", "straight", "pp", "slow_forte", "messa", "breathy")
STRONG = ("slow_forte", "forte", "straight", "vibrato", "messa", "slow_piano", "pp")
STYLES = {
    1: Style(("a",), ("vibrato", "slow_forte", "straight", "pp", "forte", "messa", "slow_piano"), attack=0.16,
             glide=0.11, vibrato=0.75, vib_cents=40, breath_db=-22, swell_db=2.5, phrase_bars=(4, 4)),
    2: Style(("a", "o"), SOFT, attack=0.18, release=0.3, glide=0.12, breath_db=-24),
    3: Style(("a",), STRONG, attack=0.16, release=0.28, glide=0.11, breath_db=-24),
    4: Style(("o", "a", "u"), ("straight", "slow_forte", "forte", "pp", "slow_piano", "messa"), attack=0.2,
             release=0.32, glide=0.14, vibrato=0.75, vib_cents=28, breath_db=-25),
    5: Style(("u", "o", "a"), ("pp", "slow_piano", "straight", "breathy"), attack=0.4, release=0.55, glide=0.14,
             vibrato=0.85, vib_cents=28, breath_db=None, swell_db=2.5, scoop=-20),
    6: Style(("o", "a"), ("breathy", "slow_piano", "straight", "pp", "slow_forte"), attack=0.08, release=0.2,
             glide=0.06, dip_db=-7.0, vibrato=0.65, vib_cents=22, breath_db=-25, swell_db=1.0, scoop=-15),
    7: Style(("a",), STRONG, attack=0.11, release=0.25, glide=0.09, vibrato=1.0, vib_cents=40, breath_db=-23,
             swell_db=2.5),
    8: Style(("o", "a", "u"), ("straight", "forte", "slow_forte", "messa", "pp"), attack=0.22, release=0.38,
             glide=0.16, vibrato=0.55, vib_cents=18, breath_db=-27, swell_db=1.5, phrase_bars=(2, 3)),
}
DISTANCE = {1: 0.2, 2: 0.36, 3: 0.4, 4: 0.44, 5: 0.92, 6: 0.5, 7: 0.55, 8: 0.6}
SOLO_BREATHS = [0, 4, 8, 12]
LOOP_SAMPLES = round(score.LOOP_SECONDS * SR)


def accent(voice, start_beat):
    bar = int(start_beat // 4) + 1
    in_bar = start_beat % 4
    arc = {1: -0.5, 9: 0.4, 10: 1.2, 11: 0.4, 13: 0.6, 14: 1.2, 15: 0.3}.get(bar, 0.0)
    if voice == 6:
        arc += {0.0: 2.5, 2.0: 1.0}.get(in_bar, -0.8)
    return arc


def voice_line(voice, written):
    return [(m, b * BEAT, (b + d) * BEAT, accent(voice, b)) for m, b, d in score.sounding(written)]


def chairs_for(voice):
    spread = 9.0 if voice == 8 else 12.0
    return section(CASTING[voice], seed=100 + voice, spread_cents=spread, depth=(1.0, 1.0) if voice == 1 else (0.9, 1.3))


def covered(library, voice, notes):
    """Fail if a written note has too few singers, and lift the notes that only part of the section can reach."""
    chairs, style = chairs_for(voice), STYLES[voice]
    out = []
    for pitch, on, off, db in notes:
        able = sum(library.can(c.singer, pitch, style) for c in chairs)
        if able < min(2, len(chairs)):
            raise ValueError(f"voice {voice}: only {able} singers reach midi {pitch}")
        out.append((pitch, on, off, db + 10 * np.log10(len(chairs) / able)))
    return out


def sing_voice(library, voice, written):
    """Mono dry voice over one loop, and each chair's own take for the pitch checks."""
    notes, style = covered(library, voice, voice_line(voice, written)), STYLES[voice]
    takes = []
    for i, chair in enumerate(chairs_for(voice)):
        rng = choir.seeded("voice", voice, i)
        fixed = SOLO_BREATHS if voice == 1 else None
        breaths = choir.breathing_points(style, BARS, BAR, fixed, rng)
        takes.append(choir.sing(library, chair, notes, style, LOOP_SAMPLES, True, rng, breaths))
    return sum(takes) / np.sqrt(len(takes)), takes


def sing_chords(library, parts, style, samples, wrap, tag, width=0.8):
    """Stereo choir from {section name: (singers, [(midi, on, off, accent)] lines)}; one chair per line and singer."""
    out = np.zeros((samples, 2), dtype=np.float32)
    seats = {"S": -0.55, "A": -0.2, "T": 0.2, "B": 0.55}
    count = 0
    for name, (singers, lines) in parts.items():
        chairs = section(singers, seed=len(tag) + ord(name), width=width * 0.4, centre=seats[name])
        for k, line in enumerate(lines):
            for i, chair in enumerate(chairs):
                rng = choir.seeded(tag, name, k, i)
                voice = style[name] if isinstance(style, dict) else style
                breaths = choir.breathing_points(voice, BARS, BAR, None, rng) if wrap else ()
                take = choir.sing(library, chair, line, voice, samples, wrap, rng, breaths)
                out += orchestra.pan(np.stack([take, take], axis=1), chair.pan)
                count += 1
    return out / np.sqrt(max(count, 1))


class Desk:
    """A stereo stem in progress: place orchestral notes on the grid with a player's small looseness."""

    def __init__(self, players, name, samples=LOOP_SAMPLES, wrap=True):
        self.players = players
        self.bus = np.zeros((samples, 2), dtype=np.float32)
        self.wrap = wrap
        self.rng = choir.seeded("desk", name)

    def put(self, x, when, db=0.0, place=0.0, width=1.0):
        dsp.add_at(self.bus, round(when * SR), orchestra.pan(x, place, width) * float(dsp.gain(db)), self.wrap)

    def note(self, inst, pitch, when, dur, db=0.0, place=0.0, width=1.0, layer=1, attack=0.01, release=0.3,
             loose=0.008, cents=3.0, tone=None):
        detune = self.rng.normal(0, cents) if np.ndim(cents) == 0 else cents
        x = self.players.note(inst, pitch, dur, layer, attack, release, detune)
        if tone:
            x = dsp.butter(x, tone, "lowpass")
        if not orchestra.INSTRUMENTS[inst][2]:
            when -= self.players.last_attack
        self.put(x, when + self.rng.normal(0, loose), db + self.rng.normal(0, 0.7), place, width)

    def hit(self, name, when, db=0.0, place=0.0, semitones=0.0, loose=0.006, release=None, tone=None):
        x = self.players.hit(name, semitones)
        if release:
            x = dsp.fade(x[: int(release * SR)], 0, release * 0.6)
        if tone:
            x = dsp.butter(x, tone, "lowpass")
        self.put(x, when + self.rng.normal(0, loose), db + self.rng.normal(0, 1.0), place)

    def legato(self, inst, line, db=0.0, place=0.0, width=1.0, layer=1, attack=0.14, release=0.22, vibrato=0.0,
               slide=0.0, tone=None):
        """A bowed or blown line [(midi, on, off, db)] with overlapping notes, slides and added vibrato."""
        previous = None
        for pitch, on, off, shade in line:
            n = int((off - on + release) * SR)
            t = np.arange(n) / SR
            curve = np.full(n, self.rng.normal(0, 2.5))
            if vibrato:
                grow = np.clip((t - 0.25) / 0.6, 0, 1)
                rate = 5.3 + 0.25 * dsp.smooth_noise(self.rng, n, 1.5)
                curve += vibrato * grow * np.sin(2 * np.pi * np.cumsum(rate) / SR)
            if slide and previous is not None and 0 < abs(previous - pitch) <= 7:
                curve += slide * 100 * (previous - pitch) * np.clip(1 - t / 0.09, 0, 1) ** 2
            x = self.players.note(inst, pitch, off - on, layer, attack, release, curve)
            swell = 1 + 0.22 * np.sin(np.pi * np.clip(np.arange(len(x)) / max(1, (off - on) * SR), 0, 1)) - 0.11
            x = x * swell[:, None].astype(np.float32)
            if tone:
                x = dsp.butter(x, tone, "lowpass")
            self.put(x, on - attack * 0.35 + self.rng.normal(0, 0.006), db + shade, place, width)
            previous = pitch


def near(name, target):
    """The midi note of pitch class `name` closest to `target`."""
    base = score.pc(name)
    return min((base + 12 * o for o in range(11)), key=lambda m: abs(m - target))


def chords(table):
    """Join repeated bars: [(name, first bar, bars, bass, tones)]."""
    out = []
    for bar, (name, _, bass, tones) in enumerate(table, 1):
        if out and out[-1][0] == name:
            out[-1][2] += 1
        else:
            out.append([name, bar, 1, bass, tones.split()])
    return out


def pad(desk, inst, voicing, db, place, **how):
    """Sustained chords: voicing is [(on, off, midi)]."""
    for on, off, pitch in voicing:
        desk.note(inst, pitch, on - how.get("attack", 0.5) * 0.4, off - on, db, place, **how)


def harmony(low, high, pick):
    """[(on, off, midi)] for one inner line: chord tone number `pick`, each placed near the line's last note."""
    out, last = [], (low + high) / 2
    for _, bar, length, bass, tones in chords(score.LOOP_A):
        name = bass if pick == "bass" else tones[pick % len(tones)]
        last = near(name, min(max(last, low), high))
        out.append((at(bar), at(bar + length), last))
    return out


def s1_bed(library, players):
    desk = Desk(players, "s1_bed")
    for _, bar, length, bass, tones in chords(score.LOOP_A):
        on, dur = at(bar), length * BAR
        fifth = tones[2] if len(tones) > 2 else tones[1]
        desk.note("basses", near(bass, 40), on - 0.5, dur, -9, 0.3, 0.8, layer=0, attack=1.4, release=1.6, loose=0.05)
        for name, target, db, place in ((tones[0], 64, -9, -0.35), (fifth, 71, -12, 0.35)):
            x = players.note("celli", near(name, target), dur, 0, min(1.6, dur * 0.5), 1.6, desk.rng.normal(0, 4))
            x = dsp.butter(dsp.butter(x, 380, "highpass", 3), 3800, "lowpass")
            desk.put(x, on - 0.6, db, place, 0.9)
    for bar in (1, 5, 9, 13):
        for k, singer in enumerate(("female8", "male6", "female4")):
            air = library.breath(singer, desk.rng) * 0.035
            desk.put(np.stack([air, air], axis=1), at(bar, 1) - len(air) / SR + 0.1 * k, -6 + 1.5 * k, -0.6 + 0.6 * k)
    horn = [(midi(name), at(bar), at(bar + 2) - 0.3, 0.0)
            for bar, name in ((3, "D4"), (5, "C4"), (9, "D4"), (13, "Bb3"), (15, "A3"))]
    far = Desk(players, "s1_horn")
    far.legato("horn", horn, -7, 0.55, 0.5, layer=0, attack=0.9, release=1.4, tone=1500)
    return desk.bus, far.bus


def felt_note(desk, pitch, when, dur, db, place=None):
    """Upright piano as a felt piano: softest layer, muted top, the thump of the action underneath."""
    place = (pitch - 62) / 40 if place is None else place
    x = desk.players.note("piano", pitch, dur, 0, 0.012, 0.9)
    x = dsp.butter(x, min(5200, 900 + 3.4 * float(dsp.midi_hz(pitch))), "lowpass", 2)
    x = dsp.peaking(x, 180, 0.9, 3.0)
    moment = when - desk.players.last_attack + desk.rng.normal(0, 0.008)
    desk.put(x, moment, db + desk.rng.normal(0, 0.8), place, 0.7)
    desk.hit("key_noise", moment - 0.004, db - 17, place, release=0.12, tone=2500, loose=0.0)


def s1_felt(library, players):
    desk = Desk(players, "s1_felt")
    floor = {1: ("D2", "A2"), 5: ("A2", "E3"), 9: ("G2", "D3"), 13: ("Eb2", "Bb2")}
    for bar, (low, high) in floor.items():
        felt_note(desk, midi(low), at(bar), BAR, -8)
        felt_note(desk, midi(high), at(bar) + 0.07, BAR, -11)
    answers = [
        (3, 2, "A3", 1), (3, 3, "D4", 1), (3, 4, "E4", 1), (4, 1, "F4", 2.5),
        (7, 2, "G4", 1), (7, 3, "E4", 1), (7, 4, "D4", 2), (8, 4, "C5", 2),
        (11, 3, "A4", 1), (11, 4, "F4", 2),
        (15, 2, "A3", 1), (15, 3, "D4", 1), (15, 4, "E4", 2), (16, 3, "C#4", 2.5),
    ]
    for bar, beat, name, beats in answers:
        felt_note(desk, midi(name), at(bar, beat), beats * BEAT, -7)
    return desk.bus


def s2_bed(library, players):
    desk = Desk(players, "s2_bed")
    how = dict(layer=0, attack=0.6, release=0.9, loose=0.03)
    pad(desk, "celli", harmony(38, 50, "bass"), -6, 0.35, **how)
    pad(desk, "celli", harmony(50, 59, 2), -10, 0.25, **how)
    pad(desk, "violas", harmony(55, 64, 1), -8, 0.05, **how)
    pad(desk, "violas", harmony(60, 69, 3), -11, -0.05, **how)
    pad(desk, "violins", harmony(64, 74, 0), -12, -0.35, **how)
    return desk.bus


def s2_pulse(library, players):
    """Eighth notes in 3+3+2, the last eighth reaching into the next chord."""
    desk = Desk(players, "s2_pulse")
    shape = [(0, 62), (2, 69), (4, 74), (2, 69), (1, 65), (2, 69), (4, 76), (0, 74)]
    for bar in range(1, BARS + 1):
        tones = score.LOOP_A[bar - 1][3].split()
        upcoming = score.LOOP_A[bar % BARS][3].split()
        for i, (degree, target) in enumerate(shape):
            chord = upcoming if i == 7 else tones
            pitch = near(chord[degree % len(chord)], target)
            strong = i in (0, 3, 6) or (i == 7 and chord != tones)
            db = (-4 if strong else -12) + (1.0 if i == 0 else 0.0)
            when = at(bar) + i * BEAT / 2
            inst = "violins_spic" if i % 2 == 0 else "violas_spic"
            desk.note(inst, pitch, when, 0.22, db, -0.35 if i % 2 == 0 else 0.2, 0.8, layer=int(strong),
                      attack=0.002, release=0.18, loose=0.005)
            if strong:
                desk.note("harp", pitch + 12 if pitch < 72 else pitch, when, 0.6, -9, -0.55, 0.6, layer=1,
                          attack=0.002, release=0.9, loose=0.004, cents=1)
    return desk.bus


def s2_low(library, players):
    desk = Desk(players, "s2_low")
    for bar in range(1, BARS + 1):
        _, _, bass, tones = score.LOOP_A[bar - 1]
        fifth = tones.split()[2 % len(tones.split())]
        desk.hit("drum_soft", at(bar, 1), -7, 0.0, tone=900)
        desk.hit("drum_soft", at(bar, 1.5), -13, 0.0, semitones=1, tone=700)
        desk.hit("frame_muted", at(bar, 3), -16, 0.15, tone=2500)
        root = near(bass, 40)
        desk.note("basses_pizz", root, at(bar, 1), 0.8, -4, 0.25, 0.6, layer=0, attack=0.002, release=0.6, loose=0.006)
        desk.note("celli_pizz", near(fifth, root + 7), at(bar, 3), 0.6, -9, 0.3, 0.6, layer=0, attack=0.002,
                  release=0.4, loose=0.008)
    return desk.bus


def s3_bed(library, players):
    desk = Desk(players, "s3_bed")
    how = dict(layer=1, attack=0.35, release=0.7, loose=0.025)
    pad(desk, "basses", harmony(33, 43, "bass"), -7, 0.45, **how)
    pad(desk, "celli", harmony(45, 55, "bass"), -6, 0.35, **how)
    pad(desk, "celli", harmony(52, 62, 2), -10, 0.25, **how)
    pad(desk, "violas", harmony(57, 67, 1), -8, 0.05, **how)
    pad(desk, "violins", harmony(64, 74, 0), -9, -0.3, **how)
    pad(desk, "violins", harmony(69, 79, 2), -12, -0.45, **how)
    horns = Desk(players, "s3_horn")
    swells = {4: (("D4", "F4", "Bb3"), ("C4", "F4", "A3")), 8: (("E4", "G4", "C4"), ("D4", "G4", "Bb3")),
              12: (("D4", "F4", "Bb3"), ("Eb4", "G4", "Bb3"))}
    for bar, (rise, arrive) in swells.items():
        for k, (first, second) in enumerate(zip(rise, arrive)):
            crescendo = horns.players.note("horn", midi(first), BAR, 2, BAR * 0.92, 0.25, horns.rng.normal(0, 3))
            horns.put(crescendo, at(bar) + 0.02 * k, -6 - k, 0.4 - 0.2 * k, 0.7)
            horns.note("horn", midi(second), at(bar + 1), BAR * 0.8, -5 - k, 0.4 - 0.2 * k, 0.7, layer=2,
                       attack=0.06, release=1.5, loose=0.012)
    return desk.bus + horns.bus * 1.0


def s3_pulse(library, players):
    """Sixteenth-note ostinato, violins and violas, with harp and glockenspiel glints."""
    desk = Desk(players, "s3_pulse")
    cell = [0, 2, 1, 2]
    lift = {0: 0, 1: 0, 2: 1, 3: 0}
    for bar in range(1, BARS + 1):
        tones = score.LOOP_A[bar - 1][3].split()
        for i in range(16):
            beat, part = divmod(i, 4)
            degree = cell[part] + lift[beat]
            target = (62, 69, 66, 69)[part] + (3 if beat == 2 else 0)
            pitch = near(tones[degree % len(tones)], target)
            strong = i in (0, 3, 6, 8, 11, 14)
            db = (-5 if strong else -12) + (1.5 if i == 0 else 0.0)
            when = at(bar) + i * BEAT / 4
            desk.note("violas_spic", pitch, when, 0.11, db, 0.15, 0.8, layer=int(strong), attack=0.002,
                      release=0.12, loose=0.004)
            desk.note("violins_spic", pitch + 12, when, 0.11, db - 5, -0.4, 0.8, layer=int(strong), attack=0.002,
                      release=0.12, loose=0.004)
        for k, beat in enumerate((2.0, 2.75) if bar % 2 else (4.0, 4.5)):
            name = tones[(bar + k) % len(tones)]
            desk.note("harp", near(name, 81), at(bar, beat), 0.8, -7, -0.6, 0.6, attack=0.002, release=1.2,
                      loose=0.004, cents=1)
        if bar in (1, 5, 9, 13, 15):
            for k, name in enumerate(tones[:3]):
                desk.note("glock", near(name, 86 + 3 * k), at(bar) + k * BEAT / 4, 1.2, -16 - k, 0.5, 0.5,
                          attack=0.001, release=1.0, loose=0.003, cents=1)
    return desk.bus


def s3_low(library, players):
    desk = Desk(players, "s3_low")
    for _, bar, length, bass, tones in chords(score.LOOP_A):
        grow = -7 + 7 * (bar - 1) / BARS
        desk.note("celli", near(bass, 45), at(bar) - 0.2, length * BAR, grow - 6, 0.3, 0.6, layer=1,
                  attack=0.4, release=0.6, loose=0.02)
        desk.note("basses", near(bass, 36), at(bar) - 0.2, length * BAR, grow - 7, 0.4, 0.6, layer=2,
                  attack=0.4, release=0.6, loose=0.02)
    for bar in range(1, BARS + 1):
        grow = -8 + 8 * (bar - 1) / (BARS - 1)
        desk.hit("drum_deep", at(bar, 1), grow - 2, 0.0, loose=0.004)
        desk.hit("drum_deep", at(bar, 3.5), grow - 6, 0.0, semitones=1.5, loose=0.004)
        desk.hit("frame_hit", at(bar, 2), grow - 8, -0.2, loose=0.005)
        desk.hit("frame_hit", at(bar, 4), grow - 7, -0.2, loose=0.005)
        if bar > 4:
            for beat in (1.75, 2.5, 3.0, 4.5):
                desk.hit("frame_small", at(bar, beat), grow - 15, 0.25, loose=0.006)
        if bar % 4 == 0:
            for k in range(4):
                desk.hit("frame_small", at(bar, 4) + k * BEAT / 4, grow - 15 + 2 * k, 0.25, loose=0.004)
    return desk.bus


def s3_lift(library, players):
    """The theme an octave up, long legato."""
    desk = Desk(players, "s3_lift")
    voices, _ = score.written_lines()
    theme = [(m + 12, b * BEAT, (b + d) * BEAT, accent(1, b, d)) for m, b, d in score.sounding(voices[1])]
    desk.legato("solo_violin", theme, -7, -0.25, 0.6, layer=1, attack=0.12, release=0.25, vibrato=9, slide=0.35)
    under = [(m - 12, on, off, db) for m, on, off, db in theme]
    desk.legato("violins", under, -6, -0.4, 0.8, layer=1, attack=0.18, release=0.3, slide=0.25)
    desk.legato("violins", [(m, on + 0.012, off, db) for m, on, off, db in under], -9, 0.1, 0.8, layer=0,
                attack=0.2, release=0.3, slide=0.2)
    return desk.bus


def s4_air(library, players):
    """A D-E-A cluster: a few high voices and glassy strings, breathing very slowly."""
    voices = Desk(players, "s4_glass")
    for k, (name, offset) in enumerate((("D6", 0.0), ("A5", 9.6), ("E6", 19.2), ("D6", 28.8))):
        x = players.note("violins", midi(name), 8.0, 0, 3.5, 3.5, voices.rng.normal(0, 3))
        voices.put(dsp.butter(x, 900, "highpass", 3), offset + 1.0, -9, (-0.6, 0.5, -0.2, 0.7)[k], 1.0)
    for name, offset, place in (("D5", 4.0, 0.6), ("D5", 23.0, -0.6)):
        x = players.note("glass", midi(name), 9.0, 1, 4.0, 4.0, 0.0)
        voices.put(x, offset, -13, place, 0.8)
    soft = Style(("u", "o"), ("pp", "slow_piano", "straight", "breathy"), attack=1.6, release=1.8, vibrato=0.4,
                 vib_cents=18, breath_db=None, swell_db=4.0, phrase_bars=(3, 4), scoop=-8, dip_db=0.0)
    loop = score.LOOP_SECONDS
    lines = [[(midi(name), 0.0, loop, 0.0)] for name in ("D5", "E5", "A5")]
    singers = ["female8", "female1", "female4", "female2"]
    sung = sing_chords(library, {"S": (singers, lines)}, soft, LOOP_SAMPLES, True, "s4_air", width=2.0)
    return voices.bus, sung


VALLEY = [
    ("Dadd9", "D3", "A3 E4 F#4"), ("Dadd9", "D3", "A3 E4 F#4"), ("Bm7", "B2", "A3 D4 F#4"),
    ("Gmaj9", "G2", "B3 D4 F#4"), ("D/F#", "F#2", "A3 D4 F#4"), ("D/F#", "F#2", "A3 D4 F#4"),
    ("Em9", "E3", "B3 D4 F#4"), ("Asus4", "A2", "A3 D4 E4"), ("Gmaj9", "G2", "B3 D4 A4"),
    ("Gmaj9", "G2", "B3 D4 A4"), ("D/F#", "F#2", "A3 D4 F#4"), ("Bm7", "B2", "A3 D4 F#4"),
    ("Em9", "E3", "G3 B3 D4"), ("Asus4", "A2", "A3 D4 E4"), ("Dadd9", "D3", "A3 E4 F#4"),
    ("Dadd9", "D3", "A3 E4 F#4"),
]


def s5_felt(library, players):
    desk = Desk(players, "s5_felt")
    for bar, (_, bass, upper) in enumerate(VALLEY, 1):
        low = midi(bass)
        tenor, mid, top = (midi(n) for n in upper.split())
        felt_note(desk, low - 12 if low >= 47 else low, at(bar, 1), BAR, -8)
        if bar % 2:
            felt_note(desk, tenor, at(bar, 2), 3 * BEAT, -10)
            felt_note(desk, mid, at(bar, 3), 2 * BEAT, -11)
            felt_note(desk, top + 12, at(bar, 4), 2 * BEAT, -12)
        else:
            felt_note(desk, mid, at(bar, 2.5), 2 * BEAT, -11)
            felt_note(desk, top, at(bar, 3.5), 2 * BEAT, -12)
    return desk.bus


def s5_cello(library, players):
    desk = Desk(players, "s5_cello")
    _, written = score.written_lines()
    line = []
    for m, b, d in score.sounding(written):
        bar = int(b // 4) + 1
        line.append((m, b * BEAT, (b + d) * BEAT, {5: 1.5, 10: 1.5, 13: 0.5, 15: -1.0}.get(bar, 0.0)))
    desk.legato("solo_cello", line, -5, 0.0, 0.5, layer=1, attack=0.13, release=0.35, vibrato=17, slide=0.3)
    return desk.bus


def s5_hum(library, players):
    """Closed-mouth four-part chords. Bar 8 resolves the suspension with the cello on beat 3."""
    lines = {name: [] for name in "BTAS"}
    for bar, (_, bass, upper) in enumerate(VALLEY, 1):
        on, off = at(bar), at(bar + 1)
        pitches = [midi(bass), *(midi(n) for n in upper.split())]
        parts = [(on, off, pitches)]
        if bar == 8:
            resolved = [pitches[0], pitches[1], midi("C#4"), pitches[3]]
            parts = [(on, at(bar, 3), pitches), (at(bar, 3), off, resolved)]
        for start, stop, chord in parts:
            for name, pitch in zip("BTAS", chord):
                line = lines[name]
                if line and line[-1][0] == pitch and abs(line[-1][2] - start) < 0.01:
                    line[-1] = (pitch, line[-1][1], stop, 0.0)
                else:
                    line.append((pitch, start, stop, 0.0))
    hum = Style(("u", "o"), ("pp", "slow_piano", "breathy"), attack=0.7, release=0.8, glide=0.22, vibrato=1.0,
                vib_cents=28, breath_db=-26, swell_db=3.0, phrase_bars=(2, 3), scoop=-18, dip_db=-2.0)
    singers = {"S": ["female8", "female4", "female1"], "A": ["female6", "female2", "female7"],
               "T": ["male9", "male6", "male3"], "B": ["male8", "male11", "male7"]}
    parts = {name: (singers[name], [lines[name]]) for name in "SATB"}
    x = sing_chords(library, parts, hum, LOOP_SAMPLES, True, "s5_hum", width=1.4)

    def closed_mouth(s):
        return dsp.peaking(dsp.peaking(dsp.butter(s, 3200, "lowpass", 2), 280, 1.1, 1.5), 750, 1.0, -2.0)

    return dsp.filtered(x, True, closed_mouth)
