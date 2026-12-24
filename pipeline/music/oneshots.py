"""The answers to the Call, the finale, the call itself and the window notes."""

import numpy as np

import arrange
import choir
import dsp
import score
from arrange import Desk, sing_chords
from choir import Style
from dsp import SR
from score import BAR, BEAT, midi

# chord: basses, tenors, altos, sopranos, then the low brass
ANSWER_VOICES = {
    "Dm9": ("D2 A2", "F3 A3", "D4 F4", "A4 E5", "D2 A2 D3"),
    "Bbmaj9": ("Bb2 F3", "A3 D4", "F4 A4", "C5 D5", "Bb1 F2 D3"),
    "Fadd9/A": ("A2 F3", "A3 C4", "F4 G4", "C5 A5", "A1 F2 C3"),
    "C": ("C3 G2", "C4 E4", "G4 G4", "C5 E5", "C2 G2 E3"),
    "Gm9": ("G2 D3", "Bb3 D4", "F4 A4", "A4 D5", "G1 D2 Bb2"),
    "Dm/F": ("F2 D3", "A3 D4", "D4 F4", "A4 D5", "F2 A2 D3"),
    "Ebmaj7#11": ("Eb2 Bb2", "G3 D4", "Bb3 G4", "A4 D5", "Eb2 Bb2 G3"),
    "A": ("A2 E3", "A3 C#4", "E4 A4", "C#5 E5", "A1 E2 C#3"),
}
ANSWER_SINGERS = {"S": ["female5", "female8", "female2", "female9", "female3"],
                  "A": ["female1", "female3", "female4", "female6", "female7"],
                  "T": ["male9", "male6", "male7", "male3", "male4"],
                  "B": ["male8", "male11", "male8", "male1", "male8"]}
ANSWER_SECONDS = 6.0


def curve(samples, points):
    t = np.arange(samples) / SR
    times, levels = zip(*points)
    return dsp.gain(np.interp(t, times, levels)).astype(np.float32)[:, None]


def answer(library, players, name):
    samples = round(ANSWER_SECONDS * SR)
    *parts, brass = ANSWER_VOICES[name]
    style = Style(("a",), arrange.STRONG, attack=0.08, release=1.8, glide=0.08, vibrato=1.0, breath_db=None,
                  swell_db=0.0, scoop=-25)
    choir_parts = {}
    for key, text in zip("BTAS", parts):
        choir_parts[key] = (ANSWER_SINGERS[key], [[(midi(n), 0.0, 4.2, 0.0)] for n in text.split()])
    voices = sing_chords(library, choir_parts, style, samples, False, "answer" + name, width=1.6)
    voices *= curve(samples, [(0, 0), (0.1, -1.5), (0.6, 2.0), (1.6, 0.0), (3.0, -5.0), (4.5, -12), (6, -20)])
    desk = Desk(players, "answer" + name, samples, wrap=False)
    low, mid, high = brass.split()
    desk.note("tuba", midi(low), 0.0, 2.2, -6, 0.3, 0.6, layer=1, attack=0.07, release=1.4, loose=0.004)
    desk.note("trombone", midi(mid), 0.0, 2.1, -10, -0.3, 0.6, layer=1, attack=0.08, release=1.4, loose=0.006)
    desk.note("trombone", midi(high), 0.0, 2.0, -12, 0.15, 0.6, layer=1, attack=0.09, release=1.4, loose=0.006)
    desk.note("horn", midi(high) + 12, 0.0, 2.2, -13, -0.5, 0.6, layer=1, attack=0.1, release=1.6, loose=0.008)
    desk.bus[:] *= curve(samples, [(0, -2), (0.6, -0.5), (2.4, -7.0), (6, -10)])
    desk.hit("drum_deep", 0.004, -1, 0.0, semitones=-1.0, loose=0.0, tone=1200)
    return voices, desk.bus


FINALE_SECONDS = 30.0
FINALE_THEME = ("A4:2 D5:1 E5:1 | F#5:3 E5:1 | D5:4 | r:1 D5:1 E5:1 F#5:1 | A5:3 G5:1 | E5:2 C#5:2 | D5:8")
FINALE_CHORDS = [
    ("D", "D3", "A3 D4 F#4"), ("G/D", "D3", "B3 D4 G4"), ("A/D", "D3", "A3 C#4 E4"), ("Bm", "B2", "B3 D4 F#4"),
    ("Em7", "E3", "B3 D4 G4"), ("A", "A2", "A3 C#4 E4"), ("D", "D3", "A3 D4 F#4"), ("D", "D3", "A3 D4 F#4"),
]
SWELL = [(0, -7), (4.8, -4), (9.6, -0.5), (12.0, -2), (14.4, 1.0), (19.2, 0.0), (30, -3)]


def finale_theme():
    out, beat = [], 0.0
    for cell in FINALE_THEME.split("|"):
        for token in cell.split():
            name, _, beats = token.partition(":")
            if name != "r":
                out.append((midi(name), beat * BEAT, (beat + float(beats)) * BEAT, 0.0))
            beat += float(beats)
    assert beat == 32
    return out


def finale(library, players):
    samples = round(FINALE_SECONDS * SR)
    theme = finale_theme()
    end = 8 * BAR
    bass, alto, tenor = [], [], []
    for bar, (_, low, upper) in enumerate(FINALE_CHORDS):
        a, b, c = upper.split()
        on, off = bar * BAR, end if bar >= 6 else (bar + 1) * BAR
        if bar < 7:
            bass.append((midi(low), on, off, 0.0))
            alto.append((midi(c), on, off, 0.0))
            tenor.append((midi(b), on, off, 0.0))
    style = Style(("a",), arrange.STRONG, attack=0.14, release=0.9, glide=0.09, vibrato=1.0, breath_db=-24,
                  swell_db=2.0, dip_db=-2.0)
    under = [(m - 12, on, off, db) for m, on, off, db in theme]
    deep = [(midi("D2"), 6 * BAR, end, 0.0)]
    parts = {
        "S": (["female5", "female8", "female2", "female9"], [theme]),
        "A": (["female1", "female3", "female4"], [alto, [(midi("A4"), 6 * BAR, end, 0.0)]]),
        "T": (["male9", "male6", "male7", "male3"], [under, tenor]),
        "B": (["male8", "male11", "male8", "male1", "male8"], [bass, deep]),
    }
    voices = sing_chords(library, parts, style, samples, False, "finale", width=1.6)
    desk = Desk(players, "finale", samples, wrap=False)
    for bar, (_, low, upper) in enumerate(FINALE_CHORDS[:7]):
        a, b, c = (midi(n) for n in upper.split())
        on = bar * BAR
        dur = 2 * BAR if bar == 6 else BAR
        how = dict(layer=1, attack=0.2, release=1.2, loose=0.02)
        desk.note("basses", midi(low) - 12, on, dur, -7, 0.45, **{**how, "layer": 2})
        desk.note("celli", midi(low), on, dur, -7, 0.3, **how)
        desk.note("celli", a, on, dur, -10, 0.22, **how)
        desk.note("violas", b, on, dur, -9, 0.05, **how)
        desk.note("violins", c, on, dur, -10, -0.25, **how)
        desk.note("horn", a, on, dur, -11, 0.45, 0.6, layer=1 if bar < 4 else 2, attack=0.12, release=1.2)
        desk.note("horn", b, on, dur, -12, 0.3, 0.6, layer=1 if bar < 4 else 2, attack=0.14, release=1.2)
        if bar >= 4:
            desk.note("tuba", midi(low) - 12, on, dur, -10, 0.4, 0.6, layer=1, attack=0.1, release=1.2)
            desk.note("trombone", midi(low), on, dur, -13, -0.4, 0.6, layer=1, attack=0.12, release=1.2)
    desk.legato("violins", theme, -7, -0.45, 0.8, layer=1, attack=0.14, release=0.5, slide=0.25)
    desk.legato("solo_violin", [(m + 12, on, off, db) for m, on, off, db in theme], -15, -0.3, 0.6, layer=1,
                attack=0.16, release=0.5, vibrato=8, slide=0.3)
    desk.legato("violas", under, -10, 0.15, 0.8, layer=1, attack=0.18, release=0.5)
    for bar, db in ((0, -8), (4, -5), (6, -1)):
        desk.hit("drum_deep", bar * BAR, db, 0.0, semitones=-1.0, loose=0.003)
    for k, name in enumerate(("D4", "A4", "F#4", "D5")):
        desk.note("bells", midi(name), 6 * BAR + 0.02 + 0.6 * k * BEAT, 6.0, -10 - k, -0.35 + 0.25 * k, 0.6,
                  layer=2, attack=0.001, release=3.0, loose=0.004, cents=1)
    for k, name in enumerate(("D3", "A3", "D4", "F#4", "A4", "D5", "F#5", "A5", "D6")):
        desk.note("harp", midi(name), 6 * BAR + k * 0.07, 3.0, -11, -0.5, 0.6, attack=0.002, release=3.0,
                  loose=0.003, cents=1)
    for k, name in enumerate(("D6", "F#6", "A6")):
        desk.note("glock", midi(name), 6 * BAR + 0.3 + k * 0.15, 3.0, -17, 0.5, 0.5, attack=0.001,
                  release=2.0, cents=1)
    swell = curve(samples, SWELL)
    return voices * swell * float(dsp.gain(3.0)), desk.bus * swell


def call(library, room):
    samples = round(6.5 * SR)
    style = Style(("a",), ("vibrato", "slow_forte", "forte", "straight", "messa"), attack=0.05, release=0.2,
                  glide=0.05, vibrato=0.6, breath_db=None, swell_db=1.0, scoop=-30, dip_db=-1.0)
    notes = [(midi("A4"), 0.03, 0.25, 0.0), (midi("D5"), 0.25, 0.47, 0.5), (midi("E5"), 0.47, 0.93, 1.5)]
    dry = choir.sing(library, choir.Chair("female2"), notes, style, samples, False, choir.seeded("call"))
    out = room.place(dry, 0.1, 3.0, False)
    for delay, level, tone in ((1.2, -9, 3000), (2.4, -15, 2000), (3.6, -21, 1300)):
        echo = dsp.butter(dsp.butter(dry, tone, "lowpass"), 300, "highpass")
        far = echo + 0.35 * room.wet(echo, 4.0, False, channel=1)
        dsp.add_at(out, round(delay * SR), far * float(dsp.gain(level)), False)
    return dsp.fade(out, 0.0, 1.2)


def ignite(players, pitch):
    samples = round(2.0 * SR)
    bus = np.zeros(samples, dtype=np.float32)
    harp = players.note("harp", pitch, 1.2, 1, 0.001, 0.8, 0.0).mean(axis=1)
    bell = pitch if pitch >= 79 else pitch + 12
    glock = players.note("glock", bell, 1.2, 0, 0.001, 0.8, 0.0).mean(axis=1)
    glass = players.note("glass", pitch + 12, 0.9, 1, 0.02, 0.9, 0.0).mean(axis=1)
    glass = dsp.butter(glass, 900, "highpass")
    for x, db in ((harp, 0.0), (glock, -11.0), (glass, -19.0)):
        peak = max(np.abs(x[: SR // 4]).max(), 1e-6)
        dsp.add_at(bus, 0, x * float(dsp.gain(db) / peak), False)
    bus = dsp.butter(bus, 180, "highpass")
    bus = dsp.fade(bus, 0.001, 0.5)
    return bus * float(0.085 / dsp.rms(bus[: int(0.35 * SR)]))


def answers(library, players):
    return {name: answer(library, players, name) for name in score.ANSWERS}
