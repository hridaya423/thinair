"""Render the whole score from docs/SCORE.md into .cache/audio/full-score/.

    python render.py <source dir>                 everything
    python render.py <source dir> --mix           reuse cached dry stems, redo room, balance and encoding
    python render.py <source dir> --stems a,b     re-render only these dry stems, then mix

<source dir> is what fetch.py filled and analyse.py indexed.
"""

import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyloudnorm
from scipy import ndimage, signal

import arrange
import choir
import dsp
import oneshots
import orchestra
import score
import space
from dsp import SR

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / ".cache" / "audio" / "full-score"
PREVIEWS = OUT / "previews"

VOICES = [f"voice_{v}" for v in range(1, 9)]
BEDS = {"I": ["s1_bed", "s1_felt"], "II": ["s2_bed", "s2_pulse", "s2_low"],
        "III": ["s3_bed", "s3_pulse", "s3_low", "s3_lift"], "IV": ["s4_air"],
        "V": ["s5_felt", "s5_cello", "s5_hum"]}
LOOPS = VOICES + [name for names in BEDS.values() for name in names]
ANSWERS = [f"answer_{i}" for i in range(1, 9)]
IGNITE = [f"ignite_{i:02d}" for i in range(len(score.IGNITE))]
SHOTS = ANSWERS + ["finale", "call"] + IGNITE

# Relative stem loudness (LUFS) before the common gain that brings section III plus eight voices to TARGET.
LEVEL = {"voice_1": -20.5, "voice_2": -23.5, "voice_3": -23.5, "voice_4": -23.0, "voice_5": -29.5,
         "voice_6": -26.0, "voice_7": -24.0, "voice_8": -24.0,
         "s1_bed": -29.0, "s1_felt": -30.0, "s2_bed": -25.0, "s2_pulse": -28.0, "s2_low": -29.0,
         "s3_bed": -22.5, "s3_pulse": -26.0, "s3_low": -24.0, "s3_lift": -25.5,
         "s4_air": -33.0, "s5_felt": -25.0, "s5_cello": -21.5, "s5_hum": -26.0}
TARGET = -14.0
STEM_PEAK_DB = -3.2
SHOT_LOUDNESS = {**{name: -13.0 for name in ANSWERS}, "finale": -14.5, "call": -18.0}
SHOT_PEAK_DB = -1.8


@lru_cache(maxsize=None)
def tools(source):
    return choir.Library(source), orchestra.Orchestra(source), space.Room(source)


def dry(job):
    """One stem before the room. Returns (name, {layer: array})."""
    source, name = job
    library, players, room = tools(source)
    library.used.clear()
    players.turn.clear()
    if name.startswith("voice_"):
        voice = int(name[-1])
        written, _ = score.written_lines()
        mono, takes = arrange.sing_voice(library, voice, written[voice])
        layers = {"main": mono, "takes": np.stack(takes)}
    elif name == "s1_bed":
        bed, horn = arrange.s1_bed(library, players)
        layers = {"main": bed, "far": horn}
    elif name == "s4_air":
        glass, sung = arrange.s4_air(library, players)
        layers = {"main": glass, "far": sung}
    elif name.startswith("s"):
        layers = {"main": getattr(arrange, name)(library, players)}
    elif name.startswith("answer_"):
        sung, played = oneshots.answer(library, players, score.ANSWERS[int(name[-1]) - 1])
        layers = {"main": sung, "far": played}
    elif name == "finale":
        sung, played = oneshots.finale(library, players)
        layers = {"main": sung, "far": played}
    elif name == "call":
        layers = {"main": oneshots.call(library, room)}
    else:
        layers = {"main": oneshots.ignite(players, score.IGNITE[int(name[-2:])])}
    return name, layers


def placed(name, layers, room):
    """Put one dry stem into the cathedral."""
    main = layers["main"]
    if name.startswith("voice_"):
        voice = int(name[-1])
        x = room.place(main, arrange.DISTANCE[voice], 4.3, True, channel=voice % 2)
        return dsp.filtered(x, True, lambda s: voice_eq(s, voice))
    if name == "call" or name.startswith("ignite"):
        return main
    if name.startswith("answer_"):
        return (room.place(main, 0.42, 6.5, False) + room.place(layers["far"], 0.5, 6.5, False)) * ending(main, 0.9)
    if name == "finale":
        x = room.place(main, 0.5, 6.0, False) + room.place(layers["far"], 0.45, 6.0, False)
        return x * ending(main, 4.0)
    distance = {"s1_bed": 0.5, "s1_felt": 0.3, "s2_bed": 0.45, "s2_pulse": 0.36, "s2_low": 0.35, "s3_bed": 0.48,
                "s3_pulse": 0.36, "s3_low": 0.4, "s3_lift": 0.42, "s4_air": 0.8, "s5_felt": 0.25,
                "s5_cello": 0.28, "s5_hum": 0.4}[name]
    rt = 5.5 if name.startswith(("s4", "s5")) else 3.8
    x = room.place(main, distance, rt, True)
    if "far" in layers:
        x = x + room.place(layers["far"], 0.92, rt + 0.8, True)
    return dsp.filtered(x, True, lambda s: dsp.shelf(dsp.butter(s, 32, "highpass"), 5500, 2.5))


def voice_eq(x, voice):
    """Clear the mud under each range and give back the presence and air that the long room takes."""
    low = {1: 160, 2: 130, 3: 100, 4: 55, 5: 300, 6: 130, 7: 100, 8: 45}[voice]
    x = dsp.butter(x, low, "highpass")
    x = dsp.peaking(x, 2700, 0.7, 1.0 if voice in (5, 6, 8) else 3.0)
    if voice == 5:
        return dsp.butter(x, 6500, "lowpass")
    return dsp.shelf(x, 7000, 2.5)


def ending(x, seconds):
    n = len(x)
    tail = int(seconds * SR)
    curve = np.ones(n, dtype=np.float32)
    curve[-tail:] = np.cos(np.linspace(0, np.pi / 2, tail)) ** 2
    return curve[:, None]


def loudness(x):
    return pyloudnorm.Meter(SR).integrated_loudness(x if x.ndim == 2 else np.stack([x, x], axis=1))


def true_peak_db(x):
    return float(dsp.db(np.abs(signal.resample_poly(x, 4, 1, axis=0)).max()))


def limit(x, ceiling_db, loop):
    """Look-ahead peak limiter on the 4x oversampled peak; circular for loops so the seam stays untouched."""
    over = np.abs(signal.resample_poly(x, 4, 1, axis=0))
    over = over if over.ndim == 1 else over.max(axis=1)
    peak = over[: len(x) * 4].reshape(len(x), 4).max(axis=1)
    need = np.minimum(1.0, dsp.gain(ceiling_db - 0.15) / np.maximum(peak, 1e-9))
    mode = "wrap" if loop else "nearest"
    window = int(0.012 * SR)
    held = ndimage.minimum_filter1d(need, 2 * window + 1, mode=mode)
    smooth = ndimage.uniform_filter1d(held, window, mode=mode)
    return x * smooth.astype(np.float32).reshape((-1,) + (1,) * (x.ndim - 1))


def both(x):
    return x if x.ndim == 2 else np.stack([x, x], axis=1)


def balance(stems):
    """Set each stem's level, find the common gain for section III + eight voices, then hold the peaks."""
    for name in LOOPS:
        stems[name] = stems[name] * float(dsp.gain(LEVEL[name] - loudness(stems[name])))
    full = sum(both(stems[n]) for n in VOICES + BEDS["III"])
    common = TARGET - loudness(full)
    for _ in range(3):
        trial = {n: limit(stems[n] * float(dsp.gain(common)), STEM_PEAK_DB, True) for n in LOOPS}
        common += TARGET - loudness(sum(both(trial[n]) for n in VOICES + BEDS["III"]))
    for name in LOOPS:
        stems[name] = limit(stems[name] * float(dsp.gain(common)), STEM_PEAK_DB, True)
    for name, target in SHOT_LOUDNESS.items():
        window = stems[name][: 4 * SR] if name.startswith("answer") else stems[name]
        stems[name] = limit(stems[name] * float(dsp.gain(target - loudness(window))), SHOT_PEAK_DB, False)
    peak = max(np.abs(stems[n]).max() for n in IGNITE)
    for name in IGNITE:
        stems[name] = stems[name] * float(dsp.gain(-4.0) / peak)
    return stems, common


def encode(x, path, loop=False):
    """Vorbis in ogg. For a loop, keep the quality setting whose coding error leaves the smallest step at the seam."""
    channels = 1 if x.ndim == 1 else x.shape[1]
    x = x.astype(np.float32)
    best = None
    for quality in ("7", "8", "9") if loop else ("7",):
        data = subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", str(channels), "-i", "-",
                               "-c:a", "libvorbis", "-q:a", quality, "-f", "ogg", "-"], input=x.tobytes(),
                              capture_output=True, check=True).stdout
        error = 0.0
        if loop:
            raw = subprocess.run(["ffmpeg", "-v", "error", "-i", "-", "-f", "f32le", "-"], input=data,
                                 capture_output=True, check=True).stdout
            diff = np.frombuffer(raw, dtype=np.float32).reshape(-1, channels) - x.reshape(-1, channels)
            error = float(np.abs(np.diff(np.concatenate([diff[-4:], diff[:4]]), axis=0)).max())
        if best is None or error < best[0]:
            best = error, data
    part = path.with_name(path.name + ".part")
    part.write_bytes(best[1])
    for wait in (0.5, 1, 2, 4, 8):
        try:
            return part.replace(path)
        except OSError:
            time.sleep(wait)
    part.replace(path)


def manifest():
    section_of = {name: key for key, names in BEDS.items() for name in names}
    section_of.update({name: "voices" for name in VOICES})
    stems = {name: {"file": f"{name}.ogg", "section": section_of.get(name, "oneshot"),
                    "channels": 1 if name in VOICES + IGNITE + ["call"] else 2, "gain": 1.0}
             for name in LOOPS + SHOTS}
    return {"bpm": score.BPM, "bars": score.BARS, "loopSeconds": score.LOOP_SECONDS, "stems": stems,
            "answers": score.ANSWERS, "chordByBar": [answer for _, answer, _, _ in score.LOOP_A],
            "ignite": score.IGNITE}


def previews(stems):
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    mixes = {"I_1voice": BEDS["I"] + VOICES[:1], "II_3voices": BEDS["II"] + VOICES[:3],
             "III_8voices": BEDS["III"] + VOICES, "V_complete": BEDS["V"]}
    for name, parts in mixes.items():
        loop = sum(both(stems[n]) for n in parts)
        twice = dsp.fade(np.concatenate([loop, loop]), 0.02, 2.0)
        encode(limit(twice, -1.3, False), PREVIEWS / f"preview_{name}.ogg")


def main():
    source = sys.argv[1]
    cache = Path(source) / "dry"
    cache.mkdir(exist_ok=True)
    wanted = LOOPS + SHOTS
    if "--mix" in sys.argv:
        wanted = []
    if "--stems" in sys.argv:
        wanted = sys.argv[sys.argv.index("--stems") + 1].split(",")
    with ProcessPoolExecutor(8) as pool:
        for name, layers in pool.map(dry, [(source, n) for n in wanted]):
            np.savez(cache / f"{name}.npz", **layers)
            print("dry", name, flush=True)
    room = space.Room(source)
    stems = {}
    for name in LOOPS + SHOTS:
        with np.load(cache / f"{name}.npz") as layers:
            stems[name] = placed(name, {k: layers[k] for k in layers.files if k != "takes"}, room)
    stems, common = balance(stems)
    OUT.mkdir(parents=True, exist_ok=True)
    mixed = Path(source) / "mixed"
    mixed.mkdir(exist_ok=True)
    for name, x in stems.items():
        encode(x, OUT / f"{name}.ogg", name in LOOPS)
        np.save(mixed / f"{name}.npy", x.astype(np.float32))
    (OUT / "music.json").write_text(json.dumps(manifest(), indent=1), encoding="utf-8")
    previews(stems)
    print(f"done, common gain {common:+.2f} dB")


if __name__ == "__main__":
    main()
