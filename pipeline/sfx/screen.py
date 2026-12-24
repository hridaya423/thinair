"""Rank the downloaded candidates of every sound with earshot (CLAP match, AudioSet tags, realness).

Writes WORK/screen/<name>.json, best first. Already screened candidates are kept, so it can run while downloads land.
"""
import json
import sys
import warnings

import numpy as np

import dsp
from paths import RATE, RAW, WORK
from queries import NEEDS
from shortlist import PICKS, index

warnings.filterwarnings("ignore")

LOOP_SECONDS = 12.0
SHOT_MAX = {"bell_toll": 16.0, "ice_crack": 8.0, "snow_fall": 5.0, "whiteout": 8.0, "heartbeat": 1.2, "chough": 1.5,
            "tape_start": 2.0, "tape_stop": 1.5, "chair_wake": 4.0, "lamp_wake": 3.0, "wing_inflate": 3.0,
            "wing_collapse": 3.0, "roll_air": 2.0, "crash_snow": 4.0, "ui_move": 0.4, "ui_select": 0.6,
            "ui_back": 0.8,
            "window_wake": 1.5, "cable_catch": 1.0}
EVENTS_PER_FILE = 4
VOICE_OK = {"town_life"}
OFF_TARGET = ("Speech", "Music", "Vehicle", "Traffic noise, roadway noise", "Aircraft", "Bird", "Singing", "Dog",
              "Rain", "Synthesizer", "Sine wave")


def segments(name, x):
    kind = NEEDS[name][0]
    if kind == "loop":
        seconds = min(LOOP_SECONDS, len(x) / RATE - 0.5)
        return [(s, s + int(seconds * RATE), 0.0) for s in dsp.steady_windows(x, seconds, count=2)]
    found = dsp.events(x, SHOT_MAX.get(name, 2.5), min_gap=0.4 if name == "bell_toll" else 0.12)
    return [(a, b, snr) for a, b, _, snr in found[:EVENTS_PER_FILE] if b - a > 0.02 * RATE]


def normalised(x):
    """Judge every take at the same level: quiet field recordings otherwise read as silence."""
    return x * (0.7 / max(float(np.abs(x).max()), 1e-6))


class Ears:
    def __init__(self):
        from earshot import realness, vocab
        from earshot.models import ast, clap
        self.realness, self.vocab = realness, vocab.get()
        self.ast, self.clap = ast.get(), clap.get()

    def judge(self, name, clips):
        query = NEEDS[name][1]
        audio = self.clap.embed_audio(clips)
        match = self.vocab.scores(audio, [query])
        probs = self.ast.probs(clips)
        real = self.realness.score_clips(clips)
        for m, p, r in zip(match, probs, real):
            yield {
                "z": m[0]["z"],
                "tags": self.ast.top(p, 4),
                "off": {k: round(self.ast.prob_of(p, k), 2) for k in OFF_TARGET if k in self.ast.index
                        and self.ast.prob_of(p, k) > 0.08},
                "p_real": round(float(r["p_real"]), 2) if r else 0.0,
            }


def score(name, row):
    penalty = sum(max(0.0, v - 0.12) for k, v in row["off"].items()
                  if not (name in VOICE_OK and k == "Speech") and not (name == "chough" and k == "Bird")
                  and not (name in ("bell_toll",) and k == "Music"))
    quiet = max(0.0, 25 - row["snr"]) / 10 if NEEDS[name][0] == "shot" else 0.0
    return round(row["z"] + 2.0 * row["p_real"] - 6.0 * penalty - quiet, 2)


def screen(name, ears, known):
    path = WORK / "screen" / f"{name}.json"
    rows = json.loads(path.read_text("utf8")) if path.exists() else []
    done = {r["id"] for r in rows}
    for sid in map(int, PICKS[name].split()):
        source = RAW / f"{sid}.ogg"
        if sid in done or sid not in known or not source.exists():
            continue
        x = dsp.load(source)
        if len(x) < RATE // 10:
            continue
        spans = segments(name, x)
        if not spans:
            continue
        clips = [normalised(dsp.mono(x[a:b])) for a, b, _ in spans]
        for (a, b, snr), verdict in zip(spans, ears.judge(name, clips)):
            row = {"id": sid, "start": round(a / RATE, 3), "end": round(b / RATE, 3), "snr": round(snr, 1), **verdict,
                   "user": known[sid]["user"], "title": known[sid]["title"], "licence": known[sid]["licence"]}
            row["score"] = score(name, row)
            rows.append(row)
    rows.sort(key=lambda r: -r["score"])
    path.write_text(json.dumps(rows, indent=1), "utf8")
    return rows


def main(names):
    (WORK / "screen").mkdir(exist_ok=True)
    ears, known = Ears(), index()
    for name in names:
        rows = screen(name, ears, known)
        files = len({r["id"] for r in rows})
        print(name, files, "files", len(rows), "segments; best", rows[0]["score"] if rows else None, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or list(PICKS))
