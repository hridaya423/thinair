"""Earshot readings, run with earshot's own interpreter: realness and three "real or synthetic" matches per file.

Usage: <earshot python> ears.py <out.json> <audio files...>
"""

import json
import sys
from pathlib import Path

from earshot import api

QUERIES = [
    ("real people singing together in a church", ["a synthesizer playing a choir sound", "a synth pad"]),
    ("a cathedral choir singing ah", ["an old synthesizer choir patch", "a mellotron choir"]),
    ("an a cappella vocal ensemble, live recording", ["a sampled choir from a keyboard", "electronic music"]),
]


def reading(path):
    real = api.realness(path)
    matches = []
    for query, alts in QUERIES:
        found = api.match(path, query, alts=alts)
        matches.append({"query": query, "z": round(found["z"], 1), "p": round(found["p_vs_alts"], 2)})
    return {"name": Path(path).stem, "p_real": round(real["p_real"], 3), "match": matches}


def main():
    rows = []
    for path in sys.argv[2:]:
        rows.append(reading(path))
        cells = " | ".join(f"z {m['z']:+.1f} p {m['p']:.2f}" for m in rows[-1]["match"])
        print(f"{rows[-1]['name']:20s} p_real {rows[-1]['p_real']:.2f} | {cells}")
    Path(sys.argv[1]).write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
