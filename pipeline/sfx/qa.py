"""Measure the delivered files (decoded again with ffmpeg): levels, peaks, one-shot heads and tails, loop seams."""
import json
import re
import subprocess
import sys

import numpy as np

import dsp
from paths import OUT, RATE, WORK


def decode(path):
    info = subprocess.run(["ffprobe", "-v", "quiet", "-show_entries", "stream=channels,sample_rate", "-of", "csv=p=0",
                           str(path)], stdout=subprocess.PIPE, text=True, check=True).stdout.strip().split(",")
    rate, channels = int(info[0]), int(info[1])
    return dsp.load(path, channels), rate, channels


def ebur128(path):
    log = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af", "ebur128=peak=true", "-f",
                          "null", "-"], stderr=subprocess.PIPE, text=True, errors="replace", check=True).stderr
    summary = log[log.rfind("Summary:"):]
    loud = re.search(r"I:\s+(-?[\d.]+) LUFS", summary)
    peak = re.search(r"Peak:\s+(-?[\d.]+) dBFS", summary)
    return float(loud.group(1)), float(peak.group(1))


def seam(x):
    """Each measure at the wrap point, as the share of positions inside the file that are rougher than it."""
    m = dsp.mono(x).astype(np.float64)
    ring = np.concatenate([m[-RATE:], m, m[:RATE]])
    d = np.diff(ring)
    wrap = RATE + len(m) - 1
    out = {"jump": float(np.mean(np.abs(d[RATE:wrap]) > abs(d[wrap])))}
    click = np.abs(np.diff(ring, 2))
    n = int(0.004 * RATE)
    energy = np.sqrt(np.convolve(click ** 2, np.ones(n) / n, "same"))
    at_seam = energy[wrap - n // 2: wrap + n // 2].max()
    blocks = energy[RATE: RATE + len(m) // n * n].reshape(-1, n).max(axis=1)
    out["click"] = float(np.mean(blocks > at_seam))
    size, hop = int(0.1 * RATE), int(0.05 * RATE)
    window = np.hanning(size)

    floor = 1e-6 * np.mean(ring ** 2) * np.sum(window ** 2)

    def spectrum(i):
        """Floored 60 dB under the file's level: what the codec does below that cannot be heard."""
        return 10 * np.log10(np.abs(np.fft.rfft(ring[i:i + size] * window))[2:1600] ** 2 + floor)

    def change(i):
        a, b = spectrum(i - size), spectrum(i)
        level = abs(10 * np.log10(np.mean(ring[i - size:i] ** 2) + 1e-12)
                    - 10 * np.log10(np.mean(ring[i:i + size] ** 2) + 1e-12))
        return level, float(np.mean(np.abs(a - b)))

    inside = np.array([change(i) for i in range(RATE + size, RATE + len(m) - size, hop)])
    at = change(wrap + 1)
    out["level"] = float(np.mean(inside[:, 0] > at[0]))
    out["spectrum"] = float(np.mean(inside[:, 1] > at[1]))
    out["level_db"] = round(at[0], 2)
    return {k: round(v, 3) for k, v in out.items()}


def measure(name, entry, file):
    x, rate, channels = decode(OUT / file)
    peak = float(np.abs(x).max())
    row = {"file": file, "rate": rate, "channels": channels, "seconds": round(len(x) / rate, 3),
           "true_peak": round(dsp.true_peak(x), 2)}
    loud, ff_peak = ebur128(OUT / file)
    row["ffmpeg_lufs"], row["ffmpeg_peak"] = loud, ff_peak
    if entry["loop"]:
        row["lufs"] = round(dsp.loudness_integrated(x), 2)
        row["seam"] = seam(x)
        lv = dsp.levels(x, 0.5)
        row["level_range_db"] = round(float(lv.max() - lv.min()), 1)
    else:
        row["lufs"] = round(dsp.loudness_momentary_max(x), 2)
        env = dsp.envelope(x, 1.0)
        row["onset_ms"] = round(float(np.argmax(env >= env.max() * 10 ** (-26 / 20))) / RATE * 1000, 1)
        row["head_db"] = round(float(dsp.db(np.abs(x[: int(0.0005 * RATE)]).max() / peak)), 1)
        row["tail_db"] = round(float(dsp.db(np.abs(x[-int(0.005 * RATE):]).max() / peak)), 1)
    return row


def problems(name, entry, row):
    found = []
    if row["rate"] != RATE or row["channels"] != entry["channels"]:
        found.append("format")
    if row["true_peak"] > -1.5:
        found.append(f"true peak {row['true_peak']}")
    if entry["loop"]:
        if abs(row["lufs"] + 23) > 0.6:
            found.append(f"loudness {row['lufs']}")
        if not 8 <= row["seconds"] <= 20:
            found.append("length")
        s = row["seam"]
        found += [f"seam {k} rougher than all but {s[k]:.1%}" for k in ("jump", "click", "level", "spectrum")
                  if s[k] < 0.01]
    else:
        if not -26.6 <= row["lufs"] <= -13.4:
            found.append(f"loudness {row['lufs']}")
        if row["onset_ms"] > 5:
            found.append(f"onset {row['onset_ms']} ms")
        if row["head_db"] > -20:
            found.append(f"head {row['head_db']} dB")
        if row["tail_db"] > -35:
            found.append(f"tail {row['tail_db']} dB")
    return found


def main(names):
    table = json.loads((OUT / "sfx.json").read_text("utf8"))
    path = WORK / "qa.json"
    report = json.loads(path.read_text("utf8")) if path.exists() else {}
    for name in names or table:
        entry = table[name]
        report[name] = [measure(name, entry, f) for f in entry["files"]]
        for row in report[name]:
            notes = problems(name, entry, row)
            extra = row.get("seam") or {k: row[k] for k in ("onset_ms", "head_db", "tail_db")}
            print(f"{row['file']:24} {row['lufs']:6.1f} tp {row['true_peak']:5.1f} {row['seconds']:6.2f}s {extra}"
                  + (f"  !! {'; '.join(notes)}" if notes else ""), flush=True)
        path.write_text(json.dumps(report, indent=1), "utf8")


if __name__ == "__main__":
    main(sys.argv[1:])
