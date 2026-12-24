"""Measure shipped music with verify.py or the complete offline score with verify.py <source dir> <report dir> --full."""

import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy import ndimage, signal

import dsp
import score
from dsp import SR
from render import BEDS, IGNITE, LOOPS, OUT, SHOTS, VOICES, both, loudness, true_peak_db

LOOP_SAMPLES = 1_843_200


def decode(path, channels):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-"], capture_output=True,
                         check=True).stdout
    x = np.frombuffer(raw, dtype=np.float32)
    return x if channels == 1 else x.reshape(-1, channels)


def seam(x):
    """The wrap-around step and spectrum, set against every other place in the loop."""
    mono = x if x.ndim == 1 else x.mean(axis=1)
    steps = np.abs(np.diff(mono))
    across = abs(mono[0] - mono[-1])
    local = np.abs(np.diff(np.concatenate([mono[-480:], mono[:480]]))).max() + 1e-12
    n = 4096
    ring = np.concatenate([mono[-n:], mono, mono[:n]])

    def jump(at):
        a = np.abs(np.fft.rfft(ring[at - n:at] * np.hanning(n)))
        b = np.abs(np.fft.rfft(ring[at:at + n] * np.hanning(n)))
        floor = max(a.max(), b.max()) * 1e-3 + 1e-9
        return float(np.mean(np.abs(20 * np.log10((a + floor) / (b + floor)))))

    here = jump(n)
    others = np.array([jump(at) for at in np.arange(1, 160) * (len(mono) // 160) + n])
    residue = np.diff(np.concatenate([mono[-64:], mono[:64]]), 2)
    everywhere = np.abs(np.diff(mono, 2))
    return {"step": float(across), "step_percentile": float((steps < across).mean() * 100),
            "seam_curvature_vs_p999": float(np.abs(residue[60:66]).max() / (np.percentile(everywhere, 99.9) + 1e-12)),
            "spectral_jump_db": here, "typical_jump_db": float(np.median(others)),
            "jump_percentile": float((others < here).mean() * 100), "local_max_step": float(local)}


def clicks(x):
    """Samples whose second difference stands far above everything within 20 ms (isolated spikes)."""
    mono = x if x.ndim == 1 else x.mean(axis=1)
    d = np.abs(np.diff(mono, 2))
    peak = float(np.abs(mono).max())
    block = 480
    n = len(d) // block * block
    tops = d[:n].reshape(-1, block).max(axis=1)
    around = ndimage.median_filter(tops, 5)
    spikes = (tops > 8 * around) & (tops > 0.02 * peak)
    fine = []
    for k in np.flatnonzero(spikes):
        seg = d[k * block:(k + 1) * block]
        if (seg > seg.max() * 0.3).sum() <= 6:
            fine.append(float(k * block / SR))
    return fine


def partial_cents(x, start, stop, hz):
    """Cents of the strongest partial near the target, from the first three harmonics, in [start, stop) seconds."""
    part = x[int(start * SR):int(stop * SR)]
    window = np.hanning(len(part))
    nfft = 1 << int(np.ceil(np.log2(len(part) * 8)))
    spectrum = np.abs(np.fft.rfft(part * window, nfft))
    found, weights = [], []
    for harmonic in (1, 2, 3):
        lo, hi = (int(hz * harmonic * 2 ** (c / 1200) * nfft / SR) for c in (-55, 55))
        if hi + 2 >= len(spectrum):
            break
        band = spectrum[lo:hi + 1]
        k = lo + int(np.argmax(band))
        if k <= lo or k >= hi:
            continue
        near = spectrum[lo:hi + 1] ** 2
        freqs = np.arange(lo, hi + 1) * SR / nfft
        keep = near > near.max() * 0.1
        centre = float((freqs[keep] * near[keep]).sum() / near[keep].sum())
        found.append(1200 * np.log2(centre / (hz * harmonic)))
        weights.append(spectrum[k])
    if not found:
        return None
    return float(np.average(found, weights=weights))


def pitch_table(audio):
    voices, _ = score.written_lines()
    out = {}
    for v in range(1, 9):
        errs = []
        x = audio[f"voice_{v}"]
        twice = np.concatenate([x, x])
        for m, b, d in score.sounding(voices[v]):
            on, off = b * score.BEAT, (b + d) * score.BEAT
            if off - on < 0.45:
                continue
            cents = partial_cents(twice, on + 0.14, off - 0.08, float(dsp.midi_hz(m)))
            if cents is not None:
                errs.append(cents)
        out[f"voice_{v}"] = {"notes": len(errs), "median_cents": float(np.median(errs)),
                             "median_abs_cents": float(np.median(np.abs(errs))),
                             "p90_abs_cents": float(np.percentile(np.abs(errs), 90))}
    return out


def chair_pitch(source):
    """Median f0 of every singer's own dry take against the score, in cents."""
    voices, _ = score.written_lines()
    out = {}
    for v in range(1, 9):
        takes = np.load(Path(source) / "dry" / f"voice_{v}.npz")["takes"]
        errs = []
        for take in takes:
            f0, ap, level = dsp.f0_track(np.concatenate([take, take[:SR]]), fmin=55, fmax=1400)
            times = np.arange(len(f0)) * 0.01
            for m, b, d in score.sounding(voices[v]):
                on, off = b * score.BEAT, (b + d) * score.BEAT
                sel = (times > on + 0.14) & (times < off - 0.1) & (ap < 0.3) & (level > level.max() * 0.05)
                if sel.sum() >= 15:
                    cents = 100 * (dsp.hz_midi(f0[sel]) - m)
                    cents = cents[np.abs(cents) < 250]
                    if len(cents) >= 10:
                        errs.append(float(np.median(cents)))
        out[f"voice_{v}"] = {"notes": len(errs), "median_abs_cents": float(np.median(np.abs(errs))),
                             "median_cents": float(np.median(errs))}
    return out


def voice_onsets(source):
    """When each written pitch change happens in the dry voice: the new note's partials overtake the old one's."""
    voices, _ = score.written_lines()
    out = {}
    for v in range(1, 9):
        x = np.load(Path(source) / "dry" / f"voice_{v}.npz")["main"]
        ring = np.concatenate([x[-SR:], x, x[:SR]])
        notes = score.sounding(voices[v])
        offsets = []
        for i, (m, b, _) in enumerate(notes):
            previous = notes[i - 1]
            on = b * score.BEAT
            after_rest = abs((previous[1] + previous[2]) * score.BEAT % score.LOOP_SECONDS - on % score.LOOP_SECONDS) > 0.01
            if not after_rest and previous[0] == m:
                continue
            times = np.arange(-0.2, 0.2001, 0.005)
            size = 4096 if m < 60 else 2048
            new, old = [], []
            for shift in times:
                c = int((on + shift + 1) * SR)
                frame = ring[c - size // 2:c + size // 2] * np.hanning(size)
                spectrum = np.abs(np.fft.rfft(frame, 16384))
                for target, bucket in ((m, new), (previous[0], old)):
                    hz = float(dsp.midi_hz(target))
                    total = 0.0
                    for h in (1, 2, 3):
                        lo, hi = (int(hz * h * 2 ** (c_ / 12) * 16384 / SR) for c_ in (-0.5, 0.5))
                        total += spectrum[lo:hi + 2].max()
                    bucket.append(total)
            new, old = np.array(new), np.array(old)
            if after_rest:
                trace = new / (np.median(new[-20:]) + 1e-9)
                threshold = 0.5
            else:
                if abs(previous[0] - m) < 2:
                    continue
                trace = new / (new + old + 1e-9)
                threshold = 0.5
            above = np.flatnonzero((trace[1:] >= threshold) & (trace[:-1] < threshold))
            if len(above):
                best = above[np.argmin(np.abs(times[above + 1]))]
                offsets.append(times[best + 1] * 1000)
        out[f"voice_{v}"] = {"events": len(offsets), "median_ms": float(np.median(offsets)),
                             "median_abs_ms": float(np.median(np.abs(offsets)))}
    return out


def pulse_onsets(source, name, division):
    """For every grid position, where the dry stem's envelope climbs through half of the note that starts there."""
    x = np.load(Path(source) / "dry" / f"{name}.npz")["main"]
    mono = x.mean(axis=1) if x.ndim == 2 else x
    env = ndimage.uniform_filter1d(np.abs(np.diff(mono, prepend=0.0)), 192)
    step = score.BEAT / division
    ring = np.concatenate([env[-SR:], env, env[:SR]])
    offsets = []
    for k in range(int(round(score.LOOP_SECONDS / step))):
        centre = SR + int(round(k * step * SR))
        before = ring[centre - int(0.07 * SR):centre - int(0.04 * SR)].mean()
        window = ring[centre - int(0.04 * SR):centre + int(0.08 * SR)]
        if window.max() < 1.8 * before:
            continue
        half = before + 0.5 * (window.max() - before)
        offsets.append((int(np.argmax(window >= half)) / SR - 0.04) * 1000)
    return {"events": len(offsets), "median_ms": float(np.median(offsets)),
            "median_abs_ms": float(np.median(np.abs(offsets)))}


def octave_bands(x):
    mono = x if x.ndim == 1 else x.mean(axis=1)
    f, p = signal.welch(mono, SR, nperseg=8192)
    centres = [63, 125, 250, 500, 1000, 2000, 4000, 8000]
    total = p[(f >= 44) & (f < 11300)].sum()
    return [round(float(10 * np.log10(p[(f >= c / np.sqrt(2)) & (f < c * np.sqrt(2))].sum() / total + 1e-12)), 1)
            for c in centres]


def correlation(x):
    return float(np.corrcoef(x[:, 0], x[:, 1])[0, 1])


def spectrogram(x, path, title):
    mono = x if x.ndim == 1 else x.mean(axis=1)
    fig, ax = plt.subplots(2, 1, figsize=(16, 7), height_ratios=(3, 1), sharex=True)
    f, t, s = signal.spectrogram(mono, SR, nperseg=4096, noverlap=3072)
    level = 10 * np.log10(s + 1e-14)
    ax[0].pcolormesh(t, f, level, vmin=level.max() - 85, vmax=level.max(), cmap="magma", shading="auto")
    ax[0].set_yscale("symlog", linthresh=500)
    ax[0].set_ylim(30, 14000)
    ax[0].set_title(title)
    ax[1].plot(np.arange(len(mono)) / SR, mono, lw=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=75)
    plt.close(fig)


def main():
    full_score = "--full" in sys.argv
    args = [arg for arg in sys.argv[1:] if arg != "--full"]
    if len(args) > 2 or full_score and len(args) != 2:
        raise SystemExit("verify.py [report dir] or verify.py <source dir> <report dir> --full")
    source = args[0] if full_score else None
    report = Path(args[-1]) if args else OUT.parent / "verify"
    folder = OUT if full_score else Path(__file__).resolve().parents[2] / "public/audio/music"
    report.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((folder / "music.json").read_text(encoding="utf-8"))
    files = {s["file"] for s in manifest["stems"].values()}
    mismatch = {p.name for p in folder.glob("*.ogg")} ^ files
    if mismatch:
        raise SystemExit(f"Audio manifest mismatch: {sorted(mismatch)}")
    audio = {}
    for name, stem in manifest["stems"].items():
        path = folder / stem["file"]
        info = sf.info(path)
        if info.channels != stem["channels"] or info.samplerate != SR or info.frames < 1:
            raise SystemExit(f"Incorrect format for {path}")
        audio[name] = decode(path, info.channels)
    result = {"files": {}}
    for name, x in audio.items():
        row = {"samples": len(x), "lufs": round(loudness(x), 1), "peak_db": round(float(dsp.db(np.abs(x).max())), 2),
               "true_peak_db": round(true_peak_db(x), 2), "clicks": clicks(x)}
        if x.ndim == 2:
            row["correlation"] = round(correlation(x), 2)
        if name in LOOPS:
            row["exact_length"] = len(x) == LOOP_SAMPLES
            row["seam"] = seam(x)
        result["files"][name] = row
    if not full_score:
        (report / "report.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
        for name, row in result["files"].items():
            print(name, row["samples"], row["lufs"], "LUFS", row["true_peak_db"], "dBTP")
            expected = manifest["stems"][name].get("samples")
            if row.get("exact_length") is False or expected and row["samples"] != expected:
                raise SystemExit(f"Incorrect length for {name}")
        return
    result["sums"] = {}
    for part in ("I", "II", "III"):
        for n in (1, 4, 8):
            total = sum(both(audio[s]) for s in BEDS[part] + VOICES[:n])
            result["sums"][f"{part}+{n}"] = {"lufs": round(loudness(total), 1), "true_peak_db": round(true_peak_db(total), 2),
                                             "correlation": round(correlation(total), 2), "bands": octave_bands(total)}
    for part in ("IV", "V"):
        total = sum(both(audio[s]) for s in BEDS[part])
        result["sums"][part] = {"lufs": round(loudness(total), 1), "true_peak_db": round(true_peak_db(total), 2),
                                "correlation": round(correlation(total), 2), "bands": octave_bands(total)}
    result["pitch_mix"] = pitch_table(audio)
    result["pitch_singers"] = chair_pitch(source)
    result["onsets_voices"] = voice_onsets(source)
    result["onsets_pulses"] = {"s2_pulse": pulse_onsets(source, "s2_pulse", 2), "s3_pulse": pulse_onsets(source, "s3_pulse", 4)}
    (report / "report.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    for name in VOICES + ["answer_1", "finale", "s3_bed", "s3_pulse", "s4_air", "s5_cello", "s5_hum", "s5_felt", "s1_felt", "call"]:
        spectrogram(audio[name], report / f"{name}.png", name)
    full = sum(both(audio[s]) for s in BEDS["III"] + VOICES)
    spectrogram(full, report / "III_8.png", "section III + 8 voices")

    print("stem          samples    LUFS   peak    TP   corr  seam-step%  jump dB(typ,pct)  clicks")
    for name, row in result["files"].items():
        if name in IGNITE and name not in ("ignite_00", "ignite_14"):
            continue
        s = row.get("seam")
        tail = f"{s['step_percentile']:6.1f}  {s['spectral_jump_db']:5.1f} ({s['typical_jump_db']:4.1f},{s['jump_percentile']:3.0f})" if s else " " * 27
        print(f"{name:12s} {row['samples']:9d} {row['lufs']:6.1f} {row['peak_db']:6.1f} {row['true_peak_db']:6.1f} "
              f"{row.get('correlation', float('nan')):6.2f} {tail}  {len(row['clicks'])}")
    for key in ("sums", "pitch_mix", "pitch_singers", "onsets_voices", "onsets_pulses"):
        print(key)
        for name, row in result[key].items():
            print("  ", name, {k: (round(v, 1) if isinstance(v, float) else v) for k, v in row.items() if k != "bands"},
                  row.get("bands", ""))
    print("lengths ok", all(r.get("exact_length", True) for r in result["files"].values()),
          "shots", {n: round(len(audio[n]) / SR, 2) for n in SHOTS[:1] + ["finale", "call", "ignite_00"]})


if __name__ == "__main__":
    main()
