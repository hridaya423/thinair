"""Render public/audio/sfx/*.ogg and sfx.json from recipes.py. Usage: build.py [name ...]"""
import json
import sys

import numpy as np
import soundfile as sf
from scipy import signal

import dsp
from paths import OUT, RATE, RAW
from recipes import LOOPS, SHOTS

CEILING = -2.0
LIMIT = -1.55
QUALITY = 0.3
_cache = {}


def source(sid):
    if sid not in _cache:
        _cache[sid] = dsp.load(RAW / f"{sid}.ogg")
    return _cache[sid]


def shape(x, layer):
    y = dsp.resample(x, layer.get("rate", 1))
    if layer.get("hp") or layer.get("lp"):
        y = dsp.band(y, layer.get("hp"), layer.get("lp"))
    return dsp.calm(dsp.denoise(y, layer.get("denoise", 0)), layer.get("calm"))


def take(layer, seconds, channels, at=None):
    """`seconds` of output from a source, filtered with margin so that the filters have no edges inside it."""
    x = source(layer["id"])
    rate, margin = layer.get("rate", 1), 0.5
    at = layer["at"] if at is None else at
    a = int(max(0, at - margin * rate) * RATE)
    b = int((at + (seconds + margin) * rate) * RATE)
    y = shape(x[a:b], layer)
    skip = int((at * RATE - a) / rate)
    y = y[skip: skip + int(seconds * RATE)]
    if layer.get("reverse"):
        y = y[::-1].copy()
    pick = layer.get("ch")
    if channels == 1:
        return y[:, 0] if pick == "L" else y[:, 1] if pick == "R" else y.mean(axis=1)
    return y


def splice(layer, seconds, channels, shift=0):
    """Join stretches of one continuous action (turns, slides, scrapes) into a take as long as the loop."""
    pieces = layer["pieces"]
    cross = layer.get("cross", 0.3)
    size = int(seconds * RATE)
    out = np.zeros((size,) if channels == 1 else (size, 2), np.float32)
    o, at, i = int(cross * RATE), 0, shift
    ramp = np.sin(np.linspace(0, np.pi / 2, o)).astype(np.float32)
    while at < size:
        start, length = pieces[i % len(pieces)]
        y = take(layer, length, channels, at=start).copy()
        y *= 0.1 / (np.sqrt(np.mean(y ** 2)) + 1e-9)
        edge = ramp if channels == 1 else ramp[:, None]
        if at:
            y[:o] *= edge
        y[-o:] *= edge[::-1]
        n = min(len(y), size - at)
        out[at: at + n] += y[:n]
        at += len(y) - o
        i += 1
    return out


def room(x, layer):
    """Convolve with a recorded impulse response (`ir`: source id), mixed by `wet`."""
    if "ir" not in layer:
        return x
    response = dsp.mono(source(layer["ir"]))
    response = response[int(np.argmax(np.abs(response) > 0.1 * np.abs(response).max())):][: int(2.5 * RATE)]
    wet = signal.fftconvolve(x, response if x.ndim == 1 else response[:, None], axes=0)[: len(x)]
    wet *= np.sqrt(np.mean(x ** 2) / (np.mean(wet ** 2) + 1e-12))
    mix = layer.get("wet", 0.5)
    return (x * (1 - mix) + wet * mix).astype(np.float32)


def loop_layer(layer, spec):
    length, overlap, channels = spec["length"], spec["overlap"], spec["channels"]
    need = length + overlap
    if "pieces" in layer:
        y = splice(layer, need, channels)
        if channels == 2:
            y = np.stack([y.mean(axis=1), splice(layer, need, channels, shift=2).mean(axis=1)], axis=1)
    else:
        y = take(layer, need, channels)
    if channels == 2 and "spread" in layer:
        other = take(layer, need, channels, at=layer["at"] + layer["spread"])
        n = min(len(y), len(other))
        y = np.stack([y[:n].mean(axis=1), other[:n].mean(axis=1)], axis=1)
    if len(y) < int(need * RATE) - 48:
        raise ValueError(f"source {layer['id']} is too short at {layer['at']}: {len(y) / RATE:.1f}s of {need}s")
    y = dsp.seamless(room(y, layer), length, overlap)
    y = dsp.level_out(y, layer.get("level", spec.get("level", 0.0)), layer.get("window", 1.5))
    return y * (0.1 / (np.sqrt(np.mean(y ** 2)) + 1e-9) * 10 ** (layer.get("mix", 0) / 20))


def render_loop(spec):
    mix = sum(loop_layer(layer, spec) for layer in spec["layers"])
    if spec["channels"] == 2 and spec.get("width", 1) != 1:
        mid, side = mix.mean(axis=1), (mix[:, 0] - mix[:, 1]) / 2 * spec["width"]
        mix = np.stack([mid + side, mid - side], axis=1)
    return best_wrap(mix.astype(np.float32))


def best_wrap(x):
    """A seamless loop can start anywhere: put the wrap where level and waveform are calmest."""
    m, size = dsp.mono(x), int(0.1 * RATE)
    ring = np.r_[m[-size:], m, m[:size]]
    power = np.r_[0, np.cumsum(ring.astype(np.float64) ** 2)]
    steps = np.abs(np.diff(np.r_[m[-1], m]))
    spots = np.arange(0, len(m), 480)
    before = power[spots + size] - power[spots]
    after = power[spots + 2 * size] - power[spots + size]
    cost = np.abs(10 * np.log10((before + 1e-12) / (after + 1e-12)))
    spot = spots[int(np.argmin(cost))]
    near = np.arange(spot, spot + 480) % len(m)
    at = near[int(np.argmin(steps[near] + np.abs(m[near])))]
    return np.roll(x, -at, axis=0)


def onset(x, drop_db):
    env = dsp.envelope(x, 1.0)
    return int(np.argmax(env >= env.max() * 10 ** (-drop_db / 20)))


def render_shot(layers, spec):
    channels = spec.get("channels", 1)
    parts = []
    for layer in layers:
        y = take(layer, layer["len"], channels)
        y = dsp.fade(room(y, layer), layer.get("in", 0.001), layer.get("out", min(0.4, layer["len"] * 0.25)))
        y *= 0.5 / (np.abs(y).max() + 1e-9) * 10 ** (layer.get("mix", 0) / 20)
        parts.append((int(layer.get("delay", 0) * RATE), y))
    total = max(start + len(y) for start, y in parts)
    mix = np.zeros((total,) if channels == 1 else (total, 2), np.float32)
    for start, y in parts:
        mix[start: start + len(y)] += y
    env = dsp.envelope(mix, 10.0)
    last = len(env) - int(np.argmax(env[::-1] >= env.max() * 10 ** (-spec.get("tail_db", 50) / 20)))
    mix = mix[: min(len(mix), last + int(0.02 * RATE))]
    return trim_head(mix, spec)


def main_attack(x):
    """Just before the loud hit: the faint taps leading up to it go, its own first rise stays."""
    env = dsp.envelope(dsp.mono(x), 1.0)
    loud = int(np.argmax(env >= env.max() * 10 ** (-14 / 20)))
    floor = max(0, loud - int(0.03 * RATE))
    quiet = np.flatnonzero(env[floor:loud] < env.max() * 10 ** (-28 / 20))
    return max(0, floor + int(quiet[-1]) - int(0.004 * RATE)) if len(quiet) else 0


def trim_head(mix, spec):
    """Start on the attack. Repeated, because fading the new head in can push a weak first grain under it."""
    if spec.get("hit"):
        mix = mix[main_attack(mix):]
    drop, pre = spec.get("onset_db", 26) - 2, int(0.0015 * RATE)
    start = max(0, onset(mix, drop) - pre)
    while True:
        out = dsp.fade(mix[start:], 0.0012, min(spec.get("fade_out", 0.12), 0.4 * (len(mix) - start) / RATE))
        late = onset(out, drop)
        if late <= 2 * pre:
            return out
        start += late - pre


def master(x, target, loop):
    measure = dsp.loudness_integrated if loop else dsp.loudness_momentary_max
    out = x
    for _ in range(3):
        out = dsp.limit(out * 10 ** ((target - measure(out)) / 20), CEILING, loop)
    return out.astype(np.float32)


def write(path, x):
    with sf.SoundFile(path, "w", RATE, 1 if x.ndim == 1 else 2, format="OGG", subtype="VORBIS",
                      compression_level=QUALITY) as f:
        for i in range(0, len(x), 4096):
            f.write(x[i:i + 4096])


def encode(path, x):
    """Vorbis can overshoot the peak of what it was given: check the decoded file and back off if so."""
    for _ in range(5):
        write(path, x)
        back = sf.read(path, dtype="float32")[0]
        over = dsp.true_peak(back) - LIMIT
        if over <= 0:
            break
        x = x * 10 ** (-(over + 0.1) / 20)
    assert len(back) == len(x), f"{path.name}: {len(back)} samples out, {len(x)} in"
    return back


def build(name):
    loop = name in LOOPS
    spec = LOOPS[name] if loop else SHOTS[name]
    renders = [render_loop(spec)] if loop else [render_shot(v, spec) for v in spec["variants"]]
    for old in OUT.glob(f"{name}.ogg"):
        old.unlink()
    for i in range(1, 10):
        (OUT / f"{name}_{i}.ogg").unlink(missing_ok=True)
    files, loud, seconds = [], [], []
    for i, x in enumerate(renders, 1):
        file = f"{name}.ogg" if loop else f"{name}_{i}.ogg"
        back = encode(OUT / file, master(x, spec.get("target", -23.0), loop))
        files.append(file)
        loud.append((dsp.loudness_integrated if loop else dsp.loudness_momentary_max)(back))
        seconds.append(len(back) / RATE)
    return {"files": files, "loop": loop, "channels": spec.get("channels", 1), "lufs": round(float(np.mean(loud)), 1),
            "duration": round(max(seconds), 3), "note": spec["note"]}


def main(names):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "sfx.json"
    table = json.loads(path.read_text("utf8")) if path.exists() else {}
    for name in names:
        table[name] = build(name)
        print(name, table[name]["lufs"], table[name]["duration"], flush=True)
        ordered = {k: table[k] for k in [*LOOPS, *SHOTS] if k in table}
        path.write_text(json.dumps(ordered, indent=1), "utf8")


if __name__ == "__main__":
    main(sys.argv[1:] or list(json.loads((OUT / "sfx.json").read_text("utf8"))))
