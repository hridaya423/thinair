import numpy as np


def arc(cx, cy, rx, ry, a0, a1, n=14):
    a = np.radians(np.linspace(a0, a1, n))
    return list(zip(cx + rx * np.cos(a), cy + ry * np.sin(a)))


# Units: cap height 1, baseline 0, y up. Each glyph is (advance, strokes).
GLYPHS = {
    'L': (0.62, [[(0.08, 1.0), (0.08, 0.0), (0.56, 0.02)]]),
    'V': (0.80, [[(0.02, 1.0), (0.38, 0.0), (0.76, 1.0)]]),
    'R': (0.70, [[(0.08, 0.0), (0.08, 1.0)],
                 [(0.08, 1.0), (0.36, 1.0)] + arc(0.36, 0.75, 0.25, 0.25, 90, -90) + [(0.08, 0.5)],
                 [(0.32, 0.5), (0.66, 0.0)]]),
    'a': (0.56, [arc(0.25, 0.30, 0.22, 0.29, 0, 360, 24), [(0.47, 0.60), (0.47, 0.06), (0.54, 0.0)]]),
    'c': (0.50, [arc(0.28, 0.30, 0.24, 0.30, 45, 315, 20)]),
    'e': (0.54, [[(0.05, 0.31), (0.47, 0.31)] + arc(0.26, 0.31, 0.21, 0.30, 0, 318, 22)]),
    'f': (0.38, [arc(0.34, 0.80, 0.19, 0.20, 70, 180) + [(0.15, 0.0)], [(0.02, 0.58), (0.34, 0.58)]]),
    'g': (0.56, [arc(0.25, 0.31, 0.21, 0.29, 0, 360, 24),
                 [(0.46, 0.60), (0.46, -0.10)] + arc(0.25, -0.12, 0.21, 0.19, 0, -150)]),
    'i': (0.24, [[(0.11, 0.60), (0.11, 0.0)], [(0.11, 0.86), (0.115, 0.84)]]),
    'l': (0.24, [[(0.09, 1.02), (0.09, 0.08), (0.17, 0.0)]]),
    'u': (0.56, [[(0.06, 0.60), (0.06, 0.22)] + arc(0.26, 0.22, 0.20, 0.22, 180, 345),
                 [(0.47, 0.60), (0.47, 0.0)]]),
    ' ': (0.34, []),
    '1': (0.46, [[(0.06, 0.74), (0.30, 1.0), (0.28, 0.0)]]),
    '4': (0.70, [[(0.46, 1.0), (0.04, 0.30), (0.66, 0.30)], [(0.47, 0.64), (0.47, 0.0)]]),
    '9': (0.68, [arc(0.32, 0.70, 0.27, 0.29, 0, 360, 26), [(0.59, 0.72), (0.56, 0.36), (0.40, 0.04), (0.18, -0.01)]]),
}


def segments(text, cap, seed, wobble):
    rng = np.random.default_rng(seed)
    pen, out = 0.0, []
    for ch in text:
        advance, strokes = GLYPHS[ch]
        for stroke in strokes:
            pts = np.array(stroke, np.float64) * cap
            pts[:, 0] += pen
            pts += rng.normal(0, wobble, (1, 2)) + rng.normal(0, wobble * 0.4, pts.shape)
            out.extend(zip(pts[:-1], pts[1:]))
        pen += (advance + 0.14) * cap
    return out, pen - 0.14 * cap


def stroke_field(text, w, h, cap, seed=0, wobble=1.0, squash=1.0):
    segs, width = segments(text, cap, seed, wobble)
    ox, oy = (w / squash - width) / 2, (h - cap) / 2
    xx, yy = np.meshgrid(np.arange(w) / squash - ox, (h - 1 - np.arange(h)) - oy)
    d = np.full((h, w), 1e9)
    for a, b in segs:
        ab = b - a
        t = np.clip(((xx - a[0]) * ab[0] + (yy - a[1]) * ab[1]) / max(ab @ ab, 1e-9), 0, 1)
        d = np.minimum(d, np.hypot(xx - a[0] - t * ab[0], yy - a[1] - t * ab[1]))
    return d.astype(np.float32)
