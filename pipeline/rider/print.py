"""Paint both ski top sheets.

python print.py --work DIR
print.png holds the colour, worn.png holds chip, scratch and roughness. The left ski is the left half.
"""
import argparse

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

LONG, WIDE = 1.75, 0.14
W, H = 320, 4096
BIG = 3
FACE = 'C:/Windows/Fonts/bahnschrift.ttf'
INK, PAPER, OCHRE, TEAL = (24, 27, 36), (226, 214, 186), (214, 142, 48), (30, 86, 92)
RED = (190, 56, 30)


def half_width(y):
    stops = [(0, 0.054), (0.06, 0.061), (0.14, 0.062), (0.82, 0.0505), (1.5, 0.066), (1.66, 0.0635), (LONG, 0.06)]
    w = np.interp(y, *zip(*stops))
    nose = np.clip((y - (LONG - 0.085)) / 0.085, 0, 1)
    return w * np.sqrt(np.maximum(1 - nose ** 2.2, 0))


def field(rng, cells_x, cells_y, w=W, h=H):
    return cv2.resize(rng.normal(size=(cells_y, cells_x)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)


def spot(x, y):
    return ((x / WIDE + 0.5) * W * BIG, (1 - y / LONG) * H * BIG)


def text(sheet, words, x, y, size, colour, width=700, spread=0.0, turn=90):
    font = ImageFont.truetype(FACE, int(size / WIDE * W * BIG))
    font.set_variation_by_axes([width, 78 if width > 600 else 100])
    gap = int(spread / WIDE * W * BIG)
    run = [font.getlength(c) + gap for c in words]
    tile = Image.new('RGBA', (int(sum(run)) + 8, int(font.size * 1.3)))
    pen, at = ImageDraw.Draw(tile), 0
    for c, step in zip(words, run):
        pen.text((at, 0), c, font=font, fill=(*colour, 255))
        at += step
    tile = tile.rotate(turn, expand=True, resample=Image.BICUBIC)
    cx, cy = spot(x, y)
    sheet.paste(tile, (int(cx - tile.width / 2), int(cy - tile.height / 2)), tile)


def design(side):
    rng = np.random.default_rng(5 + side)
    sheet = Image.new('RGB', (W * BIG, H * BIG), RED)
    pen = ImageDraw.Draw(sheet)

    def shape(points, colour):
        pen.polygon([spot(*p) for p in points], fill=colour)

    def lines(points, colour, half):
        pen.line([spot(*p) for p in points], fill=colour, width=max(1, int(half * 2 / WIDE * W * BIG)), joint='curve')

    if side:
        cx, cy = spot(-0.012, 1.45)
        r = 0.041 / WIDE * W * BIG
        pen.ellipse([cx - r, cy - r, cx + r, cy + r], fill=PAPER)
        for k in range(9):
            y = cy + r * (-0.1 + k * 0.13)
            pen.rectangle([cx - r, y, cx + r, y + r * (0.012 + k * 0.011)], fill=RED)
        peaks = [(-0.07, 1.34), (-0.046, 1.375), (-0.03, 1.36), (0.004, 1.43), (0.016, 1.41), (0.028, 1.418), (0.07, 1.33)]
    else:
        text(sheet, 'THIN AIR', 0.0, 1.475, 0.066, INK, spread=0.001)
        peaks = [(-0.07, 1.29), (-0.034, 1.335), (-0.02, 1.32), (0.022, 1.345), (0.05, 1.30), (0.07, 1.315)]
    shape(peaks + [(0.07, 0.95), (-0.07, 0.95)], INK)
    for k in range(46):
        a = rng.uniform(0.2, 0.8)
        i = rng.integers(1, len(peaks) - 1)
        top = np.array(peaks[i]) - [0, rng.uniform(0.004, 0.02)]
        run = rng.uniform(0.012, 0.075)
        lean = rng.choice([-1, 1]) * a
        path = [top + [lean * t * run + rng.normal(0, 0.0007), -t * run] for t in np.linspace(0, 1, 9)]
        lines(path, PAPER, rng.uniform(0.0002, 0.0009))
    for k in range(17):
        y = 1.235 - k * 0.0165
        wave = [(x, y + 0.012 * np.sin(x * (47 - side * 16) + k * 0.43 + side * 2.2) + 0.006 * np.sin(x * (113 + side * 31) - k * 0.7)) for x in np.linspace(-0.07, 0.07, 60)]
        lines(wave, TEAL if k % 5 else OCHRE, 0.0007 if k % 5 else 0.0015)
    text(sheet, 'THIN AIR' if side else 'NORD 178', -0.021 if side else 0.02, 1.085, 0.017, PAPER, 600, 0.001)
    text(sheet, '178   R17   122-92-112', 0.031 if side else -0.03, 1.10, 0.0062, PAPER, 400, 0.0006)
    shape([(-0.07, 0.61), (0.07, 0.57), (0.07, 0), (-0.07, 0)], INK)
    for k in range(3):
        a = 0.585 - k * 0.019
        lines([(-0.07, a), (0.07, a - 0.04)], (OCHRE, PAPER, TEAL)[k], 0.004 - k * 0.0011)
    text(sheet, 'NORD' if side else 'THIN AIR', 0.0, 0.27, 0.047, RED, spread=0.004)
    text(sheet, 'POINT DE CARRE' if side else 'NE PAS PERCER', 0.036, 0.62, 0.0045, PAPER, 400, 0.0005)
    out = np.asarray(sheet.resize((W, H), Image.LANCZOS)).astype(np.float32) / 255
    return (out ** 2.2).astype(np.float32)


def sticker(colour, worn, side):
    rng = np.random.default_rng(90 + side)
    y = LONG * (1 - (np.arange(H) + 0.5) / H)[:, None]
    x = WIDE * ((np.arange(W) + 0.5) / W - 0.5)[None]
    cx, cy, a = ((0.019, 1.585, 0.31) if side else (-0.025, 1.245, -0.22))
    u = (x - cx) * np.cos(a) + (y - cy) * np.sin(a)
    v = (y - cy) * np.cos(a) - (x - cx) * np.sin(a)
    tear = field(rng, 40, 1200) * 0.0014 + field(rng, 110, 3000) * 0.0006
    if side:
        inside = np.clip((0.0165 - np.hypot(u, v) + tear * 0.35) / 0.0006, 0, 1)
        ripped = np.clip((u * 0.7 + v + tear * 2 - 0.008) / 0.0008, 0, 1)
    else:
        inside = np.clip((np.minimum(0.013 - np.abs(u), 0.024 - np.abs(v)) + tear * 0.4) / 0.0006, 0, 1)
        ripped = np.clip((v * 1.1 - u * 0.6 + tear * 3 + 0.004) / 0.0008, 0, 1)
    glue = np.clip(field(rng, 60, 1700) * 0.5 + 0.35, 0, 1)
    whole = inside * (1 - ripped)
    ring = np.clip((0.0011 - np.abs(np.hypot(u, v) - 0.0125)) / 0.0005, 0, 1) if side else np.clip((0.002 - np.abs(np.abs(v) - 0.012)) / 0.0005, 0, 1)
    face = np.array([0.62, 0.6, 0.54]) * (1 - ring[..., None]) + np.array([0.02, 0.09, 0.2]) * ring[..., None]
    rest = inside * ripped
    colour += (face - colour) * whole[..., None]
    colour += (np.array([0.42, 0.38, 0.31]) - colour) * (rest * glue * 0.75)[..., None]
    worn[..., 2] += (0.62 - worn[..., 2]) * np.maximum(whole, rest * 0.8)


def scratches(rng, count, length, wander):
    big = np.zeros((H, W), np.float32)
    for _ in range(count):
        n = 14
        x0, y0 = rng.uniform(0, W), rng.uniform(0, H)
        run = rng.uniform(0.3, 1) * length
        slope = rng.normal(0, wander)
        bow = rng.normal(0, 5)
        t = np.linspace(0, 1, n)
        pts = np.c_[x0 + slope * run * t + bow * t * (1 - t) * 4, y0 + run * t]
        for i in range(n - 1):
            level = float(rng.uniform(0.25, 1) * np.sin(np.pi * (t[i] + 0.04)))
            cv2.line(big, tuple(int(v * 16) for v in pts[i]), tuple(int(v * 16) for v in pts[i + 1]), level, 1, cv2.LINE_AA, 4)
    return np.clip(big, 0, 1)


def ski(side):
    rng = np.random.default_rng(31 + side * 17)
    colour = design(side)
    y = LONG * (1 - (np.arange(H) + 0.5) / H)[:, None]
    x = WIDE * ((np.arange(W) + 0.5) / W - 0.5)[None]
    edge = half_width(y) - np.abs(x) - 0.0035
    inner = (x < 0) if side else (x > 0)
    bite = np.clip(field(rng, 6, 260) - 0.75, 0, 2) * 0.0032 * np.where(inner, 1.5, 0.75) + field(rng, 90, 2300) * 0.00035
    nose = np.clip((y - 1.6) / 0.15, 0, 1)
    chip = np.clip((bite + nose * 0.0006 - edge) / 0.0005, 0, 1)
    ragged = np.clip((bite + 0.0011 - edge) / 0.0006, 0, 1) - chip
    clash = np.clip(field(rng, 5, 34) - 1.0, 0, 1) * np.clip(field(rng, 190, 260) - 0.5, 0, 1) * np.clip(1.15 - edge / 0.03, 0, 1) * np.where(inner, 1.6, 0.4)
    long = scratches(rng, 150, 420, 0.05)
    cross = scratches(rng, 55, 95, 1.1)
    boot = np.exp(-((y - 0.775) / 0.24) ** 2)
    gouge = np.clip(scratches(rng, 16, 230, 0.13) * 1.4 + clash * 1.5, 0, 1)
    core = np.array([0.47, 0.43, 0.35]) * (1 + field(rng, 120, 900)[..., None] * 0.12)
    fade = np.clip(field(rng, 5, 46) * 0.5 + field(rng, 18, 160) * 0.25, -1, 1)
    grey = colour.mean(-1, keepdims=True)
    colour = colour * (1 + fade[..., None] * 0.05)
    colour += (grey * 0.65 + 0.1 - colour) * np.clip(0.05 + 0.04 * fade + boot * 0.1, 0, 1)[..., None]
    colour += (0.17 + colour * 0.5 - colour) * (np.clip(long * 0.28 + cross * 0.5, 0, 0.8))[..., None]
    colour += (np.array([0.3, 0.28, 0.25]) - colour) * (gouge * 0.65)[..., None]
    colour += (np.array([0.52, 0.5, 0.46]) - colour) * (ragged * 0.55)[..., None]
    colour += (core - colour) * chip[..., None]
    worn = np.dstack([np.maximum(chip, gouge * 0.7), np.clip(long * 0.5 + cross * 0.8, 0, 1),
                      np.clip(0.26 + 0.09 * fade + 0.3 * gouge + 0.35 * chip + 0.1 * long + boot * 0.09, 0, 1)]).astype(np.float32)
    sticker(colour, worn, side)
    return np.clip(colour, 0.012, 0.9) ** (1 / 2.2), np.clip(worn, 0, 1)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--work', required=True)
    work = p.parse_args().work
    sheets = [ski(0), ski(1)]
    for k, name in enumerate(('print', 'worn')):
        both = np.concatenate([s[k] for s in sheets], 1)
        Image.fromarray((both * 255 + 0.5).astype(np.uint8)).save(f'{work}/{name}.png')
