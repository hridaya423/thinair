"""Bakes the air: cloud noise, the terrain map that the valley cloud hugs, a cirrus sheet and spindrift sources."""
import json
import sys
import zlib
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter

ROOT = Path(__file__).resolve().parents[2]
DATA, OUT = ROOT / "public/data", ROOT / "public/textures"
rng = np.random.default_rng(23)

NOISE = 96
MAP = 512


def u8(x):
    return (np.clip(x, 0, 1) * 255).round().astype("u1")


def unit(x, lo=0.5, hi=99.5):
    a, b = np.percentile(x, (lo, hi))
    return np.clip((x - a) / (b - a), 0, 1)


def worley(n, k):
    c = rng.random((k, k, k, 3))
    g = (np.arange(n) + 0.5) / n * k
    Z, Y, X = np.meshgrid(g, g, g, indexing="ij")
    ix, iy, iz = X.astype(int), Y.astype(int), Z.astype(int)
    best = np.full((n, n, n), 9.0)
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                p = c[(iz + dz) % k, (iy + dy) % k, (ix + dx) % k]
                d = (ix + dx + p[..., 0] - X) ** 2 + (iy + dy + p[..., 1] - Y) ** 2 + (iz + dz + p[..., 2] - Z) ** 2
                best = np.minimum(best, d)
    return 1 - np.clip(np.sqrt(best), 0, 1)


def fbm3(n, beta, lo):
    f = np.fft.fftfreq(n) * n
    fx, fy, fz = np.meshgrid(f, f, f, indexing="ij")
    r = np.sqrt(fx**2 + fy**2 + fz**2)
    amp = np.where(r >= lo, 1 / np.maximum(r, 1) ** beta, 0)
    return np.fft.ifftn(amp * np.fft.fftn(rng.normal(size=(n, n, n)))).real


def volume():
    n = NOISE
    p = unit(fbm3(n, 2.3, 2), 0, 100)
    w = worley(n, 4) * 0.6 + worley(n, 8) * 0.27 + worley(n, 16) * 0.13
    base = unit((p - (1 - w) * 0.55) / (1 - (1 - w) * 0.55), 0, 100)
    detail = unit(worley(n, 8) * 0.6 + worley(n, 16) * 0.3 + worley(n, 24) * 0.1)
    wisp = unit(fbm3(n, 1.5, 6) + 1.2 * unit(fbm3(n, 2.4, 3)) * fbm3(n, 1.5, 6).std())
    warp = unit(fbm3(n, 2.6, 2))
    return np.stack([u8(base), u8(detail), u8(wisp), u8(warp)], -1)


def decode(filename, n, offset, step):
    raw = zlib.decompress((DATA / filename).read_bytes())
    lo, hi = np.frombuffer(raw, "u1").reshape(2, n, n)
    acc = np.cumsum(lo.astype("u2") | (hi.astype("u2") << 8), axis=1, dtype="u2")
    return (offset + acc.astype("f4") * step).astype("f4")


def heights():
    meta = json.loads((DATA / "world.json").read_text())
    return decode("height.bin", meta["size"], meta["lo"], meta["step"])


def terrain():
    h = heights()
    s = 4096 // MAP
    ground = h.reshape(MAP, s, MAP, s).mean((1, 3))
    wall = gaussian_filter(maximum_filter(ground, 9), 3)
    return np.stack([ground, wall], -1).astype("<f2")


def cirrus(n=1024):
    def spectral(beta, lo, hi):
        f = np.fft.fftfreq(n) * n
        r = np.hypot(*np.meshgrid(f, f))
        amp = np.where(r >= lo, 1 / np.maximum(r, 1) ** beta, 0) * np.exp(-((r / hi) ** 2))
        z = np.fft.ifft2(amp * np.fft.fft2(rng.normal(size=(n, n)))).real
        return z / z.std()

    bendx, bendy = spectral(2.6, 1, 30), spectral(2.6, 1, 30)
    kinkx, kinky = spectral(1.8, 6, 120), spectral(1.8, 6, 120)
    sheet = np.zeros((n, n))

    def deposit(x, y, w):
        x, y = x % n, y % n
        ix, iy = x.astype(int), y.astype(int)
        fx, fy = x - ix, y - iy
        for ox, oy, k in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            np.add.at(sheet, ((iy + oy) % n, (ix + ox) % n), w * k)

    for _ in range(95):
        centre = rng.random(2) * n
        strength = rng.uniform(0.25, 1) ** 1.6
        length = rng.uniform(90, 430)
        hook = rng.uniform(0.2, 1.4) * rng.choice((-1, 1), p=(0.2, 0.8))
        spread = rng.uniform(6, 44)
        k = int(rng.integers(40, 150))
        start = centre + rng.normal(size=(k, 2)) * (spread * 1.6, spread)
        steps = int(length * 1.5)
        t = np.linspace(0, 1, steps)[None, :]
        own = rng.uniform(0.35, 1.0, (k, 1))
        x = start[:, :1] + t * length * own + rng.normal(size=(k, 1)) * 3
        y = start[:, 1:] + hook * length * 0.28 * np.maximum(0, 0.4 - t) ** 2 * 3 + rng.normal(size=(k, 1)) * spread * 0.25 * t
        x = x + map_coordinates(bendx, (y % n, x % n), order=1, mode="grid-wrap") * 16
        y2 = y + map_coordinates(bendy, (y % n, x % n), order=1, mode="grid-wrap") * 22 + map_coordinates(kinky, (y % n, x % n), order=1, mode="grid-wrap") * 1.4
        x = x + map_coordinates(kinkx, (y % n, x % n), order=1, mode="grid-wrap") * 1.4
        fade = np.minimum(1, t * 7) * (1 - t) ** 1.5 * strength * rng.uniform(0.2, 1, (k, 1))
        deposit(x.ravel(), y2.ravel(), np.broadcast_to(fade, x.shape).ravel() * 0.35)

    fibres = gaussian_filter(sheet, 0.8, mode="wrap")
    veil = gaussian_filter(sheet, 9, mode="wrap")
    grain = 1 + 0.22 * spectral(0.9, 24, 360)
    fibres = 1 - np.exp(-(fibres * np.clip(grain, 0.2, 2) * 1.1 + veil * 0.55))
    patches = unit(spectral(2.4, 1, 24))
    fine = unit(spectral(1.3, 8, 300))
    return np.stack([u8(fibres), u8(patches), u8(fine)], -1)


def summits(h, wind, cell, inner, outer, reach, spacing, count):
    """Sample exposed, snowy lips of the same height grids as the renderer.

    Require a fall on both sides of a crest. A neighbouring cliff face
    alone does not provide a fetch. Negative w stores plume height in metres.
    """
    n = h.shape[0]
    step = max(1, int(reach / cell / 6))
    i, j = np.meshgrid(np.arange(0, n, step), np.arange(0, n, step))
    x = (i - n * 0.5 + 0.5) * cell
    z = (j - n * 0.5 + 0.5) * cell
    r = np.maximum(np.abs(x), np.abs(z))
    keep = (r >= inner) & (r < outer) & (h[j, i] > 1910)
    i, j, x, z = i[keep], j[keep], x[keep], z[keep]
    y = h[j, i]

    def fall(d):
        return y - map_coordinates(h, (j + wind[1] * d / cell, i + wind[0] * d / cell), order=1, mode="nearest")

    up, lee = fall(-reach), fall(reach)
    crest = np.minimum(fall(-reach * 0.4), fall(reach * 0.4))
    score = (np.minimum(up, lee) * 0.4 + np.minimum(lee, reach) * 0.3 + crest * 0.6) / reach
    good = (up > reach * 0.07) & (lee > reach * 0.18) & (crest > 0) & (score > 0.21)
    order = np.flatnonzero(good)
    order = order[np.argsort(-score[order], kind="stable")]
    # Keep groups of adjacent lee-side jets while leaving less exposed
    # faces clear. All coordinates refer to actual mesh vertices.
    bins = np.floor(np.stack([x[order], z[order]], 1) / spacing)
    _, first = np.unique(bins, axis=0, return_index=True)
    k = order[np.sort(first)][:count]
    rise = np.clip(score[k], 0.21, 0.64) * reach * 0.32
    return np.stack([x[k], y[k], z[k], -rise], -1)


def drift():
    wind = np.array((0.83, 0.56))  # src/world/wind.ts
    local = np.random.default_rng(29)
    line = np.array(json.loads((DATA / "world.json").read_text())["line"])[:, :2]
    h = heights()

    def near(p, reach):
        d = np.full(len(p), 1e9)
        for a in line[::2]:
            d = np.minimum(d, ((p - a) ** 2).sum(1))
        return d < reach**2

    def at(x, z):
        return map_coordinates(h, (z + 2047.5, x + 2047.5), order=1, mode="nearest")

    def thin(p, spacing, most):
        p = p[local.permutation(len(p))]
        cells = np.floor(p[:, [0, 2]] / spacing).astype(int)
        _, first = np.unique(cells, axis=0, return_index=True)
        return p[np.sort(first)][:most]

    xz = np.stack(np.meshgrid(np.arange(-2000, 2000, 4.0), np.arange(-2000, 2000, 4.0)), -1).reshape(-1, 2)
    x, z = xz[:, 0], xz[:, 1]
    y = at(x, z)
    crest = y - (at(x - wind[0] * 14, z - wind[1] * 14) + at(x + wind[0] * 14, z + wind[1] * 14)) / 2
    keep = (crest > 1.6) & (y > 1500)
    ridge = np.stack([x, y, z, np.zeros_like(x)], -1)[keep]
    ridge = thin(ridge[near(ridge[:, [0, 2]], 600)], 11, 2600)

    roofs = np.frombuffer((DATA / "village_roofs.bin").read_bytes(), "<u2").reshape(-1, 2200)
    step = (np.round(wind * 3)).astype(int)
    lee = np.roll(roofs, (-step[1], -step[0]), (0, 1))
    j, i = np.nonzero((roofs > 0) & (lee.astype(int) < roofs.astype(int) - 60))
    roof = np.stack([(i + 0.5) * 0.5, 1050 + roofs[j, i] * 0.025, -1260 + (j + 0.5) * 0.5, np.ones(len(i))], -1)
    roof = thin(roof[near(roof[:, [0, 2]], 260)], 5, 1800)

    raw = np.frombuffer((DATA / "trees.bin").read_bytes(), "u1").reshape(-1, 6)
    tx = raw[:, 0] + raw[:, 1] * 256.0
    tz = raw[:, 2] + raw[:, 3] * 256.0
    tx, tz, tall = tx / 16 - 2048, tz / 16 - 2048, raw[:, 4] / 7
    tree = np.stack([tx, at(tx, tz) + tall * 0.92, tz, np.full(len(tx), 2.0)], -1)[tall > 9]
    tree = thin(tree[near(tree[:, [0, 2]], 90)], 14, 1400)

    peaks = np.concatenate([
        summits(h, wind, 1, 0, 1990, 57, 63, 108),
        summits(decode("far1.bin", 1024, -200, 0.1), wind, 16, 2060, 7650, 175, 190, 205),
        summits(decode("far2.bin", 1024, -200, 0.1), wind, 48, 8080, 17100, 320, 410, 96),
    ])
    all_ = np.concatenate([ridge, roof, tree, peaks]).astype("<f4")
    (DATA / "sky_drift.bin").write_bytes(all_.tobytes())
    print("drift", len(ridge), len(roof), len(tree), len(peaks))


def main(parts):
    if "cloud" in parts:
        (OUT / "cloud.bin").write_bytes(volume().tobytes() + terrain().tobytes())
    if "cirrus" in parts:
        Image.fromarray(cirrus()).save(DATA / "sky_cirrus.webp", quality=90, method=6)
    if "drift" in parts:
        drift()


main(sys.argv[1:] or ["cloud", "cirrus", "drift"])
