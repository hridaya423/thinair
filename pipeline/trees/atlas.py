"""Pack the rendered cards and a procedural bark tile into the shared tree atlas.

python atlas.py <cards_dir> <out_dir>

Writes albedo.png (RGBA, 4096), normal.png and ort.png (2048) and prints mip alpha coverage.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree

from layout import ATLAS, BARK_COLUMNS, TILES


FOLIAGE = np.array((1.0, 1.0, 1.0))


def linear_to_srgb(c):
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(np.maximum(c, 0), 1 / 2.4) - 0.055)


def dilate(rgb, alpha):
    """Push-pull fill: every texel outside the alpha edge takes the colour of the nearest coverage."""
    weight = alpha.astype(np.float32)[..., None]
    levels = [(rgb.astype(np.float32) * weight, weight)]
    while min(levels[-1][1].shape[:2]) > 1:
        c, w = levels[-1]
        h, v = c.shape[0] // 2, c.shape[1] // 2
        levels.append(tuple(a[:h * 2, :v * 2].reshape(h, 2, v, 2, -1).sum((1, 3)) for a in (c, w)))
    c, w = levels[-1]
    filled = c / np.maximum(w, 1e-6)
    for c, w in reversed(levels[:-1]):
        up = np.repeat(np.repeat(filled, 2, 0), 2, 1)
        up = np.pad(up, ((0, c.shape[0] - up.shape[0]), (0, c.shape[1] - up.shape[1]), (0, 0)), "edge")
        own = np.clip(w, 0, 1)
        filled = c / np.maximum(w, 1e-6) * own + up * (1 - own)
    return filled


def value_noise(rng, shape, cells):
    """Smooth noise that repeats horizontally."""
    h, w = shape
    cy, cx = cells
    grid = rng.random((cy + 1, cx))
    y = np.linspace(0, cy, h, endpoint=False)
    x = np.linspace(0, cx, w, endpoint=False)
    yi, xi = y.astype(int), x.astype(int)
    fy, fx = (t * t * (3 - 2 * t) for t in (y - yi, x - xi))
    a = grid[yi][:, xi] * (1 - fx) + grid[yi][:, (xi + 1) % cx] * fx
    b = grid[yi + 1][:, xi] * (1 - fx) + grid[yi + 1][:, (xi + 1) % cx] * fx
    return a + (b - a) * fy[:, None]


def scales(rng, shape, cell):
    """Periodic Voronoi: distance to the nearest seed, gap to the second, and the nearest seed id."""
    h, w = shape
    nx, ny = max(1, round(w / cell[0])), max(1, round(h / cell[1]))
    seeds = np.stack(np.meshgrid(np.arange(nx), np.arange(ny)), -1).reshape(-1, 2) + rng.random((nx * ny, 2)) * 0.9
    wrapped = np.concatenate([seeds + (k * nx, 0) for k in (-1, 0, 1)])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xx += (value_noise(rng, shape, (60, 16)) - 0.5) * cell[0] * 0.6
    yy += (value_noise(rng, shape, (60, 16)) - 0.5) * cell[1] * 0.4
    dist, index = cKDTree(wrapped).query(np.stack([xx * nx / w, yy * ny / h], -1), k=2)
    return dist[..., 0], dist[..., 1] - dist[..., 0], index[..., 0] % (nx * ny), nx * ny


def normals_from_height(height, strength):
    dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * strength
    dy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * strength
    n = np.stack([-dx, dy, np.ones_like(height)], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True) * 0.5 + 0.5


def bark_column(rng, shape, kind):
    h, w = shape
    fine = value_noise(rng, shape, (h // 6, w // 6))
    broad = value_noise(rng, shape, (9, 4))
    if kind == "snow":
        height = broad * 0.6 + value_noise(rng, shape, (h // 40, w // 40)) * 0.35 + fine * 0.05
        col = np.array((0.78, 0.82, 0.89)) * (0.92 + 0.1 * height)[..., None]
        ort = np.stack([0.75 + 0.25 * height, np.full(shape, 0.12), np.ones(shape)], -1)
        return col, normals_from_height(height, 6.0), ort
    if kind == "live":
        near, edge, ids, count = scales(rng, shape, (30, 38))
        ridge = np.clip(edge * 4.0, 0, 1)
        streak = value_noise(rng, shape, (14, 40))
        grit = value_noise(rng, shape, (h // 3, w // 3))
        height = ridge * 0.3 - near * 0.25 + fine * 0.25 + broad * 0.2 + streak * 0.35
        palette = np.array(((0.092, 0.066, 0.050), (0.118, 0.076, 0.050), (0.072, 0.055, 0.045),
                            (0.135, 0.120, 0.100)))
        col = palette[rng.choice(4, count, p=(0.45, 0.22, 0.28, 0.05))][ids]
        col = col * (0.72 + 0.28 * ridge + 0.5 * (fine - 0.5) + 0.6 * (grit - 0.5) + 0.55 * (streak - 0.5))[..., None]
    elif kind == "maple":
        flake = value_noise(rng, shape, (26, 6))
        dash = np.clip((value_noise(rng, shape, (170, 14)) - 0.66) * 6, 0, 1)
        height = flake * 0.35 + fine * 0.2 + broad * 0.2 - dash * 0.25
        col = np.array((0.150, 0.128, 0.110)) * (0.62 + 0.55 * flake + 0.5 * (fine - 0.5) + 0.3 * broad
                                                 - 0.35 * dash)[..., None]
    else:
        grain = value_noise(rng, shape, (7, 70))
        crack = np.clip((value_noise(rng, shape, (11, 30)) - 0.68) * 7, 0, 1)
        height = grain * 0.5 + fine * 0.1 - crack * 0.5
        col = np.array((0.215, 0.185, 0.160)) * (0.55 + 0.9 * grain - 0.45 * crack)[..., None]
        col = col * (0.85 + 0.3 * broad[..., None])
    ort = np.stack([np.clip(0.55 + height * 0.55, 0, 1), np.zeros(shape), np.zeros(shape)], -1)
    return col, normals_from_height(height, 4.0), ort


def bark_tile():
    (_, _, w, h), _ = TILES["bark"]
    rng = np.random.default_rng(11)
    parts = [bark_column(rng, (h, x1 - x0), kind) for kind, (x0, x1) in BARK_COLUMNS.items()]
    col, normal, ort = (np.concatenate(p, 1) for p in zip(*parts))
    return linear_to_srgb(col), normal, ort, np.ones((h, w))


def card(cards, name):
    def load(kind):
        return np.asarray(Image.open(cards / f"{name}_{kind}.png").convert("RGBA"), np.float32) / 255

    albedo, normal, ort = load("albedo"), load("normal"), load("ort")
    alpha = ort[..., 3]
    ort = ort[..., :3]
    colour = np.where(ort[..., 1:2] > 0.5, albedo[..., :3] * FOLIAGE, albedo[..., :3])
    if not name.startswith("pad"):
        colour = dilate(colour, albedo[..., 3])
        near = distance_transform_edt(albedo[..., 3] < 0.5) < 0.02 * alpha.shape[1] / TILES[name][1][0]
        alpha = np.maximum(albedo[..., 3], alpha * near)
    ort[..., 2] = thinned(ort[..., 2], alpha.shape[1] / TILES[name][1][0])
    return colour, normal[..., :3], ort, alpha


def thinned(depth, pixels_per_metre):
    """Snow depth that falls to nothing at the rim of each cushion."""
    lying = depth > 0.2
    reach = np.clip(distance_transform_edt(lying) / (0.035 * pixels_per_metre), 0, 1)
    return gaussian_filter(depth, 0.004 * pixels_per_metre) * (0.25 + 0.75 * reach ** 0.7) * lying


def pillow(rng, col, normal, alpha):
    """Rounded cushion shading from the pad outline, with a rim frayed at needle scale."""
    reach = alpha.shape[1] / 22
    inside = distance_transform_edt(alpha > 0.5)
    height = gaussian_filter(np.sqrt(np.clip(inside / reach, 0, 1)), 3)
    lumps = value_noise(rng, alpha.shape, (alpha.shape[0] // 40, alpha.shape[1] // 40))
    grain = value_noise(rng, alpha.shape, (alpha.shape[0] // 5, alpha.shape[1] // 5))
    bent = normals_from_height(height * reach * 0.6 + lumps * 7 + grain * 1.2, 0.8)
    n = (normal * 2 - 1) * (1, 1, 1) + (bent * 2 - 1) * (1.4, 1.4, 0.4)
    normal = n / np.linalg.norm(n, axis=-1, keepdims=True) * 0.5 + 0.5
    rim = 1 - np.clip(inside / (reach * 0.6), 0, 1)
    col = col * (1 - rim[..., None] * np.array((0.2, 0.15, 0.08))) * (0.93 + 0.1 * lumps[..., None])
    frayed = alpha * ((inside > 4) | (value_noise(rng, alpha.shape, (alpha.shape[0] // 3, alpha.shape[1] // 3)) > 0.42))
    return col, normal, frayed


def mip_report(alpha, cutoff=0.5):
    """Alpha-test coverage per mip level and the alpha multiplier that restores level 0."""
    level, base = alpha.astype(np.float32), None
    rows = []
    for i in range(8):
        covered = (level > cutoff).mean()
        base = covered if base is None else base
        scale = cutoff / max(np.quantile(level, 1 - base), 1e-4)
        rows.append((i, covered / base, scale))
        h, w = level.shape
        if h % 2 or w % 2:
            break
        level = level.reshape(h // 2, 2, w // 2, 2).mean((1, 3))
    return rows


def tile(cards, name):
    col, nrm, mask, alpha = bark_tile() if name == "bark" else card(cards, name)
    if name.startswith("pad"):
        col, nrm, alpha = pillow(np.random.default_rng(TILES[name][0][0]), col, nrm, alpha)
    layers = [np.clip(dilate(data, alpha) * 255 + 0.5, 0, 255).astype(np.uint8) for data in (col, nrm, mask)]
    report = " ".join(f"mip{i}:{c:.2f}/x{s:.2f}" for i, c, s in mip_report(alpha))
    return name, layers, np.clip(alpha * 255 + 0.5, 0, 255).astype(np.uint8), report


def main():
    cards, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    albedo = np.zeros((ATLAS, ATLAS, 4), np.uint8)
    normal = np.zeros((ATLAS, ATLAS, 3), np.uint8)
    ort = np.zeros((ATLAS, ATLAS, 3), np.uint8)
    with ProcessPoolExecutor(6) as pool:
        for name, layers, alpha, report in pool.map(tile, [cards] * len(TILES), TILES):
            (x, y, w, h), _ = TILES[name]
            where = (slice(y, y + h), slice(x, x + w))
            for target, data in zip((albedo, normal, ort), layers):
                target[where][..., :3] = data
            albedo[where][..., 3] = alpha
            print(name, report)
    Image.fromarray(albedo).save(out / "albedo.png")
    for name, data in (("normal", normal), ("ort", ort)):
        Image.fromarray(data).resize((ATLAS // 2, ATLAS // 2), Image.BOX).save(out / f"{name}.png")


if __name__ == "__main__":
    main()
