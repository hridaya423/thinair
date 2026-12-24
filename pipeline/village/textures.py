"""Tileable cladding (albedo, normal) built from CC0 scans. 3 m per repeat.

The blue channel of the normal map holds one random value per board or shingle, in LEVELS steps that survive lossy compression.

python pipeline/village/textures.py <folder with the Poly Haven 1k maps> [name ...]
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates

from common import CLADDING, OUT_TEXTURES

sys.path.append(str(Path(__file__).parents[1] / "textures"))
from pack import pack

SIZE = 1024
METRES = 3.0
PX = SIZE / METRES
LEVELS = 15
SCANS = {"wood_planks_grey": (1.5, False), "weathered_planks": (2.0, False), "wood_shutter": (1.0, False), "raw_plank_wall": (1.87, True),
         "weathered_brown_planks": (1.8, True), "brown_planks_09": (1.0, True), "concrete_wall_006": (2.0, False), "white_rough_plaster": (1.0, False)}


def linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def noise(rng, sigma):
    n = gaussian_filter(rng.standard_normal((SIZE, SIZE)), sigma, mode="wrap")
    return n / n.std()


class Scan:
    def __init__(self, folder, name):
        metres, turned = SCANS[name]
        load = lambda kind: np.asarray(Image.open(folder / f"{name}_{kind}.jpg").convert("RGB"), float) / 255
        colour, normal = linear(load("diff")), load("nor") * 2 - 1
        if turned:
            colour = colour.transpose(1, 0, 2)
            normal = normal.transpose(1, 0, 2)[..., [1, 0, 2]] * np.array([-1.0, -1.0, 1.0])
        self.colour, self.metres = colour, metres
        self.slope = normal[..., :2] / np.maximum(normal[..., 2:], 0.3)
        self.luma = colour @ np.array([0.21, 0.72, 0.07])

    def strips(self, width):
        """Start columns of runs of `width` source pixels that stay inside one board."""
        dark = self.luma.mean(0)
        gap = dark < np.percentile(dark, 4)
        ok = [s for s in range(len(dark) - width) if not gap[s : s + width].any()]
        return ok or list(range(len(dark) - width))

    def patch(self, rng, x_px, y_px, width_px):
        """Colour and slope sampled for target pixel coordinates (x across the board from 0, y down the tile)."""
        h, w = self.luma.shape
        scale = w / (self.metres * PX)
        span = max(4, min(int(width_px * scale), w // 4))
        start = rng.choice(self.strips(span))
        repeats = max(1, round(METRES / self.metres))
        u = start + x_px / max(width_px, 1) * span
        v = (y_px * h * repeats / SIZE + rng.uniform(0, h)) % h
        at = [v.ravel(), u.ravel()]
        sample = lambda a: np.stack([map_coordinates(a[..., k], at, order=1, mode="wrap") for k in range(a.shape[-1])], -1).reshape(*x_px.shape, a.shape[-1])
        return sample(self.colour), sample(self.slope)


def cuts(rng, lo, hi):
    widths = []
    while sum(widths) < METRES:
        widths.append(rng.uniform(lo, hi))
    widths = np.array(widths) * METRES / sum(widths)
    return np.r_[0, np.cumsum(widths)] * PX


def slope_of(height):
    """Normal x (right) and y (up) over z for a height field in image rows."""
    dx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * PX / 2
    dy = (np.roll(height, 1, 0) - np.roll(height, -1, 0)) * PX / 2
    return np.dstack([-dx, -dy])


def flatten(colour, keep):
    """Removes the scan's large blotches so that no patch repeats visibly."""
    luma = colour @ np.array([0.21, 0.72, 0.07])
    wide = gaussian_filter(luma, 40, mode="wrap")
    return colour * ((wide.mean() / np.maximum(wide, 1e-4)) ** (1 - keep))[..., None]


def aim(colour, target, contrast=1.0):
    """Scales linear colour to the target mean reflectance, keeping the scan's variation."""
    mean = colour.reshape(-1, 3).mean(0)
    detail = colour / np.maximum(mean, 1e-4)
    luma = detail @ np.array([0.21, 0.72, 0.07])
    detail = 1 + (detail - 1) * 0.55 + ((luma - 1) * 0.45)[..., None]
    return np.maximum(1 + (detail - 1) * contrast, 0.05) * np.array(target)


def boards(folder, rng, sources, target, width, spread, warm, grey, gap=0.007, nails=True, contrast=1.0):
    y, x = np.mgrid[0:SIZE, 0:SIZE] + 0.5
    edges = cuts(rng, *width)
    colour, slope, height = np.zeros((SIZE, SIZE, 3)), np.zeros((SIZE, SIZE, 2)), np.zeros((SIZE, SIZE))
    tint, shade, own = np.ones((SIZE, SIZE, 3)), np.ones((SIZE, SIZE)), np.full((SIZE, SIZE), 0.5)
    scans = [Scan(folder, s) for s in sources]
    half_gap = gap * PX / 2
    battens = np.arange(0.31, METRES, 0.75) * PX
    for k in range(len(edges) - 1):
        x0, x1 = edges[k], edges[k + 1]
        cols = slice(int(np.ceil(x0 - 0.5)), int(np.ceil(x1 - 0.5)))
        lx = x[:, cols] - x0
        wide = x1 - x0
        scan = scans[rng.integers(len(scans))]
        colour[:, cols], slope[:, cols] = scan.patch(rng, lx, y[:, cols], wide)
        side = np.minimum(lx, wide - lx) - half_gap * rng.uniform(0.7, 1.6)
        round_over = np.clip(side / (0.009 * PX), 0, 1)
        cup = rng.uniform(-0.0022, 0.0028) * (1 - (2 * lx / wide - 1) ** 2)
        proud = rng.uniform(-0.004, 0.004)
        height[:, cols] = np.where(side < 0, -0.02, proud + cup - 0.0035 * (1 - round_over) ** 2)
        own[:, cols] = rng.uniform(0.03, 0.97)
        tone = np.exp(rng.normal(0, spread))
        age = rng.uniform(-1, 1)
        board_tint = tone * (1 + warm * max(age, 0) * np.array([0.22, 0.02, -0.16]))
        greyed = min(max(-age, 0) * grey, 0.85)
        tint[:, cols] = board_tint
        luma = colour[:, cols] @ np.array([0.21, 0.72, 0.07])
        colour[:, cols] += (luma[..., None] * np.array([1.02, 1.0, 0.97]) - colour[:, cols]) * greyed
        shade[:, cols] = np.where(side < 0, 0.06, 0.62 + 0.38 * round_over)
        for joint in rng.uniform(0, SIZE, rng.integers(1, 3)):
            d = np.abs((y[:, cols] - joint + SIZE / 2) % SIZE - SIZE / 2)
            cut = d < 1.3
            shade[:, cols] = np.where(cut, 0.3, shade[:, cols])
            height[:, cols] = np.where(cut, -0.008, height[:, cols])
            below = (y[:, cols] - joint) % SIZE
            shade[:, cols] *= 1 - 0.16 * np.exp(-below / (0.05 * PX)) * (side > 0)
        if nails:
            for row in battens:
                for nx in (wide * 0.24, wide * 0.76):
                    dy = (y[:, cols] - row - rng.uniform(-2, 2) + SIZE / 2) % SIZE - SIZE / 2
                    head = np.hypot(lx - nx, dy) < 1.7
                    height[:, cols] += 0.0015 * head
                    drip = np.exp(-((lx - nx) / 2.2) ** 2) * np.exp(-np.clip(dy, 0, None) / (rng.uniform(0.03, 0.14) * PX)) * (dy > 0)
                    shade[:, cols] *= (1 - 0.6 * head) * (1 - 0.5 * drip)
    colour = aim(colour, target, contrast) * tint * shade[..., None]
    return colour, slope * 0.85 + slope_of(height), own


def shingle(folder, rng):
    """Hand split larch shingles: irregular widths, thick butt ends, each weathered on its own."""
    y, x = np.mgrid[0:SIZE, 0:SIZE] + 0.5
    rows = 23
    row_h = SIZE / rows
    scans = [Scan(folder, s) for s in ("weathered_planks", "wood_planks_grey")]
    colour, slope, height, shade = np.zeros((SIZE, SIZE, 3)), np.zeros((SIZE, SIZE, 2)), np.zeros((SIZE, SIZE)), np.ones((SIZE, SIZE))
    tint = np.ones((SIZE, SIZE, 3))
    rot = noise(rng, (70, 45))
    best, own = np.full((SIZE, SIZE), -1.0), np.full((SIZE, SIZE), 0.5)
    for r in range(rows + 1):
        edges = cuts(rng, 0.06, 0.17)
        shift = rng.uniform(0, SIZE)
        for k in range(len(edges) - 1):
            wide = edges[k + 1] - edges[k]
            left = (edges[k] + shift) % SIZE
            lx_full = (x[0] - left) % SIZE
            cols = np.nonzero(lx_full < wide)[0]
            butt = (r % rows + 1) * row_h + rng.uniform(-0.07, 0.07) * row_h
            tilt = rng.uniform(-2.0, 2.0)
            top = butt - row_h * 1.7
            span = np.arange(int(top) - 4, int(butt) + 8)
            yy, xx = np.meshgrid(span % SIZE, cols, indexing="ij")
            lx = lx_full[xx]
            end = butt + tilt * (lx / wide - 0.5) - 2.5 * ((2 * lx / wide - 1) ** 4)
            raw = np.broadcast_to(span[:, None] + 0.5, lx.shape)
            t = 1 - (end - raw) / (row_h * 1.7)
            inside = (t > 0) & (t <= 1)
            take = inside & (t > best[yy, xx])
            if not take.any():
                continue
            c, s = scans[rng.integers(2)].patch(rng, lx, raw % SIZE, wide)
            yy, xx = yy[take], xx[take]
            best[yy, xx] = t[take]
            own[yy, xx] = rng.uniform(0.03, 0.97)
            colour[yy, xx], slope[yy, xx] = c[take], s[take]
            height[yy, xx] = (0.006 + 0.02 * t * rng.uniform(0.5, 1.2))[take]
            side = np.minimum(lx, wide - lx)[take]
            shade[yy, xx] = np.where(side < 1.3, 0.2, 1.0)
            height[yy, xx] = np.where(side < 1.3, 0.001, height[yy, xx])
            age = np.clip(0.5 + 0.3 * rot[yy, xx] + rng.normal(0, 0.2), 0, 1)[:, None]
            grey, red = np.array([1.0, 0.99, 0.96]), np.array([1.13, 0.96, 0.79])
            tint[yy, xx] = (red + (grey - red) * age) * np.exp(rng.normal(0, 0.15) - 0.55 * (rng.random() < 0.06) + 0.3 * (rng.random() < 0.05))
    under = np.clip((height - np.roll(height, 6, 0)) / -0.008, 0, 1)
    shade *= 1 - 0.85 * gaussian_filter(under, 1.0, mode="wrap")
    colour = aim(flatten(colour, 0.3), (0.27, 0.222, 0.172), 0.8) * tint * shade[..., None]
    return colour, slope * 0.7 + slope_of(gaussian_filter(height, 0.7, mode="wrap")), own


def slab(folder, rng, name, target, strength, contrast, seams):
    scan = Scan(folder, name)
    y, x = np.mgrid[0:SIZE, 0:SIZE] + 0.5
    repeats = max(1, round(METRES / scan.metres))
    h, w = scan.luma.shape
    at = [(y * h * repeats / SIZE).ravel() % h, (x * w * repeats / SIZE).ravel() % w]
    sample = lambda a: np.stack([map_coordinates(a[..., k], at, order=1, mode="wrap") for k in range(a.shape[-1])], -1).reshape(SIZE, SIZE, a.shape[-1])
    colour, slope = sample(scan.colour), sample(scan.slope) * strength
    colour = aim(flatten(colour, 0.25), target, contrast)
    height = 0.0006 * noise(rng, 1.2)
    if seams:
        lines = np.minimum(y % (SIZE / 4), SIZE / 4 - y % (SIZE / 4))
        joint = np.clip(1 - lines / 2.2, 0, 1)
        height -= 0.004 * joint
        colour *= (1 - 0.25 * joint)[..., None]
        for cx in np.arange(0.125, 1, 0.25) * SIZE:
            for cy in np.arange(0.5, 4) * SIZE / 4:
                hole = np.clip(1.5 - np.hypot(x - cx, y - cy) / 4.5, 0, 1)
                height -= 0.006 * hole
                colour *= (1 - 0.45 * hole)[..., None]
    return colour, slope + slope_of(height), np.full((SIZE, SIZE), 0.5)


def shutter(folder, rng):
    colour, slope, own = boards(folder, rng, ("weathered_planks",), (0.052, 0.032, 0.022), (0.09, 0.12), 0.1, 0.4, 0.3, 0.006, False)
    y = np.mgrid[0:SIZE, 0:SIZE][0] + 0.5
    local = (y % (SIZE / 40)) / (SIZE / 40)
    height = 0.012 * local - 0.01 * (local < 0.18)
    return colour * (0.35 + 0.8 * np.clip((local - 0.08) * 2.0, 0, 1))[..., None], slope * 0.6 + slope_of(height), own


MAKERS = {
    "shingle": shingle,
    "boards_dark": lambda f, r: boards(f, r, ("weathered_planks", "weathered_brown_planks"), (0.125, 0.064, 0.037), (0.11, 0.17), 0.15, 0.7, 0.55),
    "boards_orange": lambda f, r: boards(f, r, ("wood_shutter", "weathered_brown_planks", "brown_planks_09"), (0.43, 0.18, 0.055), (0.11, 0.16), 0.17, 0.5, 0.6, contrast=0.9),
    "render": lambda f, r: slab(f, r, "white_rough_plaster", (0.74, 0.71, 0.65), 0.35, 0.14, False),
    "concrete": lambda f, r: slab(f, r, "concrete_wall_006", (0.3, 0.29, 0.265), 0.8, 0.8, True),
    "shutter": shutter,
    "boards_gold": lambda f, r: boards(f, r, ("raw_plank_wall", "brown_planks_09"), (0.56, 0.272, 0.082), (0.09, 0.15), 0.2, 0.45, 0.6, contrast=0.85),
    "boards_silver": lambda f, r: boards(f, r, ("wood_planks_grey", "brown_planks_09"), (0.3, 0.272, 0.235), (0.10, 0.19), 0.1, 0.9, 0.95),
}


def save(name, colour, slope, own):
    colour, slope, own = colour[::-1], slope[::-1], own[::-1]
    normal = np.dstack([slope, np.ones((SIZE, SIZE))])
    normal /= np.linalg.norm(normal, axis=2)[..., None]
    normal[..., 2] = np.round(own * LEVELS) / LEVELS * 2 - 1
    albedo, normal = ((np.clip(data, 0, 1) * 255).round().astype(np.uint8) for data in (srgb(colour), normal * 0.5 + 0.5))
    Image.fromarray(albedo).save(OUT_TEXTURES / f"clad_{name}_albedo.webp", quality=95 if name == "render" else 86, method=6)
    pack(OUT_TEXTURES / f"clad_{name}_normal", normal, 80)


def main():
    folder = Path(sys.argv[1])
    wanted = sys.argv[2:] or CLADDING
    OUT_TEXTURES.mkdir(parents=True, exist_ok=True)
    for index, name in enumerate(CLADDING):
        if name in wanted:
            save(name, *MAKERS[name](folder, np.random.default_rng(40 + index)))
            print("texture", name, flush=True)


if __name__ == "__main__":
    main()
