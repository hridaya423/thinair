"""Tileable surface detail: groomed snow crumbs and utility noise."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, distance_transform_edt, map_coordinates

from pack import pack

ROOT = Path(__file__).resolve().parents[2]
OUT, SRC = ROOT / "public/textures", ROOT / ".cache/tex"
rng = np.random.default_rng(11)


def spectrum(n, beta, lo=1, hi=None, stretch=(1, 1), angle=0.0):
    f = np.fft.fftfreq(n) * n
    fx, fy = np.meshgrid(f, f)
    c, s = np.cos(angle), np.sin(angle)
    u, v = (fx * c + fy * s) * stretch[0], (-fx * s + fy * c) * stretch[1]
    r = np.hypot(u, v)
    amp = np.where(r >= lo, 1 / np.maximum(r, 1) ** beta, 0)
    if hi:
        amp *= np.exp(-((r / hi) ** 2))
    z = np.fft.ifft2(amp * np.fft.fft2(rng.normal(size=(n, n)))).real
    return (z - z.mean()) / z.std()


def normals(h, strength):
    gx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * strength
    gy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * strength
    l = np.sqrt(gx**2 + gy**2 + 1)
    return -gx / l, -gy / l


def u8(x):
    return (np.clip(x, 0, 1) * 255).round().astype("u1")


def snow():
    n, tile, tall = 1024, 1.6, 0.04
    local = np.random.default_rng(5)
    cell = tile / n
    h = np.zeros((n, n))
    for low, high, count in ((0.03, 0.055, 70), (0.015, 0.03, 520), (0.007, 0.015, 3200), (0.0035, 0.007, 11000)):
        for _ in range(count):
            r = local.uniform(low, high) / cell
            cx, cy, turn, phase = local.uniform(0, n), local.uniform(0, n), local.uniform(0, np.pi), local.uniform(0, 6.3, 3)
            reach = int(r * 1.7) + 2
            y, x = np.mgrid[-reach:reach + 1, -reach:reach + 1]
            px, py = x + int(cx) - cx, y + int(cy) - cy
            u, v = px * np.cos(turn) + py * np.sin(turn), (py * np.cos(turn) - px * np.sin(turn)) * local.uniform(1, 1.6)
            a = np.arctan2(v, u)
            edge = r * (1 + 0.22 * np.sin(2 * a + phase[0]) + 0.14 * np.sin(3 * a + phase[1]) + 0.09 * np.sin(5 * a + phase[2]))
            dome = np.clip(1 - (np.hypot(u, v) / edge) ** 2.6, 0, 1) ** 0.5 * r * cell * local.uniform(0.45, 0.8)
            ix, iy = (x + int(cx)) % n, (y + int(cy)) % n
            h[iy, ix] = np.maximum(h[iy, ix], h[iy, ix] * 0.35 * (dome > 0) + dome)
    grain = gaussian_filter(local.normal(size=(n, n)), 0.9, mode="wrap")
    h = gaussian_filter(h, 0.7, mode="wrap") + grain / grain.std() * 0.00035 + spectrum(n, 1.6, 3, 60) * 0.0012
    nx, ny = normals(h, 0.5 / cell)
    H = np.clip((h - np.percentile(h, 0.2)) / tall, 0, 1)
    pack(OUT / "snow_detail", np.stack([u8(nx * 0.5 + 0.5), u8(ny * 0.5 + 0.5), u8(H)], -1))


def noise():
    n = 512
    a = spectrum(n, 1.7, 2)
    b = spectrum(n, 1.0, 6)
    pts = rng.random((90, 2)) * n
    grid = np.ones((3 * n, 3 * n), bool)
    for ox in range(3):
        for oy in range(3):
            q = (pts + [ox * n, oy * n]).astype(int)
            grid[q[:, 1], q[:, 0]] = False
    cell = distance_transform_edt(grid)[n:2 * n, n:2 * n]
    out = np.stack([u8(a * 0.17 + 0.5), u8(b * 0.17 + 0.5), u8(cell / cell.max())], -1)
    Image.fromarray(out).save(OUT / "noise.webp", lossless=True)


for name in sys.argv[1:] or ("snow", "noise"):
    {"snow": snow, "noise": noise}[name]()
