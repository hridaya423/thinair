"""Build a two-metre grid of wind loading and downhill snow transport.

The upwind horizon is inspired by the Winstral shelter index
https://chm.readthedocs.io/en/develop/api/classWinstral.html
The fetch distances and snow volumes are tuned for the game.
"""

import json
import math
from pathlib import Path
import zlib

import numpy as np
from scipy.ndimage import gaussian_filter, shift


DATA = Path(__file__).resolve().parents[2] / "public" / "data"
CELL = 2
WIND = math.atan2(0.56, 0.83)  # src/world/wind.ts, in world XZ


def terrain():
    meta = json.loads((DATA / "world.json").read_text())
    n = meta["size"]
    raw = zlib.decompress((DATA / "height.bin").read_bytes())
    lo, hi = np.frombuffer(raw, "u1").reshape(2, n, n)
    height = np.cumsum((hi.astype("u2") << 8) | lo, axis=1, dtype="u2")
    return height.reshape(n // CELL, CELL, n // CELL, CELL).mean(
        (1, 3), dtype="f4"
    ) * meta["step"] + meta["lo"]


def shelter(h):
    # Average the highest obstruction over a sector. Subtract the local
    # grade to distinguish a lip from a constant incline facing the wind.
    low = gaussian_filter(h, 6)
    dz, dx = np.gradient(low, CELL)
    screened = np.zeros_like(h)
    for deviation, weight in ((-15, 0.25), (0, 0.5), (15, 0.25)):
        angle = WIND + math.radians(deviation)
        x, z = math.cos(angle), math.sin(angle)
        highest = np.full_like(h, -2.0)
        for distance in (6, 12, 23, 44, 78, 136, 240):
            up = shift(h, (z * distance / CELL, x * distance / CELL), order=1, mode="nearest")
            np.maximum(highest, (up - h - 0.45) / distance, out=highest)
        screened += weight * np.tanh((highest + (dx * x + dz * z) * 0.65) * 3.2)
    return screened


def move(depth, x, z):
    # Outflow is split between the two axes. Each face transfers at
    # most its share of the available snow and the edges stay closed.
    result = depth.copy()
    for flow, axis in ((x, 1), (z, 0)):
        for sign in (-1, 1):
            flux = np.maximum(flow * sign, 0) * depth
            if axis:
                flux[:, -1 if sign > 0 else 0] = 0
            else:
                flux[-1 if sign > 0 else 0] = 0
            result -= flux
            result += np.roll(flux, sign, axis)
    return result


def deposit(h):
    h = gaussian_filter(h, 0.8)
    lee = shelter(h)
    # Snow crosses exposed crests and settles on the lee side. Vary the
    # amount swept up with the size of the fetch in the surrounding bowl.
    lift = np.clip(0.44 - 0.4 * lee + (h - gaussian_filter(h, 3)) * 0.15, 0.025, 0.9)
    depth = np.ones_like(h)
    for _ in range(16):
        depth = move(depth, lift * 0.59, lift * 0.41)
    # Transport a mobile upper layer downhill into fans. Update the
    # surface as it fills so snow spills around rocks and out of hollows.
    for step in range(32):
        if step % 4 == 0:
            dz, dx = np.gradient(gaussian_filter(h + depth, 0.84), CELL)
            grade = np.hypot(dx, dz)
            flow = np.clip((grade - 0.35) * 1.45, 0, 0.92) / np.maximum(np.abs(dx) + np.abs(dz), 0.01)
        depth = move(depth, -dx * flow, -dz * flow)
    if not np.isfinite(depth).all() or depth.min() < -1e-5 or abs(depth.mean() - 1) > 0.001:
        raise ValueError("Invalid snow transport")
    return gaussian_filter(depth, 0.82)


if __name__ == "__main__":
    depth = deposit(terrain())
    # Cap the long tail of deep deposits and pack a single 6-bit field.
    # The game puts it in the blue channel of the existing skylight map.
    packed = np.rint(np.minimum(depth * 16, 63)).astype("u1")
    payload = zlib.compress(packed.tobytes(), 9)
    (DATA / "snow_load.bin").write_bytes(payload)
    print("10th, median, 90th percentile", np.percentile(depth, (10, 50, 90)), "bytes", len(payload))
