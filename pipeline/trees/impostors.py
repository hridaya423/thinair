"""Assemble the baked views into the impostor atlases and their layout.

python impostors.py <raw_dir> <public/textures>
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from atlas import dilate, mip_report


def keep_area(alpha):
    """Scale coverage so that an alpha test keeps thin twigs' share of the area."""
    cut = np.quantile(alpha, 1 - alpha.mean())
    return np.clip(alpha * np.clip(0.5 / max(cut, 1e-3), 1.0, 1.7), 0, 1)


def coarse(direction):
    """Steps of 4 make the lossless file a quarter smaller. The error stays near 1 of 255."""
    return np.minimum(np.round(direction / 4) * 4, 255).astype(np.uint8)


def main():
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    layout = json.loads((raw / "layout.json").read_text())
    width, height = layout["atlas"]
    albedo = np.zeros((height, width, 4), np.uint8)
    normal = np.zeros((height, width, 4), np.uint8)
    normal[..., :3] = (128, 255, 128)
    for name, variant in layout["variants"].items():
        w, h = variant["tile"]
        for i, (x, y) in enumerate(variant["views"]):
            colour, direction = (np.fromfile(raw / f"{name}_{i}_{mode}.raw", np.uint8).reshape(h, w, 4) / 255
                                 for mode in (0, 1))
            alpha = keep_area(colour[..., 3])
            tile = (slice(y, y + h), slice(x, x + w))
            albedo[tile] = np.round(np.dstack([dilate(colour[..., :3], alpha), alpha]) * 255)
            normal[tile] = np.round(np.clip(dilate(direction, alpha), 0, 1) * 255)
    normal[..., :3] = coarse(normal[..., :3])
    looks = dict(albedo=(albedo, dict(quality=90, alpha_quality=100)), normal=(normal, dict(lossless=True)))
    with ThreadPoolExecutor() as pool:
        list(pool.map(lambda name: Image.fromarray(looks[name][0]).save(
            out / f"tree_impostor_{name}.webp", method=4, exact=True, **looks[name][1]), looks))
    (out / "tree_impostors.json").write_text(json.dumps(layout, separators=(",", ":")))
    print("impostor", " ".join(f"mip{i}:{c:.2f}/x{s:.2f}" for i, c, s in mip_report(albedo[..., 3] / 255)[:6]))
    for file in sorted(out.glob("tree_impostor*")):
        print(file.name, f"{file.stat().st_size / 1e6:.2f} MB")


main()
