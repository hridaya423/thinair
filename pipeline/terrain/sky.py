"""Share of the sky that each 2 m of ground sees (red), and lake ice (green), from the terrain of the game."""
import json
import math
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

DATA = Path(__file__).resolve().parents[2] / "public/data"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
CELL = 2.0
DIRECTIONS = 32
REACH = 1500


def heights():
    meta = json.loads((DATA / "world.json").read_text())
    raw = np.frombuffer(zlib.decompress((DATA / "height.bin").read_bytes()), "u1").astype("u4")
    low, high = raw.reshape(2, meta["size"], meta["size"])
    return meta["lo"] + (np.cumsum(low | high << 8, 1) & 0xFFFF) * meta["step"]


def visibility(z):
    levels = [F.avg_pool2d(torch.tensor(z, dtype=torch.float32, device=DEV)[None, None], 2)]
    for _ in range(5):
        levels.append(F.avg_pool2d(levels[-1], 2))
    ground = levels[0][0, 0]
    n = ground.shape[0]
    axis = (torch.arange(n, device=DEV) + 0.5) / n * 2 - 1
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    seen = torch.zeros_like(ground)
    for k in range(DIRECTIONS):
        turn = 2 * math.pi * (k + 0.5) / DIRECTIONS
        horizon, r = torch.zeros_like(ground), 2.5
        while r < REACH:
            level = min(5, max(0, int(math.log2(max(1, r * 0.12 / CELL)))))
            step = r / CELL * 2 / n
            at = torch.stack([x + math.cos(turn) * step, y + math.sin(turn) * step], -1)[None]
            there = F.grid_sample(levels[level], at, mode="bilinear", padding_mode="border", align_corners=False)[0, 0]
            horizon = torch.maximum(horizon, (there - ground) / r)
            r *= 1.22
        seen += 1 - horizon / torch.sqrt(1 + horizon * horizon)
    return (seen / DIRECTIONS).cpu().numpy()


if __name__ == "__main__":
    ice = np.asarray(Image.open(sys.argv[1] if len(sys.argv) > 1 else DATA / "sky.webp").convert("RGB"))[..., 1]
    seen = (visibility(heights()) * 255).round().astype("u1")
    Image.fromarray(np.stack([seen, ice, np.zeros_like(ice)], -1)).save(DATA / "sky.webp", lossless=True, method=6)
