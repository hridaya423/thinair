import os
import sys

import numpy as np
from PIL import Image

from build_list import ASSETS

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "textures"))
from pack import pack

work = sys.argv[1]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "public", "textures")
LIMESTONE = np.array([0.232, 0.24, 0.247])


def linear(v):
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def encoded(v):
    return np.where(v <= 0.0031308, v * 12.92, 1.055 * np.power(np.maximum(v, 0), 1 / 2.4) - 0.055)


for i, name in enumerate(ASSETS):
    albedo = linear(np.asarray(Image.open(os.path.join(work, f"{name}_albedo.png")).convert("RGB"), np.float32) / 255)
    baked = albedo.sum(2) > 0.004
    luma = albedo @ [0.2126, 0.7152, 0.0722]
    mean = luma[baked].mean()
    chroma = albedo / np.maximum(luma, 1e-4)[..., None]
    chroma /= chroma[baked].mean(0)
    detail = np.clip((luma / mean) ** 0.8, 0.25, 2.1)
    grey = LIMESTONE * detail[..., None] * (1 + 0.22 * (np.clip(chroma, 0.5, 1.6) - 1))
    grey[~baked] = LIMESTONE
    pack(os.path.join(out, f"boulder_{i}_albedo"), np.round(encoded(np.clip(grey, 0, 1)) * 255).astype(np.uint8), 80)
    normal = np.array(Image.open(os.path.join(work, f"{name}_normal.png")).convert("RGB"))
    normal[normal.sum(2) < 8] = (128, 200, 128)
    pack(os.path.join(out, f"boulder_{i}_normal"), normal)
    a, n = (os.path.getsize(os.path.join(out, f"boulder_{i}_{k}.avif")) for k in ("albedo", "normal"))
    print(i, name, round(float(mean), 3), a, n)
