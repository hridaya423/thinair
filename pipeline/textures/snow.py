"""Packs scanned snow surfaces: red and green hold the slope in texture space, blue holds height with cavity shade."""
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SRC, OUT = ROOT / ".cache/snow", ROOT / "public/textures"
SIZE = 1024
SCANS = {
    "snow_crust": ("snow_02_nor_gl.jpg", "snow_02_disp.jpg", "snow_02_ao.jpg"),
    "snow_wind": ("s6/Snow006_2K-JPG_NormalGL.jpg", "s6/Snow006_2K-JPG_Displacement.jpg", "s6/Snow006_2K-JPG_AmbientOcclusion.jpg"),
    "snow_chop": tuple(f"s12/Snow012_2K-JPG_{kind}.jpg" for kind in ("NormalGL", "Displacement", "AmbientOcclusion")),
}


def load(name, mode):
    return np.asarray(Image.open(SRC / name).convert(mode).resize((SIZE, SIZE), Image.LANCZOS)).astype("f4") / 255


for out, (normal, height, cavity) in SCANS.items():
    n = load(normal, "RGB") * 2 - 1
    n[..., :2] -= n[..., :2].mean((0, 1))
    h = load(height, "L")
    low, high = np.percentile(h, [0.5, 99.5])
    h = np.clip((h - low) / (high - low), 0, 1) * load(cavity, "L")
    packed = np.stack([n[..., 0] * 0.5 + 0.5, 0.5 - n[..., 1] * 0.5, h], -1)
    Image.fromarray((np.clip(packed, 0, 1) * 255).round().astype("u1")).save(OUT / f"{out}.jpg", quality=90, subsampling=0)
    print(out, n[..., :2].std((0, 1)), h.mean())
