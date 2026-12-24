"""Compare each LOD and the impostor with LOD0: covered pixels, linear luminance and red/blue ratio.

python measure.py <work_dir>
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from review import HEIGHTS, job

HERE = Path(__file__).parent
LODS = (None, 0, 1, 2, "impostor")
LIGHTS = ("side", "back", "noon")
EYES = ([0, 12, 80], [70, 25, 35])
LUMA = np.array((0.2126, 0.7152, 0.0722))


def linear(image):
    c = image / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def tree_pixels(stills, name, sky):
    image = np.asarray(Image.open(stills / f"{name}.png").convert("RGB"), float)
    mask = np.abs(image - sky).sum(2) > 24
    return np.array((mask.sum(), *linear(image[mask]).mean(0)))


def main():
    work = Path(sys.argv[1])
    stills, listing = work / "measure", work / "measure.json"
    jobs = [dict(job(f"{name}~{light}~{view}~{lod}", light, eye, [0, height * 0.5, 0], 16,
                     [] if lod is None else [dict(name=name, lod=lod, at=[0, 0, 0])], 600, 600), noGround=True)
            for name, height in HEIGHTS.items() for light in LIGHTS
            for view, eye in enumerate(EYES) for lod in LODS]
    listing.write_text(json.dumps(jobs))
    subprocess.run(["node", str(HERE / "shoot.mjs"), str(listing), str(stills)], check=True)
    for name in HEIGHTS:
        for light in LIGHTS:
            skies = [np.asarray(Image.open(stills / f"{name}~{light}~{v}~None.png").convert("RGB"), float)
                     for v in range(len(EYES))]
            seen = {lod: np.mean([tree_pixels(stills, f"{name}~{light}~{v}~{lod}", sky)
                                  for v, sky in enumerate(skies)], 0) for lod in LODS[1:]}
            row = []
            for lod in LODS[2:]:
                cover, *rgb = seen[lod] / seen[0]
                luminance = (seen[lod][1:] @ LUMA) / (seen[0][1:] @ LUMA)
                row.append(f"{lod}: cover {cover:.2f} lum {luminance:.2f} r/b {rgb[0] / rgb[2]:.2f}")
            print(f"{name:15s} {light:5s}", " | ".join(row))


main()
