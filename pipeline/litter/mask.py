"""Raw planes for place.ts: rock, groomed, tree shade, footpaths. python mask.py <out>"""

import sys

import numpy as np
from PIL import Image

planes = np.asarray(Image.open("public/data/mask.webp").convert("RGB"))
paths = np.asarray(Image.open("public/data/village_paths.webp").convert("L"))
with open(sys.argv[1], "wb") as f:
    f.write(np.concatenate([planes.transpose(2, 0, 1), paths[None]]).tobytes())
