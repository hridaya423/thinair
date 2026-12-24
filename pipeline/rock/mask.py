import sys

from PIL import Image

r, g, _ = Image.open(sys.argv[1]).convert("RGB").split()
with open(sys.argv[2], "wb") as f:
    f.write(r.tobytes() + g.tobytes())
