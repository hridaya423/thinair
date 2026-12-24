"""Render the review set into docs/review/trees/.

python review.py <work_dir>
"""

import json
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).parent
OUT = HERE.parents[1] / "docs" / "review" / "trees"
HEIGHTS = {"spruce_a": 18, "spruce_b": 14, "spruce_c": 6, "spruce_d": 9, "snag": 9, "broadleaf_bare": 11,
           "spruce_old": 19, "spruce_broken": 12, "spruce_twin": 16, "spruce_young": 5, "snag_tall": 13}


def one(name, lod=0):
    return [dict(name=name, lod=lod, at=[0, 0, 0])]


def job(name, light, eye, at, fov, trees, width=1280, height=960):
    return dict(name=name, light=light, eye=eye, at=at, fov=fov, trees=trees, width=width, height=height)


def jobs():
    out = []
    for name, h in HEIGHTS.items():
        for light in ("side", "back"):
            out.append(job(f"{name}_{light}_003m", light, [0, 1.9, 4.6], [-0.4, 2.4, 0], 55, one(name)))
            out.append(job(f"{name}_{light}_025m", light, [0, 2, max(25, h * 1.7)], [0, h * 0.47, 0], 48, one(name)))
            out.append(job(f"{name}_{light}_150m", light, [0, 10, 150], [0, h * 0.5, 0], 9, one(name)))
            gap = max(5.0, h * 0.42)
            row = [dict(name=name, lod=lod, at=[(i - 1.5) * gap, 0, 0]) for i, lod in enumerate((0, 1, 2, "impostor"))]
            out.append(job(f"lods_{name}_{light}", light, [0, h * 0.6, max(45, h * 4)], [0, h * 0.48, 0],
                           32, row, 1600, 700))
        out.append(job(f"above_{name}", "noon", [0, h + 14, 0.05], [0, 0, 0], 40, one(name), 800, 800))
        out.append(job(f"below_{name}", "side", [0.9, 1.4, 1.6], [0, h * 0.55, -0.1], 75, one(name), 800, 800))
        out.append(job(f"high_{name}", "side", [5, h + 4, 8], [0, h * 0.45, 0], 45, one(name), 800, 800))
    return out


def sheet(path, files, columns, cell):
    tiles = [Image.open(f).convert("RGB") for f in files]
    height = tiles[0].height * cell // tiles[0].width
    canvas = Image.new("RGB", (cell * columns, height * ((len(tiles) + columns - 1) // columns)), (30, 30, 30))
    for i, (tile, file) in enumerate(zip(tiles, files)):
        at = ((i % columns) * cell, (i // columns) * height)
        canvas.paste(tile.resize((cell, height), Image.LANCZOS), at)
        ImageDraw.Draw(canvas).text((at[0] + 6, at[1] + 6), file.stem, fill=(255, 255, 0))
    canvas.save(path, quality=88)


def atlas_preview(path, files):
    flat = []
    for file in files:
        image = Image.open(file).convert("RGBA")
        back = Image.new("RGBA", image.size, (150, 185, 215, 255))
        back.alpha_composite(image)
        flat.append(back.convert("RGB").resize((800, 800 * image.height // image.width), Image.LANCZOS))
    canvas = Image.new("RGB", (800 * len(flat), flat[0].height))
    for i, image in enumerate(flat):
        canvas.paste(image, (800 * i, 0))
    canvas.save(path, quality=88)


def main():
    work = Path(sys.argv[1])
    stills = work / "review"
    listing = work / "review.json"
    listing.write_text(json.dumps(jobs()))
    subprocess.run(["node", str(HERE / "shoot.mjs"), str(listing), str(stills)], check=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in HEIGHTS:
        sheet(OUT / f"{name}_distances.jpg",
              [stills / f"{name}_{light}_{d}.png" for light in ("side", "back") for d in ("003m", "025m", "150m")],
              3, 533)
        sheet(OUT / f"{name}_lods.jpg", [stills / f"lods_{name}_{light}.png" for light in ("side", "back")], 1, 1600)
        sheet(OUT / f"{name}_angles.jpg", [stills / f"{view}_{name}.png" for view in ("below", "above", "high")], 3, 533)
        for light in ("side", "back"):
            Image.open(stills / f"{name}_{light}_003m.png").convert("RGB").save(OUT / f"{name}_{light}_close.jpg",
                                                                               quality=88)
    atlas_preview(OUT / "atlas_branch.jpg", [work / "atlas" / "albedo.png"])
    atlas_preview(OUT / "atlas_impostor.jpg", [HERE.parents[1] / "public" / "textures" / "tree_impostor_albedo.webp"])


if __name__ == "__main__":
    main()
