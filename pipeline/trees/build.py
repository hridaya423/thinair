"""Grow the trees, match LOD silhouette and brightness, write public/models/trees.glb.

The atlas folder also gets bake/trees.glb: lod0 with snow cards, the source of the impostors.

python build.py <atlas_dir> <out_glb>
"""

import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

import glb
from geometry import smoothstep
from species import trees

BUDGET = ((3000, 50000), (900, 5700), (120, 330))
SNOW_LUMA = 0.835


class Silhouette:
    """Software rasteriser that measures what each LOD covers and how bright it looks from the side."""

    def __init__(self, atlas, size=1024, cell=0.1):
        image = Image.open(atlas / "albedo.png").resize((size, size), Image.BOX)
        data = np.asarray(image, np.float32) / 255
        rgb = np.where(data[..., :3] <= 0.04045, data[..., :3] / 12.92, ((data[..., :3] + 0.055) / 1.055) ** 2.4)
        self.luma = rgb @ np.array((0.2126, 0.7152, 0.0722), np.float32)
        self.alpha = data[..., 3]
        self.depth = np.asarray(Image.open(atlas / "ort.png").resize((size, size), Image.BOX), np.float32)[..., 2] / 255
        self.size, self.cell = size, cell

    def measure(self, arrays, views=3):
        """Mean covered pixels, and brightness as (part scaled by occlusion, part lit snow keeps)."""
        pos, _, uv, col, tri = arrays
        covered, brightness = 0, []
        for k in range(views):
            a = k * math.pi / views + 0.2
            x = pos[:, 0] * math.cos(a) - pos[:, 2] * math.sin(a)
            toward = pos[:, 0] * math.sin(a) + pos[:, 2] * math.cos(a)
            px = np.stack([(x + 8) / self.cell, (pos[:, 1] + 1) / self.cell], 1)
            zbuf = np.full((int(21 / self.cell), int(16 / self.cell)), -np.inf, np.float32)
            shade = np.zeros((2, *zbuf.shape), np.float32)
            for t in tri:
                self.raster(px[t], toward[t], uv[t], col[t, :2].mean(0), zbuf, shade)
            seen = np.isfinite(zbuf)
            covered += seen.sum()
            brightness.append(shade[:, seen].mean(1))
        return covered / views, np.mean(brightness, 0)

    def raster(self, p, z, uv, occlusion_snow, zbuf, shade):
        lo = np.floor(p.min(0)).astype(int)
        hi = np.ceil(p.max(0)).astype(int) + 1
        e1, e2 = p[1] - p[0], p[2] - p[0]
        area = e1[0] * e2[1] - e1[1] * e2[0]
        if abs(area) < 1e-6:
            return
        x = np.arange(lo[0], hi[0]) + 0.5 - p[0, 0]
        y = np.arange(lo[1], hi[1])[:, None] + 0.5 - p[0, 1]
        b = (x * e2[1] - y * e2[0]) / area
        c = (y * e1[0] - x * e1[1]) / area
        inside = (b >= 0) & (c >= 0) & (b + c <= 1)
        if not inside.any():
            return
        rows, cols = np.nonzero(inside)
        b, c = b[rows, cols], c[rows, cols]
        tex = ((uv[0] + np.outer(b, uv[1] - uv[0]) + np.outer(c, uv[2] - uv[0])) * self.size).astype(int)
        opaque = self.alpha[tex[:, 1], tex[:, 0]] > 0.5
        u, v = tex[:, 0] / self.size, tex[:, 1] / self.size
        pad = (u > 0.5) & (u < 0.875) & (v > 0.5) & (v < 0.75)
        opaque &= ~pad | (self.depth[tex[:, 1], tex[:, 0]] > 1 - occlusion_snow[1] + 0.05)
        toward = z[0] + b * (z[1] - z[0]) + c * (z[2] - z[0])
        rows, cols = rows + lo[1], cols + lo[0]
        front = opaque & (toward > zbuf[rows, cols])
        rows, cols, tex = rows[front], cols[front], tex[front]
        zbuf[rows, cols] = toward[front]
        occlusion, snow = occlusion_snow
        depth = self.depth[tex[:, 1], tex[:, 0]]
        shown = smoothstep(0.0, 0.3, depth - (1 - snow))
        luma = self.luma[tex[:, 1], tex[:, 0]]
        luma = luma + (SNOW_LUMA - luma) * shown
        lit = 0.45 * shown
        shade[0, rows, cols] = luma * occlusion * (1 - lit)
        shade[1, rows, cols] = luma * lit


def matched(tree, lod, target, ruler):
    """Widen the cards until the coarse LOD covers what LOD0 covers, then even out its brightness."""
    lo, hi = 0.6, 3.2
    for _ in range(4):
        widen = (lo + hi) / 2
        covered, _ = ruler.measure(tree.build(lod, widen).arrays())
        lo, hi = (widen, hi) if covered < target[0] else (lo, widen)
    pos, nrm, uv, col, tri = tree.build(lod, widen).arrays()
    covered, (occluded, lit) = ruler.measure((pos, nrm, uv, col, tri))
    gain = float(np.clip((target[1].sum() - lit) / occluded, 0.35, 1.6))
    col = col.copy()
    col[:, 0] = np.clip(col[:, 0] * gain, 0, 1)
    return (pos, nrm, uv, col, tri), widen, covered / target[0], gain


def outside_in(pos, nrm, uv, col, tri):
    """Opaque snow first, then the outer crown, so that the depth test rejects what lies behind."""
    solid = (uv[tri[:, 0], 0] > 0.9375) & (uv[tri[:, 0], 1] < 0.5)
    middle = pos[tri].mean(1)
    return pos, nrm, uv, col, tri[np.lexsort((-np.hypot(middle[:, 0], middle[:, 2]), ~solid))]


def grow(name, tree, lod, ruler):
    full = tree.build(0, 1.0).arrays()
    if lod == 0:
        arrays = outside_in(*tree.build(0, 1.0, solid=True).arrays())
        note = f"h={full[0][:, 1].max():.1f} w={np.ptp(full[0][:, 0]):.1f}x{np.ptp(full[0][:, 2]):.1f}"
    else:
        arrays, widen, ratio, gain = matched(tree, lod, ruler.measure(full), ruler)
        note = f"widen={widen:.2f} cover={ratio:.2f} gain={gain:.2f}"
    count = len(arrays[4])
    low, high = BUDGET[lod]
    return arrays, full, f"{name}_lod{lod}={count} {note}" + ("" if low <= count <= high else f" !! outside {low}-{high}")


def main():
    atlas, out = Path(sys.argv[1]), Path(sys.argv[2])
    ruler = Silhouette(atlas)
    meshes, plain = {}, {}
    jobs = [(name, tree, lod) for name, tree in trees().items() for lod in range(3)]
    with ProcessPoolExecutor(8) as pool:
        for (name, _, lod), (arrays, full, line) in zip(jobs, pool.map(grow, *zip(*jobs), [ruler] * len(jobs))):
            meshes[f"{name}_lod{lod}"] = arrays
            if lod == 0:
                plain[f"{name}_lod0"] = full
            print(line)
    out.parent.mkdir(parents=True, exist_ok=True)
    images = [atlas / f"{name}.png" for name in ("albedo", "normal", "ort")]
    extras = dict(
        colorAttribute="r=occlusion g=snow b=windPhase a=windWeight, not a tint",
        maskTexture="occlusionTexture r=occlusion g=translucency b=snowDepth")
    glb.write(out, meshes, images, extras)
    (atlas / "bake").mkdir(exist_ok=True)
    glb.write(atlas / "bake" / "trees.glb", plain, images, extras)
    print(f"{out} {out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
