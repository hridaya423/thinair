import hashlib, json, shutil, subprocess, zlib
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, distance_transform_edt, map_coordinates, zoom

DATA, KEEP = Path("public/data"), Path(".cache/wall")
FILES = ["height.bin", "mask.webp", "sky.webp", "trees.bin", "world.json"]
N, HALF = 4096, 2048
X0, X1, Z0, Z1 = -1900, 130, -1500, -520
CLEAR, BLEND = 16, 14

KEEP.mkdir(parents=True, exist_ok=True)
stamp = KEEP / "output.sha"
digest = hashlib.sha1((DATA / "height.bin").read_bytes()).hexdigest()
if not (KEEP / "height.bin").exists() or (stamp.exists() and digest != stamp.read_text()):
    for f in FILES:
        shutil.copy(DATA / f, KEEP / f)

meta = json.loads((KEEP / "world.json").read_text())
planes = np.frombuffer(zlib.decompress((KEEP / "height.bin").read_bytes()), "u1")
delta = planes[:N * N].astype(np.uint32) | (planes[N * N:].astype(np.uint32) << 8)
full = meta["lo"] + (np.cumsum(delta.reshape(N, N), axis=1) & 0xFFFF).astype("f4") * meta["step"]
box = np.s_[Z0 + HALF:Z1 + HALF, X0 + HALF:X1 + HALF]
z = full[box].astype("f4")
rows, cols = z.shape
X, Z = np.meshgrid(np.arange(cols, dtype="f4") + X0 + 0.5, np.arange(rows, dtype="f4") + Z0 + 0.5)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def noise(u, v, scale_u, scale_v, seed):
    table = np.random.default_rng(seed).random((256, 256)).astype("f4")
    return map_coordinates(table, [v / scale_v, u / scale_u], order=3, mode="grid-wrap") * 2 - 1


def slope(h):
    gy, gx = np.gradient(h)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


subprocess.run(["bun", "pipeline/rock/keepout.ts", str(KEEP / "keep.json")], check=True)
points = np.array(json.loads((KEEP / "keep.json").read_text()), "f4")
ij = np.round(points - [X0 + 0.5, Z0 + 0.5]).astype(int)
ij = ij[(ij[:, 0] >= 0) & (ij[:, 0] < cols) & (ij[:, 1] >= 0) & (ij[:, 1] < rows)]
free = np.ones(z.shape, bool)
free[ij[:, 1], ij[:, 0]] = False
gap = distance_transform_edt(free)

line = np.array(meta["line"], "f4")
line = line[(line[:, 0] > X0 - 100) & (line[:, 0] < X1 + 100) & (line[:, 1] < -500)]
line = line[np.argsort(line[:, 0])]
north = smoothstep(0, 30, np.interp(X, line[:, 0], line[:, 1]) - Z)

steep = smoothstep(30, 40, slope(gaussian_filter(z, 4)))
steep = smoothstep(0.08, 0.4, gaussian_filter(steep, 9))
window = smoothstep(X0, X0 + 90, X) * smoothstep(X1, X1 - 60, X) * smoothstep(Z0, Z0 + 60, Z) * smoothstep(Z1, Z1 - 40, Z)
weight = steep * north * window * smoothstep(CLEAR, CLEAR + BLEND, gap)

base = gaussian_filter(z, 9)
gy, gx = np.gradient(gaussian_filter(z, 28))
size = np.hypot(gx, gy) + 1e-6
downx, downz = -gx / size, -gy / size

rng = np.random.default_rng(31)
u = X + noise(X, Z, 70, 70, 2) * 14 + noise(X, base, 30, 45, 3) * 4
level = base + (X + 800) * 0.055 + noise(X, Z, 90, 90, 4) * 10 + noise(X, Z, 34, 34, 5) * 1.6

edges = [level.min() - 40]
while edges[-1] < level.max() + 40:
    edges.append(edges[-1] + rng.choice([7, 12, 19, 29, 44], p=[0.15, 0.25, 0.3, 0.2, 0.1]))
edges = np.array(edges, "f4")
bed = np.clip(np.searchsorted(edges, level) - 1, 0, len(edges) - 2)

recess = np.zeros_like(z)
at = X0 - 40.0
while at < X1 + 40:
    at += rng.uniform(45, 105)
    lean = rng.uniform(-0.25, 0.25)
    d = np.abs(u - at - (base - 1500) * lean + noise(X, base, 25, 25, 6) * 5)
    recess += rng.uniform(7, 13) * np.clip(1 - d / rng.uniform(9, 17), 0, 1) ** 1.3
    recess -= rng.uniform(3, 7) * smoothstep(28, 6, np.abs(u - at - rng.uniform(22, 34)))

for k in np.unique(bed):
    here = bed == k
    cuts = [u.min() - 30]
    while cuts[-1] < u.max() + 30:
        cuts.append(cuts[-1] + rng.uniform(7, 38))
    cuts = np.array(cuts, "f4")
    push = rng.uniform(-2.6, 2.6, len(cuts)).astype("f4")
    c = np.clip(np.searchsorted(cuts, u[here]) - 1, 0, len(cuts) - 2)
    edge = np.minimum(u[here] - cuts[c], cuts[c + 1] - u[here])
    recess[here] += push[c] + rng.uniform(0.6, 2.4) * smoothstep(2.0, 0.0, edge)

sample = [Z - Z0 - 0.5 + downz * recess, X - X0 - 0.5 + downx * recess]
rock = map_coordinates(base, sample, order=1, mode="nearest")

level = rock + (level - base)
bed = np.clip(np.searchsorted(edges, level) - 1, 0, len(edges) - 2)
low, high = edges[bed], edges[bed + 1]
f = (level - low) / (high - low)
tread = 0.5
stepped = low + (high - low) * np.where(f < tread, f * 0.1 / tread, 0.1 + (f - tread) * 0.9 / (1 - tread))
bite = smoothstep(-0.35, 0.25, noise(X, Z, 58, 40, 8))
rock += (stepped - level) * bite
rock += np.abs(noise(X, Z, 9, 9, 9)) * -1.6 + noise(X, Z, 3.5, 3.5, 10) * 0.45

wall = gaussian_filter((slope(gaussian_filter(z, 4)) > 42).astype("f4"), 2)
foot = smoothstep(0.02, 0.2, gaussian_filter(wall, 14)) * smoothstep(42, 32, slope(gaussian_filter(z, 4)))
foot *= north * window * smoothstep(CLEAR, CLEAR + BLEND, gap)
talus = np.maximum(noise(X, Z, 4.2, 4.2, 11), 0) * 2.2 + np.maximum(noise(X, Z, 9, 9, 12), 0) * 1.8

out = z + np.clip(rock - z, -18, 18) * weight + talus * foot * (1 - weight)
full[box] = out

q = np.round((full - meta["lo"]) / meta["step"]).clip(0, 65535).astype(np.int32)
q[:, 1:] -= q[:, :-1].copy()
d = (q & 0xFFFF).astype("<u2")
(DATA / "height.bin").write_bytes(zlib.compress(np.concatenate([(d & 255).astype("u1").ravel(), (d >> 8).astype("u1").ravel()]).tobytes(), 9))

new_slope = slope(out)
half = np.s_[(Z0 + HALF) // 2:(Z1 + HALF) // 2, (X0 + HALF) // 2:(X1 + HALF) // 2]
mask = np.array(Image.open(KEEP / "mask.webp").convert("RGB"))
bare = zoom(smoothstep(40, 52, new_slope) * smoothstep(0.1, 0.6, weight), 0.5, order=1) * 255
mask[half][..., 0] = np.maximum(mask[half][..., 0], bare.round().astype("u1"))
Image.fromarray(mask).save(DATA / "mask.webp", lossless=True, method=6)


def visibility(h):
    n, m = h.shape
    i, j = np.mgrid[0:n, 0:m]
    total = np.zeros_like(h)
    for k in range(16):
        a = 2 * np.pi * (k + 0.5) / 16
        best, r = np.zeros_like(h), 1.0
        for _ in range(16):
            y = np.clip((i + np.sin(a) * r).astype(int), 0, n - 1)
            x = np.clip((j + np.cos(a) * r).astype(int), 0, m - 1)
            best = np.maximum(best, (h[y, x] - h) / (r * 4))
            r *= 1.32
        total += 1 - best / np.sqrt(1 + best * best)
    return total / 16


sky = np.array(Image.open(KEEP / "sky.webp").convert("RGB"))
ratio = (visibility(out[::4, ::4]) + 0.05) / (visibility(z[::4, ::4]) + 0.05)
ratio = zoom(ratio, 2, order=1)[:(Z1 - Z0) // 2, :(X1 - X0) // 2]
sky[half][..., 0] = np.clip(sky[half][..., 0] * ratio, 0, 255).astype("u1")
Image.fromarray(sky).save(DATA / "sky.webp", lossless=True, method=6)

trees = np.fromfile(KEEP / "trees.bin", dtype=[("x", "<u2"), ("z", "<u2"), ("h", "u1"), ("r", "u1")])
col = (trees["x"] / 16 - HALF - X0).astype(int)
row = (trees["z"] / 16 - HALF - Z0).astype(int)
inside = (col >= 0) & (col < cols) & (row >= 0) & (row < rows)
drop = np.zeros(len(trees), bool)
moved = gaussian_filter(np.abs(out - z), 2)
drop[inside] = (moved[row[inside], col[inside]] > 1.0) & (gaussian_filter(new_slope, 1.5)[row[inside], col[inside]] > 34)
trees[~drop].tofile(DATA / "trees.bin")
meta["trees"] = int((~drop).sum())
(DATA / "world.json").write_text(json.dumps(meta))
stamp.write_text(hashlib.sha1((DATA / "height.bin").read_bytes()).hexdigest())
Image.fromarray((weight * 255).astype("u1")).save(KEEP / "weight.png")
print("changed", int((np.abs(out - z) > 0.5).sum()), "max", float(np.abs(out - z).max()), "trees removed", int(drop.sum()), "nearest change", float(gap[np.abs(out - z) > 0.05].min()))
