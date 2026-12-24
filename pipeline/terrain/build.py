"""Builds the runtime terrain from IGN LiDAR HD. Inputs in .cache/geo, outputs in public/data and .cache/build."""
import json, zlib, sys
from pathlib import Path
import numpy as np
from numba import njit, prange
from scipy.interpolate import CubicSpline, RBFInterpolator
from scipy.ndimage import gaussian_filter, distance_transform_edt, maximum_filter, zoom, map_coordinates
from shapely.geometry import shape, Polygon
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
GEO, BUILD, OUT = ROOT / ".cache/geo", ROOT / ".cache/build", ROOT / "public/data"
BUILD.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
N, HALF = 4096, 2048
E0, N0 = 990448, 6571798
course = json.loads((ROOT / "pipeline/course.json").read_text())


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def slope_deg(z):
    gy, gx = np.gradient(z)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def world_grid():
    c = np.arange(N, dtype="f4") - HALF + 0.5
    return np.meshgrid(c, c)


def polygons(name, tolerance=None):
    for f in json.loads((GEO / f"{name}.json").read_text(encoding="utf8")):
        g = shape(f["geometry"])
        for p in getattr(g, "geoms", [g]):
            if p.geom_type == "Polygon":
                c = np.array(p.exterior.coords)[:, :2]
                yield np.c_[c[:, 0] - E0, -(c[:, 1] - N0)], f["properties"]


def raster(polys, value=None):
    img = Image.new("I", (N, N), 0)
    d = ImageDraw.Draw(img)
    for i, p in enumerate(polys, 1):
        d.polygon([(float(x) + HALF, float(z) + HALF) for x, z in p], fill=i if value is None else value)
    return np.array(img)


def line_points(step=2.0):
    p = np.array(course["line"], float)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p[:, :2], axis=0).T))]
    return CubicSpline(d, p)(np.arange(0, d[-1], step))


def offset_field():
    pts = np.array(course["line"] + course["anchors"], float)
    rbf = RBFInterpolator(pts[:, :2], pts[:, 2], kernel="linear", smoothing=2.0)
    c = np.linspace(-HALF, HALF, 257)
    X, Z = np.meshgrid(c, c)
    coarse = rbf(np.c_[X.ravel(), Z.ravel()]).reshape(257, 257)
    coarse = gaussian_filter(coarse, 2.2)
    ij = np.arange(N, dtype="f4") / 16
    I, J = np.meshgrid(ij, ij, indexing="ij")
    return map_coordinates(coarse, [I, J], order=1).astype("f4"), coarse


def terrace(delta, buildings):
    ids = raster([b for b, _ in buildings])
    inside = ids > 0
    dist, (ii, jj) = distance_transform_edt(~inside, return_indices=True)
    level = np.zeros(len(buildings) + 1, "f4")
    for i, (b, _) in enumerate(buildings, 1):
        x, z = b.mean(0)
        level[i] = delta[int(np.clip(z + HALF, 0, N - 1)), int(np.clip(x + HALF, 0, N - 1))]
    near = level[ids[ii, jj]]
    w = 1 - smoothstep(2.5, 11.0, dist)
    return delta * (1 - w) + near * w, ids, level, dist


def snow(base):
    s = slope_deg(gaussian_filter(base, 1.4))
    hold = 1 - smoothstep(40, 56, s)
    near, wide = gaussian_filter(base, 3.5), gaussian_filter(base, 11)
    depth = 1.3 + np.clip(near - base, -0.7, 2.6) * 0.95 + np.clip(wide - base, -1.2, 3.0) * 0.4
    z = base + np.maximum(depth, 0.15) * gaussian_filter(hold, 1.2)
    soft = gaussian_filter(z, 1.8)
    return z * (1 - hold) + soft * hold, hold


def detour(line):
    out = line.copy()
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(line[:, :2], axis=0).T))]
    t = np.gradient(line[:, :2], d, axis=0)
    side = np.c_[-t[:, 1], t[:, 0]] / np.hypot(*t.T)[:, None]
    for at, shift, reach in course["detours"]:
        w = np.clip(1 - np.abs(d - at) / reach, 0, 1)
        out[:, :2] += side * (shift * w * w * (3 - 2 * w))[:, None]
    return out


def weather(z):
    X, Z = world_grid()
    for x, y, inner, outer, sigma in course["weathered"]:
        r = np.hypot(X - x, Z - y)
        near = r < outer
        i, j = np.where(near)
        box = np.s_[i.min() - 40:i.max() + 41, j.min() - 40:j.max() + 41]
        w = smoothstep(outer, inner, r[box])
        z[box] = z[box] * (1 - w) + gaussian_filter(z[box], sigma) * w
    return z


def corridor(z, line):
    mask = np.zeros((N, N), bool)
    ij = np.clip((line[:, :2] + HALF).astype(int), 0, N - 1)
    mask[ij[:, 1], ij[:, 0]] = True
    dist = distance_transform_edt(~mask).astype("f4")
    X, Z = world_grid()
    village = smoothstep(-420, -640, Z) * smoothstep(60, 160, X)
    half = 17 * (1 - village) + 7 * village
    w = 1 - smoothstep(half, half * 2.1, dist)
    w *= smoothstep(-40, 90, X)
    smooth = gaussian_filter(z, 7)
    return z * (1 - w) + smooth * w, w, dist


def stamp(z, s, groom):
    X, Z = world_grid()
    d = np.array(s["to"], float) - [s["x"], s["z"]]
    d /= np.linalg.norm(d)
    along = (X - s["x"]) * d[0] + (Z - s["z"]) * d[1]
    side = (X - s["x"]) * -d[1] + (Z - s["z"]) * d[0]
    L, W, H = s["length"], s["width"], s["height"]
    if s["kind"] == "roller":
        a = np.clip(along / L, 0, 1)
        lift = H * np.sin(np.pi * a) ** 2
    else:
        a = np.clip(along / L, 0, 1)
        lift = H * a**1.9 * (1 - smoothstep(0.0, 1.6, along - L))
    lift *= 1 - smoothstep(W / 2 - 1.2, W / 2 + (1.4 if s["kind"] == "kicker" else 5), np.abs(side))
    near = (np.abs(along - L / 2) < L) & (np.abs(side) < W)
    groom[near] = np.maximum(groom[near], 0.85)
    return z + lift.astype("f4")


def lake(z):
    c = course["lake"]
    X, Z = world_grid()
    dx, dz = X - c["x"], Z - c["z"]
    ang = np.arctan2(dz / c["b"], dx / c["a"])
    wob = 1 + 0.07 * np.sin(3 * ang + 0.6) + 0.05 * np.sin(5 * ang + 2.1) + 0.03 * np.sin(9 * ang)
    r = np.hypot(dx / c["a"], dz / c["b"]) / wob
    edge = (r - 1) * c["b"]
    ice = edge < 0
    w = 1 - smoothstep(0, 46, edge)
    bank = c["y"] + np.clip(edge, 0, 50) * 0.10
    return np.where(ice, c["y"], z * (1 - w) + bank * w).astype("f4"), edge


@njit(parallel=True, fastmath=True)
def sky_visibility(z, cell, dirs, steps):
    n = z.shape[0]
    out = np.zeros((n, n), np.float32)
    for i in prange(n):
        for j in range(n):
            acc = 0.0
            for k in range(dirs):
                a = 2 * np.pi * (k + 0.5) / dirs
                cx, cz, best = np.cos(a), np.sin(a), 0.0
                r = 1.0
                for _ in range(steps):
                    x, y = int(j + cx * r), int(i + cz * r)
                    if x < 0 or y < 0 or x >= n or y >= n:
                        break
                    t = (z[y, x] - z[i, j]) / (r * cell)
                    if t > best:
                        best = t
                    r *= 1.32
                acc += 1 - best / np.sqrt(1 + best * best)
            out[i, j] = acc / dirs
    return out


def detect_trees(canopy, blocked, dist_line, slope):
    h = np.where(blocked, 0, np.clip(canopy, 0, 34))
    h = gaussian_filter(h, 0.7)
    small, large = maximum_filter(h, 5), maximum_filter(h, 7)
    peak = (h > 3.0) & (((h < 9) & (h == small)) | ((h >= 9) & (h == large)))
    i, j = np.nonzero(peak)
    hh = canopy[i, j].clip(3, 34)
    rng = np.random.default_rng(7)
    keep = (dist_line[i, j] > 9) & (slope[i, j] < 62)
    far = dist_line[i, j]
    p = np.where(far < 500, 1.0, np.where(far < 1000, 0.75, 0.5))
    keep &= rng.random(len(i)) < p
    i, j, hh = i[keep], j[keep], hh[keep]
    out = np.zeros(len(i), dtype=[("x", "<u2"), ("z", "<u2"), ("h", "u1"), ("r", "u1")])
    out["x"] = ((j + rng.random(len(j))) * 16).clip(0, 65535)
    out["z"] = ((i + rng.random(len(i))) * 16).clip(0, 65535)
    out["h"] = (hh * 7).clip(0, 255)
    out["r"] = rng.integers(0, 256, len(i))
    return out


def pack_height(z, path, lo, step):
    q = np.round((z - lo) / step).clip(0, 65535).astype(np.int32)
    q[:, 1:] -= q[:, :-1].copy()
    d = (q & 0xFFFF).astype("<u2")
    planes = np.concatenate([(d & 255).astype("u1").ravel(), (d >> 8).astype("u1").ravel()])
    path.write_bytes(zlib.compress(planes.tobytes(), 9))
    return path.stat().st_size


def main():
    print("offset field")
    delta, coarse = offset_field()
    np.save(BUILD / "delta_coarse.npy", coarse)
    remove = [np.array(p) for p in course["removeBuildings"]]
    c = course["lake"]
    buildings = []
    for b, props in polygons("batiment"):
        m = b.mean(0)
        if np.abs(m).max() > HALF - 10 or any(np.hypot(*(m - r)) < 9 for r in remove):
            continue
        if np.hypot((m[0] - c["x"]) / (c["a"] + 30), (m[1] - c["z"]) / (c["b"] + 24)) < 1:
            continue
        buildings.append((b, props))
    print("buildings", len(buildings))
    delta, ids, level, bdist = terrace(delta, buildings)
    (BUILD / "buildings.json").write_text(json.dumps([
        {"id": i, "footprint": np.round(b, 2).tolist(), "delta": round(float(level[i]), 2), "height": p["hauteur"]}
        for i, (b, p) in enumerate(buildings, 1)]))
    base = np.load(GEO / "mnt_1m.npy") + delta
    np.save(BUILD / "delta_1m.npy", delta)
    print("snow")
    z, hold = snow(base)
    z = weather(z)
    line = line_points()
    z, groom, dist = corridor(z, line)
    line = detour(line)
    for s in course["stamps"]:
        z = stamp(z, s, groom)
    z, shore = lake(z)
    inside = ids > 0
    z = z.astype("f4")
    slope = slope_deg(z)
    np.save(BUILD / "height_1m.npy", z)

    canopy = np.load(GEO / "mnh_1m.npy")
    lifts = raster([])
    d = Image.new("L", (N, N), 0)
    dr = ImageDraw.Draw(d)
    for f in json.loads((GEO / "transport_par_cable.json").read_text(encoding="utf8")):
        g = shape(f["geometry"])
        for l in getattr(g, "geoms", [g]):
            p = np.array(l.coords)[:, :2]
            dr.line([(x - E0 + HALF, -(y - N0) + HALF) for x, y in p], fill=255, width=16)
    blocked = (np.array(d) > 0) | (bdist < 2.5) | (shore < 5)
    trees = detect_trees(canopy, blocked, dist, slope_deg(gaussian_filter(base, 2)))
    trees = trees[np.argsort((trees["z"] // 2048).astype(int) * 64 + trees["x"] // 2048, kind="stable")]
    (OUT / "trees.bin").write_bytes(trees.tobytes())
    print("trees", len(trees))

    print("masks")
    rock = smoothstep(42, 55, slope + gaussian_filter(np.random.default_rng(1).normal(0, 1, (N, N)), 5) * 40)
    rock *= 1 - np.clip(groom * 1.3, 0, 1)
    forest = gaussian_filter(np.where(blocked, 0, (canopy > 3)).astype("f4"), 2.5)
    half = z[::4, ::4]
    vis = sky_visibility(half.astype(np.float32), 4.0, 20, 18)
    vis = np.clip(zoom(vis, 2, order=1), 0, 1)
    rgb = np.stack([rock, groom, forest], -1).reshape(N // 2, 2, N // 2, 2, 3).mean((1, 3))
    Image.fromarray((rgb * 255).round().astype("u1")).save(OUT / "mask.webp", lossless=True, method=6)
    water = raster([w for w, _ in polygons("surface_hydrographique")]) > 0
    ice = np.clip(gaussian_filter((water & (slope < 9) | (shore < 0)).astype("f4"), 1.5) * 2 - 0.6, 0, 1)
    ice = ice.reshape(N // 2, 2, N // 2, 2).mean((1, 3))
    layers = np.stack([vis, ice, np.zeros_like(vis)], -1)
    Image.fromarray((layers * 255).round().astype("u1")).save(OUT / "sky.webp", lossless=True, method=6)

    lo, step = 1050.0, 0.025
    size = pack_height(z, OUT / "height.bin", lo, step)
    meta = {"size": N, "cell": 1, "lo": lo, "step": step, "lake": course["lake"],
            "line": np.round(np.c_[line[::4, 0], line[::4, 1], map_coordinates(z, [line[::4, 1] + HALF - .5, line[::4, 0] + HALF - .5], order=1)], 2).tolist(),
            "trees": len(trees), "range": [float(z.min()), float(z.max())]}
    (OUT / "world.json").write_text(json.dumps(meta))
    print("height.bin MB", size / 1e6, meta["range"])


main()
