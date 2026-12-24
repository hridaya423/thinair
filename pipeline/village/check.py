"""Numerical checks on the built village. Run after build.py with the same VILLAGE_WORK.

python pipeline/village/check.py
"""
import json
import struct

import numpy as np
import shapely

from common import OUT_DATA, OUT_MODELS, ROOF_BOX, ROOF_LO, ROOF_RES, ROOF_STEP, WORK, World
from massing import build_all
from style import apply
from topology import analyse

PROBE = 0.1


def read_glb(path):
    data = path.read_bytes()
    size = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20 : 20 + size])
    return doc, data[20 + size + 8 :]


def accessor(doc, blob, index):
    a = doc["accessors"][index]
    view = doc["bufferViews"][a["bufferView"]]
    kind = {5126: "<f4", 5123: "<u2", 5125: "<u4", 5121: "u1", 5120: "i1"}[a["componentType"]]
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
    return np.frombuffer(blob, kind, a["count"] * width, view["byteOffset"]).reshape(a["count"], width)


def shell_triangles():
    """{material: (triangles n x 3 x 3 in world space, mean vertex normal per triangle)}."""
    doc, blob = read_glb(WORK / "shell_raw.glb")
    out = {}
    for node in doc["nodes"]:
        for prim in doc["meshes"][node["mesh"]]["primitives"]:
            name = doc["materials"][prim["material"]]["name"]
            pos = accessor(doc, blob, prim["attributes"]["POSITION"]).astype(float) + node["translation"]
            nrm = accessor(doc, blob, prim["attributes"]["NORMAL"])
            idx = accessor(doc, blob, prim["indices"]).ravel().reshape(-1, 3)
            out.setdefault(name, []).append((pos[idx], nrm[idx].mean(1)))
    return {name: tuple(np.concatenate(part) for part in zip(*parts)) for name, parts in out.items()}


class Column:
    """Vertical ray queries against a triangle set."""

    def __init__(self, tris):
        self.tris = tris
        lo, hi = tris[:, :, [0, 2]].min(1), tris[:, :, [0, 2]].max(1)
        self.tree = shapely.STRtree(shapely.box(lo[:, 0], lo[:, 1], hi[:, 0], hi[:, 1]))

    def hits(self, x, z):
        """(height, triangle index) of every triangle above or below the point."""
        found = self.tree.query(shapely.points(x, z))
        t = self.tris[found]
        u, v = t[:, :, 0] - x, t[:, :, 2] - z
        det = (v[:, 1] - v[:, 2]) * (u[:, 0] - u[:, 2]) + (u[:, 2] - u[:, 1]) * (v[:, 0] - v[:, 2])
        ok = np.abs(det) > 1e-10
        t, u, v, det, found = t[ok], u[ok], v[ok], det[ok], found[ok]
        a = ((v[:, 1] - v[:, 2]) * -u[:, 2] + (u[:, 2] - u[:, 1]) * -v[:, 2]) / det
        b = ((v[:, 2] - v[:, 0]) * -u[:, 2] + (u[:, 0] - u[:, 2]) * -v[:, 2]) / det
        c = 1 - a - b
        inside = (a >= -1e-6) & (b >= -1e-6) & (c >= -1e-6)
        y = a * t[:, 0, 1] + b * t[:, 1, 1] + c * t[:, 2, 1]
        return y[inside], found[inside]


def report(title, value, limit=None, ok=None):
    mark = "" if ok is None else ("  ok" if ok else "  <-- FAIL")
    print(f"{title:52s} {value}{'' if limit is None else f'  ({limit})'}{mark}")


def budgets(tris, panes, info):
    total = sum(len(t) for t, _ in tris.values())
    size = (OUT_MODELS / "village_shell.glb").stat().st_size
    instances = sum(m["count"] for m in info["modules"].values())
    report("shell triangles", total, "< 1,200,000", total < 1_200_000)
    report("shell size MB", round(size / 1e6, 2), "< 20", size < 20e6)
    report("kit instances", instances, "< 40,000", instances < 40_000)
    report("panes", len(panes), "10,000 to 16,000", 10_000 <= len(panes) <= 16_000)
    doc, _ = read_glb(OUT_MODELS / "village_kit.glb")
    counts = {m["name"]: sum(doc["accessors"][p["indices"]]["count"] // 3 for p in m["primitives"]) for m in doc["meshes"]}
    high = {k: v for k, v in counts.items() if k.endswith("lod0")}
    low = {k: v for k, v in counts.items() if k.endswith("lod1")}
    report("kit lod0 triangles min / max", f"{min(high.values())} / {max(high.values())}", "150 to 900", 150 <= min(high.values()) and max(high.values()) <= 900)
    report("kit lod1 triangles max", max(low.values()), "< 60", max(low.values()) < 60)


def pane_counts(panes, buildings):
    counts = np.bincount(panes[:, 6].astype(int), minlength=max(b.id for b in buildings) + 1)
    per = np.array([counts[b.id] for b in buildings])
    report("panes per building min / median / max", f"{per.min()} / {int(np.median(per))} / {per.max()}")
    empty = [b for b in buildings if not counts[b.id]]
    report("buildings without panes", f"{len(empty)} of {len(buildings)}, largest footprint {max((b.poly.area for b in empty), default=0):.0f} m2")
    report("panes of named buildings", {f"{b.name}:{b.id}": int(counts[b.id]) for b in buildings if b.name})


def pane_offsets(panes, buildings):
    """Distance in front of the own wall: the nearest wall edge that faces the same way and reaches the pane."""
    _, faces = analyse(buildings)
    walls = {}
    for b in buildings:
        edges = [e for per in faces[b.id] for face in per for e in face.edges]
        walls[b.id] = tuple(np.array(v) for v in zip(*[(e.a, e.b, e.n, max(e.top_a, e.top_b)) for e in edges]))
    offsets = np.full(len(panes), np.nan)
    for i, (x, y, z, yaw, _, height, ident, _) in enumerate(panes):
        a, end, n, top = walls[int(ident)]
        length = np.maximum(np.linalg.norm(end - a, axis=1), 1e-9)
        rel = np.array([x, z]) - a
        along, off = (rel * (end - a)).sum(1) / length, (rel * n).sum(1)
        fits = (n @ [np.sin(yaw), np.cos(yaw)] > 0.7) & (along > -0.05) & (along < length + 0.05) & (off > -0.3) & (off < 0.8) & (top > y - height / 2)
        if fits.any():
            offsets[i] = off[fits][np.argmin(np.abs(off[fits]))]
    lost = int(np.isnan(offsets).sum())
    found = offsets[~np.isnan(offsets)]
    report("panes with no wall behind them", lost, ok=lost == 0)
    report("pane offset in front of wall, min / max m", f"{found.min():.3f} / {found.max():.3f}", "0 to 0.4", found.min() > 0 and found.max() <= 0.4)


def buried(panes, buildings, world, tris):
    solids = [(t.poly, t.roof) for b in buildings for t in b.terraces]
    tree = shapely.STRtree([poly for poly, _ in solids])
    trim = tris["trim"][0]
    face = np.cross(trim[:, 1] - trim[:, 0], trim[:, 2] - trim[:, 0])
    ledges = trim[face[:, 1] < -0.9 * np.linalg.norm(face, axis=1)]
    roofs = np.concatenate([tris["roofsnow"][0], tris["roof"][0], ledges])
    column = Column(roofs)
    up = np.cross(roofs[:, 1] - roofs[:, 0], roofs[:, 2] - roofs[:, 0])[:, 1] > 0
    x = panes[:, 0] + np.sin(panes[:, 3]) * PROBE
    z = panes[:, 2] + np.cos(panes[:, 3]) * PROBE
    bottom = panes[:, 1] - panes[:, 5] / 2
    reach = panes[:, 1] + panes[:, 5] / 2 + 0.9
    under_ground = world.ground(x, z) > bottom
    point, solid = tree.query(shapely.points(x, z), predicate="within")
    inside = np.zeros(len(panes), bool)
    for i, k in zip(point, solid):
        inside[i] |= float(solids[k][1].y(x[i], z[i])) > bottom[i] + 0.02
    snowed = np.zeros(len(panes), bool)
    for i in range(len(panes)):
        y, found = column.hits(x[i], z[i])
        above = (y > bottom[i] + 0.02) & (y < reach[i])
        if above.any():
            snowed[i] = up[found[above][np.argmin(y[above])]]
    for title, mask in (("panes below the ground", under_ground), ("panes inside another volume", inside), ("panes buried in roof snow", snowed)):
        report(title, int(mask.sum()), ok=not mask.any())
        if mask.any():
            print("    buildings:", sorted({int(v) for v in panes[mask, 6]})[:20])


def roof_raster(tris):
    x0, x1, z0, z1 = ROOF_BOX
    raw = np.fromfile(OUT_DATA / "village_roofs.bin", "<u2").reshape(int((z1 - z0) / ROOF_RES), int((x1 - x0) / ROOF_RES))
    column = Column(tris["roofsnow"][0])
    rng = np.random.default_rng(11)
    rows, cols = np.nonzero(raw)
    pick = rng.choice(len(rows), 1000, replace=False)
    nearest, smooth = [], []
    for i, j in zip(rows[pick], cols[pick]):
        x = x0 + (j + rng.random()) * ROOF_RES
        z = z0 + (i + rng.random()) * ROOF_RES
        y, _ = column.hits(x, z)
        if not len(y):
            continue
        nearest.append(abs(y.max() - (ROOF_LO + raw[i, j] * ROOF_STEP)))
        u, v = (x - x0) / ROOF_RES - 0.5, (z - z0) / ROOF_RES - 0.5
        j0, i0 = int(np.floor(u)), int(np.floor(v))
        corners = raw[i0 : i0 + 2, j0 : j0 + 2]
        if corners.shape == (2, 2) and corners.all():
            fu, fv = u - j0, v - i0
            h = ROOF_LO + corners * ROOF_STEP
            value = (h[0, 0] * (1 - fu) + h[0, 1] * fu) * (1 - fv) + (h[1, 0] * (1 - fu) + h[1, 1] * fu) * fv
            smooth.append(abs(y.max() - value))
    report("raster points with no mesh under them", f"{1000 - len(nearest)} of 1000 (cell edges at the rim)")
    for title, errors in (("nearest cell", nearest), ("bilinear", smooth)):
        errors = np.array(errors)
        report(f"raster vs mesh, {title}: median / 95% m", f"{np.median(errors):.3f} / {np.percentile(errors, 95):.3f}", "median < 0.03", np.median(errors) < 0.03)


def snow_shape(buildings, tris):
    column = Column(tris["roofsnow"][0])
    rng = np.random.default_rng(12)
    thick = []
    for b in buildings:
        for t in b.terraces:
            core = t.poly.buffer(-(1.4 + t.inset))
            if core.is_empty:
                continue
            x0, z0, x1, z1 = core.bounds
            pts = rng.uniform((x0, z0), (x1, z1), (12, 2))
            for x, z in pts[shapely.contains_xy(core, pts[:, 0], pts[:, 1])][:3]:
                y, _ = column.hits(x, z)
                if len(y):
                    thick.append(y.max() - float(t.roof.y(x, z, round_ridge=1.0)))
    thick = np.array(thick)
    report("snow thickness away from the rim, 2% / median / 98% m", " / ".join(f"{v:.2f}" for v in np.percentile(thick, (2, 50, 98))), "0.6 to 1.4")
    outlines = shapely.union_all([t.poly for b in buildings for t in b.terraces])
    shapely.prepare(outlines)
    verts = tris["roofsnow"][0].reshape(-1, 3)[::3]
    outside = verts[~shapely.contains_xy(outlines, verts[:, 0], verts[:, 2])]
    overhang = shapely.distance(shapely.points(outside[:, 0], outside[:, 2]), outlines)
    report("snow overhang past the walls, median / 99% / max m", f"{np.median(overhang):.2f} / {np.percentile(overhang, 99):.2f} / {overhang.max():.2f}", "0.25 to 0.5")


def mesh_quality(tris, buildings):
    for name, (t, normals) in tris.items():
        face = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        area = np.linalg.norm(face, axis=1) / 2
        flipped = ((face * normals).sum(1) < 0) & (area > 1e-4)
        keys = np.unique(np.round(t.reshape(-1, 3) * 256).astype(np.int64), axis=0, return_inverse=True)[1].reshape(-1, 3)
        duplicate = len(keys) - len(np.unique(np.sort(keys, axis=1), axis=0))
        edges = np.sort(np.concatenate([keys[:, [0, 1]], keys[:, [1, 2]], keys[:, [2, 0]]]), axis=1)
        shared = np.unique(edges, axis=0, return_counts=True)[1]
        report(f"{name}: slivers / duplicate / flipped / 3+ face edges", f"{int((area < 1e-5).sum())} / {duplicate} / {int(flipped.sum())} / {int((shared > 2).sum())} of {len(shared)}")
    solids = [(t.poly, t.roof) for b in buildings for t in b.terraces]
    tree = shapely.STRtree([poly for poly, _ in solids])
    t = tris["wall"][0]
    face = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    size = np.linalg.norm(face, axis=1)
    level = (size > 0.02) & (np.abs(face[:, 1]) < 0.01 * size)
    centre, n = t[level].mean(1), face[level] / size[level, None]

    def enclosed(p):
        out = np.zeros(len(p), bool)
        point, solid = tree.query(shapely.points(p[:, 0], p[:, 2]), predicate="within")
        for i, k in zip(point, solid):
            out[i] |= float(solids[k][1].y(p[i, 0], p[i, 2])) > p[i, 1]
        return out

    inward = enclosed(centre + n * 0.05) & ~enclosed(centre - n * 0.05)
    report("wall triangles facing into their building", f"{int(inward.sum())} of {len(centre)}", ok=inward.sum() <= 0.001 * len(centre))


def main():
    world = World()
    buildings = build_all(world)
    apply(buildings)
    tris = shell_triangles()
    panes = np.fromfile(OUT_DATA / "village_panes.bin", "<f4").reshape(-1, 8).astype(float)
    info = json.loads((OUT_DATA / "village.json").read_text())
    budgets(tris, panes, info)
    pane_counts(panes, buildings)
    pane_offsets(panes, buildings)
    buried(panes, buildings, world, tris)
    roof_raster(tris)
    snow_shape(buildings, tris)
    mesh_quality(tris, buildings)


if __name__ == "__main__":
    main()
