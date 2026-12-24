"""Fly a 5 m wing, 4 m above its rider, through every opening. Tests the exported meshes and the collision list.

blender --background --python check.py -- <models_dir>
"""

import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

FLIGHTS = [
    ("tunnel", "through", (0, 0.25, 9), (0, 0.25, -73), (-1.7, 0, 1.7)),
    ("footbridge", "under", (0, 0.1, 9), (0, 0.1, -9), (-6.5, -3, 0, 3, 6.5)),
    ("chapel", "belfry", (-9, 11.75, -12.1), (9, 11.75, -12.1), (-0.8, 0, 0.8)),
    ("chapel", "belfry_high", (-9, 13.2, -12.1), (9, 13.2, -12.1), (-0.8, 0, 0.8)),
    ("cable_station", "into_bay", (0, 3.05, -15), (0, 3.05, -2.0), (0,)),
]


def envelope():
    wing = [(x, 4.5 - 0.9 * (x / 2.5) ** 2 + dy, z) for x in np.linspace(-2.5, 2.5, 41) for z in (-0.6, 0, 0.6) for dy in (-0.1, 0.1)]
    rider = [(0.35 * math.cos(a), y, 0.35 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 12) for y in np.linspace(0.1, 1.8, 8)]
    lines = [(x * t, 1.6 + (4.5 - 0.9 * (x / 2.5) ** 2 - 1.6) * t, 0) for x in (-2.3, -1.2, 1.2, 2.3) for t in np.linspace(0, 1, 9)]
    return np.array(wing + rider + lines)


def inside(item, p):
    if item["type"] == "tube":
        x, y, z = p
        cx, cy, _ = item["centre"]
        if not item["z1"] < z < item["z0"]:
            return np.zeros((), bool)
        outer = np.array(item["outer"])
        roof = np.interp(x, outer[:, 0], outer[:, 1], left=-1, right=-1)
        return (math.hypot(x - cx, y - cy) > item["r"]) and item["floor"] < y < roof
    if item["type"] == "cylinder":
        base = np.array(item["base"])
        d = p - base
        return 0 < d[1] < item["h"] and math.hypot(d[0], d[2]) < item["r"]
    cy_, sy = math.cos(item.get("yaw", 0)), math.sin(item.get("yaw", 0))
    cp, sp = math.cos(item.get("pitch", 0)), math.sin(item.get("pitch", 0))
    cr, sr = math.cos(item.get("roll", 0)), math.sin(item.get("roll", 0))
    r = (np.array([[cy_, 0, sy], [0, 1, 0], [-sy, 0, cy_]]) @ np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
         @ np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]))
    local = r.T @ (p - np.array(item["c"]))
    return bool(np.all(np.abs(local) < np.array(item["half"])))


def mesh_of(objects):
    verts, faces = [], []
    for obj in objects:
        base = len(verts)
        for v in obj.data.vertices:
            w = obj.matrix_world @ v.co
            verts.append((w.x, w.z, -w.y))
        faces += [[base + i for i in poly.vertices] for poly in obj.data.polygons]
    return BVHTree.FromPolygons(verts, faces)


def crosses(tree, a, b):
    d = Vector((b - a).tolist())
    return tree.ray_cast(Vector(a.tolist()), d.normalized(), d.length)[3] is not None


def fly(tree, solids, start, end, offset):
    start, end = np.array(start, float), np.array(end, float)
    forward = (end - start) / np.linalg.norm(end - start)
    side = np.cross(forward, (0, 1, 0))
    basis = np.stack([side, (0, 1, 0), forward], 1)
    points = envelope() @ basis.T
    stations = [start + (end - start) * t + side * offset for t in np.linspace(0, 1, int(np.linalg.norm(end - start) / 0.25) + 1)]
    mesh_hits, solid_hits = [], []
    for a, b in zip(stations[:-1], stations[1:]):
        if any(crosses(tree, a + p, b + p) for p in points):
            mesh_hits.append(b)
        if any(inside(s, b + p) for s in solids for p in points[::3]):
            solid_hits.append(b)
    return mesh_hits, solid_hits


def main():
    models = Path(sys.argv[sys.argv.index("--") + 1])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(models / "setpieces.glb"))
    data = json.loads((models.parent / "data" / "setpieces.json").read_text())["pieces"]
    bpy.context.view_layer.update()
    failed = False
    for piece, label, start, end, offsets in FLIGHTS:
        tree = mesh_of([bpy.data.objects[piece]])
        solids = [s for s in data[piece]["collision"] if s.get("node") != "bell"]
        for offset in offsets:
            mesh_hits, solid_hits = fly(tree, solids, start, end, offset)
            failed |= bool(mesh_hits or solid_hits)
            where = [np.round(h, 2).tolist() for h in (mesh_hits[:1] + solid_hits[:1])]
            print(f"CLEAR {piece} {label} offset {offset:+}: mesh {len(mesh_hits)} collision {len(solid_hits)} {where}")
    bell = bpy.data.objects["bell"]
    hits, _ = fly(mesh_of([bell]), [], (-9, 12.6, -12.1), (9, 12.6, -12.1), 0)
    print(f"BELL touched at {len(hits)} stations; pivot {tuple(round(v, 2) for v in bell.matrix_world.translation)} (Blender axes)")
    print("RESULT", "FAIL" if failed or not hits else "PASS")


main()
