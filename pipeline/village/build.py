"""Builds the village: shell GLB, facade instances, glass panes, roof raster and the index JSON.

python pipeline/village/build.py [--only 509,431]
"""
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import shapely

from common import CELL, CLADDING, HALF, OUT_DATA, OUT_MODELS, ROOF_LO, ROOF_STEP, ROOT, WORK, World
from facade import Facade, Placements
from glb import write_glb
from kitspec import FLAT, TEXTURED
from massing import build_all
from mesh import MATERIALS, Mesh
from shell import Shell, house_number
from snow import RoofRaster, pillow
from style import apply
from topology import analyse

ORIGIN_Y = 1800.0
WORKERS = 8


def model(only, street, share):
    shapely.prepare(street)
    world = World()
    buildings = build_all(world, only)
    looks = apply(buildings)
    solids, topo = analyse(buildings)
    raster = RoofRaster()
    made = {}
    for b in buildings[share::WORKERS]:
        look = looks[b.id]
        mesh, placements = made[b.id] = Mesh(), Placements()
        shell = Shell(world, mesh, b, look, street)
        near = b.line_dist < 90
        spacing = (0.76 if b.line_dist < 48 else 1.15, 1.7) if near else (2.1, 3.5) if b.line_dist < 250 else (2.8, 4.6)
        outlines = [(terrace, shell.terrace(terrace, faces)) for terrace, faces in zip(b.terraces, topo[b.id])]
        facade = Facade(world, solids, placements, b, look, topo[b.id], shell)
        facade.compose()
        for terrace, closed in outlines:
            if closed:
                ring, brim = closed
                pillow(mesh, raster, b, terrace, ring, *brim, look, spacing, shell.rand, facade.stacks[id(terrace)], shell.colour(0.9, "shingle", 4), street,
                       facade.slide(terrace) if terrace is outlines[0][0] else None)
    return made, raster.y


def gather(only, buildings):
    course = json.loads(subprocess.check_output(["bun", "pipeline/village/street.ts"], cwd=ROOT))
    street = shapely.LineString(course["street"]).buffer(6.12).union(shapely.MultiLineString(course["lanes"]).buffer(1.65))
    with ProcessPoolExecutor(WORKERS) as pool:
        parts = list(pool.map(partial(model, only, street), range(WORKERS)))
    made = {k: v for part, _ in parts for k, v in part.items()}
    placements, raster = Placements(), RoofRaster()
    for b in buildings:
        _, own = made[b.id]
        placements.panes += own.panes
        for name, items in own.modules.items():
            placements.modules[name] += items
    for _, y in parts:
        np.maximum(raster.y, y, out=raster.y)
    return {k: mesh for k, (mesh, _) in made.items()}, placements, raster


def cells(buildings, meshes):
    groups = {}
    for b in buildings:
        x, z = b.centre
        key = (int((x + HALF) // CELL), int((z + HALF) // CELL))
        groups.setdefault(key, Mesh()).extend(meshes[b.id])
    nodes = []
    for (ix, iz), mesh in sorted(groups.items()):
        origin = np.array([ix * CELL - HALF, ORIGIN_Y, iz * CELL - HALF], float)
        prims = {}
        for material in MATERIALS:
            arrays = mesh.arrays(material)
            if arrays is None:
                continue
            arrays["pos"] = arrays["pos"] - origin.astype(np.float32)
            prims[material] = arrays
        nodes.append((f"cell_{ix}_{iz}", origin, prims))
    return nodes


def write_data(buildings, placements, raster, looks):
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    modules, rows = {}, []
    offset = 0
    for name, items in placements.modules.items():
        modules[name] = {"offset": offset, "count": len(items)}
        offset += len(items)
        rows += items
    np.array(rows, "<f4").tofile(OUT_DATA / "village_kit.bin")
    panes = np.array(sorted(placements.panes, key=lambda p: p[6]), "<f4")
    panes.tofile(OUT_DATA / "village_panes.bin")
    y = raster.y
    q = np.where(np.isfinite(y), np.round((y - ROOF_LO) / ROOF_STEP), 0).clip(0, 65535).astype("<u2")
    q.tofile(OUT_DATA / "village_roofs.bin")
    listing = []
    for b in buildings:
        top = b.top
        entry = {"id": b.id, "style": b.style, "floors": int(max(1, round((top - b.floor0) / 2.8))), "base": round(b.floor0, 2),
                 "top": round(top, 2), "rand": round(house_number(b.id, looks[b.id]), 4), "footprint": np.round(np.array(b.poly.exterior.coords)[:-1], 2).tolist()}
        if b.name:
            entry["name"] = b.name
        listing.append(entry)
    materials = {name: {"texture": texture} for name, (texture, _) in TEXTURED.items()}
    materials |= {name: {"color": colour, "roughness": roughness} for name, (colour, roughness) in FLAT.items()}
    (OUT_DATA / "village.json").write_text(json.dumps({"modules": modules, "buildings": listing, "panes": len(panes), "cladding": CLADDING,
                                                       "materials": materials}, separators=(",", ":")))
    return panes, offset


def main():
    only = None
    if "--only" in sys.argv:
        only = {int(i) for i in sys.argv[sys.argv.index("--only") + 1].split(",")}
    started = time.time()
    world = World()
    buildings = build_all(world, only)
    print(f"massing: {len(buildings)} buildings {time.time() - started:.0f}s", flush=True)
    looks = apply(buildings)
    meshes, placements, raster = gather(only, buildings)
    print(f"geometry done {time.time() - started:.0f}s", flush=True)
    nodes = cells(buildings, meshes)
    OUT_MODELS.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    size = write_glb(OUT_MODELS / "village_shell.glb", nodes)
    write_glb(WORK / "shell_raw.glb", nodes, compress=False)
    panes, instances = write_data(buildings, placements, raster, looks)
    by_material = {m: sum(len(n[2][m]["idx"]) // 3 for n in nodes if m in n[2]) for m in MATERIALS}
    print(f"shell {sum(by_material.values())} tris {by_material} {size / 1e6:.2f} MB")
    print(f"instances {instances} panes {len(panes)} {time.time() - started:.0f}s")
    print({k: len(v) for k, v in placements.modules.items() if v})
    styles = {}
    for b in buildings:
        styles[b.style] = styles.get(b.style, 0) + 1
    print(styles, {b.id: b.name for b in buildings if b.name})


if __name__ == "__main__":
    main()
