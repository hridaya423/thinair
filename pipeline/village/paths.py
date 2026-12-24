"""Trodden paths between the doors of the village, painted into a 2 m mask that shares the grid of data/mask.webp.

python pipeline/village/paths.py   (after build.py)
"""
import json

import numpy as np
import shapely
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import dijkstra, minimum_spanning_tree
from scipy.spatial import Delaunay
from scipy.spatial import cKDTree

from common import HALF, OUT_DATA, VILLAGE_BOX, World, in_village_box
from snow import value_noise

RES = 2.0
REACH = 110.0


def grid(world, info):
    x0, x1, z0, z1 = VILLAGE_BOX
    X, Z = np.meshgrid(np.arange(x0 + RES / 2, x1, RES), np.arange(z0 + RES / 2, z1, RES))
    y = world.ground(X, Z)
    solid = shapely.union_all([shapely.Polygon(b["footprint"]).buffer(0) for b in info["buildings"]]).buffer(1.2)
    shapely.prepare(solid)
    return X, Z, y, shapely.contains_xy(solid, X, Z)


def network(y, blocked, whim):
    rows, cols = y.shape
    node = np.arange(rows * cols).reshape(rows, cols)
    parts = []
    for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = node[: rows - di, max(0, -dj) : cols - max(0, dj)].ravel()
        b = a + di * cols + dj
        run = RES * np.hypot(di, dj)
        grade = np.abs(y.ravel()[a] - y.ravel()[b]) / run
        cost = run * (1 + 14 * grade**2 + 2.2 * whim.ravel()[a]) * np.where(blocked.ravel()[a] | blocked.ravel()[b], 40, 1)
        parts.append((a, b, cost))
    a, b, cost = (np.concatenate(p) for p in zip(*parts))
    return coo_matrix((cost, (a, b)), (node.size, node.size)).tocsr()


def main():
    world = World()
    info = json.loads((OUT_DATA / "village.json").read_text())
    rows = np.fromfile(OUT_DATA / "village_kit.bin", "<f4").reshape(-1, 8)
    spans = [info["modules"][name] for name in ("entrance", "shopfront", "garage", "bakery")]
    doors = np.concatenate([rows[m["offset"] : m["offset"] + m["count"]] for m in spans])
    at = doors[:, [0, 2]] + 3.4 * np.c_[np.sin(doors[:, 3]), np.cos(doors[:, 3])]
    at = at[[in_village_box(*p) for p in at]]
    X, Z, y, blocked = grid(world, info)
    graph = network(y, blocked, (value_noise(X, Z, 13, 31) + 1) / 2 + (value_noise(X, Z, 31, 32) + 1) / 2)
    cell = lambda p: (np.clip(((p[:, 1] - VILLAGE_BOX[2]) / RES).astype(int), 0, X.shape[0] - 1) * X.shape[1]
                      + np.clip(((p[:, 0] - VILLAGE_BOX[0]) / RES).astype(int), 0, X.shape[1] - 1))
    nodes, keep = np.unique(cell(at), return_index=True)
    at = at[keep]
    tri = Delaunay(at).simplices
    pairs = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1), axis=0)
    length = np.empty(len(pairs))
    routes = {}
    for start in range(0, len(nodes), 32):
        cost, before = dijkstra(graph, directed=False, indices=nodes[start:start + 32], return_predecessors=True, limit=REACH * 4)
        for e in np.flatnonzero((pairs[:, 0] >= start) & (pairs[:, 0] < start + 32)):
            i, j = pairs[e]
            k = nodes[j]
            length[e] = cost[i - start, k]
            trail = []
            while k >= 0 and k != nodes[i]:
                trail.append(k)
                k = before[i - start, k]
            routes[i, j] = trail
    near = length < REACH * 4
    tree = minimum_spanning_tree(csr_matrix((length[near] + 1, tuple(pairs[near].T)), (len(at), len(at)))).tocoo()
    links = {(min(i, j), max(i, j)) for i, j in zip(tree.row, tree.col)}
    links |= {tuple(p) for p, d in zip(pairs, length) if d < 125}
    worn = np.zeros(X.size, np.float32)
    for i, j in links:
        worn[routes[i, j]] += 1
    worn = np.clip(worn.reshape(X.shape), 0, 3) ** 0.4
    traffic = gaussian_filter(worn, 2.4) * 1.8
    worn = np.clip(gaussian_filter(worn, 0.95) * 2.4 + traffic, 0, 1) * ~blocked
    size = int(2 * HALF / RES)
    route = np.clip((gaussian_filter(worn, 1.1) - 0.15) * 2.8, 0, 1)
    away = cKDTree(world.line[:, :2]).query(np.c_[X.ravel(), Z.ravel()])[0].reshape(X.shape)
    outside = np.clip((away - 13) / 7, 0, 1)
    berm = np.exp(-((route - 0.31) / 0.14) ** 2)
    dz, dx = np.gradient(gaussian_filter(route, 0.75))
    bank = berm * np.clip(0.55 + 2 * dx - dz, 0, 1)
    shade = gaussian_filter(blocked.astype(float), 1.5)
    lane = np.clip((route - 0.42) * 2, 0, 1) * (0.7 + traffic * 0.25)
    mask = np.stack([worn, lane * outside, (bank + shade) * outside], -1)
    out = np.zeros((size, size, 3), np.uint8)
    i, j = int((VILLAGE_BOX[2] + HALF) / RES), int((VILLAGE_BOX[0] + HALF) / RES)
    out[i : i + X.shape[0], j : j + X.shape[1]] = np.round(np.clip(mask, 0, 1) * 255)
    Image.fromarray(out).save(OUT_DATA / "village_paths.webp", lossless=True, method=6)
    print(f"doors {len(at)} links {len(links)} painted {(worn > 0.3).sum() * RES**2 / 1e4:.1f} ha {(OUT_DATA / 'village_paths.webp').stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
