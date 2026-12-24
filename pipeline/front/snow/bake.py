import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

sys.path.insert(0, 'pipeline/front/snow')
from solid import CELL, DEV, LOW, SIZE

rnd = np.random.default_rng(5)
torch.manual_seed(5)
low = torch.tensor(LOW, device=DEV, dtype=torch.float32)
size = torch.tensor(SIZE, device=DEV)
MESH = .6
EYES = torch.tensor([[0, 8, 312], [-64, 30, 300], [64, 30, 300], [0, -24, 312], [-57, -34, 66]], device=DEV, dtype=torch.float32)
SHEER = 1.7
RAYS = 96


def at(grid, p):
    c = ((p - low) / CELL).long()
    ok = ((c >= 0) & (c < size)).all(-1)
    c = torch.where(ok[..., None], c, 0)
    return grid[c[..., 0], c[..., 1], c[..., 2]] * ok


def smooth(p, grid):
    q = (p - low) / (size * CELL) * 2 - 1
    return F.grid_sample(grid[None, None], q.flip(-1).reshape(1, 1, 1, -1, 3), align_corners=False).reshape(p.shape[:-1])


def blur(g, sigma):
    k = int(sigma * 3 + .5)
    w = torch.exp(-torch.arange(-k, k + 1, device=DEV).float() ** 2 / (2 * sigma ** 2))
    w = w / w.sum()
    g = g[None, None]
    for axis in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[2 + axis] = -1
        pad = [0, 0, 0]
        pad[axis] = k
        g = F.conv3d(g, w.reshape(shape), padding=pad)
    return g[0, 0]


def nets(value, step):
    s = value > 0
    n = np.array(s.shape)
    corners = np.stack(np.meshgrid(*[[0, 1]] * 3, indexing='ij'), -1).reshape(-1, 3)
    count = sum(s[c[0]:n[0] - 1 + c[0], c[1]:n[1] - 1 + c[1], c[2]:n[2] - 1 + c[2]].astype(np.int8) for c in corners)
    cells = np.argwhere((count > 0) & (count < 8))
    ids = np.full(n - 1, -1, np.int32)
    ids[tuple(cells.T)] = np.arange(len(cells))
    total, weight = np.zeros((len(cells), 3)), np.zeros(len(cells))
    for a in range(8):
        for b in range(a + 1, 8):
            if abs(corners[a] - corners[b]).sum() == 1:
                va, vb = value[tuple((cells + corners[a]).T)], value[tuple((cells + corners[b]).T)]
                cross = (va > 0) != (vb > 0)
                t = np.where(cross, va / np.where(cross, va - vb, 1), 0)
                total += cross[:, None] * (corners[a] + t[:, None] * (corners[b] - corners[a]))
                weight += cross
    points = LOW + (cells + total / weight[:, None] + .5) * step
    faces = []
    for axis in range(3):
        u, v = np.eye(3, dtype=int)[(axis + 1) % 3], np.eye(3, dtype=int)[(axis + 2) % 3]
        e = np.eye(3, dtype=int)[axis]
        a = s[1:-1, 1:-1, 1:-1]
        b = s[1 + e[0]:n[0] - 1 + e[0], 1 + e[1]:n[1] - 1 + e[1], 1 + e[2]:n[2] - 1 + e[2]]
        edge = np.argwhere(a != b) + 1
        edge = edge[(edge + e < n - 1).all(1)]
        inside = s[tuple(edge.T)]
        q = np.stack([ids[tuple((edge - o).T)] for o in (u + v, v, 0 * u, u)], 1)
        q[~inside] = q[~inside][:, ::-1]
        q = q[(q >= 0).all(1)]
        faces += [q[:, [0, 1, 2]], q[:, [0, 2, 3]]]
    return points, np.concatenate(faces)


def sphere(n):
    i = np.arange(n) + .5
    y = 1 - 2 * i / n
    a = i * 2.399963
    r = np.sqrt(1 - y * y)
    return torch.tensor(np.stack([r * np.cos(a), y, r * np.sin(a)], 1), device=DEV, dtype=torch.float32)


def basis(d):
    x, y, z = d.unbind(-1)
    return torch.stack([torch.full_like(x, .282095), .488603 * y, .488603 * z, .488603 * x, 1.092548 * x * y, 1.092548 * y * z, .315392 * (3 * z * z - 1), 1.092548 * x * z, .546274 * (x * x - y * y)], -1)


def passed(p, d, first=.5):
    thick = torch.zeros(p.shape[:-1], device=DEV)
    clear = torch.ones(p.shape[:-1], device=DEV)
    t, step = first, .3
    while t < 60:
        q = p + d * t
        thick += at(snow, q) * step
        clear *= at(solid, q) == 0
        t += step
        step *= 1.045
    return thick, clear


def openness(p, n):
    d = sphere(RAYS)
    out = []
    for i in range(0, len(p), 20000):
        q = (p[i:i + 20000] + n[i:i + 20000] * .35)[:, None].expand(-1, RAYS, -1)
        thick, clear = passed(q, d[None].expand(len(q), -1, -1))
        through = clear * (.82 * torch.exp(-thick / SHEER) + .18 * torch.exp(-thick / (SHEER * 4)))
        out.append(torch.einsum('ij,jk->ik', through, basis(d)) * 12.566 / RAYS)
    return torch.cat(out)


def seen(p, deepest):
    ok = torch.zeros(len(p), dtype=torch.bool, device=DEV)
    for eye in EYES:
        d = eye - p
        thick, clear = passed(p, d / d.norm(dim=1, keepdim=True), 1.)
        ok |= (thick < deepest) & (clear > 0)
    return ok


def noise(p, mm):
    n = torch.rand(tuple(int(s * CELL / mm) + 3 for s in SIZE), device=DEV)
    q = (p - low) / (size * CELL) * 2 - 1
    return F.grid_sample(n[None, None], q.flip(-1).reshape(1, 1, 1, -1, 3), align_corners=False).reshape(len(p))


solid = torch.tensor(np.load('.cache/front/solid.npy'), device=DEV)
z = np.load('.cache/front/settled.npz')
raw = torch.tensor(np.unpackbits(z['snow'])[:np.prod(SIZE)].reshape(SIZE), device=DEV).float()
solid_f = (solid > 0).float()
filled = blur(raw, 1.5)
backed = filled + blur(solid_f, 1.5) * (filled > .08) * .75
snow = (blur(raw, .8) > .22).float()
thickness = blur(raw, 5.)

shape = tuple((SIZE * CELL / MESH).astype(int))
g = torch.stack(torch.meshgrid(*[torch.arange(s, device=DEV) for s in shape], indexing='ij'), -1)
value = torch.cat([smooth(low + (g[i:i + 40] + .5) * MESH, backed) for i in range(0, shape[0], 40)]) - .56
points, faces = nets(value.cpu().numpy(), MESH)
del g, value
points = torch.tensor(points, device=DEV, dtype=torch.float32)


def slope(p, grid, h=.6):
    e = torch.eye(3, device=DEV) * h
    v = -torch.stack([smooth(p + e[i], grid) - smooth(p - e[i], grid) for i in range(3)], 1)
    return v / v.norm(dim=1, keepdim=True).clamp(min=1e-6)


keep = seen(points + slope(points, backed) * .4, 1.2).cpu().numpy()

faces = faces[keep[faces].any(1)]
used = np.unique(faces)
move = np.full(len(points), -1)
move[used] = np.arange(len(used))
points, faces = points[torch.tensor(used, device=DEV)], move[faces]

wall = torch.nonzero(solid)
wall = (wall[::2].float() + .5) * CELL + low
tree = cKDTree(wall.cpu().numpy())


def footing(p):
    d, i = tree.query(p.cpu().numpy(), workers=-1)
    return wall[torch.tensor(i, device=DEV)], torch.tensor(d, device=DEV, dtype=torch.float32)


def lasting(p):
    foot, _ = footing(p)
    return smooth(foot, thickness) * 1.6 + noise(foot, 9) * .5 + noise(foot, 3) * .16


flakes = torch.tensor(z['flakes'], device=DEV)
flakes = flakes[(flakes[:, 9] > .5) | (torch.rand(len(flakes), device=DEV) < .65)]
flakes = flakes[seen(flakes[:, :3] + flakes[:, 10:13] * .3, .42)]
hull = slope(points, backed)
gap, _ = cKDTree(flakes[:, :3].cpu().numpy()).query(points.cpu().numpy(), workers=-1)
bare = torch.tensor(gap, device=DEV) > .55
bare &= torch.rand(len(bare), device=DEV) < .4
fill = points[bare]
tilt = hull[bare] + torch.randn(len(fill), 3, device=DEV) * .8
tilt = tilt / tilt.norm(dim=1, keepdim=True)
flat = torch.linalg.cross(tilt, torch.randn(len(fill), 3, device=DEV))
flat = flat / flat.norm(dim=1, keepdim=True)
wide = (torch.randn(len(fill), 1, device=DEV) * .35 - .3).exp().clamp(.35, 1.4)
flakes = torch.cat([flakes, torch.cat([fill, tilt, flat, wide, hull[bare], torch.full_like(wide, 9)], 1)])
spot, normal, side, radius, ground = flakes[:, :3], flakes[:, 3:6], flakes[:, 6:9], flakes[:, 9], flakes[:, 13]
lone = (smooth(spot, filled) < .16) & (smooth(spot, thickness) < .035)
lone[-len(fill):] = False
print('body', len(points), len(faces), 'flakes', len(flakes), 'lone', int(lone.sum()))

ranks = torch.cat([lasting(points), lasting(spot)])
order = torch.argsort(torch.argsort(ranks)).float() / len(ranks)
order = list(order.split([len(points), len(spot)]))
order[1] = torch.where(lone, torch.rand(len(spot), device=DEV), order[1])


def rows(p, n, rank, extra, sunk=None):
    foot, high = footing(p)
    foot = foot if sunk is None else p - n * (high.clamp(max=3.5) + .5)[:, None]
    light = openness(p, n)
    print('open', light[:, 0].mean().item() / 3.545)
    return torch.cat([p * .001, (foot - p) * .001, rank[:, None], high[:, None], light / 3.545, *extra], 1)


body = rows(points, hull, order[0] - .15, [hull], True)
across = torch.linalg.cross(normal, side)
turn = torch.stack([side, across, normal], 2)
pick = torch.rand(len(spot), device=DEV)
big = radius > .8
kind = torch.where(big, (pick * 9).floor(), 3 + (pick * 11.5).floor())
small = torch.tensor([3, 6, 11, 12, 3, 6, 13], device=DEV, dtype=torch.float32)[(pick * 6.99).long()]
kind = torch.where(radius < .55, small, kind)
lift = flakes[:, 10:13] * (radius * .25)[:, None]
sizes = radius * (1.15 + .5 * torch.rand(len(spot), device=DEV)) * torch.where(pick * 9 % 1 < .08, 1.6, 1.)
sizes = torch.where(kind > 12, sizes.clamp(max=.75), sizes.clamp(max=2.))
outer = slope(spot, filled, .9)
skin = rows(spot + lift, outer, order[1], [turn[:, :, 0], turn[:, :, 2], (sizes * .001)[:, None], kind[:, None], outer])
bead = torch.isin(ground, torch.tensor([2., 3., 4.], device=DEV)) & (order[1] < .6)
drops = skin[bead].clone()
drops[:, :3] += drops[:, 3:6]
up = outer[bead]
flat = torch.linalg.cross(up, side[bead])
drops[:, 17:20], drops[:, 20:23] = flat / flat.norm(dim=1, keepdim=True), up
drops[:, 23] = (torch.randn(len(drops), device=DEV) * .45 - 1.1).exp().clamp(.1, .75) * .001
drops[:, 24] = 16
print('beads', len(drops))
skin = torch.cat([skin, drops])
for name, t in (('drift', body), ('flakes', skin)):
    t.cpu().numpy().astype('<f4').tofile(f'.cache/front/{name}.bin')
    print(name, tuple(t.shape))
faces = faces[np.lexsort(faces.T[::-1])]
np.diff(faces.reshape(-1), prepend=0).astype('<i4').tofile('.cache/front/drift.index.bin')
