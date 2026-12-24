import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, 'pipeline/front/snow')
from solid import CELL, DEV, LOW, SIZE, voxels

torch.manual_seed(11)
rnd = np.random.default_rng(11)
low = torch.tensor(LOW, device=DEV, dtype=torch.float32)
size = torch.tensor(SIZE, device=DEV)
span = size * CELL
CLING = torch.tensor([.9, .02, .34, .85, .3, .8, .8, .55], device=DEV)
WIND = torch.tensor([.42, -.8, -.42], device=DEV)
BATCH = 24000
ROUNDS = int(sys.argv[1]) if len(sys.argv) > 1 else 12


def at(grid, p, outside=0):
    c = ((p - low) / CELL).long()
    ok = ((c >= 0) & (c < size)).all(-1)
    c = torch.where(ok[..., None], c, 0)
    return torch.where(ok, grid[c[..., 0], c[..., 1], c[..., 2]], torch.as_tensor(outside, dtype=grid.dtype, device=DEV))


def field(mm):
    n = torch.rand(1, 1, *[int(s * CELL / mm) + 4 for s in SIZE[::-1]], device=DEV)

    def sample(p):
        q = (p - low) / mm + 1.5
        d = torch.tensor(n.shape[-1:1:-1], device=DEV)
        g = (q / d * 2 - 1).reshape(1, 1, 1, -1, 3)
        return F.grid_sample(n, g, align_corners=False).reshape(p.shape[:-1])
    return sample


def pane(solid):
    deep = torch.arange(1, SIZE[2] + 1, device=DEV)
    front = ((solid > 0) * deep).amax(2)
    kind = solid.gather(2, (front - 1).clamp(min=0)[..., None])[..., 0]
    far = distance_transform_edt((kind == 1).cpu().numpy()) * CELL
    x, y = np.meshgrid(*[LOW[i] + (np.arange(SIZE[i]) + .5) * CELL for i in (0, 1)], indexing='ij')
    corner = np.exp(-((x + 66) / 17) ** 2 - ((y + 33) / 15) ** 2) + .55 * np.exp(-((x - 72) / 12) ** 2 - ((y + 26) / 12) ** 2)
    reach = 1.9 + 7.5 * corner
    keep = np.where((y > 20) & (far > 0), 0, np.exp(-(far / reach) ** 2))
    return torch.tensor(keep, dtype=torch.float32, device=DEV)


def unit(v):
    return v / v.norm(dim=-1, keepdim=True).clamp(min=1e-6)


def fall(solid):
    full = solid.clone()
    rim = pane(solid)[..., None]
    snow = torch.zeros(tuple(SIZE), dtype=torch.float32, device=DEV)
    broad, middle, small = field(26), field(9), field(3.2)
    ball = torch.stack(torch.meshgrid(*[torch.arange(-3, 4)] * 3, indexing='ij'), -1).reshape(-1, 3).to(DEV).float()
    ball = ball[(ball.norm(dim=1) < 3.6) & (ball.norm(dim=1) > 0)]
    rows = []
    for _ in range(ROUNDS):
        d = unit(WIND + torch.randn(BATCH, 3, device=DEV) * .2)
        goal = low + torch.rand(BATCH, 3, device=DEV) * span
        goal[:, 2] = -45 + torch.rand(BATCH, device=DEV) * 58
        t = ((low + span - 1 - goal) / d.abs().clamp(min=1e-3) * torch.where(d < 0, 1., 1e4))
        back = torch.minimum(t.amin(1), torch.where(d[:, 0] > 0, (goal[:, 0] - low[0] - 1) / d[:, 0].clamp(min=1e-3), 1e4)).clamp(0, 400)
        p = goal - d * back[:, None]
        slid = torch.zeros(BATCH, device=DEV)
        live = torch.arange(BATCH, device=DEV)
        for _ in range(1100):
            q = p[live] + d[live] * CELL
            hit = at(full, q)
            free = hit == 0
            p[live[free]] = q[free]
            who = live[~free]
            gone = torch.zeros(len(live), dtype=torch.bool, device=DEV)
            if len(who):
                here = p[who]
                near = at(full, here[:, None] + ball * CELL) > 0
                n = -(near[..., None] * ball / ball.norm(dim=1, keepdim=True)).sum(1)
                shut = near.float().mean(1)
                n = unit(n)
                kind = hit[~free].long()
                snowy = kind == 9
                hold = torch.where(snowy, .72, CLING[kind.clamp(max=7)])
                level = ((n[:, 1] + .05) / .75).clamp(0, 1)
                level = torch.where(snowy, ((n[:, 1] + .35) / .8).clamp(0, 1), level)
                groove = ((shut - .5) / .2).clamp(0, 1)
                level = torch.where(kind == 1, 0., level)
                chance = hold * level + groove * .8 * (kind != 1)
                stuck = torch.rand(len(who), device=DEV) < chance
                supply = broad(here) * .55 + middle(here) * .45 + (small(here) - .5) * .12
                wanted = torch.sigmoid((supply - .56) * 32) + .03
                wanted = torch.where(kind == 6, wanted * .9 + .22, wanted)
                wanted = torch.where(kind == 7, wanted * .3 + .06, wanted)
                wanted = wanted * at(rim.expand(-1, -1, SIZE[2]), here)
                kept = stuck & (torch.rand(len(who), device=DEV) < wanted)
                if kept.any():
                    w = who[kept]
                    k = len(w)
                    normal = unit(n[kept] * 1.1 + torch.randn(k, 3, device=DEV) * .75)
                    radius = (torch.randn(k, device=DEV) * .38 - .42).exp().clamp(.28, 1.7)
                    u = unit(torch.linalg.cross(normal, torch.randn(k, 3, device=DEV)))
                    v = torch.linalg.cross(normal, u)
                    a = torch.rand(k, 46, device=DEV) * 6.283
                    r = torch.rand(k, 46, device=DEV).sqrt() * radius[:, None] * .8
                    s = here[kept][:, None] + (a.cos() * r)[..., None] * u[:, None] + (a.sin() * r)[..., None] * v[:, None]
                    c = ((s.reshape(-1, 3) - low) / CELL).long()
                    c = c[((c >= 0) & (c < size)).all(1)]
                    c = c[solid[c[:, 0], c[:, 1], c[:, 2]] == 0]
                    snow.index_put_((c[:, 0], c[:, 1], c[:, 2]), torch.ones(len(c), device=DEV), accumulate=True)
                    full[c[:, 0], c[:, 1], c[:, 2]] = 9
                    rows.append(torch.cat([here[kept], normal, u, radius[:, None], n[kept], kind[kept][:, None].float()], 1))
                slide = unit(WIND * .35 - torch.tensor([0, .9, 0], device=DEV) + torch.randn(len(who), 3, device=DEV) * .3)
                slide = unit(slide - n * (slide * n).sum(1, keepdim=True))
                p[who] = here + (slide + n * .9) * CELL
                d[who] = unit(slide + torch.tensor([.1, -.7, -.1], device=DEV) - n * .25)
                slid[who] += 1
                gone[~free] = stuck | (slid[who] > 45)
            x = p[live] - low
            gone |= (x[:, 1] < 1) | (x[:, 0] > span[0] - 1) | (x[:, 0] < 0) | (x[:, 2] < 1) | (x[:, 2] > span[2])
            live = live[~gone]
            if not len(live):
                break
    return snow, torch.cat(rows)


solid = voxels()
print('solid', int((solid > 0).sum()))
snow, flakes = fall(solid)
print('flakes', len(flakes), 'cells', int((snow > 0).sum()))
np.savez('.cache/front/settled.npz', flakes=flakes.cpu().numpy(), snow=np.packbits((snow > 0).cpu().numpy()))
np.save('.cache/front/solid.npy', solid.cpu().numpy())
