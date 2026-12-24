"""Bakes sky radiance for every sun elevation: single scattering plus isotropic multiple scattering, ozone, aerosol."""
import json, math
from pathlib import Path
import numpy as np, torch

OUT = Path(__file__).resolve().parents[2] / "public/data"
D = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_grad_enabled(False)
RG, RT = 6360.0, 6460.0
RAY = torch.tensor([5.802e-3, 13.558e-3, 33.1e-3], device=D)
MIE_S, MIE_A, G = 3.6e-3, 0.4e-3, 0.78
OZO = torch.tensor([0.650e-3, 1.881e-3, 0.085e-3], device=D)
ALBEDO = 0.62
NAZ, NEL, NSUN = 64, 96, 105
SUN_LO, SUN_HI = -16.0, 36.0
EYE = 2.0


def density(h):
    h = h.clamp(min=0)
    return torch.exp(-h / 8.0), torch.exp(-h / 1.25), (1 - (h - 25).abs() / 15).clamp(min=0)


def extinction(h):
    r, m, o = density(h)
    return r[..., None] * RAY + m[..., None] * (MIE_S + MIE_A) + o[..., None] * OZO


def exit_top(r, mu):
    return -r * mu + torch.sqrt((r * r * (mu * mu - 1) + RT * RT).clamp(min=0))


def hits_ground(r, mu):
    return (mu < 0) & (r * r * (mu * mu - 1) + RG * RG >= 0)


def ground_distance(r, mu):
    return -r * mu - torch.sqrt((r * r * (mu * mu - 1) + RG * RG).clamp(min=0))


def transmittance(r, mu, steps=80):
    d = exit_top(r, mu)
    tau = 0
    for i in range(steps):
        t = d * (i + 0.5) / steps
        h = torch.sqrt((r * r + t * t + 2 * r * mu * t).clamp(min=0)) - RG
        tau = tau + extinction(h) * (d / steps)[..., None]
    T = torch.exp(-tau)
    horizon = -torch.sqrt((1 - (RG / r) ** 2).clamp(min=0))
    lit = ((mu - horizon) / 0.0093 + 0.5).clamp(0, 1)
    return T * lit[..., None]


TR, TM = 64, 512
tr_r = RG + 0.001 + torch.linspace(0, 1, TR, device=D) ** 2 * (RT - RG - 0.01)
tr_mu = torch.linspace(-0.35, 1, TM, device=D)
T_LUT = transmittance(tr_r[:, None].expand(TR, TM), tr_mu[None].expand(TR, TM))


def sun_t(r, mu):
    u = (((r - RG).clamp(min=0) / (RT - RG)).sqrt() * (TR - 1)).clamp(0, TR - 1.001)
    v = ((mu + 0.35) / 1.35 * (TM - 1)).clamp(0, TM - 1.001)
    i, j = u.long(), v.long()
    a, b = (u - i)[..., None], (v - j)[..., None]
    return (T_LUT[i, j] * (1 - a) + T_LUT[i + 1, j] * a) * (1 - b) + (T_LUT[i, j + 1] * (1 - a) + T_LUT[i + 1, j + 1] * a) * b


MR, MS = 32, 64
ms_r = RG + 0.01 + torch.linspace(0, 1, MR, device=D) ** 2 * 60
ms_mu = torch.linspace(-0.35, 1, MS, device=D)


def multi_scatter():
    n = 256
    k = torch.arange(n, device=D) + 0.5
    z = 1 - 2 * k / n
    a = math.pi * (1 + 5**0.5) * k
    s = torch.sqrt(1 - z * z)
    dirs = torch.stack([s * torch.cos(a), z, s * torch.sin(a)], -1)
    r0 = ms_r[:, None, None]
    mus = ms_mu[None, :, None]
    sun = torch.stack([torch.sqrt((1 - mus**2).clamp(min=0)), mus, torch.zeros_like(mus)], -1)
    mu = dirs[None, None, :, 1].expand(MR, MS, n)
    r = r0.expand(MR, MS, n)
    ground = hits_ground(r, mu)
    d = torch.where(ground, ground_distance(r, mu), exit_top(r, mu))
    L2, F, T = 0, 0, torch.ones(MR, MS, n, 3, device=D)
    steps = 40
    for i in range(steps):
        t = d * (i + 0.5) / steps
        dt = (d / steps)[..., None]
        rr = torch.sqrt(r * r + t * t + 2 * r * mu * t)
        px = dirs[None, None, :, :] * t[..., None] + torch.stack([torch.zeros_like(r), r, torch.zeros_like(r)], -1)
        cs = (px * sun).sum(-1) / rr
        h = rr - RG
        dr, dm, _ = density(h)
        sc = dr[..., None] * RAY + dm[..., None] * MIE_S
        ext = extinction(h)
        seg = (1 - torch.exp(-ext * dt)) / ext
        L2 = L2 + T * sc * sun_t(rr, cs) * seg / (4 * math.pi)
        F = F + T * sc * seg
        T = T * torch.exp(-ext * dt)
    nrm_cs = (dirs[None, None] * d[..., None] + torch.stack([torch.zeros_like(r), r, torch.zeros_like(r)], -1))
    cs = (nrm_cs * sun).sum(-1) / RG
    bounce = T * sun_t(torch.full_like(cs, RG + 0.01), cs) * cs.clamp(min=0)[..., None] * ALBEDO / math.pi
    L2 = L2 + torch.where(ground[..., None], bounce, 0)
    L2, F = L2.mean(2), F.mean(2)
    return L2 / (1 - F)


PSI = multi_scatter()


def psi(r, mu):
    u = (((r - RG - 0.01).clamp(min=0) / 60).sqrt() * (MR - 1)).clamp(0, MR - 1.001)
    v = ((mu + 0.35) / 1.35 * (MS - 1)).clamp(0, MS - 1.001)
    i, j = u.long(), v.long()
    a, b = (u - i)[..., None], (v - j)[..., None]
    return (PSI[i, j] * (1 - a) + PSI[i + 1, j] * a) * (1 - b) + (PSI[i, j + 1] * (1 - a) + PSI[i + 1, j + 1] * a) * b


def sky(view, sun, steps=72):
    r0 = torch.full(view.shape[:-1], RG + EYE, device=D)
    mu = view[..., 1]
    ground = hits_ground(r0, mu)
    d = torch.where(ground, ground_distance(r0, mu), exit_top(r0, mu))
    nu = (view * sun).sum(-1)
    pr = 3 / (16 * math.pi) * (1 + nu * nu)
    pm = 3 / (8 * math.pi) * (1 - G * G) * (1 + nu * nu) / ((2 + G * G) * (1 + G * G - 2 * G * nu) ** 1.5)
    L, T, prev = 0, torch.ones(*view.shape[:-1], 3, device=D), torch.zeros_like(mu)
    for i in range(steps):
        t1 = d * ((i + 1) / steps) ** 2
        t = (prev + t1) / 2
        dt = (t1 - prev)[..., None]
        prev = t1
        rr = torch.sqrt(r0 * r0 + t * t + 2 * r0 * mu * t)
        cs = (r0 * sun[..., 1] + t * nu) / rr
        h = rr - RG
        dr, dm, _ = density(h)
        sr, sm = dr[..., None] * RAY, dm[..., None] * MIE_S
        ext = extinction(h)
        seg = (1 - torch.exp(-ext * dt)) / ext
        L = L + T * seg * (sun_t(rr, cs) * (sr * pr[..., None] + sm * pm[..., None]) + psi(rr, cs) * (sr + sm))
        T = T * torch.exp(-ext * dt)
    return L


az = torch.linspace(0, math.pi, NAZ, device=D)
v = torch.linspace(-1, 1, NEL, device=D)
el = torch.sign(v) * v.abs() ** 2 * math.pi / 2
el = torch.where(el < 0, el * 0.35, el)
A, E = torch.meshgrid(az, el, indexing="xy")
view = torch.stack([torch.cos(E) * torch.cos(A), torch.sin(E), torch.cos(E) * torch.sin(A)], -1)
suns = np.linspace(SUN_LO, SUN_HI, NSUN)
table = np.zeros((NSUN, NEL, NAZ, 4), "f2")
rows = []
n = 512
k = torch.arange(n, device=D) + 0.5
hz = k / n
ha = math.pi * (1 + 5**0.5) * k
hemi = torch.stack([torch.sqrt(1 - hz * hz) * torch.cos(ha), hz, torch.sqrt(1 - hz * hz) * torch.sin(ha)], -1)
for i, deg in enumerate(suns):
    e = math.radians(deg)
    sun = torch.tensor([math.cos(e), math.sin(e), 0.0], device=D)
    L = sky(view, sun.expand_as(view))
    table[i, ..., :3] = (L * 16).clamp(0, 6e4).cpu().numpy()
    table[i, ..., 3] = 1
    H = sky(hemi, sun.expand_as(hemi))
    up = (H * hz[:, None]).mean(0) * 2 * math.pi
    side = lambda x: (H * (hemi[:, 0:1] * x).clamp(min=0)).mean(0) * 2 * math.pi
    direct = sun_t(torch.tensor([RG + EYE], device=D), torch.tensor([math.sin(e)], device=D))[0]
    rows.append({"el": round(float(deg), 3), "sun": direct.cpu().tolist(), "up": up.cpu().tolist(), "toSun": side(1).cpu().tolist(), "fromSun": side(-1).cpu().tolist()})
(OUT / "sky.bin").write_bytes(table.astype("<f2").tobytes())
(OUT / "skylight.json").write_text(json.dumps({"az": NAZ, "el": NEL, "sun": NSUN, "lo": SUN_LO, "hi": SUN_HI, "scale": 16, "rows": rows}))
print("sky MB", table.nbytes / 1e6)
for r in rows[::9]:
    print(r["el"], np.round(r["sun"], 3), np.round(r["up"], 4))
