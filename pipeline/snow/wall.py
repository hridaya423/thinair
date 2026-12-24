import math

import numpy as np
import torch

from piste import CELL, DEV, N, SPAN, X, Y, Field, axis, balance, save, write

TALL = 0.32


def beds():
    r = np.random.default_rng(5)
    edges, y = [], -1.0
    while y < SPAN + 1:
        y += float(np.clip(r.lognormal(-1.5, 0.75), 0.05, 0.9))
        edges.append(y)
    hard = r.beta(1.1, 1.6, len(edges) + 1)
    crust = r.uniform(0, 1, len(edges)) ** 4
    dust = r.beta(0.5, 1.5, len(edges))
    return [torch.tensor(np.asarray(v), dtype=torch.float32, device=DEV) for v in (edges, hard, crust, dust)]


def layers(f, torn=0.0):
    edges, hard, crust, dust = beds()
    dip = f.noise(2.5, 9) * 0.1 + f.noise(0.4, 2) * 0.018
    at = Y + dip + torn * (f.noise(0.09, 0.5, stretch=1.6) * 0.8 + f.noise(0.03, 0.14) * 0.3) * (0.25 + 0.6 * f.noise(0.8, 4)).clamp(0, 1.5)
    i = torch.searchsorted(edges, at.contiguous())
    near = torch.minimum(i, torch.tensor(len(edges) - 1, device=DEV))
    under = (near - 1).clamp(min=0)
    below = (at - edges[under]).abs()
    above = (edges[near] - at).abs()
    softness = 1 - hard[i.clamp(max=len(hard) - 1)]
    lens = torch.exp(-((below / 0.016) ** 2)) * crust[under] + torch.exp(-((above / 0.01) ** 2)) * crust[near]
    deep = (hard[under] - hard[i.clamp(max=len(hard) - 1)]).clamp(min=0) * torch.exp(-below / 0.11)
    streak = (f.noise(0.02, 0.9, stretch=0.12) * 0.7 + f.noise(0.6, 3) * 0.8 - 0.35).clamp(0, 1)
    grain = (1 + 0.45 * f.noise(0.008, 0.06)).clamp(min=0)
    line = torch.exp(-((above / (0.007 + 0.012 * dust[near])) ** 2)) * (dust[near] > 0.3) * streak * grain
    kept = f.g.get_state()
    smear = torch.exp(-above / (0.05 + 0.16 * dust[near])) * dust[near] * (f.noise(0.05, 1.4, stretch=0.3) * 0.5 + f.noise(0.9, 4) * 0.6 + 0.3).clamp(0, 1)
    age = hard[i.clamp(max=len(hard) - 1)] * (f.noise(1.2, 6) * 0.5 + 0.6).clamp(0, 1)
    wash = (f.noise(0.06, 0.5, stretch=6) * 0.6 * (f.noise(0.7, 3) - 0.2).clamp(0, 1)).clamp(0, 1)
    f.dirt = (line + smear * 0.6 + age * 0.22 + wash * 0.3).clamp(0, 1)
    f.lip = (torch.exp(-(((below - 0.012) / 0.009) ** 2)) * (dust[under] > 0.3) * (f.noise(0.03, 0.4, stretch=0.4) * 0.8 + f.noise(0.5, 2) * 0.6 - 0.6).clamp(0, 1)).clamp(0, 1)
    f.g.set_state(kept)
    return softness, lens, deep


def blower(f, base, tall, side, share):
    r = f.r
    count = int(r.integers(52, 96))
    pitch = SPAN / count
    radius = tall * r.uniform(0.62, 0.95)
    v = Y - base - f.noise(1.5, 6) * 0.07
    arc = side * torch.sqrt((radius**2 - (v - tall * r.uniform(0.35, 0.65)).clamp(-radius * 0.97, radius * 0.97) ** 2).clamp(min=1e-4))
    phase = (X + arc + f.noise(2.4, 6) * 0.2 + f.noise(0.5, 1.5) * 0.008) / pitch
    k, u = torch.floor(phase), phase % 1
    bite = torch.frac(torch.sin(k * 12.9898) * 437.585).abs() ** 1.6
    ridge = (1 - (2 * u - 1).abs() ** 2.2) * (0.12 + 0.95 * bite)
    inside = (v / 0.03).clamp(0, 1) * ((tall - v) / 0.03).clamp(0, 1)
    held = ((f.noise(0.25, 3) * 0.7 + share - 0.45) * 1.5).clamp(0, 1)
    f.h -= inside * held * (0.004 + r.uniform(0.014, 0.028) * ridge)
    f.h -= inside * held * r.uniform(0, 0.024)
    return inside * held


def cut(seed):
    f = Field(seed)
    softness, lens, deep = layers(f, 0.014)
    f.h = f.noise(1.2, 6) * 0.02 + f.noise(0.3, 1.2) * 0.005
    y, side, marked = -0.4, 1, torch.zeros_like(f.h)
    while y < SPAN:
        tall = float(f.r.uniform(0.95, 1.6))
        marked = torch.maximum(marked, blower(f, y, tall, side, float(f.r.uniform(0.1, 0.75))))
        y += tall + float(f.r.uniform(-0.05, 0.12))
        side = -side if f.r.uniform() < 0.4 else side
    plain = 1 - marked
    f.h += f.noise(0.018, 0.16, stretch=0.05) * 0.0035 * plain
    weather = (f.noise(0.5, 3) * 0.4 + 0.5).clamp(0.05, 1.3)
    f.h -= (softness * 0.034 + deep * 0.06) * weather
    f.h += lens * 0.016 * weather
    gone = (f.noise(0.5, 3) * 0.6 - 0.85).clamp(0, 1)
    f.h -= f.lumps(0.42, 0.75, 0.42, warp=0.9, shape=0.32) * gone
    f.dirt, f.lip = f.dirt * (1 - gone), f.lip * (1 - gone)
    f.scatter((gone * 0.6 + softness * 0.16 * weather).clamp(0, 1), [(0.03, 0.5), (0.06, 0.3)], 0.45)
    f.h += f.noise(0.012, 0.07) * 0.0012 * (0.4 + softness)
    f.slump(64, 8)
    f.night(0.0045, 0.0007)
    f.crust(0.34)
    f.h += f.noise(0.009, 0.035) * 0.0011
    return f


def old(seed):
    f = Field(seed)
    softness, lens, deep = layers(f, 0.018)
    f.h = f.noise(1.1, 6) * 0.025 + f.noise(0.3, 1.1) * 0.007
    weather = (f.noise(0.8, 4) * 0.4 + 0.85).clamp(0.2, 1.5)
    f.h -= (softness * 0.045 + deep * 0.1) * weather
    f.h += lens * 0.02 * weather
    cups = f.lumps(0.34, 0.8, 0.26, warp=0.8, shape=0.9)
    f.h -= cups * (f.noise(0.7, 3.5) * 0.7 - 0.35).clamp(0, 1)
    f.h += f.noise(0.03, 0.2, stretch=5) * 0.0035 * (f.noise(0.5, 2.5) * 0.6 + 0.7).clamp(0, 1.3)
    stuck = (f.noise(0.3, 1.6) * 0.7 - 0.8).clamp(0, 1)
    f.scatter(stuck, [(0.05, 0.4), (0.1, 0.25)], 0.5)
    f.slump(66, 8)
    f.night(0.007, 0.001)
    f.crust(0.5)
    f.h += f.noise(0.009, 0.035) * 0.0014
    return f


def endless(make, seed):
    first, second = make(seed), make(seed + 100)
    w = ((axis / SPAN - 0.5).abs() * SPAN).mul(-1).add(SPAN / 2 - 0.5).div(1.6).clamp(0, 1)
    w = w * w * (3 - 2 * w)
    h, dirt = (torch.lerp(torch.roll(two, N // 2, 1), one, w[None]) for one, two in ((first.h, second.h), (first.dirt - first.lip * 0.8, second.dirt - second.lip * 0.8)))
    f = Field(0)
    wide = torch.cat([h[:, -900:], h, h[:, :900]], 1)
    h = balance(h - f.blur(wide, 1.2)[:, 900:-900])
    gx = (torch.roll(h, -1, 1) - torch.roll(h, 1, 1)) / (2 * CELL)
    gy = torch.gradient(h, spacing=CELL)[0]
    return h, gx, gy, dirt


KINDS = {"cut": cut, "old": old}

if __name__ == "__main__":
    tones = []
    for i, name in enumerate(KINDS):
        h, gx, gy, dirt = endless(KINDS[name], 71 + 13 * i)
        tones.append(dirt * 0.5 + 0.5)
        save(f"wall_{name}", h, gx, gy, TALL)
        slope = torch.sqrt(gx**2 + gy**2)
        print(name, "mm", *(round(float(torch.quantile(h.flatten()[::9], q)) * 1000, 1) for q in (0.01, 0.1, 0.5, 0.9, 0.99)), "slope", *(round(float(torch.quantile(slope.flatten()[::9], q)), 2) for q in (0.5, 0.9, 0.99)))
        np.save(f".cache/snow_wall_{name}.npy", h.cpu().numpy().astype(np.float32))
        np.save(f".cache/dirt_wall_{name}.npy", dirt.cpu().numpy().astype(np.float32))
    write("wall_dirt", *tones, torch.zeros_like(tones[0]))
