import functools, math, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parents[1] / "textures"))
from pack import pack

N = 2048
CELL = 0.006
SPAN = N * CELL
DEV = "cuda" if torch.cuda.is_available() else "cpu"
RANGE = 0.2
STEEP = 1.4
CREST = 0.11
OUT = Path(__file__).resolve().parents[2] / "public" / "textures"

axis = (torch.arange(N, device=DEV) + 0.5) * CELL
Y, X = torch.meshgrid(axis, axis, indexing="ij")


class Field:
    def __init__(self, seed):
        self.g = torch.Generator(DEV).manual_seed(seed)
        self.r = np.random.default_rng(seed)
        self.h = torch.zeros(N, N, device=DEV)
        self.packed = torch.zeros(N, N, device=DEV)

    def noise(self, small, large, stretch=1.0, slope=1.0):
        spectrum = torch.fft.rfft2(torch.randn(N, N, device=DEV, generator=self.g))
        fy = torch.fft.fftfreq(N, CELL, device=DEV)[:, None] * stretch
        fx = torch.fft.rfftfreq(N, CELL, device=DEV)[None]
        f = torch.sqrt(fx**2 + fy**2)
        band = torch.exp(-((f * small) ** 2)) * (1 - torch.exp(-((f * large) ** 2))) / f.clamp(min=1e-3) ** slope
        out = torch.fft.irfft2(spectrum * band, s=(N, N))
        return out / out.std()

    def lumps(self, pitch, share, tall, warp=0.35, shape=0.75):
        bend = [self.noise(pitch * 0.35, pitch * 3, slope=0.5) * pitch * warp * 0.35 for _ in range(2)]
        u, v = (X + bend[0]) / pitch, (Y + bend[1]) / pitch
        iu, iv = torch.floor(u), torch.floor(v)
        size = int(SPAN / pitch) + 8
        seeds = torch.rand(6, size, size, device=DEV, generator=self.g)
        best = torch.zeros(N, N, device=DEV)
        for dv in (-1, 0, 1):
            for du in (-1, 0, 1):
                a, b = (iv + dv + 3).long().clamp(0, size - 1), (iu + du + 3).long().clamp(0, size - 1)
                s = seeds[:, a, b]
                cx, cy = iu + du + 0.15 + 0.7 * s[0], iv + dv + 0.15 + 0.7 * s[1]
                turn = s[2] * math.pi
                dx, dy = u - cx, v - cy
                p = (dx * torch.cos(turn) + dy * torch.sin(turn)) / (0.8 + 0.5 * s[3])
                q = (dy * torch.cos(turn) - dx * torch.sin(turn)) / (0.55 + 0.4 * s[3])
                radius = 0.18 + 0.62 * s[4] ** 2
                there = s[5] < (share if isinstance(share, float) else share)
                d = (p.abs() ** 2.6 + q.abs() ** 2.6) ** (1 / 2.6) / radius
                dome = (1 - d.clamp(max=1) ** 2) ** shape * radius * there
                best = torch.maximum(best, dome)
        return best * pitch * tall

    def blur(self, a, sigma, along=None):
        along = sigma if along is None else along
        for s, dim in ((sigma, 3), (along, 2)):
            s = s / CELL
            if s < 0.2:
                continue
            k = max(1, int(3 * s))
            w = torch.exp(-0.5 * (torch.arange(-k, k + 1, device=DEV) / s) ** 2)
            w = (w / w.sum()).view(1, 1, 1, -1) if dim == 3 else (w / w.sum()).view(1, 1, -1, 1)
            pad = (k, k, 0, 0) if dim == 3 else (0, 0, k, k)
            a = F.conv2d(F.pad(a[None, None], pad, mode="replicate"), w)[0, 0]
        return a

    def slump(self, angle, rounds):
        limit = math.tan(math.radians(angle)) * CELL
        for _ in range(rounds):
            for dim in (0, 1):
                d = torch.diff(self.h, dim=dim)
                move = torch.sign(d) * (d.abs() - limit).clamp(min=0) * 0.24
                if dim == 0:
                    self.h[1:] -= move
                    self.h[:-1] += move
                else:
                    self.h[:, 1:] -= move
                    self.h[:, :-1] += move

    def night(self, sigma, crumble=0.0):
        self.h = self.blur(self.h, sigma)
        if crumble:
            self.h += self.noise(0.008, 0.05) * crumble

    def path(self, lean, swing, wave):
        r = self.r
        start, phase = r.uniform(-3, SPAN + 3), r.uniform(0, 6.3)
        wave = wave * r.uniform(0.7, 1.4)
        a = swing * r.uniform(0.4, 1.2)
        wobble = r.uniform(0.01, 0.05)
        line = start + (axis - SPAN / 2) * lean + a * torch.sin(axis / wave * 6.283 + phase) + wobble * torch.sin(axis / 1.7 + phase * 3)
        slope = torch.gradient(line, spacing=CELL)[0]
        bend = torch.gradient(slope, spacing=CELL)[0]
        return line, slope, bend

    def ski(self, line, slope, bend, press, skid, grit):
        r = self.r
        cos = 1 / torch.sqrt(1 + slope**2)
        d = (X - line[:, None]) * cos[:, None]
        turning = torch.tanh(bend * 6)
        yaw = (skid * turning.abs()).clamp(0, 1)
        half = (0.047 + 0.42 * yaw * (0.7 + 0.3 * torch.sin(axis * 1.3 + r.uniform(0, 6))))[:, None]
        rough = self.noise(0.02, 0.25, stretch=0.35)
        edge = half * (1 + 0.13 * rough)
        inside = ((edge - d.abs()) / 0.012).clamp(0, 1)
        outer = -torch.sign(turning)[:, None]
        base = self.blur(self.h, 0.05, 0.3)
        bite = turning.abs()[:, None] * (d * -outer / edge).clamp(-1, 1) * 0.5
        strength = press * (0.75 + 0.25 * self.noise(0.2, 1.5))
        ripple = torch.sin(Y / 0.085 * 6.283 + d * 9 + rough * 1.2) * 0.0022 * yaw[:, None]
        floor = base - strength * (1 + bite - 0.35 * yaw[:, None]) + ripple + self.noise(0.009, 0.03, stretch=0.12) * 0.0011
        cut = torch.minimum(self.h, floor)
        fresh = torch.lerp(self.h, cut, inside)
        taken = (self.h - fresh).sum(1, keepdim=True) * CELL
        taken = F.avg_pool1d(F.pad(taken.T[None], (30, 30), mode="replicate"), 61, 1)[0].T
        self.h = fresh
        self.packed = torch.maximum(self.packed * 0.985, inside * (0.55 + 0.45 * yaw[:, None]))
        for side in (-1.0, 1.0):
            share = 0.5 + 0.5 * side * outer * turning.abs()[:, None]
            w = 0.034 + 0.07 * yaw[:, None]
            at = d * side - edge - w * 0.8
            heap = torch.exp(-((at / w) ** 2)) * (at > -w * 1.6)
            grain = (1 + grit * self.noise(0.011, 0.09)).clamp(min=0) * (1 + 0.6 * self.noise(0.12, 0.7, stretch=0.4)).clamp(min=0.1)
            self.h = self.h + heap * grain * (taken * share / (w * 3.2)).clamp(max=0.026)
            self.packed = self.packed * (1 - 0.8 * heap.clamp(0, 1))

    def skier(self, press=0.012, skid=0.4, lean=0.25, swing=1.2, wave=11.0, grit=0.8):
        r = self.r
        line, slope, bend = self.path(r.normal(0, lean), swing, wave)
        gap = r.uniform(0.09, 0.2) + 0.05 * torch.sin(axis / r.uniform(1.5, 4) + r.uniform(0, 6))
        depth = press * r.lognormal(0, 0.45)
        slide = float(np.clip(r.normal(skid, 0.3), 0, 1))
        for side in (-1, 1):
            self.ski(line + side * gap, slope, bend, depth * r.uniform(0.7, 1.2), slide, grit)

    def boots(self, walkers, press=0.035):
        r = self.r
        for _ in range(walkers):
            x, y, turn = r.uniform(1, SPAN - 1), r.uniform(0, SPAN), r.normal(0, 1.2)
            foot = 1
            for _ in range(int(r.integers(5, 22))):
                turn += r.normal(0, 0.07)
                x += math.sin(turn) * 0.62
                y += math.cos(turn) * 0.62
                foot = -foot
                fx, fy = x + math.cos(turn) * 0.13 * foot, y - math.sin(turn) * 0.13 * foot
                if not (0.4 < fx < SPAN - 0.4 and 0.4 < fy < SPAN - 0.4):
                    continue
                i, j, k = int(fy / CELL), int(fx / CELL), 60
                sy, sx = Y[i - k:i + k, j - k:j + k] - fy, X[i - k:i + k, j - k:j + k] - fx
                a = turn + r.normal(0, 0.15) + 0.15 * foot
                p, q = sy * math.cos(a) + sx * math.sin(a), sx * math.cos(a) - sy * math.sin(a)
                waist = 0.052 - 0.011 * torch.exp(-(((p + 0.03) / 0.05) ** 2))
                d = torch.sqrt((p / 0.155) ** 2 + 1e-6) ** 3 + (q / waist).abs() ** 3
                d = d ** (1 / 3)
                depth = press * r.uniform(0.5, 1.4)
                bowl = (1 - ((d - 0.85) / 0.35).clamp(0, 1)) * (1 + 0.25 * torch.sin(p / 0.028 * 6.283) * 0.3)
                rim = torch.exp(-(((d - 1.32) / 0.2) ** 2)) * 0.32
                here = self.h[i - k:i + k, j - k:j + k]
                level = here.mean()
                self.h[i - k:i + k, j - k:j + k] = torch.lerp(here, torch.minimum(here, level - depth), bowl) + rim * depth
                self.packed[i - k:i + k, j - k:j + k] *= 1 - 0.7 * bowl

    def caterpillar(self, x, lean):
        line = x + (axis - SPAN / 2) * lean
        d = X - line[:, None]
        for side in (-1, 1):
            q = d - side * 1.35
            band = ((0.62 - q.abs()) / 0.03).clamp(0, 1)
            ribs = (torch.sin((Y + 0.012 * self.noise(0.1, 0.8)) / 0.155 * 6.283 + (q > 0) * 1.9) * 2.4).clamp(-1, 1) * ((q.abs() - 0.03) / 0.02).clamp(0, 1)
            wear = ((self.noise(0.18, 1.1) + 0.15) * 1.1).clamp(0, 1)
            level = self.blur(self.h, 0.25)
            self.h = torch.lerp(self.h, level - 0.02 + ribs * 0.0075 * wear + self.noise(0.01, 0.05) * 0.0016, band)
            for flank in (-1, 1):
                at = q * flank - 0.68
                self.h += torch.exp(-((at / 0.06) ** 2)) * 0.014 * (1 + 0.9 * self.noise(0.014, 0.13)).clamp(min=0)

    def crust(self, share):
        patchy = (self.noise(0.3, 1.9, stretch=0.6) * 0.5 + share - 0.12).clamp(0.04, 1.2) * (1 - 0.45 * self.packed)
        flakes = self.lumps(0.052, 0.8, 0.42, warp=0.6, shape=0.4) + self.lumps(0.031, 0.7, 0.42, warp=0.5, shape=0.45)
        self.h = self.h + flakes * patchy
        self.slump(48, 4)

    def scatter(self, where, sizes, tall):
        for pitch, share in sizes:
            self.h = self.h + self.lumps(pitch, 1.0 * share, tall) * where


def race():
    f = Field(11)
    f.h = f.noise(0.9, 5) * 0.012 + f.noise(0.25, 0.9) * 0.006 + f.noise(0.02, 0.12) * 0.0016
    for i in range(46):
        f.skier(press=0.009, skid=0.55, lean=0.16, swing=1.5, wave=13)
        if i == 18:
            f.boots(7, 0.03)
        if i in (18, 33):
            f.night(0.013, 0.0012)
            f.h += f.noise(0.22, 0.8, stretch=0.7) * 0.007
    loose = (f.noise(0.5, 2.2, stretch=0.4) * 0.8 - 0.1).clamp(0, 1) * (1 - f.packed)
    f.scatter(loose, [(0.03, 0.34), (0.055, 0.24), (0.11, 0.07)], 0.5)
    f.slump(42, 10)
    f.crust(0.62)
    f.night(0.004, 0.0009)
    return f


def porridge():
    f = Field(23)
    f.h = f.noise(0.8, 4) * 0.02 + f.noise(0.16, 0.7) * 0.012
    for _ in range(14):
        f.skier(press=0.02, skid=0.35, lean=0.4, swing=1.1, wave=9, grit=1.1)
    f.night(0.02)
    mass = (f.noise(0.3, 1.4) * 0.45 + 0.8).clamp(0.15, 1.3)
    f.scatter(mass, [(0.035, 0.7), (0.065, 0.62), (0.12, 0.34), (0.2, 0.08)], 0.5)
    f.slump(42, 10)
    f.night(0.0065, 0.0011)
    for _ in range(5):
        f.skier(press=0.016, skid=0.3, lean=0.3, swing=0.9, wave=12, grit=1.2)
    f.slump(45, 8)
    f.crust(0.5)
    f.night(0.004)
    return f


def trodden():
    f = Field(37)
    f.h = f.noise(0.7, 4) * 0.024 + f.noise(0.17, 0.65, stretch=0.75) * 0.015
    for _ in range(26):
        f.skier(press=0.015, skid=0.3, lean=0.45, swing=0.8, wave=10)
    f.boots(16, 0.045)
    f.night(0.024, 0.001)
    for _ in range(12):
        f.skier(press=0.01, skid=0.45, lean=0.35, swing=1.0, wave=11)
    f.boots(9, 0.034)
    f.night(0.012, 0.0013)
    f.scatter((f.noise(0.3, 1.8) * 0.7 - 0.2).clamp(0, 1), [(0.035, 0.35), (0.07, 0.2)], 0.5)
    f.skier(press=0.01, skid=0.2, lean=0.2)
    f.slump(42, 10)
    f.crust(0.55)
    f.night(0.004)
    return f


def ploughed():
    f = Field(53)
    f.h = f.noise(0.8, 4) * 0.022 + f.noise(0.15, 0.7) * 0.01
    f.caterpillar(3.4, 0.05)
    f.caterpillar(9.2, -0.03)
    for _ in range(9):
        f.skier(press=0.016, skid=0.4, lean=0.3)
    ridge = torch.exp(-(((X - 6.2 - 0.25 * torch.sin(Y * 0.9)) / 0.75) ** 2)) + 0.35 * (f.noise(0.4, 2) * 0.7).clamp(0, 1)
    f.h += ridge * 0.035
    f.scatter(ridge.clamp(0, 1.2), [(0.05, 0.75), (0.11, 0.62), (0.2, 0.36), (0.32, 0.1)], 0.52)
    f.slump(43, 10)
    f.crust(0.45)
    f.night(0.004, 0.0011)
    return f


KINDS = {"race": race, "porridge": porridge, "trodden": trodden, "ploughed": ploughed}


STEPS = [(-9.0, 1.35), (math.log2(0.05), 1.35), (math.log2(0.08), 1.1), (math.log2(0.15), 0.74), (math.log2(0.3), 0.56), (math.log2(0.6), 0.5), (12.0, 0.5)]
HEAVED = [(-9.0, 1.0), (math.log2(0.05), 1.0), (math.log2(0.08), 0.9), (math.log2(0.15), 0.78), (math.log2(0.3), 0.8), (math.log2(0.6), 1.0), (math.log2(1.2), 1.35), (12.0, 1.4)]


def balance(h, steps=STEPS):
    f = torch.sqrt(torch.fft.fftfreq(N, CELL, device=DEV)[:, None] ** 2 + torch.fft.rfftfreq(N, CELL, device=DEV)[None] ** 2)
    size = torch.log2(1 / f.clamp(min=1e-3))
    gain = torch.full_like(size, steps[0][1])
    for (a, u), (b, v) in zip(steps, steps[1:]):
        gain = torch.where(size >= a, u + (v - u) * ((size - a) / (b - a)).clamp(0, 1), gain)
    return torch.fft.irfft2(torch.fft.rfft2(h) * gain, s=(N, N))


def rounded(h, radius, reach=14):
    for sign, pick in ((1, torch.minimum), (-1, torch.maximum)):
        for dim in (0, 1):
            h = functools.reduce(pick, [torch.roll(h, s, dim) + sign * (s * CELL) ** 2 / (2 * radius) for s in range(-reach, reach + 1)])
    return h


def finish(f, radius=None, base=1.6, steps=STEPS):
    h = balance(f.h - f.blur(f.h, base), steps)
    if radius:
        form = f.blur(h, 0.012)
        h = rounded(form, radius) + (h - form) * 0.75
        h = h - h.mean()
    gy, gx = torch.gradient(h, spacing=CELL)
    return h, gx, gy


def write(name, *channels):
    pack(OUT / name, torch.stack([(v.clamp(0, 1) * 255 + 0.5).byte() for v in channels], -1).cpu().numpy())


def save(name, h, gx, gy, tall=RANGE):
    write(name, gx / STEEP * 0.5 + 0.5, gy / STEEP * 0.5 + 0.5, h / tall + 0.5)


if __name__ == "__main__":
    for name in sys.argv[1:] or KINDS:
        h, gx, gy = finish(KINDS[name](), CREST, 2.2, HEAVED)
        save(f"piste_{name}", h, gx, gy)
        slope = torch.sqrt(gx**2 + gy**2)
        print(name, "height mm", *(round(float(torch.quantile(h.flatten()[::9], q)) * 1000, 1) for q in (0.01, 0.1, 0.5, 0.9, 0.99)), "slope", *(round(float(torch.quantile(slope.flatten()[::9], q)), 2) for q in (0.5, 0.9, 0.99)))
        np.save(f".cache/snow_{name}.npy", h.cpu().numpy().astype(np.float32))
