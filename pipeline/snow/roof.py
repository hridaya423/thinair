import math

import torch
import torch.nn.functional as F

from piste import CELL, DEV, N, Field, finish, save

WIND = math.atan2(0.56, 0.83)


def streaks(f, small, large, stretch, slope=1.0):
    spectrum = torch.fft.rfft2(torch.randn(N, N, device=DEV, generator=f.g))
    fy = torch.fft.fftfreq(N, CELL, device=DEV)[:, None]
    fx = torch.fft.rfftfreq(N, CELL, device=DEV)[None]
    along = fx * math.cos(WIND) + fy * math.sin(WIND)
    across = (fy * math.cos(WIND) - fx * math.sin(WIND)) * stretch
    q = torch.sqrt(along**2 + across**2)
    band = torch.exp(-((q * small) ** 2)) * (1 - torch.exp(-((q * large) ** 2))) / q.clamp(min=1e-3) ** slope
    out = torch.fft.irfft2(spectrum * band, s=(N, N))
    return out / out.std()


def wrapped(f, sigma):
    k = 4 * math.ceil(sigma / CELL)
    h = f.h
    f.h = F.pad(h[None, None], (k, k, k, k), mode="circular")[0, 0]
    out = f.blur(f.h, sigma)[k:-k, k:-k]
    f.h = out
    return out


def roof():
    f = Field(71)
    body = f.noise(0.7, 3.5) * 0.02 + f.noise(0.22, 0.9) * 0.0055
    waves = streaks(f, 0.24, 0.55, 3.2, slope=0.3)
    crest = 1 - (waves.abs() * 1.15).clamp(max=1)
    where = (f.noise(0.6, 2.6) * 0.8 + 0.1).clamp(0, 1)
    f.h = body + (waves * 0.35 + crest * 0.65) * where * 0.024
    plates = streaks(f, 0.3, 2.4, 0.6, slope=1.2)
    for level, step in ((-0.7, 0.007), (0.15, 0.011), (0.95, 0.009)):
        f.h += torch.sigmoid((plates + 0.05 * f.noise(0.04, 0.3) - level) / 0.045) * step
    pits = (f.noise(0.045, 0.16, slope=0.2) - 1.7).clamp(min=0)
    f.h -= pits * 0.011 * (1.2 - where)
    crumbs = (f.noise(0.022, 0.07, slope=0.2) - 1.9).clamp(min=0) * (f.noise(0.5, 2.2) * 0.7 - 0.3).clamp(0, 1)
    f.h += crumbs * 0.013
    f.slump(44, 8)
    wrapped(f, 0.007)
    f.h += f.noise(0.009, 0.05) * 0.0004
    return f


if __name__ == "__main__":
    h, gx, gy = finish(roof())
    save("roof_wind", h, gx, gy)
    slope = torch.sqrt(gx**2 + gy**2).flatten()[::9]
    print("slope", *(round(float(torch.quantile(slope, q)), 2) for q in (0.5, 0.9, 0.99)))
    lit = ((0.42 - gx * 0.9 - gy * 0.42) / 0.42 * 0.5).clamp(0, 1)
    import cv2, sys
    if len(sys.argv) > 1:
        cv2.imwrite(sys.argv[1], (lit * 255).byte().cpu().numpy()[::2, ::2])
