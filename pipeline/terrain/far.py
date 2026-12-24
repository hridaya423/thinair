"""Far mountains: swissALTIRegio 10 m relief and ESA WorldCover forest, baked into heights and nested surface maps.

usage: python far.py <cache dir for downloads>
"""
import sys, zlib
from pathlib import Path
import numpy as np, rasterio, requests
from rasterio.windows import from_bounds
from PIL import Image
from pyproj import Transformer
from scipy.ndimage import gaussian_filter, map_coordinates

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "pipeline/textures"))
from pack import pack as pack_map

CACHE = Path(sys.argv[1])
CACHE.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "public/data"
E0, N0 = 990448, 6571798
DEM = "/vsicurl/https://data.geo.admin.ch/ch.swisstopo.swissaltiregio/swissaltiregio/swissaltiregio_2056_5728.tif"
COVER = "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N45E006_Map.tif"
SUN_AZIMUTH = np.radians(240)
to_ch = Transformer.from_crs(2154, 2056, always_xy=True)
to_ll = Transformer.from_crs(2154, 4326, always_xy=True)


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class Grid:
    def __init__(self, reach, cell):
        name = CACHE / f"dem_{reach}_{cell}.npz"
        if not name.exists():
            cx, cy = to_ch.transform(E0, N0)
            r = reach * 1.04 + 2000
            with rasterio.open(DEM) as src:
                win = from_bounds(cx - r, cy - r, cx + r, cy + r, src.transform).round_offsets().round_lengths()
                k = cell / src.res[0]
                h = src.read(1, window=win, out_shape=(round(win.height / k), round(win.width / k)), resampling=rasterio.enums.Resampling.average)
                b = src.window_bounds(win)
            h[(h > 9000) | (h < 0)] = 400
            np.savez(name, h=h.astype("f4"), b=b)
        f = np.load(name)
        self.h, (self.x0, _, x1, self.y1), self.cell = f["h"], f["b"], cell
        self.dx = (x1 - self.x0) / self.h.shape[1]

    def at(self, x, z, sigma=0):
        e, n = to_ch.transform(x + E0, -z + N0)
        h = gaussian_filter(self.h, sigma / self.cell) if sigma > self.cell else self.h
        return map_coordinates(h, [(self.y1 - n) / self.dx - 0.5, (e - self.x0) / self.dx - 0.5], order=3 if sigma < self.cell * 0.5 else 1, mode="nearest", prefilter=sigma < self.cell * 0.5).astype("f4")


def centres(half, n):
    c = (np.arange(n, dtype="f8") + 0.5) * (2 * half / n) - half
    return np.meshgrid(c, c)


coarse = np.load(ROOT / ".cache/build/delta_coarse.npy")
drop = lambda X, Z: (X**2 + Z**2) / (2 * 7.4e6)


def offset(X, Z):
    I = np.clip((X + 2048) / 16, 0, 256)
    J = np.clip((Z + 2048) / 16, 0, 256)
    out = np.maximum(np.maximum(np.abs(X), np.abs(Z)) - 2048, 0)
    return map_coordinates(coarse, [J, I], order=1) * (1 - smooth(0, 1800, out))


def pack(name, grid, n, cell):
    X, Z = centres(n * cell / 2, n)
    h = grid.at(X, Z, cell * 0.45) + offset(X, Z) - drop(X, Z)
    if cell < 24:
        inner = np.load(ROOT / ".cache/build/height_1m.npy")
        k = int(cell)
        m = 4096 // k
        small = inner[:m * k, :m * k].reshape(m, k, m, k).mean((1, 3))
        o = (n - m) // 2
        h[o:o + m, o:o + m] = small - drop(X, Z)[o:o + m, o:o + m]
    v = np.round((h + 200) / 0.1).clip(0, 65535).astype(np.int32)
    v[:, 1:] -= v[:, :-1].copy()
    d = (v & 0xFFFF).astype("<u2")
    raw = np.concatenate([(d & 255).astype("u1").ravel(), (d >> 8).astype("u1").ravel()])
    (OUT / f"{name}.bin").write_bytes(zlib.compress(raw.tobytes(), 9))
    print(name, int(h.min()), int(h.max()), (OUT / f"{name}.bin").stat().st_size / 1e6, "MB")


def rock():
    for asset, name in (("cliff_side", "rock_strata"), ("dry_riverbed_rock", "rock_face")):
        def load(kind):
            f = CACHE / f"{asset}_{kind}.jpg"
            if not f.exists():
                url = f"https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/{asset}/{asset}_{kind}_2k.jpg"
                r = requests.get(url, timeout=600)
                r.raise_for_status()
                f.write_bytes(r.content)
            return np.asarray(Image.open(f).convert("RGB").resize((2048, 2048), Image.LANCZOS), "f4") / 255
        a = load("diff")
        g = a @ np.array([0.3, 0.55, 0.15], "f4")
        a = g[..., None] + (a - g[..., None]) * 0.25
        a *= 0.5 / a.mean()
        Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype("u1")).save(ROOT / f"public/textures/{name}_albedo.webp", quality=86, method=6)
        d = load("disp").mean(-1)
        lo, hi = np.percentile(d, (1, 99))
        n = load("nor_gl")
        n[..., 2] = np.clip((d - lo) / (hi - lo), 0, 1)
        pack_map(ROOT / f"public/textures/{name}_normal", (n * 255 + 0.5).astype("u1"))


def cover():
    f = CACHE / "wc.tif"
    if not f.exists():
        f.write_bytes(requests.get(COVER, timeout=600).content)
    with rasterio.open(f) as src:
        a = src.read(1)
        t = src.transform
    return a, t


def noise(X, Z, size, seed):
    g = np.random.default_rng(seed).random((512, 512)).astype("f4") * 2 - 1
    return map_coordinates(g, [Z / size, X / size], order=1, mode="grid-wrap")


def forest_at(X, Z, texel, wc):
    a, t = wc
    sub = max(1, int(round(texel / 10)))
    n = X.shape[0]
    total = np.zeros_like(X, dtype="f4")
    for j in range(sub):
        for i in range(sub):
            x = X + ((i + 0.5) / sub - 0.5) * texel + noise(X, Z, 34, 3) * 11 + noise(X, Z, 13, 4) * 7
            z = Z + ((j + 0.5) / sub - 0.5) * texel + noise(X, Z, 34, 5) * 11 + noise(X, Z, 13, 6) * 7
            lon, lat = to_ll.transform(x + E0, -z + N0)
            col = np.clip(((lon - t.c) / t.a).astype(int), 0, a.shape[1] - 1)
            row = np.clip(((lat - t.f) / t.e).astype(int), 0, a.shape[0] - 1)
            total += a[row, col] == 10
    return total / sub**2


def surface(name, grid, half, n, wc):
    X, Z = centres(half, n)
    texel = 2 * half / n
    h = grid.at(X, Z, texel * 0.4) + offset(X, Z)
    gz, gx = np.gradient(h, texel)
    slope = np.degrees(np.arctan(np.hypot(gx, gz)))
    ny = 1 / np.sqrt(1 + gx**2 + gz**2)
    nx, nz = -gx * ny, -gz * ny
    tpi = lambda m: h - gaussian_filter(h, max(m / texel, 0.7))
    rib = tpi(22)
    spur = tpi(110)
    south = nz
    warp = noise(X, Z, 420, 11) * 55 + noise(X, Z, 130, 12) * 18
    strata = noise(np.zeros_like(h) + noise(X, Z, 900, 13) * 40, h + warp, 46, 14) * 0.65 + noise(X * 0 + 7, h + warp * 0.5, 17, 15) * 0.55
    steep = slope + strata * 11 + np.clip(rib * 1.6, -9, 9) + np.clip(spur * 0.16, -6, 7) + south * 5 + noise(X, Z, 60, 16) * 4 + noise(X, Z, 19, 17) * 3
    rock = smooth(41, 52, steep)
    scoured = smooth(2.5, 7, rib + spur * 0.12 + noise(X, Z, 90, 18) * 2) * smooth(1850, 2500, h) * smooth(24, 40, slope)
    rock = np.maximum(rock, scoured * 0.75)
    gully = smooth(0.6, 3.5, -rib - spur * 0.08) * smooth(58, 46, slope)
    rock *= 1 - gully * 0.9
    snow = 1 - rock

    forest = forest_at(X, Z, texel, wc)
    line = 1780 + noise(X, Z, 700, 21) * 130 + noise(X, Z, 170, 22) * 80 + south * 90 - np.clip(-spur, 0, 30) * 4
    forest *= smooth(line + 70, line - 90, h) * smooth(52, 40, slope + noise(X, Z, 45, 23) * 7)
    chute = smooth(1.5, 6, -spur * 0.35 - rib * 0.4) * smooth(28, 38, slope) * smooth(1150, 1500, h)
    forest *= 1 - chute * 0.9
    stand = 0.82 + noise(X, Z, 140, 24) * 0.3 + noise(X, Z, 48, 25) * 0.22 + noise(X, Z, 21, 26) * 0.12
    forest = np.clip(forest * stand, 0, 1)

    sun = np.array([np.sin(SUN_AZIMUTH), -np.cos(SUN_AZIMUTH)])
    horizon = np.zeros_like(h)
    step = texel * 2
    half_n = n // 2
    Xs, Zs = centres(half, half_n)
    hs = grid.at(Xs, Zs, texel) + offset(Xs, Zs)
    base = grid
    t = step * 1.2
    tan = np.zeros_like(hs)
    while t < 7000:
        far = base.at(Xs + sun[0] * t, Zs + sun[1] * t, min(t * 0.02, 80))
        np.maximum(tan, (far - hs - 4) / t, out=tan)
        t *= 1.17
    ao = hs - gaussian_filter(hs, 90 / (2 * texel))
    wide = hs - gaussian_filter(hs, 320 / (2 * texel))
    ao = np.clip(0.82 + ao * 0.018 + wide * 0.0022, 0.25, 1)

    q = lambda a: np.clip(a * 255 + 0.5, 0, 255).astype("u1")
    atlas = np.block([[q(nx * 0.5 + 0.5), q(nz * 0.5 + 0.5)], [q(snow), q(forest)]])
    Image.fromarray(atlas).save(OUT / f"{name}.webp", quality=86, method=6)
    Image.fromarray(np.block([q(np.clip(tan, 0, 1)), q(ao)])).save(OUT / f"{name}h.webp", quality=88, method=6)
    print(name, texel, "m", (OUT / f"{name}.webp").stat().st_size / 1e6, (OUT / f"{name}h.webp").stat().st_size / 1e6, "MB")


rock()
fine = Grid(25000, 10)
wide = Grid(57000, 80)
pack("far1", fine, 1024, 16)
pack("far2", fine, 1024, 48)
pack("far3", wide, 512, 220)
wc = cover()
surface("farA", fine, 6144, 2048, wc)
surface("farB", fine, 20480, 2048, wc)
surface("farC", wide, 56320, 1024, wc)
