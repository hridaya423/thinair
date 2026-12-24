"""Trim atlas layout. Every band tiles along U; V stays inside the band."""

SIZE = 2048
PAD = 6

BANDS = {
    "larch": (0, 256, 1.2),
    "shingle": (256, 320, 1.6),
    "stone": (576, 384, 2.0),
    "concrete": (960, 256, 1.8),
    "steel": (1216, 192, 1.2),
    "rock": (1408, 256, 1.2),
    "snow": (1664, 128, 1.6),
    "iron": (1792, 96, 0.8),
    "bronze": (1888, 64, 0.5),
    "swatch": (1952, 96, 1.0),
}

SWATCHES = [
    "glass_red", "glass_amber", "glass_blue", "glass_green", "glass_violet", "glass_dark",
    "ribbon", "brass", "clockface", "skiwood", "lampglass", "rope", "ice", "black", "soot", "skiblue",
]

SHINGLE_COURSES = 5


def band_metres(name):
    y0, height, metres = BANDS[name]
    return metres


def repeat_metres(name):
    y0, height, metres = BANDS[name]
    return SIZE * metres / height


def band_v(name, fraction):
    y0, height, _ = BANDS[name]
    return 1.0 - (y0 + PAD + (1.0 - fraction) * (height - 2 * PAD)) / SIZE


def swatch_uv(name):
    y0, height, _ = BANDS["swatch"]
    cell = SIZE / len(SWATCHES)
    i = SWATCHES.index(name)
    u0, u1 = (i * cell + 16) / SIZE, ((i + 1) * cell - 16) / SIZE
    v0, v1 = 1.0 - (y0 + height - 16) / SIZE, 1.0 - (y0 + 16) / SIZE
    return u0, v0, u1, v1
