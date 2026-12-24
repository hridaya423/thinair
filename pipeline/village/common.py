"""Inputs, world conventions and samplers shared by the village generator."""
import json
import os
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / ".cache/build"
GEO = ROOT / ".cache/geo"
OUT_DATA = ROOT / "public/data"
OUT_MODELS = ROOT / "public/models"
OUT_TEXTURES = ROOT / "public/textures"
WORK = Path(os.environ.get("VILLAGE_WORK", ROOT / ".cache/village"))

STOREY = 2.8
BAY = 3.2
CELL = 128
HALF = 2048

VILLAGE_BOX = (0.0, 1100.0, -1260.0, -440.0)
ROOF_BOX = (0.0, 1100.0, -1260.0, -390.0)
ROOF_RES, ROOF_LO, ROOF_STEP = 0.5, 1050.0, 0.025

CLADDING = ["shingle", "boards_dark", "boards_orange", "render", "concrete", "shutter", "boards_gold", "boards_silver"]
CLAD = {name: i for i, name in enumerate(CLADDING)}


class World:
    @cached_property
    def buildings(self):
        return json.loads((BUILD / "buildings.json").read_text())

    @cached_property
    def height(self):
        return np.load(BUILD / "height_1m.npy")

    @cached_property
    def line(self):
        return np.array(json.loads((OUT_DATA / "world.json").read_text())["line"])

    @cached_property
    def fine(self):
        return np.load(GEO / "v_mns_05.npy")

    @cached_property
    def coarse(self):
        return np.load(GEO / "mns_1m.npy", mmap_mode="r")

    def ground(self, x, z):
        """Snow surface altitude, bilinear, cell centres at +0.5."""
        x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))
        at = [np.atleast_1d(z).ravel() + HALF - 0.5, np.atleast_1d(x).ravel() + HALF - 0.5]
        return map_coordinates(self.height, at, order=1, mode="nearest").reshape(x.shape)

    def surface(self, x, z):
        """LiDAR surface altitude before the building's terrain offset."""
        x, z = np.asarray(x, float), np.asarray(z, float)
        in_fine = (x > -147.5) & (x < 1387.5) & (z > -1937.5) & (z < -402.5)
        out = map_coordinates(self.coarse, [z + HALF - 0.5, x + HALF - 0.5], order=1, mode="nearest")
        if in_fine.any():
            out = np.where(in_fine, map_coordinates(self.fine, [(z + 1938) * 2 - 0.5, (x + 148) * 2 - 0.5], order=1, mode="nearest"), out)
        return out

    def line_distance(self, x, z):
        d = np.hypot(self.line[None, :, 0] - np.atleast_1d(x)[:, None], self.line[None, :, 1] - np.atleast_1d(z)[:, None])
        return d.min(1)


def in_village_box(x, z):
    x0, x1, z0, z1 = VILLAGE_BOX
    return x0 < x < x1 and z0 < z < z1
