"""Architectural character of every building: style family, hand-picked landmarks and palette."""
from dataclasses import dataclass

import numpy as np

from common import STOREY, in_village_box
from massing import shape_numbers

SHED_AREA = 70

LANDMARKS = {
    "gate_slab": [(842, -830)],
    "drum_towers": [(801, -750), (834, -714), (860, -749), (900, -729), (831, -793)],
    "row": [(300, -985), (296, -990)],
    "ochre_slab": [(365, -930)],
    "pair": [(205, -890), (235, -895), (210, -880)],
    "bakery": [(700, -862)],
    "plaster_house": [(195, -906)],
}


@dataclass
class Look:
    """Choices that stay the same over one building so that its facades read as one design."""
    seed: int
    body: str
    accent: str
    gable: str
    balcony: str
    window: str
    band: str | None
    fins: str | None
    pattern: int
    eave: float
    fascia: float
    snow: float
    stripe: int | None = None
    planks_level: bool = False
    siding: float | None = None


def classify(b):
    compact, elong = shape_numbers(b)
    area, h = b.poly.area, b.height
    if area < 45 or h < 3.4 or (h < 7.5 and area > 550):
        return "service"
    if not in_village_box(*b.centre):
        return "chalet"
    if h >= 16.5 and elong < 1.5 and compact > 0.55:
        return "round_tower" if compact > 0.7 else "faceted_tower"
    if h >= 16.5:
        return "slab" if len(b.terraces) <= 2 else "stepped_block"
    if h >= 8.5 and (len(b.terraces) >= 3 or elong >= 2.2 or area > 260):
        return "stepped_block"
    return "chalet"


def landmarks(buildings):
    centres = np.array([b.centre for b in buildings])
    for name, spots in LANDMARKS.items():
        for spot in spots:
            d = np.hypot(*(centres - spot).T)
            k = int(np.argmin(d))
            near = buildings[k]
            if d[k] < 22 and not near.name and (name == "bakery" or near.poly.area > 60):
                near.name = name


def make_look(b):
    rng = np.random.default_rng(1000 + b.id)
    pick = lambda options: options[rng.integers(len(options))]
    base = dict(seed=b.id, pattern=int(rng.integers(3)), eave=float(rng.uniform(0.5, 0.62)), fascia=0.34,
                snow=float(rng.uniform(0.82, 1.1)), band=None, fins=None)
    if b.style == "slab":
        body = pick(["boards_orange", "boards_orange", "boards_orange", "shingle", "boards_gold"])
        look = Look(body=body, accent=body, gable=pick(["render", body]),
                    balcony=pick(["balc_plank", "balc_dark", "balc_dark", "french_solid"]),
                    window=pick(["win", "win_pair"]), **base)
        look.band = "boards_dark"
        look.fins = pick([None, None, body])
        look.fascia = 0.5
    elif b.style in ("round_tower", "faceted_tower"):
        look = Look(body="shingle", accent=pick(["boards_gold", "boards_gold", "boards_orange"]), gable="boards_gold",
                    balcony="balc_angled", window="win_pair", **base)
        look.fascia = 0.45
    elif b.style == "stepped_block":
        body = pick(["shingle", "boards_orange", "boards_orange", "boards_gold", "boards_dark"])
        look = Look(body=body, accent=body, gable=pick(["render", body, body]),
                    balcony=pick(["balc_slat", "balc_angled"] if body in ("shingle", "boards_dark") else ["balc_plank", "balc_dark", "balc_angled", "french_solid"]),
                    window=pick(["win", "win_shutter", "win_pair"]), **base)
        look.band = "boards_dark"
    elif b.style == "chalet":
        body = pick(["boards_dark", "boards_silver", "shingle", "boards_gold", "boards_orange", "boards_orange"])
        look = Look(body=body, accent=pick(["boards_orange", "boards_gold", "render"]), gable=body,
                    balcony=pick(["balc_plank", "balc_dark", "gallery", "french_lattice"]),
                    window=pick(["win_shutter", "win_shutter", "win"]), **base)
        look.snow = float(rng.uniform(0.8, 1.05))
    else:
        body = pick(["boards_dark", "boards_orange", "boards_gold"] if b.poly.area < SHED_AREA else ["boards_orange", "boards_silver", "boards_gold", "concrete", "shingle"])
        look = Look(body=body, accent=body, gable=body, balcony="french_slats", window="win_small", **base)
        look.snow = 0.8
    hand(b.name, look)
    return look


def hand(name, look):
    if name == "gate_slab":
        look.body, look.accent, look.gable, look.balcony = "boards_orange", "boards_silver", "render", "french_box"
        look.window, look.band, look.fins = "win", None, None
    elif name == "drum_towers":
        look.body, look.accent, look.gable, look.window = "shingle", "boards_gold", "boards_gold", "win_pair"
    elif name == "row":
        look.body, look.accent, look.gable, look.balcony = "boards_dark", "boards_orange", "render", "french_halfround"
        look.window, look.band, look.fins = "win_pair", None, None
        look.planks_level = True
    elif name == "ochre_slab":
        look.body, look.accent, look.gable, look.balcony = "boards_orange", "boards_dark", "boards_orange", "french_solid"
        look.window, look.band, look.fins, look.stripe = "win", "boards_dark", None, 2
    elif name == "pair":
        look.body, look.accent, look.gable, look.balcony = "boards_dark", "boards_orange", "render", "french_solid"
        look.window, look.band, look.fins = "win", None, None
        look.fascia = 0.6
    elif name == "bakery":
        look.body, look.accent, look.gable, look.window = "boards_gold", "boards_orange", "render", "win_shutter"
        look.eave, look.snow = 0.62, 0.95
    elif name == "plaster_house":
        look.body, look.accent, look.gable, look.siding = "boards_orange", "boards_orange", "render", 2 * STOREY - 0.12


def apply(buildings):
    landmarks(buildings)
    looks = {}
    for b in buildings:
        b.style = "round_tower" if b.name == "drum_towers" else classify(b)
        if b.name in ("gate_slab", "ochre_slab", "row"):
            b.style = "slab"
        if b.name == "bakery":
            b.style = "chalet"
        looks[b.id] = make_look(b)
        if b.style in ("round_tower", "faceted_tower"):
            for t in b.terraces:
                if t.top - b.floor0 > 14 and t.poly.area > 90 and t.roof.flat:
                    t.inset = 1.2
    return looks
