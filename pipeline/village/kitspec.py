"""Facade module dimensions shared by the Blender kit and the placement code.

Module space: origin on the wall plane at floor level in the middle of a 3.2 x 2.8 m bay, +Z outward, +Y up.
A pane is (x, y, z, width, height, yaw, kind); the game draws the glass, the kit draws everything around it.
"""

WINDOW, DOOR, SHOP, ROUND, STAIR, ARCH = range(6)

SIDE_YAW = 0.704
BALCONY_DOOR = (0.0, 1.17, 0.03, 1.55, 2.1, 0.0, DOOR)


TEXTURED = {"timber": ("boards_orange", (0.42, 0.16, 0.035)), "darkwood": ("boards_dark", (0.09, 0.055, 0.035)),
            "silver": ("boards_silver", (0.25, 0.22, 0.2)), "shingle": ("shingle", (0.2, 0.15, 0.11)),
            "concrete": ("concrete", (0.35, 0.34, 0.31)), "render": ("render", (0.7, 0.68, 0.62)),
            "shutter": ("shutter", (0.075, 0.042, 0.027)), "gold": ("boards_gold", (0.31, 0.19, 0.085)),
            "frame": ("boards_dark", (0.06, 0.04, 0.027)), "soffit": ("concrete", (0.3, 0.29, 0.26)), "shade": ("boards_dark", (0.035, 0.024, 0.017))}
FLAT = {"snow": ((0.82, 0.86, 0.92), 0.65), "metal": ((0.09, 0.095, 0.1), 0.4),
        "awning": ((0.32, 0.035, 0.022), 0.7), "yellow": ((0.78, 0.4, 0.025), 0.55), "paint": ((0.6, 0.58, 0.53), 0.55),
        "cloth": ((0.6, 0.58, 0.55), 0.9), "zinc": ((0.2, 0.215, 0.23), 0.38), "ice": ((0.36, 0.4, 0.43), 0.12),
        "red": ((0.25, 0.035, 0.025), 0.5), "blue": ((0.035, 0.08, 0.2), 0.65), "needles": ((0.025, 0.05, 0.028), 0.85)}


def module(panes, depth, width=3.0, low=0.0, high=2.7):
    """depth: furthest protrusion from the wall; low/high: vertical extent."""
    return {"panes": panes, "depth": depth, "width": width, "low": low, "high": high}


MODULES = {
    "win": module([(0, 1.52, 0.03, 1.4, 1.3, 0, WINDOW)], 0.22, 1.8),
    "win_pair": module([(-0.56, 1.5, 0.03, 0.78, 1.45, 0, WINDOW), (0.56, 1.5, 0.03, 0.78, 1.45, 0, WINDOW)], 0.2, 2.2),
    "win_shutter": module([(0, 1.5, 0.03, 1.06, 1.24, 0, WINDOW)], 0.22, 2.5),
    "win_small": module([(0, 1.65, 0.03, 0.66, 0.66, 0, WINDOW)], 0.18, 1.0),
    "win_round": module([(0, 1.55, 0.03, 0.9, 0.9, 0, ROUND)], 0.2, 1.3),
    "win_arch": module([(0, 1.5, 0.03, 1.2, 1.6, 0, ARCH)], 0.2, 1.6),
    "win_strip": module([(0, 1.62, 0.03, 2.86, 0.95, 0, WINDOW)], 0.18, 3.2),
    "win_box": module([(0, 1.52, 0.03, 1.4, 1.3, 0, WINDOW)], 0.45, 1.8, 0.35, 2.3),
    "win_half": module([(0, 1.5, 0.03, 1.06, 1.24, 0, WINDOW)], 0.22, 2.5),
    "balc_plank": module([BALCONY_DOOR], 1.22, 2.95, -0.45, 2.65),
    "balc_dark": module([BALCONY_DOOR], 1.12, 2.95, -0.45, 2.65),
    "balc_slat": module([BALCONY_DOOR], 1.22, 2.95, -0.45, 2.65),
    "balc_angled": module([BALCONY_DOOR], 1.3, 2.95, -0.45, 2.65),
    "french_slats": module([BALCONY_DOOR], 1.15, 3.0, -0.25, 2.4),
    "french_lattice": module([BALCONY_DOOR], 1.15, 3.0, -0.25, 2.4),
    "french_solid": module([BALCONY_DOOR], 1.1, 2.9, -0.3, 2.4),
    "french_halfround": module([BALCONY_DOOR], 1.25, 2.9, -0.45, 2.4),
    "french_box": module([(-0.5, 1.17, 0.03, 1.15, 2.1, 0, DOOR)], 1.05, 3.0, -0.3, 2.4),
    "oriel": module([(0, 1.5, 0.36, 1.3, 1.35, 0, WINDOW), (0.963, 1.5, 0.19, 0.42, 1.35, SIDE_YAW, WINDOW), (-0.963, 1.5, 0.19, 0.42, 1.35, -SIDE_YAW, WINDOW)], 0.42, 2.4, 0.4, 2.7),
    "stair_glass": module([(0, 1.4, 0.04, 1.55, 2.56, 0, STAIR)], 0.2, 1.9, 0.0, 2.8),
    "loggia": module([(0, 1.19, 0.03, 2.35, 2.14, 0, DOOR)], 0.75, 3.1, -0.1, 2.75),
    "gallery": module([(-0.62, 1.15, 0.03, 1.05, 2.05, 0, DOOR), (0.8, 1.5, 0.03, 0.75, 1.1, 0, WINDOW)], 1.2, 3.2, -0.25, 2.75),
    "shopfront": module([(0, 1.3, 0.05, 2.72, 1.95, 0, SHOP)], 1.0, 3.1, 2.2, 3.0),
    "entrance": module([(0.66, 1.4, 0.05, 0.5, 1.6, 0, SHOP)], 1.15, 2.4, 2.2, 3.0),
    "bakery": module([(-0.6, 1.38, 0.05, 1.7, 1.75, 0, SHOP), (0.93, 1.72, 0.11, 0.42, 0.42, 0, ROUND)], 1.1, 3.1, 2.2, 3.1),
    "garage": module([], 0.16, 2.8),
    "dormer": module([(0, 1.45, 0.1, 1.05, 1.0, 0, WINDOW)], 0.3, 1.6, 0.6, 2.45),
    "blind_louvre": module([], 0.12, 1.1, 1.0, 2.1),
    "blind_fins": module([], 0.18, 2.4, 0.0, 2.8),
    "downpipe": module([], 0.25, 0.4, 0.0, 2.8),
    "chimney": module([], 0.6, 1.3, 0.0, 2.4),
    "prop_skis": module([], 0.4, 1.0), "prop_chairs": module([], 1.0, 1.0), "prop_towel": module([], 1.2, 1.2),
    "prop_planter": module([], 1.3, 1.0), "prop_logs": module([], 0.6, 1.0),
    "prop_dish": module([], 0.6, 0.7), "rail_snow_a": module([], 1.3, 3.0), "rail_snow_b": module([], 1.3, 3.0), "rail_snow_c": module([], 1.3, 3.0),
    "rafters": module([], 0.6, 3.2), "icicles": module([], 0.1, 3.2), "icicles_b": module([], 0.1, 3.2),
    "vent": module([], 0.12, 0.5, 2.1, 2.6), "sconce": module([], 0.25, 0.3, 1.8, 2.3), "meter": module([], 0.2, 2.0, 1.0, 2.8),
}

PROTRUDING = {name for name, m in MODULES.items() if m["depth"] > 0.6 and not name.startswith("prop_")}
