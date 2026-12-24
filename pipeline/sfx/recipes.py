"""What goes into every sound. Sources are Freesound ids (see docs/credits/sfx.md), times are seconds in the source.

Layer keys: id, at | pieces [(at, len)], len (one-shots), mix (dB against the other layers, every layer is first
brought to the same level), hp, lp, rate (>1 faster and higher), denoise 0..1, reverse, ch L|R, delay, in, out,
spread (loops: right channel taken this many seconds later), level 0..1 (flatten swells), ir + wet,
hit (start on the loud hit, not on faint taps before it),
calm (Hz above which short chirps and ticks are pushed back into the steady background).
"""


def loop(length, note, *layers, channels=1, overlap=2.0, level=0.0):
    return {"length": length, "overlap": overlap, "channels": channels, "level": level, "layers": list(layers),
            "note": note}


def L(sid, at=None, **kw):
    return {"id": sid, "at": at, **kw}


CARVE_TURNS = [(29.6, 1.5), (34.0, 2.2), (44.2, 1.5), (31.6, 1.5), (55.2, 1.5), (50.7, 1.3), (63.4, 1.3),
               (58.0, 1.5), (65.8, 1.3), (60.1, 1.4), (48.6, 1.2)]
WOOD_SLIDES = [(89.2, 3.4), (75.4, 3.8), (94.8, 3.4), (64.3, 2.6), (102.2, 2.2)]
CABLE_RUNS = [(0.8, 3.0), (1.6, 2.6), (0.6, 2.2), (2.0, 2.4), (1.1, 2.8)]
METAL_SCRAPES = [(0.8, 0.9), (3.3, 0.9), (6.0, 0.9), (8.6, 0.9), (11.0, 0.9), (13.6, 0.9), (16.2, 0.9), (18.8, 0.9),
                 (21.3, 0.9)]

LOOPS = {
    "wind_low": loop(
        18, "deep mountain wind body",
        L(163609, 28.0, hp=25, lp=5000, spread=41.0),
        L(759918, 250.0, hp=25, mix=-4, spread=-37.0),
        channels=2, overlap=3, level=0.2),
    "wind_high": loop(
        15, "fast air at the ears in free fall",
        L(811077, 46.0, hp=110, spread=23.0),
        L(16841, 27.0, hp=600, mix=-10),
        channels=2, overlap=2, level=0.35),
    "wind_gust": loop(
        19, "irregular gusts, level not flattened",
        L(454092, 30.0, hp=60, spread=47.0),
        L(474894, 4.0, hp=60, mix=-9),
        channels=2, overlap=3),
    "fabric_flutter": loop(
        12, "wing fabric in fast air",
        L(154794, 13.0, hp=220),
        L(138981, 10.0, hp=350, mix=-6),
        level=0.4),
    "lines_whistle": loop(
        16, "thin wires singing in the wind",
        L(862594, 3.0, hp=600, lp=8000),
        L(664259, 6.0, hp=900, mix=-6),
        level=0.35),
    "ski_glide": loop(
        14, "skis on packed snow at speed",
        L(788587, 1.5, hp=90, lp=11000),
        L(667729, 70.0, hp=150, lp=6000, mix=-10),
        level=0.4),
    "ski_carve": loop(
        12, "hard carved edge; real turns joined into one long carve",
        L(567839, pieces=CARVE_TURNS, hp=350, cross=0.6, level=0.85, window=0.4),
        L(262256, 8.0, hp=2500, mix=-13, level=0.5),
        level=0.6, overlap=1.5),
    "ski_powder": loop(
        12, "soft powder under the skis",
        L(667729, 89.0, hp=50, lp=6000),
        L(788588, 7.0, hp=60, lp=5000, mix=-4),
        level=0.45),
    "ski_wood": loop(
        12, "skis sliding on boards and shingles",
        L(403653, pieces=WOOD_SLIDES, hp=90, lp=9000, cross=0.35),
        level=0.6, overlap=1.5),
    "cable_grind": loop(
        12, "pulley running on a steel cable",
        L(504173, pieces=CABLE_RUNS, hp=150, cross=0.6),
        L(38642, 3.0, hp=80, lp=3000, mix=-13),
        L(675467, pieces=METAL_SCRAPES, hp=1800, cross=0.3, mix=-11, level=0.5),
        level=0.5, overlap=1.5),
    "ice_glide": loop(
        13, "blades gliding and striding on natural lake ice",
        L(262256, 17.0, hp=160, denoise=0.3, level=0.8, window=0.4),
        L(570990, 41.0, hp=900, mix=-12),
        level=0.8),
    "chairlift_hum": loop(
        14, "lift motor, rope and sheaves",
        L(556145, 2.8, hp=40),
        L(533014, 14.0, hp=40, lp=2500, mix=-6),
        level=0.4),
    "town_life": loop(
        19, "warm evening room heard through walls; low-passed so that no word can be made out",
        L(325558, 12.0, hp=120, lp=1500, spread=21.0, ir=465296, wet=0.6),
        L(326313, 0.5, hp=120, lp=750, mix=-3, spread=12.0, ir=465296, wet=0.7),
        L(72848, 4.0, hp=1800, lp=4200, mix=-15, spread=9.0),
        channels=2, overlap=2.5, level=0.5),
    "forest_night": loop(
        19, "cold quiet winter forest, a light wind in bare trees",
        L(457534, 68.0, hp=60, spread=47.0),
        channels=2, overlap=2.5, level=0.3),
    "tunnel_air": loop(
        16, "roar and whistle of air inside a tunnel",
        L(454356, 18.0, hp=30, spread=17.0),
        L(215168, 6.0, hp=80, mix=-7, spread=18.0),
        channels=2, overlap=2.5, level=0.3),
    "cloud_hush": loop(
        14, "almost nothing: soft close air",
        L(844818, 8.0, hp=40, spread=9.0),
        L(465691, 2.0, hp=60, mix=-6, spread=19.0),
        channels=2, overlap=2.5, level=0.3),
}



def shot(target, note, *variants, channels=1, **kw):
    return {"target": target, "channels": channels, "note": note,
            "variants": [v if isinstance(v, list) else [v] for v in variants], **kw}


def T(sid, at, length, **kw):
    return {"id": sid, "at": at, "len": length, **kw}


SHOTS = {
    "whoosh_near": shot(
        -16, "something large passing very close",
        T(316658, 0.13, 2.4, hp=40, out=0.9),
        T(74917, 0.21, 2.4, hp=40, out=0.9),
        [T(414422, 0.02, 0.8, rate=0.7), T(160757, 0.0, 1.5, rate=0.85, mix=-6, delay=0.02, out=0.6)],
        [T(269283, 0.0, 0.6, rate=0.75), T(523230, 0.02, 0.8, rate=0.6, mix=-5, delay=0.04)],
        [T(473583, 0.07, 0.5, rate=0.75), T(316658, 2.71, 1.9, rate=1.15, mix=-6, delay=0.05, out=0.8)]),
    "whoosh_tree": shot(
        -18, "branches sweeping past",
        [T(254866, 3.8, 0.4, rate=0.65), T(116136, 4.0, 0.9, hp=1200, mix=-12, delay=0.08, **{"in": 0.05})],
        [T(745216, 11.02, 0.85, rate=0.82), T(347557, 2.0, 0.9, hp=700, mix=-12, delay=0.06, **{"in": 0.05})],
        [T(85581, 0.05, 0.7), T(414422, 0.02, 0.7, rate=0.8, mix=-8)],
        [T(254866, 6.65, 0.9, rate=0.8), T(745216, 13.75, 0.7, mix=-4, delay=0.11)],
        [T(745216, 17.45, 0.9, rate=0.7), T(85581, 0.05, 0.7, rate=0.85, mix=-6, delay=0.12)]),
    "wing_snap": shot(
        -16, "fabric snapping open under load",
        T(620310, 0.34, 0.95),
        T(620310, 2.29, 1.1),
        [T(393056, 0.65, 0.45, rate=0.8), T(428337, 0.13, 0.5, rate=0.85, mix=-3)],
        [T(428337, 0.13, 0.5), T(620310, 0.34, 0.9, rate=1.15, mix=-4)],
        T(596522, 0.02, 1.1, out=0.5), hit=True),
    "wing_collapse": shot(
        -17, "fabric folding and crumpling",
        [T(319986, 0.71, 1.8, hp=60, out=0.7), T(138978, 9.32, 1.6, mix=-7, delay=0.2, out=0.8)],
        [T(72853, 0.13, 0.85), T(870601, 0.74, 1.9, mix=-5, delay=0.28, out=0.9)],
        [T(138978, 22.5, 1.9, rate=0.9, out=0.9), T(428336, 0.07, 0.6, rate=0.75, mix=-4)],
        [T(870601, 3.69, 2.0, out=0.9), T(319986, 0.71, 1.1, rate=0.85, mix=-5)]),
    "wing_inflate": shot(
        -18, "a large wing filling with air",
        T(465605, 1.16, 2.5, hp=60, out=0.9, **{"in": 0.12}),
        [T(596522, 3.15, 2.4, hp=60, out=0.8, **{"in": 0.25}), T(620310, 2.29, 1.0, mix=-6, delay=1.2)],
        [T(791964, 0.12, 2.5, hp=60, out=0.8, **{"in": 0.1}), T(72853, 0.13, 0.85, mix=-3, delay=0.85)],
        [T(791964, 7.79, 2.3, hp=60, out=0.8, **{"in": 0.1}), T(428337, 0.13, 0.55, rate=0.8, mix=-4, delay=1.0)]),
    "roll_air": shot(
        -20, "body and fabric turning over",
        T(161415, 0.46, 1.2, rate=0.85, out=0.4),
        T(350553, 15.55, 1.9, hp=80, out=0.6),
        [T(391448, 0.55, 1.05), T(556758, 0.86, 1.6, mix=-7, delay=0.1, out=0.6)],
        [T(425856, 1.39, 0.75, rate=0.75), T(161415, 0.46, 1.0, mix=-5, delay=0.3)],
        T(556758, 0.86, 1.7, hp=80, out=0.6, denoise=0.6)),
    "land_soft": shot(
        -18, "skis landing in soft snow",
        T(160604, 0.58, 0.55, hp=35),
        T(160603, 0.54, 0.65, hp=35),
        T(845987, 5.23, 0.66, hp=35),
        [T(768596, 0.0, 0.86, hp=35), T(637821, 0.0, 0.53, rate=0.8, mix=-7)],
        T(452114, 39.85, 0.75, hp=35),
        onset_db=20),
    "land_hard": shot(
        -14, "heavy landing",
        [T(675895, 5.02, 0.7, hp=30), T(160604, 0.33, 0.75, rate=0.8, mix=-3)],
        [T(675895, 16.59, 0.7, hp=30), T(845987, 5.23, 0.7, rate=0.82, mix=-2)],
        [T(675895, 22.41, 0.6, hp=30), T(637821, 0.0, 0.6, rate=0.7, mix=-3), T(160603, 0.54, 0.6, mix=-7)],
        [T(590116, 42.81, 0.75, rate=0.85, hp=30), T(452114, 9.05, 0.6, rate=0.7, mix=-4)],
        onset_db=20),
    "pop": shot(
        -20, "skis unweighting with a kick of snow",
        T(268858, 8.55, 0.47, hp=90),
        T(268858, 19.28, 0.5, hp=90),
        T(94368, 0.0, 0.8, hp=90),
        [T(369778, 0.06, 0.37, hp=90), T(94368, 2.69, 0.8, hp=200, mix=-6, delay=0.04)],
        T(268858, 13.89, 0.5, hp=90),
        onset_db=20, hit=True),
    "carve_burst": shot(
        -18, "spray of snow off a hard turn",
        T(567839, 34.0, 1.7, hp=250, out=0.6, **{"in": 0.02}),
        T(567839, 44.2, 1.4, hp=250, out=0.5, **{"in": 0.02}),
        [T(567839, 55.2, 1.4, hp=250, out=0.5, **{"in": 0.02}), T(171399, 0.0, 1.6, hp=600, mix=-10)],
        [T(262256, 5.42, 1.6, hp=600, out=0.6), T(567839, 29.6, 1.2, hp=500, mix=-4, delay=0.05)],
        T(567839, 65.8, 1.2, hp=250, out=0.45, **{"in": 0.02}),
        tail_db=40),
    "branch_brush": shot(
        -22, "soft snow dropping from a branch",
        T(379213, 6.08, 1.8, hp=150, denoise=1.0, out=0.6),
        [T(452116, 2.6, 1.0, hp=200, out=0.4), T(379213, 0.47, 1.6, hp=300, denoise=1.0, mix=-6, delay=0.2)],
        tail_db=36),
    "snow_fall": shot(
        -17, "a slab of snow sliding off a roof",
        [T(251512, 36.16, 4.2, hp=30, denoise=0.6, out=1.2), T(162674, 0.47, 4.0, mix=-5, delay=0.1, out=1.5)],
        [T(251512, 37.4, 4.2, rate=0.88, hp=50, denoise=0.6, out=1.2), T(162674, 0.47, 4.0, mix=-9, delay=0.3, out=1.5)]),
    "cable_catch": shot(
        -18, "metal clacking onto the cable",
        [T(85555, 7.07, 0.45, hp=150), T(72509, 2.68, 0.25, mix=-4)],
        T(85555, 1.72, 0.9, hp=150, out=0.3),
        [T(72509, 4.17, 0.45, hp=150), T(85555, 4.25, 0.8, hp=300, mix=-9, delay=0.01)],
        [T(216426, 1.24, 0.3, hp=150, rate=0.85), T(397595, 13.31, 0.45, rate=0.8, mix=-4)]),
    "wall_touch": shot(
        -19, "ski knocking and scraping timber",
        [T(345679, 0.0, 0.5, hp=60), T(485324, 0.14, 0.7, hp=200, mix=-9, delay=0.03)],
        T(857862, 3.79, 1.0, hp=60),
        [T(857862, 11.5, 0.8, hp=60), T(485324, 2.56, 0.8, hp=200, mix=-9, delay=0.04)]),
    "window_wake": shot(
        -24, "tiny lamp switch with a glass ting",
        [T(637662, 0.4, 0.29, hp=200), T(390735, 0.14, 0.6, rate=1.3, hp=1500, mix=-10, delay=0.02)],
        [T(184567, 0.07, 0.65, hp=200), T(390735, 0.14, 0.6, rate=1.55, hp=1500, mix=-12, delay=0.05)],
        [T(497021, 3.77, 0.16, hp=200), T(390735, 0.14, 0.6, rate=1.12, hp=1500, mix=-11, delay=0.03)],
        tail_db=42),
    "lamp_wake": shot(
        -21, "a lantern catching with a soft breath of flame",
        [T(614945, 1.6, 2.5, hp=60, out=0.9), T(260555, 0.0, 1.8, mix=-6, delay=0.35, out=0.8)],
        [T(212458, 11.9, 2.2, hp=80, out=0.8), T(260555, 0.0, 1.8, rate=0.85, mix=-7, delay=0.25, out=0.8)],
        [T(394406, 0.18, 0.8, hp=80), T(260555, 0.0, 2.0, rate=0.8, mix=-3, delay=0.3, out=0.9)],
        [T(67258, 4.31, 1.3, hp=80), T(186374, 1.33, 0.56, mix=-7, delay=0.35), T(260555, 0.0, 1.8, mix=-8, delay=0.4)]),
    "chair_wake": shot(
        -20, "relay click, then the lift motor taking up",
        [T(384701, 0.04, 0.55), T(406891, 4.0, 3.4, hp=35, mix=-5, delay=0.22, out=1.2, **{"in": 0.3})],
        [T(112844, 1.47, 0.4), T(742725, 1.64, 3.4, hp=35, mix=-4, delay=0.18, out=1.2, **{"in": 0.15})],
        [T(479418, 6.49, 0.5), T(384701, 0.04, 0.55, mix=-4, delay=0.16),
         T(406891, 9.0, 3.2, hp=35, mix=-5, delay=0.35, out=1.2, **{"in": 0.35})]),
    "bell_toll": shot(
        -16, "one stroke of one church bell; _1 near, _2 across the village, _3 up the valley",
        T(852491, 0.47, 14.0, calm=10000, hp=70, denoise=0.5, out=5.0),
        T(852491, 0.47, 14.0, calm=10000, hp=60, rate=0.995, ir=585739, wet=0.3, out=5.0),
        T(852491, 0.47, 14.0, calm=10000, hp=60, rate=1.006, ir=585739, wet=0.5, out=5.0),
        channels=2, fade_out=2.0, tail_db=46),
    "crash_snow": shot(
        -15, "a tumble into deep snow",
        T(262024, 1.36, 2.2, hp=35, out=0.6),
        T(262024, 4.58, 3.9, hp=35, out=0.8),
        [T(262024, 11.34, 2.8, hp=35, out=0.7), T(452114, 22.48, 2.2, mix=-9, delay=0.1)],
        [T(160604, 0.33, 0.75, hp=35), T(262024, 8.81, 1.9, hp=35, mix=-1, delay=0.12, out=0.6)],
        onset_db=20, hit=True),
    "whiteout": shot(
        -17, "a soft rush that empties into silence",
        [T(505273, 104.0, 8.5, hp=60, out=6.0, **{"in": 2.2}), T(163609, 28.0, 8.5, mix=-5, out=5.5, **{"in": 1.5})],
        [T(17620, 0.36, 8.0, hp=40, out=5.5, **{"in": 1.2}), T(416483, 0.85, 8.0, hp=60, mix=-7, out=5.0)],
        channels=2, fade_out=1.5, onset_db=26, tail_db=46),
    "ice_crack": shot(
        -17, "lake ice booming and ringing",
        [T(737896, 23.3, 5.5, hp=30, out=1.5), T(724415, 20.0, 5.5, hp=300, mix=-10, out=2.5, **{"in": 0.8})],
        [T(737896, 52.3, 3.4, hp=30, out=1.2),
         T(724415, 34.0, 5.0, hp=300, mix=-10, delay=0.5, out=2.5, **{"in": 1.0})],
        [T(91903, 5.0, 3.0, hp=40, out=1.0), T(737896, 52.3, 3.4, hp=30, mix=-4, delay=1.6, out=1.2)],
        channels=2, fade_out=1.0),
    "chough": shot(
        -22, "alpine choughs calling",
        T(381568, 11.72, 1.05, hp=800, denoise=0.8),
        T(381568, 21.97, 0.82, hp=800, denoise=0.8),
        T(381568, 18.75, 1.5, hp=800, denoise=0.8),
        T(381568, 16.76, 1.5, hp=800, denoise=0.8),
        T(51026, 24.78, 1.65, hp=800, denoise=0.8),
        onset_db=20, tail_db=32),
    "ui_move": shot(
        -25.2, "tiny wooden tick",
        T(487587, 5.08, 0.2, hp=200),
        T(487587, 2.79, 0.19, hp=200),
        T(565027, 1.79, 0.2, hp=200),
        T(565027, 2.28, 0.2, hp=200),
        T(565027, 1.41, 0.2, hp=200),
        tail_db=40, fade_out=0.04),
    "ui_select": shot(
        -24, "small warm wooden click",
        T(547414, 0.12, 0.38, hp=90),
        T(630492, 0.0, 0.5, hp=90),
        T(547414, 0.12, 0.45, hp=90, rate=0.85),
        tail_db=40, fade_out=0.06),
    "ui_back": shot(
        -25, "paper and card",
        T(240776, 0.0, 0.55, hp=200),
        T(144110, 0.99, 0.7, hp=200, denoise=0.5),
        T(817580, 0.08, 0.3, hp=200, denoise=0.5),
        onset_db=20, tail_db=36, fade_out=0.06, hit=True),
    "heartbeat": shot(
        -22, "one soft low double beat",
        T(108841, 37.72, 0.9, hp=20, lp=900),
        T(62912, 1.49, 0.9, hp=20, lp=900),
        T(362374, 9.92, 0.9, hp=20, lp=900),
        onset_db=16, tail_db=34),
}
