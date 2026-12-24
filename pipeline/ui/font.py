import sys
from pathlib import Path

from fontTools.subset import Options, Subsetter
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

OUT = Path('public/fonts')
FACES = {'regular': dict(wght=470, wdth=100, opsz=14), 'bold': dict(wght=780, wdth=96, opsz=36)}
TEXT = [*range(0x20, 0x7F), *range(0xA0, 0x180), 0x2013, 0x2018, 0x2019, 0x201C, 0x201D, 0x2026, 0x2039, 0x203A, 0x2190, 0x2191, 0x2192, 0x2193, 0x2212]
STEM = (28, 250)
BAR = 620
AXE = {'stem': 0.17, 'bar': 0.035}
MOST = 24


def swing(name):
    seed = 7
    for c in name:
        seed = (seed * 31 + ord(c)) % 9973
    return 1 if seed % 2 else -1


def cut(glyph, name, glyf):
    if glyph.isComposite() or not glyph.numberOfContours:
        return
    points, ends, flags = glyph.getCoordinates(glyf)
    side = swing(name)
    start = 0
    moves = {}
    for end in ends:
        ring = list(range(start, end + 1))
        start = end + 1
        for k, a in enumerate(ring):
            b = ring[(k + 1) % len(ring)]
            if not (flags[a] & 1 and flags[b] & 1):
                continue
            (ax, ay), (bx, by) = points[a], points[b]
            width = abs(bx - ax)
            if abs(by - ay) > 2 or not STEM[0] <= width <= BAR:
                continue
            before, after = points[ring[k - 1]][1], points[ring[(k + 2) % len(ring)]][1]
            up = 1 if before < ay - 8 and after < by - 8 else -1 if before > ay + 8 and after > by + 8 else 0
            if not up:
                continue
            lift = min(MOST, width * (AXE['stem'] if width <= STEM[1] else AXE['bar']))
            lean = side * up * (1 if ay > 250 else -1)
            for at, x, mate in ((a, ax, bx), (b, bx, ax)):
                moves[at] = lift * lean * (0.5 if x > mate else -0.5)
    for at, move in moves.items():
        x, y = glyph.coordinates[at]
        glyph.coordinates[at] = (x, round(y + move))
    glyph.recalcBounds(glyf)


def level(font):
    cmap = font.getBestCmap()
    order = set(font.getGlyphOrder())
    for table in font['cmap'].tables:
        for code in range(0x30, 0x3A):
            name = cmap[code] + '.tf'
            if code in table.cmap and name in order:
                table.cmap[code] = name


source = sys.argv[1]
for face, axes in FACES.items():
    font = instantiateVariableFont(TTFont(source), axes)
    level(font)
    options = Options()
    options.layout_features = ['kern', 'ccmp', 'mark', 'mkmk', 'case', 'zero']
    options.name_IDs = [0, 1, 2, 3, 4, 5, 6, 13, 14]
    options.notdef_outline = True
    options.hinting = False
    tool = Subsetter(options)
    tool.populate(unicodes=TEXT)
    tool.subset(font)
    glyf = font['glyf']
    for name in font.getGlyphOrder():
        cut(glyf[name], name, glyf)
    for record in font['name'].names:
        if record.nameID in (1, 3, 4, 6):
            record.string = {1: 'Thin Air', 3: f'Thin Air {face}', 4: f'Thin Air {face}', 6: f'ThinAir-{face}'}[record.nameID]
        if record.nameID == 0:
            record.string = f'{record.toUnicode()}. Cut for Thin Air in 2026.'
    font.flavor = 'woff2'
    font.save(OUT / f'thinair-{face}.woff2')
    print(face, (OUT / f'thinair-{face}.woff2').stat().st_size, sorted(n for n in font.getGlyphOrder() if 'zero' in n))
