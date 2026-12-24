import heapq
import math
import random
import sys
from pathlib import Path
import cv2 as cv
import numpy as np
from PIL import Image

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
import measure as M

out = here.parents[2] / '.cache/front'
w, h = 4096, 1792
PX = w / 203.6
STEP = 2.6
SPEED = (1, .47, .4)
GAP = (6.4, 5.2)
random.seed(918)
rng = np.random.default_rng(5742)
U = random.uniform
(out/'ice').mkdir(parents=True, exist_ok=True)
mask = np.zeros((h, w), np.uint8)
edge = (M.glass_uv(*M.outline(4096).T) * (w, -h) + (0, h)).astype(np.float32)
cv.fillPoly(mask, [edge.astype(np.int32)], 1)
dist = cv.distanceTransform(mask, cv.DIST_L2, 5)


def field(n):
    return cv.resize(rng.standard_normal((n, n*2), dtype=np.float32), (w, h), interpolation=cv.INTER_CUBIC)


def blur(a, s):
    return cv.GaussianBlur(a, (0, 0), s)


def norm(a):
    return np.clip(a, 0, 1)


wet = field(7)*.6 + field(19)*.4
held = np.zeros((h, w), np.int32)
veins = np.zeros((h, w), np.uint8)
times = np.full((h, w), 9999, np.float32)
tips = []
born = 0


def sprout(t, x, y, a, level, parent, end, curl):
    global born
    born += 1
    heapq.heappush(tips, (t, born, x, y, a, level, parent, end, curl, U(1, GAP[min(level, 1)]), 0))


for i in range(430):
    k = int((i*.61803399 + U(-.01, .01)) % 1 * len(edge)) % len(edge)
    x, y = edge[k]
    dx, dy = edge[(k+9) % len(edge)] - edge[k-9]
    x, y = np.clip([x, y], 3, (w-4, h-4))
    lush = math.exp(.75*float(wet[int(y), int(x)]))
    life = PX * (U(13, 30) if i < 64 else U(5, 14) if i < 190 else U(1.2, 6)) * lush
    a = math.atan2(dx, -dy) + random.gauss(0, .42)
    if mask[int(np.clip(y+math.sin(a)*12, 0, h-1)), int(np.clip(x+math.cos(a)*12, 0, w-1))] == 0:
        a += math.pi
    sprout(U(0, 60), float(x), float(y), a, 0, 0, min(life, PX*34), random.gauss(0, .0011))
while tips:
    t, me, x, y, a, level, parent, end, curl, fork, count = heapq.heappop(tips)
    if end <= 0:
        continue
    a += curl*STEP + random.gauss(0, .011 if level == 0 else .024)
    nx, ny = x+STEP*math.cos(a), y+STEP*math.sin(a)
    ix, iy = int(nx+math.cos(a)*1.6), int(ny+math.sin(a)*1.6)
    if not (1 <= ix < w-1 and 1 <= iy < h-1):
        continue
    other = held[iy, ix]
    if other and other != me and (other != parent or count > 2):
        continue
    p, q = (int(x*16), int(y*16)), (int(nx*16), int(ny*16))
    left = min(1, end/(PX*(7, 2.2, .9)[level]))
    width = max(1, round((1.2+3.1*left, 1+1.3*left, 1)[level]))
    tone = (165+60*left, 100+85*left, 80+60*left)[level]*U(.86, 1)
    cv.line(veins, p, q, min(255, tone), width, cv.LINE_AA, 4)
    cv.line(times, p, q, t, 1, 0, 4)
    cv.line(held, p, q, me, 1, 0, 4)
    fork -= STEP
    if fork <= 0 and level < 2:
        fork = GAP[level]*U(.8, 1.25)
        for side in (-1, 1):
            if U(0, 1) < (.95, .5)[level]:
                sprout(t+1, nx, ny, a+side*(1.0+random.gauss(0, .035)), level+1, me, end*(.5, .4)[level]*U(.75, 1), -side*curl*.5+side*U(-.004, .0005))
    heapq.heappush(tips, (t+STEP/SPEED[level], me, nx, ny, a, level, parent, end-STEP, curl, fork, count+1))

grains = np.zeros((h, w), np.uint8)
for i in range(52000):
    x, y = edge[random.randrange(len(edge))]
    reach = random.expovariate(1/(PX*.85))
    a = U(0, 6.28)
    x, y = x+math.cos(a)*reach, y+math.sin(a)*reach
    a, long = U(0, 6.28), U(1.5, 7)
    cv.line(grains, (int(x*16), int(y*16)), (int((x+long*math.cos(a))*16), int((y+long*math.sin(a))*16)), U(90, 255), random.choice((1, 1, 2, 3)), cv.LINE_AA, 4)

fine = field(475)
cloud = .24*field(17)+.15*field(54)+.09*field(143)+.07*fine
ice = veins.astype('f')/255
grit = grains.astype('f')/255
near = np.exp(-dist/(PX*1.5))
sheet = blur((ice > .2).astype('f'), 9)
height = norm(.88*ice + .2*blur(ice, 2.2) + (.1+.34*sheet)*norm(.55+cloud) * norm(sheet*2.2) + grit*.72*near**.5 + near*.34*norm(.8+cloud) + .035*fine*sheet)
gap, nearest = cv.distanceTransformWithLabels((times == 9999).astype('uint8'), cv.DIST_L2, 5, labelType=cv.DIST_LABEL_PIXEL)
growth = times[times != 9999][nearest-1] + gap*1.3
scale = 3072/w
t = scale*(.7*dist + .13*blur(growth, 6) + .17*blur(growth, 20)) - 32*cloud - 22*ice + 16*wet
t = norm((t+24)/(t[mask > 0].max()+24))
dy, dx = np.gradient(blur(height, .8))
rgba = np.dstack([t, height, norm(.5-dx*1.5), norm(.5+dy*1.5)])
im = Image.fromarray(np.rint(255*rgba).astype('uint8'))
im.getchannel('G').save(out/'ice/ferns.png')
im.save(out/'ice/flowers.webp', quality=84, method=4, alpha_quality=50)
(out/'ice/flowers.webp').replace(out/'flowers.webp')
print(born, (out/'flowers.webp').stat().st_size)
