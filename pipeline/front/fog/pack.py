from io import BytesIO
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

cache = Path('.cache/front/fog')
W, H = 2560, 1440
rng = np.random.default_rng(6118)
humidity = np.fromfile(cache/'plume.bin', '<f4').reshape(H, W)
drops = np.fromfile(cache/'drops.bin', '<f4').reshape(-1, 4)
paths = np.fromfile(cache/'paths.bin', '<f4').reshape(-1, 4)
beads = np.asarray(Image.open(cache/'caps.png'), dtype='f')
sky = np.asarray(Image.open(cache/'distant.png'), dtype='f')
sky = cv2.resize(cv2.GaussianBlur(sky, (0,0), 9), (W,H), interpolation=cv2.INTER_CUBIC)
y, x = np.mgrid[0:H, 0:W].astype('f')
x /= W
y /= H

def noise(size):
    n = rng.standard_normal((H//size+1, W//size+1), dtype='f')
    return cv2.resize(n, (W,H), interpolation=cv2.INTER_CUBIC)

def blur(a, radius):
    return cv2.GaussianBlur(a, (0, 0), radius)

def mix(a,b,t):
    return a+(b-a)*t[:, :, None]

run = np.zeros((H,W), dtype='f')
last = {}
for cx, cy, r, time in paths:
    tip = (round(cx),round(cy))
    age = float(np.exp((time-29)/23))
    prior = min(last.get(time-1, [tip]), key=lambda p: np.hypot(p[0]-cx,p[1]-cy))
    if np.hypot(prior[0]-cx,prior[1]-cy) > 2*r:
        prior = tip
    w = round(r*(.27+.46*age)*rng.uniform(.72,1.24))
    cv2.line(run, prior, tip, age, w)
    last.setdefault(time, []).append(tip)
runs = .65*blur(run,1.6)+.35*blur(run,6)
large = np.zeros_like(runs)
for cx, cy, r, speed in drops[drops[:, 2] > 2.6]:
    cv2.circle(large, (round(cx),round(cy)), round(r+1), float(min(1., (r-2.6)/5.)), -1)
large = blur(large, 1.1)
key = np.exp(-((x-.02)/.33)**2 - ((y+.08)/.56)**2)
haze = .115*noise(223)+.064*noise(104)+.039*noise(44)+.024*noise(16)+.012*noise(5)
depth = (.14 + 2.88*humidity**2.23 + .87*key + haze*.87).clip(.06, 4) * (1-.51*runs)
scatter = 1-np.exp(-depth)
shade = sky*.33 + [19, 36, 52]
mist = np.array([187, 206, 224], dtype='f') + (key*83 - y*11)[:, :, None]
film = mix(shade, mist, scatter)
grain = noise(1)*5.3 + noise(2)*2.1
film += (grain*(1-.65*runs))[:, :, None]
coverage = beads[:,:,3]/255
visibility = np.clip(.08+.51*(1-humidity)**1.5+.89*large,0,1)
light = beads[:,:,:3]
tint = film - np.array([122, 140, 160])
water = light * [1.21,1.16,1.09] - [17,22,23] + .58*tint + key[:,:,None]*[44,42,38]
rim = blur(coverage, 1.4) - blur(coverage, 3.6)
film -= (rim*31*visibility)[:, :, None]
film += (75*cv2.Sobel(runs,cv2.CV_32F,1,0,scale=.125))[:, :, None]
view = mix(film, water, coverage*visibility)
view = blur(view,.42).clip(0,255)
shade = np.exp(-((x-.13)/.46)**4 - ((y-.92)/.74)**4)
exposure = .51 + .45*key + .22*x**2 - .22*shade
shine = (view[:,:,1]/255)**4 * coverage * visibility * (1-shade)
view = view * exposure[:, :, None] * [.91,.98,1.04] + [1, 5, 10] + shine[:,:,None]*72
alpha = (1-.11*(1-scatter)**2-.34*runs*(1-large)-.17*large*coverage).clip(.25,1)
rgba = np.dstack((view.clip(0,255), np.rint(np.round(alpha*63)*(255/63)))).astype('uint8')
image = Image.fromarray(rgba)
image.convert('RGB').save(cache/'grade.jpg', quality=97)
for quality in (92, 90, 88, 84, 79, 72, 65, 60):
    buf = BytesIO()
    image.save(buf, 'WEBP', method=5, quality=quality)
    print(quality, buf.tell())
    if buf.tell() <= 700000:
        Path('public/front/fog.webp').write_bytes(buf.getvalue())
        break
else:
    raise ValueError('Fog outside size budget')
