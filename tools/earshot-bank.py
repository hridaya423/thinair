from pathlib import Path
import json
import sys
import time
import urllib.request

import numpy as np
import soundfile as sf
from scipy import signal

root = Path(__file__).resolve().parents[1]
out = root / 'public/audio/sfx'
cache = Path(sys.argv[1])
cache.mkdir(parents=True, exist_ok=True)
sources = {640591: 4897512, 554907: 9250976, 567267: 887696, 354104: 6544544, 162674: 623488}
sr = 48000
bank = {}


def read(name):
    if name in sources:
        path = cache / f'{name}.ogg'
        if not path.exists():
            url = f'https://cdn.freesound.org/previews/{name // 1000}/{name}_{sources[name]}-hq.ogg'
            urllib.request.urlretrieve(url, path)
            time.sleep(1)
    else:
        path = out / f'{name}.ogg'
    x, rate = sf.read(path, always_2d=True)
    return signal.resample_poly(x.mean(1), sr, rate)


def cut(x, start, seconds, rate=1, hp=40, lp=16000, attack=.002, release=.05):
    a = round(start * sr)
    y = signal.resample_poly(x[a:a+round(seconds*rate*sr)], 100, round(rate*100))[:round(seconds*sr)]
    y = signal.sosfilt(signal.butter(2, [hp, lp], 'bandpass', fs=sr, output='sos'), y)
    t = np.arange(len(y)) / sr
    y *= np.minimum(1, t / attack) * np.minimum(1, t[::-1] / release)
    return y / max(abs(y))


def save(name, x, rms=.18, loop=False):
    entry = bank.setdefault(name, {'files': [], 'loop': loop})
    file = name + ('' if loop else f'_{len(entry["files"])+1}') + '.ogg'
    entry['files'].append(file)
    h = sr // 100
    env = (x[:len(x)//h*h].reshape(-1, h)**2).mean(1)
    peak = np.sqrt(np.convolve(env, np.ones(5) / 5).max())
    x *= min(rms / peak, .76 / abs(x).max())
    with sf.SoundFile(out / file, 'w', sr, 1, subtype='VORBIS') as stream:
        for i in range(0, len(x), 8192):
            stream.write(x[i:i+8192])


pipe = read(640591)
for t in [.884, 3.252, 6.129, 3.391, 6.264, 1.009]:
    save('pole', cut(pipe, t, .089, 1.12, 155, 11900, .001, .043), .24)

breath = read(554907)
for t in [.46, 1.46, 2.48, 3.53, 4.54]:
    save('exhale', cut(breath, t, .51, 1, 135, 7800, .03, .11), .19)

for kind, times in [('near', [.485, .755, .33, .05, .17]), ('tree', [.065, .035, .18, .155, .195])]:
    for i, t in enumerate(times):
        x = read(f'whoosh_{kind}_{i+1}')
        save('rush' if kind == 'near' else 'twig', cut(x, t - .023, .39, 1, 65, 11800, .004, .26), .24)

for i, t in enumerate([.505, .485, .01, .105, .105]):
    save('whip', cut(read(f'wing_snap_{i+1}'), max(0, t - .009), .12, 1.23, 600, 12500, .001, .084), .15)

wood = read(354104)
rocks = read(162674)
for i, t in enumerate([.082, .591, .693, .853, 1.338, 2.341]):
    crack = cut(wood, t, .48, .43, 50, 7400, .001, .21)
    chips = cut(rocks, [.54, .86, 1.303, 1.556, 2.165, 2.367][i], .48, .69, 85, 4600)
    save('break', crack + chips * .55, .23)

slide = np.concatenate([cut(rocks, .72, 3.8, rate, 38, 8200, .15, .15) for rate in [.64, .82, .57]])
snow = np.concatenate([read(f'snow_fall_{i}') for i in (1, 2)])
snow = signal.resample(snow, len(slide))
slide = slide + .67 * np.roll(snow, sr) + .45 * np.roll(slide, sr * 2)
h = sr // 10
level = np.sqrt((slide.reshape(-1, h)**2).mean(1))
slide /= .03 + np.interp(np.arange(len(slide)), np.arange(len(level)) * h + h/2, level)
a = np.linspace(0, np.pi / 2, h)
slide[:h] = slide[:h] * np.sin(a) + slide[-h:] * np.cos(a)
save('slide', slide[:-h], .14, True)

save('breath', cut(read(567267), 2.59, 1.01, 1.18, 120, 5700, .09, .32), .14)
for i in range(4):
    flakes = cut(read('branch_brush_' + str(1 + i % 2)), .08 + i * .19, .39, 1.21, 3700, 14500, .03, .23)
    glass = cut(read('window_wake_' + str(1 + i % 3)), .047, .18, 1.5, 3900, 12300, .02, .11)
    flakes[:len(glass)] += .25 * glass
    save('frost', flakes, .067)

(out / 'race.json').write_text(json.dumps(bank, indent=1) + '\n', encoding='utf8')
