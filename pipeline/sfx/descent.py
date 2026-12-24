import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import ndimage, signal

from paths import REPO, WORK, RATE

ROOT = REPO / '.cache/audio/v12'
TAKES = ROOT / 'takes'
BEFORE = ROOT / 'before/public/audio/sfx'
OUT = ROOT / 'bank'
OUT.mkdir(exist_ok=True)
bank = json.loads((BEFORE / 'race.json').read_text())
sfx = json.loads((BEFORE / 'sfx.json').read_text())
used = {}


def cut(name, t, d, stereo=False):
    if isinstance(name, int):
        path = WORK / 'v2' / f'{name}.ogg'
    elif (TAKES / f'{name}.wav').exists():
        path = TAKES / f'{name}.wav'
    else:
        path = BEFORE / f'{name}.ogg'
    with sf.SoundFile(path) as f:
        f.seek(round(f.samplerate*t))
        x = f.read(round(f.samplerate*d), always_2d=True)
        if f.samplerate != RATE:
            x = signal.resample_poly(x, RATE, f.samplerate, axis=0)
    assert len(x) >= round(RATE*d)
    return x[:round(RATE*d)] if stereo else x[:round(RATE*d)].mean(1)


def filter_band(x, low, high):
    return signal.sosfilt(signal.butter(2, [low, high], fs=RATE, btype='bandpass', output='sos'), x, axis=0)


def level(x, target, amount=.6):
    power = x*x if x.ndim == 1 else np.mean(x*x, axis=1)
    env = np.sqrt(np.maximum(ndimage.uniform_filter1d(power, RATE//2), 1e-10))
    trim = np.clip(np.median(env)/env, .26, 3)**amount
    x = x*(trim if x.ndim == 1 else trim[:, None])
    return x * min(.76/np.max(abs(x)), target/np.sqrt(np.mean(x*x)))


def save(name, x, sources, loop=False):
    if loop:
        n = round(.86*RATE)
        a = np.linspace(0, np.pi/2, n)
        if x.ndim == 2:
            a = a[:, None]
        x[:n] = x[:n]*np.sin(a)+x[-n:]*np.cos(a)
        x = x[:-n]
        assert len(x) > 15*RATE
    channels = 1 if x.ndim == 1 else x.shape[1]
    dest = OUT / f'{name}.ogg'
    subprocess.run(['ffmpeg','-v','error','-y','-f','f32le','-ar',str(RATE),'-ac',str(channels),'-i','-',
                    '-c:a','libopus','-b:a','128k' if channels == 2 else '80k','-vbr','on',str(dest)],
                   input=x.astype('<f4').tobytes(), check=True)
    table = sfx if name in sfx else bank
    table[name] = dict(files=[dest.name],loop=loop)
    used[name] = sources


def layer(name, take, start, real, offset, body, edge, low, high, stereo=False):
    d = 16.8
    x = level(filter_band(cut(real, offset, d, stereo), low, high), edge, .77)
    if take:
        y = level(filter_band(cut(take, start, d, stereo), low, high), body, .79)
        x = x + y
    save(name, level(x, np.hypot(body,edge), .29), [take, real] if take else [real], True)


for i, speed in enumerate((40,80,120,160)):
    suffix = str(speed) if i else ''
    start = i*36+.65
    layer('track'+suffix, 'piste1' if not i else 'piste2', start, 'track', 1.33*i, .061, .064, 78, 7600)
    rail = 'piste2' if i == 1 else None
    layer('rail'+suffix, rail, start+18, 567839 if i == 2 else 'rail', 54 if i == 2 else i*2.2,
          .042 if rail else 0, .055 if rail else .069, 110, 8000)
    layer('ski_powder'+suffix, [None,None,'soft3','soft0'][i], start, 667729, 85+2*i, .04 if i > 1 else 0, .074, 78, 3400)
    layer('plume'+suffix, 'soft3' if i%2 else 'soft0', start+18, 'ski_powder', 1.51*i, .071, .033, 100, 3150)
    layer('ice_glide'+suffix, 'hard1' if i==2 else 'hard0', start, 'ice_glide', 2*i, .052, .026, 145, 7200)
    layer('steel'+suffix, 'hard1' if i else 'hard2', start+18, 'steel', 1.28*i, .061, .022, 240, 8400)
    layer(['stream','stream100','stream160','blast'][i], 'wind3' if i==2 else 'wind1', i*18+.6,
          'blast' if i==3 else 'stream', i*1.92, .072,.046,78,12900,True)


def shot(name, take, start, duration, peak, low=68, high=10500):
    x = filter_band(cut(take, start, duration),low,high)
    head = max(0,np.argmax(abs(x)>.09*max(abs(x)))-round(.004*RATE))
    x = x[head:]
    t = np.arange(len(x))/RATE
    x *= np.minimum(1,t/.003)*np.minimum(1,t[::-1]/min(.17,duration*.26))**2
    save(name, x*(peak/max(abs(x))), [take])


shot('inflate','sail0',.93,.62,.69)
shot('taut','sail3',3.16,.75,.64)
shot('luff','sail2',9.1,1.15,.52)
shot('fold','sail1',12.14,.94,.61)
shot('settle','leap2',.83,.74,.59)
shot('sink','leap3',7.93,.89,.52)
shot('fracture','slip0',.46,2.43,.67,38,5500)
shot('approach','slip0',4.11,3.88,.45,43,2300)
shot('torrent','slip1',8.28,5.4,.56,49,6800)
shot('overtake','pass0',.75,.59,.66)
shot('wingpass','pass3',3.57,.81,.74)
shot('rime','frost2',.38,1.48,.48)
shot('wipe','frost3',4.55,.61,.52)
shot('detent','frost1',6.62,1.92,.65)
for name,take,t in [('hut','places3',.5),('tunnel_air','places1',18.61),('street','places2',36.54),('shore','places1',72.4)]:
    x = level(filter_band(cut(take,t,16.8,True),85,9400),.066,.48)
    sources = [take]
    if name == 'tunnel_air':
        x += level(cut('tunnel_air',3,16.8,True),.024)
        sources.append('tunnel_air')
    save(name,x,sources,True)
for name,table in [('race',bank),('sfx',sfx),('sources',used)]:
    (OUT/f'{name}.json').write_text(json.dumps(table, indent=1)+'\n')
