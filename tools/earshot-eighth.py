import json
import math
import sys
from pathlib import Path
import numpy as np
import soundfile as sf

root = Path('.cache/audio')
out = root/'v8'
out.mkdir(exist_ok=True)

def event(kind, label):
    return dict(type='ride', event=dict(type=kind, label=label, value=16, side=.44))

def surfaces():
    base = json.loads((root/'v7/fast.json').read_text())[0]
    test = []
    touches = ['tree', 'pole', 'cable', 'ice', 'stone', 'net', 'wall']
    falls = ['wall', 'wall', 'wall', 'wall', 'tree', 'cable', 'snow', 'ice']
    for i in range(60*37):
        t = i / 60
        f = dict(base, s=2700, mode='air', speed=10, events=[], t=t)
        if not i:
            f['events'] = [dict(type='count', n=0)]
        if t < 12:
            f.update(mode='snow', s=2300+t*31, speed=32, steer=.76*math.sin(t*3),
                     slip=.64*math.sin(t*1.8), hard=1 if t < 6 else .65 if t < 9 else .12)
        elif t < 18:
            f.update(mode='wall', s=2800+t*30, side=1, speed=35, gap=.3)
        elif t < 25:
            if i % 60 == 15:
                f['events'] = [event('glance', touches[int(t)-18])]
        elif i % 90 == 75:
            f['events'] = [event('crash', falls[int((t-25)/1.5)])]
        test.append(f)
    (out/'materials.json').write_text(json.dumps(test))

def compare():
    pairs = []
    for name, a, b in [('fast', 8, 12.4), ('fast', 32, 38), ('fast', 45, 51),
                       ('slow', 53, 59), ('fast', 58, 64), ('fast', 68, 73), ('slow', 104, 114)]:
        for folder in [root/'v7', out]:
            with sf.SoundFile(folder/name/'race.wav') as f:
                rate = f.samplerate
                f.seek(round(a*rate))
                x = f.read(round((b-a)*rate))
            fade = np.linspace(0,1,720)[:,None]
            x[:720] *= fade
            x[-720:] *= fade[::-1]
            pairs.extend([x,np.zeros((rate//2,2))])
    sf.write(out/'comparison.wav', np.vstack(pairs), rate, subtype='PCM_24')
    for name in ['fast', 'slow']:
        path = out/name
        cuts = json.loads((path/'race-cuts.json').read_text())
        frames = json.loads((path/'race.json').read_text())
        rim = next(c for c in cuts if c['part']=='birds')
        drop = next(c for c in cuts if c['part']=='dive')
        fracture = next(f['t'] for f in frames if f['fear'] > 0)
        quiet = fracture - rim['at'] - rim['fade']
        print(name, 'rim', rim['at'], 'quiet', quiet, 'fracture', fracture, 'dive', drop['at'])
        assert quiet >= 2 and drop['at'] == drop['request']

if 'trace' in sys.argv:
    surfaces()
else:
    compare()
