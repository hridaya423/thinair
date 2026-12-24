import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
from earshot import api
from scipy import signal


def stats(name, x):
    r = api.measure(x, light=True)
    if name in ['cues', 'race', 'long']:
        assert r['true_peak_dbtp'] <= -1 and r['clipped_samples'] == 0, r
    print(name, {k: r.get(k) for k in ['lufs', 'true_peak_dbtp', 'lra_lu', 'short_term_max_lufs', 'clipped_samples', 'bands_db']}, flush=True)


def db(x):
    return round(float(10 * np.log10(np.mean(x ** 2) + 1e-14)), 1)


def review(path):
    x, rate = sf.read(path.with_suffix('.wav'), dtype='float32', always_2d=True)
    frames = json.loads(path.with_suffix('.json').read_text())
    part = lambda a, b: x[round(a*rate):round(b*rate)]
    stats(path.name, x)
    if path.name == 'cues':
        for f in frames:
            t = f['t']
            y = part(t, t + .16)
            onset = np.where(np.max(abs(y), axis=1) > .003)[0]
            if f['type'] == 'near' and f['gap'] >= 1.2:
                assert not len(onset), f
                continue
            assert len(onset) and onset[0] < .02 * rate, f
            assert db(part(t-.05, t)) < -80, f
            print(f['type'], f.get('gap', ''), 'ms', round(onset[0]*1000/rate, 1) if len(onset) else 'absent',
                  'L/R', db(y[:, 0]), db(y[:, 1]), 'before', db(part(t-.05, t)))
        return
    finish = next(f['t'] for f in frames if f['finish'])
    white = next(f['t'] for f in frames if f['t'] > finish+1 and f['buried'] >= .76)
    clear = next(f['t'] for f in frames if f['t'] > white and f['buried'] < .36)
    assert db(part(white+.12, white+.36)) < -70 and db(part(white+.5, white+.86)) > -50
    print('finish', finish, 'white', white, 'clear', clear, 'roar, hush, breath, finale',
          db(part(white-.4, white)), db(part(white+.12, white+.36)), db(part(white+.5, white+.86)), db(part(clear+.5, clear+2)))
    edge = signal.sosfilt(signal.butter(3, [1800, 11000], 'bandpass', fs=rate, output='sos'), x, axis=0)
    attacks = {}
    events = Counter()
    drops, lands, levels = [], [], {}
    for i, f in enumerate(frames):
        t = f['t']
        if t >= finish:
            break
        for cue in f['events']:
            kind = cue['event']['type'] if cue['type'] == 'ride' else cue['type']
            if kind in ['near', 'clip'] and cue['type'] == 'ride':
                continue
            events[kind] += 1
            if kind in ['near', 'clip', 'pass', 'call']:
                if kind == 'near' and cue['gap'] > .5:
                    kind = 'far'
                k = round(rate*t)
                direction = cue.get('side', 0)
                if kind == 'clip':
                    direction = next((e['side'] for e in f['events'] if e['type'] == 'near'), 0)
                side = int(direction > 0) if direction else slice(None)
                attacks.setdefault(kind, []).append(db(edge[k+480:k+3360, side])-db(edge[k-3360:k-480, side]))
            if t > .25:
                levels.setdefault(kind, []).append(db(part(t+.009, t+.124))-db(part(t-.13, t-.015)))
        if i < 18:
            continue
        if f['mode'] == 'air' and frames[i-1]['mode'] == 'snow' and frames[i-16]['mode'] == 'snow' and frames[i+13]['mode'] == 'air':
            drops.append(db(part(t-.22, t)) - db(part(t+.065, t+.199)))
        if f['mode'] == 'snow' and frames[i-1]['mode'] == 'air' and frames[i-12]['mode'] == 'air':
            lands.append(db(part(t+.02, t+.14)) - db(part(t-.17, t-.04)))
    print('events', events, 'takeoff drops', np.round(drops, 1), 'landing rises', np.round(lands, 1))
    print('median attack vs previous 60 ms, 1.8-11 kHz, near <= .5 m', {k: round(float(np.median(v)), 1) for k,v in attacks.items()})
    print('median dB vs pre-event', {k: round(float(np.median(v)), 1) for k,v in levels.items()})
    for mode in ['snow', 'air']:
        chunks = [part(f['t'], frames[i+1]['t']) for i, f in enumerate(frames[:-1]) if f['mode'] == mode and f['speed'] > 20 and 1950 < f['s'] < 3450]
        if chunks:
            stats(mode, np.concatenate(chunks))
    ref = path.parent / '567839.ogg'
    if ref.exists():
        raw, hz = sf.read(ref, dtype='float32', start=round(sf.info(ref).samplerate*25), frames=round(sf.info(ref).samplerate*35))
        stats('alpine ski POV 25-60s', signal.resample_poly(raw, 48000, hz, axis=0))


for file in sys.argv[1:]:
    review(Path(file))
