from pathlib import Path
import json
import subprocess

import numpy as np
import soundfile as sf

root = Path('.cache/audio/v12')
parts = []
runs = []
for name in ('before', 'after'):
    path = root / name / 'pilot/race'
    frames = json.loads(path.with_suffix('.json').read_text())
    x, sr = sf.read(path.with_suffix('.wav'))
    assert sr == 48000
    if runs:
        assert old == frames
    old = frames
    runs.append(x)

for at in [0, 12, 26, 42, 56, 74]:
    for run in runs:
        segment = run[at*sr:(at+10)*sr].copy()
        assert len(segment) == 10*sr
        segment[:480] *= np.linspace(0, 1, 480)[:, None]
        segment[-480:] *= np.linspace(1, 0, 480)[:, None]
        parts.append(segment)
sf.write(root/'before_after.wav', np.concatenate(parts), sr, subtype='PCM_24')
subprocess.run(['ffmpeg','-v','error','-y','-i',root/'before_after.wav','-codec:a','libmp3lame','-q:a','2',root/'before_after.mp3'], check=True)

fx = Path('public/audio/sfx')
bank = {k: v for p in fx.glob('*.json') for k,v in json.loads(p.read_text()).items()}
assert set(p.name for p in fx.glob('*.ogg')) == {file for item in bank.values() for file in item['files']}
for name, item in bank.items():
    for file in item['files']:
        info = sf.info(fx/file)
        assert info.samplerate == 48000
        if item['loop']:
            assert info.duration >= 15, name
print('effects', len(list(fx.glob('*.ogg'))))
print('all audio bytes', sum(p.stat().st_size for p in fx.parent.rglob('*') if p.is_file()))
x,sr = sf.read(root/'after/cues.wav')
for f in json.loads((root/'after/cues.json').read_text()):
    i = round(f['t']*sr)
    assert np.max(abs(x[i-2400:i])) < .0001, f
    attack = np.flatnonzero(np.max(abs(x[i:i+sr//4]), axis=1) > .003)
    if f['type'] == 'near' and f['gap'] >= 1.2:
        assert not len(attack)
        continue
    assert len(attack) and attack[0]/sr < .02, f
    print(f['type'], round(attack[0]*1000/sr,2))
