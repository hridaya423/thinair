from shutil import copytree
import subprocess
import json
import numpy as np
import soundfile as sf
from paths import OUT, WORK, RATE

scratch = WORK / 'v2'
old = scratch / 'original'
if not old.exists():
    copytree(OUT.parent, old)

def encode(path, x):
    channels = 1 if x.ndim == 1 else x.shape[1]
    temp = scratch / path.name
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-f', 'f32le', '-ar', str(RATE), '-ac', str(channels), '-i', '-',
                    '-c:a', 'libopus', '-b:a', '160k' if channels == 2 else '104k', '-vbr', 'on',
                    '-application', 'audio', '-compression_level', '10', str(temp)],
                   input=np.asarray(x, '<f4').tobytes(), check=True)
    temp.replace(path)

def bed(x, seconds=0.65):
    n = round(seconds * RATE)
    phase = np.linspace(0, np.pi / 2, n)
    if x.ndim == 2:
        phase = phase[:,None]
    x[:n] = x[:n] * np.sin(phase) + x[-n:] * np.cos(phase)
    return x[:-n]

if __name__ == '__main__':
    original = json.loads((old/'sfx/sfx.json').read_text())
    shipped = json.loads((OUT/'sfx.json').read_text())
    manifest = {name:original[name] for name in shipped}
    files = {f for v in manifest.values() for f in v['files']}
    race = json.loads((OUT/'race.json').read_text())
    files.update(f for v in race.values() for f in v['files'])
    for source in (old/'sfx').glob('*.ogg'):
        if source.name not in files:
            continue
        path = OUT.parent / source.relative_to(old)
        x, sr = sf.read(source)
        assert sr == RATE, path
        entry = manifest.get(path.stem)
        if entry and entry['loop'] and len(x) < RATE * 21:
            x = bed(np.concatenate([x, x[::-1]]))
            entry['duration'] = round(len(x)/RATE, 3)
        if not path.exists() or sf.info(path).subtype != 'OPUS' or entry and entry['loop']:
            encode(path, x)
    (OUT/'sfx.json').write_text(json.dumps(manifest, indent=1)+'\n')
