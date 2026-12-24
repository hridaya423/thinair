from pathlib import Path
import sys
import urllib.parse
import urllib.request

import numpy as np
import soundfile as sf
from scipy import signal

cache = Path(sys.argv[1])
cache.mkdir(parents=True, exist_ok=True)
out = Path(__file__).resolve().parents[1] / 'public/audio/music'
base = 'https://raw.githubusercontent.com/sgossner/VCSL/master/Membranophones/Struck%20Membranophones/'
sr = 48000
rng = np.random.default_rng(41)


def drum(file, duration):
    path = cache / file
    if not path.exists():
        folder = 'Frame Drum' if file.startswith('HDrum') else 'Bass Drum 2'
        urllib.request.urlretrieve(base + urllib.parse.quote(folder + '/' + file), path)
    x, rate = sf.read(path, always_2d=True)
    y = signal.resample_poly(x.mean(1), sr, rate)
    y = signal.sosfilt(signal.butter(2, 38, 'highpass', fs=sr, output='sos'), y)
    a = max(0, np.argmax(abs(y) > abs(y).max() * .065) - 96)
    y = y[a:a+round(sr*duration)]
    t = np.arange(len(y)) / sr
    y *= np.minimum(1, t / .002) * np.minimum(1, t[::-1] / (.55 * duration))**2
    return y / abs(y).max()


bass = [drum(f'bassdrum_hit_{v}{i}.wav', .42) for v in ['mp', 'mf'] for i in [1, 2]]
open_hits = [drum(f'HDrumL_Hit_v{v}_rr{i}_Sum.wav', .31) for v in [2, 3] for i in [1, 2]]
muted = [drum(f'HDrumL_HitMuted_v{v}_rr{i}_Sum.wav', .18) for v in [2, 3] for i in [1, 2]]
steps = 8 * 16
grid = sr // 8
for name in ['drive', 'chase']:
    samples = np.zeros(steps * grid)

    def hit(pool, index, gain, delay=0):
        take = pool[index % 4]
        start = grid * i + round(sr * delay)
        samples[(start + np.arange(len(take))) % len(samples)] += take * gain

    for i in range(steps):
        bar, n = divmod(i, 16)
        lag = rng.uniform(.001, .008)
        if name == 'drive':
            if n in (0, 6, 8, 14):
                hit(bass, bar + n // 2, {0: 1, 6: .49, 8: .86, 14: .32}[n])
            if n % 4 == 0:
                hit(open_hits, bar + n // 4, .82 if n in (4, 12) else .55, lag)
            if n % 4 == 2:
                hit(muted, i // 4 + bar, .35, lag)
        else:
            hit(muted, i + bar, (.6 if n % 3 == 0 else .26) * rng.uniform(.72, 1), lag)
            if n in (3, 6, 10, 12) or (bar % 4 == 3 and n >= 13):
                hit(open_hits, n + bar, .68 if n == 12 else .41, lag)
    audio = np.tanh(samples * 1.7)
    audio *= .76 / abs(audio).max()
    with sf.SoundFile(out / f'{name}.ogg', 'w', sr, 1, subtype='VORBIS') as stream:
        for chunk in np.array_split(audio, 64):
            stream.write(chunk)
