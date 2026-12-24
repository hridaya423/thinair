import subprocess
import sys

import numpy as np

W, H, B = 384, 216, 12
film = sys.argv[1]
top = int(sys.argv[2]) if len(sys.argv) > 2 else 12
raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', film, '-fps_mode', 'passthrough', '-vf', f'scale={W}:{H}:flags=area,format=gray', '-f', 'rawvideo', '-'], capture_output=True, check=True).stdout
f = np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(np.float32)
blocks = lambda a: a.reshape(-1, H // B, B, W // B, B).mean((2, 4))
jump = blocks(np.abs(f[1:-1] - (f[:-2] + f[2:]) / 2))
move = blocks(np.abs(f[2:] - f[:-2])) / 2
near = np.stack([np.roll(jump, k, 0) for k in (-6, -5, -4, -3, 3, 4, 5, 6)])
usual = np.median(near, 0)
odd = jump - usual * 1.5 - move * 0.35
score = odd.reshape(len(odd), -1).max(1)
level = blocks(f).mean((1, 2))
flash = np.abs(np.diff(level, 2))
print(f'{film} frames {len(f)} median {np.median(score):.2f} p99 {np.percentile(score, 99):.2f} brightness step max {flash.max():.2f} at {flash.argmax() + 1}')
taken = []
for i in np.argsort(-score):
    if len(taken) == top or score[i] < 4:
        break
    if any(abs(i - t) < 8 for t in taken):
        continue
    taken.append(i)
    y, x = np.unravel_index(odd[i].argmax(), odd[i].shape)
    print(f'frame {i + 1} t {(i + 1) / 60:.2f}s score {score[i]:.1f} at {(x + 0.5) * B / W:.2f},{(y + 0.5) * B / H:.2f}')
