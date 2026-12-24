import json
import random
import subprocess
import sys
from pathlib import Path
import numpy as np
import pyloudnorm as pyln
import soundfile as sf

folder = Path(sys.argv[1] if len(sys.argv) > 1 else '.cache/audio/v4')
test = folder / 'test'
test.mkdir(parents=True, exist_ok=True)
frames = []
base = dict(s=2460, speed=30, steer=0, slip=0, hard=.6, load=1, gap=99, side=0, tube=False,
            light=.4, night=0, slow=1, buried=0, burn=0, fear=0, draft=0, yaw=0, x=0, y=0, z=0)

def play(mode, count, **state):
    for i in range(count):
        frames.append(dict(base, mode=mode, events=[], t=len(frames)/60) | state)

play('snow', 120)
frames[0]['events'].append(dict(type='count', n=0))
variants = [dict(), dict(steer=.97, slip=.16), dict(hard=1, slip=.46), dict(hard=.11)]
for k, speed in enumerate([23, 36, 46, 31]):
    for mode in ['snow', 'air', 'wall']:
        play(mode, 150, speed=speed, side=(-1 if k%2 else 1) if mode=='wall' else 0,
             gap=.3 if mode=='wall' else 99, **variants[k])
play('air', 300, speed=36)
for t in [33,33.32,35.35]:
    i = round(t*60)
    frames[i]['events'].append(dict(type='call',light=.95,x=0,y=0,z=0))
    for f in frames[i:i+93]:
        f['burn']=1
play('snow', 180, speed=36)
play('air', 120, speed=36)
play('crash', 54, speed=3, buried=1)
frames[-54]['events'].append(dict(type='ride',event=dict(type='crash',label='tree',value=36,side=1)))
play('air', 96, speed=18)
frames[-96]['events'].append(dict(type='respawn'))
trace = test / 'trace.json'
trace.write_text(json.dumps(frames))
subprocess.run(['node', 'tools/earshot.mjs', str(test), '--trace='+str(trace)],check=True)
audio,sr = sf.read(test/'race.wav')
sf.write(folder/'boost-hit.wav',audio[32*sr:],sr,subtype='PCM_24')
meter = pyln.Meter(sr)
key=[]
for k in range(4):
    order = random.SystemRandom().sample(range(3),3)
    parts=[]
    for index in order:
        start=round((2.73+2.5*(k*3+index))*sr)
        x=audio[start:start+round(1.6*sr)].mean(1)
        x[:720]*=np.linspace(0,1,720)
        x[-720:]*=np.linspace(1,0,720)
        x*=10**((-20-meter.integrated_loudness(x))/20)
        assert abs(x).max()<1 and abs(meter.integrated_loudness(x)+20)<.01
        parts.extend([x,np.zeros(round(.35*sr))])
    key.append([['snow','air','wall'][i] for i in order])
    sf.write(folder/f'blind-{k+1}.wav', np.concatenate(parts),sr,subtype='PCM_24')
(folder/'key.json').write_text(json.dumps(key))
