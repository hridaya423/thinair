from pathlib import Path
import json
import sys
import numpy as np
import soundfile as sf

folder = Path(sys.argv[1]) if len(sys.argv)>1 else Path('.cache/audio/v2')
sr = 48000
def samples(name):
    x,rate=sf.read(folder/(name+'.wav'),dtype='float32')
    assert rate == sr
    return x

def db(x):
    return round(float(10*np.log10(np.mean(x*x)+1e-16)),2)

old, new = samples('baseline/race'), samples('race')
assert (folder/'baseline/race.json').read_bytes() == (folder/'race.json').read_bytes()
parts = []
for t in (0,12,25,42,66):
    for x in (old,new):
        excerpt = x[t*sr:(t+10)*sr].copy()
        assert len(excerpt)==10*sr
        excerpt[:480]*=np.linspace(0,1,480)[:,None]
        excerpt[-480:]*=np.linspace(1,0,480)[:,None]
        parts.append(excerpt)
sf.write(folder/'before_after.wav',np.concatenate(parts),sr,subtype='PCM_24')
if abs(sf.info(folder/'reel.wav').duration-2.4*len(json.loads((folder/'reel.json').read_text())))>.01:
    sys.exit(0)
reel = samples('reel')
log = json.loads((folder/'reel.json').read_text())
slices=[]
for event in log:
    name=event.get('name') or event.get('tap') or event.get('event',event)['type']
    start=round(event['t']*sr)
    take=reel[start:start+round(sr*1.9)]
    ix=np.flatnonzero(np.max(abs(take),axis=1)>.003)
    assert len(ix),name
    print(name,round(ix[0]/48,2),'ms',db(take[:,0]),db(take[:,1]),'dBFS')
    if 'frame' not in event:
        assert ix[0]<960,name
    assert db(reel[start-4800:start]) < -72,name
    if name=='rival snow':assert db(take[:,0])>db(take[:,1])
    if name=='rival wing':assert db(take[:,1])>db(take[:,0])
    end=min(len(take),ix[-1]+960)
    take=take[:end].copy()
    take[-240:]*=np.linspace(1,0,240)[:,None]
    event['t'] = sum(len(s) for s in slices)/sr
    slices.extend([take,np.zeros((sr//2,2),np.float32)])
sf.write(folder/'reel.wav',np.concatenate(slices[:-1]),sr,subtype='PCM_24')
(folder/'reel.json').write_text(json.dumps(log,indent=1)+'\n')

