import json
import math
import sys
from pathlib import Path
import numpy as np
import soundfile as sf

root = Path('.cache/audio')
sixth = 'sixth' in sys.argv
out = root/('v6' if sixth else 'v5')
out.mkdir(parents=True, exist_ok=True)
tests = [('wind', 57,64), ('skis',32.7,37.3), ('boost',101,121), ('rival',7,11.7),
         ('near',122,129), ('wall',90,94), ('ice',95,100), ('launch',0,5),
         ('avalanche',46.6,49.8), ('finish',76.5,83.4)]

if sixth:
    tests = [('wind',40,46), ('skis',32.7,37.3), ('birds',45.6,50.7), ('rival',7,12.5),
             ('ice',95,100), ('boost',101,121), ('launch',0,5), ('wall',90,94),
             ('dive',51,57), ('forest',57,64)]
    (out/'before').mkdir(exist_ok=True)

def trace():
    live=json.loads((root/'v4/critic1/live.json').read_text())
    base=dict(live[0],mode='wait',speed=0,steer=0,slip=0,hard=.65,slow=1,events=[])
    frames=[base.copy() for _ in range(180)]
    for i in range(3):
        frames[45*i]['events']=[dict(type='count',n=3-i)]
    frames[0]['events'].append(dict(type='doors'))
    i=0
    for j in range(81*60):
        t=j/60
        events=[]
        while i<len(live) and live[i]['t'] <= t:
            events.extend(live[i]['events'])
            i+=1
        f=dict(live[max(i-1,0)],events=events)
        if j==0:
            events.extend([dict(type='count',n=0),dict(type='launch',grade='perfect')])
        if f['phase']=='end' and frames[-1]['phase']!='end':
            f['finish']=True
        if 2<t<10:
            x,z,yaw=f['x'],f['z'],f['yaw']
            along=10*(7-t)
            f['ghost']=[x+along*math.sin(yaw)-2.4*math.cos(yaw),f['y']-.5,z-along*math.cos(yaw)-2.4*math.sin(yaw),32,'air']
        frames.append(f)
    for j in range(46*60):
        t=84+j/60
        f=dict(base,mode='snow',speed=32,s=2630,events=[])
        if t==84:f.update(reset=True,events=[dict(type='count',n=0)])
        if 89.5<=t<94.5:f.update(mode='wall',gap=.3,side=1)
        if 94.5<=t<100.5:f.update(hard=1,slip=.66*math.sin((t-94.5)*1.8))
        if t>=100.5:f.update(mode='air',speed=38)
        if 101<=t<121:
            k=int((t-101)*60+.5)%120
            f['burn']=max(0,min(1,(90-k)/21))
            if k==30:f['events']=[dict(type='call',light=.84,x=f['x'],y=f['y'],z=f['z'])]
        for at,label,side,gap in [(122.4,'flex',-1,1.4),(122.8,'flex',1,.98),(123.2,'flex',-1,.67),(123.65,'flex',1,.22),(124.7,'tree',-1,.44),(125.7,'pylon',1,.13),(126.9,'wall',-1,.41),(128,'wall',1,.25)]:
            if abs(t-at)<.006:
                f['events']=[dict(type='near',label=label,gap=gap,side=side)]
        if 126<=t<127.5:f['s']=2500
        if t>=127.5:f['s']=2850
        frames.append(f)
    for i,f in enumerate(frames):f['t']=i/60
    (out/'trace.json').write_text(json.dumps(frames))

if 'trace' in sys.argv:
    trace()
else:
    with sf.SoundFile(out/'after/race.wav') as src:
        sr=src.samplerate
        sf.write(out/'run.wav',src.read(round(83.4*sr)),sr,subtype='PCM_24')
    pairs=[]
    if (out/'pilot/race.wav').exists():
        tests.append(('posts',63,66))
    for n,(name,a,b) in enumerate(tests,1):
        pair=[]
        for side in ['before','after']:
            folder=root/'v5/after' if sixth and side=='before' else out/side
            if name=='posts':
                folder=root/'v4' if side=='before' else out/'pilot'
            with sf.SoundFile(folder/'race.wav') as src:
                sr=src.samplerate
                src.seek(round(sr*a))
                x=src.read(round((b-a)*sr))
            x[:720]*=np.linspace(0,1,720)[:,None]
            x[-720:]*=np.linspace(1,0,720)[:,None]
            sf.write(out/side/f'{n:02}-{name}.wav',x,sr,subtype='PCM_24')
            pair.extend([x,np.zeros((sr//2,2))])
        sf.write(out/f'{n:02}-{name}.wav',np.vstack(pair),sr,subtype='PCM_24')
        if n<=10:
            pairs.extend(pair)
    sf.write(out/'comparison.wav',np.vstack(pairs),sr,subtype='PCM_24')
