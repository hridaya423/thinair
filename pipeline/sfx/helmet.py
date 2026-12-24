import json
from urllib.parse import quote
from urllib.request import urlretrieve
import numpy as np
import soundfile as sf
from scipy import signal, ndimage
from opus import encode, bed, old, scratch, OUT, RATE
from audition import download

bank = {k:v for k,v in json.loads((old/'sfx/race.json').read_text()).items() if k not in ('rush','whip','flyby')}
sources = {}
sr = RATE

def read(n, t, seconds, rate=1, hp=35, lp=15000, stereo=False):
    if isinstance(n, int):
        path = scratch / f'{n}.ogg'
        if not path.exists():
            download(n)
    else:
        path = scratch / f'{n}.wav'
        if not path.exists():
            urlretrieve('https://raw.githubusercontent.com/sgossner/VCSL/master/'+quote('Membranophones/Struck Membranophones/Bass Drum 2/'+path.name), path)
    with sf.SoundFile(path) as f:
        f.seek(round(f.samplerate*t))
        x = f.read(round(seconds*rate*f.samplerate), always_2d=True)
        if not stereo:
            x = x.mean(axis=1)
        x = signal.resample_poly(x, sr, round(f.samplerate*rate), axis=0)
    return signal.sosfilt(signal.butter(2,[hp,lp],fs=sr,btype='band',output='sos'), x, axis=0)

def level(x, target=.085, strength=.75):
    y = (x*x).mean(1) if x.ndim == 2 else x*x
    env = np.maximum(ndimage.uniform_filter1d(y, size=sr//2),1e-9)**.5
    adjust = np.clip(np.median(env)/env,.35,3)**strength
    x *= adjust[:,None] if x.ndim == 2 else adjust
    return x * min(.79/abs(x).max(),target/np.mean(x*x)**.5)

def save(name,x,ids,loop=False):
    if not loop and name not in written:
        bank[name] = {'files': [], 'loop':False}
    if loop:
        bank[name] = {'files': [], 'loop':True}
    written.add(name)
    files=bank[name]['files']
    f=name+('' if loop else f'_{len(files)+1}')
    encode(OUT / (f+'.ogg'),x)
    files.append(f+'.ogg')
    for n in ids:
        sources.setdefault(n,[]).append(f)

def hit(x, seconds, attack=.002, release=.09, threshold=.12, peak=.76):
    start=max(0,np.argmax(abs(x)>threshold*abs(x).max())-round(sr*attack))
    x=x[start:start+round(seconds*sr)].copy()
    t=np.arange(len(x))/sr
    x*=np.minimum(1,t/attack)*np.minimum(1,t[::-1]/release)**2
    return x*(peak/max(abs(x)))

written=set()
for name,n,t,d,rate,hp,lp in [
    ('stream',454072,21,27,1.06,95,12800),
    ('blast',454092,8,25,1.12,136,13400),
    ('rail',567839,53,26,.84,110,11400),
    ('skid',262256,8,25,.83,175,10800),
    ('village',790541,.4,20,.74,130,940),
    ('gondola',38642,.65,22,.79,65,3000),
    ('pulley',420152,.65,22,.76,95,8200),
]:
    x=read(n,t,d,rate,hp,lp,True)
    assert len(x)>sr*18, name
    if name=='stream':
        x*=np.mean(x*x)**.5/np.mean(x*x,axis=0)**.5
    save(name,bed(level(x,.084,.82)),[n],True)

rumble=read(505273,9,24,.88,34,600)
debris,_=sf.read(old/'sfx/slide.ogg')
debris=signal.resample_poly(debris,24,11)[:len(rumble)]
debris=signal.sosfilt(signal.butter(2,3050,fs=sr,output='sos'),debris)
save('slide',bed(level(rumble,.095,.32)+level(debris,.048,.42)),[505273],True)

for i,suffix in enumerate(['mf1','f','mf2','ff']):
    n='bassdrum_hit_'+suffix
    x=read(n,0,1.4,1.22,35,1100)
    save('punch',hit(x,.64,.002,.44,.08),[n])
    for name,obj,t,d,rate,lp,release in [
        ('stamp',845987,[.04,1.55,3.36,5.23][i],.36,.88,11600,.12),
        ('slam',675895,[4.65,10.35,16.32,22.19][i],.59,.91,10700,.23),
        ('tip',640591,[.86,3.24,6.12,1][i],.14,.8,7600,.075),
        ('catch',397595,[.52,4.62,6.56,10.38][i],.19,.82,11800,.076),
        ('sail',188733,[.29,2.02,3.89,6.4][i],.5,.91,9500,.19),
        ('splinter',91903,[.32,3.02,5.02,8.28][i],.59,.86,12000,.18),
        ('spray',567839,[55.6,58.1,62.3,67.3][i],.49,.96,10200,.29),
        ('pow',251512,[1.53,7.5,40.64,48.05][i],.82,.76,6600,.42),
    ]:
        a=read(obj,t,d+.23,rate,70,lp)
        save(name,hit(a,d,.002,release,.16),[obj])

n=362374
save('pulse',hit(read(n,7.53,.82,1,25,760),.74,.004,.16,.15,.52),[n])
n=446128
save('strike',hit(read(n,0,.59,.94,120,10000),.55),[n])
n=345679
save('door',hit(read(n,0,.75,.63,50,9000),.71),[n])
n=519459
save('tower',hit(read(n,3.78,1.84,.83,70,9700),1.54,.006,.57),[n])

def layers(name,duration,*parts):
    x=np.zeros(round(sr*duration))
    for n,t,rate,at,length,gain,hp,lp in parts:
        a=hit(read(n,t,length+.09,rate,hp,lp),length,.003,min(.14,length*.38),.085,gain)
        j=round(sr*at)
        x[j:j+len(a)]+=a
    save(name,x*(.8/abs(x).max()),{part[0] for part in parts})

for i in range(4):
    rate=[.91,1.06,.98,.84][i]
    jacket=(555307,[.24,1.84,3.59,4.66][i],rate,0,.24,.52,88,10700)
    nylon=(658410,[.06,1.07,3.15,6.29][i],rate,.015,.33,.37,270,10800)
    slap=(188733,[.46,2.15,4.09,6.56][i],1.2*rate,.107,.29,.58,70,9900)
    layers('rub',.4,jacket,nylon,slap,
           (216426,[.18,.47,.79,.94][i],rate,.061,.17,.48,420,11000),
           (881568,[.25,.71,1.49,2.02][i],.81*rate,.181,.17,.54,240,10400))
    layers('sleeve',.35,jacket,nylon)
    layers('swing',.72,
           (473583,.025,.77*rate,0,.37,.62,50,8400),
           (119468,[1.25,2.34,1.41,2.45][i],.55*rate,.066,.63,.4,72,2800),
           (697748,.02,.64*rate,.085,.6,.29,105,3100),
           (519459,[8.5,8.1,8.75,8.23][i],.72*rate,.13,.32,.16,320,4900))
    layers('seat',.75,
           (345679,0,rate,0,.45,.56,60,7500),
           (697748,.024,rate,.009,.7,.55,85,9200),
           (519459,[8.04,8.23,8.51,8.78][i],rate,.045,.5,.35,95,7200),
           (881568,[.25,.71,1.49,2.02][i],rate,.019,.16,.32,140,10900))


tension=read(708114,.1,12,.96,240,6600)
save('rigging',bed(level(np.concatenate([tension,tension[::-1]]),.064,.64)),[708114],True)
buffet=read(667729,75.4,9.1,.92,53,1100)
buffet=np.concatenate([buffet,buffet[::-1],np.roll(buffet,sr*3)])
buffet=level(buffet,.089,.21)
low=level(read(611197,1,len(buffet)/sr,1,45,720),.056,.36)
save('helmet',bed(buffet+low),[667729,611197],True)
snow=level(read(567839,20,22,.79,95,7900,True),.073,.62)
tail=level(read(667729,85,22,.92,72,2600),.049,.74)
save('track',bed(snow+tail[:,None]),[567839,667729],True)

steel=np.zeros(sr*22)
for i in range(32):
    t=[.65,3.2,5.9,8.44,10.25,12.9,15.3,17.85,20.3][i%9]
    rate=[1.05,1.22,.98,1.14][i%4]
    a=hit(read(675467,t,1.43,rate,1550,13000),1.25,.14,.29,.12)
    j=round(i*.66*sr)
    steel[j:j+len(a)]+=a
save('steel',bed(level(steel,.076,.82)),[675467],True)
for i in range(4):
    rate=[.92,1.05,.98,.88][i]
    layers('bite',.41,
           (379331,[.46,1.21,3.33,5.02][i],rate*.85,[0,.039,.018,0][i],[.26,.18,.35,.31][i],[.39,.18,.27,.32][i],85,[3900,2600,6300,3600][i]),
           (268858,[.62,1.95,2.5,4.95][i],rate*.91,[.04,0,0,.033][i],.21,.55,90,4600))
    layers('blade',.42,
           (593623,[.17,2.02,3.31,4.65][i],rate,0,.41,.53,1000,12900))
    layers('harness',.46,
           (664929,[.74,1.1,2.73,3.27][i],rate,0,.46,.36,250,6200),
           (216426,[.18,.47,.79,.94][i],.87*rate,[.1,.035,.2,.13][i],.13,.27,180,8500))
    layers('canopy',.95,
           (791964,[.48,1.3,3.34,6.06][i],rate,0,.85,.24,72,4500),
           (465605,[1.08,2.12,3.20,1.14][i],rate*.72,.083,.81,.64,55,2400),
           (57280,[1.13,2.41,4.23,7.68][i],rate*.88,.127,.61,.48,46,490))
    x=hit(read(188733,[.21,1.93,3.93,6.41][i],.77,rate,60,7900),.58,.004,.18,.13)
    save('load',x,[188733])

for i,t in enumerate([168.05,174.1,133.32,140.08,147.77,148.26,156.77,157.8]):
    rate=[.91,.76,.84,.96][i%4]
    x=read(567839,t,.49,rate,125,6200)
    save('grains',hit(x,.44,.018,.16,.095,.7),[567839])

for t in [2.50,3.07,3.58,5.62,6.08,9.62,11.55,12.44,12.96,16.38]:
    x=read(145186,t,.29,.95,185,10500)
    save('grip',hit(x,.25,.003,.064,.115,.74),[145186])

for t in [.63,1.97,3.55,5.54,6.35]:
    x=read(736437,t,.43,.76,78,6200)
    save('notch',hit(x,.39,.004,.17,.23,.72),[736437])

plank=np.zeros(sr*23)
rng=np.random.default_rng(37)
pos=0
while pos<plank.size:
    seconds=rng.uniform(.32,.79)
    start=rng.choice([.55,2.91,4.25,11.12,12.68,14.57,19.71,20.96,22.31,32.51,33.2,36.33,37.4,60.11,63.37,64.7])+rng.uniform(0,.23)
    x=level(read(710621,start,seconds,rng.uniform(.71,1.12),105,8400),.084,.43)
    overlap=round(.095*sr)
    x[:overlap]*=np.sin(np.linspace(0,np.pi/2,overlap))
    x[-overlap:]*=np.cos(np.linspace(0,np.pi/2,overlap))
    plank[pos:pos+len(x)]+=x[:len(plank)-pos]
    pos+=len(x)-overlap
save('plank',bed(plank),[710621],True)

(OUT/'race.json').write_text(json.dumps(bank,indent=1)+'\n')
rows=[]
for n,files in sources.items():
    if isinstance(n,int):
        meta=json.loads((scratch/f'{n}.json').read_text('utf8'))
        title=meta['title'].replace('|','/').replace('\n',' ')
        rows.append(f"| {', '.join(files)} | {title} | {meta['author']} | {meta['link']} | https://creativecommons.org/{meta['licence']}/ |")
    else:
        rows.append(f"| {', '.join(files)} | {n}.wav | Versilian Studios and VCSL contributors | https://github.com/sgossner/VCSL/tree/master/Membranophones/Struck%20Membranophones/Bass%20Drum%202 | CC0 1.0 |")
(scratch/'credit.md').write_text('\n'.join(rows)+'\n','utf8')
