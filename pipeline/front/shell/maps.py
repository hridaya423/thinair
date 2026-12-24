from pathlib import Path
import sys
import cv2 as cv
import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[2]/'textures'))
from pack import pack

OUT = Path(__file__).resolve().parents[3] / '.cache/front/shell'
OUT.mkdir(parents=True,exist_ok=True)
cv.setNumThreads(3)
rng = np.random.default_rng(1919)
U = rng.uniform
sin,cos = np.sin,np.cos


def canvas(w,h):
    global W,H,x,y
    W,H = w,h
    x = np.arange(w,dtype='f')[None,:]
    y = np.arange(h,dtype='f')[:,None]


def noise(r=1,ry=None):
    n = rng.standard_normal((max(2,round(H/(ry or r))),max(2,round(W/r))),dtype='f')
    return cv.resize(n,(W,H),interpolation=cv.INTER_CUBIC)


def soft(a,r):
    return cv.GaussianBlur(a,(0,0),r)


def scratches(n,tilt=.45):
    s = np.zeros((H,W),np.uint8)
    for _ in range(n):
        x0,y0 = U(0,W),U(0,H)
        a = rng.normal(-.18,tilt)
        length = min(365,rng.lognormal(3.3,1.1))
        t = np.linspace(-.5,.5,7)*length
        j = U(-.22,.22)*t*t/length+rng.normal(0,.32,len(t))
        pts = np.column_stack((x0+t*cos(a),y0+t*sin(a)+j))
        cv.polylines(s,[pts.astype('i')],False,int(U(50,238)),1,cv.LINE_AA)
    return s.astype('f')/255


def write(name,arr):
    cv.imwrite(str(OUT/(name+'.png')),np.clip(arr,0,255).astype('uint8')[...,::-1], [cv.IMWRITE_PNG_COMPRESSION,2])


def bake(name,base,h,rough,ao,metal=0):
    dy,dx = np.gradient(h)
    z = 127.5/np.sqrt(1+dx*dx+dy*dy)
    write(name+'_normal',np.stack((127.5-z*dx,127.5+z*dy,127.5+z),-1))
    write(name+'_orm',np.stack(np.broadcast_arrays(ao,rough,metal),-1))
    write(name+'_base',base)


def glass():
    canvas(3072,1536)
    a = scratches(135,.85)
    b = np.zeros((H,W),np.uint8)
    for _ in range(2650):
        i,j = int(U(0,W)),int(U(0,H))
        r = min(18,int(rng.exponential(2.1)))
        if r>5:
            cv.ellipse(b,(i,j),(r-2,r),U(-15,15),0,360,int(U(52,185)),1,cv.LINE_AA)
        else:
            cv.circle(b,(i,j),max(0,r-1),int(U(25,165)),-1,cv.LINE_AA)
    grease = np.zeros_like(a)
    for i,j,r in [(349,660,1.2),(2449,1309,.86),(2570,1290,.66),(1720,174,.46)]:
        d = np.hypot((x-i)+.35*(y-j),.69*(y-j))
        grease += np.exp(-(d/145)**2)*r*(.42+.14*sin(d*.86+noise(67)*1.6)+.09*noise(8,32))
    wear = np.stack((a*290,soft(b,.6),grease*211),-1)
    write('glass_wear',wear)
    pack(OUT/'glass_wear',wear.clip(0,255).astype('uint8'),95)


def hard(name):
    hull = name=='helmet'
    canvas(*((3584,1152) if hull else (1856,640)))
    fine,mid,macro = noise(),noise(3),noise(29)
    streak = scratches(1450 if hull else 615)
    salt = np.clip(.48*mid+.3*macro+.35*fine-1.08,0,1)
    pits = np.clip(-mid*.52-fine*.39-1.16,0,1)
    edge = np.exp(-((H-y)/58)**2) if hull else np.exp(-((y-290)/120)**2)
    chips = np.clip((.4*mid+.51*noise(7)+.29*macro+.21*fine-1.83+edge*.54)*4,0,1)
    polish = np.exp(-((x-W*.36)/470)**2-((y-H*.78)/171)**2)
    shade = (1+macro*.04+fine*.042+noise(112)*.052+.027*mid)
    tint = [31,49,67] if hull else [31,30,34]
    relief = .082*fine+.119*mid+.11*macro-.52*pits-.35*streak
    rough = (169 if hull else 138)+11*macro+6*mid+6*fine-37*polish-30*streak
    base = shade[...,None]*np.array(tint,'f')
    if hull:
        streak *= .22+.69*np.clip(macro*.32+.29+.15*mid,0,1)
        relief = .055*fine+.019*mid-.085*pits-.48*streak
        rough = 170+4.2*mid+3.4*macro+4.6*fine-24*polish-76*streak
        base = (1+.019*macro+.031*fine+.012*mid)[...,None]*np.array(tint,'f')
        paint = np.zeros((H,W),np.uint8)
        paths = [[(-155,-116),(-66,-189),(-73,174)], [(-144,177),(-2,175)],
                 [(82,188),(120,121),(154,39),(172,-63),(167,-140),(148,-177),(109,-195),(64,-189),(31,-169),(15,-125),(11,-76),(31,-26),(73,-9),(126,-21),(163,-46)]]
        for line in paths:
            pts = np.array(line,'f')
            pts[:,0] *= .69
            pts[:,0] += 26 if pts[0,0]>0 else -15
            pts[:,1] *= .69
            pts[:,1] += .32*pts[:,0]
            pts += [2826,651]
            for p,q in zip(pts,pts[1:]):
                for _ in range(15):
                    offset = rng.normal(0,6,2)
                    cv.line(paint,(p+offset).astype('i'),(q+offset).astype('i'),int(U(160,255)),int(U(6,17)),cv.LINE_AA)
        gap = np.clip(.89+.45*noise(17)+.27*mid+.26*macro+.27*fine-1.7*streak,0,1)
        dye = paint.astype('f')/255*gap
        base += dye[...,None]*np.array([214,179,120],'f')
        relief += .31*dye
        rough += 22*dye
    if hull:
        salt *= .39
        chips *= .67
        base += (streak*45)[...,None]
        groove = np.zeros((H,W),np.uint8)
        for x0,y0,dx,dy in [(979,560,109,-42),(1076,512,86,-26),(1200,429,126,-18),(689,677,58,-64),(1997,492,79,22)]:
            t = np.linspace(0,1,48)
            for i in range(3):
                xx = x0+dx*t+i*6
                yy = y0+dy*t+23*(t-.5)**2+4*i+rng.normal(0,.29,len(t))
                for k in range(len(t)-1):
                    a = int(U(165,255)*np.sin(t[k]*np.pi)/(i+1))
                    cv.line(groove,(int(xx[k]),int(yy[k])),(int(xx[k+1]),int(yy[k+1])),a,2 if i==0 else 1,cv.LINE_AA)
        groove = groove.astype('f')/255
        relief -= .83*groove
        rough -= 54*groove
        base += groove[...,None]*np.array([77,75,62],'f')
    base += (chips*72+streak*71+salt*(75+edge*123)-pits*23)[...,None]
    fine_area = np.clip((y-332)/220,0,1)*np.clip((W*.448-np.abs(x-W*.5))/280,0,1) if hull else 1
    relief = relief+.66*salt-.52*chips
    relief = soft(relief,1.3)*(1-fine_area)+relief*fine_area
    if hull:
        base = soft(base,1.7)*(1-fine_area[...,None])+base*fine_area[...,None]
    pearl = (79+17*soft(fine,.6)+64*streak)*(1-dye) if hull else 0
    bake(name,base,relief,soft(rough+27*salt,1.3),255-soft(pits,1)*80-chips*15,pearl)


def textile():
    canvas(1056,704)
    v = (y+.6*noise(28)+.15*noise())*45/H
    u = (x+.7*noise(17))*64/W
    w = abs(v-22.5)
    ivory = ((w>12)&(w<17))|((w>18.5)&(w<19.7))
    row = np.pi*v/.48
    warp = np.pi*u/.54+.18*sin(row)
    relief = np.maximum(.51*cos(2*row)+.47*sin(row)*cos(warp),.51*cos(2*warp)-.47*sin(row)*cos(warp))
    yarn = noise(5,1)
    fade = 1+.052*noise(54)+.06*yarn+.22*relief
    c = np.where(ivory[...,None],np.array([216,197,161]),np.array([166,47,19]))
    c[w>21.5]=[55,41,39]
    bake('strap',c*fade[...,None],1.61*relief+.16*yarn,188+18*noise(3),202+52*relief)
    canvas(512,512)
    foam = np.zeros((H,W),'f')
    for _ in range(7200):
        cv.circle(foam,(int(U(0,W)),int(U(0,H))),int(U(1,5)),float(U(.2,1)),-1)
    foam = soft(foam,.65)
    grain = noise()
    bake('foam',(1.15-.66*foam+.13*grain)[...,None]*[42,40,39],-1.42*foam+.23*grain,206+11*grain,255-133*foam)


if __name__=='__main__':
    glass()
    textile()
    hard('frame')
    hard('helmet')
    canvas(512,512)
    scuff = scratches(152,.78)
    grain = .6*noise(9)+.45*noise(27)+.43*noise(11,1)
    oxide = np.clip(grain-1,0,1)
    base = (1+.06*grain+.43*scuff-.28*oxide)[...,None]*[131,128,120]
    bake('hardware',base,.043*grain-.41*scuff,79+20*grain+34*oxide,255-54*oxide,234-108*oxide)
    canvas(160,144)
    twist = .5+.38*sin(x*.55+y*.66)+.15*noise(1,3)
    bake('thread',(.76+twist*.26)[...,None]*[196,118,66],twist,170+twist*25,220+twist*30)
