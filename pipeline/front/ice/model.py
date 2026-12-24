import sys
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import cv2 as cv
from svg.path import parse_path, Move
from scipy.spatial import Delaunay

root = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/'pipeline/front'))
import measure as M
from surfaces import load, unit

cache = root/'.cache/front/ice'
cache.mkdir(parents=True,exist_ok=True)
rng = np.random.default_rng(931)
U = rng.uniform
tau = 2*np.pi
assets = {}
LONG = [(-58,4.6,.62,-.03),(46.4,13.2,1.12,.02),(49.6,6.1,.7,.045)]

class Mesh:
    def __init__(self):
        self.p,self.f = [],[]

    def add(self,p,f):
        self.f.extend((np.asarray(f)+len(self.p)).tolist())
        self.p.extend(np.asarray(p).tolist())

    def rings(self,rows,seal=True):
        m,n = np.shape(rows)[:2]
        f = []
        for i in range(m-1):
            for j in range(n):
                a,b = i*n+j,i*n+(j+1)%n
                f.extend([(a,b,b+n),(a,b+n,a+n)])
        if seal:
            last = (m-1)*n
            for k in range(1,n-1):
                f.extend([(0,k+1,k),(last,last+k,last+k+1)])
        self.add(np.vstack(rows),f)

    def save(self,name):
        p = np.array(self.p,dtype='f')*.001
        f = np.array(self.f,dtype='i')
        if name.startswith('letter') and name.count('_')==1:
            p,idx = np.unique(p,axis=0,return_inverse=True)
            f = idx.ravel()[f]
            edges = np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
            assert (np.unique(np.sort(edges,axis=1),axis=0,return_counts=True)[1]==2).all()
        assets[name+'_p'] = p
        assets[name+'_f'] = f

def glass(p,d):
    x,z = np.asarray(p).T*.001
    return 1000*M.rim_point(x,z,np.asarray(d)*.001)

def contours(path):
    loops = []
    for c in parse_path(path):
        if isinstance(c,Move):
            loops.append([])
            continue
        for t in np.arange(round(c.length()*.15/.49))/max(1,round(c.length()*.15/.49)):
            p = c.point(t)
            loops[-1].append([(p.real-247.5)*74/493,38.5-(p.imag-1)*74/493])
    return [np.array(loop[::-1]) for loop in loops]

def inside(loops,p,margin=0):
    return all(cv.pointPolygonTest(loop.astype('f'),tuple(p),True)*(1 if i==0 else -1)>margin for i,loop in enumerate(loops))

def title(name,path):
    block = Mesh()
    loops = [loop+U(-.004,.004,loop.shape) for loop in contours(path)]
    for loop in loops:
        block.rings([glass(loop,depth) for depth in (0,.8,1.6,2.4,3.2)],False)
    boundary = np.vstack(loops)
    lo,hi = boundary.min(0),boundary.max(0)
    for depth,step in [(0,.95),(3.2,.44)]:
        grid = np.mgrid[lo[0]:hi[0]:step,lo[1]:hi[1]:step].reshape(2,-1).T
        points = np.vstack([boundary,[p for p in grid+U(-.15,.15,grid.shape)*step if inside(loops,p,step*.6)]])
        tri = Delaunay(points).simplices
        tri = tri[[inside(loops,p) for p in points[tri].mean(1)]]
        block.add(glass(points,depth),tri if depth else tri[:,::-1])
    block.save('letter_'+name)

def icicles(frame):
    m = Mesh()
    a = np.arange(28)*-tau/28
    ring = np.column_stack([np.cos(a),np.sin(a),np.zeros(len(a))])
    for x,length,radius,lean in LONG:
        lower = frame[(frame[:,2]<-23)&(frame[:,1]<1000*M.glass_y(frame[:,0]*.001,frame[:,2]*.001)+.55)]
        at = lower[np.argmin((lower[:,0]-x)**2+.71*lower[:,2])]+[0,0,.5]
        phase = U(0,tau)
        rows = []
        for t in np.concatenate([np.linspace(0,.96,130),.96+.04*np.sin(np.linspace(.12,1.55,14))]):
            z = t*length
            taper = radius*(.36+.64*(1-t)**1.15+.55*np.exp(-z/.55))
            rings = 1+(.04*np.sin(z*2.3+1.9*np.sin(z*.83+phase)+phase)+.03*np.sin(z*7.4+2.4*np.sin(z*1.37)))*min(1,z/1.2)
            tip = .4*radius+.26
            swell = np.exp(-((z-length+tip)/(tip*1.15))**2)
            close = np.sqrt(max(1e-4,1-max(0,(z-length+tip)/tip)**2))
            around = 1+.07*np.cos(a*2+phase+z*.16)+.03*np.cos(a*3-phase+z*.4)
            r = (taper*rings*(1-swell)+tip*swell)*close*np.where(swell>.5,1,around)
            centre = at+[lean*z+.05*radius*np.sin(z*1.3+phase),-.05*z,-z]
            rows.append(centre+ring*r[:,None])
        m.rings(rows)
    m.save('icicles')

def drops():
    for i,(name,x,z,size) in enumerate([
        ('hanging',-61,30,.76),('running',54,12,.65),
        ('flat',-49,-3,.51),('merged',70,-11,.81)]):
        m = Mesh()
        a = np.arange(40)*tau/40
        rows = []
        for t in np.linspace(0,1,20):
            angle = np.radians(95)*(1-t*.998)
            r = np.sin(angle)*size*(1+.009*np.sin(5*a))
            h = (np.cos(angle)-np.cos(np.radians(95)))*size
            if i==3:
                r *= 1+.17*np.cos(2*a+.7)-.07*np.cos(4*a+1.4)
            if i==0 or i==1:
                r *= 1+.22*np.sin(a)**3
            p = np.column_stack([x+r*np.cos(a),z+r*np.sin(a)-h*.12])
            rows.append(glass(p,h-.008))
        m.rings(rows)
        if i in (0,1):
            path = []
            for t in np.linspace(0,1,44):
                a = np.arange(9)*tau/9
                width = (.15+.06*np.sin(14*t))*(1-.73*t)
                u = x+width*np.cos(a)+t*.29+.044*np.sin(t*17)
                v = np.full_like(u,z+size*.87+t*(1.78 if i==0 else 4.62))
                path.append(glass(np.column_stack([u,v]),width*.44*np.sin(a)))
            m.rings(path)
        m.save('drop_'+name)

for name,path in zip(['T','H','I','N','A','I2','R'],ET.parse(root/'pipeline/front/ice/thin-air.svg').getroot()):
    title(name,path.attrib['d'])
icicles(load(cache.parent)['frame'][0].reshape(-1,3)*1000)
drops()
np.savez(cache/'model.npz',**assets)
print(sum(len(t) for k,t in assets.items() if k.endswith('_f')))

