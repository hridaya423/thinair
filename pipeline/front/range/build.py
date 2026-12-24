from pathlib import Path
import json
import zlib

import cv2
import numpy as np
from PIL import Image

root = Path(__file__).resolve().parents[3]
cache = root/'.cache/front'
cache.mkdir(exist_ok=True)
data = root/'public/data'
rng = np.random.default_rng(810)
cols, rows = 3584, 448
head = json.loads((root/'.cache/head.json').read_text())
forward = np.array([head['ahead'][i]-head[i] for i in ('x','z')])
forward /= np.linalg.norm(forward)
left = np.array([forward[1],-forward[0]])
eye = np.array([head['x'],head['z']])+forward*7
sun = (forward*.34+left*.88)/np.hypot(.34,.88)
Image.MAX_IMAGE_PIXELS = None

def smooth(a,b,x):
    t = ((x-a)/(b-a)).clip(0,1)
    return t*t*(3-2*t)

def sample(grid,x,z,cell=1):
    n = grid.shape[0]
    return cv2.remap(grid,(x/cell+n/2-.5).astype('f'),(z/cell+n/2-.5).astype('f'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)

def read(name,n):
    raw = np.frombuffer(zlib.decompress((data/(name+'.bin')).read_bytes()),'u1')
    lo,hi = raw[:n*n],raw[n*n:n*n*2]
    delta = (lo+hi.astype('u2')*256).reshape(n,n)
    return np.cumsum(delta,axis=1,dtype='u2').astype('f')*.1-200

def field(n,scale):
    dim = max(2,round(n/scale))
    return cv2.resize(rng.standard_normal((dim,dim),dtype='f'),(n,n),interpolation=cv2.INTER_CUBIC)

def relief(a,scale):
    size = a.shape[0]
    low = cv2.resize(a,(size//scale,size//scale),interpolation=cv2.INTER_AREA)
    return a-cv2.resize(low,(size,size),interpolation=cv2.INTER_CUBIC)

def rock(a,cell):
    n = len(a)
    gy,gx = np.gradient(a,cell)
    slope = smooth(.39,.97,np.hypot(gx,gy))
    joints = field(n,5)*.19 + field(n,2)*.13 + field(n,1)*.055
    beds = np.sin(a/(cell*1.45)+field(n,22)*.6)
    return a+cell*slope*(joints+.27*beds+relief(a,6)/cell*.23)

def forest():
    im = np.array(Image.open(data/'farA.webp').convert('L'),dtype='f')/255
    return im[len(im)//2:,len(im)//2:].copy()

def pines(ground,cover):
    x = rng.integers(4,4092,420000)
    z = rng.integers(4,4092,len(x))
    h = ground[z,x]
    wood = sample(cover,(x-2048).reshape(-1,1000),(z-2048).reshape(-1,1000),6).ravel()
    stand = smooth(1940,1670,h)*wood
    live = rng.random(len(x)) < stand
    x,z = x[live],z[live]
    top = rng.uniform(6,21,len(x))
    tree = np.zeros_like(ground)
    for i in range(-3,4):
        for j in range(-3,4):
            cap = top - np.hypot(i,j)*rng.uniform(5.2,8.4,len(x))
            np.maximum.at(tree,(z+j,x+i),cap)
    return tree

cover = forest()
near = np.load(root/'.cache/build/height_1m.npy')
base = sample(near,np.array([[eye[0]]]),np.array([[eye[1]]]))[0,0]+1.7
trees = pines(near,cover)
near = rock(near,1)
far = [rock(read('far1',1024),16),rock(read('far2',1024),48),rock(read('far3',512),220)]
cloud = sum(field(1536,s)*amplitude for s,amplitude in [(140,46),(53,26),(22,12),(10,6),(4,3),(2,1.5)])
cloud = cv2.GaussianBlur(cloud,(0,0),1.35)*.67 + 1656

def ground(x,z,canopy=False):
    reach = np.maximum(abs(x),abs(z))
    h = sample(near,x,z)
    if canopy:
        h += sample(trees,x,z)
    for a,cell,start,end in zip(far,(16,48,220),(1910,7230,22500),(2030,8010,24200)):
        if reach.max()>start:
            mix = smooth(start,end,reach)
            h += (sample(a,x,z,cell)-h)*mix
    return h

def mist(x,z):
    return sample(cloud,x,z,8)-smooth(4600,6200,np.hypot(x,z))*500

def scan():
    bearing = np.linspace(-1,1,cols,endpoint=False,dtype='f')
    bearing = bearing*1.86 + (np.pi-1.86)*bearing**9
    dx = (left[0]*np.sin(bearing)+forward[0]*np.cos(bearing)).astype('f')
    dz = (left[1]*np.sin(bearing)+forward[1]*np.cos(bearing)).astype('f')
    r = np.concatenate([np.arange(1,2200,.9),np.geomspace(2200,52000,2250)]).astype('f')
    depth = np.empty((rows+1,cols),'f')
    angle = np.empty_like(depth)
    v = np.linspace(0,1,rows+1,dtype='f')
    for k in range(0,cols,128):
        sl = slice(k,k+128)
        x = eye[0]+dx[sl,None]*r
        z = eye[1]+dz[sl,None]*r
        h = np.maximum(ground(x,z,True),mist(x,z))
        ridge = 52*smooth(-.58,-.93,np.cos(bearing[sl,None]))
        pitch = np.arctan((h-base-ridge)/r)
        for i,a in enumerate(pitch):
            hi = a.max()
            rays = hi - .42*v - (hi+np.pi/2-.42)*v**8
            j = np.searchsorted(np.maximum.accumulate(a),rays).clip(1,len(a)-1)
            t = ((rays-a[j-1])/np.maximum(1e-8,a[j]-a[j-1])).clip(0,1)
            depth[:,k+i] = np.where(rays<a[0],(h[i,0]-base-ridge[i,0])/np.minimum(-.01,np.tan(rays)),r[j-1]+(r[j]-r[j-1])*t)
            angle[:,k+i] = rays
    return bearing,angle,depth.clip(.01,52000),dx,dz

def sastrugi(x,z,r):
    sheet = rng.standard_normal((512,512),dtype='f')
    u = .86*x+.51*z
    v = .86*z-.51*x
    def noise(a,b):
        return cv2.remap(sheet,a.astype('f'),b.astype('f'),cv2.INTER_CUBIC,borderMode=cv2.BORDER_WRAP)
    curve = noise(u/28,v/12)*1.8 + noise(u/7,v/5)*.33
    across = v+curve
    ripple = noise(u/4,across/.61)
    drift = noise(u/15,across/2.5)
    reach = noise(u/65,across/16)
    lip = np.exp(-abs(ripple)*3.5)
    nearby = (ripple*.065 + drift*.083 + reach*.11 + (lip-.28)*.23)*smooth(225,20,r)
    distant = noise(u/7,across/1.7)*.042 + drift*.044 + reach*.054
    return nearby + distant*smooth(90,340,r)*smooth(2600,1100,r)

def light(x,z,r):
    h = ground(x,z)
    fog = mist(x,z)
    sea = smooth(-18,35,fog-h)
    size = np.maximum(1.,r*.0014)
    def surface(i,j):
        xx,zz = x+i*size,z+j*size
        return ground(xx,zz)*(1-sea)+mist(xx,zz)*sea
    left,right,up,down = surface(-1,0),surface(1,0),surface(0,-1),surface(0,1)
    nx,nz = (left-right)/(2*size),(up-down)/(2*size)
    ny = 1/np.sqrt(nx*nx+nz*nz+1)
    y = h*(1-sea)+fog*sea
    crest = (y-(left+right+up+down)*.25)/size
    exposure = (nx*sun[0]+nz*sun[1])*ny
    steep = ny-.05*exposure-.25*crest.clip(-.6,.6)
    def stratum(name,axis,period):
        relief = np.array(Image.open(root/f'public/textures/rock_{name}_normal.webp'),dtype='f')/255
        u = axis/period
        v = -(h + .06*x + .03*z + 4*np.sin(x*.025+z*.011))/period
        return cv2.remap(relief,(u*2048).astype('f'),(v*2048).astype('f'),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
    stone = stratum('strata',x-.73*z,115)*.68+stratum('face',z+.61*x,42)*.32
    ledge = np.sin(h*.34+x*.03+z*.017+stone[:,:,2]*2.6)*.047
    joints = smooth(.82,.3,ny)
    ledge += joints*((stone[:,:,1]-.5)*1.23+(stone[:,:,2]-.5)*.45)
    snow = smooth(.48,.76,steep+ledge+rng.standard_normal(r.shape,dtype='f')*.05)
    snow += (1-snow)*smooth(.63,.86,stone[:,:,1]+ledge*.6)*.87
    wood = sample(trees,x,z)
    spruce = smooth(.3,2.5,wood)
    distant = smooth(1860,2050,np.maximum(abs(x),abs(z))) * smooth(1860,1590,h)
    spruce += (sample(cover,x,z,6)*distant)*(rng.random(r.shape,dtype='f')*.8+.32)
    mineral = (.18 + .13*np.sin(h*.21+x*.013+z*.025)+.38*stone[:,:,2]+.25*(stone[:,:,0]-.5)).clip(.16,.68)
    albedo = (mineral+(.96-mineral)*snow)*(1-spruce.clip(0,1)*.93)
    albedo += (.89-albedo)*sea
    horizon = np.full_like(r,-.045)
    sky = np.zeros_like(r)
    for d in np.geomspace(3,19000,27):
        peak = ground(x+sun[0]*d,z+sun[1]*d)
        horizon = np.maximum(horizon,(peak-y-1.5)/d)
    for d in (42,210):
        hollow = (ground(x-d,z)+ground(x+d,z)+ground(x,z-d)+ground(x,z+d))*.25-y
        sky += (hollow/d).clip(-.5,.5)
    occlusion = (.91+.24*crest-.43*sky).clip(.31,1.08)
    direct = (exposure+.5*ny+joints*(stone[:,:,0]-.5)).clip(.04,1.08)
    direct += sea*(.65-direct)*.61
    wind = np.minimum(.31,(2200-h)*.0003+.095)
    threshold = np.maximum(np.arctan(horizon),wind.clip(0,.31))
    drift = sastrugi(x,z,r)*snow*(1-sea)
    direct = (direct+drift).clip(.03,1)
    ambient = (.25+.75*occlusion)*(ny*.27+.73+drift*.69)*albedo
    ambient += (1-sea)*joints*.083
    return np.stack([ambient,albedo*direct,threshold*2.4,np.log(r.clip(1))/11],axis=-1)

def pack():
    bearing,angle,depth,dx,dz = scan()
    print('skyline',angle[0,::128].round(3),flush=True)
    records = np.empty((rows+2,cols,4),'u1')
    records[0,:,:2] = np.rint((angle[0]+1)*24000).astype('<u2').view('u1').reshape(-1,2)
    records[0,:,2:] = np.rint((bearing+np.pi)*10000).astype('<u2').view('u1').reshape(-1,2)
    x = np.float32(eye[0])+dx*depth
    z = np.float32(eye[1])+dz*depth
    values = light(x,z,depth)
    records[1:] = np.rint(values.clip(0,1)*[127,127,63,255]) * [2,2,4,1]
    payload = zlib.compress(records.transpose(2,0,1).tobytes(),9)
    print('bytes',len(payload))
    if len(payload)>3000000:
        raise ValueError('Range over budget')
    (cache/'range.bin').write_bytes(records.tobytes())
    (root/'public/front/range.bin').write_bytes(payload)

pack()

