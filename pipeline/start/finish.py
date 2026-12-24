from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import sys, subprocess

work=Path(sys.argv[1])
scans=Path('.cache/fac/scans')
target=Path('public/textures')
def store(name,arr,q=94):
    pix=np.clip(arr*255+.5,0,255).astype('uint8')
    Image.fromarray(pix).save(work/(name+'.webp'),quality=q,method=5)
    (target/('start_'+name+'.webp')).write_bytes((work/(name+'.webp')).read_bytes())

def detail():
    rng=np.random.default_rng(381)
    strips=[]
    for name,edges,turned in [
        ('weathered_brown_planks',[1,20,60,99,138,178,217,257,297,337,376,415,455,493],False),
        ('brown_planks_09',[0,109,218,327,438],False),
        ('wood_planks_grey',[1,100,204,306,410,511],True),
        ('weathered_planks',[30,85,143,201,258,314,372,429,487],True)
    ]:
        def scan(kind):
            im=cv2.imread(str(scans/(name+'_'+kind+'.jpg')))[:,:,::-1].astype('f')/255
            return im.transpose(1,0,2) if turned else im
        src=scan('diff')
        relief=scan('nor')
        light=(relief[:,:,1 if turned else 0]-.5)*.51+(relief[:,:,0 if turned else 1]-.5)*1.77
        for a,b in zip(edges,edges[1:]):
            if b-a<35: continue
            region=slice((a+3)*2,(b-3)*2)
            s=src[region].copy()
            l=s.mean(2)
            grain=l-cv2.GaussianBlur(l,(0,0),2)
            s=(s/np.maximum(s.mean((0,1)),.1)-1)*.69+.53+grain[:,:,None]*1.67+light[region,:,None]
            strips.append(s)
    result=[]
    for idx in (0,17,2,15,12,25,13,5,19,11,27,22,8,14,1,21):
        a=cv2.resize(strips[idx],(1728,120),interpolation=cv2.INTER_CUBIC)
        for _ in range(rng.integers(18,55)):
            x=rng.integers(-140,1728)
            y=rng.integers(0,120)
            length=rng.integers(24,318)
            p=np.array([[x+int(t*length/19),y+int(np.sin(t*.3)*1.12)] for t in range(20)],np.int32)
            mask=np.zeros(a.shape[:2],'f')
            cv2.polylines(mask,[p],False,float(rng.uniform(.012,.097)),1)
            a+=np.roll(mask,1,axis=0)[:,:,None]-mask[:,:,None]*1.9
        a+=rng.normal(0,.022,a.shape[:2])[:,:,None]
        result.append(a)
    store('timber',np.vstack(result)[::-1],94)

for arg in sys.argv[2:]:
    if arg=='detail':
        detail()
    elif arg=='model':
        subprocess.run(['node','.cache/tools/node_modules/gltfpack/cli.js','-i',work/'start.glb','-o','public/models/start.glb','-cc','-kn','-kv','-vpf','-vp','16','-vtf','-vt','16','-vn','10','-vc','8'],check=True)
    else:
        light=np.load(work/(arg+'.npy'))
        # Supersample the seams, bolts and shadows in scene-linear light.
        # Keep both resident atlases at 1536², including on the low tier.
        if light.shape[:2]==(3072,3072):
            light=cv2.resize(light,(1536,1536),interpolation=cv2.INTER_AREA)
        encoded=(np.maximum(light,0)/6)**.25
        store(arg,cv2.bilateralFilter(encoded,3,.042,.82),97)
