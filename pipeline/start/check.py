from pathlib import Path
import numpy as np
import json
import struct
import sys
from PIL import Image

def glb(path):
    payload=path.read_bytes()
    end=20+struct.unpack_from('<I',payload,12)[0]
    return json.loads(payload[20:end]),payload[end+8:]

source,buffer=glb(Path(sys.argv[1])/'start.glb')
def vertices(mesh):
    pos=source['accessors'][mesh['primitives'][0]['attributes']['POSITION']]
    offset=source['bufferViews'][pos['bufferView']]['byteOffset']+pos.get('byteOffset',0)
    return np.frombuffer(buffer,'<f4',pos['count']*3,offset).reshape(-1,3)

for mesh in source['meshes']:
    if not mesh['name'].startswith('leaf'): continue
    i=int(mesh['name'][-1])
    axis=(-1.254,1.254,1.446,3.954)[i]
    x,y,z=vertices(mesh).T
    a=np.linspace(0,np.pi*.508,121)[:,None]*(1-2*(i%2))
    u=axis+(x-axis)*np.cos(a)+(z+3.384)*np.sin(a)
    v=-3.384-(x-axis)*np.sin(a)+(z+3.384)*np.cos(a)
    clearance=(y-(.485*v-u*(.064-.0027*v)+.0025*u*u)).min()
    free=np.abs(u[-1]-2.7*(i//2)).min()
    print(mesh['name'],'ground',round(clearance,4),'rider',round(free,4))
    assert clearance>.055 and free>=1.1
    assert np.abs(u-1.35).min()>.01

model=Path('public/models/start.glb')
packed,_=glb(model)
tris=0
for mesh in packed['meshes']:
    assert len(mesh['primitives'])==1
    primitive=mesh['primitives'][0]
    assert {'TEXCOORD_0','TEXCOORD_1','COLOR_0','NORMAL','POSITION'}<=primitive['attributes'].keys()
    tris+=packed['accessors'][primitive['indices']]['count']//3

textures=list(Path('public/textures').glob('start_*.webp'))
memory=0
for path in textures:
    w,h=Image.open(path).size
    while True:
        memory+=w*h*4
        if w==1 and h==1:break
        w,h=max(1,w//2),max(1,h//2)
total=sum(path.stat().st_size for path in [model,*textures])
cards=2*(29+5*15)
print(tris,'triangles +',2*cards,'atmosphere,',memory,'RGBA8 bytes with mips,',total,'bytes on disk')
assert total<=9_000_000 and memory<=43_000_000 and tris+2*cards<=120_000
