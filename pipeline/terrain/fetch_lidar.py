import requests, numpy as np, time
from concurrent.futures import ThreadPoolExecutor
E0,N0,S=988400,6569750,4096
L={'mnt':"IGNF_LIDAR-HD_MNT_ELEVATION.ELEVATIONGRIDCOVERAGE.LAMB93",'mns':"IGNF_LIDAR-HD_MNS_ELEVATION.ELEVATIONGRIDCOVERAGE.LAMB93",'mnh':"IGNF_LIDAR-HD_MNH_ELEVATION.ELEVATIONGRIDCOVERAGE.LAMB93",'dem':"ELEVATION.ELEVATIONGRIDCOVERAGE.HIGHRES"}
def get(l,x0,y0,s,n):
    u=f"https://data.geopf.fr/wms-r/wms?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&LAYERS={L[l]}&STYLES=&CRS=EPSG:2154&BBOX={x0},{y0},{x0+s},{y0+s}&WIDTH={n}&HEIGHT={n}&FORMAT=image/x-bil;bits=32"
    for k in range(6):
        try:
            r=requests.get(u,timeout=90)
            if len(r.content)==n*n*4: return np.frombuffer(r.content,'<f4').reshape(n,n)
        except Exception: pass
        time.sleep(1.5*(k+1))
    raise Exception((l,x0,y0,r.content[:200]))
A={k:np.zeros((S,S),'f4') for k in L}
def job(a):
    l,i,j=a; t=get(l,E0+j*1024,N0+i*1024,1024,1024); A[l][S-(i+1)*1024:S-i*1024,j*1024:(j+1)*1024]=t
jobs=[(l,i,j) for l in L for i in range(4) for j in range(4)]
with ThreadPoolExecutor(8) as ex: list(ex.map(job,jobs))
for k,a in A.items(): np.save(f'{k}_1m.npy',a); print(k,a[a>-1000].min(),a.max(),'nodata',(a<-1000).mean())
# village half metre surface
VX,VY=990300,6572200; n=3; V={k:np.zeros((n*1024,n*1024),'f4') for k in('mns','mnt')}
def jv(a):
    l,i,j=a; V[l][(n-1-i)*1024:(n-i)*1024,j*1024:(j+1)*1024]=get(l,VX+j*512,VY+i*512,512,1024)
with ThreadPoolExecutor(8) as ex: list(ex.map(jv,[(l,i,j) for l in V for i in range(n) for j in range(n)]))
for k,a in V.items(): np.save(f'v_{k}_05.npy',a); print('village',k,a.min(),a.max())
