from pathlib import Path
import numpy as np
from numpy import sin, cos, pi, exp
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.ndimage import map_coordinates

out = Path(__file__).resolve().parents[3]/'.cache/front/cloth'
out.mkdir(parents=True, exist_ok=True)


def vec(*args):
    return np.stack(np.broadcast_arrays(*args),-1)


class Draper:
    def __init__(self):
        self.vertices, self.pattern, self.links, self.bends, self.pins = [], [], [], [], []

    def panel(self,cut,placed):
        start = len(self.vertices)
        self.vertices.extend(placed.reshape(-1,3))
        self.pattern.extend(cut.reshape(-1,2))
        ids = np.arange(start,len(self.vertices)).reshape(cut.shape[:2])
        hem = np.ones_like(ids,dtype=float)
        hem[-3:] = 2.2
        for a,b in [(ids,hem),(ids.T,hem.T)]:
            self.links.append((a[1:],a[:-1],120*b[1:]))
            self.bends.append((a[2:],a[1:-1],a[:-2],2.5*b[1:-1]**2))
        for a in (ids,ids[::-1]):
            self.links.append((a[1:,1:],a[:-1,:-1],24*hem[1:,1:]))
        return ids

    def sew(self,a,b):
        self.links.append((a,b,np.full(len(a),-500.)))

    def pin(self,ids,target,strength):
        self.pins.append((ids,target,strength))

    def solve(self):
        p = np.array(self.vertices)
        cut = np.array(self.pattern)
        def columns(data):
            return [np.concatenate([q.ravel() for q in row]) for row in zip(*data)]
        def difference(idx,coeff):
            n = len(idx[0])
            return coo_matrix((np.repeat(coeff,n),(np.tile(np.arange(n),len(idx)),np.concatenate(idx))),
                              shape=(n,len(p))).tocsr()
        i,j,k = columns(self.links)
        rest = np.where(k>0,np.linalg.norm(cut[i]-cut[j],axis=1),0)
        edge = difference([i,j],[1.,-1.])
        a,b,c,bend = columns(self.bends)
        curve = difference([a,b,c],[1.,-2.,1.])
        weight = np.zeros(len(p))
        hold = np.zeros_like(p)
        for ix,goal,w in self.pins:
            weight[ix] += w
            hold[ix] += w*goal
        mass = 1.6
        force = edge.T@diags(abs(k))
        matrix = diags(weight+mass)+force@edge+curve.T@diags(bend)@curve
        solve = splu(matrix.tocsc()).solve
        speed = np.zeros_like(p)
        for frame in range(105):
            prev = p
            inertia = mass*(p+.90*speed+[.006,.0,-.045])+hold
            for _ in range(4):
                d = edge@p
                spring = d*(rest/np.maximum(1.e-8,np.linalg.norm(d,axis=1)))[:,None]
                p = solve(inertia + force@spring)
                self.collide(p)
            speed = p-prev
        return p

    def collide(self,p):
        x,y,z = p.T
        side = np.arange(len(p))>=self.hood_start
        def obstacle(cx,cy,cz,rx,ry,rz):
            d = vec((x-cx)/rx,(y-cy)/ry,(z-cz)/rz)
            r = np.linalg.norm(d,axis=1)
            p[:] += d*vec(rx,ry,rz)*np.maximum(1/r-1,0)[:,None]
        pad = 6*side
        obstacle(0,128,-73,81+pad,114+pad,91+pad)
        obstacle(0,126,-88,82+pad*2,118+pad*1.6,50+pad)
        obstacle(0,143,-144,76+pad,95+pad,106)
        for s in (-1,1):
            obstacle(s*87,124,-10,27+pad,73+pad,70+pad)
            obstacle(s*144,143,-205,120,146,94)
        strap = exp(-((abs(x)-129)/23)**4-((y-70)/70)**4)
        z[:] = np.maximum(z,-160+41*exp(-((y-130)/110)**2))
        z[:] -= np.maximum(0,z+105)*strap*np.clip((-z-89)/12,0,1)*.14


def pattern():
    drape = Draper()
    parts = {}
    for hood in (False, True):
        if hood:
            drape.hood_start = len(drape.vertices)
        rows, cols = (26,67) if hood else (17,67)
        v,u = np.mgrid[0:1:complex(rows),0:1:complex(cols)]
        angle = pi*u
        for sign in [-1,1]:
            base = vec(101*sin(angle),126-120*cos(angle),-141+17*sin(angle)-6*cos(angle))
            if hood:
                width = 355+v*107
                cut = vec((u-.5)*width,v*(104+19*u)-34*sin(angle))
                top = vec(143*sin(angle),135-137*cos(angle),-102+73*sin(angle)-4*u)
            else:
                width = 355+v*5
                cut = vec((u-.5)*width,v*(58+12*u)-15*sin(angle))
                top = vec(104*sin(angle),123-117*cos(angle),-88+61*sin(angle)-4*u)
            cut[...,1] += (17 if hood else 12)*v*sin(angle)
            p = (1-v[...,None])*base+v[...,None]*top
            p += vec(sin(angle),-cos(angle),0)*(sin(pi*v)*(3*sin(4*pi*v+7*u+sign)+(12 if hood else 2)))[...,None]
            p[...,0] *= sign
            ids = drape.panel(cut,p)
            drape.pin(ids[0],p[0],60)
            drape.pin(ids[:,0],p[:,0],34)
            if hood:
                drape.sew(ids[0],parts[False,sign][0])
                for ix,offset in [(7,[0,3,-6]),(15,[sign*2,-2,sign*3-5]),(23,[-sign*8,6,-6]),(31,[sign*6,1,-12])]:
                    drape.pin(ids[-1,ix],p[-1,ix]+offset,17)
                ix = 18 if sign>0 else 19
                drape.pin(ids[-6:-3,ix],p[-6:-3,ix]+[-sign*3,-8,-14],22)
                ix = 25-sign*2
                drape.pin(ids[5:11,ix],p[5:11,ix]+[-sign*7,0,-8],15)
            else:
                drape.pin(ids[-1,::4],p[-1,::4],14)
            if sign==1:
                drape.sew(ids[:,-1],parts[hood,-1][:,-1])
                drape.sew(ids[:,0],parts[hood,-1][:,0])
            parts[hood,sign] = ids
    position = drape.solve()
    result = {}
    for (hood,sign),idx in parts.items():
        key = ('hood' if hood else 'stand')+str(sign)
        points = position[idx]
        print(key,np.round(points[-1,:34:4],1))
        sample = np.mgrid[0:len(idx)-1:complex(2*len(idx)-1),0:66:133j]
        def refine(p):
            return vec(*(map_coordinates(a,sample,mode='nearest') for a in p.transpose(2,0,1)))
        result[key] = refine(points)
        result[key+'uv'] = refine(np.array(drape.pattern)[idx])
    np.savez(out/'sewn.npz',**result)


if __name__=='__main__':
    pattern()
