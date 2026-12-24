from loom import *
from trim import Asset


def granule(at,n,r,large=False):
    tangent = unit(np.cross(n,[0,1,.03]))
    across = np.cross(n,tangent)
    count = 9 if large else 5
    a = line(0,2*pi,count+1)[:,None]
    span = 1.48 if large else .89
    profile = [(.68,-.44),(1,.19),(.78,.68),(.41,.95),(.045,.98)] if large else [(.83,-.4),(1,.36),(.06,1)]
    shape = span*cos(a)*tangent+.81*sin(a)*across
    rows = []
    for width,z in profile:
        q = shape*width*rng.uniform(.75,1.22,(count+1,1))+n*(z+rng.uniform(-.14,.14,(count+1,1)))
        q[-1] = q[0]
        rows.append(at+r*(q+z*.24*tangent))
    grid('powder',np.array(rows))


def drift(at,n,scale):
    u = unit(np.cross(n,[0,1,.03]))
    v = np.cross(n,u)
    granule(at,n,scale,True)
    for i in range(12):
        a,b = rng.normal(.48,1.13),rng.normal(0,.48)
        height = max(0,1-(a/1.53)**2-(b/.92)**2)**.5
        radius = rng.uniform(.16,.48)
        granule(at+scale*(u*a+v*b+n*height*.83),n,radius*scale)


def on_cloth(p,n,side,pinch,pressed):
    fold = np.linalg.norm(np.gradient(n,axis=1),axis=2)
    seam = np.arange(len(p))[:,None]
    pocket = (seam==6)|(seam==7)|(seam==10)|(seam==11)
    concave = np.sum(np.gradient(np.gradient(p,axis=1),axis=1)*n,axis=2)
    trap = (pocket&(fold>.07))|(concave>.08)
    eligible = trap&(n[...,2]>.43)&(p[...,1]<83)&(p[...,2]>-74)&(abs(p[...,0])>54)
    rows,cols = np.where(eligible)
    weight = (.1+pinch+.13*(1-pressed))[cols]*(.1+fold[rows,cols])
    for i in rng.choice(len(rows),9 if side==-1 else 6,p=weight/weight.sum()):
        j,k = rows[i],cols[i]
        drift(p[j,k],n[j,k],rng.uniform(.45,1.18))
    for i in rng.choice(len(rows),110 if side==-1 else 75,p=weight/weight.sum()):
        j,k = rows[i],cols[i]
        grain = p[j,k]+rng.uniform(-.46,.46)*(p[j,k+1]-p[j,k])
        granule(grain,n[j,k],.10+.34*rng.random()**2)


def on_wool():
    points = np.concatenate([p for p,_,_ in groups['knit']])
    normals = np.concatenate(yarn_normals)
    x,y,z = points.T
    visible = (abs(x)<54)&(y<43)&(z<-28)&(z>-66)&(normals[:,2]>.18)&(normals[:,1]<-.18)
    crest = z+46+15*(1-exp(-(x/27)**2))
    weight = visible*exp(-((crest-5)/7)**2)*(.24+.76*sin(x*.31+z*.21)**4)
    idx = rng.choice(len(x),410,p=weight/weight.sum(),replace=False)
    for i in idx:
        radius = .12+.37*rng.random()**2
        granule(points[i]-.14*radius*normals[i],normals[i],radius)


def on_helmet():
    shell = Asset(OUT/'shell.glb')
    p,f,_ = shell.parts['trim']
    tri = (p[:,[0,2,1]]*[1,-1,1])[f]
    a,b,c = tri.transpose(1,0,2)
    cross = np.cross(b-a,c-a)
    normal = unit(cross)
    x,y,z = tri.mean(1).T
    area = np.linalg.norm(cross,axis=1)
    for vents,count in [(True,14),(False,26)]:
        zone = (z>72)&(z<111) if vents else (z>36)&(z<62)
        prob = zone*(y<67)*area*sat((normal[:,2]-.44)*3)*(.52-.45*np.tanh(x/64))
        if vents:
            prob *= area>4
        for i in rng.choice(len(tri),count,p=prob/prob.sum()):
            at = rng.dirichlet([1.7,1.7,1.7])@tri[i]
            drift(at,normal[i],rng.uniform(1.5,2.7) if vents else rng.uniform(.41,1.08))
