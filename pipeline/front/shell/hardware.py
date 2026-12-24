import numpy as np
from numpy import sin, cos, pi, linspace

rng = np.random.default_rng(1719)


def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)


def loop(width,height,r,steps=4):
    u = []
    for i in range(4):
        a = linspace(i*pi/2,(i+1)*pi/2,steps)
        u.extend(zip((width-r)*np.sign(cos(a.mean()))+r*cos(a),
                     (height-r)*np.sign(sin(a.mean()))+r*sin(a)))
    return np.array(u+[u[0]])


def tube(grid,name,path,r,n=5):
    z = unit(np.gradient(path,axis=0))
    x = unit(np.cross(z,np.eye(3)[np.argmin(abs(z[0]))]))
    y = np.cross(z,x)
    a = linspace(0,2*pi,n+1)[:,None]
    p = path[:,None]+r*(x[:,None]*cos(a)+y[:,None]*sin(a))
    grid(name,p*.001,frost=.52)


def fitting(grid,centre,normal):
    n = unit(np.asarray(normal))
    u = unit(np.cross([0,0,1],n))
    v = np.cross(n,u)

    def put(x,y,z):
        return centre+np.stack(np.broadcast_arrays(x,y,z),-1)@np.stack([u,v,n])

    def box(name,at,width,height,depth,r,bevel=.65,steps=4):
        w,h,t = width/2,height/2,depth/2
        b = min(t*.8,bevel,r*.96)
        x,y,z = at
        profile = [(b,-t),(.27*b,-t+.28*b),(0,-t+b),(0,t-b),(.27*b,t-.28*b),(b,t)]
        sections = [loop(w-i,h-i,r-i,steps) for i,j in profile]
        sections = [sections[0]*.001]+sections+[sections[-1]*.001]
        height = np.array([-t]+[j for i,j in profile]+[t])[:,None]
        a,c = np.moveaxis(sections,-1,0)
        grid(name,put(x+a,y+c,z+height)*.001,frost=.39)

    def screw(x,y,z,r):
        a = linspace(0,2*pi,25)+rng.random()
        inner = 1/cos((a%(pi/3))-pi/6)
        section = [(1,-.34),(1,-.09),(.95,0),(.81,.09),(.49,.14),(.35*inner,.14),(.32*inner,.07),(.32*inner,-.09),(.001,-.09)]
        p = [put(x+r*k*cos(a),y+r*k*sin(a),z+r*h) for k,h in section]
        grid('hardware',np.array(p)*.001,frost=.36)
    return put,box,screw


def details(grid):
    for side in [-1,1]:
        put,box,screw = fitting(grid,[96*side,67,1],[side,-.53,-.08])
        box('trim',(0,0,-2.3),29,49,9,6,1.9,6)
        box('frame',(-3*side,0,1.75),21,43,4,5,1.35)
        box('trim',(9*side,0,2.4),4.8,46,6,2.25,1.35)
        for z in (-15,15):
            screw(-3*side,z,4.3,3.45)
        for z in np.arange(-8,9,2.28):
            box('trim',(-2*side,z,3.72),9-.29*abs(z),1.22,1.15,.52,.4,2)
        put,box,screw = fitting(grid,[86*side,130,-36],[side,-.14,-.09])
        box('foam',(0,-1,0),96,103,27,39,11,8)
        box('trim',(0,0,11),82,92,11,35,5,7)
        box('liner',(0,-1,15),73,83,10,31,4,7)
        box('foam',(0,-3,18),62,74,7,29,3,6)
        screw(-19*side,-23,20,4.8)
    put,box,screw = fitting(grid,[0,305,25],[0,1,-.085])
    box('trim',(0,0,-4),25,83,12,7,2.6)
    box('frame',(0,0,2),19,77,4,4,1.6)
    for y in [-32,32]:
        screw(0,y,4.1,3.7)
    put,box,screw = fitting(grid,[-120.7,146,11],[-1,-.039,-.21])
    for x in [-12,0,12]:
        box('hardware',(x,0,1.06),3.8,51,3.65,1.8,1.48)
    for y in [-24,24]:
        box('hardware',(0,y,1.45),27,4.2,3.65,1.95,1.6)
    for i in range(72):
        a = rng.uniform(1.04,1.4)
        t = linspace(0,1,6)
        z = .012-.0168*cos(a)-.0225
        k = np.sqrt(1-((z-.04)/.13)**2)
        path = np.array([-(121*k+2.8)*sin(a),152-(150*k+2.8)*cos(a),z*1000])
        path = path+np.outer(t,[rng.uniform(-2,.8),rng.uniform(-4,4),-rng.exponential(1.45)])
        path += rng.normal(0,.19,path.shape)
        tube(grid,'thread',path,.068,3)


def vents(grid,p,sites,hood,uv=None):
    keep = np.ones(np.subtract(p.shape[:2],1),bool)
    for i,j,h,w in sites:
        keep[i:i+h,j:j+w] = False
        patch = p[i:i+h+1,j:j+w+1]
        ring = np.concatenate((patch[0,:-1],patch[:-1,-1],patch[-1,:0:-1],patch[:0:-1,0],patch[0,:1]))
        mid = np.mean(ring[:-1],0)
        axis = unit(patch[0,-1]-patch[0,0])
        normal = unit(np.cross(axis,patch[-1,0]-patch[0,0]))
        up = np.cross(normal,axis)
        width = np.linalg.norm(patch[0,-1]-patch[0,0])*.366
        height = np.linalg.norm(patch[-1,0]-patch[0,0])*.315
        x = (ring-mid)@axis/width
        y = (ring-mid)@up/height
        scale = (x**6+y**4)**(1/6)
        rim = (x[:,None]*axis*width+y[:,None]*up*height)/scale[:,None]
        depth = .006 if hood else .0034
        edge = [mid+rim*r+normal*z for r,z in [(1.13,.00056),(1.03,.00071),(.96,.0005),(.9,-.00015),(.88,-depth)]]
        if hood:
            body = np.stack([ring]+edge[:-1])
            centre = np.array([0,.152,.04])
            axes = np.array([.121,.15,.13])
            body[1:] = centre+unit((body[1:]-centre)/axes)*axes
            body[1:] += np.array([.00004,.00016,-.00008,-.00061])[:,None,None]*normal
            grid('helmet',body,uv(body),frost=np.array([.38,.4,.56,.6,.42])[:,None])
            grid('trim',np.stack([body[-1],edge[-1]]),frost=.22)
        else:
            grid('frame',np.stack([ring]+edge),frost=np.array([.35,.61,.73,.52,.28,.13])[:,None])
        back = np.array([mid+rim*r-normal*depth for r in [.93,.01]])
        grid('liner' if hood else 'foam',back,frost=.16)
        if hood:
            for x0 in np.arange(-.92,.94,.135):
                ends = np.array([-1.12,1.12])[:,None]
                rod = mid+axis*x0*width+ends*height*up-normal*(depth-.00062)
                tube(grid,'trim',rod*1000,.24,4)
            for y0 in linspace(-.81,.81,5):
                ends = np.array([-1.08,1.08])[:,None]
                rod = mid+up*y0*height+ends*width*axis-normal*(depth-.00065)
                tube(grid,'trim',rod*1000,.22,4)
    return keep
