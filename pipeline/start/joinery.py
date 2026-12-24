from math import pi, sin, cos, hypot, ceil, tau
from mathutils import Vector as V
from random import Random
import numpy as np
import bpy

rng = Random(4169)
r = rng.uniform
X,Y,Z = V((1,0,0)), V((0,1,0)), V((0,0,1))
iron = (.062,.057,.053)
rust = (.215,.095,.048)
brass = (.445,.237,.088)
black = (.029,.032,.035)
red = (.44,.039,.012)
snow = (.82,.88,.96)
oak = (.221,.161,.116)
fir = (.168,.134,.104)
parts = {}
charts = []
size = 3072
margin = 4
active = 'lodge'

def tint(c, k):
    return tuple(i*k for i in c)

def grid(rows, col, density, tag=0, grain=None, shade=None, smooth=False):
    m,n=len(rows),len(rows[0])
    points=[V(p) for row in rows for p in row]
    faces=[]
    for j in range(m-1):
        for i in range(n-1):
            k=j*n+i
            faces.append((k,k+1,k+n+1,k+n))
    def arc(lines):
        a=np.mean([[ (b-a).length for a,b in zip(line,line[1:]) ] for line in lines],axis=0)
        return np.cumsum(np.r_[0,a])
    u=arc(rows)
    v=arc(list(zip(*rows)))
    uv=np.array([(x,y) for y in v for x in u])
    if grain is None:
        detail=uv*.74+np.array([r(0,.94),r(0,.86)])
    else:
        detail=grain(uv)
    if u[-1]<v[-1]:
        uv=uv[:,::-1].copy()
    if shade is None:
        shade=[1]*len(points)
    colors=[(*tint(col,k),1) for k in shade]
    patch=(points,faces,uv,detail,colors,tag,smooth)
    parts.setdefault(active,[]).append(patch)
    charts.append((uv,density,uv[-1].copy()))

def pack():
    # Leave room for the extended texels on both sides, plus half a
    # texel per edge to put the light-map seams on pixel centres.
    pad=margin*2+1
    def layout(scale,save=False):
        boxes=[]
        for uv,density,wh in charts:
            w,h=np.maximum(1,np.ceil(wh*scale*density)).astype(int)
            boxes.append((w+pad,h+pad,uv,wh))
        rows=[]
        height=0
        for w,h,uv,wh in sorted(boxes,key=lambda a:(-a[1],-a[0])):
            if w>size: return size+1
            row=next((row for row in reversed(rows) if row[0]+w<=size),None)
            if row is None:
                row=[0,height]
                rows.append(row)
                height+=h
            if save:
                uv[:]=(uv/np.maximum(wh,1e-8)*(w-pad,h-pad)+row+pad*.5)/size
            row[0]+=w
        return height
    lo,hi=0,150
    for i in range(12):
        mid=(lo+hi)/2
        if layout(mid)<=size: lo=mid
        else: hi=mid
    assert lo>10
    print('Baking',len(charts),'charts at',lo,'px/m',layout(lo,True))
    
def board(a,b,width,depth,face=Z,col=fir,bevel=.007,d=1,wood=True,segments=None,tag=0):
    a,b=V(a),V(b)
    along=(b-a).normalized()
    across=face.cross(along).normalized()
    front=along.cross(across)
    assert front.length>.9
    w,h=width/2,depth/2
    e=min(bevel,w*.74,h*.74)
    knots=segments or (max(2,ceil((b-a).length/.44)) if wood else 1)
    color=tint(col,r(.7,1.32)) if wood else col
    ring=[(-w+e,-h),(w-e,-h),(w,-h+e),(w,h-e),(w-e,h),(-w+e,h),(-w,h-e),(-w,-h+e)]
    q=[]
    for j in range(knots+1):
        c=a.lerp(b,j/knots)
        s=e*.31 if wood else 0
        wear=Random(1724+int(a.x*17451)+j)
        chip=[wear.uniform(-.004,.005)+(.009 if wear.random()<.11 else 0) for _ in range(2)] if wood and active.startswith('leaf') and along.y>.95 else [0,0]
        q.append([c+across*(x+r(-s,s)+(chip[0] if x<0 else -chip[1]))+front*(y+r(-s,s)) for x,y in ring])
    seed=r(0,.96)
    grain=rng.randrange(16)
    for i in range(0,8,2):
        rows=[[row[k%8] for row in q] for k in (i+2,i+1,i)]
        def timber(uv):
            return np.column_stack((uv[:,0]/r(2.0,3.9)+seed,((grain+i)%16+.045+.91*uv[:,1]/max(uv[-1,1],.0001))/16))
        shape=[1.18 if wood else 1.22,1,1]
        grid(rows,color,d*(1 if i==4 else .75 if i in (2,6) else .55),1 if wood else tag,timber if wood else None, [q for q in shape for _ in rows[0]])
    for end,sign in ((0,-1),(-1,1)):
        rim=q[end]
        if sign<0: rim=rim[::-1]
        grid([[rim[i] for i in line] for line in [[0,1,2],[7,6,3]]],tint(color,.7),d*.48,tag)
        grid([[rim[i] for i in line] for line in [[6,3],[5,4]]],tint(color,.66),d*.48,tag)

def lathe(a,b,profile,col,steps=12,d=1,tag=0,shade=None,cap=True):
    a,b=V(a),V(b)
    axis=(b-a).normalized()
    y=axis.orthogonal().normalized()
    z=axis.cross(y)
    points=[]
    if cap:
        profile=[(profile[0][0],.00005),*profile,(profile[-1][0],.00005)]
        if shade: shade=[shade[0],*shade,shade[-1]]
    for t,rad in profile:
        c=a.lerp(b,t)
        points.append([c+(y*cos(tau*i/steps)+z*sin(tau*i/steps))*rad for i in range(steps+1)])
    grid(points,col,d,tag,None,[v for v in shade for _ in points[0]] if shade else None,True)

def rod(a,b,rad,col=iron,steps=10,d=1,tag=0):
    lathe(a,b,[(0,rad),(1,rad)],col,steps,d,tag)

def tube(path,rad,col=iron,n=7,d=1):
    p=list(map(V,path))
    rows=[]
    f=(p[1]-p[0]).orthogonal().normalized()
    for i,c in enumerate(p):
        axis=(p[min(i+1,len(p)-1)]-p[max(0,i-1)]).normalized()
        g=axis.cross(f).normalized()
        f=g.cross(axis)
        rows.append([c+(f*cos(tau*j/n)+g*sin(tau*j/n))*rad for j in range(n+1)])
    grid(rows,col,d,smooth=True)

def build():
    pack()
    objects={}
    for name,patches in parts.items():
        points,faces,uv0,uv1,colors,tags,smooth=[],[],[],[],[],[],[]
        for ps,fs,uv,detail,cs,tag,rounding in patches:
            start=len(points)
            points.extend((p.x,-p.z,p.y) for p in ps)
            faces.extend(tuple(start+i for i in f) for f in fs)
            uv0.extend(uv)
            uv1.extend(detail)
            colors.extend(cs)
            tags.extend([(tag/255,0,0,1)]*len(ps))
            smooth.extend([rounding]*len(fs))
        mesh=bpy.data.meshes.new(name)
        mesh.from_pydata(points,[],faces)
        mesh.polygons.foreach_set('use_smooth',smooth)
        index=np.ravel(faces)
        for label,values in [('Light',uv0),('Detail',uv1)]:
            mesh.uv_layers.new(name=label).data.foreach_set('uv',np.asarray(values,dtype='f')[index].ravel())
        for label,values in [('Tint',colors),('Code',tags)]:
            mesh.color_attributes.new(name=label,type='FLOAT_COLOR',domain='POINT').data.foreach_set('color',np.asarray(values,dtype='f').ravel())
        mesh.color_attributes.active_color_index=1
        mesh.uv_layers.active_index=0
        mesh.uv_layers[0].active_render=True
        ob=bpy.data.objects.new(name,mesh)
        bpy.context.collection.objects.link(ob)
        ob.select_set(True)
        objects[name]=ob
    print('Triangles',sum(len(o.data.polygons)*2 for o in objects.values()))
    return objects
