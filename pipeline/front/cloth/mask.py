from loom import *
import measure as M


def contact(p):
    def ellipsoid(spec):
        size = np.array(spec['size'])*1000
        return (np.linalg.norm((p-np.array(spec['at'])*1000)/size,axis=-1)-1)*size.min()
    def blend(a,b,k):
        h = sat(.5+.5*(b-a)/k)
        return b+(a-b)*h-k*h*(1-h)
    a,b = [np.array(M.NOSE[k])*1000 for k in ('a','b')]
    t = sat(((p-a)@(b-a))/((b-a)@(b-a)))
    nose = np.linalg.norm(p-a-(b-a)*t[...,None],axis=-1)-(10+2.5*t)
    skull = blend(ellipsoid(M.CRANIUM),ellipsoid(M.JAW),40)
    a,b = [np.array(M.NECK[k])*1000 for k in ('a','b')]
    t = sat(((p-a)@(b-a))/((b-a)@(b-a)))
    neck = np.linalg.norm(p-a-(b-a)*t[...,None],axis=-1)-M.NECK['r']*1000
    return blend(blend(skull,nose,12),neck,30)-M.KNIT*1000


def fit(p):
    x,y,z = p.T
    top = sat((z+44+9*sat((abs(x)-16)/13))/13)
    ear = sat((y-60)/24)*sat((z+112)/22)
    top = np.maximum(top,ear*ear*(3-2*ear))
    sel = top>0
    q = p[sel].copy()
    ray = unit((q-[0,132,0])*[1,1,0])
    for _ in range(6):
        q -= ray*contact(q)[:,None]
    p[sel] += (q-p[sel])*top[sel,None]
    return p


def surface(u,v):
    a = u/72
    s,c = sin(a),cos(a)
    z = v+exp(-(u/27)**2-((v+60)/46)**2)*16+sin(a*3+.8)*1.8
    keys = [-234,-156,-132,-107,-80,-55,-30,0,49,86]
    w = np.interp(z,keys,[70,69,66,67,70,74,79,83,80,66])
    front = np.interp(z,keys,[96,82,68,27,21,24,32,36,42,63])
    back = np.interp(z,keys,[241,231,225,219,216,221,237,245,239,219])
    x = w*s
    nose = 20.8*exp(-(x/22)**2-((z+44)/29)**2)*sat(c*2)
    d = v+66+1.14*sin(a*4-.67)-3.4*exp(-((u+2)/12)**2)+2*sin(5*a)**2-4*(1-c)
    folds = (6.1+4.5*s*s)*exp(-(d/8.8)**2)-3.6*exp(-((d-10)/5.6)**2)
    roll = exp(-(u/71)**4)
    z += (3.15*exp(-((d-1)/5.4)**2)-1.94*exp(-((d-7)/4.7)**2))*roll
    folds += 1.6*exp(-((d-1)/6)**2)*roll
    folds += 3.7*exp(-((d+9)/16)**2)*s*s
    folds += sat((-z-86)/46)*(5*sin(.21*z+sin(5*a)+a)+2*sin(.43*z-3*a))
    folds += .43*sin(.26*v+.16*u)*cos(.31*u)+.45*cos(.45*v-.24*u)
    p = vec(x+s*folds, front+(back-front)*.5*(1-c)-c*folds-nose,z)
    return fit(p.reshape(-1,3)).reshape(p.shape)


def frame(u,v):
    p = surface(u,v)
    n = unit(np.cross(surface(u+.1,v)-p,surface(u,v+.1)-p))
    return p,n


def mask():
    u,v = np.meshgrid(line(-72*pi,72*pi,189),np.r_[line(-228,-90,35),line(-88,-24,47),line(-21,83,35)])
    p,n = frame(u,v)
    grid('merino',p-.19*n,vec(u,v)/39)
    path = np.array([[-1.5,-1.77,-.45],[-1.01,-1.64,.1],[-.44,-1.13,.66],
                     [-.55,-.03,1.06],[-.75,.96,.85],[-.69,1.77,-.12],[0,2.01,-.46]])
    path = np.vstack([path,path[-2::-1]*[-1,1,1]])
    centre,norm = [],[]
    for v in np.r_[np.arange(-132,-74,2.6),np.arange(-72.6,-53,2.18),np.arange(-50.9,-25,2.6)]:
        span = (30 if v < -93 else 35) if v < -39 else 10
        if v > -33:
            span = 5
        knots = path[:-1]+vec(np.arange(-span,span+1)[:,None]*3,v,0)
        u,t,d = np.vstack([knots.reshape(-1,3),[3*span+1.5,v-1.77,-.45]]).T
        if -81<v<-43:
            knots = np.column_stack([u,t,d])
            lo,hi = knots[:-1],knots[1:]
            before = np.vstack((lo[:1],lo[:-1]))
            after = np.vstack((hi[1:],hi[-1:]))
            mid = (9*(lo+hi)-before-after)/16
            u,t,d = np.vstack((stack([lo,mid],1).reshape(-1,3),hi[-1])).T
        d += .87*cos(2*pi*u/3)+.23*cos(pi*u/3)
        u += .47*sin(t*.13+u*.06)+.22*cos(.41*u+t*.19)+.10*sin(.8*u+t*.48)
        t += .43*sin(.21*u+.09*t)+.26*cos(.32*u+t*.36)
        p,n = frame(u,t)
        matting = exp(-(u/30)**2-((t+101)/19)**2)
        pressed = sat((p[:,1]-62)/24)
        d = d*(1-.48*matting-.41*pressed)-.2*matting-.45*pressed
        p += n*(d+.13*sin(u*1.13+.82*t)+.07*cos(u+t*2))[:,None]
        centre.append(p)
        norm.append(n)
        b = unit(np.gradient(p,axis=0))
        h = unit(np.cross(b,n))
        j = np.cross(h,b)
        dist = np.r_[0,np.linalg.norm(np.diff(p,axis=0),axis=1).cumsum()]
        phase = dist*.97+rng.random()*pi
        steps = 5 if -73<v<-57 else 4 if v>=-88 else 3
        r = line(0,2*pi,steps+1)
        for k in [0,pi]:
            theta = phase+k
            core = p+.311*(j*cos(theta[:,None])+h*sin(theta[:,None]))
            radius = .593+.06*sin(phase*2.26)+.058*cos(.8*u-.21*t)+.027*sin(5.1*u-3.2*t)
            tube = core[:,None]+radius[:,None,None]*(j[:,None]*cos(r[:,None])+h[:,None]*sin(r[:,None]))
            axis = unit(tube-core[:,None])
            twist = .18*sin(phase[:,None]*4.1+r*2)+.12*cos(dist[:,None]*7-r)
            yarn_normals.append(unit(axis+twist[...,None]*np.cross(b[:,None],axis)).reshape(-1,3))
            grid('knit',tube,vec(r/(2*pi),dist[:,None]/18+rng.random()))
    fuzz(np.concatenate(centre),np.concatenate(norm))
    for sign in [-1,1]:
        z = line(-137,-24,540)
        u = sign*(69+9*sin(.023*z)+2.2*sin(4.7*z))
        p,n = frame(u,z)
        cord('merino',p+n*1.5,.32,4,n)
        for w in [-2,2]:
            p,n = frame(sign*(69+9*sin(.023*z))+w,z)
            cord('merino',p+n*1.23,.63,5,n)


def fuzz(p,n):
    count = 59000
    x,y,z = p.T
    crest = exp(-((z+65-20*exp(-(x/26)**2))/6)**2)
    prob = .07+exp(-((z+54)/21)**2)*(.46+exp(-(x/30)**2))+.64*crest
    idx = rng.choice(len(p),size=count,p=prob/prob.sum())
    n = n[idx]
    root = p[idx]+n*.84+rng.normal(size=n.shape)*.21
    direction = unit(n*1.14+rng.normal(size=n.shape))
    bend = rng.normal(size=n.shape)*.51
    length = np.clip(rng.lognormal(-.39,.39,count),.14,1.05)
    loose = (abs(n[:,1])<.26)&(abs(root[:,0])>57)
    length[loose] *= 2.8
    length *= 1-.56*exp(-(root[:,0]/30)**2-((root[:,2]+91)/17)**2)
    thickness = rng.uniform(.014,.026,count)
    pills = 1700
    root[:pills] = np.repeat(root[:pills//10].copy()+.38*n[:pills//10],10,axis=0)
    length[:pills] *= .48
    thickness[:pills] *= 1.17
    def axes(a):
        return a[:,[0,2,1]]*[1,1,-1]
    np.column_stack([axes(root)*.001,axes(direction),axes(bend),length*.001,thickness*.001,rng.random(count)]).astype('<f4').tofile(TMP/'stage.bin')
