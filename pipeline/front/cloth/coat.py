from loom import *
from rig import closure, toggle
from powder import on_cloth, on_helmet, on_wool


def stitch(p,n,spacing=2.75):
    arc = np.r_[0,np.linalg.norm(np.diff(p,axis=0),axis=1).cumsum()]
    at = np.arange(.2,arc[-1]-spacing,spacing)[:,None]+np.array([0,.28,.76,.91])*spacing
    def take(path):
        return vec(*(np.interp(at,arc,a) for a in path.T))
    cord('topstitch',take(p)+take(n)*np.array([-.09,.15,.14,-.08])[None,:,None],.129,4,take(n))


def folded_channel(base,side):
    a = np.r_[0:14,14:64:.25,64:132:2,132]
    i = np.minimum(a.astype(int),len(base)-2)
    t = (a-i)[:,None]
    slope = np.gradient(base,axis=0)
    centre = base[i]+(base[i+1]-base[i])*t*t*(3-2*t)+t*(1-t)*((1-t)*slope[i]-t*slope[i+1])
    tangent = unit(np.gradient(centre,axis=0))*side
    outward = unit(np.cross(tangent,[0,0,1]))
    up = unit(np.cross(outward,tangent))
    s = np.r_[0,np.linalg.norm(np.diff(centre,axis=0),axis=1).cumsum()]
    u = s+side*12
    opening = np.clip((s-20)/60,.25,1)
    pinch = exp(-((a-32)/5)**2)
    fullness = opening*(1+.19*sin(.091*u)+.12*sin(.162*u-.65)-.41*pinch)
    angle = .25+.21*sin(.105*u+.91)+.09*sin(.19*u+.3)+.23*pinch
    pressed = exp(-((a-49)/11)**4) if side<0 else 0
    tuck = 2.4*exp(-((a-44.7)/.92)**2)-1.3*exp(-((a-48.2)/1.62)**2)
    angle = angle*(1-pressed)+pressed*(.36+.06*tuck)
    roll = up*cos(angle[:,None])-outward*sin(angle[:,None])
    front = up*sin(angle[:,None])+outward*cos(angle[:,None])
    rows = [(0,0),(1.9,1),(4.2,2.2),(5.2,4.1),(5.4,5.8),(4.9,7.6),(3.7,8.5),
            (2.4,9.1),(3.6,9.5),(4.1,10.9),(3.8,12.4),(2.9,13.6),(1.1,14.5),
            (-1,14.65),(-3.5,14),(-5.8,12.1),(-6.6,9.9),(-6.8,6),(-5.1,3),(-1,-1),(-.7,-6)]
    points = []
    for w,h in rows:
        wave = u+.25*h+.72*sin(.21*u+side)
        fold = (.74*sin(.45*wave)+.48*sin(.82*wave+.2)+.28*cos(1.29*wave+2.6))*(.34+.53*pinch)
        gather = (.54*sin(.13*u)+.44*cos(.21*u+side)+fold)*np.clip(h/4,0,1)
        x = w*fullness+gather
        z = h*opening*(.82+.18*fullness)+gather*.57+.12*fold*sat(h/4)
        flatten = pressed*sat(h/5)
        x = x*(1-flatten)+flatten*(.31*w-.21*h+.22*fold+tuck*.42)
        z = z*(1-flatten)+flatten*(.88*h-tuck+.18*fold)
        points.append(centre+front*x[:,None]+roll*z[:,None])
    p = np.array(points)
    n = side*unit(np.cross(np.gradient(p,axis=1),np.gradient(p,axis=0)))
    uv = vec(s,np.r_[0,np.linalg.norm(np.diff(rows,axis=0),axis=1).cumsum()][:,None])/54
    grid('jacket',p,uv,side<0)
    for j in [2,9]:
        stitch(p[j,25:183],n[j,25:183])
    on_cloth(p,n,side,pinch,pressed)
    toggle(p,n,side)


def coat():
    fabric = np.load(TMP/'sewn.npz')
    for side in [-1,1]:
        for panel in ('stand','hood'):
            key = panel+str(side)
            p = fabric[key]
            uv = fabric[key+'uv']/54
            if panel=='stand':
                p = p[:,::2]
                uv = uv[:,::2]
            n = side*unit(np.cross(np.gradient(p,axis=1),np.gradient(p,axis=0)))
            if panel=='hood':
                folded_channel(p[-1],side)
                i = 49
                tape = p[:,i-1:i+2]+.38*n[:,i-1:i+2]
                grid('jacket',tape,uv[:,i-1:i+2],side<0)
                for j in (0,2):
                    stitch(tape[::-1][:24,j],n[::-1][:24,i+j-1])
            else:
                cord('fleece',p[-1]-1.14*n[-1],1.26,8,n[-1])
                stitch(p[-2,:34],n[-2,:34])
            grid('jacket',p,uv,side<0)
    on_helmet()
    on_wool()
    closure(fabric['stand1'][:,0])
