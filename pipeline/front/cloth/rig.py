from loom import *


def profile(name,centre,x,y,n,rows,segments=24,shape=1):
    a = line(0,2*pi,segments+1)[:,None]
    def power(a):
        return np.sign(a)*abs(a)**shape
    grid(name,np.array([centre+n*z+power(cos(a))*x*w+power(sin(a))*y*h for w,h,z in rows]))


def toggle(p,n,side):
    row = 4
    j = 80 if side>0 else 89
    a = p[row,j]
    norm = n[row,j]
    x = unit(p[row,j+1]-p[row,j-1])*side
    y = unit(np.cross(norm,x))
    profile('steel',a,x,y,norm,[(3,3,-.46),(3,3,.15),(2.78,2.78,.46),(1.93,1.93,.43),(1.64,1.64,.11),(1.62,1.62,-.83)])
    basis = np.array([x,y,norm])
    t = line(0,1,28)[:,None]
    outward = unit(norm*[1,1,0]+[0,-.32,0])
    pull = unit([side*.18,-.06,-1])
    centre = a+outward*9+pull*(12 if side<0 else 10)
    bend = a+norm*5+outward*3
    cable = (1-t)**2*a+2*t*(1-t)*bend+t*t*centre
    cord('fleece',cable,1.46,12,x)
    norm = outward
    x = unit(np.cross(norm,pull))
    y = unit(np.cross(norm,x))
    profile('fleece',centre,x,y,norm,[(5.4,4.3,-3.5),(6.1,5.1,-2.45),(6.1,5.1,2.45),(5.3,4.3,3.6),(.05,.05,3.65)],24,.45)
    profile('fleece',centre+side*6*x,y,norm,x*side,[(3.2,2.1,0),(3.4,2.3,1.8),(3.2,2,2.3),(.1,.1,2.3)],16,.46)
    for i in [-2,0,2]:
        cord('fleece',centre+norm*3.57+i*x+line(-2.8,2.8,3)[:,None]*y,.33,5,norm)
    t = line(0,1,38)[:,None]
    tail = centre+pull*(3+29*t)+x*(side*1.9*sin(4*t))+outward*(1.3*sin(5*t))
    cord('fleece',tail,1.43,10,x)
    for axis,path in [(x,tail),(basis[0],cable)]:
        tangent = unit(np.gradient(path,axis=0))
        v = unit(np.cross(tangent,axis))
        w = np.cross(v,tangent)
        length = np.r_[0,np.linalg.norm(np.diff(path,axis=0),axis=1).cumsum()][:,None]
        for offset in [0,pi]:
            phase = .97*length+offset
            cord('fleece',path+1.42*(v*sin(phase)+w*cos(phase)),.105,3,tangent)

    k = j-7*side
    start = p[2,k]
    u = line(0,1,22)
    tack = start+vec(.68*cos(u*21*pi),u*6-2,.24+sin(pi*u)*.27)@basis
    cord('topstitch',tack,.19,4,basis[2])


def closure(line_zip):
    for side in [-1,1]:
        cord('fleece',line_zip+[side*2,-.7,0],2,6)
        for at in line_zip[-12:]:
            cord('steel',at+vec(side*np.array([.15,2,3]),-2.4,0),1.1,5)
    p = line_zip[-7:]
    w = np.array([9,9,9,8,7,5,2])[:,None]
    u = line(-1,1,11)
    garage = p[:,None]+vec(u*w,-5.7+u**2*4,0)
    grid('jacket',garage,garage[...,[0,2]]/54)
    cord('topstitch',garage[0],.155,4)
