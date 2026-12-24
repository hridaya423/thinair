import joinery as j
from joinery import *

gate=-3.36
pivot=-3.405
hinges=[-1.254,1.254,1.446,3.954]
def ground(x,z):
    return .485*z-x*(.064-.0027*z)+.0025*x*x

def top(x,z):
    return 3.28+.426*z+.13*(3.3-abs(x-1.35))

def bolt(p,axis=Z,size=.017,col=iron):
    c=V(p)
    lathe(c,c+axis*size,[(0,size*1.36),(.15,size*1.36),(.22,size*.91),(.59,size*.9),(.74,size*.52)],col,8,1.5)

def gateleaf(i):
    j.active='leaf'+str(i)
    s=1 if i%2==0 else -1
    x=hinges[i]
    end=x+s*1.244
    upper=1.269
    gaps=[.005,.009,.026,.007,.011,.007,.005] if i%2==0 else [.006,.022,.009,.006,.027,.009,.005]
    cuts=[x]+[x+s*(k*1.244/6+r(-.018,.018)) for k in range(1,6)]+[end]
    for k in range(6):
        w=abs(cuts[k+1]-cuts[k])
        u=(cuts[k]+cuts[k+1])/2+s*(gaps[k]-gaps[k+1])*.25
        low=ground(u,gate)+r(.089,.119)
        v=gate+r(-.004,.004)
        board((u,low,v),(u+r(-.004,.004),upper-r(0,.009),v),w-.5*(gaps[k]+gaps[k+1]),.034,Z,oak,r(.003,.006),2.14,segments=18)
        if k in (1,3,4):
            t=u+r(-.068,.058)
            l=r(.09,.32)
            grid([[V((t,upper-l,v+.018)),V((t+.001,upper-l,v+.018))],[V((t-.002,upper,v+.018)),V((t+.003,upper,v+.018))]],black,1)
    bottom=ground((x+end)/2,gate)+.48
    z=gate+.049
    for h in [bottom,.83]:
        board((x+s*.025,h,z),(end-s*.028,h,z),.164,.066,Z,fir,.006,2)
        for idx,u in enumerate(cuts[:-1]):
            t=(u+cuts[idx+1])/2
            bolt((t+r(-.017,.017),h+r(-.043,.043),z+.033),size=.012)
        strap=z+.098
        board((x+s*.008,h,strap-.055),(x+s*.49,h,strap-.055),.065,.021,Z,iron,.005,2,False)
        for a in (.079,.265,.457): bolt((x+s*a,h,strap-.044),size=.016,col=rust)
        rod((x,h-.118,pivot),(x,h+.118,pivot),.032,iron,12)
        rod((x,h-.071,pivot),(x,h+.071,pivot),.043,iron,12)
    board((x+s*.129,bottom+.08,z),(end-s*.093,.75,z),.136,.06,Z,tint(fir,.89),.005,1.8)
    u=end-s*.132
    for h in (0,.217):
        bolt((u,h,gate+.017),size=.028)
    tube([(u,h,gate+.016+.082*sin(pi*k/12)**.35) for k,h in enumerate([i*.018 for i in range(13)])],.014,iron,10,2)
    j.active='lodge'

def frame():
    for i in range(4): gateleaf(i)
    for side,x in [(1,-1.96),(-1,4.66)]:
        for i in range(33):
            z=-3.28+i*.269
            u=x+r(-.009,.009)
            board((u,ground(u,z)-.42,z),(u,top(u,z)+.09,z),.266+r(-.002,.003),.093,X*side,fir,.006,1.12 if z<1.7 else .46,segments=4)
        for z in (-3.24,-1.19,1.34,3.09,5.18):
            u=x+side*.144
            board((u,ground(u,z)-.22,z),(u,top(u,z),z),.211,.206,X*side,oak,.011,1.23)
            for h in (.72,2.45): bolt((u+side*.101,ground(u,z)+h,z),X*side,.024)
        for y,w,h in ((.35,.21,.16),(2.49,.122,.127),(3.04,.254,.25)):
            u=x+side*.207
            def p(z): return (u,top(x,z)-3.28+y,z)
            board(p(-3.32),p(5.41),w,h,X*side,fir,.009,1.16)
        for z in (-3.19,-1.15,1.35,3.1):
            u=x+side*.27
            board((u,top(u,z)-1.1,z),(u,top(u,z+.93)-.28,z+.93),.143,.146,X*side,oak,.006,1)
        for i in range(3):
            u=x+side*(.097+i*.207)
            board((u,ground(u,gate)-.26,gate),(u,1.52,gate),.204,.09,Z,oak,.006,1.25)
    for u in (-1.379,1.35,4.079):
        board((u,ground(u,gate)-.22,gate+.026),(u,1.49,gate+.026),.188 if u==1.35 else .235,.242,Z,oak,.011,1.8)
        for h in (-.85,.83):
            rod((u,h-.11,gate+.016),(u,h+.11,gate+.016),.123 if u!=1.35 else .099,iron,8)
            bolt((u,h,gate+.145),Z,.022)
    for i in range(15):
        h=ground(1.35,5.36)+i*.25
        board((-2,h,5.36),(4.7,h,5.36),.25,.112,-Z,fir,.006,.39,segments=3)
    for z in (gate+.042,-1.07,1.35,3.15,5.19):
        h=2.865+z*.426
        board((-1.95,h,z),(4.66,h,z),.357,.253,Z,oak,.012,2 if z< -3 else .87)
        for s in [-1,1]:
            u=1.35+s*3.507
            board((1.35,h+.576,z),(u,top(u,z)-.107,z),.19,.184,Z,oak,.009,.77)
            if z==gate+.042:
                for k in range(3):
                    ht=1.687+.223*k
                    reach=3.3 if k==0 else 2.75 if k==1 else 1.15
                    board((1.35,ht,gate),(1.35+s*reach,ht,gate),.226,.097,Z,fir,.004,1)
            for k in ((1.53,3.03) if z< -3 else (.29,1.53,3.03)):
                bolt((1.35+s*k,h,z+.124),Z,.028)
    for i in range(28):
        x=-2.43+.135+i*.27
        def p(z):return (x,top(x,z),z)
        board(p(-3.96),p(5.65),.273,.123,-Y,fir,.006,.92,segments=6)
    for u in (-2.27,4.97,1.35):
        board((u,top(u,-3.99)-.118,-3.99),(u,top(u,5.76)-.118,5.76),.186,.202,-Y,oak,.009,.73)
    for s in (-1,1):
        for z in (-3.989,5.64):
            board((1.35,top(1.35,z)-.076,z),(1.35+s*3.78,top(1.35+s*3.78,z)-.076,z),.245,.115,-Z,oak,.008,.85)
    for z in (-2.62,-.47,1.32,3.16,4.81):
        y=ground(1.35,z)
        board((1.35,y-.08,z),(1.35,y+.818,z),.123,.123,Z,oak,.008,1.46)
        bolt((1.35,y+.606,z+.062),Z,.017)
    for offset in (.80,.17):
        z1,z2=-2.84,5.21
        board((1.35,ground(1.35,z1)+offset,z1),(1.35,ground(1.35,z2)+offset,z2),.105,.145,-X,fir,.009,1.57)

def mantle():
    for roof in [False,True]:
        rows=[]
        m,n=(45,43) if roof else (78,128)
        for k in range(m+1):
            row=[]
            for i in range(n+1):
                x=-2.79+i*8.28/n
                z=-4.22+k*10.18/m
                wave=.024*sin(5*x+sin(6*z))+.035*sin(3*z-x)+r(-.015,.015)
                if roof:
                    x=1.35+3.834*(2*i/n-1)
                    z=.837+4.88*(2*k/m-1)
                    lip=max(abs(x-1.35)/3.834,abs(z-.837)/4.88)
                    h=top(x,z)+.475+wave+.057*sin(3*x+z*.71)-.097*lip**14
                else:
                    edges=min(abs(x+1.965),abs(x-4.65),abs(z-5.38))
                    bank=max(0,1-edges/.834)**2
                    drift=max(0,1-abs(z-gate)/.48)**2
                    high=.05+.34*bank+.031*drift+wave*(.19+bank*.76+drift*.87)
                    track=min(abs(x-u+.007*sin(z*4)) for u in (-.23,.23,2.48,2.93))
                    high-=.017*max(0,1-track/.076)
                    skirt=max(0,max(abs(x-1.35)-3.56,abs(z-.87)-4.36))
                    h=ground(x,z)+high-1.37*skirt*skirt
                row.append(V((x,h,z)))
            rows.append(row[::-1])
        grid(rows,snow,.43 if roof else 1.31,9 if roof else 2,smooth=True)
        if roof:
            for edge in [rows[0], rows[-1][::-1], [row[-1] for row in rows], [row[0] for row in rows[::-1]]]:
                skirt=[]
                for extend,ratio in [(-.085,.045),(.044,.071),(.082,.19),(.091,.55),(.063,.83),(0,1)]:
                    verts=[]
                    for p in edge:
                        f=top(p.x,p.z)-.054
                        direction=V((p.x-1.35,0,p.z-.837)).normalized()
                        verts.append(V((p.x,f+ratio*(p.y-f),p.z))+direction*extend)
                    skirt.append(verts)
                grid(skirt,snow,.88,9,smooth=True)
    for jx in range(115):
        x=r(-2.44,5.06)
        z=-4.045+r(-.013,.012)
        a=V((x,top(x,z)+.07,z))
        l=min(.62,.19+r(0,.46)**2*2.3)
        w=r(.013,.03)
        lathe(a,a-Y*l+X*r(-.01,.01),[(0,w),(.47,w*.63),(1,w*.075)],(.51,.7,.89),6,.41,3,cap=False)
