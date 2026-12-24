from loom import *


def maps(name):
    size = dict(knit=(128,512),merino=(768,768),jacket=(1024,1024),powder=(128,128),
                fleece=(384,384),steel=(256,256),topstitch=(128,128))[name]
    w,h = size
    y,x = np.mgrid[:h,:w]
    u,v = 2*pi*x/w,2*pi*y/h
    def noise(freq,stretch=1):
        a = rng.normal(size=x.shape)
        ky,kx = np.fft.fftfreq(h)[:,None],np.fft.fftfreq(w)
        field = np.fft.ifft2(np.fft.fft2(a)*exp(-((kx*w/freq)**2+(ky*h/(freq*stretch))**2))).real
        return field/field.std()
    grain = rng.normal(size=x.shape)
    stain = noise(6)*.6+noise(23)*.4
    metal = 0
    rough = .77
    if name == 'knit':
        helix = u+2*v+.05*noise(9)
        ply = sin(helix*19+.62*sin(helix*7)+.36*noise(15))
        fibre = noise(47,.69)
        tone = .17*ply+.26*fibre+.42*grain+.29*stain+.10
        bump = .53*ply+.49*fibre+.47*grain
    elif name == 'merino':
        a,b = u*13+.22*stain,v*15
        rib = cos(a+sin(b)*.71)
        tone = .45*rib+.27*cos(b*2)+.28*grain+.33*stain
        bump = rib*4+.67*cos(4*a)*sin(b)+.24*grain
    elif name == 'jacket':
        warp = 216*u+.21*stain
        weft = 216*v+.19*noise(18)
        weave = cos(warp)*.32+cos(weft)*.28+sin(weft*.5)*sin(warp*.5)
        gridline = ((.5+.5*cos(15*u))**47+(.5+.5*cos(15*v))**47)
        tone = .085*grain+.17*weave+.076*stain-.16*gridline
        bump = .26*weave+.46*gridline+.11*grain+.13*noise(88)
        rough = .72+.07*gridline
    elif name=='topstitch':
        warp = sin(u*36+.21*stain)
        weft = sin(v*84+warp*.45)
        tone = .18*warp+.12*weft+.15*grain+.12*stain
        bump = .56*warp+.24*weft+.14*grain
    elif name == 'steel':
        tone = .14*noise(60,.04)+.09*stain+.04*grain
        bump = .047*noise(72,.09)+.02*grain
        metal,rough = .91,.31
    else:
        tone = .31*grain+.28*stain
        bump = .4*grain+.52*noise(96)
    base = np.array(palette[name])*np.maximum(.22,1+tone[...,None])
    if name=='jacket':
        base += sat(stain-1.1)[...,None]*[.09,.046,.017]
    dy,dx = np.gradient(bump)
    normal = .5+.5*unit(vec(-dx,-dy,1))
    orm = vec(sat(.94+.25*tone),sat(rough-.18*tone+.055*stain),metal)
    return base,normal,orm


def finish(mat,b,name):
    nt = mat.node_tree
    def connect(a,slot,to,port):
        nt.links.new(a.outputs[slot],to.inputs[port])
    tex = []
    for key,data in zip(('base','normal','orm'),maps(name)):
        h,w = data.shape[:2]
        img = bpy.data.images.new(name+'_'+key,w,h,alpha=False,is_data=key!='base')
        rgba = np.ones((h,w,4),'f')
        if key=='base':
            data = np.where(data<.0031308,12.92*data,1.055*data**(1/2.4)-.055)
        rgba[:,:,:3] = sat(data)
        img.pixels.foreach_set(rgba.ravel())
        img.update()
        img.filepath_raw = str(TMP/(name+'_'+key+'.png'))
        img.file_format = 'PNG'
        img.save()
        img.pack()
        node = nt.nodes.new('ShaderNodeTexImage')
        node.image = img
        tex.append(node)
    connect(tex[0],0,b,'Base Color')
    normal = nt.nodes.new('ShaderNodeNormalMap')
    connect(tex[1],0,normal,'Color')
    connect(normal,0,b,'Normal')
    sep = nt.nodes.new('ShaderNodeSeparateColor')
    connect(tex[2],0,sep,0)
    connect(sep,1,b,'Roughness')
    connect(sep,2,b,'Metallic')
    group = bpy.data.node_groups.get('glTF Material Output')
    if not group:
        group = bpy.data.node_groups.new('glTF Material Output','ShaderNodeTree')
        group.interface.new_socket(name='Occlusion',in_out='INPUT',socket_type='NodeSocketFloat')
    output = nt.nodes.new('ShaderNodeGroup')
    output.node_tree = group
    connect(sep,0,output,'Occlusion')
