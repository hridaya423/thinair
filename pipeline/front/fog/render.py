from pathlib import Path
import bpy
import numpy as np

cache = Path('.cache/front/fog').resolve()
data = np.fromfile(cache/'drops.bin', '<f4').reshape(-1, 4)
rng = np.random.default_rng(13)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
prefs = bpy.context.preferences.addons['cycles'].preferences
prefs.compute_device_type = 'OPTIX'
prefs.get_devices()
for device in prefs.devices:
    device.use = device.type == 'OPTIX'
scene.render.engine = 'CYCLES'
scene.cycles.device = 'GPU'
scene.cycles.samples = 96
scene.cycles.use_denoising = False
scene.cycles.max_bounces = 7
scene.cycles.transmission_bounces = 6
scene.render.film_transparent = True
scene.render.resolution_x = 2560
scene.render.resolution_y = 1440
scene.render.resolution_percentage = 100
scene.view_settings.view_transform = 'Standard'
scene.world = bpy.data.worlds.new('Shade')
scene.world.color = (.012, .026, .053)

bpy.ops.object.camera_add(location=(0, 0, 5))
scene.camera = bpy.context.object
scene.camera.data.type = 'ORTHO'
scene.camera.data.ortho_scale = 2.56

def material(name, kind):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    tree = mat.node_tree
    bs = tree.nodes.new('ShaderNode'+kind)
    tree.links.new(bs.outputs[0], tree.nodes['Material Output'].inputs[0])
    return mat, bs

water, bs = material('Water', 'BsdfGlass')
bs.inputs['IOR'].default_value = 1.33
bs.inputs['Roughness'].default_value = .026

def caps(rows, sides, rings):
    count = len(rows)
    angle = np.radians(70.)
    u = np.arange(sides)*2*np.pi/sides
    v = np.linspace(angle/rings, angle, rings)
    t = np.tile(u, rings)[None, :]
    p = np.repeat(v, sides)[None, :]
    x, y, r, speed = (a[:, None] for a in rows.T)
    skew = rng.uniform(-.08, .08, (count, 1))
    phase = rng.uniform(0, 2*np.pi, (count, 1))
    strain = speed / r
    rho = np.sin(p)/np.sin(angle)
    ripple = .034*np.cos(3*t+phase) + .016*np.sin(5*t-phase) + .006*np.sin(9*t+3*phase)
    q = rho*r*(1 + rho**2*ripple)
    xx = q*np.cos(t)*(1+skew-.24*strain-.15*strain*np.sin(t))
    yy = q*np.sin(t)*(1-skew+.28*strain) + strain*q*.56*np.maximum(0,np.sin(t))**4
    zz = r*(np.cos(p)-np.cos(angle))/np.sin(angle)
    coords = np.zeros((count, sides*rings+2, 3), dtype='f')
    coords[:, 1:-1] = np.stack([xx, yy, zz], axis=-1)
    coords[:, 0, 2] = r[:, 0]*np.tan(angle/2)
    coords[:, :, 0] += x-1280
    coords[:, :, 1] += 720-y
    coords *= .001
    tris = []
    for k in range(sides):
        a, b = k+1, (k+1)%sides+1
        tris.append((0, a, b))
        for i in range(rings-1):
            tris.extend([(a, a+sides, b), (b, a+sides, b+sides)])
            a += sides
            b += sides
        tris.append((sides*rings+1, b, a))
    indices = np.array(tris, dtype='i')[None, :, :] + np.arange(count, dtype='i')[:, None, None]*coords.shape[1]
    mesh = bpy.data.meshes.new('Menisci')
    mesh.vertices.add(coords.size//3)
    mesh.vertices.foreach_set('co', coords.ravel())
    mesh.loops.add(indices.size)
    mesh.loops.foreach_set('vertex_index', indices.ravel())
    mesh.polygons.add(indices.size//3)
    mesh.polygons.foreach_set('loop_start', np.arange(0, indices.size, 3, dtype='i'))
    mesh.polygons.foreach_set('use_smooth', np.tile(np.arange(len(tris))%(2*rings) != 2*rings-1, count))
    mesh.update()
    mesh.materials.append(water)
    scene.collection.objects.link(bpy.data.objects.new('Condensate', mesh))

radius = data[:, 2]
caps(data[radius < 2], 8, 2)
caps(data[(radius >= 2) & (radius < 4)], 10, 3)
caps(data[(radius >= 4) & (radius < 9)], 18, 6)
caps(data[radius >= 9], 44, 14)

def source(name, center, size, color, path=None):
    bpy.ops.mesh.primitive_plane_add(size=2, location=center)
    plane = bpy.context.object
    plane.scale = (*size, 1)
    plane.visible_camera = False
    mat, em = material(name, 'Emission')
    em.inputs['Color'].default_value = (*color, 1)
    if path:
        tex = mat.node_tree.nodes.new('ShaderNodeTexImage')
        tex.image = bpy.data.images.load(str(path))
        mat.node_tree.links.new(tex.outputs[0], em.inputs['Color'])
    plane.data.materials.append(mat)

source('Ride', (0, 0, -3.6), (3.84, 2.16), (1,1,1), cache/'distant.png')
source('Sky', (-2.6, 3.6, 2.8), (2.8, 1.4), (19, 25, 31))
source('Sun through cloud', (-2.1, 1.7, 2.8), (.74, .5), (65, 68, 70))
source('Snow', (.3, -4.1, 1.9), (4.5, .6), (2, 3.4, 5))
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGBA'
scene.render.filepath = str(cache/'caps.png')
bpy.ops.render.render(write_still=True)

