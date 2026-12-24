import bpy
import numpy as np

SIZE = 2048
ATLASES = ('cloth', 'gear')
DENSITY = {'jacket': 1.0, 'trousers': 0.9, 'hood': 1.0, 'collar': 1.1, 'skin': 1.5, 'helmet': 1.3, 'pack': 1.25,
           'pack_panel': 1.25, 'brass': 2.2, 'glass': 2.0, 'leather': 1.6, 'metal': 0.8, 'rubber': 0.8, 'sole': 0.5,
           'ski': 1.05, 'binding': 0.8, 'gaiter': 1.1, 'strap': 0.9}


def parts_of(atlas):
    name = 'rider_' + atlas
    return [o for o in bpy.context.scene.objects
            if o.type == 'MESH' and not o.name.endswith('_high') and o.data.materials and o.data.materials[0].name == name]


def normalize_uv(obj, density):
    me = obj.data
    uv = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers.active.data.foreach_get('uv', uv)
    pts = uv.reshape(-1, 2)
    area2 = 0.0
    for p in me.polygons:
        q = pts[list(p.loop_indices)]
        area2 += 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], 1)) - np.dot(q[:, 1], np.roll(q[:, 0], 1)))
    area3 = sum(p.area for p in me.polygons)
    me.uv_layers.active.data.foreach_set('uv', uv * np.float32(density * np.sqrt(area3 / max(area2, 1e-12))))


def select(objs, active=None):
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = active or objs[0]


def pack(atlas):
    objs = parts_of(atlas)
    for o in objs:
        o.data.uv_layers.active.name = 'UVMap'
        normalize_uv(o, DENSITY.get(o['part'], 1.0))
    select(objs)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.select_all(action='SELECT')
    bpy.ops.uv.pack_islands(rotate=True, margin_method='FRACTION', margin=0.0022, shape_method='CONCAVE')
    bpy.ops.object.mode_set(mode='OBJECT')


def target(material, image):
    material.use_nodes = True
    nodes = material.node_tree.nodes
    node = nodes.get('bake') or nodes.new('ShaderNodeTexImage')
    node.name = 'bake'
    node.image = image
    nodes.active = node


def new_image(name, fill):
    img = bpy.data.images.new(name, SIZE, SIZE, alpha=False, float_buffer=False)
    img.colorspace_settings.name = 'Non-Color'
    img.pixels.foreach_set(np.tile(np.array([*fill, 1.0], np.float32), SIZE * SIZE))
    return img


def setup_cycles():
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'OPTIX'
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == 'OPTIX'
    scene.cycles.device = 'GPU'
    scene.world = scene.world or bpy.data.worlds.new('world')
    scene.world.light_settings.distance = 0.14


def pixels(img):
    a = np.empty(SIZE * SIZE * 4, np.float32)
    img.pixels.foreach_get(a)
    return a.reshape(SIZE, SIZE, 4)[..., :3].copy()


def joined_copy(objs):
    copies = []
    for o in objs:
        c = o.copy()
        c.data = o.data.copy()
        bpy.context.scene.collection.objects.link(c)
        copies.append(c)
    select(copies)
    bpy.ops.object.join()
    return bpy.context.view_layer.objects.active


def bake_all(out):
    setup_cycles()
    scene = bpy.context.scene
    for atlas in ATLASES:
        pack(atlas)
    highs = [o for o in scene.objects if o.name.endswith('_high')]
    for atlas in ATLASES:
        objs = parts_of(atlas)
        material = objs[0].data.materials[0]

        normal = new_image(atlas + '_normal', (0.5, 0.5, 1.0))
        target(material, normal)
        scene.cycles.samples = 4
        for low in objs:
            high = bpy.data.objects.get(low.name + '_high')
            if not high:
                continue
            high.hide_render = False
            select([high, low], active=low)
            bpy.ops.object.bake(type='NORMAL', use_selected_to_active=True, cage_extrusion=0.012,
                                max_ray_distance=0.03, use_clear=False, margin=0)

        for h in highs:
            h.hide_render = True
        proxy = joined_copy(objs)
        for o in objs:
            o.hide_render = True
        ao = new_image(atlas + '_ao', (1.0, 1.0, 1.0))
        target(material, ao)
        scene.cycles.samples = 48
        select([proxy])
        bpy.ops.object.bake(type='AO', use_clear=False, margin=0)
        bpy.data.objects.remove(proxy)
        for o in objs:
            o.hide_render = False
        np.save(f'{out}/{atlas}_normal.npy', pixels(normal))
        np.save(f'{out}/{atlas}_ao.npy', pixels(ao)[..., 0])
