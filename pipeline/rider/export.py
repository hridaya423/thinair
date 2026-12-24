import bpy
import numpy as np
from mathutils import Matrix, Vector

from bake import ATLASES, parts_of, select
from body import BONES, SIDES
from lib import decimate, duplicate, join, set_weights, weights_array, tri_count, unit

LOD1_TRIS = 8000
FORWARD = np.array([0.0, 1.0, 0.0])


def load_image(path, colour):
    img = bpy.data.images.load(path)
    img.colorspace_settings.name = 'sRGB' if colour else 'Non-Color'
    img.pack()
    return img


def gltf_settings_group():
    group = bpy.data.node_groups.get('glTF Material Output')
    if group:
        return group
    group = bpy.data.node_groups.new('glTF Material Output', 'ShaderNodeTree')
    group.interface.new_socket('Occlusion', in_out='INPUT', socket_type='NodeSocketFloat')
    group.nodes.new('NodeGroupInput')
    return group


def textured_material(material, work, atlas, second=None):
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    out = tree.nodes.new('ShaderNodeOutputMaterial')
    bsdf = tree.nodes.new('ShaderNodeBsdfPrincipled')
    tree.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])

    def texture(kind, colour=False):
        node = tree.nodes.new('ShaderNodeTexImage')
        node.image = load_image(f'{work}/{atlas}_{kind}.png', colour)
        return node

    tree.links.new(texture('color', True).outputs['Color'], bsdf.inputs['Base Color'])
    orm = tree.nodes.new('ShaderNodeSeparateColor')
    tree.links.new(texture('orm').outputs['Color'], orm.inputs['Color'])
    tree.links.new(orm.outputs['Green'], bsdf.inputs['Roughness'])
    tree.links.new(orm.outputs['Blue'], bsdf.inputs['Metallic'])
    settings = tree.nodes.new('ShaderNodeGroup')
    settings.node_tree = gltf_settings_group()
    tree.links.new(orm.outputs['Red'], settings.inputs['Occlusion'])
    for kind, socket in (('normal', 'Normal'), (second, 'Coat Normal')):
        if kind:
            normal = tree.nodes.new('ShaderNodeNormalMap')
            tree.links.new(texture(kind).outputs['Color'], normal.inputs['Color'])
            tree.links.new(normal.outputs['Normal'], bsdf.inputs[socket])
    bsdf.inputs['Coat Weight'].default_value = 1.0 if second else 0.0
    material.use_backface_culling = False


def goggle_material(material):
    material.use_nodes = True
    bsdf = material.node_tree.nodes.get('Principled BSDF')
    bsdf.inputs['Base Color'].default_value = (0.045, 0.12, 0.17, 1.0)
    bsdf.inputs['Metallic'].default_value = 0.92
    bsdf.inputs['Roughness'].default_value = 0.05


def bone_table(j, points):
    up = np.array([0.0, 0.0, 1.0])
    table = {'root': ((0, 0, 0), (0, 0, 0.22), None),
             'hips': ((0, 0.004, 1.03), (0, 0.012, 1.15), 'root'),
             'spine': ((0, 0.012, 1.15), (0, 0.012, 1.31), 'hips'),
             'chest': ((0, 0.012, 1.31), tuple(j['neck']), 'spine'),
             'neck': (tuple(j['neck']), tuple(j['head']), 'chest'),
             'head': (tuple(j['head']), tuple(j['head'] + up * 0.16), 'neck')}
    for s, side in SIDES.items():
        sh, el, wr = j['shoulder_' + s], j['elbow_' + s], j['wrist_' + s]
        hip, knee, ankle = j['hip_' + s], j['knee_' + s], j['ankle_' + s]
        ski_at = np.array([ankle[0], ankle[1] + 0.07, 0.016])
        table['clavicle_' + s] = ((side * 0.025, 0.0, 1.52), tuple(sh), 'chest')
        table['upperarm_' + s] = (tuple(sh), tuple(el), 'clavicle_' + s)
        table['forearm_' + s] = (tuple(el), tuple(wr), 'upperarm_' + s)
        table['hand_' + s] = (tuple(wr), tuple(wr + unit(wr - el) * 0.095), 'forearm_' + s)
        table['thigh_' + s] = (tuple(hip), tuple(knee), 'hips')
        table['shin_' + s] = (tuple(knee), tuple(ankle), 'thigh_' + s)
        table['foot_' + s] = (tuple(ankle), (ankle[0], ankle[1] + 0.15, ankle[2] - 0.08), 'shin_' + s)
        table['ski_' + s] = (tuple(ski_at), tuple(ski_at + FORWARD * 0.3), 'foot_' + s)
    return table


def build_armature(j, points):
    data = bpy.data.armatures.new('rider_armature')
    rig = bpy.data.objects.new('rider_armature', data)
    bpy.context.scene.collection.objects.link(rig)
    select([rig])
    bpy.ops.object.mode_set(mode='EDIT')
    table = bone_table(j, points)
    for name in BONES:
        head, tail, parent = table[name]
        bone = data.edit_bones.new(name)
        bone.head, bone.tail = Vector(head), Vector(tail)
        if parent:
            bone.parent = data.edit_bones[parent]
        along = (bone.tail - bone.head).normalized()
        bone.align_roll(Vector((0, 0, 1)) if abs(along.y) > 0.8 else Vector((0, 1, 0)))
    bpy.ops.object.mode_set(mode='OBJECT')
    return rig


EMPTY_PARENTS = {'eyes': 'head', 'lantern': 'chest', 'riser_L': 'chest', 'riser_R': 'chest',
                 'grip_L': 'hand_L', 'grip_R': 'hand_R', 'heel_L': 'ski_L', 'heel_R': 'ski_R',
                 'tip_L': 'ski_L', 'tip_R': 'ski_R'}


def add_empties(rig, points):
    for name, bone in EMPTY_PARENTS.items():
        empty = bpy.data.objects.new(name, None)
        bpy.context.scene.collection.objects.link(empty)
        empty.empty_display_size = 0.03
        empty.parent, empty.parent_type, empty.parent_bone = rig, 'BONE', bone
        bpy.context.view_layer.update()
        empty.matrix_world = Matrix.Translation(Vector(points[name]))


def skin(mesh, rig):
    w = weights_array(mesh, BONES)
    orphan = w.sum(1) < 1e-4
    if orphan.any():
        raise RuntimeError(f'{int(orphan.sum())} vertices without weights')
    set_weights(mesh, BONES, w)
    mesh.parent = rig
    mod = mesh.modifiers.new('armature', 'ARMATURE')
    mod.object = rig


def assemble(work):
    scene = bpy.context.scene
    j = {k: np.array(v) for k, v in scene['joints'].items()}
    points = {k: np.array(v) for k, v in scene['points'].items()}
    for o in [o for o in scene.objects if o.name.endswith('_high')]:
        bpy.data.objects.remove(o)
    objs = parts_of('cloth') + parts_of('gear') + parts_of('goggles')
    for atlas in ATLASES:
        textured_material(bpy.data.materials['rider_' + atlas], work, atlas)
    goggle_material(bpy.data.materials['rider_goggles'])
    for o in objs:
        o.data.uv_layers.active.name = 'UVMap'
        for name in [a.name for a in o.data.attributes if a.name == 'region' or a.name.startswith('.sculpt')]:
            o.data.attributes.remove(o.data.attributes[name])
    rider = join(objs, 'rider')
    for key in list(rider.keys()):
        del rider[key]
    rig = build_armature(j, points)
    skin(rider, rig)

    lod = duplicate(rider, 'rider_lod1')
    lod.modifiers.clear()
    decimate(lod, LOD1_TRIS)
    skin(lod, rig)
    lod.parent = rig
    add_empties(rig, points)
    print('tris', tri_count(rider), tri_count(lod), flush=True)


def write_glb(path):
    for o in bpy.context.scene.objects:
        o.hide_set(False)
    for key in list(bpy.context.scene.keys()):
        if key in ('joints', 'points'):
            del bpy.context.scene[key]
    bpy.ops.export_scene.gltf(filepath=path, export_format='GLB', export_yup=True, export_animations=False,
                              export_skins=True, export_tangents=True, export_image_format='AUTO',
                              export_extras=False, export_def_bones=False, use_visible=True)
