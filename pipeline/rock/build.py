import json
import math
import os
import struct
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_list import ASSETS

LODS = [5000, 1200, 250]
SIZE = 1024

source_dir, work_dir = sys.argv[sys.argv.index("--") + 1:][:2]
only = sys.argv[sys.argv.index("--") + 3:]


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == "OPTIX"
    scene.cycles.device = "GPU"
    scene.cycles.samples = 4


def only_select(*objects):
    bpy.ops.object.select_all(action="DESELECT")
    for o in objects:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objects[-1]


def load(name):
    bpy.ops.import_scene.gltf(filepath=os.path.join(source_dir, name, name + ".gltf"))
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    only_select(*meshes)
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    if len(meshes) > 1:
        bpy.ops.object.join()
    o = bpy.context.view_layer.objects.active
    mean = Vector()
    for p in o.data.polygons:
        mean += p.normal * p.area
    total = sum(p.area for p in o.data.polygons)
    flat = Vector((mean.x, mean.y))
    if flat.length / total > 0.15:
        o.data.transform(Matrix.Rotation(-math.pi / 2 - math.atan2(flat.y, flat.x), 4, "Z"))
    v = np.array([p.co for p in o.data.vertices])
    lo, hi = v.min(0), v.max(0)
    centre = (lo + hi) / 2
    o.data.transform(Matrix.Translation((-centre[0], -centre[1], -lo[2])))
    o.data.transform(Matrix.Scale(1 / max(hi[0] - lo[0], hi[1] - lo[1]), 4))
    return o


def triangles(o):
    return sum(len(p.vertices) - 2 for p in o.data.polygons)


def copy(o, name):
    c = o.copy()
    c.data = o.data.copy()
    c.name = name
    bpy.context.scene.collection.objects.link(c)
    return c


def decimate(o, target):
    for _ in range(3):
        if triangles(o) <= target * 1.05:
            break
        m = o.modifiers.new("d", "DECIMATE")
        m.ratio = target / triangles(o)
        m.use_collapse_triangulate = True
        only_select(o)
        bpy.ops.object.modifier_apply(modifier=m.name)


def weld(o):
    only_select(o)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=0.0005)
    bpy.ops.object.mode_set(mode="OBJECT")


def unwrap(o):
    while o.data.uv_layers:
        o.data.uv_layers.remove(o.data.uv_layers[0])
    o.data.uv_layers.new(name="atlas")
    only_select(o)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(70), island_margin=0.003)
    bpy.ops.uv.pack_islands(margin=0.003)
    bpy.ops.object.mode_set(mode="OBJECT")


def bake(source, low, name):
    scene = bpy.context.scene
    mat = bpy.data.materials.new("bake")
    mat.use_nodes = True
    node = mat.node_tree.nodes.new("ShaderNodeTexImage")
    mat.node_tree.nodes.active = node
    low.data.materials.clear()
    low.data.materials.append(mat)
    b = scene.render.bake
    b.use_selected_to_active = True
    b.cage_extrusion = 0.04
    b.max_ray_distance = 0.12
    b.margin = 16
    only_select(source, low)
    for kind, colour in (("albedo", "sRGB"), ("normal", "Non-Color")):
        image = bpy.data.images.new(kind, SIZE, SIZE, alpha=False)
        image.colorspace_settings.name = colour
        node.image = image
        if kind == "albedo":
            b.use_pass_direct = b.use_pass_indirect = False
            b.use_pass_color = True
            bpy.ops.object.bake(type="DIFFUSE")
        else:
            b.normal_space = "OBJECT"
            b.normal_r, b.normal_g, b.normal_b = "POS_X", "POS_Z", "NEG_Y"
            bpy.ops.object.bake(type="NORMAL")
        image.filepath_raw = os.path.join(work_dir, f"{name}_{kind}.png")
        image.file_format = "PNG"
        image.save()


def arrays(o):
    only_select(o)
    bpy.ops.object.shade_smooth()
    me = o.data
    me.calc_loop_triangles()
    loops = np.array([t.loops for t in me.loop_triangles]).ravel()
    verts = np.array([t.vertices for t in me.loop_triangles]).ravel()
    co = np.array([v.co for v in me.vertices])[verts]
    nrm = np.array([v.normal for v in me.vertices])[verts]
    uv = np.array([me.uv_layers[0].data[i].uv for i in range(len(me.loops))])[loops]
    record = np.zeros(len(loops), dtype=[("p", "<i2", 4), ("n", "i1", 4), ("t", "<u2", 2)])
    y_up = lambda a: np.stack([a[:, 0], a[:, 2], -a[:, 1]], 1)
    record["p"][:, :3] = np.round(np.clip(y_up(co) / 2, -1, 1) * 32767)
    record["n"][:, :3] = np.round(y_up(nrm) * 127)
    record["t"] = np.round(np.clip(np.stack([uv[:, 0], 1 - uv[:, 1]], 1), 0, 1) * 65535)
    unique, inverse = np.unique(record.view(f"V{record.dtype.itemsize}"), return_inverse=True)
    return unique.view(record.dtype), inverse.ravel().astype(np.uint16)


def write_glb(path, nodes):
    blob = bytearray()
    views, accessors, meshes = [], [], []

    def view(data, target, stride=None):
        while len(blob) % 4:
            blob.append(0)
        v = {"buffer": 0, "byteOffset": len(blob), "byteLength": len(data), "target": target}
        if stride:
            v["byteStride"] = stride
        blob.extend(data)
        views.append(v)
        return len(views) - 1

    def accessor(v, offset, kind, type_, count, **extra):
        accessors.append({"bufferView": v, "byteOffset": offset, "componentType": kind, "type": type_, "count": count, **extra})
        return len(accessors) - 1

    for name, (vertices, index) in nodes:
        v = view(vertices.tobytes(), 34962, 16)
        n = len(vertices)
        lo = (vertices["p"][:, :3].min(0) / 32767).tolist()
        hi = (vertices["p"][:, :3].max(0) / 32767).tolist()
        attributes = {
            "POSITION": accessor(v, 0, 5122, "VEC3", n, normalized=True, min=lo, max=hi),
            "NORMAL": accessor(v, 8, 5120, "VEC3", n, normalized=True),
            "TEXCOORD_0": accessor(v, 12, 5123, "VEC2", n, normalized=True),
        }
        indices = accessor(view(index.tobytes(), 34963), 0, 5123, "SCALAR", len(index))
        meshes.append({"name": name, "primitives": [{"attributes": attributes, "indices": indices}]})
    while len(blob) % 4:
        blob.append(0)
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": list(range(len(meshes)))}],
           "nodes": [{"name": m["name"], "mesh": i} for i, m in enumerate(meshes)], "meshes": meshes,
           "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(blob)}],
           "extensionsUsed": ["KHR_mesh_quantization"], "extensionsRequired": ["KHR_mesh_quantization"]}
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 28 + len(text) + len(blob)))
        f.write(struct.pack("<II", len(text), 0x4E4F534A) + text)
        f.write(struct.pack("<II", len(blob), 0x004E4942) + bytes(blob))


os.makedirs(work_dir, exist_ok=True)
for name in only or ASSETS:
    reset()
    source = load(name)
    low = copy(source, "low")
    weld(low)
    decimate(low, LODS[0])
    unwrap(low)
    bake(source, low, name)
    meshes = []
    for i, target in enumerate(LODS):
        lod = low if i == 0 else copy(low, f"lod{i}")
        decimate(lod, target)
        meshes.append(arrays(lod))
    np.savez(os.path.join(work_dir, name + ".npz"), **{f"v{i}": m[0] for i, m in enumerate(meshes)}, **{f"i{i}": m[1] for i, m in enumerate(meshes)})
    print(name, [len(m[1]) // 3 for m in meshes], [len(m[0]) for m in meshes], flush=True)

if all(os.path.exists(os.path.join(work_dir, n + ".npz")) for n in ASSETS):
    nodes = []
    for name in ASSETS:
        data = np.load(os.path.join(work_dir, name + ".npz"))
        nodes += [(f"{name}_lod{i}", (data[f"v{i}"], data[f"i{i}"])) for i in range(len(LODS))]
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "public", "models", "boulders.glb")
    write_glb(out, nodes)
    print("glb", os.path.getsize(out))
