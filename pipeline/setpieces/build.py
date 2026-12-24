"""Build the set pieces, bake COLOR_0 and export the GLB and its JSON.

blender --background --python build.py -- <texture_dir> <models_dir> [piece ...]
python pipeline/textures/pack.py <models_dir>/setpieces.glb <texture_dir>
"""

import importlib
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).parent))
sys.dont_write_bytecode = True

PIECES = ("tunnel", "chapel", "footbridge", "refuge", "cable_station")
LOD1_SHARE = 0.149


def to_blender(p):
    return (p[0], -p[2], p[1])


def image(path, colour):
    img = bpy.data.images.load(str(path))
    img.colorspace_settings.name = "sRGB" if colour else "Non-Color"
    return img


def occlusion_group():
    group = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
    group.interface.new_socket("Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    return group


def material(name, albedo, normal=None, orm=None, roughness=0.8, occlusion=None):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.use_backface_culling = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = roughness

    def tex(img):
        node = nodes.new("ShaderNodeTexImage")
        node.image = img
        return node

    colour = tex(albedo)
    if name == "mural":
        colour.extension = "EXTEND"
    links.new(colour.outputs["Color"], bsdf.inputs["Base Color"])
    if orm:
        split = nodes.new("ShaderNodeSeparateColor")
        links.new(tex(orm).outputs["Color"], split.inputs["Color"])
        links.new(split.outputs["Green"], bsdf.inputs["Roughness"])
        links.new(split.outputs["Blue"], bsdf.inputs["Metallic"])
        out = nodes.new("ShaderNodeGroup")
        out.node_tree = occlusion
        links.new(split.outputs["Red"], out.inputs["Occlusion"])
    if normal:
        bump = nodes.new("ShaderNodeNormalMap")
        links.new(tex(normal).outputs["Color"], bump.inputs["Color"])
        links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def materials(tex):
    atlas = [image(tex / f"atlas_{k}.png", k == "albedo") for k in ("albedo", "normal", "orm")]
    occlusion = occlusion_group()
    out = {name: material(name, *atlas, occlusion=occlusion)
           for name in ("atlas", "snow", "ice", "lamp_dead", "stained_glass", "lantern_glass", "pane")}
    out["mural"] = material("mural", image(tex / "mural.webp", True), roughness=0.74)
    return out


def hemisphere(n):
    k = np.arange(n) + 0.5
    r, phi = np.sqrt(k / n), k * 2.399963
    return np.stack([r * np.cos(phi), r * np.sin(phi), np.sqrt(1 - k / n)], 1)


LOCAL_RAYS = hemisphere(24)
SKY_RAYS = [Vector((float(x), float(z), float(y))) for x, y, z in hemisphere(10)]


def vertex_normals(verts, faces):
    normals = np.zeros_like(verts)
    for f in faces:
        p = verts[list(f)]
        n = np.cross(p, np.roll(p, -1, 0)).sum(0)
        for i in f:
            normals[i] += n
    return normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)


def bake(model, verts, tree, offset):
    """COLOR_0: r = ambient occlusion, g = snow amount."""
    normals = vertex_normals(verts, model.faces)
    snow_mats = {}
    for f, mat in zip(model.faces, model.mats):
        for i in f:
            snow_mats[i] = mat
    colour = np.zeros((len(verts), 4), np.float32)
    colour[:, 3] = 1
    up_ray = Vector((0.02, 1, 0.01)).normalized()
    for i, (p, n) in enumerate(zip(verts + offset, normals)):
        normal = Vector(n.tolist())
        origin = Vector(p.tolist()) + normal * 0.035
        tangent = normal.orthogonal().normalized()
        bitangent = normal.cross(tangent)
        occlusion = 0.0
        for x, y, z in LOCAL_RAYS:
            hit = tree.ray_cast(origin, tangent * x + bitangent * y + normal * z, 2.2)[3]
            if hit is not None:
                occlusion += 1 - (hit / 2.2) ** 0.8
        sky = weight_sum = 0.0
        for ray in SKY_RAYS:
            weight = max(0.12, normal.dot(ray) + 0.4)
            weight_sum += weight
            if tree.ray_cast(origin, ray, 60)[3] is None:
                sky += weight
        ao = max(0.0, 1 - occlusion / len(LOCAL_RAYS) * 1.15)
        colour[i, 0] = ao * (0.42 + 0.58 * min(1.0, sky / weight_sum * 1.3))
        mat = snow_mats.get(i)
        if mat == "snow":
            colour[i, 1] = 1
        elif mat in ("atlas", "ice"):
            grain = 0.5 + 0.5 * math.sin(p[0] * 7.3 + p[2] * 5.1) * math.sin(p[2] * 3.7 - p[0] * 2.9 + p[1] * 9)
            dust = 0.0
            if n[1] > 0.45 and tree.ray_cast(origin, up_ray, 30)[3] is None:
                t = min(1.0, (n[1] - 0.45) / 0.45)
                dust = t * t * (3 - 2 * t) * (0.62 + 0.38 * grain)
            if p[1] < 0.5 and abs(n[1]) < 0.6 and sky / weight_sum > 0.35:
                dust = max(dust, (0.5 - p[1]) * 1.1 * grain)
            colour[i, 1] = dust
    return colour


def compact(model):
    used = sorted({i for f in model.faces for i in f})
    remap = {old: new for new, old in enumerate(used)}
    model.verts = [model.verts[i] for i in used]
    model.faces = [tuple(remap[i] for i in f) for f in model.faces]


def make_object(name, model, colour, mats):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([to_blender(p) for p in model.verts], [], model.faces)
    names = sorted(set(model.mats))
    for n in names:
        mesh.materials.append(mats[n])
    uv = mesh.uv_layers.new(name="UVMap")
    uv.data.foreach_set("uv", np.array([c for face in model.uvs for c in face], np.float32).ravel())
    mesh.polygons.foreach_set("material_index", np.array([names.index(n) for n in model.mats], np.int32))
    mesh.polygons.foreach_set("use_smooth", np.array(model.smooth, bool))
    attr = mesh.color_attributes.new("Color", "FLOAT_COLOR", "POINT")
    attr.data.foreach_set("color", colour.ravel())
    mesh.color_attributes.active_color_index = 0
    mesh.color_attributes.render_color_index = 0
    mesh.set_sharp_from_angle(angle=math.radians(42))
    if mesh.validate():
        raise RuntimeError(f"{name}: invalid geometry")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def build_piece(name, lod, mats):
    model = importlib.import_module(name).build(lod)
    root_name = name if lod == 0 else f"{name}_lod1"
    children = getattr(model, "children", {})
    parts = [(model, np.zeros(3))] + [(child, np.array(pivot, float)) for child, pivot in children.values()]
    all_verts, all_faces = [], []
    for part, offset in parts:
        compact(part)
        base = len(all_verts)
        all_verts += [tuple(np.array(v) + offset) for v in part.verts]
        all_faces += [tuple(i + base for i in f) for f in part.faces]
    if getattr(model, "grounded", True):
        base = len(all_verts)
        all_verts += [(-90, -0.05, -110), (90, -0.05, -110), (90, -0.05, 60), (-90, -0.05, 60)]
        all_faces.append((base, base + 3, base + 2, base + 1))
    tree = BVHTree.FromPolygons(all_verts, all_faces)
    root = make_object(root_name, model, bake(model, np.array(model.verts), tree, np.zeros(3)), mats)
    for child_name, (child, pivot) in children.items():
        obj = make_object(child_name if lod == 0 else f"{child_name}_lod1", child,
                          bake(child, np.array(child.verts), tree, np.array(pivot, float)), mats)
        obj.parent = root
        obj.location = to_blender(pivot)
    for empty_name, pos in model.empties.items():
        if lod:
            continue
        empty = bpy.data.objects.new(empty_name, None)
        bpy.context.collection.objects.link(empty)
        empty.parent = root
        empty.location = to_blender(pos)
    return model, sum(part.tri_count() for part, _ in parts)


def main():
    args = sys.argv[sys.argv.index("--") + 1:]
    tex, out, names = Path(args[0]), Path(args[1]), args[2:] or PIECES
    out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    mats = materials(tex)
    data = {"space": "metres, Y up, forward -Z, local to the root node; yaw 0 faces +Z; box rotation order YXZ", "pieces": {}}
    for name in names:
        model, tris = build_piece(name, 0, mats)
        _, low = build_piece(name, 1, mats)
        print(f"TRIS {name}: {tris}  lod1 {low} ({low / tris:.1%})")
        if low > tris * LOD1_SHARE:
            print(f"WARNING {name}_lod1 is over budget")
        data["pieces"][name] = {"collision": model.collision, "panes": model.panes}
    bpy.ops.export_scene.gltf(filepath=str(out / "setpieces.glb"), export_format="GLB", export_yup=True,
                              export_vertex_color="ACTIVE", export_image_format="AUTO", export_apply=False)
    (out.parent / "data" / "setpieces.json").write_text(json.dumps(data, separators=(",", ":")))
    print(f"SIZE glb {(out / 'setpieces.glb').stat().st_size / 1e6:.2f} MB")


main()
