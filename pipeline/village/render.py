"""Blender: verification renders of the built village (shell + kit instances + panes + terrain) in low sun.

blender --background --factory-startup --python pipeline/village/render.py -- --out DIR [--views r01,c_row,b390] [--res 1280] [--kit]
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]
DATA, MODELS, TEX = ROOT / "public/data", ROOT / "public/models", ROOT / "public/textures"
WORK = Path(os.environ.get("VILLAGE_WORK", ROOT / ".cache/village"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from kitspec import FLAT, TEXTURED

CLADDING = ["shingle", "boards_dark", "boards_orange", "render", "concrete", "shutter", "boards_gold", "boards_silver"]
SUN_AZIMUTH, SUN_ELEVATION = 235.0, 6.0


def bl(x, y, z):
    """World (x, altitude, z) to Blender."""
    return Vector((x, -z, y))


def node(tree, kind, **values):
    n = tree.nodes.new(kind)
    for key, value in values.items():
        setattr(n, key, value)
    return n


def math_node(tree, op, a, b=None):
    n = node(tree, "ShaderNodeMath", operation=op)
    for i, v in enumerate((a, b)):
        if v is None:
            continue
        if isinstance(v, (int, float)):
            n.inputs[i].default_value = v
        else:
            tree.links.new(v, n.inputs[i])
    return n.outputs[0]


def texture_uv(tree):
    """Image v = glTF v, the same convention as three.js with flipY textures."""
    uv = node(tree, "ShaderNodeUVMap")
    mapping = node(tree, "ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (1 / 3, -1 / 3, 1)
    mapping.inputs["Location"].default_value = (0, 1 / 3, 0)
    tree.links.new(uv.outputs[0], mapping.inputs[0])
    return mapping.outputs[0]


def image(tree, name, kind, vector):
    n = node(tree, "ShaderNodeTexImage")
    n.image = bpy.data.images.load(str(TEX / f"clad_{name}_{kind}.webp"), check_existing=True)
    if kind != "albedo":
        n.image.colorspace_settings.name = "Non-Color"
    tree.links.new(vector, n.inputs[0])
    return n.outputs["Color"]


def mix(tree, factor, a, b, blend="MIX"):
    n = node(tree, "ShaderNodeMix", data_type="RGBA", blend_type=blend)
    if isinstance(factor, (int, float)):
        n.inputs[0].default_value = factor
    else:
        tree.links.new(factor, n.inputs[0])
    for socket, v in ((n.inputs[6], a), (n.inputs[7], b)):
        if isinstance(v, tuple):
            socket.default_value = (*v, 1)
        else:
            tree.links.new(v, socket)
    return n.outputs[2]


def normal_map(tree, colour, strength=1.0):
    sep = node(tree, "ShaderNodeSeparateColor")
    tree.links.new(colour, sep.inputs[0])
    com = node(tree, "ShaderNodeCombineColor")
    tree.links.new(sep.outputs[0], com.inputs[0])
    tree.links.new(math_node(tree, "SUBTRACT", 1.0, sep.outputs[1]), com.inputs[1])
    tree.links.new(sep.outputs[2], com.inputs[2])
    n = node(tree, "ShaderNodeNormalMap")
    n.inputs[0].default_value = strength
    tree.links.new(com.outputs[0], n.inputs[1])
    return n.outputs[0]


def surface(material, colour, roughness, normal=None):
    tree = material.node_tree
    bsdf = tree.nodes["Principled BSDF"]
    if isinstance(colour, tuple):
        bsdf.inputs["Base Color"].default_value = (*colour, 1)
    else:
        tree.links.new(colour, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Specular IOR Level"].default_value = 0.3
    if normal is not None:
        tree.links.new(normal, bsdf.inputs["Normal"])


def fresh(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    return m


def vertex_colour(tree, layer):
    attr = node(tree, "ShaderNodeAttribute", attribute_name=layer)
    sep = node(tree, "ShaderNodeSeparateColor")
    tree.links.new(attr.outputs["Color"], sep.inputs[0])
    return sep.outputs


def shell_material(layer):
    """Cladding chosen by COLOR_0.b, darkened by COLOR_0.r, tinted a little per building by g."""
    m = fresh("shell_clad")
    tree = m.node_tree
    uv = texture_uv(tree)
    col = vertex_colour(tree, layer)
    index = math_node(tree, "FLOOR", math_node(tree, "MULTIPLY", col[2], 8.0))
    albedo, normal = (0.1, 0.07, 0.05), (0.5, 0.5, 1.0)
    for i, name in enumerate(CLADDING):
        here = math_node(tree, "COMPARE", index, float(i))
        tree.nodes[here.node.name].inputs[2].default_value = 0.4
        albedo = mix(tree, here, albedo, image(tree, name, "albedo", uv))
        normal = mix(tree, here, normal, image(tree, name, "normal", uv))
    tint = math_node(tree, "ADD", math_node(tree, "MULTIPLY", col[1], 0.3), 0.85)
    shade = math_node(tree, "MULTIPLY", tint, math_node(tree, "ADD", math_node(tree, "MULTIPLY", col[0], 0.85), 0.15))
    combined = node(tree, "ShaderNodeCombineColor")
    for k in range(3):
        tree.links.new(shade, combined.inputs[k])
    surface(m, mix(tree, 1.0, albedo, combined.outputs[0], "MULTIPLY"), 0.8, normal_map(tree, normal, 1.0))
    return m


def occluded(tree, layer, colour):
    col = vertex_colour(tree, layer)
    shade = math_node(tree, "ADD", math_node(tree, "MULTIPLY", col[0], 0.75), 0.25)
    combined = node(tree, "ShaderNodeCombineColor")
    for k in range(3):
        tree.links.new(shade, combined.inputs[k])
    return mix(tree, 1.0, colour, combined.outputs[0], "MULTIPLY")


def kit_material(name, layer):
    m = fresh(f"kit_{name}")
    tree = m.node_tree
    if name in TEXTURED:
        uv = texture_uv(tree)
        tex = TEXTURED[name][0]
        surface(m, occluded(tree, layer, image(tree, tex, "albedo", uv)), 0.75, normal_map(tree, image(tree, tex, "normal", uv)))
    else:
        colour, rough = FLAT[name]
        surface(m, occluded(tree, layer, colour), rough)
    return m


def import_glb(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    return [o for o in bpy.data.objects if o not in before]


def layer_of(mesh):
    return mesh.color_attributes[0].name if mesh.color_attributes else "Col"


def load_shell():
    objects = import_glb(WORK / "shell_raw.glb")
    cache = {}
    for o in objects:
        if o.type != "MESH":
            continue
        layer = layer_of(o.data)
        for i, slot in enumerate(o.data.materials):
            kind = slot.name.split(".")[0]
            key = (kind, layer)
            if key not in cache:
                if kind in ("wall", "trim"):
                    cache[key] = shell_material(layer)
                elif kind == "roof":
                    m = cache[key] = fresh("roofwood")
                    surface(m, occluded(m.node_tree, layer, (0.055, 0.035, 0.024)), 0.7)
                else:
                    m = cache[key] = fresh("roofsnow")
                    surface(m, occluded(m.node_tree, layer, (0.83, 0.87, 0.93)), 0.6)
            o.data.materials[i] = cache[key]


def load_kit():
    objects = import_glb(MODELS / "village_kit.glb")
    cache, meshes = {}, {}
    for o in objects:
        mesh = o.data
        layer = layer_of(mesh)
        for i, slot in enumerate(mesh.materials):
            kind = slot.name.split(".")[0]
            if (kind, layer) not in cache:
                cache[(kind, layer)] = kit_material(kind, layer)
            mesh.materials[i] = cache[(kind, layer)]
        meshes[o.name] = mesh
        bpy.data.objects.remove(o)
    return meshes


def instances(meshes, centres, far=170.0):
    info = json.loads((DATA / "village.json").read_text())
    records = np.fromfile(DATA / "village_kit.bin", "<f4").reshape(-1, 8)
    col = bpy.context.scene.collection
    for name, span in info["modules"].items():
        for x, y, z, yaw, sx, sy, _, _ in records[span["offset"] : span["offset"] + span["count"]]:
            distance = min(math.hypot(x - cx, z - cz) for cx, cz in centres)
            o = bpy.data.objects.new(name, meshes[f"{name}_{'lod0' if distance < far else 'lod1'}"])
            o.location = bl(x, y, z)
            o.rotation_euler = (0, 0, yaw)
            o.scale = (sx, 1, sy)
            col.objects.link(o)


def grid_object(name, verts, faces, material):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.materials.append(material)
    o = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(o)
    return o


def panes():
    data = np.fromfile(DATA / "village_panes.bin", "<f4").reshape(-1, 8)
    materials = []
    for name, colour, glow, rough in (("glass", (0.02, 0.045, 0.065), 0.0, 0.04), ("glass_sky", (0.07, 0.14, 0.19), 0.0, 0.02), ("glass_lit", (0.9, 0.5, 0.18), 1.6, 0.3)):
        m = fresh(name)
        surface(m, colour, rough)
        bsdf = m.node_tree.nodes["Principled BSDF"]
        bsdf.inputs["Specular IOR Level"].default_value = 1.0
        if glow:
            bsdf.inputs["Emission Color"].default_value = (*colour, 1)
            bsdf.inputs["Emission Strength"].default_value = glow
        materials.append(m)
    rng = np.random.default_rng(2)
    verts, faces, kinds = [], [], []
    for x, y, z, yaw, w, h, _, kind in data:
        right = Vector((math.cos(yaw), math.sin(yaw), 0)) * (w / 2)
        up = Vector((0, 0, h / 2))
        c = bl(x, y, z)
        base = len(verts)
        if int(kind) == 3:
            verts += [c + right * math.cos(a) + up * math.sin(a) for a in np.linspace(0, 2 * math.pi, 17)[:-1]]
            faces.append(list(range(base, base + 16)))
        else:
            verts += [c - right - up, c + right - up, c + right + up, c - right + up]
            faces.append([base, base + 1, base + 2, base + 3])
        r = rng.random()
        kinds.append(2 if r < 0.05 else 1 if r < 0.4 else 0)
    mesh = bpy.data.meshes.new("panes")
    mesh.from_pydata(verts, [], faces)
    for m in materials:
        mesh.materials.append(m)
    mesh.polygons.foreach_set("material_index", np.array(kinds, np.int32))
    bpy.context.scene.collection.objects.link(bpy.data.objects.new("panes", mesh))


def terrain(eyes):
    height = np.load(ROOT / ".cache/build/height_1m.npy")
    step = 1.5
    xs = np.arange(-250, 1400, step)
    zs = np.arange(-1600, -250, step)
    gx = np.clip((xs + 2048 - 0.5).astype(int), 0, 4095)
    gz = np.clip((zs + 2048 - 0.5).astype(int), 0, 4095)
    heights = height[np.ix_(gz, gx)]
    n, m = len(zs), len(xs)
    verts = [(float(x), float(-z), float(heights[i, j])) for i, z in enumerate(zs) for j, x in enumerate(xs)]
    faces = [(i * m + j, (i + 1) * m + j, (i + 1) * m + j + 1, i * m + j + 1) for i in range(n - 1) for j in range(m - 1)]
    snow = fresh("ground")
    surface(snow, (0.8, 0.84, 0.9), 0.75)
    o = grid_object("terrain", verts, faces, snow)
    o.data.polygons.foreach_set("use_smooth", np.ones(len(o.data.polygons), bool))
    trees(height, eyes)


def trees(height, eyes):
    raw = np.fromfile(DATA / "trees.bin", dtype=[("x", "<u2"), ("z", "<u2"), ("h", "u1"), ("r", "u1")])
    x, z, h = raw["x"] / 16 - 2048, raw["z"] / 16 - 2048, raw["h"] / 7
    keep = (x > -200) & (x < 1350) & (z > -1550) & (z < -300)
    verts, faces = [], []
    for k in range(3):
        base = len(verts)
        verts += [(math.cos(a) * 0.17 * (1 - k * 0.22), math.sin(a) * 0.17 * (1 - k * 0.22), 0.08 + k * 0.27) for a in np.linspace(0, 2 * math.pi, 10)[:-1]]
        verts.append((0, 0, 0.55 + k * 0.23))
        faces += [(base + i, base + (i + 1) % 9, base + 9) for i in range(9)]
    mesh = bpy.data.meshes.new("spruce")
    mesh.from_pydata(verts, [], faces)
    green = fresh("spruce")
    surface(green, (0.016, 0.03, 0.018), 0.9)
    mesh.materials.append(green)
    for ex, ez in eyes:
        keep &= np.hypot(x - ex, z - ez) > 26
    for xi, zi, hi in zip(x[keep], z[keep], h[keep]):
        o = bpy.data.objects.new("spruce", mesh)
        o.location = bl(xi, float(height[int(zi + 2048), int(xi + 2048)]) - 0.3, zi)
        o.scale = (hi, hi, hi)
        bpy.context.scene.collection.objects.link(o)


def light(scene):
    az, el = math.radians(SUN_AZIMUTH), math.radians(SUN_ELEVATION)
    towards = bl(math.sin(az) * math.cos(el), math.sin(el), -math.cos(az) * math.cos(el))
    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy, sun.color, sun.angle = 5.2, (1.0, 0.66, 0.4), math.radians(0.53)
    sun.use_shadow = True
    sun.shadow_maximum_resolution = 0.08
    o = bpy.data.objects.new("sun", sun)
    o.rotation_euler = towards.to_track_quat("Z", "Y").to_euler()
    scene.collection.objects.link(o)
    world = bpy.data.worlds.new("sky")
    scene.world = world
    world.use_nodes = True
    tree = world.node_tree
    coords = node(tree, "ShaderNodeTexCoord")
    sep = node(tree, "ShaderNodeSeparateXYZ")
    tree.links.new(coords.outputs["Generated"], sep.inputs[0])
    ramp = node(tree, "ShaderNodeValToRGB")
    tree.links.new(sep.outputs[2], ramp.inputs[0])
    stops = [(0.0, (0.55, 0.62, 0.68)), (0.07, (0.42, 0.62, 0.74)), (0.3, (0.14, 0.33, 0.55)), (1.0, (0.035, 0.11, 0.27))]
    ramp.color_ramp.elements.new(0.5)
    ramp.color_ramp.elements.new(0.6)
    for element, (position, colour) in zip(ramp.color_ramp.elements, stops):
        element.position, element.color = position, (*colour, 1)
    background = tree.nodes["Background"]
    tree.links.new(ramp.outputs[0], background.inputs[0])
    background.inputs[1].default_value = 1.05


def ground_at(height, x, z):
    return float(height[int(z + 2048), int(x + 2048)])


def inside(p, ring):
    a, b = ring, np.roll(ring, -1, 0)
    crosses = (a[:, 1] > p[1]) != (b[:, 1] > p[1])
    x = a[crosses, 0] + (p[1] - a[crosses, 1]) / (b[crosses, 1] - a[crosses, 1]) * (b[crosses, 0] - a[crosses, 0])
    return int(np.sum(x > p[0])) % 2 == 1


def face_view(info, height, ident, distance, lift, slide=0.0, swing=0.35):
    """Camera square-ish to the longest face of a building that looks at the racing line."""
    line = np.array(json.loads((DATA / "world.json").read_text())["line"])
    building = next(b for b in info["buildings"] if b.get("name") == ident or str(b["id"]) == str(ident))
    ring = np.array(building["footprint"])
    area = np.sum(ring[:, 0] * np.roll(ring[:, 1], -1) - np.roll(ring[:, 0], -1) * ring[:, 1])
    if area < 0:
        ring = ring[::-1]
    best = None
    blocks = [np.array(b["footprint"]) for b in info["buildings"]]
    for a, b in zip(ring, np.roll(ring, -1, 0)):
        d = b - a
        length = float(np.hypot(*d))
        if length < 2:
            continue
        n = np.array([d[1], -d[0]]) / length
        mid = (a + b) / 2
        to = line[np.argmin(np.hypot(*(line[:, :2] - mid).T)), :2] - mid
        score = min(length, 14) * (1.2 + n @ to / np.linalg.norm(to))
        mid = mid + d / length * slide
        eye = mid + n * distance + d / length * distance * swing
        if (best is None or score > best[0]) and not any(inside(eye, block) for block in blocks):
            best = (score, mid, eye)
    _, mid, eye = best
    y = max(ground_at(height, *eye) + 1.5, building["base"] + lift)
    return (eye[0], y, eye[1]), (mid[0], max(building["base"] + lift, y) + 0.3, mid[1])


def views(buildings=()):
    info = json.loads((DATA / "village.json").read_text())
    height = np.load(ROOT / ".cache/build/height_1m.npy")
    line = np.array(json.loads((DATA / "world.json").read_text())["line"])

    def rider(x, above=4.0, ahead=40.0, lens=20):
        village = [i for i, p in enumerate(line) if p[1] < -600 and p[0] < 1000]
        i = min(village, key=lambda k: abs(line[k][0] - x))
        eye = line[i]
        walk, j = 0.0, i
        while walk < ahead and j + 1 < len(line):
            walk += math.hypot(*(line[j + 1][:2] - line[j][:2]))
            j += 1
        target = line[j]
        return ((eye[0], ground_at(height, eye[0], eye[1]) + above, eye[1]),
                (target[0], ground_at(height, target[0], target[1]) + above * 0.9 + 1, target[1])), lens

    out = {}
    for tag, x, above in (("r01", 960, 9), ("r02", 880, 6), ("r03", 800, 5), ("r04", 720, 5), ("r05", 640, 6), ("r06", 520, 7),
                          ("r07", 420, 4), ("r08", 345, 6), ("r09", 265, 7)):
        out[tag] = rider(x, above)
    out["r10"] = (((288, ground_at(height, 288, -957) + 9, -957), (222, ground_at(height, 288, -957) + 6, -903)), 20)
    out["aerial_west"] = (((-60, 1885, -870), (480, 1765, -920)), 30)
    out["aerial_south"] = (((520, 1990, -380), (540, 1760, -960)), 30)
    out["aerial_east"] = (((1090, 1925, -720), (650, 1780, -880)), 30)
    for tag, ident, distance, lift, lens, slide in (("c_gate", "gate_slab", 5.0, 10.0, 24, 0), ("c_row", "row", 5.0, 8.0, 24, 0), ("c_drum", "drum_towers", 5.0, 9.0, 24, 0),
                                                    ("c_bakery", "bakery", 6.0, 2.0, 24, 0), ("c_ochre", "ochre_slab", 5.0, 7.0, 24, 0), ("c_pair", "pair", 5.0, 9.0, 24, 0),
                                                    ("m_gate", "gate_slab", 42.0, 16.0, 35, 0), ("m_drum", "drum_towers", 45.0, 16.0, 35, 0), ("m_row", "row", 36.0, 10.0, 30, 0),
                                                    ("m_bakery", "bakery", 16.0, 4.0, 30, 0), ("m_pair", "pair", 40.0, 14.0, 30, 0), ("m_ochre", "ochre_slab", 30.0, 8.0, 30, 0)):
        try:
            out[tag] = (face_view(info, height, ident, distance, lift, slide), lens)
        except StopIteration:
            pass
    for ident in buildings:
        out[f"b{ident}"] = (face_view(info, height, ident, 6.0, 1.5), 24)
    return out


def render(scene, name, eye, target, lens, out, width):
    camera = scene.camera
    camera.data.lens = lens
    camera.location = bl(*eye)
    camera.rotation_euler = (bl(*target) - bl(*eye)).to_track_quat("-Z", "Y").to_euler()
    scene.render.resolution_x, scene.render.resolution_y = width, width * 9 // 16
    scene.render.filepath = str(Path(out) / f"{name}.jpg")
    bpy.ops.render.render(write_still=True)


def setup():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    eevee = scene.eevee
    eevee.taa_render_samples = 24
    eevee.use_shadows = True
    eevee.use_raytracing = True
    eevee.shadow_pool_size = "1024"
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 90
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = 0.25
    camera = bpy.data.cameras.new("camera")
    camera.clip_start, camera.clip_end = 0.3, 6000
    scene.camera = bpy.data.objects.new("camera", camera)
    scene.collection.objects.link(scene.camera)
    light(scene)
    return scene


def kit_sheet(scene, out, width):
    meshes = load_kit()
    names = [n[:-5] for n in meshes if n.endswith("_lod0")]
    names.sort()
    wall = fresh("sheetwall")
    surface(wall, (0.12, 0.08, 0.055), 0.85)
    columns = 7
    for i, name in enumerate(names):
        x, z = (i % columns) * 3.9, -(i // columns) * 3.9
        o = bpy.data.objects.new(name, meshes[f"{name}_lod0"])
        o.location = (x, 0, z)
        scene.collection.objects.link(o)
        grid_object("w", [(x - 1.7, 0.01, z - 0.4), (x + 1.7, 0.01, z - 0.4), (x + 1.7, 0.01, z + 2.9), (x - 1.7, 0.01, z + 2.9)], [(0, 1, 2, 3)], wall)
    rows = (len(names) + columns - 1) // columns
    centre = Vector(((columns - 1) * 1.95, 0, -(rows - 1) * 1.95 + 1.3))
    camera = scene.camera
    camera.data.lens = 70
    for tag, offset in (("kit_front", Vector((-9, -52, 12))), ("kit_side", Vector((30, -44, 8)))):
        camera.location = centre + offset
        camera.rotation_euler = (centre - camera.location).to_track_quat("-Z", "Y").to_euler()
        scene.render.resolution_x, scene.render.resolution_y = width, width * 10 // 16
        scene.render.filepath = str(Path(out) / f"{tag}.jpg")
        bpy.ops.render.render(write_still=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--views", default="")
    parser.add_argument("--res", type=int, default=1280)
    parser.add_argument("--kit", action="store_true")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    args.out = Path(args.out).resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    scene = setup()
    if args.kit:
        kit_sheet(scene, args.out, args.res)
        return
    table = views([v[1:] for v in args.views.split(",") if v[:1] == "b" and v[1:].isdigit()])
    wanted = [v for v in args.views.split(",") if v] or list(table)
    wanted = [v for v in wanted if v in table]
    load_shell()
    meshes = load_kit()
    centres = [(table[v][0][0][0], table[v][0][0][2]) for v in wanted if not v.startswith("aerial")] or [(-9999.0, -9999.0)]
    instances(meshes, centres)
    panes()
    terrain([(table[v][0][0][0], table[v][0][0][2]) for v in wanted])
    for name in wanted:
        (eye, target), lens = table[name]
        render(scene, name, eye, target, lens, args.out, args.res)
        print("RENDERED", name, flush=True)


main()
