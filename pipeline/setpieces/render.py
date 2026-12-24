"""Render review views from the exported GLB.

blender --background --python render.py -- <setpieces.glb> <out_dir> <piece>[:view,view] ...
Extra flags: --small (half size), --backfaces (paint back faces magenta).
"""

import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).parent))
sys.dont_write_bytecode = True
from views import VIEWS

SUN_AZIMUTH, SUN_ELEVATION = math.radians(235), math.radians(6)
SNOW = (0.80, 0.85, 0.93, 1)


def blender(p):
    return Vector((p[0], -p[2], p[1]))


def adapt_materials(backfaces):
    """Show COLOR_0 the way the game will: occlusion darkens, snow amount whitens."""
    for mat in bpy.data.materials:
        if not mat.use_nodes:
            continue
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
        if not bsdf or not bsdf.inputs["Base Color"].is_linked:
            continue
        for link in list(links):
            if link.to_node == bsdf and link.to_socket.name == "Base Color":
                source = link.from_node
                while source.type != "TEX_IMAGE":
                    source = source.inputs[6 if source.type == "MIX" else 0].links[0].from_node
                links.remove(link)
        attr = nodes.new("ShaderNodeAttribute")
        attr.attribute_name = "Color"
        split = nodes.new("ShaderNodeSeparateColor")
        links.new(attr.outputs["Color"], split.inputs["Color"])

        def mix(blend, a, b, factor):
            node = nodes.new("ShaderNodeMix")
            node.data_type, node.blend_type = "RGBA", blend
            for socket, value in ((node.inputs[6], a), (node.inputs[7], b), (node.inputs[0], factor)):
                if isinstance(value, bpy.types.NodeSocket):
                    links.new(value, socket)
                else:
                    socket.default_value = value
            return node.outputs[2]

        colour = source.outputs["Color"]
        if not mat.name.startswith(("snow", "mural")):
            colour = mix("MIX", colour, SNOW, split.outputs["Green"])
            grey = nodes.new("ShaderNodeCombineColor")
        for i in range(3):
            links.new(split.outputs["Red"], grey.inputs[i])
        colour = mix("MULTIPLY", colour, grey.outputs["Color"], 0.55)
        links.new(colour, bsdf.inputs["Base Color"])
        if mat.name.startswith("ice"):
            bsdf.inputs["Transmission Weight"].default_value = 0.7
            bsdf.inputs["Roughness"].default_value = 0.08
        if backfaces:
            geometry = nodes.new("ShaderNodeNewGeometry")
            links.new(mix("MIX", colour, (1, 0, 1, 1), geometry.outputs["Backfacing"]), bsdf.inputs["Base Color"])


def world():
    w = bpy.data.worlds.new("sky")
    bpy.context.scene.world = w
    w.use_nodes = True
    nodes, links = w.node_tree.nodes, w.node_tree.links
    coord = nodes.new("ShaderNodeTexCoord")
    sep = nodes.new("ShaderNodeSeparateXYZ")
    links.new(coord.outputs["Generated"], sep.inputs[0])
    ramp = nodes.new("ShaderNodeValToRGB")
    links.new(sep.outputs["Z"], ramp.inputs["Fac"])
    stops = [(0.0, (0.55, 0.50, 0.52)), (0.07, (0.48, 0.58, 0.70)), (0.3, (0.16, 0.36, 0.60)), (1.0, (0.035, 0.11, 0.28))]
    elements = ramp.color_ramp.elements
    for i, (pos, col) in enumerate(stops):
        element = elements[i] if i < 2 else elements.new(pos)
        element.position, element.color = pos, (*col, 1)
    bg = nodes["Background"]
    links.new(ramp.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 0.95


def lamp(kind, location, energy, colour, size=1.0, aim=None):
    data = bpy.data.lights.new(kind, kind)
    data.energy, data.color = energy, colour
    if kind == "AREA":
        data.size = size
    obj = bpy.data.objects.new(kind, data)
    bpy.context.collection.objects.link(obj)
    obj.location = location
    obj.visible_camera = False
    if aim:
        obj.rotation_euler = (Vector(aim)).to_track_quat("-Z", "Y").to_euler()
    return obj


def ground(height, hole):
    size = 700
    mat = bpy.data.materials.new("ground")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.74, 0.79, 0.87, 1)
    bsdf.inputs["Roughness"].default_value = 0.6
    noise = mat.node_tree.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 0.35
    noise.inputs["Detail"].default_value = 5
    geometry = mat.node_tree.nodes.new("ShaderNodeNewGeometry")
    mat.node_tree.links.new(geometry.outputs["Position"], noise.inputs["Vector"])
    bump = mat.node_tree.nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.35
    mat.node_tree.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    mat.node_tree.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    quads = [(-size, -size, size, size)]
    if hole:
        x0, y0, x1, y1 = hole
        quads = [(-size, -size, size, y0), (-size, y1, size, size), (-size, y0, x0, y1), (x1, y0, size, y1)]
    for x0, y0, x1, y1 in quads:
        mesh = bpy.data.meshes.new("ground")
        mesh.from_pydata([(x0, y0, height), (x1, y0, height), (x1, y1, height), (x0, y1, height)], [], [(0, 1, 2, 3)])
        mesh.materials.append(mat)
        bpy.context.collection.objects.link(bpy.data.objects.new("ground", mesh))


def cliff(edge_z, depth):
    """Flat shelf behind the edge, a rock drop in front of it and the snow far below."""
    ground(depth, None)
    rock = bpy.data.materials.new("cliff")
    rock.use_nodes = True
    rock.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.09, 0.085, 0.08, 1)
    edge, far = -edge_z, 700
    for name, points, mat in (
            ("shelf", [(-far, -far, -0.04), (far, -far, -0.04), (far, edge, -0.04), (-far, edge, -0.04)], "ground"),
            ("face", [(-far, edge, depth), (far, edge, depth), (far, edge, -0.04), (-far, edge, -0.04)], "cliff")):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(points, [], [(0, 3, 2, 1) if name == "face" else (0, 1, 2, 3)])
        mesh.materials.append(bpy.data.materials[mat])
        bpy.context.collection.objects.link(bpy.data.objects.new(name, mesh))


def setup(glb, piece, backfaces, small):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb))
    lod = piece.endswith("_lod1")
    keep = bpy.data.objects[piece]
    wanted = {keep, *keep.children_recursive}
    for obj in list(bpy.data.objects):
        if obj not in wanted:
            bpy.data.objects.remove(obj)
    adapt_materials(backfaces)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for device in prefs.devices:
        device.use = device.type == "OPTIX"
    scene.cycles.device = "GPU"
    scene.cycles.samples = 24 if small else 64
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = (960, 540) if small else (1600, 900)
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 92
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    world()
    sun_dir = blender((math.sin(SUN_AZIMUTH) * math.cos(SUN_ELEVATION), math.sin(SUN_ELEVATION),
                       -math.cos(SUN_AZIMUTH) * math.cos(SUN_ELEVATION)))
    sun = lamp("SUN", (0, 0, 50), 5.2, (1.0, 0.60, 0.33), aim=-sun_dir)
    sun.data.angle = math.radians(0.6)
    name = piece.removesuffix("_lod1")
    if name == "cable_station":
        cliff(-5.9, -9.0)
    else:
        ground(-0.04, (-4.4, -0.2, 4.4, 64.2) if name == "tunnel" else None)
    return scene, lod


def shoot(scene, out, label, view):
    pos, target, fov = view["pos"], view["target"], view.get("fov", 75)
    cam_data = bpy.data.cameras.new("cam")
    cam_data.angle = math.radians(fov)
    cam = bpy.data.objects.new("cam", cam_data)
    bpy.context.collection.objects.link(cam)
    cam.location = blender(pos)
    cam.rotation_euler = (blender(target) - blender(pos)).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam
    scene.view_settings.exposure = view.get("exposure", 0.0)
    extra = []
    if view.get("interior"):
        for bay in (2, 4, 9, 11, 15, 17, 22, 24):
            extra.append(lamp("AREA", blender((7.5, 4.3, -(2.4 * bay + 1.2))), 260, (0.72, 0.84, 1.0), 1.8,
                              aim=blender((-1, -0.55, 0))))
        for z, d in ((2.0, -1), (-66.0, 1)):
            extra.append(lamp("AREA", blender((0, 5.0, z)), 900, (0.9, 0.93, 1.0), 8.0, aim=blender((0, -0.25, d))))
        for z in range(-12, -60, -16):
            extra.append(lamp("AREA", blender((1.5, 8.2, z)), 90, (1.0, 0.82, 0.62), 4.0, aim=blender((-0.6, -1, 0))))
    scene.render.filepath = str(out / f"{label}.jpg")
    bpy.ops.render.render(write_still=True)
    for obj in (*extra, cam):
        bpy.data.objects.remove(obj)


def main():
    args = sys.argv[sys.argv.index("--") + 1:]
    flags = {a for a in args if a.startswith("--")}
    args = [a for a in args if a not in flags]
    glb, out = Path(args[0]), Path(args[1])
    out.mkdir(parents=True, exist_ok=True)
    for spec in args[2:]:
        piece, _, chosen = spec.partition(":")
        views = VIEWS[piece.removesuffix("_lod1")]
        scene, _ = setup(glb, piece, "--backfaces" in flags, "--small" in flags)
        for view_name in chosen.split(",") if chosen else views:
            shoot(scene, out, f"{piece}_{view_name}", views[view_name])


main()
