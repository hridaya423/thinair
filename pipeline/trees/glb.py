"""Minimal GLB writer: named meshes that share one alpha-tested material with embedded maps."""

import io
import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parents[1] / "textures"))
from pack import embed

FLOAT, UBYTE, USHORT, UINT = 5126, 5121, 5123, 5125


class Buffer:
    def __init__(self):
        self.data = bytearray()
        self.views, self.accessors = [], []

    def view(self, payload, target=None):
        self.data.extend(b"\0" * (-len(self.data) % 4))
        view = dict(buffer=0, byteOffset=len(self.data), byteLength=len(payload))
        if target:
            view["target"] = target
        self.data.extend(payload)
        self.views.append(view)
        return len(self.views) - 1

    def accessor(self, array, kind, component, target=34962, normalized=False, bounds=False):
        entry = dict(bufferView=self.view(array.tobytes(), target), componentType=component,
                     count=len(array), type=kind)
        if normalized:
            entry["normalized"] = True
        if bounds:
            entry["min"], entry["max"] = array.min(0).tolist(), array.max(0).tolist()
        self.accessors.append(entry)
        return len(self.accessors) - 1


def webp(path):
    out = io.BytesIO()
    Image.open(path).save(out, "WEBP", quality=90, alpha_quality=100, method=4, exact=True)
    return out.getvalue()


def write(path, meshes, images, extras):
    """meshes: {name: (positions, normals, uvs, colours, triangles)}; images: files of
    base colour, normal, occlusion/translucency/snow."""
    buf = Buffer()
    gltf_meshes = []
    for name, (pos, nrm, uv, col, tri) in meshes.items():
        index = tri.astype(np.uint16 if len(pos) < 65536 else np.uint32).reshape(-1)
        attributes = dict(
            POSITION=buf.accessor(pos.astype(np.float32), "VEC3", FLOAT, bounds=True),
            NORMAL=buf.accessor(nrm.astype(np.float32), "VEC3", FLOAT),
            TEXCOORD_0=buf.accessor(np.round(uv * 65535).astype(np.uint16), "VEC2", USHORT, normalized=True),
            COLOR_0=buf.accessor(np.round(col * 255).astype(np.uint8), "VEC4", UBYTE, normalized=True))
        indices = buf.accessor(index, "SCALAR", USHORT if index.dtype == np.uint16 else UINT, 34963)
        gltf_meshes.append(dict(name=name, primitives=[dict(attributes=attributes, indices=indices, material=0)]))
    entries = [dict(bufferView=buf.view(webp(file)), mimeType="image/webp", name=file.stem)
               for file in images]
    material = dict(
        name="tree", alphaMode="MASK", alphaCutoff=0.5, doubleSided=True,
        pbrMetallicRoughness=dict(baseColorTexture=dict(index=0), metallicFactor=0, roughnessFactor=0.86),
        normalTexture=dict(index=1), occlusionTexture=dict(index=2), extras=extras)
    root = dict(
        asset=dict(version="2.0", generator="whiteout pipeline/trees"),
        extensionsUsed=["EXT_texture_webp"], extensionsRequired=["EXT_texture_webp"],
        scene=0, scenes=[dict(nodes=list(range(len(gltf_meshes))))],
        nodes=[dict(name=m["name"], mesh=i) for i, m in enumerate(gltf_meshes)],
        meshes=gltf_meshes, materials=[material],
        textures=[dict(sampler=0, extensions=dict(EXT_texture_webp=dict(source=i))) for i in range(len(entries))],
        samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)],
        images=entries, accessors=buf.accessors, bufferViews=buf.views,
        buffers=[dict(byteLength=len(buf.data))])
    text = json.dumps(root, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    binary = bytes(buf.data) + b"\0" * (-len(buf.data) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 28 + len(text) + len(binary)))
        f.write(struct.pack("<II", len(text), 0x4E4F534A) + text)
        f.write(struct.pack("<II", len(binary), 0x004E4942) + binary)
    embed(path, {file.stem: Image.open(file) for file in images[1:]})
