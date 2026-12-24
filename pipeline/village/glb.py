"""Binary glTF writer for the shell, with optional EXT_meshopt_compression."""
import json
import struct

import meshoptimizer as mo
import numpy as np

from mesh import MATERIALS

mo.encode_vertex_version(0)
mo.encode_index_version(1)

FACTORS = {"wall": (0.32, 0.22, 0.16), "trim": (0.16, 0.11, 0.08), "roofsnow": (0.82, 0.86, 0.9), "roof": (0.07, 0.05, 0.04)}
FLOAT, U8, I8, U16, U32 = 5126, 5121, 5120, 5123, 5125


def weld(arrays, packed):
    """Merge identical vertices and order them for the GPU cache."""
    record = [("pos", "<f4", 3), ("nrm", "i1" if packed else "<f4", 4 if packed else 3), ("uv", "<f4", 2), ("col", "u1", 4), ("uv1", "<f4", 2)]
    v = np.zeros(len(arrays["pos"]), dtype=record)
    v["pos"] = np.round(arrays["pos"] * 256) / 256
    v["uv"] = np.round(arrays["uv"] * 256) / 256
    v["col"] = np.round(arrays["col"] * 255)
    v["uv1"] = np.round(arrays["uv1"] * 64) / 64
    if packed:
        v["nrm"][:, :3] = np.round(arrays["nrm"] * 127)
    else:
        v["nrm"] = arrays["nrm"]
    unique, inverse = np.unique(v.view(f"V{v.dtype.itemsize}"), return_inverse=True)
    v = unique.view(v.dtype)
    idx = inverse.ravel()[arrays["idx"]].astype(np.uint32).reshape(-1, 3)
    idx = idx[(idx[:, 0] != idx[:, 1]) & (idx[:, 1] != idx[:, 2]) & (idx[:, 2] != idx[:, 0])].ravel()
    cached = np.zeros_like(idx)
    mo.optimize_vertex_cache(cached, idx, len(idx), len(v))
    remap = np.zeros(len(v), np.uint32)
    used = mo.optimize_vertex_fetch_remap(remap, cached, len(cached), len(v))
    out = np.zeros(used, v.dtype)
    live = remap != np.uint32(-1 & 0xFFFFFFFF)
    out[remap[live]] = v[live]
    return out, remap[cached]


class Writer:
    def __init__(self, compress):
        self.compress = compress
        self.blob = bytearray()
        self.plain = 0
        self.views, self.accessors = [], []

    def append(self, data):
        while len(self.blob) % 4:
            self.blob.append(0)
        offset = len(self.blob)
        self.blob += data
        return offset

    def view(self, data, count, stride, mode, target):
        raw = data.tobytes()
        view = {"buffer": 0, "byteOffset": 0, "byteLength": len(raw), "target": target}
        if mode == "ATTRIBUTES":
            view["byteStride"] = stride
        if not self.compress:
            view["byteOffset"] = self.append(raw)
        else:
            if mode == "ATTRIBUTES":
                packed = mo.encode_vertex_buffer(np.frombuffer(raw, np.uint8).reshape(count, stride), count, stride)
            else:
                packed = mo.encode_index_buffer(data.astype(np.uint32), count, int(data.max()) + 1)
            view["buffer"] = 1
            view["byteOffset"] = self.plain
            self.plain += (len(raw) + 3) & ~3
            view["extensions"] = {"EXT_meshopt_compression": {"buffer": 0, "byteOffset": self.append(packed), "byteLength": len(packed),
                                                              "byteStride": stride, "count": count, "mode": mode}}
        self.views.append(view)
        return len(self.views) - 1

    def accessor(self, view, component, count, kind, **extra):
        self.accessors.append({"bufferView": view, "componentType": component, "count": count, "type": kind, **extra})
        return len(self.accessors) - 1

    def primitive(self, arrays, material):
        v, idx = weld(arrays, self.compress)
        n = len(v)
        pos = np.ascontiguousarray(v["pos"])
        attributes = {
            "POSITION": self.accessor(self.view(pos, n, 12, "ATTRIBUTES", 34962), FLOAT, n, "VEC3", min=pos.min(0).tolist(), max=pos.max(0).tolist()),
            "TEXCOORD_0": self.accessor(self.view(np.ascontiguousarray(v["uv"]), n, 8, "ATTRIBUTES", 34962), FLOAT, n, "VEC2"),
            "TEXCOORD_1": self.accessor(self.view(np.ascontiguousarray(v["uv1"]), n, 8, "ATTRIBUTES", 34962), FLOAT, n, "VEC2"),
            "COLOR_0": self.accessor(self.view(np.ascontiguousarray(v["col"]), n, 4, "ATTRIBUTES", 34962), U8, n, "VEC4", normalized=True),
        }
        if self.compress:
            attributes["NORMAL"] = self.accessor(self.view(np.ascontiguousarray(v["nrm"]), n, 4, "ATTRIBUTES", 34962), I8, n, "VEC3", normalized=True)
        else:
            attributes["NORMAL"] = self.accessor(self.view(np.ascontiguousarray(v["nrm"]), n, 12, "ATTRIBUTES", 34962), FLOAT, n, "VEC3")
        small = n < 65535
        data = idx.astype(np.uint16 if small else np.uint32)
        indices = self.accessor(self.view(data, len(data), 2 if small else 4, "TRIANGLES", 34963), U16 if small else U32, len(data), "SCALAR")
        return {"attributes": attributes, "indices": indices, "material": material}


def write_glb(path, nodes, compress=True):
    """nodes: [(name, translation, {material: arrays with positions relative to the translation})]."""
    w = Writer(compress)
    gltf_nodes, meshes = [], []
    for name, translation, prims in nodes:
        primitives = [w.primitive(prims[m], k) for k, m in enumerate(MATERIALS) if m in prims]
        meshes.append({"name": name, "primitives": primitives})
        gltf_nodes.append({"name": name, "translation": [float(t) for t in translation], "mesh": len(meshes) - 1})
    materials = [{"name": m, "pbrMetallicRoughness": {"baseColorFactor": [*FACTORS[m], 1], "metallicFactor": 0, "roughnessFactor": 0.85}} for m in MATERIALS]
    doc = {"asset": {"version": "2.0", "generator": "whiteout village"}, "scene": 0,
           "scenes": [{"nodes": list(range(len(gltf_nodes)))}], "nodes": gltf_nodes, "meshes": meshes, "materials": materials,
           "accessors": w.accessors, "bufferViews": w.views}
    while len(w.blob) % 4:
        w.blob.append(0)
    doc["buffers"] = [{"byteLength": len(w.blob)}]
    if compress:
        doc["buffers"].append({"byteLength": w.plain, "extensions": {"EXT_meshopt_compression": {"fallback": True}}})
        doc["extensionsUsed"] = doc["extensionsRequired"] = ["EXT_meshopt_compression", "KHR_mesh_quantization"]
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    path.write_bytes(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(text) + 8 + len(w.blob))
                     + struct.pack("<II", len(text), 0x4E4F534A) + text
                     + struct.pack("<II", len(w.blob), 0x004E4942) + bytes(w.blob))
    return path.stat().st_size
