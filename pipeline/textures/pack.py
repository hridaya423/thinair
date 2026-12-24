"""Saves maps that hold data. WebP halves the resolution of two of the three channels and leaves a grid of 16 pixels.

python pack.py model.glb folder [quality]

Puts the images of the folder into the model. The file name is the image name: helmet_normal.png replaces helmet_normal.
A map with weak relief stays lossless, because the error of AVIF is as large as its detail.
"""
import io
import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

WEAK = 8


def pack(path, image, quality=90):
    Path(path).with_suffix(".avif").write_bytes(avif(image, quality))


def avif(image, quality=90):
    out = io.BytesIO()
    Image.fromarray(np.asarray(image)).save(out, "AVIF", quality=quality, subsampling="4:4:4", speed=4)
    return out.getvalue()


def encoded(image, quality):
    if np.asarray(image).std((0, 1)).max() < WEAK:
        return "webp", exact(image)
    return "avif", avif(image, quality)


def exact(image):
    out = io.BytesIO()
    Image.fromarray(np.asarray(image)).save(out, "WEBP", lossless=True, exact=True, method=6)
    return out.getvalue()


def read(path):
    raw = Path(path).read_bytes()
    size = struct.unpack_from("<I", raw, 12)[0]
    doc, body = json.loads(raw[20:20 + size]), raw[28 + size:]
    return doc, [body[v.get("byteOffset", 0):][:v["byteLength"]] for v in map(stored, doc["bufferViews"])]


def stored(view):
    return view.get("extensions", {}).get("EXT_meshopt_compression", view)


def write(path, doc, blobs):
    body = bytearray()
    for view, blob in zip(map(stored, doc["bufferViews"]), blobs):
        view["byteOffset"], view["byteLength"] = len(body), len(blob)
        body += blob + b"\0" * (-len(blob) % 4)
    doc["buffers"][0]["byteLength"] = len(body)
    head = json.dumps(doc, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 4)
    Path(path).write_bytes(struct.pack("<4sIII4s", b"glTF", 2, 28 + len(head) + len(body), len(head), b"JSON") + head
                           + struct.pack("<I4s", len(body), b"BIN\0") + body)


def link(doc):
    """Names the extension that each texture needs for the type of its image."""
    needed = set()
    for texture in doc["textures"]:
        held = texture.pop("extensions", {})
        source = texture.pop("source", None)
        if source is None:
            source, = (e["source"] for e in held.values())
        kind = doc["images"][source]["mimeType"].removeprefix("image/")
        if kind in ("webp", "avif"):
            texture["extensions"] = {f"EXT_texture_{kind}": {"source": source}}
            needed.add(f"EXT_texture_{kind}")
        else:
            texture["source"] = source
    for key in ("extensionsUsed", "extensionsRequired"):
        doc[key] = sorted({e for e in doc.get(key, []) if not e.startswith("EXT_texture_")} | needed)


def embed(path, images, quality=90):
    """images: {name: pixels}"""
    doc, blobs = read(path)
    for image in doc["images"]:
        if image["name"] in images:
            kind, blobs[image["bufferView"]] = encoded(images[image["name"]], quality)
            image["mimeType"] = f"image/{kind}"
    link(doc)
    write(path, doc, blobs)


if __name__ == "__main__":
    model, folder, *quality = sys.argv[1:]
    embed(model, {f.stem: Image.open(f).convert("RGB") for f in Path(folder).glob("*.png")}, *map(int, quality))
