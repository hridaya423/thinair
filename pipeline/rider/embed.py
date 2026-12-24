"""Put the sleeve folds and the ski sheets into rider.glb and wipe the painted snow from the arm textures.

python embed.py --work DIR --source old.glb --out public/models/rider.glb
GLTFLoader reads them through spare slots of rider_arms: folds = clearcoatTexture, print = emissiveTexture, worn = clearcoatRoughnessTexture.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parents[1] / 'textures'))
from pack import embed, read, write

ATLASES = ('cloth', 'gear', 'arms')


def wipe(images):
    colour = images['arms_color']
    low, high = colour.min(-1).astype(int), colour.max(-1).astype(int)
    specks = ((low > 95) & (high - low < 60)).astype(np.uint8)
    specks = cv2.dilate(specks, np.ones((7, 7), np.uint8))
    print('specks', round(100 * specks.mean(), 2), 'percent')
    return {name: cv2.inpaint(pixels, specks, 4, cv2.INPAINT_TELEA) for name, pixels in images.items()}


def main():
    p = argparse.ArgumentParser()
    for name in ('work', 'source', 'out'):
        p.add_argument('--' + name, required=True)
    args = p.parse_args()
    doc, blobs = read(args.source)
    if any(im['name'] == 'rider_folds' for im in doc['images']):
        raise SystemExit('the source has the sheets already: use the file from fp.py')

    work = Path(args.work)
    images = {f.stem: np.asarray(Image.open(f).convert('RGB')) for atlas in ATLASES for f in work.glob(f'{atlas}_*.png')}
    images.update(wipe({name: images[name] for name in ('arms_color', 'arms_orm')}))

    slots = {}
    for file in ('folds', 'print', 'worn'):
        name = f'rider_{file}'
        images[name] = np.asarray(Image.open(work / f'{file}.png').convert('RGB'))
        blobs.append(b'')
        doc['bufferViews'].append({'buffer': 0})
        doc['images'].append({'name': name, 'mimeType': 'image/png', 'bufferView': len(blobs) - 1})
        doc['textures'].append({'sampler': 0, 'source': len(doc['images']) - 1})
        slots[name] = {'index': len(doc['textures']) - 1}
    arms = next(m for m in doc['materials'] if m['name'] == 'rider_arms')
    arms['emissiveTexture'] = slots['rider_print']
    arms['extensions']['KHR_materials_clearcoat'].update(clearcoatTexture=slots['rider_folds'], clearcoatRoughnessTexture=slots['rider_worn'])
    write(args.out, doc, blobs)
    embed(args.out, images, 95)


main()
