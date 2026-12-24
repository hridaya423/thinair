"""Rebuild public/models/rider.glb.

blender --background --factory-startup --python build.py -- --base human_base_meshes_bundle.blend --work DIR
Add --from bake|paint|export|arms to resume from the .blend files kept in DIR.
The arms stage reads sleeve_ski.npz and sleeve_flight.npz from DIR: make them with sleeve.py on rig.blend.
"""
import argparse
import os
import sys
import time

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import bake
import export
import fp
import geo
import paint

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STAGES = ('geo', 'bake', 'paint', 'export', 'arms')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base')
    parser.add_argument('--work', required=True)
    parser.add_argument('--out', default=os.path.join(ROOT, 'public', 'models', 'rider.glb'))
    parser.add_argument('--from', dest='start', choices=STAGES, default='geo')
    args = parser.parse_args(sys.argv[sys.argv.index('--') + 1:])
    work = os.path.abspath(args.work)
    os.makedirs(work, exist_ok=True)
    start = STAGES.index(args.start)
    began = time.time()

    def stage(name):
        print(f'stage {name} at {time.time() - began:.0f}s', flush=True)
        return start <= STAGES.index(name)

    if stage('geo'):
        geo.build(args.base)
        bpy.ops.wm.save_as_mainfile(filepath=f'{work}/geo.blend')
    if stage('bake'):
        bpy.ops.wm.open_mainfile(filepath=f'{work}/geo.blend')
        bake.bake_all(work)
        bpy.ops.wm.save_as_mainfile(filepath=f'{work}/uv.blend')
    if stage('paint'):
        bpy.ops.wm.open_mainfile(filepath=f'{work}/uv.blend')
        paint.paint_all(work)
    if stage('export'):
        bpy.ops.wm.open_mainfile(filepath=f'{work}/uv.blend')
        export.assemble(work)
        bpy.ops.wm.save_as_mainfile(filepath=f'{work}/rig.blend')
    if stage('arms'):
        bpy.ops.wm.open_mainfile(filepath=f'{work}/rig.blend')
        fp.add(work)
        export.write_glb(args.out)
    print(f'done at {time.time() - began:.0f}s', flush=True)


main()
