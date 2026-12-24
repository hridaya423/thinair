# Start hut

Run from the repository root with Blender 4.2, an OptiX GPU, the existing gltfpack CLI under `.cache/tools/node_modules` and Python 3.12 with NumPy, Pillow and OpenCV. Use the four 1K diffuse and normal JPG pairs listed in [the credits](../../docs/credits/start.md), stored with the village scans under `.cache/fac/scans/<asset>_{diff,nor}.jpg`.

```powershell
$work = Join-Path $env:TEMP 'start-bake'
New-Item -ItemType Directory -Force $work
node pipeline/start/cycles.mjs $work model
node pipeline/start/cycles.mjs $work shut 160
node pipeline/start/cycles.mjs $work open 160
python pipeline/start/finish.py $work model shut open detail
python pipeline/start/check.py $work
```

Rebuild the model and both light maps together when changing geometry. The chart packer gives the near timber and props more texels per metre than the outside walls. The light maps store the fourth root of linear radiance divided by six. Both doors and structure use the same atlas, with the leaves rotated for the second bake. UV0 addresses the light maps and UV1 addresses the timber strips.

Cycles renders at 3072 × 3072 with four texels of bleed. The packing step averages 2 × 2 samples of linear radiance before encoding to keep both states and the timber within 43 MB including mipmaps.

The GLB contains the lodge, the lantern globe and four leaves. The red channel of the colour attribute identifies the finish. Positions are in metres relative to the start on the snow. The hinge centres and swing in `bake.py`, `check.py` and `hut.ts` must agree.
