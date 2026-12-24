# Litter

Dry plants, snow clods, plough berms and melt patches on the open snow. `src/world/litter.ts` draws them.

```sh
python pipeline/litter/build.py public/models/litter.glb
python pipeline/litter/mask.py <planes.raw>
npx rolldown pipeline/litter/place.ts --format esm --platform node -d <work_dir>
node <work_dir>/place.js <planes.raw>
```

Run the commands from the repository root. The Python needs numpy, pillow and scipy.

- `build.py` makes 18 meshes with three levels each. `KINDS` in `build.py`, `place.ts` and `litter.ts` must keep the same order.
- `mask.py` writes four 2048 px planes: rock, groomed, tree shade, village paths.
- `place.ts` writes `public/data/litter.bin`, at most 60 000 items of 8 bytes: x and z (u16, 1/16 m, offset 2048 m), kind,
  size `(b / 255)² · 3.2` m, yaw, and one free value. If there are too many, it drops the items that are far from the course.
- `PLOUGHED` in `place.ts` lists the plough lines as from, to and offset along the course, in metres.
- Run `place.ts` again after a change to the height field, the course, the village, the trees, the boulders or
  `record.bin`. It keeps items clear of the course line and of the recorded landings.

The height of an item is not stored. The vertex shader reads it from the terrain surface.
