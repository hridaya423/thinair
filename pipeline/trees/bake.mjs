// node bake.mjs <out_dir> <models_dir>: render the impostor views of every variant's LOD0 as raw RGBA tiles.
import { mkdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { openViewer } from './browser.mjs';

const VARIANTS = ['spruce_a', 'spruce_b', 'spruce_c', 'spruce_d', 'snag', 'broadleaf_bare', 'spruce_old', 'spruce_broken', 'spruce_twin', 'spruce_young', 'snag_tall'];
const AZIMUTHS = 8;
const ELEVATIONS = [0, 35];
const TILE_WIDTH = 200;
const MARGIN = 1 + 10 / TILE_WIDTH;

const views = ELEVATIONS.flatMap((elevation) =>
  Array.from({ length: AZIMUTHS }, (_, i) => ({ azimuth: (i * 360) / AZIMUTHS, elevation })));

function frame(points) {
  const heights = points.map((p) => p[1]);
  const centre = (Math.max(...heights) + Math.min(0, ...heights)) / 2;
  let halfWidth = 0;
  let halfHeight = 0;
  for (const { azimuth, elevation } of views) {
    const a = (azimuth * Math.PI) / 180;
    const e = (elevation * Math.PI) / 180;
    for (const [x, y, z] of points) {
      halfWidth = Math.max(halfWidth, Math.abs(x * Math.cos(a) - z * Math.sin(a)));
      const up = (y - centre) * Math.cos(e) - (x * Math.sin(a) + z * Math.cos(a)) * Math.sin(e);
      halfHeight = Math.max(halfHeight, Math.abs(up));
    }
  }
  const height = Math.ceil((TILE_WIDTH * halfHeight) / halfWidth);
  const size = [2 * halfWidth * MARGIN, (2 * halfWidth * MARGIN * height) / TILE_WIDTH];
  return { centre, size, tile: [TILE_WIDTH, height] };
}

const out = process.argv[2];
await mkdir(out, { recursive: true });
const { page, close } = await openViewer(process.argv[3]);
const layout = { atlas: [TILE_WIDTH * views.length, 0], azimuths: AZIMUTHS, elevations: ELEVATIONS, variants: {} };
let top = 0;
for (const name of VARIANTS) {
  const { centre, size, tile } = frame(await page.evaluate((n) => window.bounds(n), name));
  const placed = views.map((view, i) => [i * TILE_WIDTH, top]);
  const pivots = ELEVATIONS.map((e) => [0.5, 0.5 + (centre * Math.cos((e * Math.PI) / 180)) / size[1]]);
  layout.variants[name] = { centre, size, tile, views: placed, pivots, foliage: name.startsWith('spruce') ? 1 : 0 };
  for (const [i, view] of views.entries()) {
    for (const mode of [0, 1]) {
      const job = { name, ...view, width: tile[0], height: tile[1], size, centre, mode };
      const data = await page.evaluate((j) => window.bake(j), job);
      await writeFile(join(out, `${name}_${i}_${mode}.raw`), Buffer.from(data, 'base64'));
    }
  }
  top += tile[1];
  console.log(name, 'tile', tile.join('x'), 'size', size.map((v) => v.toFixed(2)).join('x'), 'rows end', top);
}
layout.atlas[1] = Math.ceil(top / 128) * 128;
await writeFile(join(out, 'layout.json'), JSON.stringify(layout));
await close();
