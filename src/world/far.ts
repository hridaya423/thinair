import * as THREE from 'three/webgpu';
import { rebound, SNOW, tsl, type N } from '../core/tsl';
import type { Environment } from './env';
import { decodeHeights, inflate } from './heightfield';

const {
  abs, cameraPosition, float, Fn, length, max, mix, normalize, positionWorld, sin, smoothstep, sqrt, texture,
  transformNormalToView, vec2, vec3, vec4,
} = tsl;

interface Ring {
  file: string;
  side: number;
  cell: number;
  hole: number;
  reach: number;
  maps: string[];
}

interface Surface {
  half: number;
  map: THREE.DataTexture;
  horizon: THREE.DataTexture;
}

const TILES = 3;

const RINGS: Ring[] = [
  { file: 'far1', side: 1024, cell: 16, hole: 2048 - 48, reach: 8000, maps: ['farA', 'farB'] },
  { file: 'far2', side: 1024, cell: 48, hole: 7700, reach: 20000, maps: ['farB'] },
  { file: 'far3', side: 512, cell: 220, hole: 19500, reach: 55000, maps: ['farC'] },
];

const HALVES: Record<string, number> = { farA: 6144, farB: 20480, farC: 56320 };
const SEAM = [5000, 6000] as const;

async function atlas(url: string, cols: number, rows: number, format: THREE.PixelFormat) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url}: ${res.status}`);
  const image = await createImageBitmap(await res.blob(), { colorSpaceConversion: 'none' });
  const w = image.width / cols;
  const h = image.height / rows;
  const g = new OffscreenCanvas(image.width, image.height).getContext('2d', { willReadFrequently: true })!;
  g.drawImage(image, 0, 0);
  image.close();
  const channels = cols * rows;
  const data = new Uint8Array(w * h * channels);
  for (let c = 0; c < channels; c++) {
    const plane = g.getImageData((c % cols) * w, Math.floor(c / cols) * h, w, h).data;
    for (let k = 0; k < w * h; k++) data[k * channels + c] = plane[k * 4];
  }
  const t = new THREE.DataTexture(data, w, h, format);
  t.minFilter = THREE.LinearMipmapLinearFilter;
  t.magFilter = THREE.LinearFilter;
  t.generateMipmaps = true;
  t.anisotropy = 8;
  t.needsUpdate = true;
  return t;
}

async function loadSurface(base: string, name: string): Promise<Surface> {
  const [map, horizon] = await Promise.all([
    atlas(`${base}data/${name}.webp`, 2, 2, THREE.RGBAFormat),
    atlas(`${base}data/${name}h.webp`, 2, 1, THREE.RGFormat),
  ]);
  return { half: HALVES[name], map, horizon };
}

function ringTiles(h: Float32Array, r: Ring, stride: number) {
  const w = r.side;
  const pos = new Float32Array(w * w * 3);
  for (let j = 0; j < w; j++) {
    for (let i = 0; i < w; i++) {
      const k = j * w + i;
      const x = (i - w / 2 + 0.5) * r.cell;
      const z = (j - w / 2 + 0.5) * r.cell;
      const seam = Math.max(Math.abs(x), Math.abs(z)) < r.hole + r.cell * 2.5 ? r.cell * 0.12 : 0;
      pos[k * 3] = x;
      pos[k * 3 + 1] = h[k] - seam;
      pos[k * 3 + 2] = z;
    }
  }
  const tiles: number[][] = Array.from({ length: TILES * TILES }, () => []);
  const down = stride * w;
  for (let j = 0; j < w - stride; j += stride) {
    for (let i = 0; i < w - stride; i += stride) {
      const k = j * w + i;
      const x = Math.max(Math.abs(pos[k * 3]), Math.abs(pos[(k + stride) * 3]));
      const z = Math.max(Math.abs(pos[k * 3 + 2]), Math.abs(pos[(k + down) * 3 + 2]));
      const inner = Math.max(x, z);
      if (inner < r.hole || inner > r.reach) continue;
      tiles[Math.floor((j * TILES) / w) * TILES + Math.floor((i * TILES) / w)].push(k, k + down, k + stride, k + stride, k + down, k + down + stride);
    }
  }
  const position = new THREE.BufferAttribute(pos, 3);
  return tiles.filter((index) => index.length).map((index) => {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', position);
    g.setIndex(index);
    const box = new THREE.Box3();
    const p = new THREE.Vector3();
    for (const k of index) box.expandByPoint(p.fromBufferAttribute(position, k));
    g.boundingSphere = box.getBoundingSphere(new THREE.Sphere());
    return g;
  });
}

function material(surfaces: Surface[], env: Environment, noise: THREE.Texture, rock: THREE.DataArrayTexture, forms: THREE.DataArrayTexture) {
  const m = new THREE.MeshStandardNodeMaterial({ metalness: 0, roughness: 0.92 });
  const world = positionWorld;
  const p = world.xz;
  const blend = smoothstep(SEAM[0], SEAM[1], max(abs(p.x), abs(p.y)));
  const read = (key: 'map' | 'horizon') => {
    const [near, far] = surfaces.map((s) => texture(s[key], p.div(s.half * 2).add(0.5)) as N);
    return far ? mix(near, far, blend) : near;
  };
  const surf = read('map');
  const hz = read('horizon');
  const distance = length(world.sub(cameraPosition));
  const rough = texture(noise, p.div(173)).rg.sub(0.5);
  const fine = texture(noise, p.div(41).add(0.31)).rg.sub(0.5);

  const slope = surf.rg.mul(2).sub(1);
  const warp = sin(p.x.div(830).add(p.y.div(1270))).mul(90);
  const chutes = texture(noise, vec2(p.x.add(p.y.mul(0.6)).add(rough.x.mul(40)).div(77), world.y.div(1100))).g;
  const rocky = smoothstep(0.02, 0.6, surf.b.oneMinus());
  const east = smoothstep(-0.2, 0.2, abs(slope.x).sub(abs(slope.y)));
  const rib = (u: N, shift: number) => texture(noise, vec2(u.add(shift).div(330), world.y.div(1300))).r;
  const ribEast = rib(p.y, 0);
  const ribNorth = rib(p.x, 0);
  const elevation = env.sunDir.y.div(max(length(env.sunDir.xz), 1e-3));
  const low = smoothstep(0.4, 0.06, elevation);
  const relief = mix(6, 0.55, low);
  const gullies = vec2(ribNorth.sub(rib(p.x, 9)).mul(east.oneMinus()), ribEast.sub(rib(p.y, 9)).mul(east)).mul(rocky).mul(relief);
  const up = world.y.add(warp).negate().div(620);
  const chart = (u: N) => vec2(u.add(warp).div(620), up);
  const paint = mix(texture(rock, chart(p.x)).depth(2), texture(rock, chart(p.y)).depth(2), east);
  const shape = mix(texture(forms, chart(p.x)).depth(2), texture(forms, chart(p.y)).depth(2), east);
  const ledge = smoothstep(0.53, 0.65, shape.g.add(rough.x.mul(0.16)));
  const mass = texture(noise, p.div(870).add(0.17)).rgb.sub(0.5);
  const fall = (u: N) => texture(noise, vec2(u.div(540), world.y.div(1150))).rgb.sub(0.5);
  const crag = mix(fall(p.x), fall(p.y), east);
  const steep = smoothstep(0.32, 0.62, length(slope));
  const cover = mix(0.24, mix(1, 0.72, steep), surf.b).add(rough.y.mul(0.4)).add(crag.x.mul(1.5)).add(mass.x.mul(0.8))
    .add(ledge.mul(0.5).add(smoothstep(0.55, 0.72, chutes).mul(0.3)).sub(0.14).mul(rocky));
  const snow = smoothstep(0.36, 0.52, cover);

  const forestness = surf.a.add(fine.y.mul(0.33).add(rough.x.mul(0.53)).add(mass.y.mul(0.8)).add(crag.y.mul(0.7)).mul(smoothstep(0.02, 0.2, surf.a)));
  const crowns = texture(noise, p.div(118));
  const shade = texture(noise, p.add(env.sunDir.xz.mul(7)).div(118)).b;
  const gap = forestness.mul(1.17).min(0.89);
  const tree = smoothstep(gap.add(0.07), gap.sub(0.07), crowns.b).mul(smoothstep(0.03, 0.14, forestness));
  const distant = smoothstep(2500, 9000, distance);
  const forest = mix(tree, smoothstep(0.16, 0.3, forestness), distant);
  const cast = smoothstep(gap.add(0.1), gap.sub(0.05), shade).mul(smoothstep(0.03, 0.14, forestness)).mul(distant.oneMinus());

  const detail = mix(0.75, 0.3, snow);
  const ribs = shape.r.sub(0.5).mul(mix(2.2, 0.7, snow));
  const steps = normalize(slope.add(1e-4)).mul(shape.g.sub(0.5).add(crag.y)).mul(mix(-1.5, -0.3, snow)).mul(rocky);
  const nxz = slope.add(gullies).add(vec2(crag.x.add(mass.x), crag.y.add(mass.y)).mul(mix(0.9, 0.55, snow))).add(vec2(east.oneMinus(), east).mul(ribs)).add(steps).add(rough.mul(detail)).add(fine.mul(detail.mul(0.8)))
    .add(vec2(crowns.r.sub(0.5), crowns.g.sub(0.5)).mul(forest).mul(1.1));
  const rise = sqrt(max(slope.dot(slope).oneMinus(), 0.02));
  const normal = normalize(vec3(nxz.x, rise, nxz.y));

  m.colorNode = Fn(() => {
    const grain = vec3(paint.rgb.dot(vec3(0.3, 0.55, 0.15)));
    const stone = mix(grain, paint.rgb, 0.42).mul(mix(vec3(0.99, 1, 1.02), vec3(1.42, 1.3, 1.09), texture(noise, p.div(700)).r));
    const scour = rough.y.mul(0.08).add(fine.x.mul(0.05));
    const white = SNOW.old.mul(scour.add(1));
    const floor = mix(white, vec3(0.04, 0.045, 0.045), smoothstep(0.05, 0.5, forestness).mul(0.75));
    const ground = mix(stone, floor, snow);
    const spruce = mix(vec3(0.009, 0.012, 0.009), vec3(0.02, 0.025, 0.015), smoothstep(0.35, 0.75, fine.x.add(crowns.g)));
    return vec4(mix(ground, spruce, forest), 1);
  })();
  m.normalNode = transformNormalToView(normal);
  const sky = hz.g.mul(smoothstep(-0.32, 0.16, crag.z.add(mass.x.mul(0.6))).mul(0.4).add(0.6));
  m.aoNode = mix(sky, rebound(sky, float(0.88)), snow);
  (m as N).sunlightNode = Fn(() => {
    const horizon = hz.r.add(rough.y.mul(0.09).add(crag.x.add(mass.z).mul(0.16)));
    const penumbra = low.mul(0.02).add(0.04);
    const facing = normal.dot(env.sunDir);
    const open = smoothstep(horizon.sub(penumbra), horizon.add(penumbra), elevation);
    const sunlit = smoothstep(-0.04, 0.12, facing);
    return float(open.mul(sunlit).mul(cast.mul(0.6).oneMinus()));
  });
  return m;
}

export async function farMountains(base: string, env: Environment, noise: THREE.Texture, rock: THREE.DataArrayTexture, forms: THREE.DataArrayTexture, stride: number) {
  const group = new THREE.Group();
  const names = [...new Set(RINGS.flatMap((r) => r.maps))];
  const [heights, surfaces] = await Promise.all([
    Promise.all(RINGS.map(async (r) => decodeHeights(await inflate(`${base}data/${r.file}.bin`), -200, 0.1, r.side))),
    Promise.all(names.map((n) => loadSurface(base, n))),
  ]);
  RINGS.forEach((r, i) => {
    const m = material(r.maps.map((n) => surfaces[names.indexOf(n)]), env, noise, rock, forms);
    for (const g of ringTiles(heights[i], r, stride)) {
      const mesh = new THREE.Mesh(g, m);
      mesh.receiveShadow = true;
      group.add(mesh);
    }
  });
  return group;
}
