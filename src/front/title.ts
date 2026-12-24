import * as THREE from 'three/webgpu';
import { mulberry } from '../core/math';
import { tsl, type N } from '../core/tsl';

const SCALE = 74 / 493;
const BOX = { left: -40, top: 41, width: 80, height: 36, dots: 16 };
const FAR = 1e12;
const PATHS = [
  'M1 14Q35 10 69 8V38L51 40V164L18 156V44L1 46Z',
  'M74 8L106 6V72H122V5L155 3V187L122 180V102L106 101V176L74 169Z',
  'M161 3L194 2V196L161 189Z',
  'M200 2L233 1L258 110L267 1H296L278 187L249 209L229 107V204L200 197Z',
  'M305 1L350 3L368 181L334 188L326 44L314 193L282 200Z',
  'M373 4L405 6V173L373 180Z',
  'M411 6L454 10Q491 14 491 48V68Q491 89 475 96Q486 103 488 119L494 154L461 162L455 118Q454 106 444 107V165L411 172ZM444 38V80Q460 81 460 69V52Q460 39 444 38Z',
];

export const THICK = 3.2;
const ROUND = 2.05;
export const SKIRT = 0.3;

function squared(grid: Float64Array, width: number, height: number) {
  const most = Math.max(width, height);
  const f = new Float64Array(most);
  const z = new Float64Array(most + 1);
  const v = new Uint16Array(most);
  const pass = (offset: number, stride: number, length: number) => {
    for (let q = 0; q < length; q++) f[q] = grid[offset + q * stride];
    let k = 0;
    v[0] = 0;
    z[0] = -FAR;
    z[1] = FAR;
    for (let q = 1; q < length; q++) {
      let s = 0;
      do s = (f[q] - f[v[k]] + q * q - v[k] * v[k]) / (q - v[k]) / 2; while (s <= z[k] && --k > -1);
      v[++k] = q;
      z[k] = s;
      z[k + 1] = FAR;
    }
    for (let q = 0, i = 0; q < length; q++) {
      while (z[i + 1] < q) i++;
      grid[offset + q * stride] = f[v[i]] + (q - v[i]) ** 2;
    }
  };
  for (let x = 0; x < width; x++) pass(x, width, height);
  for (let y = 0; y < height; y++) pass(y * width, 1, width);
}

function softened(from: Float32Array, width: number, height: number, reach: number) {
  let a = from;
  for (const stride of [1, width, 1, width]) {
    const b = new Float32Array(a.length);
    for (let y = reach; y < height - reach; y++) for (let x = reach; x < width - reach; x++) {
      const at = y * width + x;
      let sum = 0;
      for (let k = -reach; k <= reach; k++) sum += a[at + k * stride];
      b[at] = sum / (2 * reach + 1);
    }
    a = b;
  }
  return a;
}

function melted() {
  const random = mulberry(4471);
  const waves = Array.from({ length: 22 }, (_, i) => {
    const turn = random() * 6.283;
    const size = 1.3 * 1.17 ** i;
    return { x: (Math.cos(turn) * 6.283) / size, y: (Math.sin(turn) * 6.283) / size, shift: random() * 6.283, deep: 0.0075 * size ** 0.72 };
  });
  return (x: number, y: number) => waves.reduce((sum, w) => sum + Math.sin(x * w.x + y * w.y + w.shift) * w.deep, 0);
}

export function relief() {
  const { left, top, dots } = BOX;
  const width = BOX.width * dots;
  const height = BOX.height * dots;
  const page = new OffscreenCanvas(width, height).getContext('2d', { willReadFrequently: true })!;
  page.setTransform(SCALE * dots, 0, 0, SCALE * dots, (-247.5 * SCALE - left) * dots, (top - 38.5 - SCALE) * dots);
  for (const path of PATHS) page.fill(new Path2D(path), 'evenodd');
  const cover = page.getImageData(0, 0, width, height).data;
  const outer = new Float64Array(width * height);
  const inner = new Float64Array(width * height);
  for (let i = 0; i < outer.length; i++) {
    const a = cover[i * 4 + 3] / 255;
    outer[i] = a === 1 ? 0 : a ? Math.max(0, 0.5 - a) ** 2 : FAR;
    inner[i] = a === 0 ? 0 : a < 1 ? Math.max(0, a - 0.5) ** 2 : FAR;
  }
  squared(outer, width, height);
  squared(inner, width, height);
  const within = Float32Array.from(outer, (v, i) => (Math.sqrt(inner[i]) - Math.sqrt(v)) / dots);
  const eased = softened(within, width, height, 3);
  const melt = melted();
  const surface = new Float32Array(width * height);
  for (let y = 0, i = 0; y < height; y++) for (let x = 0; x < width; x++, i++) {
    const d = Math.min(1, Math.max(0, eased[i] + 0.04) / ROUND);
    const dome = Math.sqrt(1 - (1 - d) ** 2);
    surface[i] = THICK * (SKIRT + (0.92 - SKIRT) * dome) + (d > 0 ? melt(x / dots, y / dots) * dome : 0);
  }
  const data = new Uint16Array(width * height * 4);
  const half = THREE.DataUtils.toHalfFloat;
  for (let y = 1, i = width; y < height - 1; y++) for (let x = 0; x < width; x++, i++) {
    data[i * 4] = half(surface[i]);
    data[i * 4 + 1] = half(((surface[i + 1] - surface[i - 1]) * dots) / 2);
    data[i * 4 + 2] = half(((surface[i - width] - surface[i + width]) * dots) / 2);
    data[i * 4 + 3] = half(within[i]);
  }
  const map = new THREE.DataTexture(data, width, height, THREE.RGBAFormat, THREE.HalfFloatType);
  map.minFilter = map.magFilter = THREE.LinearFilter;
  map.needsUpdate = true;
  return (at: N): N => tsl.texture(map, tsl.vec2(at.x.sub(left).div(BOX.width), tsl.float(top).sub(at.y).div(BOX.height)), 0);
}
