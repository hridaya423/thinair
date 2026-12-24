import * as THREE from 'three/webgpu';
import { clamp, mulberry, smoothstep } from '../core/math';

export const WEAVE = 0;
export const KNIT = 2;
export const CRYSTALS = 3;

let grainCache: THREE.DataArrayTexture | null = null;

export function grains() {
  if (grainCache) return grainCache;
  const n = 256;
  const hash = (x: number, y: number) => {
    const v = Math.sin(x * 127.1 + y * 311.7) * 43758.5453;
    return v - Math.floor(v);
  };
  const cell = 24;
  const cells = Math.round(n / cell);
  const size = n / cells;
  const pebble = (x: number, y: number) => {
    let first = 9;
    let second = 9;
    const cx = Math.floor(x / size);
    const cy = Math.floor(y / size);
    for (let j = -1; j <= 1; j++) {
      for (let i = -1; i <= 1; i++) {
        const wx = (cx + i + cells) % cells;
        const wy = (cy + j + cells) % cells;
        const d = Math.hypot(x / size - (cx + i + 0.1 + 0.8 * hash(wx, wy)), y / size - (cy + j + 0.1 + 0.8 * hash(wy + 17, wx)));
        if (d < first) [first, second] = [d, first];
        else if (d < second) second = d;
      }
    }
    return smoothstep(0, 0.35, second - first) * 0.8 + hash(x, y) * 0.2;
  };
  const thread = (v: number, period: number) => Math.abs(Math.sin((v * Math.PI) / period));
  const random = mulberry(77);
  const heap = new Float32Array(n * n);
  for (let k = 0; k < 2600; k++) {
    const r = 1.6 + 12 * random() ** 6;
    const x = random() * n, y = random() * n, wide = 0.7 + random() * 0.6, turn = random() * Math.PI;
    const c = Math.cos(turn), s = Math.sin(turn);
    const span = Math.ceil(r * 1.4);
    for (let j = -span; j <= span; j++) {
      for (let i = -span; i <= span; i++) {
        const u = (i * c + j * s) / (r * wide), v = ((j * c - i * s) * wide) / r;
        const rest = 1 - u * u - v * v;
        if (rest <= 0) continue;
        const at = ((Math.floor(y) + j + n) % n) * n + ((Math.floor(x) + i + n) % n);
        heap[at] = Math.max(heap[at], (Math.sqrt(rest) * r) / 14 + 0.1 * random());
      }
    }
  }
  const heights = [
    (x: number, y: number) => {
      const over = (Math.floor(x / 16) + Math.floor(y / 16)) % 2;
      const rip = x % 64 < 7 || y % 64 < 7 ? 1 : 0;
      return 0.3 + Math.max(rip * 0.5, (over ? thread(x, 16) * 0.3 + thread(y, 16) * 0.12 : thread(y, 16) * 0.3 + thread(x, 16) * 0.12)) + hash(x, y) * 0.1;
    },
    pebble,
    (x: number, y: number) => thread(x + y, 16) * 0.55 + thread(x - y, 32) * 0.15 + hash(x >> 1, y >> 1) * 0.3,
    (x: number, y: number) => heap[y * n + x],
  ];
  const data = new Uint8Array(n * n * 4 * heights.length);
  heights.forEach((height, kind) => {
    const h = new Float32Array(n * n);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) h[y * n + x] = height(x, y);
    const depth = [0.7, 1.0, 0.8, 2.6][kind];
    const v = new THREE.Vector3();
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        const dx = h[y * n + ((x + 1) % n)] - h[y * n + ((x + n - 1) % n)];
        const dy = h[((y + 1) % n) * n + x] - h[((y + n - 1) % n) * n + x];
        v.set(-dx * depth, -dy * depth, 1).normalize();
        data.set([v.x * 127.5 + 127.5, v.y * 127.5 + 127.5, v.z * 127.5 + 127.5, clamp(h[y * n + x], 0, 1) * 255], (kind * n * n + y * n + x) * 4);
      }
    }
  });
  const t = new THREE.DataArrayTexture(data, n, n, heights.length);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.magFilter = THREE.LinearFilter;
  t.minFilter = THREE.LinearMipmapLinearFilter;
  t.generateMipmaps = true;
  t.anisotropy = 8;
  t.needsUpdate = true;
  grainCache = t;
  return grainCache;
}
