import * as THREE from 'three/webgpu';
import { mulberry } from '../core/math';

export const DROPS = { w: 1536, h: 672, reach: 3, stays: 0.72 };
const PER = DROPS.w / 203.6;
const RUNS = [[-29, 15, 6.5, 1.25], [-16.5, 11, 15, 1.5], [-4.6, 9.5, 4, 0.9], [2.5, 6.5, 9, 1.2], [21, 11, 11.5, 1.4], [35, 14.5, 5, 1], [62, 20, 17, 1.3], [-66, 8, 12, 1.15]];

const byte = (v: number) => Math.max(0, Math.min(255, v));
const rim = (u: number) => 0.97 - 0.36 * Math.exp(-(((u - 0.5) / 0.1) ** 2)) - 0.6 * Math.abs(2 * u - 1) ** 7;
const letters = (u: number, v: number) => Math.exp(-(((v - 0.41 + 0.55 * Math.abs(u - 0.5)) / 0.035) ** 2)) * (Math.abs(u - 0.5) < 0.2 ? 1 : 0);

export function condensate() {
  const { w, h, reach, stays } = DROPS;
  const random = mulberry(7913);
  const seat = new Uint8Array(w * h * 4);
  const form = new Uint8Array(w * h * 4).fill(255);
  const edge = new Float32Array(w * h).fill(reach);
  const swept: number[][] = [];
  const put = (x: number, y: number, blobs: number[][], seed: number) => {
    const size = Math.max(...blobs.map((b) => b[2]));
    const [left, right] = [Math.min(...blobs.map((b) => b[0] - b[2])), Math.max(...blobs.map((b) => b[0] + b[2]))];
    const [top, bottom] = [Math.min(...blobs.map((b) => b[1] - b[2])), Math.max(...blobs.map((b) => b[1] + b[2]))];
    const span = size < 1.1 ? 2 : reach + 1;
    const soft = size * 0.22 + 0.2;
    for (let j = Math.max(0, Math.floor(y + top - span)); j < Math.min(h, y + bottom + span); j++) {
      for (let i = Math.max(0, Math.floor(x + left - span)); i < Math.min(w, x + right + span); i++) {
        const px = i + 0.5 - x;
        const py = j + 0.5 - y;
        let sum = 0;
        let cx = 0;
        let cy = 0;
        for (const [bx, by, r] of blobs) {
          const near = Math.exp((r - Math.sqrt((px - bx) ** 2 + (py - by) ** 2)) / soft);
          sum += near;
          cx += (near * (px - bx)) / r;
          cy += (near * (py - by)) / r;
        }
        const d = -Math.log(sum) * soft;
        const p = j * w + i;
        if (d >= edge[p]) continue;
        edge[p] = d;
        const far = Math.hypot(cx, cy) || 1;
        const long = Math.max(0, Math.min(1.2, 1 + d / size)) / far;
        seat[p * 4] = byte(128 + px * 1.6);
        seat[p * 4 + 1] = byte(128 + py * 1.6);
        seat[p * 4 + 2] = byte(size * 16);
        seat[p * 4 + 3] = seed * 255;
        form[p * 4] = byte(128 + cx * long * 100);
        form[p * 4 + 1] = byte(128 + cy * long * 100);
        form[p * 4 + 2] = byte(128 + d * 20);
      }
    }
  };
  for (const [mx, my, fall, wide] of RUNS) {
    const u = Math.asin(mx / 115) / 1.7708 + 0.5;
    const x = u * w;
    const from = ((44 - my) / 89) * h;
    const long = fall * PER;
    const r = wide * PER;
    const lean = random() * 9;
    const track = (t: number) => Math.sin(t * 5 + lean) * r * 0.28 + Math.sin(t * 13 + lean) * r * 0.1;
    swept.push([x, from, long, r]);
    const end = track(1);
    const tail = 0.16 + random() * 0.14;
    const blobs = [[end - r * 0.2, 0, r * 0.92], [end + r * 0.22, r * 0.12, r * 0.86], [end, -r * 0.8, r * 0.64], [end + r * 0.05, -r * 1.45, r * 0.42]];
    for (let k = 0; k < 9; k++) blobs.push([track(1 - (k * long * tail) / 9 / long), -r * 1.8 - (k * long * tail) / 9, r * (0.28 - k * 0.022)]);
    put(x, from + long, blobs, stays + random() * (1 - stays));
    for (let t = 0.04; t < 1 - tail - (r * 2) / long; t += 0.03 + random() * 0.14) {
      const s = r * (0.07 + random() ** 2 * 0.24);
      put(x + track(t), from + t * long, [[0, 0, s], [s * 0.1, s * (0.6 + random()), s * 0.8]], stays + random() * (1 - stays));
    }
  }
  const lane = (x: number, y: number) => swept.some(([sx, sy, long, r]) => Math.abs(x - sx) < r * 1.15 && y > sy - r && y < sy + long + r * 1.4);
  for (let i = 0; i < 26000; i++) {
    const u = random();
    const v = random();
    const under = letters(u, v);
    const low = Math.exp(-Math.max(0, rim(u) - v) / 0.055);
    const bridge = Math.exp(-(((u - 0.5) / 0.11) ** 2) - (((v - 0.55) / 0.07) ** 2));
    const patch = 0.5 + 0.5 * Math.sin(u * 23 + Math.sin(v * 17) * 2) * Math.sin(v * 19 + u * 9 + 1);
    const wet = Math.max(under * 0.9, low * 0.8, bridge * 0.9) * (0.4 + patch);
    const held = random() < wet;
    if (!held && random() > 0.3) continue;
    const x = u * w;
    const y = v * h;
    if (lane(x, y)) continue;
    const rank = random();
    const r = PER * (i < 130 ? 0.45 + rank * 0.5 : i < 2600 ? 0.17 + rank ** 2 * 0.34 : 0.07 + rank ** 3 * 0.17);
    if (edge[Math.floor(y) * w + Math.floor(x)] < r + 0.6) continue;
    const blobs = [[0, 0, r]];
    if (r > 1.1) {
      const slack = r / PER;
      blobs.push([r * (random() - 0.5) * 0.7, r * (0.2 + random() * 0.5) * Math.min(1.3, slack + 0.5), r * (0.75 + random() * 0.25)]);
      if (random() < 0.4) {
        const turn = random() * 6.283;
        const small = r * (0.45 + random() * 0.45);
        blobs.push([Math.cos(turn) * (r + small * 0.55), Math.sin(turn) * (r + small * 0.55), small]);
      }
      if (random() < 0.25) blobs.push([r * 0.1, -r * 1.2, r * 0.4]);
    }
    put(x, y, blobs, held ? stays + random() * (1 - stays) : random() * stays * 0.97);
  }
  const map = (data: Uint8Array, filter: THREE.MagnificationTextureFilter) => {
    const t = new THREE.DataTexture(data, w, h);
    t.minFilter = t.magFilter = filter;
    t.needsUpdate = true;
    return t;
  };
  return { seat: map(seat, THREE.NearestFilter), form: map(form, THREE.LinearFilter) };
}
