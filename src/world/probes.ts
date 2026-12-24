import * as THREE from 'three/webgpu';
import { tsl, type N } from '../core/tsl';
import { inflate } from './heightfield';

const { dot, Fn, length, max, mix, pow, smoothstep, sqrt, texture3D, vec2, vec3 } = tsl;

export const PROBES = { x0: -1300, z0: -1060, cell: 6.5, cols: 400, rows: 200, layers: 5, low: 0.6, tall: 36 } as const;
export const RECORD = 3 + PROBES.layers * 6;

const { x0, z0, cell, cols, rows, layers, low, tall } = PROBES;
const LEAN = 1.1;
const STORES = layers * 3 + 1;
const STEP = 64;

export const luminance = (c: THREE.Color) => c.r * 0.2126 + c.g * 0.7152 + c.b * 0.0722;
export const rise = (layer: number) => low + tall * (layer / (layers - 1)) ** 2;

const towards = (light: N, dir: N): N => {
  const [mean, lean] = [light.x, length(light.yzw).toConst()];
  const share = lean.div(mean.mul(2).max(1e-5)).min(1).toConst();
  const facing = dot(light.yzw, dir).div(lean.max(1e-5)).mul(0.5).add(0.5).max(0);
  const spread = share.oneMinus().div(share.add(1)).toConst();
  return mean.mul(spread.add(spread.oneMinus().mul(share.mul(2).add(2)).mul(pow(facing, share.mul(2).add(1)))));
};

const level = (light: N, dir: N): N => max(light.x.add(dot(light.yzw, dir)), light.x.mul(0.1));

export class Probes {
  private readonly data = new Uint16Array(cols * STORES * rows * 4);
  private readonly volume = new THREE.Data3DTexture(this.data, cols, STORES, rows);

  constructor(bytes: Uint8Array) {
    const { volume } = this;
    volume.format = THREE.RGBAFormat;
    volume.type = THREE.HalfFloatType;
    volume.minFilter = volume.magFilter = THREE.LinearFilter;
    this.fill(bytes);
  }

  static async load(base: string) {
    return new Probes(await inflate(`${base}data/light.bin`));
  }

  fill(bytes: Uint8Array) {
    const half = THREE.DataUtils.toHalfFloat;
    const words = new Uint32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    const floats = new Float32Array(words.buffer, words.byteOffset, words.length);
    const halves = new Uint16Array(words.buffer, words.byteOffset, words.length * 2);
    for (let r = 0; r < words.length; r += RECORD) {
      const x = words[r] % cols;
      const z = (words[r] - x) / cols;
      const store = (y: number) => ((z * STORES + y) * cols + x) * 4;
      const [height, weight] = [floats[r + 1], floats[r + 2]];
      const step = Math.floor(height / STEP) * STEP;
      this.data.set([half(step), half(height - step), half(weight)], store(layers * 3));
      for (let y = 0; y < layers; y++) for (let k = 0; k < 3; k++) {
        const from = (r + 3) * 2 + y * 12 + k * 4;
        this.data.set(halves.subarray(from, from + 4), store(k * layers + y));
      }
    }
    this.volume.needsUpdate = true;
  }

  private at(xz: N, store: N): N {
    const uv = xz.sub(vec2(x0, z0)).div(vec2(cols * cell, rows * cell));
    return texture3D(this.volume, vec3(uv.x, store.add(0.5).div(STORES), uv.y), 0);
  }

  private ground(xz: N): N {
    const found = this.at(xz, tsl.float(layers * 3));
    return vec2(found.r.add(found.g), found.b);
  }

  above(x: number, z: number, open: THREE.Color, out: THREE.Color) {
    const u = Math.min(cols - 1.001, Math.max(0, (x - x0) / cell - 0.5));
    const v = Math.min(rows - 1.001, Math.max(0, (z - z0) / cell - 0.5));
    const i = Math.floor(u);
    const j = Math.floor(v);
    const level = luminance(open);
    out.setRGB(0, 0, 0);
    for (let k = 0; k < 4; k++) {
      const [di, dj] = [k & 1, k >> 1];
      const weight = Math.abs(1 - di - (u - i)) * Math.abs(1 - dj - (v - j));
      const at = ((j + dj) * STORES * cols + i + di) * 4;
      const read = (y: number, c: number) => THREE.DataUtils.fromHalfFloat(this.data[at + y * cols * 4 + c]);
      const share = read(layers * 3, 2) * weight;
      const lit = (c: number) => (read(c * layers, 0) + read(c * layers, 2)) * level * share;
      out.r += open.r * (weight - share) + lit(0);
      out.g += open.g * (weight - share) + lit(1);
      out.b += open.b * (weight - share) + lit(2);
    }
    return out;
  }

  known(xz: N): N {
    return this.ground(xz).y;
  }

  readonly reach = Fn(([dir, place, otherwise, open]: N[]) => {
    const from = place.add(dir.mul(LEAN));
    const ground = this.ground(from.xz).toVar();
    const height = sqrt(max(from.y.sub(ground.x).sub(low), 0).div(tall)).min(1).mul(layers - 1);
    const upward = smoothstep(0.2, 0.7, dir.y).toConst();
    const [r, g, b] = [0, 1, 2].map((k) => {
      const light = (this.at(from.xz, height.add(k * layers)) as N).toConst();
      return mix(towards(light, dir), level(light, dir), upward);
    });
    return mix(otherwise, max(vec3(r, g, b), 0).mul(open), ground.y);
  });
}
