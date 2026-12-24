import { DataUtils } from 'three';
import { clamp, lerp, smoothstep } from '../core/math';
import { GRID, HALF } from './heightfield';

export const PISTE_BOX = [-1300, -1060, 2600, 1300] as const;
const UNITS = 64; // byte value of one metre in the ground texture
export const LOAD_METRES = 255 / UNITS;

type GroundMap = { data: Uint8Array; width: number };
type PisteMap = { data: Uint16Array; width: number; height: number };

// Store the 6-bit deposit field in the spare blue channel of the sky
// layer. A missing bake leaves a uniform metre of snow (neutral relief).
export function packSnow(pixels: Uint8Array, width: number, deposits: Uint8Array | null) {
  const count = width * width;
  const load = deposits?.length === count ? deposits : null;
  for (let k = 0; k < count; k++) pixels[(count + k) * 4 + 2] = load ? load[k] * (UNITS / 16) : UNITS;
}

export function hardness(snow: number) {
  return snow < 0 ? 0.78 - snow * 0.22 : 0.78 - 0.68 * smoothstep(0, 0.56, snow);
}

// Read the same maps on the CPU that the terrain material uses. The
// renderer retains these arrays for ground cover and ski contact.
export class Snowpack {
  constructor(private readonly ground: GroundMap, private readonly piste: PisteMap) {}

  // Bilinear at the ski, matching the centres of the GPU texels. A
  // nearest sample makes the edge chatter at every two-metre boundary.
  depth(x: number, z: number) {
    const { data, width } = this.ground;
    const u = Math.min(width - 1, Math.max(0, (x + HALF) * width / GRID - 0.5));
    const v = Math.min(width - 1, Math.max(0, (z + HALF) * width / GRID - 0.5));
    const i = Math.min(width - 2, Math.floor(u));
    const j = Math.min(width - 2, Math.floor(v));
    const a = (width * width + j * width + i) * 4 + 2;
    const b = a + width * 4;
    const near = lerp(data[a], data[a + 4], u - i);
    const far = lerp(data[b], data[b + 4], u - i);
    return lerp(near, far, v - j) / UNITS;
  }

  // Mean depth across the crown of a spruce, once when it is planted.
  // The CPU and GPU read the same 2 m raster, in the same orientation.
  crown(x: number, z: number) {
    const { data, width } = this.ground;
    const i = Math.min(width - 4, Math.max(0, Math.floor((x + HALF) * width / GRID) - 2));
    const j = Math.min(width - 4, Math.max(0, Math.floor((z + HALF) * width / GRID) - 2));
    const first = (width * width + j * width + i) * 4 + 2;
    let sum = 0;
    for (let row = 0; row < 4; row++) {
      const k = first + row * width * 4;
      sum += data[k] + data[k + 4] + data[k + 8] + data[k + 12];
    }
    return sum / (16 * UNITS);
  }

  // From -1 on ice or bare rock through zero on hard-packed snow
  // to +1 in deep powder. This is visual and tactile feedback only.
  surface(x: number, z: number) {
    const { data, width } = this.ground;
    const i = clamp(Math.floor((x + HALF) * width / GRID), 0, width - 1);
    const j = clamp(Math.floor((z + HALF) * width / GRID), 0, width - 1);
    const k = (j * width + i) * 4 + 1;
    const ice = smoothstep(60, 185, data[k + width * width * 4]);
    if (ice > 0) return -ice;
    const road = this.piste;
    const col = Math.floor((x - PISTE_BOX[0]) * road.width / PISTE_BOX[2]);
    const row = Math.floor((z - PISTE_BOX[1]) * road.height / PISTE_BOX[3]);
    let outside = 1;
    if (col >= 0 && row >= 0 && col < road.width && row < road.height) {
      const line = (row * road.width + col) * 4;
      if (road.data[line + 3]) {
        const across = Math.abs(DataUtils.fromHalfFloat(road.data[line]));
        outside = smoothstep(-1, 1, across - DataUtils.fromHalfFloat(road.data[line + 1]));
      }
    }
    // Loose crystals on top of the packed base, deeper snow beyond the
    // groomer's last pass. Bare rock and ice keep their negative values.
    const depth = this.depth(x, z);
    const powder = smoothstep(0.08, 2.2, depth);
    const packed = 0.035 + 0.31 * powder;
    const cover = smoothstep(85, 188, data[k + 2]);
    const wild = (1 - smoothstep(30, 230, data[k])) * cover * (0.5 + 0.5 * powder) - (1 - cover);
    return lerp(packed, wild, outside);
  }
}
