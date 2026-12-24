import type { Assets } from '../world';
import { Spruces } from './spruce';

const contactFile = 'data/contacts.bin';

export const enum Matter {
  Hard = 1, Roof, Bank, Trunk, Leaves, Net, Flag, Stake, Bale, Cable, Bell, Rail, Bore, Rock, Pad, Cabin,
}
const soft = (1 << Matter.Leaves) | (1 << Matter.Net) | (1 << Matter.Flag) | (1 << Matter.Stake) | (1 << Matter.Bale);
export const solid = 0x1fffe & ~soft;
export const barrier = (solid | 1 << Matter.Net | 1 << Matter.Bale) & ~(1 << Matter.Bank | 1 << Matter.Bore);
const blockKey = (i: number, j: number, k: number) => ((i + 1024) * 2048 + k + 1024) * 2048 + j;
const record = 72;

export class Contact {
  x = 0;
  y = 0;
  z = 0;
  distance = 0;
  kind = 0;
}

class Surfaces {
  private readonly offsets = new Map<number, number>();

  readonly data: Uint8Array;
  readonly trees: Spruces;

  constructor(bytes: Uint8Array) {
    const [length, count, variants] = new Uint32Array(bytes.buffer, bytes.byteOffset, 3);
    this.data = bytes.subarray(12, 12+length);
    this.trees = new Spruces(bytes, bytes.byteOffset+12+length, count, variants);
    for (let i = length - record; i >= 0; i -= record) this.offsets.set(this.key(i), i);
  }

  key(i: number) {
    const d = this.data;
    return (d[i] | d[i+1] << 8 | d[i+2] << 16) + d[i+3] * 16777216 + d[i+4] * 4294967296;
  }

  capsule(ax: number, ay: number, az: number, bx: number, by: number, bz: number, radius: number, out: Contact, mask = 0x1fffe, above = -Infinity) {
    const dx = bx - ax, dy = by - ay, dz = bz - az;
    const inv = 1 / (dx*dx + dy*dy + dz*dz || 1);
    const x0 = Math.ceil((Math.min(ax,bx) - radius)*4), x1 = Math.floor((Math.max(ax,bx) + radius)*4);
    const y0 = Math.ceil(Math.max(Math.min(ay,by) - radius, above)*4), y1 = Math.floor((Math.max(ay,by) + radius)*4);
    const z0 = Math.ceil((Math.min(az,bz) - radius)*4), z1 = Math.floor((Math.max(az,bz) + radius)*4);
    let best = radius * radius;
    out.kind = 0;
    const d = this.data;
    for (let i=x0>>3;i<=x1>>3;i++) for (let k=z0>>3;k<=z1>>3;k++) for (let j=y0>>3;j<=y1>>3;j++) {
      const key = blockKey(i,j,k);
      const first = this.offsets.get(key);
      if (first === undefined) continue;
      for (let r=first;r<d.length && (r===first || this.key(r)===key);r+=record) {
        const kind = d[r+6];
        if (!(mask & (1<<kind))) continue;
        const lo = Math.max(0,y0-j*8), hi = Math.min(7,y1-j*8);
        const bits = (255 << lo) & (255 >> (7-hi));
        for (let x=Math.max(x0,i*8);x<=Math.min(x1,i*8+7);x++) {
          for (let z=Math.max(z0,k*8);z<=Math.min(z1,k*8+7);z++) {
            let column = d[r+8+(x&7)*8+(z&7)] & bits;
            while (column) {
              const y = j*8 + 31 - Math.clz32(column & -column);
              column &= column-1;
              const a = x*0.25-ax, b = y*0.25-ay, c = z*0.25-az;
              const t = Math.min(1,Math.max(0,(a*dx+b*dy+c*dz)*inv));
              const distance = (a-t*dx)**2 + (b-t*dy)**2 + (c-t*dz)**2;
              if (distance >= best) continue;
              best = distance;
              out.kind = kind;
              out.x = x*0.25;
              out.y = y*0.25;
              out.z = z*0.25;
            }
          }
        }
      }
    }
    out.distance = Math.sqrt(best);
    if (mask & ((1<<Matter.Trunk) | (1<<Matter.Leaves))) this.trees.capsule(ax,ay,az,dx,dy,dz,inv,radius,mask,above,out);
    return out.kind;
  }
}

export let contacts: Surfaces | undefined;

export async function loadContacts(assets: Assets) {
  const stream = new Blob([await assets.buffer(contactFile)]).stream().pipeThrough(new DecompressionStream('gzip'));
  contacts = new Surfaces(new Uint8Array(await new Response(stream).arrayBuffer()));
}

if ('Bun' in globalThis) {
  const { require } = import.meta as ImportMeta & { require: (name: string) => { readFileSync(path: string): Uint8Array; gunzipSync(bytes: Uint8Array): Uint8Array } };
  contacts = new Surfaces(require('node:zlib').gunzipSync(require('node:fs').readFileSync('public/' + contactFile)));
}
