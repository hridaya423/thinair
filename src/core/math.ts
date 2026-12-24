export const TAU = Math.PI * 2;
export const DEG = Math.PI / 180;

export const clamp = (x: number, a: number, b: number) => (x < a ? a : x > b ? b : x);
export const saturate = (x: number) => clamp(x, 0, 1);
export const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
export const damp = (a: number, b: number, rate: number, dt: number) => lerp(a, b, 1 - Math.exp(-rate * dt));
export const smoothstep = (a: number, b: number, x: number) => {
  const t = saturate((x - a) / (b - a));
  return t * t * (3 - 2 * t);
};
export const wrapAngle = (a: number) => a - TAU * Math.floor((a + Math.PI) / TAU);

export function mulberry(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const KEPT = 1 << 14;
const firsts = new Float64Array(KEPT).fill(NaN);
const seconds = new Float64Array(KEPT);
const hashes = new Float64Array(KEPT);

function hashed(a: number, b: number) {
  const k = (Math.imul(a, 7919) + Math.imul(b, 104729)) & (KEPT - 1);
  if (firsts[k] !== a || seconds[k] !== b) {
    const h = Math.sin(a * 127.1 + b * 311.7) * 43758.5453;
    firsts[k] = a;
    seconds[k] = b;
    hashes[k] = h - Math.floor(h);
  }
  return hashes[k];
}

export function noise1(t: number, seed: number) {
  const i = Math.floor(t);
  const f = t - i;
  const h = (n: number) => hashed(n, seed) * 2 - 1;
  return lerp(h(i), h(i + 1), f * f * (3 - 2 * f));
}

export class Spring {
  value = 0;
  velocity = 0;
  constructor(public stiffness: number, public damping: number) {}
  step(target: number, dt: number) {
    this.velocity += ((target - this.value) * this.stiffness - this.velocity * this.damping) * dt;
    this.value += this.velocity * dt;
    return this.value;
  }
  reset(v = 0) {
    this.value = v;
    this.velocity = 0;
  }
}

export function drift(x: number, z: number, cell: number) {
  const u = x / cell;
  const v = z / cell;
  const i = Math.floor(u);
  const j = Math.floor(v);
  const fade = (t: number) => t * t * (3 - 2 * t);
  const mixed = (b: number) => hashed(i, b) + (hashed(i + 1, b) - hashed(i, b)) * fade(u - i);
  return mixed(j) + (mixed(j + 1) - mixed(j)) * fade(v - j);
}
