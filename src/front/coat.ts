const HIGH = (nm: number) => 2.2 + 32000 / (nm * nm);
const LOW = (nm: number) => 1.45 + 3500 / (nm * nm);
const LENS = 1.585;
const BLUE = 380;
const RED = 720;
const STEP = 8;

const bell = (x: number, mid: number, left: number, right: number) => Math.exp(-0.5 * ((x - mid) * (x < mid ? left : right)) ** 2);
const eye = (nm: number) => [
  1.056 * bell(nm, 599.8, 0.0264, 0.0323) + 0.362 * bell(nm, 442, 0.0624, 0.0374) - 0.065 * bell(nm, 501.1, 0.049, 0.0382),
  0.821 * bell(nm, 568.8, 0.0213, 0.0247) + 0.286 * bell(nm, 530.9, 0.0613, 0.0322),
  1.217 * bell(nm, 437, 0.0845, 0.0278) + 0.681 * bell(nm, 459, 0.0385, 0.0725),
];

type Stack = readonly (readonly [kind: 'high' | 'low', nm: number])[];

function reflectance(stack: Stack, nm: number, cosine: number, thickness: number) {
  const sine2 = 1 - cosine * cosine;
  let sum = 0;
  for (const across of [true, false]) {
    const tilt = (n: number) => {
      const c = Math.sqrt(1 - sine2 / (n * n));
      return [c, across ? n * c : n / c];
    };
    let [a, b, c, d] = [1, 0, 0, 1];
    for (const [kind, nominal] of stack) {
      const n = kind === 'high' ? HIGH(nm) : LOW(nm);
      const [cos, y] = tilt(n);
      const phase = (2 * Math.PI * n * nominal * thickness * cos) / nm;
      const [co, si] = [Math.cos(phase), Math.sin(phase)];
      [a, b, c, d] = [a * co - b * y * si, (a * si) / y + b * co, c * co + d * y * si, d * co - (c * si) / y];
    }
    const [, base] = tilt(LENS);
    const air = across ? cosine : 1 / cosine;
    const real = a * air - d * base;
    const imaginary = b * base * air - c;
    const realSum = a * air + d * base;
    const imaginarySum = b * base * air + c;
    sum += (real * real + imaginary * imaginary) / (realSum * realSum + imaginarySum * imaginarySum) / 2;
  }
  return sum;
}

export function tint(stack: Stack, cosine: number, thickness: number) {
  const seen = [0, 0, 0];
  const white = [0, 0, 0];
  for (let nm = BLUE; nm <= RED; nm += STEP) {
    const r = reflectance(stack, nm, cosine, thickness);
    eye(nm).forEach((v, k) => {
      seen[k] += v * r;
      white[k] += v;
    });
  }
  const [x, y, z] = seen.map((v, k) => (v / white[k]) * [0.9505, 1, 1.089][k]);
  return [3.2406 * x - 1.5372 * y - 0.4986 * z, -0.9689 * x + 1.8758 * y + 0.0415 * z, 0.0557 * x - 0.204 * y + 1.057 * z].map((v) => Math.max(0, v));
}

const QUARTER = 600 / 4;
const SAPPHIRE: Stack = [['high', QUARTER / 2.32], ['low', (QUARTER * 2) / 1.462], ['high', QUARTER / 2.32]];
export const COAT = { angles: 48, depths: 32, thin: 0.78, thick: 1.12 };

export function coating() {
  const { angles, depths, thin, thick } = COAT;
  const data = new Float32Array(angles * depths * 4);
  for (let j = 0, k = 0; j < depths; j++) {
    for (let i = 0; i < angles; i++, k += 4) {
      data.set(tint(SAPPHIRE, Math.max(0.02, i / (angles - 1)), thin + ((thick - thin) * j) / (depths - 1)), k);
      data[k + 3] = 1;
    }
  }
  return data;
}
