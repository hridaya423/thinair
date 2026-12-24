import * as THREE from 'three/webgpu';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { clamp as limit, damp, noise1, saturate, smoothstep } from '../core/math';
import { SNOW, tsl, type N } from '../core/tsl';
import { Rigid } from '../engine/motion';
import type { Environment } from '../world/env';
import type { Terrain } from '../world/terrain';
import { CRYSTALS, grains } from './grain';
import type { Kit } from './kit';
import type { Wing } from './wing';

const {
  abs, attribute, clamp, dot, float, floor, fract, fwidth, length, max, mix, modelWorldMatrix, modelWorldMatrixInverse, mrt,
  mx_fractal_noise_float, mx_noise_float, normalMap, normalWorld, positionGeometry, positionLocal, positionWorld, sin, smoothstep: fade, step, texture,
  uniform, uv, varying, vec2, vec3, vec4, vertexColor,
} = tsl;

const LONG = 1.75;
const AHEAD = 0.1;
const BOOT_AT = LONG / 2 - AHEAD;
const RIDE = 0.008;
const SHEET = 0.14;

export type Surface = { colour: number[]; rough: number; metal: number };

export function surface(g: THREE.BufferGeometry, of: (i: number) => Surface) {
  const n = g.attributes.position.count;
  const colour = new Float32Array(n * 3);
  const gloss = new Float32Array(n * 2);
  for (let i = 0; i < n; i++) {
    const s = of(i);
    colour.set(s.colour, i * 3);
    gloss.set([s.rough, s.metal], i * 2);
  }
  g.setAttribute('color', new THREE.BufferAttribute(colour, 3));
  g.setAttribute('gloss', new THREE.BufferAttribute(gloss, 2));
  return g;
}

const curve = (stops: number[][], v: number) => {
  let i = 1;
  while (i < stops.length - 1 && v > stops[i][0]) i++;
  const [a, x] = stops[i - 1];
  const [b, y] = stops[i];
  return x + (y - x) * smoothstep(a, b, v);
};

const halfWidth = (y: number) => {
  const w = curve([[0, 0.054], [0.06, 0.061], [0.14, 0.062], [0.82, 0.0505], [1.5, 0.066], [1.66, 0.0635], [LONG, 0.06]], y);
  const nose = saturate((y - (LONG - 0.085)) / 0.085);
  const tail = saturate((0.06 - y) / 0.06);
  return Math.max(w * Math.sqrt(1 - nose ** 2.2) * (1 - 0.3 * tail ** 3), 0.003);
};
const rise = (y: number) => 0.14 * saturate((y - 1.3) / (LONG - 1.3)) ** 2.1 + 0.03 * saturate((0.16 - y) / 0.16) ** 2 + 0.004 * Math.sin(Math.PI * saturate((y - 0.16) / 1.17));
const depth = (y: number) => curve([[0, 0.007], [0.1, 0.011], [0.6, 0.019], [1.05, 0.0185], [1.5, 0.01], [LONG, 0.007]], y);

const stations = () => {
  const out: number[] = [];
  for (let y = 0; y < LONG - 0.0001; y += y > 1.6 || y < 0.1 ? 0.011 : 0.028) out.push(y);
  for (const back of [0.01, 0.004, 0.001, 0]) out.push(LONG - back);
  return out.sort((a, b) => a - b);
};

type Point = [number, number];

function strip(rows: number[], across: (w: number, t: number) => Point[], part: number) {
  const n = across(1, 1).length;
  const position: number[] = [];
  const coords: number[] = [];
  const kind: number[] = [];
  const inset: number[] = [];
  const index: number[] = [];
  for (const y of rows) {
    const w = halfWidth(y);
    for (const [x, h] of across(w, depth(y))) {
      position.push(x, rise(y) + h, -y);
      coords.push(x, y);
      kind.push(part);
      inset.push(w - Math.abs(x));
    }
  }
  for (let i = 0; i < rows.length - 1; i++) {
    for (let k = 0; k < n - 1; k++) {
      const a = i * n + k;
      index.push(a, a + 1, a + n, a + 1, a + n + 1, a + n);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(position, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(coords, 2));
  g.setAttribute('part', new THREE.Float32BufferAttribute(kind, 1));
  g.setAttribute('inset', new THREE.Float32BufferAttribute(inset, 1));
  g.setIndex(index);
  g.computeVertexNormals();
  return g;
}

function plank() {
  const rows = stations();
  const bevel = (w: number) => Math.min(0.0055, w * 0.35);
  const lip = (w: number) => Math.min(0.0028, w * 0.2);
  const top = (w: number, t: number): Point[] => [-1, -0.62, -0.25, 0.25, 0.62, 1].map((k) => [k * (w - bevel(w) - lip(w)), t + 0.0012 * (1 - k * k)]);
  const parts = [strip(rows, top, 0)];
  for (const s of [-1, 1]) {
    const mirrored = (pts: Point[]) => (s > 0 ? pts : pts.reverse());
    parts.push(
      strip(rows, (w, t) => mirrored([[s * (w - bevel(w) - lip(w)), t], [s * (w - bevel(w) * 0.35 - lip(w)), t * 0.9], [s * (w - lip(w)), t * 0.66]]), 0),
      strip(rows, (w, t) => mirrored([[s * (w - lip(w)), t * 0.66], [s * (w - lip(w) * 0.6), 0.0032]]), 1),
      strip(rows, (w) => mirrored([[s * (w - lip(w) * 0.6), 0.0032], [s * w, 0.0028]]), 2),
      strip(rows, (w) => mirrored([[s * w, 0.0028], [s * w, 0.0004], [s * (w - 0.0004), 0]]), 2),
      strip(rows, (w) => mirrored([[s * (w - 0.0004), 0], [s * Math.max(w - 0.0024, w * 0.4), 0]]), 2),
    );
  }
  parts.push(strip(rows, (w) => [[Math.max(w - 0.0024, w * 0.4), 0], [-Math.max(w - 0.0024, w * 0.4), 0]], 3));
  return mergeGeometries(parts)!;
}

const PACKED = 0.33;
const PLASTIC: Surface = { colour: [0.035, 0.036, 0.04], rough: 0.42, metal: 0 };
const SATIN: Surface = { colour: [0.09, 0.093, 0.1], rough: 0.3, metal: 0 };
const ACCENT: Surface = { colour: [0.42, 0.2, 0.025], rough: 0.36, metal: 0 };
const ALLOY: Surface = { colour: [0.56, 0.57, 0.58], rough: 0.34, metal: 1 };
const DARK_STEEL: Surface = { colour: [0.19, 0.19, 0.2], rough: 0.4, metal: 1 };

function binding() {
  const out: THREE.BufferGeometry[] = [];
  const put = (g: THREE.BufferGeometry, of: Surface, x: number, y: number, z: number, pitch = 0, yaw = 0) => {
    const flat = g.index ? g.toNonIndexed() : g;
    flat.rotateX(pitch).rotateY(yaw).translate(x, y, -(BOOT_AT + z));
    out.push(surface(flat, () => of));
  };
  const box = (w: number, h: number, long: number, r = 0.004) => new RoundedBoxGeometry(w, h, long, 2, Math.min(r, w * 0.45, h * 0.45, long * 0.45));
  const screw = () => new THREE.CylinderGeometry(0.0046, 0.0052, 0.0022, 14);
  const tube = (pts: number[][], r: number) => new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts.map(([x, y, z]) => new THREE.Vector3(x, y, -z))), 24, r, 8);

  put(box(0.074, 0.011, 0.115, 0.004), PLASTIC, 0, 0.0245, 0.215);
  put(box(0.064, 0.012, 0.08, 0.005), SATIN, 0, 0.034, 0.225);
  put(box(0.072, 0.011, 0.118, 0.004), PLASTIC, 0, 0.0245, -0.075);
  put(box(0.06, 0.016, 0.07, 0.006), SATIN, 0, 0.036, -0.082);
  put(box(0.036, 0.006, 0.27, 0.002), DARK_STEEL, 0, 0.0222, 0.07);
  for (let k = 0; k < 7; k++) put(box(0.024, 0.002, 0.006, 0.001), PLASTIC, 0, 0.026, 0.02 + k * 0.016);
  put(box(0.05, 0.007, 0.052, 0.002), ALLOY, 0, 0.0435, 0.19);
  put(box(0.056, 0.042, 0.05, 0.018), PLASTIC, 0, 0.052, 0.274);
  put(box(0.042, 0.016, 0.058, 0.008), SATIN, 0, 0.074, 0.278, -0.3);
  put(box(0.022, 0.003, 0.03, 0.0015), ACCENT, 0, 0.0835, 0.281, -0.3);
  put(new THREE.CylinderGeometry(0.0085, 0.0085, 0.006, 20), ALLOY, 0, 0.053, 0.3, Math.PI / 2);
  put(box(0.064, 0.062, 0.058, 0.022), PLASTIC, 0, 0.064, -0.135, 0.12);
  put(box(0.048, 0.024, 0.024, 0.009), SATIN, 0, 0.082, -0.102);
  put(box(0.044, 0.016, 0.092, 0.007), SATIN, 0, 0.052, -0.19, 0.42);
  put(box(0.034, 0.004, 0.03, 0.002), ACCENT, 0, 0.038, -0.222, 0.42);
  put(box(0.03, 0.006, 0.036, 0.002), ACCENT, 0, 0.097, -0.142, 0.12);
  for (const s of [-1, 1]) {
    put(box(0.013, 0.022, 0.046, 0.006), PLASTIC, s * 0.036, 0.06, 0.243, 0, s * -0.12);
    put(tube([[s * 0.044, 0.036, -0.02], [s * 0.058, 0.04, -0.07], [s * 0.066, 0.031, -0.19], [s * 0.061, 0.02, -0.24]], 0.0036), DARK_STEEL, 0, 0, 0);
    put(tube([[s * 0.064, 0.026, -0.215], [s * 0.061, 0.018, -0.248], [s * 0.058, 0.012, -0.262]], 0.0072), PLASTIC, 0, 0, 0);
    for (const z of [0.17, 0.258, -0.032, -0.12]) put(screw(), ALLOY, s * 0.026, 0.031, z);
  }
  return mergeGeometries(out)!;
}

export class SkiGear {
  readonly load = uniform(0.3);
  private readonly pack = uniform(new THREE.Vector2());
  private readonly slide = uniform(0);
  private readonly down = uniform(1);
  private readonly pressed = uniform(1);
  private readonly bend = uniform(new THREE.Vector2());
  private readonly previousBend = uniform(new THREE.Vector2());
  private time = 0;
  private shock = 0;
  private readonly motions: Rigid[] = [];

  constructor(env: Environment, terrain: Terrain, wing: Wing, sides: { bone: THREE.Object3D; ankle: THREE.Vector3; side: number }[], print: THREE.Texture, worn: THREE.Texture) {
    print.anisotropy = worn.anisotropy = 8;
    const wood = plank();
    const hardware = binding();
    for (const { bone, ankle, side } of sides) {
      const place = new THREE.Matrix4().copy(bone.matrixWorld).invert().multiply(new THREE.Matrix4().makeTranslation(ankle.x, 0, ankle.z + BOOT_AT));
      const middle = uniform(new THREE.Vector3(0, 0, -LONG * 0.6).applyMatrix4(place));
      for (const [shape, make] of [[wood, () => this.topsheet(wing.kit, side, print, worn)], [hardware, () => this.hardware(side)]] as const) {
        const mesh = new THREE.Mesh(shape.clone().applyMatrix4(place), make());
        const m = mesh.material;
        let previous = positionGeometry;
        if (shape === wood) {
          const up = new THREE.Vector3(0, 1, 0).transformDirection(place);
          const lever = uv().y.sub(BOOT_AT);
          const curve = lever.abs().sub(0.2).max(0).div(0.775).pow(2);
          const flex = (amount: N) => positionGeometry.add(vec3(up).mul(curve).mul(side > 0 ? amount.y : amount.x));
          m.positionNode = flex(this.bend);
          previous = flex(this.previousBend);
        }
        const motion = new Rigid(mesh);
        const lift = this.settle(m, terrain, middle);
        this.motions.push(motion);
        m.envNode = env.mirror;
        m.mrtNode = mrt({ motion: motion.motion(positionWorld, previous, lift(motion.previous, this.pressed)) });
        m.emissiveNode = (m.colorNode as N).rgb.mul(vec3(1.0, 0.5, 0.18)).mul(wing.level).mul(max(normalWorld.y, 0).mul(0.3)).mul(env.lamp);
        terrain.shade(m);
        mesh.castShadow = mesh.receiveShadow = true;
        mesh.frustumCulled = false;
        bone.add(mesh);
      }
    }
  }

  private settle(m: N, terrain: Terrain, middle: N) {
    const lift = (pose: N, down: N) => {
      const under = pose.mul(vec4(middle, 1)).xyz;
      return terrain.surface(under.xz).sub(terrain.sampleHeight(under.xz)).add(RIDE).mul(down);
    };
    const rest = m.positionNode ?? positionGeometry;
    const local = rest.add(modelWorldMatrixInverse.mul(vec4(0, lift(modelWorldMatrix, this.down), 0, 0)).xyz);
    m.positionNode = local;
    const world = modelWorldMatrix.mul(vec4(local, 1)).xyz;
    const above = varying(world.y.sub(terrain.surface(world.xz)));
    const at = uv();
    const lumps = mx_fractal_noise_float(at.add(vec2(0, this.slide.mul(3))).mul(vec2(46, 30)), 3);
    const buried = fade(0.034, 0.012, above.add(lumps.mul(0.022))).mul(this.down).mul(fade(0.2, 0.6, normalWorld.y));
    m.colorNode = mix((m.colorNode as N).rgb, SNOW.old.mul(lumps.mul(0.05).add(1)), buried);
    m.roughnessNode = mix(float(m.roughnessNode ?? m.roughness), float(0.6), buried);
    if (m.metalnessNode) m.metalnessNode = (m.metalnessNode as N).mul(buried.oneMinus());
    if (m.clearcoatNode) m.clearcoatNode = (m.clearcoatNode as N).mul(buried.oneMinus());
    return lift;
  }

  private powder(side: number) {
    const at = uv();
    const flow = at.add(vec2(side * 0.73, side * 1.61));
    const near = fade(0.5, 0.02, abs(at.y.sub(BOOT_AT + 0.06)));
    const tip = fade(1.42, 1.72, at.y.add(at.x.mul(side > 0 ? 1.6 : -0.86))).mul(side > 0 ? 0.13 : 0.3);
    const load = this.load.add(side > 0 ? this.pack.y : this.pack.x).mul(near.mul(0.7).add(tip).add(0.12));
    const rim = fade(0.0005, 0.007, attribute('inset', 'float')).mul(float(1).sub(step(0.5, attribute('part', 'float'))));
    const drift = mx_noise_float(flow.mul(vec2(41, 13))).mul(0.42).add(mx_noise_float(flow.mul(vec2(120, 74))).mul(0.2));
    const fine = texture(grains(), flow.div(side > 0 ? 0.05 : 0.043)).depth(CRYSTALS);
    const broad = texture(grains(), flow.div(0.16).yx).depth(CRYSTALS);
    const pile = fine.a.mul(0.42).add(broad.a.mul(0.4)).add(drift).add(load.mul(1.5)).sub(1.02).mul(rim);
    const cover = fade(-0.02, 0.13, pile);
    return {
      cover, depth: fade(0, 0.5, pile), wet: fade(-0.2, 0, pile).mul(cover.oneMinus()).mul(rim),
      slope: fine.xy.sub(0.5).mul(0.6).add(broad.yx.sub(0.5).mul(0.7)),
    };
  }

  private topsheet(kit: Kit, side: number, print: THREE.Texture, worn: THREE.Texture) {
    const m = new THREE.MeshPhysicalNodeMaterial() as N;
    const { x, y } = uv();
    const at = uv();
    const part = attribute('part', 'float');
    const footprint = length(fwidth(at));
    const fine = (size: number) => fade(size, size * 0.35, footprint);
    const noise = (sx: number, sy: number, shift = 0) => mx_noise_float(vec2(x.mul(sx).add(shift + side * 5), y.mul(sy)));
    const top = part.lessThan(0.5);

    const sheet = vec2(x.div(SHEET).add(side > 0 ? 1.5 : 0.5).mul(0.5), y.div(LONG).oneMinus());
    const wear = texture(worn, sheet);
    const chip = wear.r;
    const hair = wear.g;
    const own = texture(print, sheet).rgb;
    const other = mix(kit.graphic(x.mul(side), y, kit.shell), vec3(0.42, 0.39, 0.33), chip.mul(0.85)).mul(hair.mul(0.3).add(1));
    const colour = kit.slot.equal(0).select(own, other);

    const cell = at.div(0.0085);
    const rand = fract(sin(dot(floor(cell), vec2(41.3, 289.1))).mul(43758.55));
    const near = fade(0.42, 0.04, abs(y.sub(BOOT_AT)));
    const wet = step(rand, near.mul(0.33).add(0.07)).mul(fine(0.0055));
    const off = fract(cell).sub(vec2(fract(rand.mul(17.1)), fract(rand.mul(43.7))).mul(0.4).add(0.3));
    const radius = fract(rand.mul(91.3)).mul(0.2).add(0.1);
    const drop = fade(1.0, 0.86, length(off).div(radius)).mul(wet).mul(top);
    const lens = off.div(radius).mul(drop).mul(0.62);

    const nick = fade(0.35, 0.7, noise(60, 95, 41));
    const rust = fade(0.05, 0.6, noise(30, 17, 19).add(noise(300, 140, 3).mul(0.4)));
    const steel = mix(vec3(0.5, 0.5, 0.49).mul(noise(900, 3, 17).mul(0.2).add(1)), vec3(0.2, 0.095, 0.045), rust.mul(0.6));
    const sidewall = mix(vec3(0.028, 0.03, 0.035), vec3(0.11, 0.105, 0.1), fade(0.1, 0.6, noise(10, 60, 7)).mul(0.6));
    const albedo = mix(mix(mix(kit.leg, steel, part.lessThan(2.5)), sidewall, part.lessThan(1.5)), colour, top);
    const { cover, depth: heaped, wet: damp, slope } = this.powder(side);
    const clear = cover.oneMinus();
    m.colorNode = mix(albedo.mul(damp.mul(-0.22).add(1)), SNOW.old.mul(heaped.mul(0.06).add(0.94)), cover);
    m.metalnessNode = step(1.5, part).mul(step(part, 2.5)).mul(rust.mul(-0.6).add(1)).mul(clear);
    m.roughnessNode = mix(mix(float(0.3).add(rust.mul(0.35)).add(nick.mul(0.2)), wear.b.sub(damp.mul(0.1)), top), float(0.8), cover);
    m.specularIntensityNode = cover.mul(-0.7).add(1);
    m.clearcoatNode = float(1).sub(step(0.5, part)).mul(float(1).sub(chip)).mul(clear);
    m.clearcoatRoughnessNode = clamp(wear.b.sub(0.14).add(hair.mul(0.2)).sub(drop.add(damp).mul(0.08)), 0.03, 0.6);
    const ripple = vec2(noise(46, 22, 23), noise(46, 22, 29)).mul(0.016);
    const edge = vec2(noise(420, 330, 5), noise(330, 420, 9)).mul(chip).mul(0.3).mul(fine(0.006));
    m.normalNode = normalMap(vec3(mix(ripple.add(lens).add(edge), slope, cover).mul(0.5).add(0.5), 1));
    m.clearcoatNormalNode = normalMap(vec3(ripple.add(lens.mul(1.4)).mul(0.5).add(0.5), 1));
    return m;
  }

  private hardware(side: number) {
    const m = new THREE.MeshStandardNodeMaterial() as N;
    const gloss = attribute('gloss', 'vec2');
    const grain = mx_noise_float(positionLocal.mul(420));
    const at = positionLocal.add(vec3(0, 0, side * 0.51));
    const scuff = fade(0.35, 0.75, mx_fractal_noise_float(at.mul(60), 3));
    const caked = fade(0.2, 0.55, mx_fractal_noise_float(at.mul(38), 3).add(mx_noise_float(at.mul(260)).mul(0.3))).mul(this.load.add(side > 0 ? this.pack.y : this.pack.x)).mul(fade(0.2, 0.8, normalWorld.y));
    m.colorNode = mix(vertexColor().rgb.mul(grain.mul(0.12).add(scuff.mul(0.35)).add(1)), SNOW.old, caked);
    m.metalnessNode = gloss.y.mul(float(1).sub(caked));
    m.roughnessNode = mix(gloss.x.add(scuff.mul(0.18)), float(0.6), caked);
    return m;
  }

  reset(grounded: boolean) {
    this.time = this.shock = this.slide.value = 0;
    this.pack.value.set(0, 0);
    this.load.value = 0.3;
    this.pressed.value = this.down.value = grounded ? 1 : 0;
    this.bend.value.set(0, 0);
    this.previousBend.value.set(0, 0);
  }

  land(strength: number, snow: number) {
    this.shock = saturate(strength * 0.18);
    const pickup = smoothstep(-0.2, 0.48, snow);
    this.load.value = Math.min(1, this.load.value + (0.2 + strength * 0.12) * pickup);
  }

  update(dt: number, speed: number, grounded: boolean, pressure: number, bank: number, snow: number) {
    dt = limit(dt, 0, 0.05);
    const rush = saturate(speed / 40);
    const loose = smoothstep(-0.15, 0.65, snow);
    this.time += dt;
    this.shock *= Math.exp(-dt * 8);
    this.previousBend.value.copy(this.bend.value);
    for (let i = 0; i < 2; i++) {
      const edge = limit(pressure + (i ? -bank : bank) * 0.45, 0, 2);
      const packed = this.pack.value.getComponent(i);
      const pickup = grounded ? (i ? -bank : bank) * (0.06 + 0.23 * loose) : 0;
      this.pack.value.setComponent(i, packed + (pickup - packed) * (1 - Math.exp(-dt * (grounded ? 3.8 : 0.65))));
      const chatter = noise1(this.time * (29 + i * 4), 71 + i) * rush * (0.014 - loose * 0.009);
      const spring = this.shock * Math.sin(this.time * 83 + i) * 0.028;
      this.bend.value.setComponent(i, (edge * 0.012 + chatter) * this.down.value + spring);
    }
    const load = this.load.value as number;
    const settled = 0.19 + loose * (0.52 + rush * 0.24);
    // Wind can strip excess snow in flight but cannot refill a clean ski.
    this.load.value = grounded
      ? damp(load, settled, 0.5 + loose, dt)
      : damp(load, Math.min(load, PACKED), 0.05 + rush * 0.22, dt);
    this.slide.value += dt * rush * (grounded ? 0.02 : 0.07);
    this.pressed.value = this.down.value;
    this.down.value += ((grounded ? 1 : 0) - (this.down.value as number)) * (1 - Math.exp(-dt * 14));
    for (const m of this.motions) m.advance();
  }

  snap() {
    this.previousBend.value.copy(this.bend.value);
    this.shock = 0;
    for (const m of this.motions) m.snap();
  }
}
