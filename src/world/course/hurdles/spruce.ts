import * as THREE from 'three/webgpu';
import { lerp, mulberry, noise1, smoothstep } from '../../../core/math';
import { tsl } from '../../../core/tsl';
import type { Environment } from '../../env';
import { LOG, spot } from '../../hurdles';
import type { Site } from '../../site';
import type { Station } from '../../track';
import { finish, ground, mount, Surface, tau, white } from './surface';

const { sin, cos, PI } = Math;
const { attribute, positionGeometry, texture, vec2, vec3 } = tsl;
const bark = 0x57382a, heart = 0xf0c48a;

type Random = () => number;
type Along = (t: number) => THREE.Vector3;

const radius = (t: number) => LOG.thick * 0.5 + (t - 0.5) * 0.118;

function load(t: number) {
  const gap = Math.min(Math.abs(t - 0.27), Math.abs(t - 0.72), Math.abs(t - 0.89));
  return smoothstep(0.007, 0.034, gap) * (0.176 + noise1(t * 14, 6) * 0.057 + 0.017 * noise1(t * 41, 12));
}

function axis(site: Site, line: Station[], base: ReturnType<typeof spot>, y: number): Along {
  const points = Array.from({ length: 25 }, (_, i) => {
    const d = lerp(LOG.from, LOG.to, i / 24);
    const p = spot(line, LOG.s + d * LOG.skew, d);
    const dx = p.x - base.x, dz = p.z - base.z;
    return new THREE.Vector3(dx * cos(base.heading) + dz * sin(base.heading),
      (site.field.height(p.x, p.z) - y) / 2 + lerp(LOG.low, LOG.high, i / 24),
      dz * cos(base.heading) - dx * sin(base.heading));
  });
  const curve = new THREE.CatmullRomCurve3(points);
  return (t) => {
    const p = curve.getPoint(t);
    p.y -= LOG.thick / 2 - sin(t * 14) * 0.029;
    p.z += 0.048 * sin(t * 11) + 0.024 * sin(t * 21);
    return p;
  };
}

function trunk(wood: Surface, at: Along, random: Random) {
  const rim = [new Float32Array(32), new Float32Array(32)];
  wood.grid(32, 136, (a, t, i) => {
    const p = at(t);
    const grain = noise1(t * 22, i + 70);
    const ridge = 0.015 * sin(a * 13 + t * 7) + 0.019 * grain + (random() - 0.5) * 0.016;
    const r = radius(t) + ridge;
    if (t === 0 || t === 1) rim[t][i] = r;
    const peeled = grain > 0.43 && sin(a * 4 + t * 21) > 0.36;
    const splinter = smoothstep(0.94, 1, t) * cos(a) * r * 0.77;
    wood.point(p.x - splinter, p.y - sin(a) * r, p.z + cos(a) * r, peeled ? 0xb27a51 : bark, 0.87 + grain * 0.35 + random() * 0.25);
  });
  return rim;
}

function snowCover(wood: Surface, at: Along) {
  wood.grid(18, 166, (a, t) => {
    const p = at(t);
    const snow = load(t), r = radius(t);
    const skirt = 0.12 * noise1(t * 25, 16) + 0.049 * noise1(t * 58, 22);
    const h = -sin(a);
    const w = (r + snow * 0.39 + skirt * 0.34) * smoothstep(0, 0.09, snow);
    const fall = (0.204 + skirt + 0.046 * noise1(t * 111, 91)) * cos(a) ** 2;
    const tip = smoothstep(0.94, 1, t) * cos(a) * w * 0.77;
    wood.point(p.x - tip, p.y + r + snow - (1 - h) * 0.23 - fall, p.z + cos(a) * w, white, 0.83 + 0.18 * h);
  });
}

function snowLumps(wood: Surface, at: Along, random: Random) {
  for (let i = 0; i < 29; i++) {
    const t = random(), p = at(t), r = radius(t);
    if (load(t) > 0.12) wood.lump(p.x, p.y + r - 0.215, p.z + r * 0.93, 0.1 + random() * 0.22, random() * 0.11 + 0.064, 0.115, white, 1, 7);
  }
}

function snags(wood: Surface, at: Along, random: Random) {
  for (let i = 0; i < 18; i++) {
    const t = 0.45 + random() * 0.53;
    const p = at(Math.abs(t - 0.81) < 0.06 ? t - 0.15 : t);
    const side = random() > 0.28 ? 1 : -1;
    const r = 0.035 + random() * 0.067;
    const q = p.clone().add(new THREE.Vector3(-random() * 0.64, random() * 0.88 - 0.19, side * (0.57 + random() * 0.48)));
    wood.rod(p, q, r * 1.34, r * 0.58, bark, 6, heart);
    if (r > 0.085) wood.lump(q.x + 0.06, q.y + r, q.z - side * 0.11, 0.17, r, 0.19);
  }
}

function limbs(wood: Surface, at: Along, random: Random) {
  for (const t of [0.49, 0.69, 0.92]) {
    const p = at(t), high = t < 0.85;
    const elbow = p.clone().add(new THREE.Vector3(-0.35, high ? 0.58 : -0.26, 0.68));
    const tip = elbow.clone().add(new THREE.Vector3(-0.55 - random() * 0.43, high ? 0.38 : -0.54, 0.32));
    wood.rod(p, elbow, 0.11, 0.056, bark);
    wood.rod(elbow, tip, 0.056, 0.01, bark);
    for (let j = 0; j < 8; j++) {
      const stem = elbow.clone().lerp(tip, random());
      const hanging = stem.clone().add(new THREE.Vector3(-0.28 * random(), -0.1 - random() * 0.44, 0.48 * (random() - 0.5)));
      wood.rod(stem, hanging, 0.018, 0.005, bark, 4);
      needles(wood, stem, hanging, random);
    }
  }
}

function needles(wood: Surface, stem: THREE.Vector3, hanging: THREE.Vector3, random: Random) {
  for (let k = 0; k < 17; k++) {
    const root = stem.clone().lerp(hanging, random());
    const moss = k % 6 === 0;
    const dx = (random() - 0.5) * (moss ? 0.04 : 0.26);
    const dy = -random() * (moss ? 0.44 : 0.14);
    const dz = (random() - 0.5) * 0.12;
    const w = moss ? 0.004 : 0.014;
    const hue = moss ? 0x92916a : k % 3 ? 0x263c2b : 0x42543a;
    wood.grid(1, 1, (_, v, ix) => wood.point(root.x + v * dx + w * (ix - 0.5), root.y + v * dy, root.z + v * dz + ix * w, hue), false);
  }
}

function stumpWood(wood: Surface, at: Along, floor: (x: number, z: number) => number, random: Random) {
  const stump = at(0.977);
  stump.z -= 0.53;
  const baseY = floor(stump.x, stump.z);
  wood.grid(40, 11, (a, t, i) => {
    const grain = noise1(i * 0.32, 72);
    const r = 0.52 + 0.19 * (1 - t) ** 4 + 0.041 * grain + random() * 0.026;
    const h = lerp(baseY - 0.52, stump.y - 0.05, t) + t ** 8 * grain * 0.54;
    const peeled = t > 0.81 && grain > -0.4;
    wood.point(stump.x + sin(a) * r + (1 - t) * 0.57, h, stump.z + cos(a) * r, peeled ? 0xc68b57 : bark, 0.81 + grain * 0.46 + random() * 0.31);
  });
  splinters(wood, stump, baseY, random);
}

function splinters(wood: Surface, stump: THREE.Vector3, baseY: number, random: Random) {
  for (let i = 0; i < 22; i++) {
    const a = i * 2.4;
    const joint = stump.clone().add(new THREE.Vector3(sin(a) * 0.41, -0.74, cos(a) * 0.4));
    wood.rod(joint, joint.clone().add(new THREE.Vector3(random() * 0.28, 0.57 + random() * 1.21, -0.17)), 0.14, 0.007, i % 3 ? heart : bark, 5);
    wood.lump(stump.x + 0.57 + sin(a) * 0.64, baseY, stump.z + cos(a) * 0.64, 0.31, 0.13 + random() * 0.39, 0.32, white, 1, 5);
  }
}

function sawnFace(wood: Surface, p: THREE.Vector3, end: number, rim: Float32Array, random: Random) {
  wood.grid(32, 25, (a, t, i, j) => {
    const growth = t + 0.033 * sin(t * 16) * sin(PI * t);
    const w = lerp(radius(end), rim[i], t ** 5) * growth * (1 + (1 - t) * 0.056 * sin(3 * a + t));
    const z = cos(a) * w + (1 - t) * 0.063;
    const split = (i === 6 || i === 21 || i === 29) && t > 0.45;
    const hue = j >= 24 ? bark : split ? 0x754629 : j % 3 ? heart : 0xd69f65;
    const torn = ((random() - 0.45) * 0.028 * t + (split ? -0.042 : 0)) * (1 - t ** 8);
    wood.point(p.x - end * z * 0.77 + (end ? torn : -torn), p.y - sin(a) * w - 0.031 * (1 - t), p.z + z, hue, 0.89 + random() * 0.29);
  });
}

function tornFibres(wood: Surface, p: THREE.Vector3, end: number, random: Random) {
  for (let i = 0; i < 14; i++) {
    const a = random() * tau;
    const z = cos(a) * radius(end) * 0.9;
    const root = p.clone().add(new THREE.Vector3(-end * z * 0.77, -sin(a) * radius(end) * 0.9, z));
    wood.rod(root, root.clone().add(new THREE.Vector3((end ? 1 : -1) * random() * 0.19, 0.027, 0.03)), 0.032, 0.003, i % 3 ? heart : bark, 4);
    if (sin(a) < -0.4) wood.lump(root.x, root.y, root.z, 0.088, 0.064, 0.074, white, 1, 5);
  }
}

function knots(wood: Surface, at: Along, random: Random) {
  for (let i = 0; i < 19; i++) {
    const t = 0.04 + random() * 0.91;
    const p = at(t), r = radius(t);
    const angle = random() * 1.65 - 0.38;
    const w = 0.046 + random() * 0.066;
    wood.grid(15, 5, (a, v, _, j) => {
      const x = cos(a) * v * w * 1.54;
      const u = angle + sin(a) * v * w / r;
      const d = r + w * (0.44 + 0.37 * sin(v * 4) - 0.4 * v);
      wood.point(p.x + x, p.y - sin(u) * d + x * 0.24, p.z + cos(u) * d - x * LOG.skew,
        j === 0 ? 0x341c10 : j === 1 ? 0xc3874a : j === 3 ? 0x362116 : bark);
    });
  }
}

function flagBand(wood: Surface, at: Along, t: number) {
  wood.grid(60, 18, (a, v, _, j) => {
    const x = (v - 0.5) * 0.55 + 0.104 * sin(a) + 0.021 * sin(3 * a + t * 10);
    const u = t + x / (LOG.to - LOG.from);
    const centre = at(u);
    const snow = load(u) * 0.49;
    const crease = sin(v * 29 + 2 * sin(a * 3)) * 0.006 + sin(v * 12 - a * 2) * 0.009;
    const wrap = radius(u) + 0.055 + crease + (j === 1 || j === 17 ? 0.008 : 0);
    const dye = j === 0 || j === 18 ? 0x9a2517 : 0xf73a1a;
    wood.point(centre.x, centre.y + snow - (wrap + snow) * sin(a), centre.z + (wrap + snow * 0.43) * cos(a),
      dye, 0.94 + crease * 6 + 0.055 * sin(4 * a), 0.49);
  });
}

function flagTails(wood: Surface, p: THREE.Vector3, r: number, wind: number[]) {
  for (const side of [-1, 1]) {
    wood.grid(9, 20, (_, v, i) => {
      const x = (i / 9 - 0.5) * (0.09 + v * 0.13);
      wood.point(p.x + x + side * (0.028 + v * 0.16) + 0.051 * sin(v * 6), p.y + 0.055 - v * (side > 0 ? 0.73 : 0.6) + x * v * side * 0.48,
        p.z + r + 0.088 + sin(v * 11 + x * 27) * 0.036 - v * v * 0.15, v >= 0.75 && v <= 0.8 ? white : 0xed391c, 1.05);
      wind.push(v * v);
    }, false);
  }
}

function spruceMaterial(site: Site, env: Environment) {
  const m = finish(site, env, 0.93, 3.7);
  const snow = tsl.smoothstep(0.35, 0.61, attribute('tint', 'vec4').b);
  const crust = texture(site.terrain.snow, positionGeometry.xz.add(positionGeometry.y.mul(0.51)).div(1.4)).depth(0);
  const furrow = texture(env.noise, vec2(positionGeometry.x.mul(0.5), positionGeometry.y.add(positionGeometry.z.mul(0.7)).mul(2.6))).rgb.sub(0.5);
  m.colorNode = m.colorNode!.mul(tsl.mix(furrow.g.mul(1.6).add(1), 1, snow));
  m.aoNode = tsl.mix(furrow.r.mul(2).add(0.8).clamp(0.3, 1), 1, snow);
  const ridges = tsl.transformNormalToView(tsl.normalize(tsl.normalWorldGeometry.add(furrow.mul(1.3))));
  const powder = tsl.normalWorldGeometry.add(vec3(crust.r.sub(0.5), 0, crust.g.sub(0.5)).mul(0.74));
  m.normalNode = tsl.normalize(tsl.mix(ridges, tsl.transformNormalToView(powder), snow));
  const free = attribute('freeEnd', 'float');
  const phase = env.time.mul(7).add(positionGeometry.y.mul(8)).add(positionGeometry.x.mul(4));
  const ripple = tsl.sin(phase).add(tsl.sin(phase.mul(1.7)).mul(0.3)).mul(free);
  m.positionNode = positionGeometry.add(vec3(ripple.mul(0.14), ripple.mul(0.04), ripple.mul(0.18)));
  return m;
}

export function spruce(site: Site, group: THREE.Group, line: Station[], env: Environment) {
  const wood = new Surface();
  const random = mulberry(4060);
  const base = spot(line, LOG.s, 0);
  const y = site.field.height(base.x, base.z);
  const at = axis(site, line, base, y);
  const rim = trunk(wood, at, random);
  snowCover(wood, at);
  snowLumps(wood, at, random);
  snags(wood, at, random);
  limbs(wood, at, random);
  stumpWood(wood, at, (x, z) => ground(site, base, x, z) - y, random);
  for (const end of [0, 1]) {
    const p = at(end);
    sawnFace(wood, p, end, rim[end], random);
    tornFibres(wood, p, end, random);
  }
  knots(wood, at, random);
  const wind: number[] = new Array(wood.points.length / 3).fill(0);
  for (const t of [0.29, 0.81]) {
    flagBand(wood, at, t);
    while (wind.length < wood.points.length / 3) wind.push(0);
    flagTails(wood, at(t), radius(t), wind);
  }
  const tree = mount(group, 'Fallen spruce', base, y, wood, spruceMaterial(site, env));
  tree.geometry.setAttribute('freeEnd', new THREE.Float32BufferAttribute(wind, 1));
}
