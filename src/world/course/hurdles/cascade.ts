import * as THREE from 'three/webgpu';
import { lerp, mulberry, noise1, smoothstep } from '../../../core/math';
import { rebound, SNOW, tsl } from '../../../core/tsl';
import type { Environment } from '../../env';
import { PILLAR, spot } from '../../hurdles';
import type { Site } from '../../site';
import type { Station } from '../../track';
import { finish, ground, mount, Surface, tau, white } from './surface';

const { sin, cos } = Math;
const { attribute, positionGeometry, texture, vec2, vec3 } = tsl;
const blue = 0x5f92b8, pale = 0x88b0cc, milk = 0xccdbe6;

type Random = () => number;
type Floor = (x: number, z: number) => number;

const crest = (x: number) => PILLAR.arch + 3.27 - x * 0.19 + 1.1 * smoothstep(3.4, 7, Math.abs(x))
  + 0.38 * sin(x * 1.24) + 0.27 * noise1(x * 1.7, 55);
const thickness = (x: number) => 0.84 + 0.69 * smoothstep(3, 7, Math.abs(x))
  + 0.24 * sin(x * 2) + 0.21 * noise1(x * 2.15, 7);
const lip = (x: number) => PILLAR.arch + 0.47 + 0.37 * sin(x * 1.68) + 0.11 * noise1(x * 4, 1);
const drift = (x: number) => 0.44 * sin(x * 0.63) - x * 0.051;
const cliffEdge = (sign: number, z: number) => 6.64 + 0.27 * sin(z * 1.5 + sign) + 0.55 * smoothstep(2, 4, Math.abs(z));
const cliffTop = (sign: number, z: number) => crest(sign * 6.5) - 0.14 * z * z + noise1(z, 24) * 0.58;

function face(a: number, h: number) {
  const runnel = 0.54 * sin(9 * a + h * 0.34) + 0.29 * sin(18 * a - h * 0.66) + 0.17 * cos(27 * a + h);
  const swell = 0.09 * cos(h * 1.08 + 0.71 * sin(a)) + 0.08 * sin(3 * a + h * 0.27);
  const skirt = smoothstep(2.57, 0, h + sin(3 * a) * 0.48);
  const bulge = 0.043 * sin(5 * a + 1.4 * sin(h * 2.46)) + 0.027 * cos(17 * a - h * 0.87);
  const ledge = smoothstep(4.1, 5.2, h + sin(a * 3) + runnel) * smoothstep(7.6, 6.1, h);
  const shoulder = smoothstep(7.3, 10.6, h + sin(a * 2) + runnel);
  const r = PILLAR.radius * (0.41 + skirt * 0.45 + ledge * 0.51 + shoulder * 0.62) + 0.14 * runnel + swell + bulge;
  const x = sin(a) * r - 0.43 * shoulder + 0.21 * sin(h * 0.97) - 0.18 * sin(2 * a);
  const z = cos(a) * (r + 0.6 * skirt + 0.24 * shoulder) + 0.29 * sin(h * 0.67);
  return { x, z, runnel };
}

function flow(ice: Surface, random: Random, x: number, z: number, foot: number, head: number, width: number, tilt: number, tint: number, thin = false, angle?: number) {
  ice.grid(thin ? 9 : 14, thin ? 9 : angle === undefined ? 14 : 22, (a, t) => {
    const h = lerp(foot, head, t);
    const w = width * (thin ? t ** 0.72 : 0.77 + 0.19 * sin(h * 2.6 + x) + 0.16 * cos(5 * a))
      * Math.sqrt(smoothstep(1, 0.92, t) * smoothstep(0, thin ? 0.09 : 0.19, t));
    const whiteCap = t > 0.78 && !thin;
    const anchor = angle === undefined ? null : face(angle, h);
    ice.point((anchor?.x ?? x) + sin(a) * w + tilt * t * t, h, (anchor?.z ?? z) + cos(a) * w * 0.83 + width * 0.15 * sin(h * 4.2),
      whiteCap ? white : tint, 0.73 + random() * 0.18 + cos(a) * 0.14, whiteCap ? 0.71 : thin ? 0.14 : 0.31);
  });
}

function archIce(ice: Surface, random: Random) {
  ice.grid(20, 144, (a, t) => {
    const x = lerp(-9.5, 9.5, t);
    const h = (1 - sin(a)) / 2;
    const tint = h > 0.82 ? white : h > 0.56 ? milk : cos(a) < 0.54 ? blue : pale;
    const z = drift(x) + cos(a) * thickness(x) + h * 0.19;
    ice.point(x, lerp(lip(x), crest(x), h), z, tint, 0.72 + 0.26 * h + random() * 0.09, h > 0.82 ? 0.76 : 0.34);
  });
}

function curtain(ice: Surface, random: Random) {
  for (let i = 0; i < 130; i++) {
    const x = random() * 14 - 7;
    const lipY = Math.max(PILLAR.arch, lip(x) - 0.25 + random() * 0.59);
    const z = drift(x) + thickness(x) * (0.61 + 0.34 * random());
    if (i % 4 === 0) {
      const edge = Math.abs(x) > 5;
      flow(ice, random, x, z, edge ? PILLAR.arch - 0.15 : lipY, crest(x) - 0.19, edge ? 0.46 : 0.23 + random() * 0.24, -random() * 0.42, i % 3 ? milk : pale);
    } else {
      flow(ice, random, x, z, lipY, lerp(lipY, crest(x), 0.42 + random() * 0.46), 0.035 + random() ** 2 * 0.17, -0.03, i % 5 ? pale : milk, true);
    }
  }
}

function cornice(ice: Surface) {
  ice.grid(12, 160, (a, t) => {
    const x = lerp(-8.8, 8.8, t);
    const swell = noise1(x * 0.83, 71), chip = noise1(x * 3.7 + sin(a), 72);
    const h = 0.3 + 0.17 * swell + 0.07 * chip;
    const overhang = Math.max(0, cos(a)) * (0.22 + 0.2 * swell);
    ice.point(x, crest(x) - 0.1 - h * sin(a) - overhang * 0.4, drift(x) + 0.19 + cos(a) * thickness(x) * (0.83 + 0.09 * chip) + overhang, white);
  });
}

function column(ice: Surface) {
  ice.grid(76, 72, (a, t, i) => {
    const h = lerp(-0.65, crest(0) - 0.23, t);
    const { x, z, runnel } = face(a, h);
    const join = smoothstep(PILLAR.arch, PILLAR.arch + 2.26, h);
    const frost = runnel * 0.45 + noise1(h * 0.88, i >> 2) * 0.23 + 0.32 * sin(a * 4 + h * 0.4);
    ice.point(x - join * (1.13 - sin(a) * 1.34), h, z * smoothstep(1, 0.83, t), t > 0.95 || frost > 0.4 ? milk : frost > -0.18 ? pale : blue, 0.82 + 0.22 * runnel, 0.29);
  });
}

function columnRuns(ice: Surface, random: Random) {
  for (let i = 0; i < 48; i++) {
    const a = i * 2.4;
    const bottom = random() ** 2 * 9.2;
    const h = Math.min(12.73, bottom + 1.89 + random() * 6.6);
    const width = 0.078 + random() * 0.149;
    flow(ice, random, 0, 0, bottom, h, width, -0.04, i % 3 ? pale : milk, false, a);
  }
}

function ledgeIcicles(ice: Surface, random: Random, drip: Random) {
  for (let i = 0; i < 38; i++) {
    const a = tau * i / 38;
    const h = 5.78 + 0.36 * sin(a * 4);
    const { x, z } = face(a, h);
    const drop = 0.9 + 2.85 * drip() + 0.75 * sin(3 * a);
    flow(ice, random, x * 0.94, z * 0.95, h - drop, h + 0.18, 0.09 + 0.19 * drip(), 0.06, i % 3 ? pale : milk, true);
  }
}

function innerIcicles(ice: Surface, random: Random, drip: Random) {
  for (let i = 0; i < 18; i++) {
    const x = -1.57 + drip() * 0.31, z = drip() * 0.67 + 0.64;
    const end = i < 4 ? -0.45 : 1.54 + drip() * 2.84;
    flow(ice, random, x, z, end, 5.56 + drip() * 0.53, 0.069 + 0.125 * drip(), 0.99, i % 3 ? pale : blue, i >= 4);
    flow(ice, random, 1.02 + drip() * 0.44, z, 2.25 + drip() * 3.16, 10.8, 0.16 + drip() * 0.21, -0.39, i % 4 ? pale : milk, true);
  }
}

function frontRuns(ice: Surface, random: Random) {
  for (let i = 0; i < 24; i++) {
    const x = -2.39 + random() * 3.69;
    const h = Math.abs(x) > 1.2 ? PILLAR.arch + random() * 0.47 : 5.3 + random() * 4.49;
    const z = 1.22 - Math.abs(x) * 0.23 + random() * 0.13;
    flow(ice, random, x, z, h, Math.max(h + 1.32, crest(x) - 0.4), 0.21 + random() * 0.32, -0.48, i % 4 === 0 ? pale : milk);
  }
}

function snowCone(ice: Surface, floor: Floor) {
  ice.grid(40, 12, (a, k) => {
    const t = 1 - k;
    const lobe = 0.24 * sin(a * 2 + 0.7) + 0.13 * sin(a * 5 + 2) + 0.06 * sin(a * 11);
    const r = lerp(0.34, 1.95 + lobe * 1.4, t);
    const x = sin(a) * r, z = cos(a) * r * 1.16;
    const under = floor(x, z);
    const rough = noise1(a * 7 + t * 3, 31) * 0.05 * t * (1 - t) * 4;
    ice.point(x, under - 0.07 * t + (0.74 + lobe) * (1 - t) ** 1.7 + rough, z, white);
  });
}

function cliff(ice: Surface, sign: number, random: Random) {
  ice.grid(14, 20, (a, t) => {
    const z = lerp(-4, 4, t);
    const x = 8.1 + (8.1 - cliffEdge(sign, z)) * sin(a) + random() * 0.19;
    const h = lerp(4.7, cliffTop(sign, z), (cos(a) + 1) / 2);
    ice.point(x * sign, h, z, cos(a) > 0.84 ? white : 0x484348, 0.46 + random() * 0.41);
  });
}

function cliffSheets(ice: Surface, sign: number, random: Random) {
  for (let i = 0; i < (sign < 0 ? 42 : 26); i++) {
    const z = random() * 6.8 - 3.4;
    const reach = 0.49 + 0.31 * sin(z * 2.17 + sign);
    const bottom = Math.min(cliffTop(sign, z) - 1, 9.6 - reach * 6 + random() * 1.8);
    const x = sign * (cliffEdge(sign, z) - 0.16 + random() * 0.34);
    flow(ice, random, x, z, bottom, cliffTop(sign, z) - 0.16, random() * 0.28 + 0.26, sign * 0.97, i % 3 ? milk : pale);
    flow(ice, random, x - sign * 0.21, z, bottom - random() * 1.53, bottom + 2.43, 0.11, sign * 0.15, pale, true);
  }
}

function iceBeads(ice: Surface, floor: Floor, random: Random) {
  for (let i = 0; i < 76; i++) {
    const a = i * 2.4;
    const { x, z } = face(a, 0);
    const under = floor(x, z);
    const w = 0.034 + random() * 0.055;
    ice.lump(x, under, z, w, w, w, i % 5 ? white : milk, 0.8 + random() * 0.2, 5);
  }
}

function iceMaterial(site: Site, env: Environment) {
  const m = finish(site, env, 1.2, 0.7);
  const p = positionGeometry;
  const trail = texture(env.noise, vec2(p.x.add(p.z.mul(0.62)).div(3.2), p.y.div(31)));
  const crust = texture(env.noise, vec2(p.x.sub(p.z.mul(0.54)), p.y.mul(1.4)).div(5.7));
  const frost = attribute('tint', 'vec4').w;
  const fissure = tsl.smoothstep(0.46, 0.69, trail.g.add(crust.r.sub(0.5).mul(0.32)));
  const glaze = tsl.smoothstep(0.59, 0.31, frost);
  const rise = tsl.varying(tsl.positionWorld.y.sub(site.terrain.quickHeight(tsl.positionWorld.xz)));
  const bank = tsl.smoothstep(0.53, 0.08, rise.add(crust.r.sub(0.5).mul(0.84)));
  const rime = tsl.max(bank, tsl.smoothstep(0.26, 0.88, tsl.normalWorldGeometry.y.add(crust.g.sub(0.5).mul(0.8))));
  const clear = glaze.mul(rime.oneMinus());
  m.colorNode = tsl.mix(tsl.mix(attribute('tint', 'vec4').rgb, vec3(0.12, 0.33, 0.52), fissure.mul(clear).mul(0.65)), SNOW.old, rime);
  m.aoNode = rebound(tsl.smoothstep(0, 0.44, rise).mul(0.45).add(0.55), tsl.float(0.8));
  m.roughnessNode = tsl.mix(m.roughnessNode, tsl.mix(0.36, 0.13, fissure), clear);
  const rings = tsl.sin(p.y.mul(46).add(crust.g.mul(23)).add(trail.r.mul(11))).mul(clear);
  m.normalNode = tsl.transformNormalToView(tsl.normalize(tsl.normalWorldGeometry.add(vec3(trail.r.sub(0.5).mul(0.7), rings.mul(0.12), trail.g.sub(0.5).mul(0.7))).add(crust.rgb.sub(0.5).mul(0.4))));
  m.envNode = env.mirror;
  const edge = tsl.dot(tsl.normalView, tsl.positionViewDirection).abs().oneMinus();
  const thin = tsl.smoothstep(0.45, 0.12, frost);
  const back = tsl.dot(env.sunDir, tsl.positionWorld.sub(tsl.cameraPosition).normalize()).max(0).pow(5);
  const light = env.sunColor.mul(vec3(0.14, 0.25, 0.28)).mul(back).mul(thin).mul(0.26);
  m.emissiveNode = light.mul(clear).mul(edge.mul(0.88).add(0.12)).mul(fissure.mul(0.64).oneMinus());
  return m;
}

export function cascade(site: Site, group: THREE.Group, line: Station[], env: Environment) {
  const ice = new Surface();
  const random = mulberry(3735);
  const drip = mulberry(136);
  const base = spot(line, PILLAR.s, 0);
  const y = site.field.height(base.x, base.z);
  const floor = (x: number, z: number) => ground(site, base, x, z) - y;
  archIce(ice, random);
  curtain(ice, random);
  cornice(ice);
  column(ice);
  columnRuns(ice, random);
  ledgeIcicles(ice, random, drip);
  innerIcicles(ice, random, drip);
  frontRuns(ice, random);
  snowCone(ice, floor);
  for (const sign of [-1, 1]) {
    cliff(ice, sign, random);
    cliffSheets(ice, sign, random);
  }
  iceBeads(ice, floor, random);
  mount(group, 'Frozen cascade', base, y, ice, iceMaterial(site, env));
}
