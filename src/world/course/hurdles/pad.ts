import * as THREE from 'three/webgpu';
import { mulberry, noise1, smoothstep } from '../../../core/math';
import { rebound, SNOW, tsl, type N } from '../../../core/tsl';
import type { Environment } from '../../env';
import type { Site } from '../../site';

const { sin, cos, PI } = Math;
const { abs, attribute, cross, dot, float, floor, fract, max, mix, normalize, step, texture, varying, vec2, vec3 } = tsl;
const fade = tsl.smoothstep as (a: N | number, b: N | number, x: N) => N;
const tau = 2 * PI;
const enum Part { Vinyl, Web, Snow, Plate, Zinc }
const FOAM = 7, TOP = 2.36;
const STRAPS = [0.62, 1.37, 2.03];

const strapAt = (k: number, a: number, seed: number) => STRAPS[k] + noise1(k * 4.1, seed + 3) * 0.05 * sin(a + k);
const strapped = (a: number, y: number, seed: number) => STRAPS.reduce((sum, _, k) => sum + Math.exp(-(((y - strapAt(k, a, seed)) / 0.1) ** 2)), 0);

function girth(a: number, y: number, radius: number, seed: number) {
  const u = a / tau * FOAM, panel = Math.floor(u), v = Math.abs(u - panel - 0.5) * 2;
  const tall = TOP + noise1(panel * 3.7 + 1.3, seed) * 0.02;
  const over = Math.min(Math.max(y - tall + 0.1, 0) / 0.1, 1);
  const own = noise1(panel * 5.1 + y * 0.8, seed + 1) * 0.012;
  return radius - 0.012 + own - 0.075 * v ** 9 - 0.016 * v * v - 0.05 * strapped(a, y, seed) - 0.09 * (1 - Math.sqrt(1 - over * over));
}

export function padBody(towers: { radius: number; seed: number; y: number; z: number }[]) {
  const position: number[] = [], at: number[] = [], index: number[] = [];
  let base = { y: 0, z: 0 };
  const point = (x: number, y: number, z: number, u: number, v: number, part: Part, own = 0) => {
    position.push(x, y + base.y, z + base.z);
    at.push(u, v, part, own);
  };
  const grid = (columns: number, rows: number, sample: (i: number, j: number) => void) => {
    const start = position.length / 3;
    for (let j = 0; j <= rows; j++) for (let i = 0; i <= columns; i++) {
      sample(i, j);
      if (!i || !j) continue;
      const c = start + j * (columns + 1) + i, d = c - columns - 1;
      index.push(d - 1, d, c - 1, d, c, c - 1);
    }
  };
  const box = (centre: THREE.Vector3, turn: number, w: number, h: number, d: number, part: Part) => {
    const g = new THREE.BoxGeometry(w, h, d).rotateY(turn).translate(centre.x, centre.y, centre.z);
    const start = position.length / 3, p = g.attributes.position;
    for (let i = 0; i < p.count; i++) point(p.getX(i), p.getY(i), p.getZ(i), p.getX(i) + p.getZ(i), p.getY(i), part);
    index.push(...Array.from(g.index!.array, (k) => start + k));
  };
  for (const [which, { radius, seed, y, z }] of towers.entries()) {
    base = { y, z };
    const random = mulberry(seed);
    grid(FOAM * 12, 22, (i, j) => {
      const u = i / 12, panel = Math.floor(u) % FOAM;
      const a = i / (FOAM * 12) * tau;
      const t = j < 16 ? j / 16 * 0.955 : 0.955 + (j - 16) / 6 * 0.045;
      const h = -0.5 + (TOP + 0.5) * t + noise1(panel * 3.7 + 1.3, seed) * 0.02 * t;
      const r = girth(i % 12 === 0 ? a % tau : a, h, radius, seed);
      point(r * sin(a), h, r * cos(a), a * radius, h, Part.Vinyl, u);
    });
    for (const k of STRAPS.keys()) {
      const buckle = 0.35 + noise1(k * 2.3, seed + 4) * 0.5;
      const height = (a: number) => strapAt(k, a, seed);
      const hold = radius - 0.026;
      grid(72, 3, (i, j) => {
        const a = i / 72 * tau;
        const r = hold - (j % 3 ? 0 : 0.03) ;
        const v = height(a) + (j < 2 ? -0.025 : 0.025);
        point(r * sin(a), v, r * cos(a), a * radius, v - height(a), Part.Web);
      });
      const on = (a: number, r: number, v: number) => new THREE.Vector3(r * sin(a), height(a) + v, r * cos(a));
      box(on(buckle, hold + 0.012, 0), buckle, 0.115, 0.066, 0.022, Part.Zinc);
      box(on(buckle + 0.03, hold + 0.031, 0), buckle, 0.05, 0.074, 0.018, Part.Zinc);
      const long = 0.24 + random() * 0.3, swing = (random() - 0.5) * 0.3;
      grid(1, 7, (i, j) => {
        const t = j / 7, a = buckle + 0.075 + swing * t * 0.2;
        const p = on(a, hold + 0.03 * sin(t * PI) + 0.012, -0.01 - long * t);
        const side = (i - 0.5) * 0.048, twist = t * swing * 2;
        point(p.x + cos(a + twist) * side, p.y, p.z - sin(a + twist) * side, p.y, side, Part.Web);
      });
    }
    grid(60, 7, (i, j) => {
      const a = i / 60 * tau, t = j / 7;
      const ragged = 0.02 * sin(a * 3 + seed) + 0.03 * noise1(sin(a) * 2.6 + cos(a) * 1.7, seed + 5) + 0.012 * sin(a * 13);
      const r = 0.82 + ragged - t * 0.33;
      const load = 0.11 + 0.035 * sin(a * 2 + 1) + 0.025 * noise1(sin(a) * 4, seed + 6);
      const v = TOP - 0.055 * (1 - t) - (j ? 0 : 0.05) + load * Math.sqrt(1 - (1 - Math.min(j, 6) / 6) ** 2.4);
      point(r * sin(a), v, r * cos(a), a, v, Part.Snow);
    });
    grid(60, 6, (i, j) => {
      const a = i / 60 * tau, t = j / 6;
      const lee = 0.5 + 0.5 * sin(a + seed);
      const high = 0.1 + 0.27 * lee ** 2 + 0.05 * sin(a * 5) + 0.03 * noise1(sin(a) * 7 + cos(a) * 3, seed + 7);
      const v = -0.16 + (high + 0.16) * t ** 1.9;
      const r = radius - 0.05 + (0.34 + 0.3 * lee) * (1 - t) ** 1.2;
      point(r * sin(a), v, r * cos(a), a, v, Part.Snow);
    });
    const wide = 0.62, tall = 0.78, low = 3;
    const bent = (u: number, v: number) => 0.6 - 0.018 * smoothstep(0.7, 1, u) * smoothstep(0.75, 1, v) + 0.004 * sin(u * 7 + v * 4);
    grid(8, 8, (i, j) => point((i / 8 - 0.5) * wide, low + j / 8 * tall, bent(i / 8, j / 8), (i / 8 + which) / 2, j / 8, Part.Plate));
    box(new THREE.Vector3(0, low + tall / 2, 0.588), 0, wide + 0.004, tall + 0.004, 0.012, Part.Zinc);
    for (const v of [0.17, 0.61]) box(new THREE.Vector3(0, low + v, 0.55), 0, 0.72, 0.05, 0.07, Part.Zinc);
    grid(14, 5, (i, j) => {
      const u = i / 14, b = j / 5 * PI;
      const load = smoothstep(0, 0.09, u) * smoothstep(1, 0.86, u) * (0.6 + 0.4 * sin(u * 9 + seed));
      point((u - 0.5) * wide, low + tall - 0.004 + sin(b) * 0.055 * load, 0.592 + cos(b) * 0.035 * load, u, j / 5, Part.Snow);
    });
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(position, 3));
  g.setAttribute('at', new THREE.Float32BufferAttribute(at, 4));
  g.setIndex(index).computeVertexNormals();
  return g;
}

function numbers() {
  const canvas = new OffscreenCanvas(512, 320);
  const g = canvas.getContext('2d', { willReadFrequently: true })!;
  const random = mulberry(78);
  g.fillStyle = '#d8cfb4';
  g.fillRect(0, 0, 512, 320);
  g.lineCap = 'butt';
  g.lineJoin = 'miter';
  for (const x of [0, 256]) {
    g.save();
    g.translate(x + 128, 160);
    g.rotate((random() - 0.5) * 0.05);
    g.shadowColor = '#2a2724';
    g.shadowBlur = 5;
    g.strokeStyle = '#2a2724';
    g.lineWidth = 35;
    g.beginPath();
    if (x) {
      g.ellipse(0, -48, 38, 42, 0, 0, tau);
      g.moveTo(46, 50);
      g.ellipse(0, 50, 46, 52, 0, 0, tau);
    } else {
      g.moveTo(-58, -92);
      g.lineTo(44, -92);
      g.lineTo(-20, 104);
    }
    g.stroke();
    g.shadowBlur = 0;
    g.fillStyle = '#d2c8ad';
    if (x) for (const [u, v] of [[0, -90], [0, 1], [0, 102]]) g.fillRect(u - 5, v - 24, 10, 48);
    else g.fillRect(8, -112, 9, 40);
    g.restore();
  }
  const blot = (x: number, y: number, r: number, color: string) => {
    g.fillStyle = color;
    g.beginPath();
    for (let k = 0; k <= 9; k++) {
      const a = k / 9 * tau, q = r * (0.6 + random() * 0.8);
      g.lineTo(x + cos(a) * q, y + sin(a) * q);
    }
    g.fill();
  };
  for (let i = 0; i < 900; i++) blot(random() * 512, random() * 320, 0.4 + random() ** 4 * 2.6, `rgba(${random() < 0.5 ? '92,82,64' : '232,226,208'},${0.1 + random() * 0.35})`);
  for (const x of [0, 256]) {
    for (let i = 0; i < 34; i++) {
      const edge = random(), along = random();
      const [u, v] = edge < 0.5 ? [x + (edge < 0.25 ? 3 : 253), along * 320] : [x + along * 256, edge < 0.7 ? 3 : 317];
      const r = 1.5 + random() ** 2 * 8;
      blot(u, v, r * 1.3, '#6b4128');
      blot(u, v, r * 0.8, '#3d2a20');
    }
    for (const [u, v] of [[22, 22], [234, 22], [22, 298], [234, 298]]) {
      for (let k = 0; k < 7; k++) {
        const w = 1 + random() * 3, long = 14 + random() * 60, at = x + u - 7 + random() * 14;
        const run = g.createLinearGradient(0, v, 0, v + long);
        run.addColorStop(0, 'rgba(108,58,28,0.55)');
        run.addColorStop(1, 'rgba(108,58,28,0)');
        g.fillStyle = run;
        g.fillRect(at, v, w, long);
      }
      blot(x + u, v, 8, '#5a3a28');
      blot(x + u, v, 5.5, '#8d8a80');
    }
  }
  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 8;
  return map;
}

export function vinyl(env: Environment, at: N, pinch: N, foot: N, seed: N) {
  const noise = (x: number, y: number, k = 0) => texture(env.noise, at.div(vec2(x, y)).add(seed.mul(3.7).add(k))).rg as N;
  const broad = noise(2.3, 1.7), fine = noise(0.41, 0.33), run = noise(0.8, 6.1, 0.3), folds = noise(0.55, 2.1, 0.6), slack = noise(1.35, 0.7, 0.2);
  const scrape = texture(env.noise, vec2(at.x.add(at.y.mul(0.21)).div(2.6), at.y.sub(at.x.mul(0.16)).div(0.11)).add(seed)).rg as N;
  const chalk = fade(0.3, 0.75, broad.r.mul(0.6).add(run.r.mul(0.4)));
  const dye = mix(vec3(0.43, 0.026, 0.024), vec3(0.5, 0.075, 0.072), chalk).mul(fine.g.sub(0.5).mul(0.16).add(1));
  const grime = fade(0.5, 0.74, run.g.mul(0.5).add(fine.r.mul(0.25)).add(broad.g.mul(0.25))).mul(0.24)
    .add(fade(0.6, 0, foot.add(broad.g.sub(0.5).mul(0.6))).mul(0.32)).add(pinch.mul(0.14).mul(fine.r.add(0.4))).min(0.6);
  const scuffed = fade(0.66, 0.74, scrape.r.mul(0.5).add(fine.g.mul(0.5))).mul(fade(0.45, 0.65, broad.g)).mul(0.4);
  const soot = fade(0.72, 0.78, scrape.g.mul(0.55).add(slack.g.mul(0.45))).mul(0.45);
  const wear = (c: N) => mix(mix(mix(c, vec3(0.42, 0.33, 0.29), scuffed), vec3(0.05, 0.043, 0.038), soot), vec3(0.15, 0.137, 0.132), grime);
  const tilt = vec2(folds.r.sub(0.5).mul(pinch.mul(1.5).add(0.22)).add(slack.r.sub(0.5).mul(0.3)), slack.g.sub(0.5).mul(0.34).add(fine.r.sub(0.5).mul(0.07)));
  return { dye, wear, tilt, rough: mix(0.36, 0.62, grime.max(scuffed).max(chalk.mul(0.5))), broad, fine };
}

export const snagged = (n: N, foot: N, broad: N, fine: N) => fade(0.72, 0.9, broad.r.mul(0.5).add(fine.g.mul(0.4)).add(fade(0.1, 0.9, dot(n, vec3(-0.83, 0.25, 0.55))).mul(0.17)).add(fade(0.5, 0, foot).mul(0.16)));

export function padMaterial(site: Site, env: Environment) {
  const { terrain } = site;
  const m = new THREE.MeshStandardNodeMaterial({ side: THREE.DoubleSide });
  const at = varying(attribute('at', 'vec4'));
  const n = normalize(tsl.normalWorldGeometry);
  const is = (k: Part) => step(abs(at.z.sub(k)), 0.3);
  const hide = is(Part.Vinyl), web = is(Part.Web), white = is(Part.Snow), plate = is(Part.Plate), zinc = is(Part.Zinc);
  const y = at.y;
  const px = tsl.length(tsl.positionWorld.sub(tsl.cameraPosition)).mul(terrain.pixel).max(0.0004);
  const pinch = STRAPS.map((h) => fade(0.2, 0.02, abs(y.sub(h)))).reduce((a, b) => max(a, b)).mul(hide);
  const panel = floor(at.w), v = abs(fract(at.w).sub(0.5)).mul(2);
  const cover = vinyl(env, at.xy, pinch, y, panel.mul(0.37));
  const across = float(1).sub(v).mul(0.38);
  const stitch = fade(0.0035, 0.001, abs(across.sub(0.028))).mul(fade(0.2, 0.35, abs(fract(y.div(0.007)).sub(0.5)))).mul(fade(0.003, 0.001, px));
  const hem = fade(0.004, 0.0015, abs(across.sub(0.034))).mul(fade(0.006, 0.002, px));
  const deep = fade(0.03, 0.002, across);
  const pvc = cover.wear(cover.dye).mul(deep.mul(0.6).oneMinus()).mul(hem.mul(0.35).oneMinus());
  const twill = tsl.sin(at.x.mul(2400).add(y.mul(3100))).mul(fade(0.0014, 0.0005, px));
  const band = mix(vec3(0.052, 0.051, 0.05), vec3(0.15, 0.14, 0.125), cover.broad.g.mul(0.5).add(cover.fine.r.mul(0.5))).mul(twill.mul(0.3).add(1));
  const metal = mix(vec3(0.42, 0.42, 0.41), vec3(0.2, 0.1, 0.05), fade(0.5, 0.68, cover.fine.r.mul(0.7).add(cover.broad.g.mul(0.3))));
  const sign = texture(numbers(), at.xy).rgb;
  const grain = texture(env.noise, tsl.positionWorld.xz.add(tsl.positionWorld.y.mul(0.6)).div(0.7)).rg as N;
  const stuck = max(white, snagged(n, y, cover.broad, cover.fine).mul(hide.add(web.mul(0.3))));
  m.colorNode = mix(mix(pvc, vec3(0.3, 0.27, 0.24), stitch).mul(hide).add(band.mul(web)).add(metal.mul(zinc)).add(sign.mul(plate)), mix(SNOW.old, SNOW.fresh, grain.g), stuck);
  m.metalnessNode = zinc.mul(0.6);
  m.roughnessNode = mix(cover.rough.mul(hide).add(web.mul(0.85)).add(zinc.mul(0.5)).add(plate.mul(0.42)), 0.84, stuck);
  const open = deep.mul(hide).mul(0.6).oneMinus().mul(pinch.mul(0.25).oneMinus());
  m.aoNode = mix(open, rebound(open, float(0.9)), white);
  const east = normalize(cross(vec3(0, 1, 0.001), n)), north = cross(n, east);
  const powder = grain.sub(0.5).mul(0.35);
  const tilt = mix(cover.tilt.mul(hide).add(cover.fine.sub(0.5).mul(0.12).mul(plate.add(zinc))).add(vec2(0, twill.mul(0.15).mul(web))), powder, stuck);
  m.normalNode = tsl.transformNormalToView(normalize(n.add(east.mul(tilt.x)).add(north.mul(tilt.y)))).mul(tsl.faceDirection);
  return terrain.shade(m);
}
