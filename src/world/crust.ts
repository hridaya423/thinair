import * as THREE from 'three/webgpu';
import { clamp, mulberry, noise1, TAU } from '../core/math';
import { rebound, tsl, type N } from '../core/tsl';
import type { Flight } from '../rider/flight';
import type { Environment } from './env';
import type { Terrain } from './terrain';
import { LIPS } from './track';

const { attribute, cameraWorldMatrix, length, normalize, positionGeometry, positionWorld, smoothstep, texture, transformNormalToView, uniform, varying, vec2, vec3, vec4 } = tsl;
const streets = LIPS.filter(({ s }) => s >= 3142 && s <= 3410);
const STEP = 0.065;
const SPAN = 12;
const ROWS = Math.ceil((SPAN + 0.25) / STEP) + 1;

function pattern() {
  const random = mulberry(387);
  const offsets: number[] = [];
  const faces: number[] = [];
  const shape: number[] = [];
  const ends: number[] = [];
  let prior = -1;
  let fork = 6, plate = 12;
  for (let i = 0; i < ROWS; i++) {
    const point = (x: number, y: number, z: number, shade: number, lift = 0, tilt = 0) => {
      offsets.push(x, y, z);
      shape.push(shade, i, lift, tilt);
      return offsets.length / 3 - 1;
    };
    const jag = noise1(i * 0.23, 73) * 0.052 + noise1(i * 0.056, 8) * 0.135 + (random() - 0.5) * 0.026;
    const w = 0.005 + (0.5 + 0.5 * noise1(i * 0.29, 17)) * 0.015;
    const height = 0.009 + random() * 0.011;
    const k = point(jag - w * 1.3, 0.007, 0, 0.84);
    point(jag - w, 0.009, 0, 0.1);
    point(jag + w, 0.009, 0, 0.035);
    point(jag + w + 0.004, 0.009, 0, 1.24, height);
    point(jag + w + 0.018, 0.006, 0, 0.94);
    if (prior >= 0) for (let j = 0; j < 4; j++) {
      faces.push(prior + j, k + j, k + j + 1, prior + j, k + j + 1, prior + j + 1);
    }
    prior = k;
    if (i === fork) {
      const side = random() > 0.35 ? 1 : -1;
      const size = 0.13 + random() * 0.32;
      const rake = random() * 0.8 - 0.3;
      for (let j = 0; j <= 7; j++) {
        const t = j / 7;
        const x = jag + side * size * t;
        const z = size * t * rake + (random() - 0.5) * t * 0.045;
        const a = point(x, 0.009, z, 0.09);
        point(x, 0.01, z + (1 - t) * 0.017, 0.19);
        if (j) faces.push(a - 2, a - 1, a, a, a - 1, a + 1);
      }
      fork += 8 + Math.floor(random() * 16);
    }
    if (i === plate) {
      const radius = 0.032 + random() * 0.093;
      const angle = random() * TAU;
      const thick = 0.02 + random() * 0.018;
      const tilt = random() * 0.55 - 0.275;
      const centre = point(jag + radius + w, 0.006, 0, 1, thick + radius * 0.18, tilt);
      const n = 12;
      for (let j = 0; j < n; j++) {
        const a = angle + (j + random() * 0.42) * TAU / n;
        const r = radius * (0.54 + random() * 0.53);
        const dx = Math.cos(a) * r, dz = Math.sin(a) * r;
        const x = jag + radius + w + dx;
        const top = thick + radius * 0.18 + dx * tilt + dz * Math.cos(angle) * 0.16;
        const b = point(x, 0.006, dz, 0.16);
        point(x, 0.006, dz, 0.46, top - 0.008, tilt);
        point(x - dx * 0.14, 0.006, dz * 0.86, 0.84 + random() * 0.22, top, tilt);
        const c = j === n - 1 ? centre + 1 : b + 3;
        faces.push(b, c, b + 1, b + 1, c, c + 1, b + 1, c + 1, c + 2, b + 1, c + 2, b + 2, centre, b + 2, c + 2);
      }
      plate += 6 + Math.floor(random() * 15);
    }
    for (let j = 0; j < 2; j++) {
      const r = 0.003 + random() ** 2 * 0.018;
      const x = jag + (random() - 0.46) * (0.045 + random() * 0.15);
      const z = random() * STEP;
      const a = point(x - r, 0.007, z, 0.22);
      point(x + r, 0.006, z, 0.46);
      point(x, 0.006, z + r * 1.6, 0.95);
      point(x + r * 0.3, 0.008, z + r * 0.3, 1.22, r * 1.2);
      faces.push(a, a + 1, a + 3, a + 3, a + 1, a + 2, a + 2, a, a + 3);
    }
    ends.push(offsets.length, faces.length);
  }
  return { offsets: new Float32Array(offsets), faces, shape, ends };
}

export class Crust {
  readonly mesh: THREE.Mesh;
  tearing = false;
  side = 1;
  private lip = 0;
  private count = 0;
  private end = 0;
  private readonly cut = pattern();
  private readonly points = new THREE.BufferAttribute(new Float32Array(this.cut.offsets.length), 3).setUsage(THREE.DynamicDrawUsage);
  private readonly tip = uniform(new THREE.Vector3());
  private readonly puff: THREE.Mesh;

  constructor(env: Environment, terrain: Terrain) {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', this.points);
    geo.setAttribute('flake', new THREE.Float32BufferAttribute(this.cut.shape, 4));
    geo.setIndex(this.cut.faces);
    const snow = terrain.core.material as THREE.MeshStandardNodeMaterial;
    const mat = snow.clone();
    mat.side = THREE.DoubleSide;
    (mat as N).setupLightingModel = (snow as N).setupLightingModel;
    const p = positionGeometry;
    const shape = attribute('flake', 'vec4');
    const open = smoothstep(0, 10, this.tip.z.sub(shape.y));
    mat.positionNode = vec3(p.x, terrain.surface(p.xz).add(p.y).add(shape.z.mul(open)), p.z);
    const grit = texture(env.noise, positionWorld.xz.mul(4.7)).r.sub(0.5);
    const light = varying(shape.x).mul(grit.mul(0.61).add(1)).clamp(0, 1);
    mat.aoNode = (snow.aoNode as N).mul(rebound(light, tsl.float(0.9)));
    terrain.shade(mat);
    const sunlit = (mat as N).sunlightNode;
    (mat as N).sunlightNode = tsl.Fn(([shadow]: N[]) => sunlit(shadow).mul(smoothstep(0.1, 0.8, light)));
    mat.normalNode = normalize((snow.normalNode as N).add(transformNormalToView(vec3(1, 0, 0)).mul(varying(shape.w.mul(open)))));
    this.mesh = new THREE.Mesh(geo, mat);
    this.mesh.receiveShadow = true;
    this.mesh.frustumCulled = this.mesh.visible = false;
    const dust = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false });
    const xy = p.xy;
    const base = vec3(this.tip.x, terrain.surface(this.tip.xy).add(0.04), this.tip.y);
    dust.positionNode = base.add(cameraWorldMatrix.mul(vec4(xy, 0, 0)).xyz);
    const uv = varying(xy);
    const noise = texture(env.noise, uv.mul(0.96).add(this.tip.xy.mul(0.31))).rg;
    const edge = length(uv.mul(vec2(1, 1.34))).add(noise.x.sub(0.5).mul(0.13));
    dust.colorNode = vec4(env.ambientHere.div(Math.PI).add(env.sunColor.div(Math.PI * 4)).mul(0.9), smoothstep(0.23, 0, edge).mul(noise.y).mul(0.92));
    this.puff = new THREE.Mesh(new THREE.PlaneGeometry(0.53, 0.41), dust);
    this.puff.frustumCulled = false;
    this.mesh.add(this.puff);
  }

  reset() {
    this.mesh.visible = this.tearing = false;
    this.count = this.lip = this.end = 0;
  }

  update(dt: number, f: Flight, s: number, held: boolean) {
    const step = clamp(dt, 0, 0.05);
    if (!step) return;
    this.tearing = this.puff.visible = false;
    if (this.lip && (s > this.end + 0.8 || s < this.lip - SPAN - 1)) this.reset();
    if (!held || f.mode !== 'snow' || f.charge <= 0.05) return;
    if (!this.lip) {
      for (let i = 0; i < streets.length; i++) {
        const lip = streets[i].s;
        if (s >= lip - SPAN && s < lip - 0.5) this.lip = lip;
      }
      if (!this.lip) return;
      this.side = f.bank > 0 ? -1 : 1;
      this.end = s - 0.25;
    }
    if (this.end >= this.lip) return;
    const ahead = Math.min(this.lip, s + 2.05 + 1.8 * f.charge, this.end + step * 112);
    this.tearing = this.puff.visible = ahead > this.end;
    const dx = Math.cos(f.heading), dz = Math.sin(f.heading);
    const { offsets, ends } = this.cut;
    const p = this.points.array;
    const from = this.count ? ends[this.count * 2 - 2] : 0;
    let cursor = from;
    while (this.end < ahead && (ahead === this.lip || this.end + STEP <= ahead) && this.count < ROWS) {
      this.end = Math.min(this.end + STEP, ahead);
      const d = this.end - s;
      const out = 0.39 + 0.065 * Math.max(0, d);
      const stop = ends[this.count++ * 2];
      this.tip.value.set(f.pos.x + dz * d + dx * (out + offsets[cursor]) * this.side, f.pos.z - dx * d + dz * (out + offsets[cursor]) * this.side, this.count);
      for (; cursor < stop; cursor += 3) {
        const across = (out + offsets[cursor]) * this.side;
        const along = d + offsets[cursor + 2];
        p[cursor] = f.pos.x + dx * across + dz * along;
        p[cursor + 1] = offsets[cursor + 1];
        p[cursor + 2] = f.pos.z + dz * across - dx * along;
      }
    }
    if (cursor === from) return;
    this.mesh.geometry.setDrawRange(0, ends[this.count * 2 - 1]);
    this.points.needsUpdate = true;
    this.mesh.visible = true;
  }
}
