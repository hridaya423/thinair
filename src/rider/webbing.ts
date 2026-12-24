import * as THREE from 'three/webgpu';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { saturate } from '../core/math';
import { tsl, type N } from '../core/tsl';
import { Rigid, Slid } from '../engine/motion';
import type { Environment } from '../world/env';
import type { Terrain } from '../world/terrain';
import type { Wing } from './wing';

const {
  abs, attribute, clamp, cos, cross, dot, float, floor, fract, fwidth, length, mix, mrt, mx_noise_float, normalize, positionGeometry, positionLocal, positionWorld, sin, smoothstep, step, transformNormalToView,
  uniform, uv, varying, vec2, vec3,
} = tsl;

export function sewn(at: N, base: N, half: N) {
  const x = at.x;
  const y = at.y;
  const footprint = length(fwidth(at));
  const fine = smoothstep(0.0013, 0.0005, footprint);
  const coarse = smoothstep(0.005, 0.0016, footprint);
  const column = floor(x.div(0.0024));
  const chevron = y.add(x.mul(column.mod(2).mul(2).sub(1)).mul(0.9)).div(0.0031);
  const rib = sin(chevron.mul(Math.PI * 2));
  const groove = sin(x.div(0.0024).mul(Math.PI * 2));
  const fuzz = mx_noise_float(vec2(x.mul(1400), y.mul(900)));
  const inset = half.sub(abs(x));
  const line = smoothstep(0.00075, 0.00025, abs(inset.sub(0.0022)));
  const dash = smoothstep(-0.35, 0.1, sin(y.mul(Math.PI * 2 / 0.0042)));
  const stitch = line.mul(dash).mul(coarse);
  const selvedge = smoothstep(0.0013, 0.0004, inset);
  const soil = mx_noise_float(vec2(x.mul(75), y.mul(34))).add(mx_noise_float(vec2(x.mul(260), y.mul(140))).mul(0.5));
  let albedo: N = base.mul(rib.mul(0.2).add(groove.mul(0.13)).add(fuzz.mul(0.24)).mul(fine).add(1));
  const rubbed = smoothstep(-0.05, -0.6, soil);
  albedo = albedo.mul(soil.mul(0.14).add(0.9)).mul(selvedge.mul(-0.22).add(1));
  albedo = mix(albedo, dot(albedo, vec3(0.3, 0.5, 0.2)).mul(0.8).add(0.06), rubbed.mul(smoothstep(0.006, 0.001, inset).mul(0.3).add(0.06)).add(selvedge.mul(fuzz.max(0)).mul(0.5)));
  albedo = mix(albedo, albedo.mul(0.45), smoothstep(0.18, 0.75, soil).mul(0.55));
  albedo = mix(albedo, base.mul(0.5).add(0.14), stitch);
  const relief = vec2(cos(x.div(0.0024).mul(Math.PI * 2)).mul(0.5), cos(chevron.mul(Math.PI * 2)).mul(0.48)).mul(fine)
    .add(vec2(inset.sub(0.0022).mul(550).mul(line).mul(x.sign().negate()), 0).mul(coarse));
  return { albedo, normal: vec3(relief.mul(0.5).add(0.5), 1), roughness: float(0.72).add(soil.mul(0.08)).sub(rubbed.mul(0.16)).sub(stitch.mul(0.2)) };
}

function tack(at: N, from: N, to: N, half: N) {
  const footprint = length(fwidth(at));
  const inside = step(from, at.y).mul(step(at.y, to)).mul(step(abs(at.x), half.sub(0.0016)));
  const zig = smoothstep(0.35, 0.75, sin(at.y.add(abs(fract(at.x.mul(260)).sub(0.5)).mul(0.0032)).mul(Math.PI * 2 / 0.0022)));
  return inside.mul(mix(float(0.6), zig, smoothstep(0.0016, 0.0006, footprint)));
}

export function steel(at: N) {
  const scratch = smoothstep(0.45, 0.85, mx_noise_float(vec3(at.x.mul(2400), at.y.mul(130), at.z.mul(2400))));
  const brush = mx_noise_float(vec3(at.x.mul(180), at.y.mul(1900), at.z.mul(350)));
  const forged = mx_noise_float(at.mul(330));
  const tarnish = smoothstep(-0.05, 0.55, mx_noise_float(at.mul(150).add(7)).add(forged.mul(0.45)));
  const bare = vec3(0.45, 0.44, 0.42).mul(forged.mul(0.3).add(brush.mul(0.18)).add(1));
  return {
    albedo: mix(bare, vec3(0.15, 0.125, 0.095), tarnish.mul(0.7)).add(scratch.mul(0.22)),
    roughness: clamp(float(0.34).add(tarnish.mul(0.24)).add(brush.mul(0.12)).add(forged.mul(0.1)).sub(scratch.mul(0.18)), 0.14, 0.8),
  };
}

const AROUND = 16;
const ALONG = 40;
const WIDE = 0.0205;
const THICK = 0.0032;

function band(strap: number, out: number[], coords: number[], sides: number[], index: number[]) {
  const base = out.length / 3;
  for (let i = 0; i <= ALONG; i++) {
    for (let k = 0; k <= AROUND; k++) {
      const a = (k / AROUND) * Math.PI * 2;
      const c = Math.cos(a);
      const s = Math.sin(a);
      const x = (Math.sign(c) * Math.abs(c) ** 0.45 * WIDE) / 2;
      const y = (Math.sign(s) * Math.abs(s) ** 0.7 * THICK) / 2;
      out.push(x, i / ALONG, y);
      coords.push(x, i / ALONG);
      sides.push(strap);
    }
  }
  for (let i = 0; i < ALONG; i++) {
    for (let k = 0; k < AROUND; k++) {
      const a = base + i * (AROUND + 1) + k;
      index.push(a, a + 1, a + AROUND + 1, a + 1, a + AROUND + 2, a + AROUND + 1);
    }
  }
}

function webbing() {
  const position: number[] = [];
  const coords: number[] = [];
  const strap: number[] = [];
  const index: number[] = [];
  band(0, position, coords, strap, index);
  band(1, position, coords, strap, index);
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(position, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(coords, 2));
  g.setAttribute('strap', new THREE.Float32BufferAttribute(strap, 1));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(new Float32Array(position.length).fill(0.577), 3));
  g.setIndex(index);
  return g;
}

export function maillon(scale = 1) {
  const oval = new THREE.CatmullRomCurve3(Array.from({ length: 16 }, (_, i) => {
    const a = (i / 16) * Math.PI * 2;
    return new THREE.Vector3(Math.cos(a) * 0.0075, Math.sin(a) * 0.0085 + Math.sign(Math.sin(a)) * 0.0045, 0).multiplyScalar(scale);
  }), true);
  const ring = new THREE.TubeGeometry(oval, 48, 0.0025 * scale, 10, true);
  const nut = new THREE.CylinderGeometry(0.0041 * scale, 0.0041 * scale, 0.011 * scale, 6, 1).translate(0.0075 * scale, 0, 0);
  const lip = new THREE.CylinderGeometry(0.0033 * scale, 0.0033 * scale, 0.0145 * scale, 12).translate(0.0075 * scale, 0, 0);
  return mergeGeometries([ring, nut, lip])!;
}

const LINK_GAP = 0.055;
export const EYE = { toggle: 0.196, riser: 0.0344 };

const CORD = [0.5, 0.11, 0.025];
const WHIP = [0.36, 0.2, 0.11];

export function eye() {
  const half = [[0.188, 0.0019], [0.179, 0.0039], [0.1735, 0.0036]];
  const path = [[EYE.toggle, 0], ...half, [0.1712, 0], ...half.map(([y, z]) => [y, -z]).reverse()];
  const cord = new THREE.TubeGeometry(new THREE.CatmullRomCurve3(path.map(([y, z]) => new THREE.Vector3(0, y, z)), true, 'centripetal'), 40, 0.00085, 7, true);
  const parts: [THREE.BufferGeometry, number[]][] = [
    [cord, CORD],
    [new THREE.CylinderGeometry(0.0017, 0.0019, 0.01, 10).translate(0, 0.192, 0), CORD],
    ...Array.from({ length: 5 }, (_, i): [THREE.BufferGeometry, number[]] => [new THREE.CylinderGeometry(0.00205, 0.00205, 0.0007, 10).translate(0, 0.1884 + i * 0.0018, 0), WHIP]),
  ];
  return mergeGeometries(parts.map(([g, colour]) => {
    const n = g.attributes.position.count;
    (g.attributes.uv.array as Float32Array).fill(0);
    g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(n * 3).map((_, i) => colour[i % 3]), 3));
    g.setAttribute('gloss', new THREE.BufferAttribute(new Float32Array(n * 2).map((_, i) => (i % 2 ? 0 : 0.7)), 2));
    return g;
  }))!;
}
const side = new THREE.Vector3();
const turned = new THREE.Vector3();
const facing = new THREE.Quaternion();
const down = new THREE.Matrix4();
const ACROSS = new THREE.Vector3(1, 0, 0);

export class Risers {
  readonly group = new THREE.Group();
  readonly eye = new THREE.Vector3();
  private readonly low = [0, 1].map(() => uniform(new THREE.Vector3()));
  private readonly front = [0, 1].map(() => uniform(new THREE.Vector3()));
  private readonly links = [0, 1].map(() => new THREE.Vector3());
  private readonly near = [0, 1].map(() => new THREE.Vector3());
  private readonly slid = [0, 1].map(() => ({ low: new Slid(), front: new Slid() }));
  private readonly load = uniform(1);
  private readonly speed = uniform(0);
  private readonly clock = uniform(0);
  private readonly motion: Rigid;

  constructor(env: Environment, terrain: Terrain, private readonly wing: Wing) {
    this.motion = new Rigid(this.group);
    const shape = webbing();
    for (let i = 0; i < 2; i++) {
      const m = new THREE.MeshStandardNodeMaterial() as N;
      this.strap(m, i ? 1 : -1, this.low[i], this.front[i]);
      m.envNode = env.mirror;
      m.mrtNode = mrt({ motion: this.motion.motion(positionWorld, positionLocal.add(mix(this.slid[i].low.by, this.slid[i].front.by, positionGeometry.y))) });
      terrain.shade(m);
      const mesh = new THREE.Mesh(shape, m);
      mesh.frustumCulled = false;
      mesh.castShadow = mesh.receiveShadow = true;
      this.group.add(mesh);
    }
    const metal = new THREE.MeshStandardNodeMaterial({ metalness: 1 }) as N;
    const s = steel(positionGeometry);
    metal.colorNode = s.albedo;
    metal.roughnessNode = s.roughness;
    metal.envNode = env.mirror;
    const hung = this.slid.map(({ front }) => mrt({ motion: this.motion.motion(positionWorld, positionLocal.add(front.by)) }));
    const link = maillon();
    const loop = eye().translate(0, EYE.riser - EYE.toggle, 0);
    const loops = mergeGeometries([loop, loop.clone().translate(0, -0.006, LINK_GAP)])!;
    for (let i = 0; i < 2; i++) {
      const m = new THREE.MeshStandardNodeMaterial({ roughness: 0.7, vertexColors: true }) as N;
      m.envNode = env.mirror;
      m.mrtNode = hung[i];
      m.positionNode = positionLocal.add(this.front[i]);
      terrain.shade(m);
      const mesh = new THREE.Mesh(loops, m);
      mesh.frustumCulled = false;
      this.group.add(mesh);
    }
    for (let i = 0; i < 2; i++) {
      for (let k = 0; k < 2; k++) {
        const m = metal.clone() as N;
        m.colorNode = metal.colorNode;
        m.roughnessNode = metal.roughnessNode;
        m.envNode = env.mirror;
        m.mrtNode = hung[i];
        m.positionNode = positionLocal.add(this.front[i]).add(vec3(0, -k * 0.006, k * LINK_GAP));
        terrain.shade(m);
        const mesh = new THREE.Mesh(link.clone().rotateY((i ? -1 : 1) * 0.7), m);
        mesh.frustumCulled = false;
        mesh.castShadow = true;
        this.group.add(mesh);
      }
    }
  }

  private strap(m: N, side: number, low: N, high: N) {
    const g = positionGeometry;
    const t = g.y;
    const rear = attribute('strap', 'float');
    const top = high.add(vec3(0, rear.mul(-0.006).sub(0.013), rear.mul(LINK_GAP)));
    const at = (k: N) => {
      const bow = sin(k.mul(Math.PI));
      const slack = float(1.15).sub(this.load).clamp(0, 1);
      const sag = rear.mul(0.022).add(0.006).add(slack.mul(0.05));
      const beat = sin(this.clock.mul(3.1).add(rear.mul(1.7)).add(side)).mul(sin(this.clock.mul(1.93).add(side * 2))).mul(0.5).add(0.6);
      const buzz = sin(k.mul(11).add(this.clock.mul(47)).add(rear.mul(2.1).add(side))).add(sin(k.mul(17).sub(this.clock.mul(rear.mul(7).add(63 + side * 4)))).mul(0.6))
        .mul(this.speed).mul(beat).mul(slack.mul(0.004).add(rear.mul(0.0012)).add(0.0011));
      return mix(low, top, k).add(vec3(buzz.mul(bow).mul(side), sag.mul(bow).mul(-0.5), sag.mul(bow)));
    };
    const tangent = normalize(at(t.add(0.02)).sub(at(t.sub(0.02))));
    const lane = normalize(cross(tangent, vec3(side * -0.5, 0, 1)));
    const face = normalize(cross(lane, tangent));
    const twist = sin(t.mul(Math.PI)).mul(0.22).mul(side).add(t.sub(0.5).mul(0.18));
    const x = lane.mul(cos(twist)).add(face.mul(sin(twist)));
    const z = face.mul(cos(twist)).sub(lane.mul(sin(twist)));
    const fork = smoothstep(0.3, 0.55, t).oneMinus().mul(rear.sub(0.5)).mul(0.0026);
    m.positionNode = at(t).add(x.mul(g.x)).add(z.mul(g.z.add(fork)));
    const round = varying(x.mul(g.x.mul(g.x.mul(g.x)).mul(1 / (WIDE / 2) ** 3)).add(z.mul(g.z.mul(2 / THICK))));
    m.normalNode = transformNormalToView(normalize(round));
    const along = uv().y.mul(length(high.sub(low)));
    const span = length(high.sub(low));
    const coords = vec2(uv().x, along);
    const cloth = sewn(coords, this.wing.kit.panel, float(WIDE / 2));
    const red = step(span.sub(0.17), along).mul(step(along, span.sub(0.05)));
    const patch = sewn(coords, this.wing.kit.trim, float(WIDE / 2));
    let albedo: N = mix(cloth.albedo, patch.albedo, red);
    const thread = vec3(0.42, 0.4, 0.34);
    const half = float(WIDE / 2);
    for (const [from, to] of [[0.018, 0.03], [0.106, 0.115], [0.04, 0.047]] as const) albedo = mix(albedo, thread, tack(coords, span.sub(from === 0.018 ? 0.033 : to), span.sub(from === 0.018 ? 0.022 : from), half).mul(0.85));
    albedo = mix(albedo, albedo.mul(0.62), smoothstep(0.09, 0.0, abs(along.sub(span.mul(0.45)))).mul(mx_noise_float(coords.mul(vec2(120, 45))).mul(0.5).add(0.5)));
    m.colorNode = albedo;
    m.roughnessNode = cloth.roughness;
    m.metalnessNode = float(0);
  }

  follow(body: THREE.Object3D, wing: Wing) {
    this.group.children[0].renderOrder = -10;
    this.group.children[0].onBeforeRender = (_r, _s, camera) => {
      const eyes = camera as THREE.PerspectiveCamera;
      if (!eyes.isPerspectiveCamera || eyes.parent?.type === 'CubeCamera') return;
      const outside = turned.copy(this.eye).applyMatrix4(body.matrixWorld).distanceTo(camera.position) > 1;
      for (let i = 0; i < 2; i++) {
        const low = this.low[i].value as THREE.Vector3;
        if (outside) {
          low.set(this.eye.x + (i ? 0.17 : -0.17), this.eye.y - 0.38, this.eye.z + 0.2);
          (this.front[i].value as THREE.Vector3).set(this.eye.x + (i ? 0.25 : -0.25), this.eye.y + 0.16, this.eye.z - 0.1);
        } else {
          low.copy(this.near[i]);
          this.front[i].value.copy(this.links[i]);
        }
      }
      body.getWorldQuaternion(facing).invert();
      side.set(1, 0, 0).applyQuaternion(camera.quaternion).applyQuaternion(facing);
      this.group.quaternion.setFromUnitVectors(ACROSS, outside ? ACROSS : side);
      this.group.position.copy(this.eye).sub(turned.copy(this.eye).applyQuaternion(this.group.quaternion));
      this.group.updateMatrixWorld(true);
      down.copy(wing.group.matrixWorld).invert().multiply(this.group.matrixWorld);
      for (let i = 0; i < 2; i++) {
        const at = this.front[i].value;
        wing.held[i].value.set(at.x, at.y + EYE.riser, at.z).applyMatrix4(down);
        wing.held[i + 4].value.set(at.x, at.y + EYE.riser - 0.006, at.z + LINK_GAP).applyMatrix4(down);
        this.slid[i].low.advance(this.low[i].value);
        this.slid[i].front.advance(this.front[i].value);
      }
      wing.track();
    };
  }

  set(i: 0 | 1, shoulder: THREE.Vector3, link: THREE.Vector3) {
    this.near[i].copy(shoulder);
    this.links[i].copy(link);
    this.front[i].value.copy(link);
  }

  update(dt: number, load: number, speed: number) {
    this.load.value = load;
    this.speed.value = saturate(speed / 35);
    this.clock.value = this.clock.value + dt;
    this.motion.advance();
  }

  snap() {
    this.motion.snap();
  }
}
