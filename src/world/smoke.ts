import * as THREE from 'three/webgpu';
import { tsl, type N } from '../core/tsl';
import { livery, palette } from '../rider/kit';
import type { Environment } from './env';
import type { Terrain } from './terrain';

const {
  attribute, cameraPosition, cameraProjectionMatrix, cameraViewMatrix, clamp, cos, dot, exp, float, Fn, instanceIndex, length, max, min, mix, normalize,
  positionGeometry, pow, screenUV, sin, smoothstep, step, texture, uniform, varying, vec2, vec3, vec4, viewportSize,
} = tsl;

const COUNT = 420;
const LIFE = 3.2;
const EVERY = 0.4;
const FAST = 5;
const PULL = 0.38;

export class Smoke {
  readonly mesh: THREE.Mesh;
  private readonly now = uniform(0);
  private readonly place = new THREE.InstancedBufferAttribute(new Float32Array(COUNT * 4).fill(-1e3), 4);
  private readonly push = new THREE.InstancedBufferAttribute(new Float32Array(COUNT * 4), 4);
  private readonly last = new THREE.Vector3();
  private head = 0;
  private owed = 0;
  private lit = false;

  constructor(env: Environment, terrain: Terrain, depth: N) {
    const m = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, depthTest: false });
    m.fog = false;
    const place = attribute('place', 'vec4') as N;
    const push = attribute('push', 'vec4') as N;
    const corner = varying(positionGeometry.xy);
    const body = varying(vec4(0));
    const tone = varying(vec3(0));
    const veil = varying(vec3(0));
    const toward = varying(vec2(0));
    const old = varying(float(0));
    m.vertexNode = Fn(() => {
      const seed = tsl.hash(instanceIndex);
      const other = tsl.fract(seed.mul(57.31));
      const age = this.now.sub(place.w);
      const u = age.div(LIFE);
      const roll = place.w.mul(24).add(age.mul(4.8)).add(sin(place.w.mul(9)).mul(1.6));
      const sidewind = normalize(vec3(push.z, 0, push.x.negate()).add(1e-5));
      const curl = sidewind.mul(sin(roll)).add(vec3(0, cos(roll).mul(0.78), 0));
      const gone = exp(age.mul(-5.4)).oneMinus().div(5.4);
      const drift = age.sub(gone);
      const spread = pow(clamp(u, 0, 1), 0.66);
      const jitter = vec3(other, tsl.fract(other.mul(17.3)), tsl.fract(other.mul(43.7))).sub(0.5);
      const belt = place.xyz.sub(push.xyz.mul(0.006 / PULL)).sub(sidewind.mul(0.23)).add(vec3(0, 0.64, 0));
      const p = belt.add(push.xyz.mul(gone)).add(vec3(1.45, 0.62, 0.88).mul(drift)).sub(sidewind.mul(gone).mul(8.4)).add(curl.mul(spread).mul(1.17)).add(jitter.mul(spread).mul(1.25)).toVar();
      const actual = spread.mul(1.46).add(0.094).mul(other.mul(0.56).add(0.81)).mul(sin(place.w.mul(17)).mul(0.18).add(1));
      p.y.assign(max(p.y, terrain.quickHeight(p.xz).add(actual.mul(0.54))));
      const centre = cameraViewMatrix.mul(vec4(p, 1)).xyz;
      const d = max(centre.z.negate(), 0.05);
      const flat = centre.xy.div(d);
      const ahead = cameraViewMatrix.mul(vec4(p.add(normalize(push.xyz.add(1e-4)).mul(0.5)), 1)).xyz;
      const run = ahead.xy.div(max(ahead.z.negate(), 0.05)).sub(flat);
      const l = min(length(run), 0.4);
      const dir = normalize(run.add(vec2(1e-6, 0)));
      const side = vec2(dir.y.negate(), dir.x);
      const pixel = float(2).div(cameraProjectionMatrix.element(1).y).div(viewportSize.y).abs();
      const radius = max(actual.div(d), pixel.mul(0.8));
      const shown = step(0, u).mul(step(u, 1)).mul(step(0.95, d));
      const turn = seed.mul(6.2832).add(age.mul(other.sub(0.5)).mul(5));
      const c = positionGeometry.xy;
      const spot = flat.add(dir.mul(c.x.mul(radius.add(l.mul(0.6))))).add(side.mul(c.y.mul(radius)));
      const alignment = dot(normalize(push.xyz.add(1e-4)), normalize(p.sub(cameraPosition))).abs();
      const scatter = smoothstep(0.997, 0.71, alignment).mul(0.89).add(0.11);
      const thick = float(0.54).div(actual.mul(actual).mul(7.1).add(0.82)).mul(actual.div(d).div(radius)).mul(smoothstep(0.98, 0.19, u)).mul(smoothstep(2, 6, d)).mul(scatter);
      body.assign(vec4(thick, seed, centre.z, actual));
      old.assign(clamp(u, 0, 1));
      const sun = env.sunDir;
      const mu = dot(normalize(p.sub(cameraPosition)), sun);
      const forward = float(0.42).div(pow(float(1.36).sub(mu.mul(1.2)), 1.5));
      tone.assign(env.sunColor.mul(terrain.sunlit(p)).mul(forward.mul(0.1).add(0.2)));
      veil.assign(mix(palette(push.w).trim, vec3(0.64, 0.68, 0.71), spread.mul(0.51).add(0.17)));
      const s = cameraViewMatrix.mul(vec4(sun, 0)).xy;
      const across = vec2(dot(s, dir), dot(s, side));
      toward.assign(across);
      corner.assign(vec2(c.x.mul(cos(turn)).sub(c.y.mul(sin(turn))), c.x.mul(sin(turn)).add(c.y.mul(cos(turn)))));
      return cameraProjectionMatrix.mul(vec4(spot.mul(d).mul(shown), centre.z, 1));
    })();
    const plain = varying(positionGeometry.xy);
    m.colorNode = Fn(() => {
      const shift = vec2(body.y, tsl.fract(body.y.mul(31.7)));
      const wisps = (q: N, fine: boolean) => {
        const grain = corner.add(q).mul(body.w.mul(0.053).add(0.059)).add(shift).add(old.mul(0.055));
        const coarse = (texture(env.noise, grain).level(0) as N).r;
        const detail = fine ? (texture(env.noise, grain.mul(2.7).add(shift.yx)).level(0) as N).g : float(0.5);
        const at = plain.add(q);
        return smoothstep(old.mul(0.2).add(0.48), old.mul(0.12).add(1.08), coarse.mul(0.92).add(detail.mul(0.41)).add(dot(at, at).oneMinus().mul(0.31))).mul(smoothstep(1, 0.08, dot(plain, plain)));
      };
      const dense = wisps(vec2(0), true);
      const shade = exp(wisps(toward.mul(0.4), false).mul(-0.97));
      const front = smoothstep(0, 1.6, body.z.sub(depth.sample(screenUV).r));
      const alpha = exp(dense.mul(body.x).mul(-2.65)).oneMinus().mul(front);
      const colour = mix(veil, veil.mul(veil).mul(1.4), shade.oneMinus().mul(0.5));
      return vec4(colour.mul(tone.mul(shade.mul(0.95).add(0.28)).add(env.ambientUp.mul(0.85))), alpha);
    })();
    const g = new THREE.InstancedBufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]), 3));
    g.setIndex([0, 1, 2, 0, 2, 3]);
    g.instanceCount = COUNT;
    this.place.setUsage(THREE.DynamicDrawUsage);
    this.push.setUsage(THREE.DynamicDrawUsage);
    g.setAttribute('place', this.place);
    g.setAttribute('push', this.push);
    this.mesh = new THREE.Mesh(g, m);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 2;
  }

  clear() {
    this.place.array.fill(-1e3);
    this.place.needsUpdate = true;
    this.lit = false;
  }

  update(now: number) {
    this.now.value = now;
  }

  stop() {
    this.lit = false;
  }

  leave(bib: number, at: THREE.Vector3, vel: THREE.Vector3, now: number, dt: number) {
    dt = Math.min(0.05, Math.max(0, dt));
    const speed = vel.length();
    if (speed < FAST) return this.stop();
    const { last } = this;
    if (!this.lit) {
      this.lit = true;
      this.owed = 0;
      last.copy(at);
      return;
    }
    const covered = last.distanceTo(at);
    if (covered > Math.max(5, speed * dt * 3)) {
      this.owed = 0;
      last.copy(at);
      return;
    }
    const from = -this.owed;
    this.owed += covered;
    const { place, push } = this;
    const code = livery(bib);
    let along = from;
    while (this.owed >= EVERY) {
      this.owed -= EVERY;
      along += EVERY;
      const k = covered > 0 ? along / covered : 1;
      const i = this.head;
      this.head = (i + 1) % COUNT;
      place.setXYZW(i, last.x + (at.x - last.x) * k, last.y + (at.y - last.y) * k, last.z + (at.z - last.z) * k, now - dt * (1 - k));
      push.setXYZW(i, vel.x * PULL, vel.y * PULL, vel.z * PULL, code);
    }
    place.setXYZW(this.head, at.x, at.y, at.z, now);
    push.setXYZW(this.head, vel.x * PULL, vel.y * PULL, vel.z * PULL, code);
    place.needsUpdate = push.needsUpdate = true;
    last.copy(at);
  }
}
