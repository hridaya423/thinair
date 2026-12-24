import * as THREE from 'three/webgpu';
import { damp } from '../core/math';
import { Caster, Shade } from './caster';
import { tsl, type N } from '../core/tsl';
import type { Environment } from './env';
import type { Terrain } from './terrain';

const {
  cameraPosition, cameraProjectionMatrix, cameraViewMatrix, clamp, cos, dot, exp, float, Fn, If, instancedArray, instanceIndex, int, length, max, min, mix,
  normalize, positionGeometry, pow, screenUV, select, sin, smoothstep, step, texture, uint, uniform, uniformArray, varying, vec2, vec3, vec4, viewportSize,
} = tsl;

export const EMITTERS = 7;
export const LANDING = 4;
export const WALL = 5;
export const SHED = 6;
const MIST = 0.018;
const skyFill = (env: Environment) => mix(env.ambientHere, vec3(dot(env.ambientHere, vec3(0.21, 0.72, 0.07))), 0.63);

export interface Burst {
  x: number; y: number; z: number;
  keep: number;
  vx: number; vy: number; vz: number;
  dx: number; dy: number; dz: number;
  spread: number;
  size: number;
  ahead: number;
  lift: number;
  puffs: number;
  body: number;
}

type Emitters = Record<'at' | 'from' | 'push' | 'form' | 'drive', N>;
type Face = Record<'corner' | 'shape' | 'z' | 'tint' | 'sky' | 'sunward', N>;

const quads = () => Array.from({ length: EMITTERS }, () => new THREE.Vector4());

export class Spray {
  readonly mesh: THREE.Mesh;
  private readonly at = quads();
  private readonly from = quads();
  private readonly push = quads();
  private readonly form = quads();
  private readonly drive = quads();
  private readonly dt = uniform(0);
  private readonly lapse = uniform(1 / 60);
  private readonly head = uniform(0);
  private readonly round = uniform(0, 'uint');
  private readonly total = uniform(0);
  private readonly wind = uniform(new THREE.Vector3());
  private readonly past = uniform(new THREE.Matrix4());
  private readonly now = new THREE.Matrix4();
  private readonly shutter = uniform(0);
  held = 0;
  private readonly shade: Shade;
  private readonly bulk = uniform(0);
  private readonly cuts = quads();
  private readonly clear = uniform(0);
  private resetPending = false;
  private firstView = true;
  readonly step: N;
  private readonly owed = new Float32Array(EMITTERS);
  private readonly open = new Uint8Array(EMITTERS);
  private cursor = 0;
  private queued = 0;
  private thrown = 0;

  constructor(private readonly count: number, rich: boolean, env: Environment, terrain: Terrain, depth: N) {
    this.shade = new Shade(env, terrain, new Caster(), new Caster(1, 0.35));
    const place = instancedArray(count, 'vec4');
    const speed = instancedArray(count, 'vec4');
    const [at, from, push, form, drive] = [this.at, this.from, this.push, this.form, this.drive].map((list) => uniformArray(list, 'vec4'));
    this.step = this.simulate(place, speed, { at, from, push, form, drive }, env, terrain);
    const g = new THREE.InstancedBufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]), 3));
    g.setIndex([0, 1, 2, 0, 2, 3]);
    g.instanceCount = count;
    this.mesh = new THREE.Mesh(g, this.grains(place.toAttribute(), speed.toAttribute(), env, terrain, depth));
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 2;
    if (rich || count >= 14000) this.mesh.add(this.footprints(g, place, speed, env, terrain, depth));
    this.mesh.add(this.lip(g, at, env, terrain, depth));
    this.mesh.onBeforeRender = (_renderer, _scene, camera) => {
      this.shade.follow();
      if (!this.dt.value) return;
      this.past.value.copy(this.firstView ? camera.matrixWorldInverse : this.now);
      this.firstView = false;
      this.now.copy(camera.matrixWorldInverse);
    };
  }

  private chance(k: number) {
    return tsl.hash(instanceIndex.mul(uint(16)).add(uint(k)).add(this.round.mul(uint(7919))));
  }

  private mass(size: N) {
    return float(0.0017).mul(this.bulk.mul(4.6).add(1)).div(size.mul(size).add(0.0022)).min(1.3);
  }

  private simulate(place: N, speed: N, emitters: Emitters, env: Environment, terrain: Terrain) {
    return Fn(() => {
      const p = place.element(instanceIndex);
      const v = speed.element(instanceIndex);
      const slot = float(instanceIndex).sub(this.head).add(this.count).mod(this.count);
      If(slot.lessThan(this.total), () => this.spawn(p, v, slot, emitters, env, terrain)).ElseIf(this.clear.greaterThan(0), () => {
        p.assign(vec4(0));
        v.assign(vec4(0));
      }).ElseIf(p.w.greaterThan(0), () => this.fly(p, v, terrain));
    })().compute(this.count);
  }

  private spawn(p: N, v: N, slot: N, { at, from, push, form, drive }: Emitters, env: Environment, terrain: Terrain) {
    const e = int(0).toVar();
    for (let i = 1; i < EMITTERS; i++) If(slot.greaterThanEqual(at.element(int(i)).w), () => { e.assign(int(i)); });
    const f = form.element(e);
    const o = push.element(e);
    const d = drive.element(e);
    const ring = select(e.equal(int(LANDING)), 1, 0);
    const along = this.chance(1);
    const angle = this.chance(2).mul(6.2832);
    const around = vec3(cos(angle), 0, sin(angle));
    const axis = normalize(d.xyz.add(1e-5));
    const edge = mix(from.element(e).xyz, at.element(e).xyz, along).add(axis.mul(mix(f.y, f.y.sub(1.1), this.chance(3).pow(0.7)).mul(ring.oneMinus()))).add(around.mul(ring.mul(this.chance(3)).mul(0.5)));
    const sheet = this.clumps(mix(edge.xz, vec2(angle.mul(0.5), this.head.mul(0.013)), ring), env);
    const packed = (texture(terrain.ground, edge.xz.add(2048).div(4096)).depth(0).level(0) as N).g;
    const puff = step(this.chance(6), f.w.mul(mix(1.9, 1.3, packed)));
    const out = this.launch({ f, o, d, ring, around, sheet, puff });
    const start = edge.add(out.mul(along.oneMinus().mul(this.dt)));
    p.assign(vec4(start.x, max(start.y, terrain.quickHeight(start.xz).add(0.012)), start.z, step(this.chance(13), sheet.mul(0.85).add(mix(0.22, 0.03, this.bulk)))));
    v.assign(vec4(out, this.grainSize(e, f, packed, puff)));
  }

  private clumps(grid: N, env: Environment) {
    const wave = (texture(env.noise, grid.div(2.9)).level(0) as N).r.mul(0.72).add((texture(env.noise, grid.div(1.7)).level(2) as N).g.mul(0.28));
    return smoothstep(0.36, 0.64, wave);
  }

  private launch({ f, o, d, ring, around, sheet, puff }: Record<string, N>) {
    const loose = normalize(vec3(this.chance(4), this.chance(5), this.chance(7)).sub(0.5)).mul(this.chance(8));
    const thrown = mix(0.3, 1.2, sheet).mul(this.chance(9).mul(0.55).add(0.6));
    const carry = mix(this.chance(10).mul(0.39).add(0.84).mul(puff.mul(-0.17).add(1)), mix(0.33, 1.23, this.chance(10)).mul(puff.mul(-0.28).add(1)), ring);
    const rake = o.xyz.mul(vec3(1.2, 0.74, 1.2));
    const fan = ring.mul(step(this.chance(14), 0.59));
    const skirt = d.xyz.mul(this.chance(10).mul(0.16).add(0.68)).add(around.mul(length(o.xz)).mul(this.chance(9).mul(0.34).add(0.88))).add(vec3(0, o.y.mul(this.chance(11).mul(0.34).add(0.22)), 0));
    const jet = d.xyz.mul(d.w.min(0.99)).mul(carry)
      .add(mix(rake.mul(thrown), around.mul(length(o.xz)).add(vec3(0, o.y, 0)).mul(thrown.mul(0.41).add(0.67)), ring))
      .add(loose.mul(o.w).mul(mix(1, 0.55, puff)))
      .add(vec3(0, this.chance(11).mul(this.chance(11)).mul(sheet.mul(0.8).add(0.2)).mul(f.z), 0));
    return mix(jet, skirt, fan);
  }

  private grainSize(e: N, f: N, packed: N, puff: N) {
    const chip = min(pow(this.chance(12).add(0.0006), -0.6).mul(mix(0.0013, 0.00105, packed)).mul(max(f.x, 1)), f.x.mul(0.007).min(0.015));
    const crumb = select(e.lessThan(int(LANDING)), chip.mul(this.chance(14).pow(6).mul(1.6).add(1)).min(0.017), chip);
    return mix(crumb, this.chance(12).mul(this.chance(12)).mul(0.075).add(0.02).mul(f.x), puff);
  }

  private fly(p: N, v: N, terrain: Terrain) {
    const soft = step(MIST, v.w);
    const age = p.w.oneMinus();
    const swirl = vec3(sin(p.z.mul(2.3).add(p.y.mul(3.1))), sin(p.x.mul(2.9).add(p.z)).mul(0.6), sin(p.x.mul(2.1).sub(p.y.mul(2.7)))).mul(mix(0.25, 0.8, soft));
    const fall = mix(pow(v.w.div(0.0005), 0.5).mul(1.9), 0.35, soft);
    const drag = min(float(9.8).div(fall), mix(4.5, 3.6, soft)).mul(smoothstep(0, 0.35, age));
    const keep = exp(drag.negate().mul(this.dt));
    const next = mix(this.wind.add(swirl), v.xyz, keep).sub(vec3(0, mix(9.8, 0.9, soft).mul(this.dt), 0));
    const q = p.xyz.add(next.mul(this.dt)).toVar();
    const ground = terrain.quickHeight(q.xz).add(0.012);
    const under = step(q.y, ground);
    const burst = under.mul(step(0.0035, v.w)).mul(soft.oneMinus());
    q.y.assign(max(q.y, ground));
    const landed = next.mul(vec3(0.35, 0, 0.35)).add(vec3(0, burst.mul(0.5), 0));
    const growth = soft.mul(this.dt).mul(mix(0.47, 0.16, smoothstep(0, 0.5, age)));
    v.assign(vec4(mix(next, landed, under.mul(mix(1, 0.12, soft))), mix(v.w.add(growth), v.w.mul(2.4).add(MIST), burst)));
    const rest = under.mul(soft.oneMinus()).mul(burst.oneMinus()).mul(7);
    p.assign(vec4(q, mix(p.w.sub(this.dt.mul(mix(0.93, 0.59, soft).add(rest))), min(p.w, 0.45), burst)));
  }

  private grains(p: N, v: N, env: Environment, terrain: Terrain, depth: N) {
    const m = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, depthTest: false });
    m.fog = false;
    const face = {
      corner: varying(positionGeometry.xy), shape: varying(vec4(0)), z: varying(float(0)),
      tint: varying(vec3(0)), sky: varying(vec3(0)), sunward: varying(vec3(0)),
    };
    m.vertexNode = this.smear(p, v, face, env, terrain);
    m.colorNode = this.glitter(face, env, depth);
    return m;
  }

  private smear(p: N, v: N, { shape, z, tint, sky, sunward }: Face, env: Environment, terrain: Terrain) {
    return Fn(() => {
      const soft = step(MIST, v.w);
      const seed = tsl.hash(instanceIndex);
      const centre = cameraViewMatrix.mul(vec4(p.xyz, 1)).xyz;
      const d = max(centre.z.negate(), 0.05);
      const flat = centre.xy.div(d);
      const pixel = float(2).div(cameraProjectionMatrix.element(1).y).div(viewportSize.y).abs();
      const actual = v.w.div(d);
      const radius = max(actual, pixel.mul(0.7));
      const travel = this.travel(p, v, flat);
      const spark = tsl.fract(seed.mul(vec2(91.7, 13.3)));
      const l = min(length(travel), 0.32).mul(mix(spark.x.mul(0.38).add(0.14), 0.5, soft));
      const dir = normalize(travel.add(vec2(1e-6, 0)));
      const side = vec2(dir.y.negate(), dir.x);
      const above = p.y.sub(terrain.quickHeight(p.xz));
      const spread = radius.div(radius.add(l.mul(1.27)));
      const across = flat.x.mul(cameraProjectionMatrix.element(0).x).abs();
      const exit = smoothstep(0.82, 0.27, across).mul(smoothstep(-0.78, -0.19, flat.y)).mul(soft);
      const tau = this.thickness({ p, v, d, above, spread, exit });
      const shown = step(0.001, p.w).mul(step(0.05, centre.z.negate())).mul(max(soft.oneMinus(), step(this.bulk.mul(0.024).add(0.006), tau)));
      const c = positionGeometry.xy;
      const along = c.x.mul(mix(1, seed.mul(0.78).add(0.72), exit)).add(c.y.mul(seed.sub(0.5)).mul(exit));
      const width = mix(1, tsl.fract(seed.mul(31.47)).mul(0.62).add(0.5), exit);
      const spot = flat.add(dir.mul(along.mul(radius.add(l)))).add(side.mul(c.y.mul(radius).mul(width)));
      const cover = actual.div(radius).pow2();
      const grain = cover.mul(spread.pow(0.75)).mul(spark.y.mul(spark.y).mul(0.85).add(0.15)).mul(smoothstep(0, 0.12, p.w)).mul(smoothstep(0.15, 0.58, d));
      shape.assign(vec4(mix(grain, tau, soft), soft, seed, radius.div(pixel)));
      z.assign(centre.z);
      this.daylight(p, v, seed, above, tint, sky, env, terrain);
      const s = cameraViewMatrix.mul(vec4(env.sunDir, 0)).xy;
      sunward.assign(vec3(dot(s, dir), dot(s, side), l.div(radius)));
      return cameraProjectionMatrix.mul(vec4(spot.mul(d).mul(shown), centre.z, 1));
    })();
  }

  private travel(p: N, v: N, flat: N) {
    const back = this.past.mul(vec4(p.xyz.sub(v.xyz.mul(this.lapse).mul(mix(0.6, 1, step(MIST, v.w)))), 1)).xyz;
    return flat.sub(back.xy.div(max(back.z.negate(), 0.05))).mul(this.shutter);
  }

  private thickness({ p, v, d, above, spread, exit }: Record<string, N>) {
    const thin = smoothstep(0.5, 1.2, above).mul(this.bulk).mul(0.8).oneMinus();
    const near = smoothstep(0.65, 1.9, d).mul(mix(0.075, 1, max(smoothstep(0.22, 0.89, this.bulk), smoothstep(2, 4.5, d))));
    const far = smoothstep(2.4, 5.6, d);
    const density = mix(exit.mul(-0.89).add(1), this.bulk.mul(-2.2).add(4.6), far);
    return this.mass(v.w).mul(thin).mul(spread).mul(smoothstep(0, 0.6, p.w)).mul(near).mul(density);
  }

  private daylight(p: N, v: N, seed: N, above: N, tint: N, sky: N, env: Environment, terrain: Terrain) {
    const view = normalize(p.xyz.sub(cameraPosition));
    const mu = dot(view, env.sunDir);
    const ahead = float(0.42).div(pow(float(1.36).sub(mu.mul(1.2)), 1.5));
    const pulse = (texture(env.noise, vec2(float(instanceIndex).div(this.count).mul(1.5), 0.37)).level(0) as N).r.sub(0.5);
    const high = mix(smoothstep(0, 0.76, above), smoothstep(0.35, 1.05, above.add(seed.sub(0.5).mul(0.9)).add(pulse.mul(1.6)).add(smoothstep(0.005, 0.0015, v.w).mul(0.7))), this.bulk);
    const sun = env.sunColor.mul(this.shade.open(vec3(p.x, terrain.quickHeight(p.xz).add(0.1), p.z)));
    tint.assign(sun.mul(ahead.mul(0.07).add(0.115)).mul(mix(mix(0.29, 0.05, this.bulk), mix(1, 1.5, this.bulk), high)));
    sky.assign(skyFill(env).mul(mix(mix(0.46, 0.42, this.bulk), 0.54, high)).add(sun.mul(0.015)));
  }

  private glitter({ corner, shape, z, tint, sky, sunward }: Face, env: Environment, depth: N) {
    return Fn(() => {
      const behind = z.sub(depth.sample(screenUV).r);
      const alpha = float(0).toVar();
      const light = float(1).toVar();
      If(shape.y.greaterThan(0.5), () => {
        const shift = vec2(shape.z, tsl.fract(shape.z.mul(57.31)));
        const thick = this.wisps(corner, shift, true, env);
        const toward = this.wisps(corner.add(sunward.xy.mul(0.42)), shift, false, env);
        light.assign(exp(toward.mul(shape.x.min(2)).mul(-1.1)).mul(0.65).add(0.4).add(thick.sub(toward).mul(0.35)));
        alpha.assign(exp(thick.mul(shape.x).mul(-1.6)).oneMinus().mul(clamp(behind.mul(7), 0, 1)));
      }).Else(() => {
        alpha.assign(this.crumb(corner, shape, sunward, env).mul(shape.x).mul(step(0, behind)));
        light.assign(shape.z.mul(0.8).add(0.5).add(pow(shape.z, 24).mul(5)).add(dot(corner, sunward.xy).mul(0.45).mul(smoothstep(1.5, 4, shape.w))));
      });
      return vec4(tint.mul(light).add(sky), alpha.clamp(0, 1));
    })();
  }

  private wisps(q: N, shift: N, fine: boolean, env: Environment) {
    const grain = q.mul(vec2(0.045, 0.15)).mul(this.bulk.mul(1.2).add(1));
    const body = (texture(env.noise, grain.add(shift)).level(0) as N).r;
    const dust = fine ? (texture(env.noise, grain.mul(1.6).add(shift.yx)).level(0) as N).g : 0.5;
    return smoothstep(this.bulk.mul(0.16).add(0.3), this.bulk.mul(-0.2).add(1.05), body.mul(0.7).add(float(dust).mul(0.62)).add(dot(q, q).oneMinus().mul(0.3)).sub(0.2)).mul(smoothstep(1, 0, dot(q, q)));
  }

  private crumb(corner: N, shape: N, sunward: N, env: Environment) {
    const cap = vec2(max(corner.x.abs().mul(sunward.z.add(1)).sub(sunward.z), 0), corner.y);
    const rough = (texture(env.noise, corner.mul(vec2(0.06, 0.1)).add(shape.z.mul(7.3))).level(1) as N).r.sub(0.5).mul(smoothstep(2, 5, shape.w));
    return smoothstep(1, mix(0, 0.35, smoothstep(2, 6, shape.w).mul(smoothstep(1, 0.1, sunward.z))), dot(cap, cap).add(rough.mul(3.4)).add(0.15)).mul(mix(1, corner.x.pow2().oneMinus(), smoothstep(0.5, 3, sunward.z)));
  }

  private footprints(quad: THREE.BufferGeometry, place: N, speed: N, env: Environment, terrain: Terrain, depth: N) {
    const g = new THREE.InstancedBufferGeometry();
    g.setAttribute('position', quad.attributes.position);
    g.setIndex(quad.index);
    g.instanceCount = Math.floor(this.count / 10);
    const sample = instanceIndex.mul(uint(10));
    const motion = speed.element(sample);
    return this.shadow(g, place.element(sample), motion, this.mass(motion.w), env, terrain, depth);
  }

  // The lip next to a loaded ski curls through the eye line. A bent
  // translucent strip makes a hard silhouette when seen edge-on. Integrate
  // small overlapping puffs along the cut, then let the free grains drift.
  private lip(quad: THREE.BufferGeometry, at: N, env: Environment, terrain: Terrain, depth: N) {
    const slices = 16, rows = 3, perSki = slices * rows;
    const g = new THREE.InstancedBufferGeometry();
    g.setAttribute('position', quad.attributes.position);
    g.setIndex(quad.index);
    g.instanceCount = 4 * perSki;
    const m = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, depthTest: false });
    m.fog = false;
    const cuts = uniformArray(this.cuts, 'vec4');
    const layer = varying(vec4(0));
    const lit = varying(vec3(0));
    const corner = varying(positionGeometry.xy);
    const uv = varying(vec2(0));
    m.vertexNode = Fn(() => {
      const ski = instanceIndex.div(uint(perSki));
      const edge = at.element(ski).xyz;
      const cut = cuts.element(ski);
      const side = float(ski).mod(2).mul(2).sub(1);
      const axis = vec2(sin(cut.x), cos(cut.x).negate());
      const seed = tsl.hash(instanceIndex);
      const u = float(instanceIndex.mod(uint(slices))).add(seed.mul(0.7)).div(slices);
      const v = float(instanceIndex.div(uint(slices)).mod(uint(rows))).add(0.52).div(rows);
      const tip = smoothstep(0.62, 0.94, u).mul(cut.z);
      const run = smoothstep(0, 0.3, u).mul(smoothstep(1, 0.72, u));
      const force = max(cut.y, tip.mul(0.55));
      const phase = u.mul(16).add(env.time.mul(13)).add(float(ski).mul(2.7));
      const curl = sin(phase.add(v.mul(2.5))).mul(0.15).add(sin(phase.mul(2.32)).mul(0.08)).add(1);
      const spread = smoothstep(1, 0.47, u).mul(0.75).add(0.25).mul(curl);
      const fan = spread.mul(v);
      const reach = mix(-0.76, 1.4, u).sub(v.mul(fan).mul(0.36));
      const width = cut.y.mul(0.9).add(tip.mul(0.21)).mul(fan).add(0.056);
      const xz = edge.xz.add(axis.mul(reach)).add(vec2(axis.y.negate(), axis.x).mul(side.mul(width)));
      const rise = cut.y.mul(cut.w.mul(0.18).add(0.68)).add(tip.mul(0.34)).mul(fan).mul(v.mul(-1.2).add(1.93));
      const p = vec3(xz.x, terrain.quickHeight(xz).add(0.024).add(rise), xz.y);
      const eye = cameraViewMatrix.mul(vec4(p, 1));
      const radius = force.mul(fan.add(0.28)).mul(seed.mul(0.09).add(0.25)).add(0.118);
      const sun = env.sunColor.mul(this.shade.open(p));
      const forward = max(0, dot(normalize(p.sub(cameraPosition)), env.sunDir)).pow(6);
      const rim = v.mul(0.85).add(dot(vec2(axis.y.negate(), axis.x), env.sunDir.xz).mul(side).mul(0.25)).add(0.29);
      lit.assign(skyFill(env).mul(v.mul(0.17).add(0.35)).add(sun.mul(forward.mul(0.28).add(0.12)).mul(rim)));
      const mass = run.mul(force).mul(smoothstep(0.04, 0.25, force)).mul(smoothstep(0.18, 0.86, eye.z.negate()));
      layer.assign(vec4(eye.z, radius, mass, seed));
      uv.assign(vec2(u.mul(0.38).add(env.time.mul(0.29)), v.mul(0.21).add(float(ski).mul(0.29)).sub(env.time.mul(0.23))));
      const delta = positionGeometry.xy.mul(radius).mul(step(0.001, mass));
      return cameraProjectionMatrix.mul(vec4(eye.xy.add(delta), eye.z, 1));
    })();
    m.colorNode = Fn(() => {
      const q = uv.add(corner.mul(vec2(0.06, 0.11)));
      const fog = texture(env.noise, q).bias(0.6).rg.sub(0.5);
      const wisp = texture(env.noise, q.mul(2.6).add(fog.mul(0.046)).add(layer.w)).bias(0.4).g.sub(0.5);
      const thin = smoothstep(-0.32, 0.4, fog.x.add(fog.y.mul(0.61)).add(wisp.mul(0.8)));
      const soft = smoothstep(0, layer.y, layer.x.sub(depth.sample(screenUV).r));
      const radial = smoothstep(1, 0, dot(corner, corner));
      const alpha = thin.mul(layer.z).mul(soft).mul(radial).mul(0.23);
      return vec4(lit.mul(fog.y.mul(0.17).add(1)), alpha);
    })();
    const mesh = new THREE.Mesh(g, m);
    mesh.frustumCulled = false;
    mesh.renderOrder = 1;
    return mesh;
  }

  private shadow(g: THREE.BufferGeometry, p: N, v: N, mass: N, env: Environment, terrain: Terrain, depth: N) {
    const m = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, depthTest: false, side: THREE.DoubleSide });
    m.fog = false;
    const dark = varying(float(0));
    const z = varying(float(0));
    const corner = varying(positionGeometry.xy);
    m.vertexNode = Fn(() => {
      const sun = env.sunDir;
      const low = max(sun.y, 0.12);
      const above = p.y.sub(terrain.quickHeight(p.xz));
      const first = p.xz.sub(sun.xz.mul(above.div(low)));
      const spot = p.xz.sub(sun.xz.mul(p.y.sub(terrain.quickHeight(first)).div(low)));
      const along = normalize(sun.xz.add(1e-5));
      const wide = v.w.add(above.mul(0.2)).add(0.14).min(0.42);
      const c = positionGeometry.xy.mul(wide);
      const cast = step(MIST, v.w).mul(step(0.001, p.w)).mul(step(0.001, sun.y.sub(0.07)));
      const at = spot.add(along.mul(c.x.mul(min(float(1).div(low), 2.5)))).add(vec2(along.y.negate(), along.x).mul(c.y));
      const view = cameraViewMatrix.mul(vec4(at.x, terrain.quickHeight(at).add(0.02), at.y, 1)).xyz;
      z.assign(view.z);
      dark.assign(mass.mul(2.2).mul(v.w.div(wide).pow2()).mul(smoothstep(0, 0.6, p.w)).mul(smoothstep(0.07, 0.24, sun.y)).mul(cast).mul(this.shade.open(vec3(spot.x, terrain.quickHeight(spot).add(0.05), spot.y))));
      return cameraProjectionMatrix.mul(vec4(view.xy.mul(cast), view.z, 1));
    })();
    m.colorNode = Fn(() => {
      const near = smoothstep(0.35, 0.1, z.sub(depth.sample(screenUV).r).abs());
      const body = smoothstep(1, 0, dot(corner, corner));
      return vec4(env.ambientHere.mul(0.24), exp(dark.mul(body).mul(-2.4)).oneMinus().mul(near).mul(0.7));
    })();
    const mesh = new THREE.Mesh(g, m);
    mesh.frustumCulled = false;
    mesh.renderOrder = 1;
    return mesh;
  }

  emit(e: number, rate: number, dt: number, b: Burst) {
    const p = this.at[e];
    if (this.open[e]) this.from[e].copy(p);
    else this.from[e].set(b.x, b.y, b.z, 0);
    this.open[e] = rate > 0 ? 1 : 0;
    p.set(b.x, b.y, b.z, 0);
    this.push[e].set(b.dx, b.dy, b.dz, b.spread);
    this.form[e].set(b.size, b.ahead, b.lift, b.puffs);
    this.drive[e].set(b.vx, b.vy, b.vz, b.keep);
    this.owed[e] += rate * dt * (this.count / 40000);
    this.thrown = Math.max(this.thrown, b.body);
  }

  cut(id: number, heading: number, pressure: number, powder: number, brake: number) {
    this.cuts[id].set(heading, pressure, powder, brake);
  }

  reset() {
    this.cursor = this.queued = this.round.value = 0;
    this.owed.fill(0);
    for (let i = 0; i < EMITTERS; i++) this.close(i);
    this.bulk.value = this.thrown = 0;
    this.wind.value.set(0, 0, 0);
    this.shutter.value = 0;
    this.firstView = true;
    this.resetPending = true;
  }

  close(e: number) {
    this.cuts[e].set(0, 0, 0, 0);
    this.open[e] = 0;
  }

  update(renderer: THREE.WebGPURenderer, dt: number, wx: number, wz: number) {
    let sum = 0;
    for (let e = 0; e < EMITTERS; e++) {
      const n = Math.floor(Math.min(this.owed[e], this.count / 6));
      this.owed[e] = Math.min(this.owed[e] - n, 1);
      this.at[e].w = sum;
      sum += n;
    }
    this.cursor = (this.cursor + this.queued) % this.count;
    this.head.value = this.cursor;
    this.total.value = sum;
    this.queued = sum;
    this.clear.value = this.resetPending ? 1 : 0;
    this.resetPending = false;
    this.round.value = (this.round.value + 1) % 65536;
    this.dt.value = dt;
    if (dt > 0) {
      this.bulk.value = damp(this.bulk.value as number, this.thrown, this.thrown > this.bulk.value ? 24 : 2.5, dt);
      this.thrown = 0;
      this.lapse.value = dt;
      this.shutter.value = Math.min(this.held / dt, 1.5);
    }
    this.wind.value.set(wx, 0, wz);
    renderer.compute(this.step);
  }
}
