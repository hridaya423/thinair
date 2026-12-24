import * as THREE from 'three/webgpu';
import { tsl, type N } from '../core/tsl';
import { spindrift } from './air';
import { WIND_DIR } from './wind';
import type { World } from './world';
import type { Tier } from '../engine/quality';
import type { Environment } from './env';
import type { Terrain } from './terrain';

const {
  cameraPosition, cameraProjectionMatrix, cameraViewMatrix, clamp, dot, float, Fn, fract, If, instanceIndex, length, max, min, mix, normalize,
  positionGeometry, pow, screenUV, sin, smoothstep, step, uniform, varying, vec2, vec3, vec4, viewportSize,
} = tsl;

const BOX = 30;
const SHUTTER = 1 / 90;

export class Flurry {
  readonly mesh: THREE.Mesh;
  readonly density = uniform(0.2);
  readonly travel = uniform(new THREE.Vector3());
  readonly held = uniform(0.002);
  readonly blown = uniform(new THREE.Vector3());

  constructor({ snow: count, rich }: Tier, { env, terrain, clouds, driftSites, ground, forest }: World, depth: N) {
    const m = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, depthTest: false });
    m.fog = false;
    const i = float(instanceIndex);
    const h = fract(sin(vec4(i.mul(12.9898), i.mul(78.233), i.mul(37.719), i.mul(93.989))).mul(43758.5453));
    const fade = varying(float(0));
    const z = varying(float(0));
    const place = varying(vec3(0));
    const across = varying(vec2(0));
    const glint = varying(float(0));
    const soft = varying(float(0));
    const reach = varying(float(0));
    const crystal = step(0.82, h.w);
    const droplet = step(h.w, 0.16);
    m.vertexNode = Fn(() => {
      const t = env.time;
      const seed = tsl.hash(instanceIndex);
      const mass = tsl.hash(instanceIndex.add(5317));
      const fall = mix(0.85, 0.12, crystal);
      const breeze = vec2(...WIND_DIR).mul(mix(1.8, 0.4, crystal));
      const drift = vec3(breeze.x, fall.negate(), breeze.y).mul(mass.mul(0.9).add(0.55));
      const rate = vec3(h.y.add(0.6), 0.8, h.z.add(0.5));
      const phase = rate.mul(t).add(h.xzy.mul(vec3(40, 30, 50)));
      const amplitude = vec3(0.4, 0.16, 0.4);
      const swirl = sin(phase).mul(amplitude);
      const raw = h.xyz.mul(BOX).add(drift.mul(t)).add(swirl).add(this.blown).sub(cameraPosition);
      const p = fract(raw.div(BOX)).sub(0.5).mul(BOX).add(cameraPosition);
      const c = cameraViewMatrix.mul(vec4(p, 1)).xyz;
      const relative = drift.add(tsl.cos(phase).mul(rate).mul(amplitude)).sub(this.travel).mul(mix(this.held, max(this.held, SHUTTER), smoothstep(6, 20, length(this.travel))));
      const q = cameraViewMatrix.mul(vec4(p.sub(relative), 1)).xyz;
      const d = max(c.z.negate(), 0.04);
      const flat = c.xy.div(d);
      const flat2 = q.xy.div(max(q.z.negate(), 0.04));
      const pixel = float(2).div(cameraProjectionMatrix.element(1).y).div(viewportSize.y).abs();
      const size = mass.pow(5).mul(0.0066).add(0.0007).div(d);
      const blur = max(float(1).div(d).sub(0.34), 0).mul(0.014);
      const radius = clamp(size.add(blur), pixel.mul(h.y.mul(0.5).add(0.72)), 0.045).toVar();
      const streak = flat2.sub(flat);
      const l = min(length(streak), 0.24).toVar();
      const dir = normalize(streak.add(vec2(1e-6, 0)));
      const side = vec2(dir.y.negate(), dir.x);
      const corner = positionGeometry.xy;
      const falling = smoothstep(0.3, 0.7, this.density);
      const loose = smoothstep(0.226, 0.264, this.density).mul(rich ? 0.09 : 0.15);
      const amount = mix(loose, 0.25, falling.mul(falling)).toVar();
      if (rich) {
        If(droplet.greaterThan(0.5).and(d.lessThan(14)).and(p.y.lessThan(1640)), () => {
          amount.assign(max(amount, smoothstep(0.02, 0.3, max(clouds.at(p), clouds.at(p.add(vec3(0, 22, 0))))).mul(0.8)));
        });
      }
      const on = step(seed, amount).mul(step(0.12, c.z.negate())).toVar();
      const spread = radius.div(radius.add(l.mul(0.64)));
      const streaked = mix(1, smoothstep(1.2, 4, l.div(radius)), smoothstep(0.0015, 0.006, blur));
      const a = min(size.div(radius).pow2().mul(spread).mul(mix(9, 2, smoothstep(0, 0.006, blur))), 0.42).mul(streaked).mul(h.y.pow(3).mul(0.9).add(0.06)).toVar();

      const mu = dot(normalize(p.sub(cameraPosition)), env.sunDir);
      const wave = sin(t.mul(h.y.mul(9).add(5)).add(h.z.mul(120)).add(dot(p, vec3(3.1, 1.7, 2.3))));
      const spark = pow(max(wave, 0), 36).mul(pow(max(mu, 0), 9)).mul(env.night.oneMinus()).mul(smoothstep(-0.5, 3, env.sunEl));
      const faint = tsl.hash(instanceIndex.add(9241)).toVar();
      const isCrystal = crystal.mul(float(1).sub(on));
      on.assign(max(on, isCrystal.mul(step(0.01, spark)).mul(step(0.3, c.z.negate()))));
      const wide = h.z.pow(4).mul(3.4).add(0.7);
      radius.assign(mix(radius, pixel.mul(spark.mul(1.3).add(2)).mul(wide), isCrystal));
      const rushing = smoothstep(6, 20, length(this.travel)).toVar();
      l.mulAssign(mix(1, mix(0.16, 1, rushing), isCrystal));
      a.assign(mix(a, spark.mul(smoothstep(13, 3, d)).mul(pixel.div(pixel.add(length(streak).mul(0.3)))).mul(faint.pow(5).mul(1.1).add(0.05)).div(max(wide, 1).pow(1.5)), isCrystal));
      glint.assign(isCrystal);

      const dim = smoothstep(0.4, 3.2, l.div(radius)).mul(0.85).add(0.15).mul(smoothstep(12, 3, d).mul(0.7).add(0.3));
      radius.mulAssign(rushing.mul(isCrystal).mul(-0.38).add(1));
      a.mulAssign(mix(1, dim.mul(isCrystal.mul(-0.45).add(1)), rushing));
      const loosened = rushing.mul(isCrystal.oneMinus()).mul(falling.mul(0.75).oneMinus()).toVar();
      const blurred = h.z.pow(3).mul(2.6).mul(loosened).add(1);
      radius.mulAssign(blurred);
      l.mulAssign(mix(1, h.x.mul(0.75).add(0.3), loosened));
      a.mulAssign(mix(1, faint.pow(4).mul(1.15).add(0.07), loosened).div(blurred.pow(1.6)));

      const at = flat.add(dir.mul(corner.x.mul(radius).add(corner.x.mul(0.5).add(0.5).mul(l)))).add(side.mul(corner.y.mul(radius)));
      fade.assign(on.mul(a).mul(smoothstep(BOX * 0.5, BOX * 0.32, length(p.sub(cameraPosition)))).mul(smoothstep(0.15, 0.5, d)));
      const k = l.div(radius).mul(0.5);
      across.assign(vec2(corner.x.mul(k.add(1)), corner.y));
      reach.assign(k);
      soft.assign(smoothstep(0, 0.008, blur));
      z.assign(c.z);
      place.assign(p);
      return cameraProjectionMatrix.mul(vec4(at.mul(d).mul(on), c.z, 1));
    })();
    m.colorNode = Fn(() => {
      const behind = step(depth.sample(screenUV).r, z);
      const view = normalize(place.sub(cameraPosition));
      const mu = clamp(dot(view, env.sunDir), 0, 1);
      const forward = pow(mu, 10).mul(3.4).add(0.3);
      const sun = env.sunColor.mul(terrain.sunlit(place));
      const lantern = vec3(1, 0.55, 0.22).mul(env.lamp).mul(env.night).mul(0.05);
      const flake = sun.mul(forward).mul(0.34).add(env.ambientHere.mul(0.48)).add(lantern);
      const flash = sun.mul(1.8).add(env.ambientHere.mul(0.48));
      const color = mix(flake, flash, glint);
      const edge = length(vec2(max(across.x.abs().sub(reach), 0), across.y));
      const taper = across.x.div(reach.add(1)).pow2().mul(0.94).oneMinus();
      const along = smoothstep(1, mix(0.05, 0.4, soft.oneMinus()), edge).mul(taper);
      return vec4(color, fade.mul(behind).mul(mix(along.mul(0.85), tsl.exp(edge.mul(edge).mul(-5)).mul(smoothstep(1, 0.7, edge)).mul(across.x.div(reach.add(1)).pow2().oneMinus().max(0).pow(1.5)), glint)));
    })();
    const g = new THREE.InstancedBufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]), 3));
    g.setIndex([0, 1, 2, 0, 2, 3]);
    g.instanceCount = count;
    this.mesh = new THREE.Mesh(g, m);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 3;
    if (terrain.driftSources.length) this.mesh.add(streamers(env, terrain, depth));
    if (driftSites.length) this.mesh.add(spindrift(env, terrain, depth, ground.field, forest, driftSites));
  }
}

function streamers(env: Environment, terrain: Terrain, depth: N) {
  const g = new THREE.InstancedBufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0], 3));
  g.setIndex([0, 1, 2, 0, 2, 3]);
  const sources = terrain.driftSources;
  const starts = new Float32Array(sources.length * 4);
  for (let i = 0; i < 4; i++) starts.set(sources, i * sources.length);
  g.setAttribute('start', new THREE.InstancedBufferAttribute(starts, 4));
  g.instanceCount = starts.length / 4;
  const m = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, depthTest: false });
  m.fog = false;
  const start = tsl.attribute('start', 'vec4');
  const uv = varying(vec2(0));
  const corner = varying(positionGeometry.xy);
  const light = varying(vec3(0));
  const layer = varying(vec2(0));
  m.vertexNode = Fn(() => {
    const seed = tsl.hash(instanceIndex);
    const phase = dot(start.xz, vec2(0.15, 0.11)).sub(env.time.mul(1.78));
    const gust = smoothstep(-0.58, 0.93, sin(phase).add(sin(phase.mul(2.27)).mul(0.46)));
    const t = fract(env.time.mul(seed.mul(0.19).add(0.49)).add(fract(seed.mul(71.4))));
    const loft = sin(t.mul(3.14159));
    const wind = vec2(...WIND_DIR);
    const xz = start.xz.add(wind.mul(t).mul(seed.mul(3).add(4.2))).add(vec2(wind.y.negate(), wind.x).mul(seed.sub(0.5)));
    const y = mix(start.y.sub(t.mul(t).mul(0.62)), terrain.quickHeight(xz), step(1.9, start.w));
    const p = vec3(xz.x, y.add(loft.mul(seed.mul(0.41).add(0.08))).add(0.08), xz.y);
    const view = cameraViewMatrix.mul(vec4(p, 1)).xyz;
    const d = view.z.negate();
    const dir = cameraViewMatrix.mul(vec4(wind.x, 0, wind.y, 0)).xy;
    const side = normalize(vec2(dir.y.negate(), dir.x).add(1e-5));
    const q = positionGeometry.xy;
    const fade = smoothstep(3, 17, d).mul(smoothstep(110, 51, d)).mul(loft).mul(gust.mul(0.88).add(0.12));
    const along = dir.mul(q.x.mul(t.mul(2.5).add(1.28)));
    const lift = side.mul(q.y.mul(t.mul(0.31).add(0.11)).mul(seed.add(0.58)));
    const forward = max(0, dot(normalize(p.sub(cameraPosition)), env.sunDir)).pow(5);
    light.assign(env.ambientHere.mul(0.4).add(env.sunColor.mul(terrain.sunlit(p)).mul(forward.mul(0.34).add(0.06))));
    uv.assign(vec2(q.x.mul(0.09).add(seed).sub(t.mul(0.08)), q.y.mul(0.07).add(seed.mul(8.1))));
    layer.assign(vec2(view.z, fade.mul(start.w).mul(fract(seed.mul(39.1)).mul(0.16).add(0.05))));
    return cameraProjectionMatrix.mul(vec4(view.xy.add(along.add(lift).mul(step(0.001, fade))), view.z, 1));
  })();
  m.colorNode = Fn(() => {
    const wisps = tsl.texture(env.noise, uv).rg;
    const threads = tsl.texture(env.noise, uv.mul(vec2(1.1, 6.3)).add(wisps.x.mul(0.09))).r;
    const r2 = dot(corner, corner);
    const density = smoothstep(r2.mul(0.3).add(0.42), r2.mul(0.3).add(0.92), wisps.x.mul(0.3).add(threads.mul(0.62)).add(wisps.y.mul(0.08)));
    const edge = smoothstep(1, 0, r2);
    const soft = smoothstep(0, 1.9, layer.x.sub(depth.sample(screenUV).r));
    return vec4(light, layer.y.mul(edge).mul(density).mul(soft));
  })();
  const mesh = new THREE.Mesh(g, m);
  mesh.frustumCulled = false;
  return mesh;
}
