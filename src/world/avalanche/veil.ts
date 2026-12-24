import * as THREE from 'three/webgpu';
import { tsl, type N } from '../../core/tsl';
import type { Environment } from '../env';
import type { Terrain } from '../terrain';
import { direction, type Flow, particles } from './flow';

const {
  cameraPosition, cameraProjectionMatrix, cameraViewMatrix, cameraWorldMatrix, clamp, dot, float, floor, Fn, fract, hash, instanceIndex, length, max, min,
  mix, normalize, positionGeometry, pow, screenUV, sin, smoothstep, step, texture, textureBicubicLevel, varying, vec2, vec3, vec4, viewportSize,
} = tsl;

const STREAM = 0.42;

export function reflection(flow: Flow, env: Environment, terrain: Terrain, depth: N) {
  const m = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, depthTest: false });
  m.fog = false;
  const ray = varying(vec3(0));
  const bank = varying(vec4(0));
  m.vertexNode = Fn(() => {
    const slope = cameraWorldMatrix.element(0).y.div(cameraProjectionMatrix.element(0).x).abs();
    const up = cameraWorldMatrix.element(1).y;
    const horizon = cameraWorldMatrix.element(2).y.add(slope).mul(cameraProjectionMatrix.element(1).y).div(up.max(0.01));
    const top = up.greaterThan(0.01).select(clamp(horizon, -1, 1), float(1));
    const p = vec2(positionGeometry.x, min(positionGeometry.y, top));
    const local = vec3(p.x.div(cameraProjectionMatrix.element(0).x), p.y.div(cameraProjectionMatrix.element(1).y), -1);
    ray.assign(cameraWorldMatrix.mul(vec4(local, 0)).xyz);
    bank.assign(flow.read(flow.front));
    return vec4(p, 0.5, 1);
  })();
  m.colorNode = Fn(() => {
    const d = depth.sample(screenUV).r.negate();
    const hit = cameraPosition.add(ray.mul(d));
    const ice = texture(terrain.ground, hit.xz.add(2048).div(4096)).depth(1).g;
    const facing = dot(ray.xz, direction(bank)).negate();
    const reach = dot(hit.xz.sub(bank.xy), direction(bank)).div(max(facing, 0.01));
    const reflected = hit.xz.add(ray.xz.mul(reach));
    const ripple = texture(env.noise, hit.xz.mul(0.14)).rg.sub(0.5);
    const plane = vec2(dot(reflected.sub(bank.xy), bank.zw), ray.y.negate().mul(reach)).add(ripple.mul(5));
    const n = texture(env.noise, plane.div(81).sub(flow.age.mul(0.041))).rg.sub(0.5);
    const veil = smoothstep(65, 29, plane.y.sub(n.r.mul(39))).mul(smoothstep(116, 66, plane.x.abs()));
    const weight = smoothstep(0, 0.49, facing).mul(smoothstep(1, 5, d)).mul(smoothstep(-0.005, -0.085, ray.y));
    const fresnel = pow(clamp(normalize(ray).y.add(1), 0, 1), 4);
    const cover = smoothstep(0.12, 0.23, flow.lake).mul(weight).mul(ice).mul(veil);
    const glow = env.ambientUp.mul(n.r.mul(0.32).add(n.g.mul(0.11)).add(0.28)).add(env.sunColor.mul(0.006));
    return vec4(glow.mul(fresnel.mul(0.89).add(0.03)), cover.mul(smoothstep(0.02, 0.42, fresnel)));
  })();
  return particles(1, m, -1);
}

export function veil(flow: Flow, env: Environment, exposure: N, balance: N) {
  const m = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, depthTest: false });
  m.fog = false;
  const { age, lake, white } = flow;
  m.vertexNode = vec4(positionGeometry.xy, 0.5, 1);
  m.colorNode = Fn(() => {
    const p = screenUV.sub(0.5).mul(vec2(viewportSize.x.div(viewportSize.y), 1));
    const t = age;
    const drift = smoothstep(0.56, 0.95, lake);
    const gust = t.mul(3.8).sin().mul(0.03);
    const soft = (at: N, level: number) => (textureBicubicLevel(texture(env.noise, at), float(level)) as N).rg.sub(0.5);
    const bend = soft(p.mul(0.11).add(vec2(t.mul(0.011), t.mul(-0.017))), 2.5);
    const billow = [0, 1, 2].map((i) => {
      const run = t.mul(STREAM).add(i / 3);
      const near = fract(run);
      const at = p.add(bend.mul(0.5)).mul(near.mul(-0.2).add(0.27)).add(vec2(i * 0.31, floor(run).mul(0.37)));
      return soft(at, 2).r.add(soft(at.mul(2.9).add(0.17), 1.5).g.mul(0.42)).mul(near.mul(Math.PI).sin());
    }).reduce((a: N, b: N) => a.add(b));
    const shadow = billow.mul(1.5).add(gust);
    const inCloud = smoothstep(0.34, 0.43, lake);
    const snow = tsl.exp2(shadow.mul(1.1).sub(p.y.mul(0.34))).mul(0.86);
    const cold = vec3(0.87, 0.94, 1).mul(snow).mul(drift.mul(-0.67).add(1));
    const approach = smoothstep(0.36, 0.79, lake);
    const path = mix(vec2(-0.16, 0.025), vec2(0.047, -0.108), approach);
    const bob = vec2(sin(t.mul(2.4)).mul(0.017), sin(t.mul(4.8)).mul(0.009));
    const lamp = p.sub(path).sub(bob).div(approach.mul(1.9).add(1));
    const d2 = dot(lamp, lamp);
    const halo = float(1).div(d2.mul(1050).add(1));
    const core = float(1).div(d2.mul(133000).add(1));
    const shine = halo.mul(0.45).add(core.mul(9)).mul(shadow.mul(0.62).add(0.95)).mul(smoothstep(0.85, 0.71, lake));
    const lit = cold.mul(halo.mul(-0.45).add(1)).add(vec3(1, 0.32, 0.037).mul(shine));
    const flash = mix(1.54, 0.43, smoothstep(0, 0.31, lake));
    const glow = mix(vec3(0.84, 0.92, 1).mul(shadow.add(flash).sub(p.y.mul(0.27))).max(0), lit, inCloud);
    const cover = white.sub(white.mul(white.oneMinus()).mul(drift.mul(p.y.mul(-2.9)).sub(shadow.mul(1.65))));
    const scale = exposure ? exposure.mul(balance ?? vec3(1)) : env.ambientUp.mul(2).max(0.35);
    return vec4(glow.div(scale.max(0.03)), clamp(cover, 0, 1));
  })();
  return particles(1, m, 5);
}

export function crystals(flow: Flow, env: Environment, depth: N, count: number, exposure: N, balance: N) {
  const m = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, depthTest: !depth });
  m.fog = false;
  const { age, lake, front, lead, white } = flow;
  const colour = varying(vec4(0));
  const shape = varying(vec4(0));
  m.vertexNode = Fn(() => {
    const r = vec4(hash(instanceIndex), hash(instanceIndex.add(5141)), hash(instanceIndex.add(23791)), hash(instanceIndex.add(31901)));
    const dusk = smoothstep(0.57, 0.8, lake);
    const wind = age.mul(0.43).add(r.z.mul(39));
    const drift = vec3(sin(wind.mul(1.8)).mul(0.047), age.mul(r.w.mul(-0.054).sub(0.027)), 0);
    const motion = age.mul(r.x.mul(0.35).add(0.66));
    const spray = vec3(r.x, r.y, r.z.add(motion));
    const falling = r.xyz.add(drift);
    const volume = mix(fract(spray), fract(falling), step(r.w.mul(0.27).add(0.44), lake));
    const p = volume.sub(vec3(0.5, 0.5, 1)).mul(vec3(20, 12, 11));
    const d = p.z.negate();
    const pixel = d.mul(2).div(viewportSize.y).div(cameraProjectionMatrix.element(1).y.abs());
    const size = max(pixel.mul(r.w.mul(0.62).add(0.55)), r.w.pow(5).mul(0.007).add(0.0017));
    const dir = normalize(mix(p.xy.add(0.01), vec2(sin(wind), -1), dusk));
    const flake = smoothstep(0.34, 0.42, lake).mul(white);
    const blur = mix(min(length(p.xy).mul(0.035), 0.064).mul(r.y.mul(0.94).add(0.18)).mul(flake.mul(-0.68).add(1)), size.mul(0.35), dusk);
    const sparkle = pow(max(sin(age.mul(r.z.mul(8).add(5)).add(r.w.mul(349))), 0), 24);
    const catching = smoothstep(70, 8, lead.sub(front));
    const edge = smoothstep(0.38, 0.84, p.x.abs().mul(cameraProjectionMatrix.element(0).x).div(d));
    const sprayEdge = edge.mul(catching).mul(smoothstep(9, 4, age)).mul(0.53);
    const impact = smoothstep(0.16, 0.33, lake).mul(smoothstep(0.48, 0.34, lake));
    const density = mix(sprayEdge, white.mul(0.65).add(dusk), smoothstep(0.15, 0.37, lake)).add(impact.mul(0.36));
    const fade = smoothstep(0.34, 1.6, d).mul(smoothstep(11, 8, d)).mul(smoothstep(0.6, 1.8, age)).mul(smoothstep(1, 0.9, lake));
    const alpha = density.mul(fade).mul(mix(0.25, 1, sparkle)).mul(white.sub(flake).mul(0.83).oneMinus());
    const radius = size.mul(sparkle.mul(1.3).add(1)).mul(flake.mul(r.z).mul(1.6).add(1));
    const c = positionGeometry.xy;
    const offset = dir.mul(c.x.mul(radius.add(blur))).add(vec2(dir.y.negate(), dir.x).mul(radius.mul(c.y)));
    shape.assign(vec4(c, p.z, blur.div(radius)));
    const flash = mix(vec3(1), vec3(1, 0.57, 0.21), r.x.mul(dusk));
    const sun = max(cameraViewMatrix.mul(vec4(env.sunDir, 0)).z.negate(), 0);
    const natural = flash.mul(env.ambientUp.mul(r.x.mul(0.48).add(0.54)).add(env.sunColor.mul(sparkle).mul(sun.mul(0.13).add(0.12))).add(env.lamp.mul(sparkle).mul(dusk).mul(2.4)));
    const scale = exposure ? exposure.mul(balance ?? vec3(1)) : env.ambientUp.mul(2).max(0.35);
    const glint = vec3(0.8, 0.92, 1).mul(r.x.mul(0.54).add(0.1).add(sparkle.mul(1.7))).div(scale.max(0.03));
    colour.assign(vec4(mix(natural, glint, flake), alpha));
    return cameraProjectionMatrix.mul(vec4(p.xy.add(offset.mul(step(0.002, alpha))), p.z, 1));
  })();
  m.colorNode = Fn(() => {
    const mask = vec2(max(shape.x.abs().mul(shape.w.add(1)).sub(shape.w), 0), shape.y);
    const clear = depth ? step(depth.sample(screenUV).r, shape.z) : float(1);
    const taper = shape.x.mul(shape.x).oneMinus();
    return vec4(colour.rgb, colour.a.mul(smoothstep(1, 0, dot(mask, mask))).mul(taper).mul(clear));
  })();
  return particles(count, m, 6);
}
