import * as THREE from 'three/webgpu';
import { DEG } from '../core/math';
import { tsl, type N } from '../core/tsl';
import { skyMotion } from '../engine/motion';
import type { Environment } from './env';

const {
  abs, acos, asin, atan, cameraProjectionMatrix, cameraViewMatrix, clamp, dot, exp, float, Fn, fract, max, mix, normalize,
  positionLocal, pow, screenCoordinate, sin, smoothstep, sqrt, texture, varying, vec2, vec3, vec4,
} = tsl;

const EARTH = 6371000;
const ICE = 7800;
const WIND = [0.94, 0.34] as const;
const TRAILS = [
  { at: [-9000, 4000], to: [0.8, 0.6], length: 15000, width: 55, grow: 0.012, gain: 0.8 },
  { at: [-32000, -11000], to: [0.97, -0.24], length: 46000, width: 420, grow: 0.018, gain: 0.38 },
  { at: [6000, 21000], to: [-0.5, -0.87], length: 30000, width: 190, grow: 0.01, gain: 0.5 },
] as const;

function highSky(env: Environment, cirrus: THREE.Texture) {
  cirrus.wrapS = cirrus.wrapT = THREE.RepeatWrapping;
  cirrus.anisotropy = 8;
  return Fn(([dir, color]: N[]) => {
    const out = color.toVar();
    const up = max(dir.y, -0.004);
    const reach = sqrt(up.mul(up).mul(EARTH * EARTH).add(ICE * (2 * EARTH + ICE))).sub(up.mul(EARTH));
    const drift = vec2(...WIND).mul(env.time.mul(22));
    const p = dir.xz.mul(reach).sub(drift);
    const flow = vec2(p.x.mul(WIND[0]).add(p.y.mul(WIND[1])), p.y.mul(WIND[0]).sub(p.x.mul(WIND[1])));

    const lift = env.sunEl.add(2.9).max(0.05);
    const mass = float(1).div(sin(lift.mul(DEG)).add(pow(lift.add(3.9), -1.25).mul(0.5)));
    const sunlight = exp(vec3(0.02, 0.042, 0.09).mul(mass).negate()).mul(20).mul(smoothstep(-5, 4, env.sunEl).pow2().mul(0.85).add(smoothstep(-5, -1, env.sunEl).mul(0.15)));
    const faint = env.night.mul(0.85).oneMinus();
    const mu = dot(dir, env.sunDir);
    const angle = acos(clamp(mu, -1, 1)).div(DEG);
    const forward = float(1 - 0.62 ** 2).div(pow(float(1 + 0.62 ** 2).sub(mu.mul(2 * 0.62)).max(1e-3), 1.5)).mul(0.08);
    const ambient = env.skyRadiance(vec3(0, 1, 0)).mul(0.9);
    const lit = sunlight.mul(forward.mul(0.055).add(0.042)).add(ambient);
    const far = exp(reach.div(-170000));

    const patch = texture(cirrus, flow.div(vec2(190000, 130000)).add(vec2(0.21, 0.47))).g as N;
    const broad = texture(cirrus, flow.div(vec2(74000, 62000)).add(vec2(0.1, 0.33))).r as N;
    const thread = texture(cirrus, flow.div(vec2(27000, 23000)).add(vec2(0.52, 0.11))).r as N;
    const some = smoothstep(0.4, 0.76, patch.add(env.haze.mul(0.1)));
    const ice = clamp(broad.mul(thread.mul(1.3).add(0.4)).mul(1.25).add(broad.mul(broad).mul(0.25)), 0, 1).mul(some).mul(far);
    out.assign(mix(out, lit, ice.mul(0.3).mul(faint)));

    for (const { at, to, length: span, width, grow, gain } of TRAILS) {
      const rel = p.sub(vec2(...at)).add(drift.mul(0.4));
      const along = rel.x.mul(to[0]).add(rel.y.mul(to[1]));
      const age = clamp(float(span).sub(along).div(span), 0, 1);
      // The advancing end is a narrow ice filament. Downwind
      // shear widens them and dissolves the older contrail into cirrus.
      const dist = max(float(span).sub(along), 0);
      const spread = mix(20, width, smoothstep(0, 0.24, age)).add(dist.mul(grow));
      const wobble = (texture(cirrus, vec2(along.div(90000), at[0] * 1e-4)).level(4) as N).b.sub(0.5);
      const across = rel.y.mul(to[0]).sub(rel.x.mul(to[1])).add(wobble.mul(spread).mul(age.mul(2.4)));
      const tuft = (texture(cirrus, vec2(along.div(24000), across.div(spread.mul(9)).add(at[1] * 1e-4))).level(2.5) as N).b;
      const ends = smoothstep(0, span * 0.3, along).mul(smoothstep(0, span * 0.093, dist));
      const line = exp(across.div(spread).pow2().mul(-1.4)).mul(ends).mul(mix(1, smoothstep(0.15, 0.85, tuft).mul(1.5), age.mul(0.7).add(0.1)));
      const thin = mix(0.73, 0.3, age);
      out.assign(mix(out, lit.mul(1.15), clamp(line.mul(thin).mul(gain), 0, 1).mul(far).mul(env.night.oneMinus().pow2())));
    }

    const veil = some.mul(0.8).add(broad.mul(0.8)).add(env.haze.mul(0.25)).mul(smoothstep(-0.02, 0.05, dir.y));
    const ring = (at: number, width: number) => exp(angle.sub(at).div(width).pow2().negate());
    const halo = vec3(ring(21.7, 0.55), ring(22.15, 0.65).mul(0.92), ring(22.7, 0.95).mul(0.85)).add(smoothstep(22.2, 23.5, angle).mul(exp(angle.sub(22.5).div(-5))).mul(0.22));
    const level = asin(clamp(dir.y, -1, 1)).sub(asin(clamp(env.sunDir.y, -1, 1))).div(DEG);
    const turn = atan(dir.x.mul(env.sunDir.z).sub(dir.z.mul(env.sunDir.x)), dir.x.mul(env.sunDir.x).add(dir.z.mul(env.sunDir.z))).div(DEG);
    const side = abs(turn).sub(22.6);
    const dog = exp(side.div(1.5).pow2().negate()).mul(exp(level.div(1.3).pow2().negate()));
    const dogTail = exp(max(side, 0).div(-5)).mul(smoothstep(-1, 1, side)).mul(exp(level.div(0.7).pow2().negate()));
    const colours = vec3(exp(side.add(0.8).pow2().negate()).add(0.55), 0.82, smoothstep(-1.5, 1.5, side).add(0.45));
    const crystals = halo.mul(0.009).add(colours.mul(dog.mul(0.09).add(dogTail.mul(0.025))));
    out.addAssign(sunlight.mul(crystals).mul(veil).mul(smoothstep(-1, 3, env.sunEl)));

    out.addAssign(env.aureole(dir).mul(ice.mul(0.8).add(1)));

    const dusk = smoothstep(2.5, -0.8, env.sunEl).mul(smoothstep(-10, -5, env.sunEl));
    const flat = normalize(dir.xz.add(vec2(1e-5, 0)));
    const away = dot(flat, normalize(env.skyDir.xz)).mul(-0.5).add(0.5).pow2();
    const height = asin(clamp(dir.y, -1, 1)).div(DEG);
    const shade = max(env.sunEl.negate(), 0).mul(1.3).add(2.4);
    const earth = smoothstep(shade.add(2.2), shade.sub(1.4), height).mul(away).mul(dusk);
    const belt = exp(height.sub(shade.add(4.5)).div(4.2).pow2().negate()).mul(away.mul(0.85).add(0.15)).mul(dusk);
    const glow = dot(out, vec3(0.25, 0.55, 0.2));
    out.assign(mix(out, vec3(0.62, 0.76, 1.15).mul(glow).mul(0.72), earth.mul(0.75)));
    out.assign(mix(out, vec3(1.55, 0.83, 0.92).mul(glow), belt.mul(0.6)));
    return out;
  });
}

function dressed(env: Environment, cirrus: THREE.Texture) {
  const above = highSky(env, cirrus);
  return Fn(([dir, jitter]: N[]) => {
    const air = env.heavens(dir, jitter).toVar();
    return above(dir, air).add(env.solarDisc(dir));
  });
}

export function skyDome(env: Environment, cirrus?: THREE.Texture) {
  const look = cirrus ? dressed(env, cirrus) : env.heavens;
  const m = new THREE.MeshBasicNodeMaterial({ side: THREE.BackSide, depthWrite: false, fog: false });
  const dir = varying(positionLocal);
  m.vertexNode = Fn(() => {
    const p = cameraProjectionMatrix.mul(vec4(cameraViewMatrix.mul(vec4(positionLocal, 0)).xyz, 1));
    return vec4(p.xy, p.w.mul(1e-7), p.w);
  })();
  const jitter = fract(sin(dot(screenCoordinate.xy, vec2(12.9898, 78.233))).mul(43758.5453));
  m.colorNode = look(normalize(dir), jitter);
  m.mrtNode = tsl.mrt({ motion: skyMotion(dir) });
  const mesh = new THREE.Mesh(new THREE.IcosahedronGeometry(1, 4), m);
  mesh.frustumCulled = false;
  mesh.renderOrder = 1000;
  return mesh;
}
