import * as THREE from 'three/webgpu';
import { tsl } from '../core/tsl';
import type { Environment } from './env';
import type { Terrain } from './terrain';
import { WIND_DIR, WIND_SPEED } from './wind';

const {
  attribute, cameraPosition, cameraProjectionMatrix, cameraViewMatrix, dot, exp, float, Fn, fract, hash,
  instanceIndex, length, normalize, positionGeometry, sin, smoothstep, texture, varying, vec2, vec3, vec4,
} = tsl;

const SAMPLES = 22;

// A roof chimney is capped. Vapour exits the gap under the cap on the lee
// side, rises quickly, then cools and is entrained into the prevailing wind.
export function chimneySteam(
  { offset, count }: { offset: number; count: number }, kit: Float32Array, env: Environment, terrain: Terrain,
) {
  const sources: number[] = [];
  const [wx, wz] = WIND_DIR;
  for (let i = offset; i < offset + count; i++) {
    const [x, y, z, yaw, wide, tall] = kit.subarray(i * 8, i * 8 + 6);
    const seed = Math.abs(Math.sin(x * 7.73 + z * 3.37) * 973.1) % 1;
    if (seed > 0.205) continue;
    const c = Math.cos(yaw), s = Math.sin(yaw);
    const across = Math.abs(wx * c - wz * s) / (0.7 * wide);
    const forward = Math.abs(wx * s + wz * c) / 0.54;
    const outlet = 1 / Math.max(across, forward);
    for (let j = 0; j < SAMPLES; j++) sources.push(x + outlet * wx, y + 2.065 * tall, z + outlet * wz, seed / 0.205);
  }
  const g = new THREE.InstancedBufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]), 3));
  g.setIndex([0, 1, 2, 0, 2, 3]);
  g.setAttribute('source', new THREE.InstancedBufferAttribute(new Float32Array(sources), 4));
  g.instanceCount = sources.length / 4;
  const m = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false });
  m.fog = false;
  const base = attribute('source', 'vec4');
  const corner = varying(positionGeometry.xy);
  const plume = varying(vec4(0));
  const phase = varying(vec3(0));
  const wind = vec2(wx, wz);
  const across = vec2(-wz, wx);
  m.vertexNode = Fn(() => {
    const id = instanceIndex;
    const dice = vec3(hash(id), hash(id.add(7141)), hash(id.add(3001)));
    const h = base.w;
    const life = h.mul(2.25).add(3.7);
    const clock = env.time.div(life).add(h.mul(7));
    const t = fract(clock.add(float(id.mod(SAMPLES)).add(dice.x.mul(0.34)).div(SAMPLES)));
    const age = t.mul(life);
    const born = env.time.sub(age).add(h.mul(70));
    const wave = sin(born.mul(1.74)).mul(0.63).add(sin(born.mul(4.2)).mul(0.37));
    const cooled = exp(age.mul(-0.68)).oneMinus();
    const gust = sin(born.mul(0.73)).mul(0.14).add(0.86);
    const advance = age.sub(cooled.mul(1.16)).mul(gust).mul(WIND_SPEED);
    const spread = age.mul(0.64).add(t.pow2().mul(1.7));
    const straying = dice.y.sub(0.5).mul(0.65).add(wave.mul(0.47)).mul(spread);
    const xz = base.xz.add(wind.mul(advance)).add(across.mul(straying));
    const thermal = cooled.mul(h.mul(2.3).add(3.2)).add(age.mul(0.57));
    const y = base.y.add(thermal).add(spread.mul(dice.z.sub(0.5).mul(0.53).add(wave.mul(0.24))));
    const p = vec3(xz.x, y, xz.y);
    const ray = p.sub(cameraPosition);
    const far = smoothstep(680, 320, length(ray));
    const view = cameraViewMatrix.mul(vec4(p, 1)).xyz;
    const mu = dot(normalize(ray), env.sunDir).clamp(0, 1);
    const sun = env.sunColor.mul(terrain.sunlit(p)).mul(env.highCloud.sun(p));
    const steam = env.ambientUp.mul(0.43).add(sun.mul(mu.pow(8).mul(0.48).add(0.092)));
    const opacity = t.oneMinus().pow(1.65).mul(smoothstep(0, 0.045, t)).mul(far).mul(smoothstep(1, 6, view.z.negate()));
    const alpha = opacity.mul(h.mul(0.13).add(0.31)).mul(wave.mul(0.32).add(0.78));
    plume.assign(vec4(env.aerial(steam, p), alpha));
    phase.assign(vec3(dice.xy.mul(14), t));
    const size = spread.mul(dice.x.mul(0.56).add(0.82)).add(0.59);
    const xy = view.xy.add(positionGeometry.xy.mul(size).mul(smoothstep(0, 0.003, alpha)));
    return cameraProjectionMatrix.mul(vec4(xy, view.z, 1));
  })();
  m.colorNode = Fn(() => {
    const q = corner.mul(0.063).add(phase.xy);
    const billow = texture(env.noise, q.add(vec2(0, phase.z.mul(-0.054)))).rg;
    const curl = texture(env.noise, q.mul(2.9).add(billow.mul(0.16))).r;
    const cloud = billow.r.mul(0.63).add(curl.mul(0.37));
    const d = dot(corner, corner);
    const density = smoothstep(0.22, 0.69, cloud.sub(d.mul(0.22))).mul(smoothstep(1, 0.04, d));
    return vec4(plume.rgb, density.mul(plume.a));
  })();
  const mesh = new THREE.Mesh(g, m);
  mesh.frustumCulled = false;
  return mesh;
}
