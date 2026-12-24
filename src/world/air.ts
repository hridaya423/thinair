import * as THREE from 'three/webgpu';
import { tsl, type N } from '../core/tsl';
import type { Environment } from './env';
import type { Forest } from './forest';
import type { Heightfield } from './heightfield';
import type { Terrain } from './terrain';
import { WIND_DIR, WIND_SPEED } from './wind';

const {
  attribute, cameraPosition, cameraProjectionMatrix, cameraViewMatrix, clamp, dot, float, Fn, fract, hash, instanceIndex, length, mix,
  normalize, positionGeometry, pow, screenUV, sin, smoothstep, step, texture, varying, vec2, vec3, vec4,
} = tsl;

const PUFFS = 14;
const REBUILD = 12;
const LOCAL = 390;
const CLOSE = 105;

// Re-anchor the survey after the piste and cut banks have been carved.
// w = 0 local ridge, 1 eave, 2 fir, negative plume height on a summit.
function anchor(field: Heightfield, forest: Forest, terrain: Terrain, data: Float32Array) {
  forest.anchorCrowns(data);
  let end = 0;
  for (let i = 0; i < data.length; i += 4) {
    const x = data[i], y = data[i + 1], z = data[i + 2], kind = data[i + 3];
    let bed = y;
    if (kind === 0 || (kind < 0 && Math.max(Math.abs(x), Math.abs(z)) < field.half)) {
      bed = field.height(x, z);
      if (Math.abs(bed - y) > 2 || terrain.snowpack.surface(x, z) < 0.04) continue;
    } else if (kind === 1) {
      bed = field.roof(x, z);
      if (Math.abs(bed - y) > 1) continue;
    } else if (kind === 2 && !Number.isFinite(y)) continue;
    data[end++] = x;
    data[end++] = bed;
    data[end++] = z;
    data[end++] = kind;
  }
  return data.subarray(0, end);
}

export function spindrift(env: Environment, terrain: Terrain, depth: N, field: Heightfield, forest: Forest, sites: Float32Array) {
  const points = anchor(field, forest, terrain, sites.slice());
  const g = new THREE.InstancedBufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]), 3));
  g.setIndex([0, 1, 2, 0, 2, 3]);
  const stamps = new Float32Array(points.length * PUFFS);
  const batch = new THREE.InstancedBufferAttribute(stamps, 4).setUsage(THREE.DynamicDrawUsage);
  g.setAttribute('site', batch);
  const last = new THREE.Vector3(1e8, 0, 0), facing = new THREE.Vector3();
  const eye = new THREE.Vector3(), gaze = new THREE.Vector3();

  // Cull only beyond the fade and behind the viewer, with enough slack
  // to ride or look around between refreshes. One upload for the whole pass.
  function gather(camera: THREE.Camera) {
    eye.setFromMatrixPosition(camera.matrixWorld);
    camera.getWorldDirection(gaze);
    if (eye.distanceToSquared(last) < REBUILD ** 2 && gaze.dot(facing) > 0.986) return;
    last.copy(eye);
    facing.copy(gaze);
    let n = 0;
    for (let k = 0; k < points.length; k += 4) {
      const x = points[k], y = points[k + 1], z = points[k + 2], kind = points[k + 3];
      const dx = x - eye.x, dy = y - eye.y, dz = z - eye.z;
      const d = dx * dx + dy * dy + dz * dz;
      const reach = kind < 0 ? 17500 : kind ? CLOSE + 28 : LOCAL + 58;
      if (d > reach * reach) continue;
      const padding = kind < 0 ? -kind * 8 : kind ? 34 : 62;
      if (dx * gaze.x + dy * gaze.y + dz * gaze.z < -Math.sqrt(d) * 0.23 - padding) continue;
      for (let j = 0; j < PUFFS; j++) {
        stamps[n++] = x;
        stamps[n++] = y;
        stamps[n++] = z;
        stamps[n++] = kind;
      }
    }
    g.instanceCount = n / 4;
    batch.clearUpdateRanges();
    if (n) batch.addUpdateRange(0, n);
    batch.needsUpdate = true;
  }

  const m = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, depthTest: false });
  m.fog = false;
  const source = attribute('site', 'vec4');
  const layer = varying(vec3(0));
  const light = varying(vec3(0));
  const corner = varying(positionGeometry.xy);
  const seed = varying(vec3(0));
  const wind = vec2(...WIND_DIR);
  m.vertexNode = Fn(() => {
    // Keep every eddy on its own source when compaction changes draw order.
    const filament = instanceIndex.mod(PUFFS);
    const id = source.x.add(25000).mul(8).toUint().mul(7919).add(source.z.add(25000).mul(8).toUint().mul(47)).add(filament);
    const h = vec4(hash(id), hash(id.add(713)), hash(id.add(1319)), hash(id.add(3191)));
    const kind = source.w;
    const peak = step(0.01, kind.negate());
    const ridge = smoothstep(0.5, 0, kind);
    const tree = smoothstep(1.5, 2, kind);
    const lift = kind.negate().max(0);
    const life = mix(float(1.75), float(3.3), ridge).add(lift.mul(0.18));
    const phase = fract(env.time.div(life).add(float(filament).add(h.x).div(PUFFS)));
    const age = phase.mul(life);
    const born = env.time.sub(age);
    const advected = source.xz.sub(wind.mul(born.mul(WIND_SPEED)));
    const wave = texture(env.noise, advected.div(mix(330, 1350, peak)), 0).r;
    const gust = smoothstep(0.4, 0.69, wave);
    const speed = mix(3.2, WIND_SPEED, ridge).add(h.y.mul(2.6)).add(peak.mul(6.2));
    const along = wind.mul(age.mul(speed));
    const breadth = age.mul(1.7).add(mix(1.5, 6.5, ridge)).add(lift.mul(1.28));
    const side = vec2(wind.y.negate(), wind.x).mul(h.z.sub(0.5)).mul(breadth);
    const loft = mix(0.46, 2.5, ridge).add(lift);
    const up = sin(phase.mul(2.62)).mul(loft).mul(h.w.mul(0.74).add(0.18));
    const rise = up.sub(age.mul(age).mul(tree.mul(0.45).add(0.078)));
    const curl = sin(born.mul(2.1).add(h.y.mul(30)).add(phase.mul(8))).mul(phase).mul(lift.mul(0.17).add(0.38));
    const p = source.xyz.add(vec3(along.x.add(side.x), rise.add(curl).add(0.15), along.y.add(side.y))).toVar();
    const view = cameraViewMatrix.mul(vec4(p, 1)).xyz;
    // Perspective matters at the edge of a wide visor. Project the
    // tangent of the moving puff, including its change in camera depth.
    const slope = cameraViewMatrix.mul(vec4(wind.x, peak.mul(0.14), wind.y, 0));
    const flow = slope.xy.add(view.xy.mul(slope.z.div(view.z.negate().max(1))));
    const axis = normalize(flow.add(vec2(1e-4, 0)));
    const across = vec2(axis.y.negate(), axis.x);
    const size = loft.mul(0.61).add(0.36).mul(phase.mul(1.54).add(0.35)).mul(h.w.mul(0.77).add(0.68));
    const stretch = length(flow).min(1.45).mul(mix(1.45, 2.15, ridge).sub(peak.mul(0.63))).add(1);
    const at = view.xy.add(axis.mul(positionGeometry.x.mul(size).mul(stretch))).add(across.mul(positionGeometry.y.mul(size)));
    const d = view.z.negate();
    // A radial falloff agrees with the CPU's cull even in a wide view.
    const distance = length(view);
    const reach = mix(mix(smoothstep(CLOSE, 48, distance), smoothstep(LOCAL, 165, distance), ridge), smoothstep(16900, 6200, distance), peak);
    const fade = smoothstep(0, 0.13, phase).mul(phase.oneMinus().pow(1.32)).mul(smoothstep(1.8, 8, d)).mul(reach);
    const alpha = gust.mul(0.86).add(peak.mul(0.174)).mul(fade).mul(mix(0.29, 0.61, ridge));
    layer.assign(vec3(view.z, alpha, size.mul(0.83).add(0.6)));
    seed.assign(vec3(h.xy.mul(7), phase));
    const mu = clamp(dot(normalize(p.sub(cameraPosition)), env.sunDir), 0, 1);
    const forward = pow(mu, 7).mul(0.73).add(0.146);
    const sun = env.sunColor.mul(terrain.sunlit(p)).mul(env.highCloud.sun(p));
    const ice = sun.mul(forward.add(peak.mul(0.103))).add(mix(env.ambientHere, env.ambientUp, peak).mul(0.59));
    light.assign(mix(ice, env.aerial(ice, p), peak));
    return cameraProjectionMatrix.mul(vec4(mix(view.xy, at, step(0.003, alpha)), view.z, 1));
  })();

  m.colorNode = Fn(() => {
    const behind = smoothstep(0, layer.z, layer.x.sub(depth.sample(screenUV).r));
    const mass = texture(env.noise, corner.mul(vec2(0.059, 0.046)).add(seed.xy).sub(vec2(seed.z.mul(0.067), 0))).rg;
    const threads = texture(env.noise, corner.mul(vec2(0.123, 0.163)).add(seed.yx).add(mass.mul(0.092))).r;
    const r2 = dot(corner, corner);
    const body = smoothstep(r2.mul(0.27).add(0.315), r2.mul(0.18).add(0.88), mass.x.mul(0.56).add(threads.mul(0.44))).mul(smoothstep(1, 0.27, r2));
    return vec4(light, body.mul(layer.y).mul(behind));
  })();

  const mesh = new THREE.Mesh(g, m);
  mesh.frustumCulled = false;
  mesh.renderOrder = 1;
  mesh.onBeforeRender = (_renderer, _scene, camera) => gather(camera);
  return mesh;
}
