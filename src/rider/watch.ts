import * as THREE from 'three/webgpu';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { tsl, type N } from '../core/tsl';
import { Rigid } from '../engine/motion';
import { hutLight } from '../world/course/hut';
import type { Environment } from '../world/env';
import type { Kit } from './kit';

const { abs, atan, cos, dot, fwidth, length, mix, mrt, positionGeometry, sin, smoothstep, transformNormalToView, vec2, vec3 } = tsl;

const DOME = 0.24;
const TURN = 2 * Math.PI;

function casework() {
  // Millimetres from the crystal plane. The stepped lip catches the sky
  // separately from the darker shoulder and the inset ring of the dial.
  const profile = [[0, -14], [20, -14], [22.6, -12], [22.9, -6], [22.1, -5.6],
    [22.1, -4], [23.2, -3.5], [23.2, 0.5], [22.3, 1.6], [20.2, 1.6], [19.8, 1.2], [19.5, 0], [19.3, -0.5], [0, -0.5]];
  const parts: THREE.BufferGeometry[] = [
    new THREE.LatheGeometry(profile.map(([r, z]) => new THREE.Vector2(r / 1000, z / 1000)), 64).rotateX(Math.PI / 2),
    new THREE.TorusGeometry(0.0192, 0.00045, 6, 64),
  ];
  for (const i of [-1, 0, 1]) {
    const a = i * 0.52, r = i ? 0.0021 : 0.0032;
    parts.push(new THREE.CylinderGeometry(r, r, 0.0055, 18).rotateZ(Math.PI / 2).translate(0.0233, 0, -0.006).rotateZ(a));
    parts.push(new THREE.TorusGeometry(r, 0.00038, 5, 18).rotateY(Math.PI / 2).translate(0.025, 0, -0.006).rotateZ(a));
  }
  const g = mergeGeometries(parts)!;
  for (const part of parts) part.dispose();
  return g;
}

export function watch(bone: THREE.Bone, kit: Kit, env: Environment, elapsed: N) {
  const g = casework();
  const m = new THREE.MeshPhysicalNodeMaterial() as N;
  const p = positionGeometry.xy.div(0.02);
  const radius = length(p);
  const angle = atan(p.x, p.y.add(1e-6));
  const aa = length(fwidth(p)).clamp(0.007, 0.18).mul(0.44);
  const band = (r: N, at: number, width: number) => smoothstep(aa.add(width), aa.negate().add(width), abs(r.sub(at)));
  const rim = smoothstep(0.92, 0.946, radius);
  const baton = smoothstep(0.815, 0.968, cos(angle.mul(12))).mul(band(radius, 0.754, 0.107));
  const major = smoothstep(0.958, 0.998, cos(angle.mul(4))).mul(band(radius, 0.718, 0.125));
  const fine = smoothstep(0.025, 0.066, aa).oneMinus();
  const minute = smoothstep(0.22, 0.86, cos(angle.mul(60))).mul(band(radius, 0.88, 0.034)).mul(fine);
  const needle = (q: N, a: N, back: number, tip: number, size: number) => {
    const axis = vec2(sin(a), cos(a));
    const d = q.sub(axis.mul(dot(q, axis).clamp(-back, tip)));
    return smoothstep(aa.add(size), aa.negate().add(size), length(d));
  };
  // The centre sweep and the five-minute register use race time. The
  // ordinary hands keep running in the hut as well as on the course.
  const clock = env.time.add((10 * 60 + 8) * 60);
  const hours = needle(p, clock.mul(TURN / 43200), 0.045, 0.45, 0.048);
  const minutes = needle(p, clock.mul(TURN / 3600), 0.07, 0.677, 0.034);
  const sweep = needle(p, elapsed.mul(TURN / 60), 0.182, 0.848, 0.02);
  const sub = p.add(vec2(0, 0.39));
  const register = band(length(sub), 0.174, 0.014).mul(0.48).max(needle(sub, elapsed.mul(TURN / 300), 0.013, 0.135, 0.018));
  const lume = baton.max(major).max(hours).max(minutes);
  const brushed = vec3(0.008, 0.022, 0.032).mul(cos(angle.mul(41)).mul(fine).mul(0.11).add(1));
  const dial = mix(brushed, vec3(0.87, 0.868, 0.74), lume.max(minute.mul(0.8)).max(register.mul(0.57)));
  const pin = smoothstep(0.052, 0.022, radius);
  const face = mix(mix(dial, kit.trim.mul(0.52).add(vec3(0.62, 0.063, 0.009)), sweep), vec3(0.56, 0.51, 0.4), pin);
  const edge = band(radius, 1.123, 0.019).max(band(radius, 0.973, 0.021));
  const steel = mix(vec3(0.083, 0.096, 0.116), vec3(0.44, 0.45, 0.47), edge);
  m.colorNode = mix(face, steel, rim);
  m.emissiveNode = m.colorNode.mul(hutLight).add(vec3(0.008, 0.024, 0.018).mul(lume).mul(env.night));
  m.metalnessNode = rim;
  m.roughnessNode = mix(0.51, edge.mul(-0.15).add(0.36), rim);
  m.specularIntensityNode = mix(0.25, 1, rim);
  m.clearcoatNode = rim.oneMinus();
  m.clearcoatRoughnessNode = tsl.float(0.07);
  m.clearcoatNormalNode = transformNormalToView(vec3(p.mul(DOME), 1).normalize());
  m.envNode = env.surround;
  m.maskNode = kit.slot.equal(0).or(kit.slot.equal(5)).or(kit.slot.equal(6));
  const mesh = new THREE.Mesh(g, m);
  mesh.receiveShadow = true;
  mesh.frustumCulled = false;
  const n = new THREE.Vector3(-0.16557, 0.29964, -0.93958);
  const y = new THREE.Vector3(-0.76417, -0.64122, -0.06983);
  const rest = new THREE.Matrix4().makeBasis(new THREE.Vector3().crossVectors(y, n), y, n);
  rest.setPosition(new THREE.Vector3(-0.58349, 1.16206, -0.01146).addScaledVector(y, -0.08).addScaledVector(n, 0.06));
  mesh.applyMatrix4(bone.matrixWorld.clone().invert().multiply(rest));
  bone.add(mesh);
  const motion = new Rigid(mesh);
  m.mrtNode = mrt({ motion: motion.motion() });
  return motion;
}
