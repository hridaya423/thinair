import * as THREE from 'three/webgpu';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { lerp, smoothstep } from '../core/math';
import { tsl, type N } from '../core/tsl';
import { Rigid } from '../engine/motion';
import type { Environment } from '../world/env';
import type { Terrain } from '../world/terrain';
import { surface, type Surface } from './skis';
import { eye, maillon, sewn, steel } from './webbing';
import type { Wing } from './wing';

const { attribute, clamp: clampT, float, mix, mrt, normalMap, positionGeometry, positionLocal, pow, sin, uv, vec2, vec3, vec4, vertexColor } = tsl;

const UP = new THREE.Vector3(0, 1, 0);
const TAPE: Surface = { colour: [0.4, 0.085, 0.03], rough: 0.72, metal: 0 };
const GRIP: Surface = { colour: [0.19, 0.032, 0.018], rough: 0.56, metal: 0 };
const BOUND: Surface = { colour: [0.022, 0.02, 0.02], rough: 0.62, metal: 0 };
const THREAD: Surface = { colour: [0.36, 0.2, 0.11], rough: 0.7, metal: 0 };
const HALF = 0.0237;
const STEEL: Surface = { colour: [0.45, 0.44, 0.42], rough: 0.34, metal: 1 };

function webbing(path: THREE.CatmullRomCurve3, steps: number, shape: (p: THREE.Vector3) => [number, number], of: (p: THREE.Vector3) => Surface) {
  const around = 16;
  const position: number[] = [];
  const coords: number[] = [];
  const index: number[] = [];
  const spots: THREE.Vector3[] = [];
  const side = new THREE.Vector3(1, 0, 0);
  const length = path.getLength();
  for (let i = 0; i <= steps; i++) {
    const p = path.getPointAt(i / steps);
    const up = path.getTangentAt(i / steps).cross(side).normalize();
    const [wide, thick] = shape(p);
    for (let k = 0; k <= around; k++) {
      const a = (k / around) * Math.PI * 2;
      const c = Math.cos(a);
      const s = Math.sin(a);
      const square = wide > thick * 1.3 ? 0.6 : 1;
      const x = (Math.sign(c) * Math.abs(c) ** square * wide) / 2;
      const y = (Math.sign(s) * Math.abs(s) ** square * thick) / 2;
      position.push(p.x + x, p.y + up.y * y, p.z + up.z * y);
      coords.push((k / around) * (wide + thick) * 2, (i / steps) * length);
      spots.push(p);
    }
  }
  for (let i = 0; i < steps; i++) {
    for (let k = 0; k < around; k++) {
      const a = i * (around + 1) + k;
      index.push(a, a + around + 1, a + 1, a + 1, a + around + 1, a + around + 2);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(position, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(coords, 2));
  g.setIndex(index);
  g.computeVertexNormals();
  return surface(g, (i) => of(spots[i]));
}

function stitches(at: THREE.Vector3, along: THREE.Vector3, half: number) {
  const q = new THREE.Quaternion().setFromUnitVectors(UP, along);
  return Array.from({ length: 9 }, (_, i) => {
    const g = new THREE.BoxGeometry(0.0105, 0.00048, 0.0005);
    g.rotateZ(i % 2 ? 0.16 : -0.16).translate(0, (i - 4) * 0.00125, 0).applyQuaternion(q);
    const lift = new THREE.Vector3(0, 0, 1).applyQuaternion(q).multiplyScalar(half);
    return surface(g.translate(at.x + lift.x, at.y + lift.y, at.z + lift.z), () => THREAD);
  });
}

function loose(points: number[][]) {
  const path = new THREE.CatmullRomCurve3(points.map(([x, y, z]) => new THREE.Vector3(x, y, z)));
  return surface(new THREE.TubeGeometry(path, 20, 0.00045, 5), () => THREAD);
}

const FRAYED = {
  [-1]: [[[0.004, 0.118, 0.006], [0.009, 0.121, 0.011], [0.008, 0.113, 0.021], [0.013, 0.108, 0.026]], [[-0.006, 0.0985, 0.01], [-0.012, 0.098, 0.013], [-0.016, 0.103, 0.012]]],
  [1]: [[[-0.004, 0.105, -0.008], [-0.007, 0.099, -0.017], [0.001, 0.09, -0.024], [0.003, 0.092, -0.031], [-0.004, 0.088, -0.036]]],
};

export function toggle(env: Environment, terrain: Terrain, wing: Wing, ghost: boolean, side: number) {
  const points = (list: number[][]) => list.map((p) => new THREE.Vector3(0, p[0], p[1]));
  const loop = new THREE.CatmullRomCurve3(points([
    [0.14, 0.0027], [0.118, 0.003], [0.096, 0.008], [0.064, 0.036], [0.03, 0.064], [0.006, 0.062], [0, 0.047], [0, 0.015], [0, -0.015], [0, -0.047],
    [0.006, -0.062], [0.03, -0.064], [0.064, -0.036], [0.096, -0.008], [0.118, -0.003], [0.14, -0.0027], [0.1445, 0],
  ]), true, 'centripetal');
  const grip = (p: THREE.Vector3) => smoothstep(0.016, 0.004, p.y) * smoothstep(0.058, 0.046, Math.abs(p.z));
  const bound = (p: THREE.Vector3) => side > 0 && p.z > 0 && p.y > 0.052 && p.y < 0.071;
  const strap = webbing(loop, ghost ? 36 : 150, (p) => [lerp(0.0185, 0.0222, grip(p)), lerp(0.0052, 0.0222, grip(p)) + (bound(p) ? 0.0016 : 0)], (p) => (bound(p) ? BOUND : grip(p) > 0.5 ? GRIP : TAPE));
  const bent = strap.attributes.position;
  for (let i = 0; i < bent.count; i++) {
    const y = bent.getY(i), z = bent.getZ(i);
    const arch = Math.sin(Math.PI * smoothstep(0.012, 0.115, y));
    bent.setX(i, bent.getX(i) + arch * (0.0021 * Math.sin(z * 61 + side) + 0.0014 * Math.sin(y * 97 + side * 2)));
    bent.setZ(i, z + arch * bent.getX(i) * 0.24 * side * Math.sign(z));
  }
  strap.computeVertexNormals();
  if (ghost) {
    const ring = new THREE.TorusGeometry(0.0098, 0.0027, 6, 14).translate(0, 0.1525, 0);
    const g = mergeGeometries([strap, surface(ring, () => STEEL)])!;
    const m = new THREE.MeshStandardNodeMaterial();
    const metal = attribute('gloss', 'vec2').y;
    m.colorNode = mix(wing.kit.trim.mul(vertexColor().r.mul(1.22)), vec3(0.34), metal);
    m.metalnessNode = metal;
    m.roughnessNode = attribute('gloss', 'vec2').x;
    wing.fade(m);
    const mesh = new THREE.Mesh(g, m);
    mesh.frustumCulled = false;
    const motion = new Rigid(mesh);
    m.mrtNode = mrt({ motion: motion.motion() });
    return { mesh, motion };
  }
  const seams = [3.4, 11.6].flatMap((knot) => {
    const at = loop.getPoint(knot / loop.points.length);
    const along = loop.getTangent(knot / loop.points.length);
    return stitches(at, along, 0.0028).concat(stitches(at, along, -0.0028));
  });
  const ring = new THREE.TorusGeometry(0.0098, 0.0027, 14, 40);
  const p = ring.attributes.position;
  for (let i = 0; i < p.count; i++) {
    const a = Math.atan2(p.getY(i), p.getX(i));
    const cx = Math.cos(a) * 0.0098;
    const cy = Math.sin(a) * 0.0098;
    const swell = 1 + 0.3 * Math.max(-Math.sin(a), 0);
    p.setXYZ(i, cx + (p.getX(i) - cx) * swell, cy + (p.getY(i) - cy) * swell, p.getZ(i) * swell * 0.8);
  }
  ring.computeVertexNormals();
  ring.translate(0, 0.1525, 0);
  const clasp = maillon(0.62).translate(0, 0.1665, 0);
  const g = mergeGeometries([strap, ...seams, ...FRAYED[side as -1 | 1].map(loose), surface(ring, () => STEEL), surface(clasp, () => STEEL), eye()])!;

  const m = new THREE.MeshStandardNodeMaterial();
  (m as N).envNode = env.mirror;
  const gloss = attribute('gloss', 'vec2');
  const cloth = gloss.y.oneMinus();
  const weave = sewn(vec2(uv().x.sub(HALF).abs().sub(HALF / 2), uv().y), wing.kit.trim.mul(vertexColor().r.mul(1.75)), float(HALF / 2));
  const metal = steel(positionLocal);
  m.colorNode = vec4(mix(weave.albedo, metal.albedo, gloss.y), 1);
  m.roughnessNode = mix(gloss.x.add(weave.roughness.sub(0.72)), metal.roughness, gloss.y);
  m.metalnessNode = gloss.y;
  m.normalNode = normalMap(mix(weave.normal, vec3(0.5, 0.5, 1), gloss.y));
  const bow = sin(clampT(positionGeometry.y.div(0.15), 0, 1).mul(Math.PI)).mul(cloth);
  const slack = float(1).sub(wing.load).clamp(0, 0.6);
  m.positionNode = positionLocal.add(vec3(sin(positionGeometry.y.mul(48)).mul(bow).mul(slack.mul(0.004).add(0.0004)), 0, clampT(positionGeometry.z.div(0.022), -1, 1).mul(bow).mul(slack.mul(0.004))));
  m.emissiveNode = vec3(1.0, 0.36, 0.1).mul(pow(wing.level, 2)).mul(wing.surge.mul(4).add(1)).mul(vertexColor().r).mul(env.lamp).mul(cloth).mul(0.9);
  terrain.shade(m);
  const mesh = new THREE.Mesh(g, m);
  const motion = new Rigid(mesh);
  m.mrtNode = mrt({ motion: motion.motion() });
  mesh.castShadow = mesh.receiveShadow = true;
  mesh.frustumCulled = false;
  return { mesh, motion };
}
