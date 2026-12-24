import * as THREE from 'three/webgpu';
import { mulberry, noise1 } from '../../core/math';
import { tsl } from '../../core/tsl';
import type { Environment } from '../env';
import type { Terrain } from '../terrain';
import { gape, JAG, snowed, torn } from './crevice';
import { direction, type Flow } from './flow';

const { attribute, cameraPosition, float, Fn, length, max, min, normalize, positionGeometry, sign, smoothstep, varying, vec2, vec3 } = tsl;

export function fracture(flow: Flow, env: Environment, terrain: Terrain) {
  const random = mulberry(12);
  const vertices: number[] = [];
  const widths: number[] = [];
  const indices: number[] = [];
  function seam(x: number, y: number, angle: number, reach: number, start: number, width: number, fork: boolean) {
    let turn = angle;
    let d = 0;
    const path: [number, number, number, number][] = [];
    let branch = 4 + random() * 4;
    while (d < reach) {
      const span = width * (0.66 + random() * 0.28 + noise1(d * 0.62, 14) * 0.18 + noise1(d * 2.9, 61) * 0.22) * Math.min(1, (reach - d) * 0.14) * gape(start + d, x + angle * 9) + 0.007;
      const fault = 0.09 * noise1(d * 1.7, 2) + 0.46 * noise1(d * 0.45, 9) + 0.05 * noise1(d * 5.3, 37);
      path.push([x - Math.sin(angle) * fault, y + Math.cos(angle) * fault, (start + d) / 128, span]);
      if (fork && d > branch) {
        seam(x, y, turn + Math.sign(random() - 0.5) * 1.13, 6 + random() * 12, start + d, width * 0.56, false);
        branch += 6 + random() * 7;
      }
      const step = 0.13 + random() * 0.18;
      turn += (angle - turn) * 0.09 + (random() - 0.5) * 0.62;
      const a = turn + (random() - 0.5) * 1.2;
      x += Math.cos(a) * step;
      y += Math.sin(a) * step;
      d += step;
    }
    path.forEach(([px, py, delay, span], i) => {
      const from = path[Math.max(0, i - 2)];
      const to = path[Math.min(path.length - 1, i + 2)];
      const run = Math.hypot(to[0] - from[0], to[1] - from[1]) || 1;
      const k = vertices.length / 3;
      for (const side of [-1 - JAG / span, 1 + JAG / span]) {
        vertices.push((from[0] + px * 2 + to[0]) / 4, (from[1] + py * 2 + to[1]) / 4, delay);
        widths.push((from[1] - to[1]) / run * span * side, (to[0] - from[0]) / run * span * side, side);
      }
      if (i) indices.push(k - 2, k - 1, k, k - 1, k + 1, k);
    });
  }
  for (const side of [-1, 1]) {
    const angle = side > 0 ? 0 : Math.PI;
    seam(0, 0, angle - side * 0.41, 46, 0, 0.21, true);
    seam(0, 0, angle + side * 1.36, 102, 0, 0.31, true);
    seam(0, 9, angle + side * 0.41, 36, 9, 0.24, true);
    seam(0, 41, angle - side * 0.26, 43, 43, 0.27, true);
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(vertices, 3));
  geometry.setAttribute('lip', new THREE.Float32BufferAttribute(widths, 3));
  geometry.setIndex(indices);
  const mat = new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1 });
  mat.forceSinglePass = true;
  mat.alphaTest = 0.02;
  const lip = attribute('lip', 'vec3');
  const half = varying(float(0));
  const kept = varying(float(1));
  const toward = varying(vec2(0));
  const at = varying(vec2(0));
  const p = positionGeometry;
  const age = flow.age.sub(p.z);
  const open = smoothstep(0, 0.025, age).mul(smoothstep(0, 0.24, age).mul(0.82).add(0.18));
  mat.positionNode = Fn(() => {
    const origin = flow.read(flow.start.add(p.y));
    const centre = origin.xy.add(origin.zw.mul(flow.across.add(p.x)));
    const distance = length(centre.sub(cameraPosition.xz));
    const width = open.mul(smoothstep(0.55, 2.1, distance)).mul(smoothstep(12, 85, distance).mul(0.45).add(0.72)).mul(smoothstep(6, 4.7, flow.age));
    const q = p.xy.add(lip.xy.mul(width));
    at.assign(q);
    const line = flow.read(flow.start.add(q.y));
    const xz = line.xy.add(line.zw.mul(flow.across.add(q.x)));
    kept.assign(max(snowed(terrain, xz), smoothstep(3, 1, flow.across.add(q.x).abs().sub(flow.read(flow.start.add(q.y), 1).x))));
    const height = terrain.surface(xz).add(0.024);
    half.assign(length(lip.xy).div(lip.z.abs()).mul(width));
    toward.assign(line.zw.mul(lip.x).add(direction(line).mul(lip.y)).mul(sign(lip.z)));
    const pos = vec3(xz.x, height, xz.y);
    const eye = cameraPosition.sub(pos);
    return pos.add(normalize(eye).mul(min(length(eye).mul(0.009), 0.16)));
  })();
  const edge = varying(lip.z);
  mat.colorNode = torn(env, edge, half, at, normalize(toward), kept);
  const mesh = new THREE.Mesh(geometry, mat);
  mesh.frustumCulled = false;
  return mesh;
}
