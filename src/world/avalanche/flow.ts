import * as THREE from 'three/webgpu';
import { tsl, type N } from '../../core/tsl';
import type { Course } from '../../game/course';
import { half, wall } from '../track';

const { clamp, floor, fract, int, ivec2, mix, textureLoad, uniform, vec2 } = tsl;

const FROM = 3300;
const COUNT = 1440;

export class Flow {
  readonly age = uniform(0);
  readonly start = uniform(0);
  readonly across = uniform(0);
  readonly front = uniform(0);
  readonly travel = uniform(0);
  readonly lead = uniform(0);
  readonly tip = uniform(0);
  readonly lake = uniform(0);
  readonly volume = uniform(0);
  readonly pace = uniform(0);
  readonly step = uniform(0);
  readonly white = uniform(0);
  readonly eye = uniform(new THREE.Vector3());
  readonly forward = uniform(new THREE.Vector2());
  readonly line: THREE.DataTexture;

  constructor(course: Course) {
    const map = new Float32Array(COUNT * 8);
    const end = course.at(course.length);
    const exit = course.heading(course.length - 1);
    for (let i = 0; i < COUNT; i++) {
      const s = FROM + i;
      const p = course.at(s);
      const heading = s < end.s ? course.heading(s) : exit;
      const x = Math.sin(heading);
      const z = -Math.cos(heading);
      const over = Math.max(0, s - end.s);
      map.set([p.x + x * over, p.z + z * over, -z, x], i * 4);
      const grade = (course.at(s + 4).y - course.at(s - 4).y) / 8;
      map.set([half(s), wall(s, -1), wall(s, 1), grade], (COUNT + i) * 4);
    }
    this.line = new THREE.DataTexture(map, COUNT, 2, THREE.RGBAFormat, THREE.FloatType);
    this.line.needsUpdate = true;
  }

  read(s: N, row = 0) {
    const index = clamp(s.sub(FROM), 0, COUNT - 2);
    const at = (k: number) => textureLoad(this.line, ivec2(floor(index).add(k), row), int(0));
    return mix(at(0), at(1), fract(index));
  }

  flank(seed: N, side: N) {
    const surge = tsl.sin(this.age.mul(2.16).add(side.mul(1.27))).mul(2.4);
    return this.tip.add(surge).add(seed.sub(0.5).mul(1.25));
  }
}

export function particles(count: number, m: THREE.NodeMaterial, order: number) {
  const g = new THREE.InstancedBufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0], 3));
  g.setIndex([0, 1, 2, 0, 2, 3]);
  g.instanceCount = count;
  const mesh = new THREE.Mesh(g, m);
  mesh.frustumCulled = false;
  mesh.renderOrder = order;
  return mesh;
}

export const direction = (line: N) => vec2(line.w, line.z.negate());

export function plume(count: number, m: THREE.NodeMaterial, order: number) {
  const mesh = particles(count, m, order);
  const b = 0.36;
  mesh.geometry.setAttribute('position', new THREE.Float32BufferAttribute([
    -1, -b, 0, -b, -1, 0, b, -1, 0, 1, -b, 0, 1, b, 0, b, 1, 0, -b, 1, 0, -1, b, 0,
  ], 3));
  mesh.geometry.setIndex([0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 7, 7, 4, 5, 7, 5, 6]);
  return mesh;
}

export function scatter(a: N, q: N, axes: N, up: N, sky: N, light: N, grain: N, gap: N, opacity: N) {
  const { dot, max, smoothstep, vec4 } = tsl;
  const key = dot(a.rg.sub(0.5), axes.xy);
  const face = dot(q, axes.xy).add(axes.z.mul(0.31)).add(up.mul(0.37));
  const rim = a.a.oneMinus().mul(max(0, axes.z.negate()));
  const sun = smoothstep(-0.07, 0.87, face.add(key.mul(0.84)).add(grain.mul(0.17)));
  const through = sun.mul(a.b.mul(0.99).add(key.mul(0.66)).add(0.36)).add(rim.mul(1.2));
  const diffuse = a.b.mul(0.49).add(up.mul(0.18)).add(grain.mul(0.23)).add(0.81);
  const density = a.a.mul(grain.mul(0.94).add(1.12)).min(1);
  const enter = smoothstep(-0.27, 0.32, gap.add(density.mul(0.33)));
  const shadow = smoothstep(-1.26, -0.26, gap).mul(0.38);
  const color = sky.mul(diffuse).add(light.mul(through));
  return vec4(mix(sky.mul(0.1), color, enter), density.mul(opacity).mul(mix(shadow, 1, enter)));
}
