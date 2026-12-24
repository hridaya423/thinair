import * as THREE from 'three/webgpu';
import { SNOW, tsl } from '../../../core/tsl';
import type { Environment } from '../../env';
import type { spot } from '../../hurdles';
import type { Site } from '../../site';

const { sin, cos, PI } = Math;
const { attribute, positionGeometry, texture, vec2 } = tsl;
export const white = 0xf6f9ff;
export const tau = 2 * PI;
const up = new THREE.Vector3(0, 1, 0);
const ink = new THREE.Color();

export class Surface {
  readonly points: number[] = [];
  readonly tint: number[] = [];
  readonly triangles: number[] = [];

  point(x: number, y: number, z: number, color: number, light = 1, rough = 0.8) {
    this.points.push(x, y, z);
    ink.setHex(color);
    if (color === white) light = 1;
    this.tint.push(ink.r * light, ink.g * light, ink.b * light, rough);
  }

  grid(n: number, rows: number, sample: (a: number, t: number, i: number, j: number) => void, closed = true) {
    const width = closed ? n : n + 1;
    const start = this.points.length / 3;
    for (let j = 0; j <= rows; j++) {
      for (let i = 0; i < width; i++) {
        sample(i / n * tau, j / rows, i, j);
        if (!j || i === n) continue;
        const a = start + (j - 1) * width + i, b = a + (i + 1 === width ? 1 - width : 1);
        this.triangles.push(a, b, a + width, b, b + width, a + width);
      }
    }
  }

  rod(a: THREE.Vector3, b: THREE.Vector3, r: number, tip: number, color: number, sides = 7, end = color, rough = 0.74) {
    const dir = b.clone().sub(a).normalize();
    const u = new THREE.Vector3().crossVectors(dir, Math.abs(dir.y) > 0.95 ? new THREE.Vector3(0, 0, 1) : up).normalize();
    const v = new THREE.Vector3().crossVectors(u, dir);
    const p = new THREE.Vector3();
    this.grid(sides, 3, (angle, _, i, j) => {
      const w = j === 0 || j === 3 ? 0 : j === 1 ? r : tip;
      p.copy(j < 2 ? a : b).addScaledVector(u, sin(angle) * w).addScaledVector(v, cos(angle) * w);
      this.point(p.x, p.y, p.z, j === 3 ? end : color, 0.9 + 0.1 * sin(i * 7), rough);
    });
  }

  lump(x: number, y: number, z: number, w: number, h: number, d: number, color = white, light = 1, n = 8) {
    this.grid(n, 5, (a, t) => {
      const r = sin(PI * t) * (1 + 0.08 * sin(a * 3 + x * 7 + t * 1.7));
      this.point(x + w * r * sin(a), y - h * cos(PI * t), z + d * r * cos(a), color, light * (0.57 + 0.5 * t));
    });
  }

  geometry() {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(this.points, 3));
    g.setAttribute('tint', new THREE.Float32BufferAttribute(this.tint, 4));
    g.setIndex(this.triangles);
    g.computeVertexNormals();
    return g;
  }
}

export function finish(site: Site, env: Environment, scaleX: number, scaleY: number) {
  const m = new THREE.MeshStandardNodeMaterial({ side: THREE.DoubleSide });
  const p = positionGeometry;
  const uv = vec2(p.x.add(p.z.mul(0.42)), p.y.sub(p.z.mul(0.79))).mul(vec2(scaleX, scaleY));
  const grain = texture(env.noise, uv);
  const dots = texture(env.noise, uv.mul(4.3));
  const tint = attribute('tint', 'vec4');
  const detail = grain.r.sub(0.5).mul(0.45).add(dots.g.sub(0.5).mul(0.25));
  const snow = tsl.smoothstep(0.8, 0.97, tint.b);
  m.colorNode = tsl.mix(tint.rgb.mul(detail.add(1)), tsl.mix(SNOW.old, SNOW.fresh, grain.g), snow);
  m.roughnessNode = tsl.mix(tint.w.add(detail.mul(0.21)).clamp(0.12, 1), 0.82, snow);
  m.normalNode = tsl.transformNormalToView(tsl.normalize(tsl.normalWorldGeometry.add(grain.rgb.sub(0.5).mul(0.27)).add(dots.rgb.sub(0.5).mul(0.19))));
  return site.terrain.shade(m);
}

export const ground = (site: Site, base: ReturnType<typeof spot>, x: number, z: number) =>
  site.field.height(base.x + cos(base.heading) * x - sin(base.heading) * z, base.z + sin(base.heading) * x + cos(base.heading) * z);

export function mount(group: THREE.Group, name: string, base: ReturnType<typeof spot>, y: number, surface: Surface, material: THREE.MeshStandardNodeMaterial) {
  const mesh = new THREE.Mesh(surface.geometry(), material);
  mesh.name = name;
  mesh.position.set(base.x, y, base.z);
  mesh.rotation.y = -base.heading;
  mesh.castShadow = mesh.receiveShadow = true;
  group.add(mesh);
  return mesh;
}
