import * as THREE from 'three/webgpu';
import { fix } from '../engine/still';

const CELL = 64;
const CELLS = 4096 / CELL;
const cell = (p: number) => Math.floor((p + 2048) / CELL);

// A moving camera can cross a batch boundary between uploads. Expand each
// side plane by the translation budget, the instance radius and the greatest
// angular change we allow before rebuilding. A steep dive and a rolled turn
// thus cull against the same view as the renderer.
const TURN = Math.cos(3 * Math.PI / 180); // 6 degrees in quaternion space
const ANGLE = 0.14; // rotation, half a degree of FOV and subpixel jitter

export class ScatterView {
  private readonly facing = new THREE.Quaternion();
  private readonly frustum = new THREE.Frustum();
  private readonly clip = new THREE.Matrix4();
  private aspect = 0;
  private fov = 0;
  private zoom = 0;
  version = 0;
  altitude = 0;

  update(camera: THREE.PerspectiveCamera) {
    this.altitude = camera.position.y;
    if (this.aspect === camera.aspect && this.zoom === camera.zoom && Math.abs(this.fov - camera.fov) < 1 &&
        Math.abs(this.facing.dot(camera.quaternion)) > TURN) return;
    this.version++;
    this.facing.copy(camera.quaternion);
    this.aspect = camera.aspect;
    this.fov = camera.fov;
    this.zoom = camera.zoom;
    this.clip.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    this.frustum.setFromProjectionMatrix(this.clip, camera.coordinateSystem, camera.reversedDepth);
  }

  outside(dx: number, dy: number, dz: number, horizontal2: number, pad: number) {
    const edge = -pad - ANGLE * Math.sqrt(horizontal2 + dy * dy);
    for (let i = 0; i < 4; i++) {
      const n = this.frustum.planes[i].normal;
      if (n.x * dx + n.y * dy + n.z * dz < edge) return true;
    }
    return false;
  }
}

interface Bin {
  mesh: THREE.Mesh<THREE.InstancedBufferGeometry>;
  instances: THREE.InstancedInterleavedBuffer;
  count: number;
  changed: boolean;
  reach: number;
}

interface ScatterItems {
  place: Float32Array;
  extra: Float32Array;
  kind: Uint8Array;
  shift?: Float32Array;
  // Conservative distance in metres from place.xyz to any vertex the
  // material can produce. Some shaders store a seed in place.y instead.
  reach?: Float32Array;
  altitude?: Float32Array;
}

export class Scatter {
  readonly group: THREE.Group;
  private readonly bundle?: THREE.BundleGroup;
  readonly centre = new THREE.Vector2(1e6, 1e6);
  private direction = -1;
  private altitude = 0;
  private readonly radius: number;
  private readonly bins: Bin[][];
  private readonly cells: number[][] = Array.from({ length: CELLS * CELLS }, () => []);

  constructor(
    private readonly items: ScatterItems,
    shapes: THREE.BufferGeometry[][],
    material: THREE.Material | THREE.Material[],
    private readonly ranges: number[],
    caps: number[],
    casting = caps.length,
    private readonly starts = [0, ...ranges],
  ) {
    // Camera-compacted ground details have no shadow or reflection views.
    // Their draw list is stable until the next stride.
    if (items.altitude && !casting) this.bundle = new THREE.BundleGroup();
    this.group = this.bundle ?? new THREE.Group();
    const counts = new Array(shapes.length).fill(0);
    let margin = 0;
    items.kind.forEach((k, i) => {
      counts[k]++;
      if (items.shift) margin = Math.max(margin, items.shift[i]);
      const cx = cell(items.place[i * 4]);
      const cz = cell(items.place[i * 4 + 2]);
      this.cells[cz * CELLS + cx].push(i);
    });
    this.radius = Math.max(...ranges) + margin;
    this.bins = shapes.map((lods, k) => lods.map((from, lod) => {
      const cap = Math.max(1, Math.min(caps[lod], counts[k]));
      const g = new THREE.InstancedBufferGeometry();
      for (const [name, a] of Object.entries(from.attributes)) g.setAttribute(name, a);
      g.setIndex(from.index);
      // Every item has two vec4s, always changed together. Keep both in
      // one GPU vertex buffer so each draw only needs one instance binding.
      const instances = new THREE.InstancedInterleavedBuffer(new Float32Array(cap * 8), 8);
      g.setAttribute('place', new THREE.InterleavedBufferAttribute(instances, 4, 0));
      g.setAttribute('extra', new THREE.InterleavedBufferAttribute(instances, 4, 4));
      if (items.reach && !items.altitude) g.boundingSphere = new THREE.Sphere();
      g.instanceCount = 0;
      const mesh = new THREE.Mesh(g, Array.isArray(material) ? material[lod] : material);
      mesh.frustumCulled = false;
      mesh.visible = false;
      // A culled batch may wait several frames before its changed buffer
      // reaches the GPU. Only mark it static after an actual draw.
      mesh.onAfterRender = () => { if (!instances.updateRanges.length) mesh.static = true; };
      mesh.castShadow = lod < casting;
      mesh.receiveShadow = true;
      this.group.add(mesh);
      const bin = { mesh, instances, count: 0, changed: false, reach: 0 };
      if (items.reach && !items.altitude) mesh.intersectsFrustum = (f) => intersects(bin, f);
      return bin;
    }));
    fix(this.group);
  }

  get meshes() {
    return this.bins.map((lods) => lods.map((b) => b.mesh));
  }

  expose() {
    this.centre.set(1e6, 1e6);
    if (this.bundle) this.bundle.needsUpdate = true;
    for (const lods of this.bins) {
      for (const b of lods) {
        b.mesh.geometry.instanceCount = 1;
        b.mesh.frustumCulled = false;
        b.mesh.visible = true;
      }
    }
  }

  update(x: number, z: number, slack = 3, view?: ScatterView) {
    const height = view?.altitude ?? 0, direction = view?.version ?? -1;
    const dx0 = this.centre.x - x, dy0 = this.altitude - height, dz0 = this.centre.y - z;
    if (this.direction === direction && dx0 * dx0 + dy0 * dy0 + dz0 * dz0 < slack * slack) return false;
    this.centre.set(x, z);
    this.altitude = height;
    this.direction = direction;
    const { place, extra, kind, shift, reach, altitude } = this.items;
    const far = this.radius;
    for (const lods of this.bins) for (const b of lods) {
      b.count = b.reach = 0;
      b.changed = false;
    }
    const left = Math.max(0, cell(x - far)), right = Math.min(CELLS - 1, cell(x + far));
    const top = Math.max(0, cell(z - far)), bottom = Math.min(CELLS - 1, cell(z + far));
    for (let j = top; j <= bottom; j++) {
      for (let i = left; i <= right; i++) {
        for (const k of this.cells[j * CELLS + i]) {
          const o = k * 4;
          const dx = place[o] - x;
          const dz = place[o + 2] - z;
          const squared = dx * dx + dz * dz;
          if (squared >= far * far) continue;
          const away = Math.sqrt(squared);
          const d = away - (shift ? shift[k] : 0);
          const lods = this.bins[kind[k]];
          for (let lod = 0; lod < lods.length; lod++) {
            if (d >= this.ranges[lod] || d < this.starts[lod]) continue;
            const b = lods[lod];
            if (b.count >= b.instances.count) continue;
            // A hidden caster can still shade the piste in front of us.
            if (view && reach && !b.mesh.castShadow) {
              const dy = (altitude ? altitude[k] : place[o + 1]) - height;
              if (view.outside(dx, dy, dz, squared, slack + reach[k])) continue;
            }
            const q = b.count++ * 8;
            if (reach) b.reach = Math.max(b.reach, reach[k]);
            const data = b.instances.array;
            // Usually a small camera move leaves the whole batch intact.
            // Compare the values too, since lamps and chairs can change in place.
            if (!b.changed && data[q] === place[o] && data[q + 1] === place[o + 1] &&
                data[q + 2] === place[o + 2] && data[q + 3] === place[o + 3] &&
                data[q + 4] === extra[o] && data[q + 5] === extra[o + 1] &&
                data[q + 6] === extra[o + 2] && data[q + 7] === extra[o + 3]) continue;
            b.changed = true;
            data[q] = place[o];
            data[q + 1] = place[o + 1];
            data[q + 2] = place[o + 2];
            data[q + 3] = place[o + 3];
            data[q + 4] = extra[o];
            data[q + 5] = extra[o + 1];
            data[q + 6] = extra[o + 2];
            data[q + 7] = extra[o + 3];
          }
        }
      }
    }
    let dirty = false;
    for (const lods of this.bins) {
      for (const b of lods) {
        const { geometry } = b.mesh;
        const resized = geometry.instanceCount !== b.count;
        if (resized || b.changed) dirty = true;
        const grew = geometry.instanceCount < b.count;
        geometry.instanceCount = b.count;
        b.mesh.visible = b.count > 0;
        if (!b.count) continue;
        // Three computes a sphere for draw sorting even with culling off.
        // Only enable its second cull if place.y really is the world height.
        if (reach && !altitude && geometry.boundingSphere) {
          if (resized || b.changed || !b.mesh.frustumCulled) bound(geometry.boundingSphere, b);
          b.mesh.frustumCulled = true;
        }
        if (b.changed || grew) {
          const buffer = b.instances;
          b.mesh.static = false;
          buffer.clearUpdateRanges();
          buffer.addUpdateRange(0, b.count * 8);
          buffer.needsUpdate = true;
        }
      }
    }
    if (this.bundle && dirty) this.bundle.needsUpdate = true;
    return true;
  }
}

// A single sphere spanning two buildings can cover every cascade even
// when both buildings are outside it. Reject that empty space using the
// live, world-space transforms already written for the draw.
const candidate = new THREE.Sphere();
function intersects(bin: Bin, frustum: THREE.Frustum | THREE.FrustumArray) {
  if (!frustum.intersectsObject(bin.mesh)) return false;
  if (bin.count < 2) return true;
  const data = bin.instances.array;
  candidate.radius = bin.reach;
  for (let i = 0; i < bin.count * 8; i += 8) {
    candidate.center.fromArray(data, i);
    if (frustum.intersectsSphere(candidate)) return true;
  }
  return false;
}

// Rotation around the authoring origin preserves this bound, including
// asymmetric meshes whose pivot is far from the centre of the model.
export function reachOf(lods: THREE.BufferGeometry[]) {
  let radius = 0;
  for (const geometry of lods) {
    if (!geometry.boundingSphere) geometry.computeBoundingSphere();
    const sphere = geometry.boundingSphere!;
    radius = Math.max(radius, sphere.center.length() + sphere.radius);
  }
  return radius;
}

// Instancing happens in the vertex shader, beyond Three's ordinary bounds.
// Enclose the live centres and dilate by the largest transformed radius.
function bound(sphere: THREE.Sphere, bin: Bin) {
  const data = bin.instances.array;
  let x0 = data[0], y0 = data[1], z0 = data[2];
  let x1 = x0, y1 = y0, z1 = z0;
  for (let i = 8; i < bin.count * 8; i += 8) {
    x0 = Math.min(x0, data[i]);
    x1 = Math.max(x1, data[i]);
    y0 = Math.min(y0, data[i + 1]);
    y1 = Math.max(y1, data[i + 1]);
    z0 = Math.min(z0, data[i + 2]);
    z1 = Math.max(z1, data[i + 2]);
  }
  sphere.center.set((x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5);
  sphere.radius = Math.hypot(x1 - x0, y1 - y0, z1 - z0) * 0.5 + bin.reach;
}
