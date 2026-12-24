import * as THREE from 'three/webgpu';
import { tsl } from '../core/tsl';
import type { Dawn, Place } from './dawn';

const { attribute, cos, cubeTexture, exp, float, mix, normalize, positionLocal, sin, smoothstep, texture, uniform, varying, vec3, vec4 } = tsl;

const BEARINGS = 3584;
const SAMPLES = 448;
const SCALE = 0.01;

function faces(data: Uint16Array[], side: number) {
  return data.map((face) => {
    const t = new THREE.DataTexture(face, side, side, THREE.RGBAFormat, THREE.HalfFloatType);
    t.needsUpdate = true;
    return t;
  });
}

function blank() {
  const cube = new THREE.CubeTexture(faces(Array.from({ length: 6 }, () => new Uint16Array(4)), 1) as unknown as HTMLImageElement[]);
  cube.type = THREE.HalfFloatType;
  cube.generateMipmaps = false;
  cube.minFilter = THREE.LinearFilter;
  cube.needsUpdate = true;
  return cube;
}

export class Range {
  readonly cube: THREE.CubeRenderTarget;
  private readonly scene = new THREE.Scene();
  private readonly here = new THREE.Scene();
  private readonly seen = blank();
  private readonly turn = uniform(0);
  private readonly tint = uniform(new THREE.Vector3(1, 1, 1));
  private away = false;
  private readonly eye: THREE.CubeCamera;
  private face = -1;
  private day = -1;
  private due = 0;

  constructor(data: Uint8Array, dawn: Dawn, size: number, stride: number) {
    this.cube = new THREE.CubeRenderTarget(size, { type: THREE.HalfFloatType, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter });
    this.cube.texture.mipmapsAutoUpdate = false;
    this.eye = new THREE.CubeCamera(0.03, 900, this.cube);
    const dome = new THREE.MeshBasicNodeMaterial({ side: THREE.BackSide, depthWrite: false });
    dome.colorNode = vec4(dawn.air(normalize(positionLocal)), 1);
    const sky = new THREE.Mesh(new THREE.SphereGeometry(700, 48, 32), dome);
    sky.renderOrder = -1;
    this.here.add(this.around());
    this.scene.add(sky, new THREE.Mesh(this.land(data, stride), this.ground(dawn, data)));
  }

  private around() {
    const m = new THREE.MeshBasicNodeMaterial({ side: THREE.BackSide, depthWrite: false });
    const d = normalize(positionLocal);
    const [c, s] = [cos(this.turn), sin(this.turn)];
    m.colorNode = vec4(cubeTexture(this.seen, vec3(d.x.mul(c).add(d.z.mul(s)), d.y, d.x.mul(s).sub(d.z.mul(c)))).level(0).rgb.mul(this.tint).min(vec3(30)), 1);
    return new THREE.Mesh(new THREE.SphereGeometry(700, 48, 32), m);
  }

  stand(place: Place | null) {
    this.away = !!place?.faces.length;
    this.face = this.day = -1;
    if (!place?.faces.length) return;
    this.seen.dispose();
    this.seen.images = faces(place.faces, place.side) as unknown as HTMLImageElement[];
    this.seen.needsUpdate = true;
    this.turn.value = place.turn;
    (this.tint.value as THREE.Vector3).fromArray(place.tint);
  }

  private land(data: Uint8Array, stride: number) {
    const cols = BEARINGS / stride;
    const rings = SAMPLES / (stride * 8);
    const positions = new Float32Array((cols + 1) * (rings + 1) * 3);
    const lookup = new Float32Array(positions.length);
    const index = new Uint32Array(rings * cols * 6);
    let k = 0;
    for (let i = 0; i <= cols; i++) {
      const x = i * stride;
      const header = (x % BEARINGS) * 4;
      const top = (data[header] + data[header + 1] * 256) / 24000 - 1;
      const bearing = (data[header + 2] + data[header + 3] * 256) / 10000 - Math.PI;
      const dx = Math.sin(bearing);
      const dz = Math.cos(bearing);
      for (let j = 0; j <= rings; j++) {
        const t = j / rings;
        const y = j * stride * 8;
        const angle = top - 0.42 * t - (top + Math.PI / 2 - 0.42) * t ** 8;
        const pitch = angle - (0.057 + 0.05 * Math.max(dz, 0)) * Math.cos(angle);
        const depth = Math.exp(data[header + (y + 1) * BEARINGS * 4 + 3] * (11 / 255));
        const r = Math.max(4, Math.min(60000, depth / Math.max(0.001, Math.cos(pitch)))) * SCALE;
        const a = i * (rings + 1) + j;
        positions[3 * a] = r * Math.cos(pitch) * dx;
        positions[3 * a + 1] = r * Math.sin(pitch);
        positions[3 * a + 2] = r * Math.cos(pitch) * dz;
        lookup[3 * a] = r * (x + 0.5) / BEARINGS;
        lookup[3 * a + 1] = r * (y + 0.5) / (SAMPLES + 1);
        lookup[3 * a + 2] = r;
        if (i < cols && j < rings) {
          const b = a + rings + 1;
          index[k++] = a;
          index[k++] = a + 1;
          index[k++] = b;
          index[k++] = b;
          index[k++] = a + 1;
          index[k++] = b + 1;
        }
      }
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('lookup', new THREE.BufferAttribute(lookup, 3));
    geometry.setIndex(new THREE.BufferAttribute(index, 1));
    return geometry;
  }

  private ground(dawn: Dawn, data: Uint8Array) {
    const m = new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide });
    const field = new THREE.DataTexture(data.subarray(4 * BEARINGS), BEARINGS, SAMPLES + 1);
    field.wrapS = THREE.RepeatWrapping;
    field.minFilter = field.magFilter = THREE.LinearFilter;
    field.needsUpdate = true;
    const st = varying(attribute('lookup', 'vec3'));
    const face = texture(field, st.xy.div(st.z), 0).toVar();
    const away = exp(face.a.mul(11));
    const elevation = dawn.toward.y.asin();
    const sun = smoothstep(face.b.mul(1 / 2.4).sub(0.03), face.b.mul(1 / 2.4).add(0.03), elevation);
    const view = normalize(positionLocal);
    const forward = smoothstep(-0.45, 0.54, view.z);
    const sky = mix(vec3(0.06, 0.088, 0.18), vec3(0.43, 0.59, 0.87), dawn.day);
    const direct = dawn.sunlight.mul(face.g).mul(sun).mul(mix(0.086, 0.24, forward));
    const rock = sky.mul(face.r).add(direct).mul(mix(0.57, 1, smoothstep(8, 470, away))).min(forward.mul(3).add(1.12));
    const air = dawn.air(vec3(view.x, float(0.012), view.z)).min(vec3(1.6));
    const haze = exp(away.div(-23500)).oneMinus();
    m.colorNode = vec4(mix(rock, air, haze.mul(0.9)), 1);
    return m;
  }

  async compile(renderer: THREE.WebGPURenderer) {
    const { eye, cube, scene } = this;
    eye.coordinateSystem = renderer.coordinateSystem;
    eye.updateCoordinateSystem();
    eye.updateMatrixWorld();
    renderer.setRenderTarget(cube, 0);
    const built = Promise.all([scene, this.here].map((s) => renderer.compileAsync(s, eye.children[0] as THREE.PerspectiveCamera)));
    renderer.setRenderTarget(null);
    await built;
  }

  update(renderer: THREE.WebGPURenderer, day: number) {
    const { eye, cube } = this;
    if (day !== this.day) this.due = 12;
    this.day = day;
    if (!this.due) return;
    this.due--;
    const all = this.face < 0;
    const target = renderer.getRenderTarget();
    for (let i = all ? 0 : (this.face + 1) % 6; ; i++) {
      this.face = i;
      cube.texture.mipmapsAutoUpdate = i === 5;
      renderer.setRenderTarget(cube, i);
      renderer.render(this.away ? this.here : this.scene, eye.children[i] as THREE.PerspectiveCamera);
      if (!all || i === 5) break;
    }
    renderer.setRenderTarget(target);
  }
}
