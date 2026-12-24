import * as THREE from 'three/webgpu';
import { shared, tsl, type N } from '../core/tsl';

const { abs, clamp, float, Fn, ivec2, normalize, normalView, output, positionLocal, positionWorld, select, smoothstep, step, texture, textureLoad, textureSize, uniform, varying, vec2, vec3, vec4 } = tsl;

export const hasHistory = shared(false);
export const present = { time: shared(0), eye: shared(new THREE.Vector3()), right: shared(new THREE.Vector3()) };
export const former = { time: shared(0), eye: shared(new THREE.Vector3()), right: shared(new THREE.Vector3()) };
export type Moment = typeof present;
const now = shared(new THREE.Matrix4());
const before = shared(new THREE.Matrix4());

const between = (a: N, b: N) => {
  const p = varying(now.mul(a));
  const q = varying(before.mul(b));
  return select(q.w.greaterThan(0), p.xy.div(p.w.max(1e-5)).sub(q.xy.div(q.w.max(1e-5))), vec2(0));
};

const side = (v: N) => vec2(select(v.x.greaterThanEqual(0), 1, -1), select(v.y.greaterThanEqual(0), 1, -1));

const facing = Fn(() => {
  const n = normalView.div(abs(normalView.x).add(abs(normalView.y)).add(abs(normalView.z)));
  return clamp(select(n.z.greaterThanEqual(0), n.xy, abs(n.yx).oneMinus().mul(side(n.xy))), -1, 1);
})();

export const normalOf = Fn(([stored]: N[]) => {
  const p = stored.mul(2).sub(1);
  const z = abs(p.x).add(abs(p.y)).oneMinus();
  return normalize(vec3(p.sub(side(p).mul(z.negate().max(0))), z));
});

const solid = step(0.5, output.a);
export const laid = (value: N, cover?: N) => Fn(({ material: m }: N) => {
  if (!m.transparent) return vec4(value, 1);
  if (m.blending !== THREE.NormalBlending) return vec4(0);
  return vec4(value, cover ?? (m.depthWrite ? solid : 0));
})();

export const worldNormal = laid(vec3(facing.mul(0.5).add(0.5), 0));
export const worldMotion = laid(vec3(between(vec4(positionWorld, 1), vec4(positionWorld, 1)), 0));
export const travelled = (from: N) => laid(vec3(between(vec4(positionWorld, 1), vec4(from, 1)), 0), solid);
export const skyMotion = (dir: N) => vec4(between(vec4(dir, 0), vec4(dir, 0)), 0, 0);

const echo = new THREE.RenderTarget(1, 1, { type: THREE.HalfFloatType, depthBuffer: false, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter });
const picture = texture(echo.texture);
const colours = texture(new THREE.Texture());
const depths = texture(new THREE.Texture());
const both = new THREE.NodeMaterial();
both.fragmentNode = vec4(colours.rgb, depths.r);
const keep = new THREE.QuadMesh(both);

export function remember(renderer: THREE.WebGPURenderer, image: THREE.Texture, distance: THREE.Texture) {
  colours.value = image;
  depths.value = distance;
  const { width, height } = image.image as { width: number; height: number };
  echo.setSize(width, height);
  const target = renderer.getRenderTarget();
  renderer.setRenderTarget(echo);
  keep.render(renderer);
  renderer.setRenderTarget(target);
}

export const recall = Fn(([from, along, guess]: N[]) => {
  const size = vec2(textureSize(picture, 0)).toConst();
  const read = (p: N) => textureLoad(picture, ivec2(clamp(p, 0, 0.999).mul(size)));
  const reach = float(guess).toVar();
  const at = vec2(0).toVar();
  const seen = vec4(0).toVar();
  for (let i = 0; i < 3; i++) {
    const p = before.mul(vec4(from.add(along.mul(reach)), 1));
    at.assign(select(p.w.greaterThan(0), p.xy.div(p.w.max(1e-5)).mul(vec2(0.5, -0.5)).add(0.5), vec2(-1)));
    seen.assign(read(at));
    const far = seen.a.negate();
    if (i < 2) reach.assign(select(far.greaterThan(25), reach.mul(clamp(far.div(p.w.max(1)), 0.05, 20)), reach));
  }
  const nearest = seen.a.negate().toVar();
  const spot = clamp(at, 0.005, 0.995);
  for (const [x, y] of [[-3, 0], [3, 0], [0, -3], [0, 3], [-2, -2], [2, 2]]) nearest.assign(nearest.min(read(spot.add(vec2(x, y).div(size))).a.negate()));
  const edge = abs(at.sub(0.5)).mul(2);
  const inside = smoothstep(1, 0.86, edge.x).mul(smoothstep(1, 0.86, edge.y));
  return vec4(seen.rgb, select(hasHistory, inside.mul(step(25, nearest)), 0));
});

export class Slid {
  readonly by = uniform(new THREE.Vector3());
  private readonly last = new THREE.Vector3();

  advance(at: THREE.Vector3) {
    this.by.value.subVectors(this.last, at);
    this.last.copy(at);
  }
}

export class Rigid {
  readonly previous = uniform(new THREE.Matrix4());
  private readonly last = new THREE.Matrix4();

  constructor(private readonly object: THREE.Object3D) {}

  motion(world: N = positionWorld, local: N = positionLocal, raised: N = float(0)) {
    return laid(vec3(between(vec4(world, 1), this.previous.mul(vec4(local, 1)).add(vec4(0, raised, 0, 0))), 0), solid);
  }

  advance() {
    this.previous.value.copy(this.last);
    this.object.updateWorldMatrix(true, false);
    this.last.copy(this.object.matrixWorld);
  }

  snap() {
    this.object.updateWorldMatrix(true, false);
    this.last.copy(this.object.matrixWorld);
    this.previous.value.copy(this.last);
  }
}

function stamp(moment: Moment, camera: THREE.PerspectiveCamera, time: number) {
  moment.time.value = time;
  moment.eye.value.setFromMatrixPosition(camera.matrixWorld);
  moment.right.value.setFromMatrixColumn(camera.matrixWorld, 0);
}

export function advanceMotion(camera: THREE.PerspectiveCamera, cut: boolean, time: number) {
  hasHistory.value = !cut;
  former.time.value = present.time.value;
  former.eye.value.copy(present.eye.value);
  former.right.value.copy(present.right.value);
  stamp(present, camera, time);
  if (cut) stamp(former, camera, time);
  before.value.copy(now.value);
  now.value.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
  if (cut) before.value.copy(now.value);
}
