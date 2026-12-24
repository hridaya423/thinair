import * as THREE from 'three/webgpu';
import { tsl, type N } from '../core/tsl';

const { abs, attribute, float, Fn, max, positionGeometry, smoothstep, texture, varying, vec2, vec4 } = tsl;

export const RELIEFS = ['piste_race', 'piste_porridge', 'piste_trodden', 'piste_ploughed', 'wall_cut', 'wall_old', 'wall_dirt', 'roof_wind'];
export const WALL = 4;
export const ROOF = 7;
export const PATCH = 12.288;
const RANGE = 0.2;
const WORN = 0.57;
export const STEEP = 1.4;
export const TALL = 0.32;

export interface Cover {
  place: number[];
  form: number[];
}

export function quads({ place, form }: Cover) {
  const g = new THREE.InstancedBufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]), 3));
  g.setIndex([0, 1, 2, 0, 2, 3]);
  g.setAttribute('place', new THREE.InstancedBufferAttribute(new Float32Array(place), 4));
  g.setAttribute('form', new THREE.InstancedBufferAttribute(new Float32Array(form), 3));
  g.instanceCount = place.length / 4;
  return g;
}

export function patches(geometry: THREE.BufferGeometry, relief: THREE.Texture, frame: N) {
  const place = attribute('place', 'vec4');
  const form = attribute('form', 'vec3');
  const p = positionGeometry.xy;
  const forward = vec2(place.z, place.w);
  const right = vec2(place.w.negate(), place.z);
  const at = place.xy.add(right.mul(p.x).add(forward.mul(p.y)).mul(PATCH / 2));
  const q = at.sub(frame.xy).div(frame.z).mul(2);
  const m = new THREE.NodeMaterial();
  Object.assign(m, {
    transparent: true, depthTest: false, depthWrite: false, side: THREE.DoubleSide, blending: THREE.CustomBlending,
    blendSrc: THREE.SrcAlphaFactor, blendDst: THREE.OneMinusSrcAlphaFactor, blendSrcAlpha: THREE.ZeroFactor, blendDstAlpha: THREE.OneFactor,
  });
  m.vertexNode = vec4(q.x, q.y.negate(), 0, 1);
  m.fragmentNode = Fn(() => {
    const local = varying(p);
    const axes = varying(vec4(right.mul(form.y), forward));
    const sort = varying(form.xz);
    const uv = vec2(local.x.mul(varying(form.y)), local.y).mul(0.5).add(0.5);
    const s = texture(relief, uv).depth(sort.x.add(0.5).toInt());
    const slope = s.rg.sub(0.5).mul(2 * STEEP * WORN).mul(sort.y);
    const inset = float(1).sub(max(abs(local.x), abs(local.y)));
    const share = smoothstep(0.02, 0.2, inset.add(s.b.sub(0.5).mul(0.34))).mul(smoothstep(0, 0.06, inset));
    return vec4(axes.xy.mul(slope.x).add(axes.zw.mul(slope.y)), s.b.sub(0.5).mul(RANGE * WORN).mul(sort.y), share);
  })();
  const mesh = new THREE.Mesh(geometry, m);
  mesh.frustumCulled = false;
  mesh.renderOrder = -2;
  return mesh;
}
