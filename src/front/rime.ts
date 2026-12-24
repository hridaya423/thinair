import * as THREE from 'three/webgpu';
import { tsl, type N } from '../core/tsl';
import type { Dawn } from './dawn';
import { HOAR } from './surface';

const {
  attribute, cameraPosition, cross, dot, float, Fn, length, max, mix, normalize, positionGeometry, positionWorld, pow, smoothstep, uniform, varying, vec3, vec4,
} = tsl;

const FIBRE = 12;
const LINKS = 5;

const still = (alpha: N) => tsl.mrt({ near: vec4(0, 0, 0, alpha) });

export class Fuzz {
  readonly mesh: THREE.Mesh;
  readonly pixel = uniform(0.0002);

  constructor(table: Float32Array, dawn: Dawn, wind: N, share: number) {
    const count = Math.floor((table.length / FIBRE) * share);
    const geometry = new THREE.InstancedBufferGeometry();
    geometry.instanceCount = count;
    const strip = new Float32Array((LINKS + 1) * 6);
    const index: number[] = [];
    for (let i = 0; i <= LINKS; i++) {
      strip.set([-1, i / LINKS, 0, 1, i / LINKS, 0], i * 6);
      if (i < LINKS) index.push(i * 2, i * 2 + 1, i * 2 + 2, i * 2 + 1, i * 2 + 3, i * 2 + 2);
    }
    geometry.setAttribute('position', new THREE.BufferAttribute(strip, 3));
    geometry.setIndex(index);
    const packed = new THREE.InstancedInterleavedBuffer(table, FIBRE);
    geometry.setAttribute('root', new THREE.InterleavedBufferAttribute(packed, 4, 0));
    geometry.setAttribute('lean', new THREE.InterleavedBufferAttribute(packed, 4, 4));
    geometry.setAttribute('curl', new THREE.InterleavedBufferAttribute(packed, 4, 8));
    const material = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide });
    const root = attribute('root', 'vec4');
    const lean = attribute('lean', 'vec4');
    const curl = attribute('curl', 'vec4');
    const dir = vec3(root.w, lean.xy);
    const bend = vec3(lean.zw, curl.x);
    const t = positionGeometry.y;
    const flutter = wind.mul(t.mul(t)).mul(curl.y).mul(0.12);
    const at = root.xyz.add(dir.mul(curl.y.mul(t))).add(bend.mul(curl.y.mul(t).mul(t))).add(flutter);
    const along = normalize(dir.add(bend.mul(t.mul(2))));
    const eye = cameraPosition.sub(at);
    const side = normalize(cross(along, normalize(eye)));
    const wide = max(curl.z.mul(t.mul(0.6).oneMinus()), this.pixel.mul(length(eye)).mul(1.1));
    material.positionNode = at.add(side.mul(positionGeometry.x.mul(wide).mul(0.5)));
    const share_ = varying(curl.z.div(wide).clamp(0, 1));
    const tangent = varying(along);
    const ends = varying(t);
    const icy = varying(curl.w);
    const lit = Fn(() => {
      const s = dot(normalize(tangent), dawn.toward);
      const kajiya = pow(float(1).sub(s.mul(s)).max(0), 6);
      const forward = pow(dot(normalize(positionWorld.sub(cameraPosition)), dawn.toward).max(0), 2).mul(1.4).add(0.3);
      const body = mix(vec3(0.07, 0.075, 0.085), HOAR, smoothstep(0.45, 0.9, icy).mul(ends).mul(0.8));
      return body.mul(dawn.ambient(vec3(0, 0.3, 1)).mul(1.4).add(dawn.sunlight.mul(kajiya).mul(forward).mul(0.5)));
    })();
    material.colorNode = vec4(lit, share_.mul(smoothstep(1, 0.75, ends)).mul(0.85));
    material.mrtNode = still(float(0));
    this.mesh = new THREE.Mesh(geometry, material);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 3;
  }
}
