import * as THREE from 'three/webgpu';
import { smoothstep } from '../core/math';
import { tsl } from '../core/tsl';
import type { Tape } from '../game/tape';
import type { Environment } from './env';

const { attribute, cameraPosition, cameraProjectionMatrix, cross, length, max, mix, normalize, positionGeometry, sin, smoothstep: fade, varying, vec3, viewportSize } = tsl;

const COUNT = 41;
const PACE = 0.006;
const KINDLE = 5;
const HAND = 1.4;
const SIZE = 1.4;
const PIXELS = 5;
const FLAME = 60;

export class Torches {
  readonly mesh: THREE.Mesh;
  private readonly spots = new THREE.InstancedBufferAttribute(new Float32Array(COUNT * 4), 4);
  private readonly from = new THREE.Vector3();
  private readonly to = new THREE.Vector3();
  private tape: Tape | null = null;
  private clock = 0;

  constructor(env: Environment) {
    const g = new THREE.InstancedBufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-0.5, -0.5, 0, 0.5, -0.5, 0, 0.5, 0.5, 0, -0.5, 0.5, 0]), 3));
    g.setIndex([0, 1, 2, 0, 2, 3]);
    g.setAttribute('spot', this.spots);
    g.instanceCount = COUNT;
    const spot = attribute('spot', 'vec4');
    const toEye = cameraPosition.sub(spot.xyz);
    const pixel = length(toEye).mul(2).div(cameraProjectionMatrix.element(1).y).div(viewportSize.y).abs();
    const size = max(SIZE, pixel.mul(PIXELS));
    const right = normalize(cross(vec3(0, 1, 0), toEye));
    const up = cross(normalize(toEye), right);
    const lit = varying(spot.w);
    const flicker = sin(env.time.mul(11).add(spot.x)).mul(0.5).add(sin(env.time.mul(7.3).add(spot.z)).mul(0.5)).mul(0.22).add(1);
    const r = length(varying(positionGeometry.xy)).mul(2);
    const m = new THREE.MeshBasicNodeMaterial();
    m.positionNode = spot.xyz.add(right.mul(positionGeometry.x).add(up.mul(positionGeometry.y)).mul(size));
    m.colorNode = mix(vec3(1, 0.32, 0.06), vec3(1, 0.72, 0.36), fade(0.7, 0.1, r)).mul(varying(flicker)).mul(lit).mul(env.lamp).mul(FLAME);
    m.maskNode = r.lessThan(1).and(lit.greaterThan(0.01));
    this.mesh = new THREE.Mesh(g, m);
    this.mesh.frustumCulled = this.mesh.visible = false;
  }

  begin(tape: Tape) {
    this.tape = tape;
    this.clock = 0;
    this.mesh.visible = true;
  }

  reset() {
    this.mesh.visible = false;
  }

  update(dt: number) {
    const { tape, from, to, spots } = this;
    if (!tape || !this.mesh.visible) return;
    this.clock += dt;
    for (let i = 0; i < COUNT; i++) {
      const u = (i / COUNT + this.clock * PACE) % 1;
      const at = u * (tape.count - 1);
      const k = Math.floor(at);
      tape.point(k, from).lerp(tape.point(k + 1, to), at - k);
      spots.setXYZW(i, from.x, from.y + HAND, from.z, smoothstep(0, 0.7, this.clock - u * KINDLE) * smoothstep(0, 0.02, u));
    }
    spots.needsUpdate = true;
  }
}
