import * as THREE from 'three/webgpu';
import { mulberry } from '../core/math';
import { tsl, type N } from '../core/tsl';
import type { Dawn } from './dawn';
import { clouded } from './noise';

const {
  attribute, cameraPosition, cameraViewMatrix, dot, exp, Fn, fract, length, mix, normalize, positionGeometry, pow, sin, smoothstep, uniform, varying, vec3, vec4,
} = tsl;

const BOX = new THREE.Vector3(0.9, 0.7, 1.3);
const PUFFS = 22;
const EVERY = 4.6;
const FOCUS = 0.363;

function board(count: number, seeds: (rand: () => number) => number[]) {
  const rand = mulberry(41);
  const geometry = new THREE.InstancedBufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]), 3));
  geometry.setIndex([0, 1, 2, 0, 2, 3]);
  geometry.setAttribute('seed', new THREE.InstancedBufferAttribute(new Float32Array(Array.from({ length: count }, () => seeds(rand)).flat()), 4));
  geometry.instanceCount = count;
  return geometry;
}

const facing = (centre: N, size: N) => {
  const right = vec3(cameraViewMatrix[0].x, cameraViewMatrix[1].x, cameraViewMatrix[2].x);
  const up = vec3(cameraViewMatrix[0].y, cameraViewMatrix[1].y, cameraViewMatrix[2].y);
  return centre.add(right.mul(positionGeometry.x.mul(size))).add(up.mul(positionGeometry.y.mul(size)));
};

const airy = () => {
  const material = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false });
  material.mrtNode = tsl.mrt({ near: vec4(0) });
  return material;
};

export class Weather {
  readonly group = new THREE.Group();
  readonly time = uniform(0);

  constructor(dawn: Dawn, count: number) {
    this.group.add(this.flakes(dawn, count), this.breath(dawn));
  }

  fog() {
    const t = ((this.time.value as number) % EVERY) / EVERY;
    return Math.min(1, t * 9) * Math.exp(-t * 3.4) * 0.9;
  }

  private mesh(geometry: THREE.BufferGeometry, material: THREE.Material, order: number) {
    const mesh = new THREE.Mesh(geometry, material);
    mesh.frustumCulled = false;
    mesh.renderOrder = order;
    return mesh;
  }

  private flakes(dawn: Dawn, count: number) {
    const material = airy();
    const seed = attribute('seed', 'vec4');
    const t = this.time;
    const box = vec3(BOX.x, BOX.y, BOX.z);
    const drift = vec3(t.mul(seed.w.mul(0.09).add(0.05)), t.mul(seed.w.mul(0.035).add(0.018)).negate(), t.mul(0.03).mul(seed.w.sub(0.5)));
    const curl = vec3(sin(t.mul(1.3).add(seed.w.mul(40))), sin(t.mul(0.9).add(seed.x.mul(30))), sin(t.mul(1.1).add(seed.y.mul(20)))).mul(0.006);
    const centre = fract(seed.xyz.add(drift.div(box))).sub(0.5).mul(box).add(vec3(0, 0, 0.25)).add(curl);
    const away = length(cameraPosition.sub(centre));
    const blur = away.sub(FOCUS).abs().mul(0.012).div(away.max(0.05)).mul(away);
    const body = seed.w.mul(0.0005).add(0.00035);
    const size = body.add(blur.min(0.012));
    material.positionNode = facing(centre, size);
    const ahead = varying(pow(dot(normalize(centre.sub(cameraPosition)), dawn.toward).mul(0.5).add(0.5), 3));
    const thin = varying(body.div(size).pow(1.9).mul(smoothstep(0.06, 0.14, away)));
    const at = varying(positionGeometry.xy);
    const r = length(at);
    const disc = smoothstep(1, 0.5, r);
    material.colorNode = vec4(dawn.sunlight.mul(ahead.mul(0.42).add(0.07)).add(dawn.ambient(vec3(0, 1, 0)).mul(0.8)), disc.mul(thin).clamp(0, 1));
    return this.mesh(board(count, (rand) => [rand(), rand(), rand(), rand()]), material, 5);
  }

  private breath(dawn: Dawn) {
    const material = airy();
    const seed = attribute('seed', 'vec4');
    const clock = this.time.div(EVERY);
    const age = fract(clock).sub(seed.x.mul(0.2)).div(0.8).toVar();
    const alive = varying(smoothstep(0, 0.05, age).mul(exp(age.max(0).mul(-3.6))));
    const run = age.max(0).pow(0.62);
    const throw_ = vec3(seed.y.sub(0.5).mul(0.05), seed.z.sub(0.65).mul(0.05), 0.085).mul(run);
    const carried = vec3(0.15, 0.035, -0.05).mul(age.max(0).pow(1.5));
    const centre = vec3(seed.w.sub(0.5).mul(0.02), -0.078, 0.004).add(throw_).add(carried);
    const size = run.mul(0.052).add(0.01).mul(seed.z.mul(0.5).add(0.7));
    material.positionNode = facing(centre, size);
    const at = varying(positionGeometry.xy);
    const place = varying(vec3(seed.y.mul(17), seed.z.mul(9), age.mul(1.3)));
    material.colorNode = Fn(() => {
      const r = length(at);
      const wisps = clouded(vec3(at.mul(1.3).add(place.xy), place.z)).mul(0.5).add(0.5);
      const body = smoothstep(1, 0.1, r).mul(smoothstep(0.3, 0.8, wisps));
      const sun = dawn.sunlight.mul(mix(0.1, 0.24, smoothstep(0.6, -0.8, at.x)));
      return vec4(sun.add(dawn.ambient(vec3(0, 1, 0)).mul(0.9)), body.mul(alive).mul(0.17));
    })();
    return this.mesh(board(PUFFS, (rand) => [rand(), rand(), rand(), rand()]), material, 6);
  }
}
