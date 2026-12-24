import * as THREE from 'three/webgpu';
import { mulberry } from '../core/math';
import { tsl } from '../core/tsl';
import type { Environment } from '../world/env';
import type { Terrain } from '../world/terrain';
import { RISE, SAIL } from './sail';
import type { Wing } from './wing';

const {
  attribute, cameraPosition, cameraProjectionMatrix, cameraViewMatrix, clamp, cos, dot, float, length, max, mix, modelWorldMatrix,
  normalize, positionGeometry, sin, smoothstep, uniform, varying, vec2, vec3, vec4,
} = tsl;

const count = 1900;
const seeds = new THREE.InstancedBufferGeometry();
const quad = new THREE.PlaneGeometry(2, 2);
seeds.index = quad.index;
seeds.setAttribute('position', quad.attributes.position);
seeds.setAttribute('normal', quad.attributes.normal);
const random = mulberry(128);
const sample = new Float32Array(count * 4);
for (let i = 0; i < sample.length; i++) sample[i] = random();
seeds.setAttribute('seed', new THREE.InstancedBufferAttribute(sample, 4));
seeds.instanceCount = count;

export class Fray {
  readonly mesh: THREE.Mesh;
  readonly head = uniform(new THREE.Vector3());
  readonly wind = uniform(new THREE.Vector3(0, 0, 1));

  constructor(wing: Wing, env: Environment, terrain: Terrain) {
    const m = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false });
    m.fog = false;
    const seed = attribute('seed', 'vec4');
    const u = seed.x.mul(2).sub(1);
    const c = seed.y;
    const a = u.mul(SAIL.arc);
    const chord = float(1).sub(u.mul(u).mul(0.86)).sqrt().mul(SAIL.chord);
    const cloth = vec3(sin(a).mul(SAIL.radius), cos(a).mul(SAIL.radius).add(RISE - 0.1), c.sub(0.3).mul(chord).add(u.mul(u).mul(0.32)));
    const onWing = seed.z.lessThan(0.62);
    const hand = mix(wing.held[2], wing.held[3], tsl.step(0, u));
    const centre = this.head.sub(vec3(0, 0.28, 0));
    const jacket = mix(hand, centre, c);
    const body = mix(jacket, this.head.sub(vec3(0, c.mul(1.34), 0)), tsl.step(0.84, seed.z));
    const origin = mix(body, cloth, onWing);
    const when = mix(mix(c.mul(0.15).add(0.42), c.mul(0.21).add(0.58), tsl.step(0.84, seed.z)), c.oneMinus().mul(0.43).add(0.025), onWing);
    const age = clamp(wing.fray.sub(when).add(seed.w.mul(0.078)).mul(3.05), 0, 1);
    const phase = u.mul(15).add(c.mul(7)).add(age.mul(5.4)).add(env.time.mul(2.4));
    const distance = age.mul(age.mul(6.5).add(0.6)).mul(seed.w.mul(0.6).add(0.74));
    const eddy = vec3(sin(phase).add(u.mul(1.25)), cos(phase).add(seed.w.mul(2).sub(0.65)), 0);
    const local = origin.add(this.wind.mul(distance)).add(eddy.mul(age.mul(0.83))).add(vec3(0, age.mul(age).mul(-0.75), 0));
    const world = modelWorldMatrix.mul(vec4(local, 1));
    const view = cameraViewMatrix.mul(world);
    const drift = cameraViewMatrix.mul(modelWorldMatrix.mul(vec4(this.wind.add(eddy.mul(0.15)), 0)));
    const dir = normalize(drift.xy.mul(view.z.negate()).add(view.xy.mul(drift.z)).add(0.0001));
    const mist = tsl.step(0.87, seed.w);
    const size = seed.z.mul(0.006).add(0.003).add(mist.mul(age.mul(0.085).add(0.024)));
    const corner = positionGeometry.xy;
    const extent = age.mul(0.081).add(size);
    const offset = dir.mul(corner.x.mul(extent)).add(vec2(dir.y.negate(), dir.x).mul(corner.y.mul(size)));
    const life = smoothstep(0, 0.1, age).mul(smoothstep(1, 0.46, age)).mul(smoothstep(0.15, 0.65, view.z.negate()));
    const fade = varying(life.mul(mix(float(0.76), float(0.094), mist)).mul(wing.cover));
    const toSun = max(dot(normalize(world.xyz.sub(cameraPosition)), env.sunDir), 0);
    const scatter = varying(toSun.pow(7).mul(0.85).add(0.28).mul(seed.x.mul(0.38).add(0.81)));
    const r = length(varying(corner));
    const light = env.ambientHere.mul(1.35).add(env.sunColor.mul(scatter).mul(terrain.sunlit(varying(world.xyz))));
    m.vertexNode = cameraProjectionMatrix.mul(vec4(view.xy.add(offset.mul(life.min(0.16).mul(6.25))), view.zw));
    m.colorNode = vec4(light, fade.mul(smoothstep(1, 0.05, r)));
    this.mesh = new THREE.Mesh(seeds, m);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = 6;
    wing.group.add(this.mesh);
  }
}
