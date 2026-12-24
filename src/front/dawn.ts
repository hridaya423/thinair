import * as THREE from 'three/webgpu';
import { lerp, smoothstep as rise } from '../core/math';
import { tsl, type N } from '../core/tsl';
import { surroundings } from '../world/surround';

const { dot, exp, Fn, fract, mix, normalize, pow, sin, smoothstep, uniform, vec2, vec3 } = tsl;

const FROM = new THREE.Vector3(-0.86, 0.02, -0.3).normalize();
const TO = new THREE.Vector3(-0.78, 0.34, 0.46).normalize();
const EMBER = new THREE.Color(1, 0.3, 0.08);
const GOLD = new THREE.Color(1, 0.7, 0.42);
const ABOVE = [new THREE.Color(0.022, 0.034, 0.078), new THREE.Color(0.17, 0.25, 0.42)];
const BELOW = [new THREE.Color(0.024, 0.034, 0.066), new THREE.Color(0.22, 0.26, 0.34)];

type Triple = [number, number, number];

export interface Place { toward: Triple; sun: Triple; above: Triple; below: Triple; tint: Triple; printed: number; exposure: number; turn: number; side: number; faces: Uint16Array[] }

export class Dawn {
  readonly toward = uniform(new THREE.Vector3());
  readonly sunlight = uniform(new THREE.Color());
  readonly day = uniform(0);
  readonly sun = new THREE.DirectionalLight(0xffffff, 1);
  readonly exposure = uniform(1);
  readonly printed = uniform(1);
  readonly disc = uniform(1);
  private readonly above = uniform(new THREE.Color());
  private readonly below = uniform(new THREE.Color());
  private place: Place | null = null;

  constructor() {
    const { shadow } = this.sun;
    this.sun.castShadow = true;
    shadow.mapSize.set(2048, 2048);
    Object.assign(shadow.camera, { left: -0.3, right: 0.3, top: 0.28, bottom: -0.32, near: 0.1, far: 2 });
    shadow.bias = -0.0004;
    shadow.normalBias = 0.0006;
    shadow.radius = 2.5;
    this.set(0);
  }

  get fills() { return [this.above.value, this.below.value] as THREE.Color[]; }

  stand(place: Place | null) {
    this.place = place;
    this.disc.value = place ? 0 : 1;
  }

  set(day: number) {
    const { place } = this;
    const toward = this.toward.value as THREE.Vector3;
    const above = this.above.value as THREE.Color;
    const below = this.below.value as THREE.Color;
    if (place) {
      toward.fromArray(place.toward);
      this.sun.position.copy(toward);
      this.sun.color.fromArray(place.sun);
      this.sun.intensity = 1;
      (this.sunlight.value as THREE.Color).copy(this.sun.color);
      above.fromArray(place.above);
      below.fromArray(place.below);
      this.printed.value = place.printed;
      this.exposure.value = place.exposure;
      return;
    }
    this.day.value = day;
    above.copy(ABOVE[0]).lerp(ABOVE[1], day);
    below.copy(BELOW[0]).lerp(BELOW[1], day);
    toward.copy(FROM).lerp(TO, rise(0, 1, day)).normalize();
    this.sun.color.copy(EMBER).lerp(GOLD, rise(0.1, 0.9, day));
    this.sun.intensity = lerp(0.15, 11, rise(0, 0.85, day));
    (this.sunlight.value as THREE.Color).copy(this.sun.color).multiplyScalar(this.sun.intensity);
    this.sun.position.copy(toward);
    this.exposure.value = this.printed.value = lerp(1.5, 0.86, rise(0, 1, day));
  }

  readonly air = Fn(([dir]: N[]) => {
    const { day, toward } = this;
    const height = dir.y.max(0);
    const flat = normalize(vec2(dir.x, dir.z).add(1e-5));
    const facing = dot(flat, normalize(vec2(toward.x, toward.z))).mul(0.5).add(0.5);
    const zenith = mix(vec3(0.01, 0.018, 0.054), vec3(0.06, 0.145, 0.37), day);
    const horizon = mix(vec3(0.055, 0.078, 0.15), vec3(0.4, 0.5, 0.65), day);
    const blush = mix(vec3(0.62, 0.15, 0.05), vec3(1.7, 0.98, 0.5), day);
    const belt = mix(vec3(0.1, 0.055, 0.09), vec3(0.2, 0.1, 0.1), day).mul(facing.oneMinus()).mul(exp(height.sub(0.13).pow2().mul(-60)));
    const base = mix(zenith, horizon, exp(height.mul(-3.6))).add(blush.mul(pow(facing, 5)).mul(exp(height.mul(-7)))).add(belt);
    const disc = dot(dir, toward).max(0);
    return base.add(this.sunlight.mul(pow(disc, 90).mul(0.09).add(pow(disc, 900).mul(0.9))));
  });

  readonly ambient = Fn(([dir]: N[]) => {
    const { toward, above, below } = this;
    const warm = dot(normalize(vec3(dir.x, dir.y.mul(0.3), dir.z)), toward).mul(0.5).add(0.5).pow(2.5);
    return mix(below, above, dir.y.mul(0.5).add(0.5)).add(this.sunlight.mul(0.03).mul(warm));
  });

  seen(cube: THREE.CubeTexture) {
    this.sky = (dir, level = tsl.float(0)) => tsl.cubeTexture(cube, dir).level(level).rgb;
    return surroundings((dir, roughness) => mix(this.sky(dir, roughness.mul(9)), this.ambient(dir), smoothstep(0.25, 0.7, roughness)));
  }

  sky: (dir: N, level?: N) => N = (dir) => this.air(dir);
}

export const speck: N = Fn(([cell]: N[]) => fract(sin(vec3(
  dot(cell, vec3(127.1, 311.7, 74.7)), dot(cell, vec3(269.5, 183.3, 246.1)), dot(cell, vec3(113.5, 271.9, 124.6)),
)).mul(43758.5453)));
