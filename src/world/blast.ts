import * as THREE from 'three/webgpu';
import { shared, tsl, type N } from '../core/tsl';
import { CALL_SPEED } from '../game/ride';
import { Shade } from './caster';
import type { Environment } from './env';
import { GRID, HALF } from './heightfield';
import type { Terrain } from './terrain';
import { CANOPY } from './umbra';

const {
  cameraPosition, cameraProjectionMatrix, cameraViewMatrix, clamp, cos, dot, exp, float, Fn, fract, If, instanceIndex, int, ivec2, length, max, min, normalize,
  positionGeometry, pow, screenUV, sin, smoothstep, step, texture, textureLoad, varying, vec2, vec3, vec4,
} = tsl;

const SPAN = 1.8;
const CREST = { along: 220, across: 12, layers: 5, near: 5, far: 300 };
const FALLS = { rays: 120, rings: 34, near: 8, far: 100, life: 2.6, tall: 3 };
const TOWN = 900;

const from = shared(new THREE.Vector4(0, -1e4, 0, -99));
const power = shared(0);
const reach = shared(1);
const heading = shared(0);
const clock = shared(0);

const since = (at: N) => clock.sub(from.w).sub(length(at.sub(from.xyz)).div(CALL_SPEED));
const toward = (angle: N) => vec3(sin(angle), 0, cos(angle).negate());

export const blastWind = Fn(([world, place]: N[]) => {
  const shift = vec3(0).toVar();
  If(power.greaterThan(0), () => {
    const out = place.xyz.sub(from.xyz);
    const age = since(place.xyz);
    const height = max(world.y.sub(place.y), 0).div(12);
    const kick = exp(age.mul(-1.9)).mul(sin(age.mul(7.5))).mul(step(0, age)).mul(smoothstep(reach, reach.mul(0.4), length(out)));
    shift.assign(vec3(out.x, 0, out.z).div(max(length(out), 1)).mul(height.mul(height)).mul(kick).mul(power).mul(1.5));
  });
  return shift;
});

function veil(vertex: N, colour: N) {
  const m = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, depthTest: false, side: THREE.DoubleSide });
  m.fog = false;
  m.vertexNode = vertex;
  m.colorNode = colour;
  return m;
}

function drawn(geometry: THREE.BufferGeometry, material: THREE.Material) {
  const mesh = new THREE.Mesh(geometry, material);
  mesh.frustumCulled = false;
  mesh.renderOrder = 2;
  return mesh;
}

export class Blast {
  readonly group = new THREE.Group();
  private readonly shade: Shade;

  constructor(private readonly env: Environment, private readonly terrain: Terrain, private readonly depth: N) {
    this.shade = new Shade(env, terrain);
    const crest = this.crest();
    crest.onBeforeRender = () => this.shade.follow();
    this.group.add(crest, this.falls());
  }

  private lit(p: N) {
    const { env } = this;
    const mu = dot(normalize(p.sub(cameraPosition)), env.sunDir);
    const forward = float(0.42).div(pow(float(1.36).sub(mu.mul(1.2)), 1.5));
    return env.sunColor.mul(this.shade.open(p)).mul(forward.mul(0.055).add(0.17));
  }

  private before(z: N, soft: number) {
    return clamp(z.sub(this.depth.sample(screenUV).r).mul(soft), 0, 1);
  }

  private crest() {
    const { env, terrain } = this;
    const { along, across, layers, near } = CREST;
    const world = varying(vec3(0));
    const body = varying(vec4(0));
    const tone = varying(vec3(0));
    const vertex = Fn(() => {
      const layer = float(instanceIndex);
      const v = positionGeometry.y;
      const angle = heading.add(positionGeometry.x.sub(0.5).mul(SPAN * 2));
      const dir = toward(angle);
      const front = clock.sub(from.w).mul(CALL_SPEED).toVar();
      const rough = (texture(env.noise, vec2(angle.mul(2.3), layer.mul(0.31).add(0.13))).level(0) as N).r;
      const r = front.sub(layer.mul(1.1)).sub(rough.mul(front.mul(0.05).add(2))).sub(v.mul(front.mul(0.07).add(7))).max(0.1);
      const xz = from.xz.add(dir.xz.mul(r));
      const ground = terrain.quickHeight(xz);
      const lumps = (texture(env.noise, xz.div(31)).level(0) as N).r;
      const fade = smoothstep(reach, reach.mul(0.3), front).mul(smoothstep(near, near * 3, front));
      const profile = smoothstep(0, 0.2, v).mul(pow(v.oneMinus(), 1.25)).mul(1.3);
      const side = smoothstep(0.05, 0.24, positionGeometry.x.sub(0.5).abs());
      const height = power.mul(layer.mul(0.22).add(0.64)).mul(lumps.mul(1.35).add(0.13)).mul(side.mul(0.74).add(0.26));
      const p = vec3(xz.x, ground.add(height.mul(profile)).sub(0.08), xz.y);
      const centre = cameraViewMatrix.mul(vec4(p, 1)).xyz;
      world.assign(p);
      body.assign(vec4(v, fade.mul(step(1e-3, power)).mul(side.mul(0.45).add(0.08)), centre.z, layer));
      tone.assign(this.lit(p));
      return cameraProjectionMatrix.mul(vec4(centre.mul(step(front, reach)), 1));
    })();
    const colour = Fn(() => {
      const shift = body.w.mul(0.37);
      const dust = (q: N) => {
        const coarse = (texture(env.noise, q.xz.div(9.5).add(shift).add(vec2(0, q.y.div(7)))).level(0) as N).r;
        const fine = (texture(env.noise, q.xz.div(3.3).add(vec2(q.y.div(2.6), shift))).level(0) as N).g;
        return coarse.mul(0.62).add(fine.mul(0.42));
      };
      const thick = dust(world);
      const relief = thick.sub(dust(world.add(env.sunDir.mul(0.8)))).mul(2.2);
      const edge = smoothstep(0, 0.14, body.x).mul(smoothstep(1, 0.3, body.x));
      const ridge = smoothstep(0.42, 0.16, body.x);
      const holes = body.w.mul(0.085).add(ridge.mul(0.17)).add(0.2);
      const alpha = smoothstep(holes, holes.add(0.42), thick).mul(edge).mul(body.y).mul(body.w.mul(-0.13).add(0.78)).mul(this.before(body.z, 0.35)).mul(smoothstep(2, 8, body.z.negate()));
      return vec4(tone.mul(clamp(relief.add(0.85), 0.25, 1.6)).add(env.ambientHere.mul(0.45)), alpha);
    })();
    const plane = new THREE.PlaneGeometry(1, 1, along, across).translate(0.5, 0.5, 0);
    const g = new THREE.InstancedBufferGeometry();
    g.setAttribute('position', plane.getAttribute('position'));
    g.setIndex(plane.getIndex());
    g.instanceCount = layers;
    return drawn(g, veil(vertex, colour));
  }

  private falls() {
    const { env, terrain } = this;
    const { rays, rings, near, far, life, tall } = FALLS;
    const corner = varying(positionGeometry.xy);
    const body = varying(vec4(0));
    const tone = varying(vec3(0));
    const vertex = Fn(() => {
      const seed = tsl.hash(instanceIndex);
      const other = fract(seed.mul(71.7));
      const ray = float(instanceIndex.mod(rays)).add(seed).div(rays);
      const ring = float(instanceIndex.div(rays)).add(other).div(rings);
      const dir = toward(heading.add(ray.mul(2).sub(1).mul(SPAN)));
      const xz = from.xz.add(dir.xz.mul(pow(float(far / near), ring).mul(near)));
      const ground = terrain.quickHeight(xz);
      const top = textureLoad(terrain.umbra.canopy, ivec2(clamp(xz.add(HALF).div(GRID / CANOPY), 0, CANOPY - 1)), int(0)).r;
      const room = top.sub(ground);
      const age = since(vec3(xz.x, top, xz.y));
      const u = age.div(life);
      const shown = step(tall, room).mul(step(0, u)).mul(step(u, 1)).mul(step(1e-3, power));
      const lead = min(age.mul(age).mul(3.4).add(age.mul(1.5)), room);
      const tail = min(age.sub(0.5).max(0).pow(2).mul(1.9), room);
      const high = lead.sub(tail).mul(0.6).add(0.9);
      const wide = other.mul(0.7).add(0.45).mul(u.mul(1.3).add(0.6));
      const p = vec3(xz.x, top.sub(lead.add(tail).mul(0.5)).sub(0.4), xz.y).add(vec3(1.4, 0, 0.9).mul(max(age, 0)).mul(seed.add(0.5)));
      const centre = cameraViewMatrix.mul(vec4(p, 1)).xyz.add(vec3(0, 0, 1.7));
      const c = positionGeometry.xy;
      const d = centre.z.negate();
      const side = smoothstep(0.15, 0.54, centre.x.abs().div(d.max(1)));
      const fall = smoothstep(0, 0.08, u).mul(pow(u.oneMinus().max(0), 1.4)).mul(smoothstep(3, 10, d)).mul(smoothstep(far, far * 0.25, d));
      body.assign(vec4(fall.mul(side.mul(0.48).add(0.09)), seed, centre.z, u));
      tone.assign(env.aerial(this.lit(vec3(p.x, ground.add(0.1), p.z)).mul(0.5).add(env.lit(vec3(0, 1, 0), p).mul(0.27)), p));
      const plumb = cameraViewMatrix.mul(vec4(0, 1, 0, 0)).xy;
      const down = normalize(plumb.add(vec2(0, 1e-3)));
      const tallness = high.mul(length(plumb)).max(wide);
      corner.assign(c.mul(vec2(wide, high)));
      return cameraProjectionMatrix.mul(vec4(centre.add(vec3(vec2(down.y, down.x.negate()).mul(c.x.mul(wide)).add(down.mul(c.y.mul(tallness))), 0)).mul(shown), 1));
    })();
    const plain = varying(positionGeometry.xy);
    const colour = Fn(() => {
      const grain = corner.mul(vec2(0.13, 0.045)).add(vec2(body.y, fract(body.y.mul(31.7)))).add(vec2(0, body.w.mul(0.16)));
      const coarse = (texture(env.noise, grain).level(0) as N).r;
      const fine = (texture(env.noise, grain.mul(3.7)).level(0) as N).g;
      const mass = pow(plain.x.mul(plain.x).oneMinus(), 2).mul(smoothstep(-1, -0.35, plain.y)).mul(smoothstep(1, -0.2, plain.y));
      const alpha = smoothstep(0.34, 0.95, coarse.mul(0.7).add(fine.mul(0.45))).mul(mass).mul(body.x).mul(0.5).mul(this.before(body.z, 0.3));
      return vec4(tone, alpha);
    })();
    const g = new THREE.InstancedBufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]), 3));
    g.setIndex([0, 1, 2, 0, 2, 3]);
    g.instanceCount = rays * rings;
    return drawn(g, veil(vertex, colour));
  }

  clear() {
    power.value = 0;
  }

  update(now: number) {
    clock.value = now;
  }

  send(at: { x: number; y: number; z: number; radius: number; light: number }, course: number, now: number) {
    if (at.radius > TOWN) return;
    from.value.set(at.x, at.y, at.z, now);
    heading.value = course;
    reach.value = Math.min(CREST.far, at.radius * 1.4);
    power.value = 0.45 + 0.75 * at.light;
  }
}
