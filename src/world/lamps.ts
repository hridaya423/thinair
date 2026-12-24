import * as THREE from 'three/webgpu';
import { tsl, type N } from '../core/tsl';
import { mulberry } from '../core/math';
import type { Environment } from './env';
import { mirrored } from './rays';
import { surroundings } from './surround';
import type { Terrain } from './terrain';

const {
  abs, atan, attribute, cameraPosition, cameraProjectionMatrix, clamp, cos, cross, dot, exp, float, floor, Fn, fract, length,
  max, min, mix, normalize, positionGeometry, positionWorld, pow, sin, smoothstep, step, texture, uv, varying, vec2, vec3, vec4, viewportSize,
} = tsl;

export type LampKind = 'window' | 'arch' | 'lamp' | 'chair' | 'beacon';

export interface LampSeed {
  x: number;
  y: number;
  z: number;
  yaw: number;
  width: number;
  height: number;
  kind: LampKind;
  owner: number;
}

const CELL = 24;
const GLOW = 2048;
const SPAN = 4096;
const NEVER = 1e9;
const dusk = (env: Environment) => smoothstep(0, 3.2, env.sunEl).oneMinus();
const KIND: Record<LampKind, number> = { window: 0, arch: 0.25, lamp: 1, chair: 2, beacon: 3 };

export class Lamps {
  readonly count: number;
  readonly litAt: Float32Array;
  readonly group = new THREE.Group();
  litCount = 0;
  private readonly cells = new Map<number, number[]>();
  private readonly litAttribute: THREE.InstancedBufferAttribute;
  private readonly glow: THREE.RenderTarget;
  private readonly stamps: THREE.InstancedMesh;
  private readonly stampScene = new THREE.Scene();
  private readonly stampCamera = new THREE.OrthographicCamera(-SPAN / 2, SPAN / 2, SPAN / 2, -SPAN / 2, 0, 10);
  private readonly pending: number[] = [];
  private readonly waiting: number[] = [];
  private cleared = false;
  private readonly mesh: THREE.Mesh;
  private reveal: N;
  private readonly matrix = new THREE.Matrix4();
  private readonly tint = new THREE.Color();

  constructor(private readonly env: Environment, readonly seeds: LampSeed[]) {
    const n = seeds.length;
    this.count = n;
    this.litAt = new Float32Array(n).fill(NEVER);
    const place = new Float32Array(n * 4);
    const size = new Float32Array(n * 4);
    const rise = new Float32Array(n);
    const lowest = new Map<number, number>();
    for (const s of seeds) lowest.set(s.owner, Math.min(lowest.get(s.owner) ?? Infinity, s.y));
    const random = mulberry(41);
    seeds.forEach((s, i) => {
      place.set([s.x, s.y, s.z, s.yaw], i * 4);
      size.set([s.width, s.height, random(), KIND[s.kind]], i * 4);
      rise[i] = s.y - lowest.get(s.owner)!;
      const k = this.key(s.x, s.z);
      const list = this.cells.get(k);
      if (list) list.push(i);
      else this.cells.set(k, [i]);
    });
    const g = new THREE.InstancedBufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-0.5, -0.5, 0, 0.5, -0.5, 0, 0.5, 0.5, 0, -0.5, 0.5, 0]), 3));
    g.setAttribute('uv', new THREE.BufferAttribute(new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]), 2));
    g.setIndex([0, 1, 2, 0, 2, 3]);
    g.setAttribute('place', new THREE.InstancedBufferAttribute(place, 4));
    g.setAttribute('size', new THREE.InstancedBufferAttribute(size, 4));
    g.setAttribute('rise', new THREE.InstancedBufferAttribute(rise, 1));
    this.litAttribute = new THREE.InstancedBufferAttribute(this.litAt, 1);
    g.setAttribute('lit', this.litAttribute);
    g.instanceCount = n;
    this.mesh = new THREE.Mesh(g, this.glass());
    this.mesh.frustumCulled = false;
    this.group.add(this.mesh);

    this.glow = new THREE.RenderTarget(GLOW, GLOW, {
      type: THREE.HalfFloatType, format: THREE.RGBAFormat, depthBuffer: false, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter,
    });
    const splat = new THREE.MeshBasicNodeMaterial({ transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, depthTest: false });
    splat.fragmentNode = Fn(() => {
      const d = length(uv().sub(0.5)).mul(2);
      const f = pow(clamp(d.oneMinus(), 0, 1), 2.4);
      const c = tsl.varyingProperty('vec3', 'vInstanceColor') as N;
      return vec4(c.x.mul(f), c.x.mul(f).mul(c.y), 0, 1);
    })();
    this.stamps = new THREE.InstancedMesh(new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2), splat, 512);
    this.stamps.setColorAt(0, this.tint);
    this.stamps.frustumCulled = false;
    this.stampScene.add(this.stamps);
    this.stampCamera.up.set(0, 0, -1);
    this.stampCamera.position.set(0, 5, 0);
    this.stampCamera.lookAt(0, 0, 0);
    env.glow = (world: N) => {
      const g = texture(this.glow.texture, world.xz.add(SPAN / 2).div(SPAN), 0).rg as N;
      const level = g.y.div(g.x.max(1e-4)).mul(100).add(1100);
      const near = exp(abs(world.y.sub(level)).mul(-0.055));
      return vec3(1.0, 0.5, 0.17).mul(g.x).mul(near).mul(env.lamp).mul(dusk(env)).mul(0.36);
    };
  }

  shelter(terrain: Terrain) {
    const m = terrain.shade(this.mesh.material as THREE.Material);
    const open = (m as N).sunlightNode;
    (m as N).sunlightNode = Fn(([shadow]: N[]) => open(shadow).mul(this.reveal));
    this.mesh.receiveShadow = true;
  }

  private key(x: number, z: number) {
    return (Math.floor(x / CELL) + 256) * 512 + Math.floor(z / CELL) + 256;
  }

  private glass() {
    const { env } = this;
    const m = new THREE.MeshPhysicalNodeMaterial({ metalness: 0, side: THREE.DoubleSide });
    const pane = paneFields();
    const { at, extent, kind, out, pick, rise } = pane;
    m.positionNode = billboard(pane, env);
    const view = normalize(positionWorld.sub(cameraPosition));
    const distance = length(positionWorld.sub(cameraPosition));
    const daylight = smoothstep(3.2, 9, env.sunEl).mul(step(kind, 0.25));
    const isLamp = step(0.5, kind);
    const lampish = isLamp.oneMinus();
    const sash = sashes(pane, env);
    const drapes = curtains(pane, view, daylight);
    const shade = rollerBlind(pane, sash);
    const room = litRoom(pane, view, drapes.drape);
    const { blind } = shade;
    const ajar = step(0.94, pick(37.7)).mul(step(0.9, extent.y)).mul(step(sash.leaf, 0.5)).mul(lampish);
    const glass = lampish.mul(ajar.oneMinus()).mul(blind.oneMinus()).mul(sash.clear);
    const quiet = smoothstep(145, 390, distance);
    const panes = dayColour(room, drapes, shade, sash, ajar);
    const r = length(at.sub(0.5)).mul(2);
    const lit = mix(windowLight(pane, room, distance), lampOrb(r), isLamp);
    const { woken, ramp } = ignition(pane, env);
    this.reveal = revealShade(pane, env);
    m.colorNode = vec4(mix(panes, vec3(0.12, 0.11, 0.1), quiet.mul(0.91)).mul(lampish), 1);
    m.emissiveNode = lit.mul(ramp).mul(brightness(pane, isLamp, env)).mul(dusk(env)).mul(blind.mul(lampish).mul(0.78).oneMinus());
    m.normalNode = tsl.transformNormalToView(bentGlass(pane, sash, daylight, distance));
    m.roughnessNode = mix(float(1), sash.hung(53).mul(0.145).add(0.027), glass);
    m.iorNode = float(2.04);
    const lintel = smoothstep(0.0, 0.67, at.y.oneMinus().mul(extent.y)).mul(0.73).add(0.27);
    m.specularIntensityNode = glass.mul(lintel);
    (m as N).envNode = surroundings((dir, rough) => mix(mirrored(dir, out, pick(41.3), rough, glass, env.frame, () => this.opposite(dir, rise)), env.around(dir).div(Math.PI), smoothstep(0.5, 0.98, rough)));
    m.alphaTestNode = float(0.5);
    m.opacityNode = mix(archOutline(pane, isLamp), step(r, 0.98).mul(woken).mul(step(0.001, dusk(env))), isLamp);
    return m;
  }

  private opposite(dir: N, rise: N): N {
    const { env } = this;
    return Fn(() => {
      const bearing = atan(dir.x, dir.z).div(Math.PI * 2);
      const slope = dir.y.div(length(dir.xz).max(0.05));
      const rows = texture(env.noise, vec2(bearing.mul(3).add(positionWorld.x.add(positionWorld.z).div(190)), 0.37), 0).rg as N;
      const block = floor(bearing.mul(34).add(positionWorld.x.sub(positionWorld.z).div(23)));
      const height = fract(sin(block.mul(12.9898)).mul(4375.85)).mul(10).add(rows.r.mul(6));
      const skyline = height.sub(rise).div(85).max(rows.g.mul(0.105).sub(0.13));
      const sky = env.skyRadiance(normalize(vec3(dir.x, dir.y.max(0).add(0.17), dir.z)));
      const glazed = step(0.62, fract(slope.mul(38).add(rise).div(2.8))).mul(step(0.5, fract(bearing.mul(210))));
      const facade = mix(vec3(0.19, 0.13, 0.081), vec3(0.16, 0.24, 0.33), glazed).mul(env.ambientUp).div(Math.PI);
      const shade = smoothstep(0.42, 0.62, rows.r.add(rows.g.sub(0.5).mul(0.6)));
      const snow = env.ambientUp.mul(0.9).add(env.sunColor.mul(max(env.sunDir.y, 0)).mul(shade).mul(0.9)).div(Math.PI);
      const foot = rise.add(1.5).div(-38).add(rows.r.sub(0.5).mul(0.17));
      const ridge = texture(env.noise, vec2(bearing.mul(2), 0.22), 1).rg as N;
      const peak = ridge.x.mul(0.2).add(ridge.y.mul(0.09)).add(sin(bearing.mul(44)).mul(0.051));
      const gully = texture(env.noise, vec2(bearing.mul(5).sub(dir.y.mul(0.23)), dir.y.mul(0.29)), 1).rg as N;
      const scree = smoothstep(0.35, 0.69, gully.r.add(gully.g.mul(0.23)).add(slope.sub(peak).mul(0.74)));
      const rock = mix(env.ambientUp.mul(vec3(0.35 / Math.PI)), snow, scree);
      const overhead = env.highCloud.reflection(positionWorld, dir, sky);
      const hills = mix(rock, overhead, smoothstep(-0.006, 0.006, slope.sub(peak)));
      const street = mix(snow.mul(0.67), facade, smoothstep(foot.sub(0.015), foot.add(0.015), slope));
      // Direct specular is already shaded by the lintel, cloud and building
      // shadows. A second solar highlight here shone even on shaded glass.
      return mix(street, hills, smoothstep(skyline.sub(0.012), skyline.add(0.012), slope));
    })();
  }

  forNear(x: number, z: number, radius: number, visit: (i: number, d: number) => void) {
    const r = Math.ceil(radius / CELL);
    for (let i = -r; i <= r; i++) {
      for (let j = -r; j <= r; j++) {
        const list = this.cells.get(this.key(x + i * CELL, z + j * CELL));
        if (!list) continue;
        for (const k of list) {
          const s = this.seeds[k];
          const d = Math.hypot(s.x - x, s.z - z);
          if (d <= radius) visit(k, d);
        }
      }
    }
  }

  isLit(i: number) {
    return this.litAt[i] < NEVER;
  }

  light(i: number, at: number) {
    if (this.litAt[i] < NEVER) return false;
    this.litAt[i] = at;
    this.litCount++;
    this.litAttribute.addUpdateRange(i, 1);
    this.litAttribute.needsUpdate = true;
    this.waiting.push(i);
    return true;
  }

  restore(bits: Uint8Array) {
    for (let i = 0; i < this.count; i++) {
      if (!(bits[i >> 3] & (1 << (i & 7))) || this.litAt[i] < NEVER) continue;
      this.litAt[i] = -100;
      this.litCount++;
      this.pending.push(i);
    }
    this.litAttribute.clearUpdateRanges();
    this.litAttribute.needsUpdate = true;
  }

  snapshot() {
    const bits = new Uint8Array(Math.ceil(this.count / 8));
    for (let i = 0; i < this.count; i++) if (this.litAt[i] < NEVER) bits[i >> 3] |= 1 << (i & 7);
    return bits;
  }

  update(renderer: THREE.WebGPURenderer, now: number) {
    for (let i = this.waiting.length - 1; i >= 0; i--) {
      if (this.litAt[this.waiting[i]] > now) continue;
      this.pending.push(this.waiting[i]);
      this.waiting[i] = this.waiting[this.waiting.length - 1];
      this.waiting.pop();
    }
    if (!this.pending.length && this.cleared) return;
    const n = Math.min(512, this.pending.length);
    for (let k = 0; k < n; k++) {
      const s = this.seeds[this.pending[this.pending.length - 1 - k]];
      const lamp = KIND[s.kind] >= 1;
      const size = lamp ? 34 : 15 + Math.min(12, s.width * s.height * 1.6);
      const reach = lamp ? 0 : 3.5;
      this.matrix.makeScale(size, 1, size).setPosition(s.x + Math.sin(s.yaw) * reach, 0, s.z + Math.cos(s.yaw) * reach);
      this.stamps.setMatrixAt(k, this.matrix);
      const power = s.kind === 'lamp' ? Math.min(1, s.width * s.height / 0.09) : 1;
      this.tint.setRGB(lamp ? 1.7 * power : 0.3 + Math.min(0.5, s.width * s.height * 0.07), (s.y - 1100) / 100, 0);
      this.stamps.setColorAt(k, this.tint);
    }
    this.pending.length -= n;
    this.stamps.count = n;
    this.stamps.instanceMatrix.needsUpdate = true;
    if (this.stamps.instanceColor) this.stamps.instanceColor.needsUpdate = true;
    const auto = renderer.autoClear;
    renderer.autoClear = !this.cleared;
    renderer.setRenderTarget(this.glow);
    renderer.render(this.stampScene, this.stampCamera);
    renderer.setRenderTarget(null);
    renderer.autoClear = auto;
    this.cleared = true;
  }
}

function paneFields() {
  const place = attribute('place', 'vec4');
  const size = attribute('size', 'vec4');
  const lit = varying(attribute('lit', 'float'));
  const seed = varying(size.z);
  const kind = varying(size.w);
  const extent = varying(size.xy);
  const rise = varying(attribute('rise', 'float'));
  const c = cos(place.w);
  const s = sin(place.w);
  const right = varying(vec3(c, 0, s.negate()));
  const out = varying(vec3(s, 0, c));
  const shrink = varying(float(1));
  return { place, size, lit, seed, kind, extent, rise, right, out, shrink, at: uv(), pick: (k: number) => fract(seed.mul(k)) };
}

type Pane = ReturnType<typeof paneFields>;

function billboard({ place, size, right, out, shrink }: Pane, env: Environment) {
  const flat = positionGeometry.xy;
  return Fn(() => {
    const centre = place.xyz;
    const toEye = cameraPosition.sub(centre);
    const d = length(toEye);
    const pixel = d.mul(2).div(cameraProjectionMatrix.element(1).y).div(viewportSize.y).abs();
    const on = step(attribute('lit', 'float'), env.time);
    const least = pixel.mul(1.9).mul(on).mul(dusk(env));
    const w = max(size.x, least);
    const h = max(size.y, least);
    shrink.assign(size.x.mul(size.y).div(w.mul(h)));
    const lampish = step(0.5, size.w);
    const view = normalize(toEye);
    const vr = normalize(cross(vec3(0, 1, 0), view));
    const vu = cross(view, vr);
    const wall = right.mul(flat.x.mul(w)).add(vec3(0, 1, 0).mul(flat.y.mul(h))).add(out.mul(0.015));
    const round = vr.mul(flat.x.mul(w)).add(vu.mul(flat.y.mul(h)));
    return centre.add(mix(wall, round, lampish)).add(out.mul(d.mul(0.0006).min(0.4)).mul(lampish.oneMinus()));
  })();
}

function ignition({ lit, seed }: Pane, env: Environment) {
  const age = env.time.sub(lit);
  const woken = step(0, age);
  const ramp = Fn(() => {
    const strike = exp(age.max(0).mul(-7)).mul(1.8);
    const stutter = mix(step(0.45, fract(sin(floor(age.mul(26)).add(seed.mul(91))).mul(437.5))), 1, smoothstep(0.05, 0.32, age));
    return woken.mul(stutter).mul(smoothstep(0, 0.12, age).add(strike));
  })();
  return { woken, ramp };
}

function litRoom({ at, extent, seed, right, out }: Pane, view: N, drape: N) {
  return Fn(() => {
    const dir = vec3(dot(view, right), view.y, dot(view, out).negate().max(0.02));
    const p = vec3(at.x.sub(0.5).mul(extent.x), at.y.sub(0.5).mul(extent.y), 0);
    const half = vec3(1.9, 1.35, 1.8);
    const o = p.add(vec3(seed.sub(0.5).mul(1.4), 0.15, 0));
    const { t, hit, back, floorHit } = boxHit(o, dir, half);
    const bulb = vec3(seed.mul(7.3).sin().mul(0.8), 0.55, 1.9);
    const d = length(hit.sub(bulb));
    const spread = float(1.4).div(d.mul(d).add(0.7));
    const surface = furnishing(seed, hit, back, floorHit).mul(mix(float(0.5), 1, back).mul(cornerShade(hit, half)));
    const shade = float(0.3).div(length(o.add(dir.mul(dot(bulb.sub(o), dir))).sub(bulb)).pow(2).mul(9).add(0.12)).mul(step(dot(bulb.sub(o), dir), t)).min(1.5);
    const inside = surface.mul(spread.mul(1.25).add(0.06)).add(vec3(1, 0.75, 0.45).mul(shade));
    return mix(inside, vec3(0.9, 0.55, 0.3).mul(sin(at.x.mul(extent.x).mul(58)).mul(0.09).add(0.45)), drape);
  })();
}

function boxHit(o: N, dir: N, half: N) {
  const inv = vec3(1).div(dir.add(vec3(1e-4)));
  const tx = max(half.x.sub(o.x).mul(inv.x), half.x.negate().sub(o.x).mul(inv.x));
  const ty = max(half.y.sub(o.y).mul(inv.y), half.y.negate().sub(o.y).mul(inv.y));
  const tz = float(3.6).mul(inv.z);
  const t = min(tx, min(ty, tz));
  const hit = o.add(dir.mul(t));
  return { t, hit, back: step(tz, min(tx, ty)), floorHit: step(ty, min(tx, tz)).mul(step(hit.y, 0)) };
}

function furnishing(seed: N, hit: N, back: N, floorHit: N) {
  const hue = fract(seed.mul(17.31));
  const paper = mix(vec3(0.95, 0.72, 0.45), mix(vec3(0.75, 0.42, 0.24), vec3(0.62, 0.66, 0.5), step(0.6, hue)), step(0.35, hue));
  const wood = vec3(0.42, 0.23, 0.11);
  const furniture = back.mul(step(hit.y, fract(seed.mul(53.7)).mul(1.1).sub(0.95))).mul(step(abs(hit.x.sub(seed.mul(2.6).sub(1.3))), 0.75));
  const picture = back.mul(step(abs(hit.x.add(0.5)), 0.3)).mul(step(abs(hit.y.sub(0.35)), 0.24));
  return mix(paper, wood, floorHit).mul(furniture.mul(0.85).oneMinus()).mul(picture.mul(0.6).oneMinus());
}

function cornerShade(hit: N, half: N) {
  const q = abs(hit.sub(vec3(0, 0, 1.8))).div(half);
  return smoothstep(0.55, 1, q.x).add(smoothstep(0.55, 1, q.y)).add(smoothstep(0.55, 1, q.z)).sub(1).clamp(0, 1).mul(0.6).oneMinus();
}

function windowLight({ seed }: Pane, room: N, distance: N) {
  const tone = mix(vec3(1.0, 0.44, 0.13), vec3(1.0, 0.6, 0.27), fract(seed.mul(11.7)));
  const far = smoothstep(30, 110, distance);
  const burn = fract(seed.mul(57.3)).pow(1.6).mul(1.15).add(0.18);
  return mix(room.mul(tone).mul(1.7), tone.mul(0.85), far).mul(burn);
}

function lampOrb(r: N) {
  const orb = exp(r.mul(r).mul(-7)).mul(3.2).add(exp(r.mul(-3.2)).mul(0.5)).mul(smoothstep(1, 0.7, r));
  return vec3(1.0, 0.55, 0.2).mul(orb);
}

function brightness({ shrink }: Pane, isLamp: N, env: Environment) {
  return env.lamp.mul(mix(float(0.62), 1.55, isLamp)).mul(shrink.pow(mix(float(0.75), 0.42, isLamp)));
}

function archOutline({ at, extent, kind }: Pane, isLamp: N) {
  const arched = step(0.1, kind).mul(isLamp.oneMinus());
  const crown = vec2(at.x.sub(0.5).mul(extent.x), at.y.sub(1).mul(extent.y).add(extent.x.mul(0.5)).max(0));
  return mix(1, step(length(crown), extent.x.mul(0.5)), arched);
}

function sashes({ at, extent, seed, pick }: Pane, env: Environment) {
  const wave = (texture(env.noise, at.mul(extent).mul(0.23).add(vec2(pick(5.7), pick(9.1))), 0).rg as N).sub(0.5);
  const leaves = step(0.9, extent.x).add(step(2, extent.x)).add(1);
  const leaf = floor(at.x.mul(leaves).min(leaves.sub(0.001)));
  const hung = (k: number) => fract(seed.mul(k).add(leaf.mul(0.618)));
  const local = vec2(fract(at.x.mul(leaves)), at.y).sub(0.5);
  const edge = abs(local).negate().add(0.5).mul(vec2(extent.x.div(leaves), extent.y));
  const ice = smoothstep(0.21, 0.02, edge.x.add(edge.y.mul(0.67)).add(wave.r.mul(0.17))).mul(pick(67.1));
  const clear = smoothstep(0.006, 0.05, min(edge.x, edge.y)).mul(ice.oneMinus());
  return { wave, leaf, hung, local, ice, clear };
}

type Sash = ReturnType<typeof sashes>;

function bentGlass({ right, out }: Pane, { wave, hung, local }: Sash, daylight: N, distance: N) {
  const tilt = step(0.98, hung(991)).mul(hung(427).mul(0.42).add(0.17));
  const bow = local.mul(vec2(0.047, 0.079)).add(vec2(hung(713), hung(379)).sub(0.5).mul(vec2(0.105, 0.071))).add(wave.mul(0.016));
  const rake = hung(97).sub(0.5).mul(0.098).mul(daylight);
  const flatness = mix(0.46, 1, smoothstep(90, 130, distance));
  return normalize(out.add(right.mul(bow.x).add(vec3(0, bow.y.add(rake), 0)).mul(flatness)).add(vec3(0, tilt, 0)));
}

function curtains({ at, extent, seed, right, out, pick }: Pane, view: N, daylight: N) {
  const track = fract(seed.mul(73.9)).mul(0.25).add(0.045);
  const fabric = at.add(vec2(dot(view, right), view.y).mul(track.div(dot(view, out).abs().max(0.35))).div(extent.max(vec2(0.25))));
  const drape = smoothstep(0.03, 0, abs(fabric.x.sub(0.5)).negate().add(0.5).sub(fract(seed.mul(13.7)).mul(0.24).add(0.03)))
    .mul(step(0.92, fract(seed.mul(29.1)))).toVar();
  const fold = sin(fabric.x.mul(extent.x).mul(48).add(sin(fabric.y.mul(extent.y).mul(2.3).add(pick(3.1).mul(6))).mul(1.3)));
  const parted = step(0.6, pick(53.1)).mul(pick(67.9)).mul(0.34);
  const net = step(pick(19.3), 0.44).mul(smoothstep(-0.02, 0.02, pick(43.7).mul(2.1).add(0.35).sub(fabric.y))).mul(smoothstep(-0.01, 0.01, abs(fabric.x.sub(pick(7.7).mul(0.5).add(0.25))).sub(parted)));
  const dyed = mix(vec3(0.4, 0.38, 0.34), mix(vec3(0.24, 0.07, 0.05), vec3(0.19, 0.14, 0.085), step(0.5, pick(83.3))), step(0.45, pick(47.9)));
  const linen = mix(vec3(0.51, 0.56, 0.6), vec3(0.96, 0.89, 0.76), pick(9.47));
  const cloth = mix(linen.mul(fold.mul(0.16).add(0.83)), dyed.mul(fold.mul(0.22).add(0.78)), drape);
  const drawn = smoothstep(0.03, -0.03, fabric.x.sub(pick(32.7).mul(0.75).add(0.14))).mul(step(0.45, pick(13.5))).mul(daylight);
  return { drape, net, cloth, drawn, linen: linen.mul(fold.mul(0.12).add(0.76)), sheer: pick(81.3).mul(0.3).add(0.6) };
}

function rollerBlind({ at, extent, pick }: Pane, { hung }: Sash) {
  const bottom = pick(61.1).mul(0.82).oneMinus().add(hung(419).sub(0.5).mul(0.58));
  const drop = at.y.sub(bottom).mul(extent.y);
  const slat = drop.mul(16);
  const slats = mix(step(0.22, fract(slat)).mul(0.4).add(0.6), 0.91, smoothstep(0.16, 0.66, tsl.fwidth(slat)));
  const awning = mix(vec3(0.63, 0.57, 0.47), mix(vec3(0.17, 0.22, 0.21), vec3(0.25, 0.08, 0.045), step(0.7, pick(71.9))), step(0.4, pick(31.7)));
  return {
    blind: step(0.79, pick(23.9)).mul(smoothstep(-0.012, 0.012, drop)),
    slatted: awning.mul(slats).mul(smoothstep(0.035, 0.052, drop).mul(0.68).add(0.32)),
  };
}

function dayColour(room: N, { drape, net, cloth, drawn, linen, sheer }: ReturnType<typeof curtains>, { blind, slatted }: ReturnType<typeof rollerBlind>, { ice, clear }: Sash, ajar: N) {
  const recess = room.mul(sheer.sub(0.6).mul(0.36).add(0.03)).add(0.012);
  const screen = max(max(drape, blind), net.mul(0.92));
  const gauze = mix(cloth, slatted, blind).mul(sheer);
  const curtain = mix(gauze, linen, drawn.mul(blind.oneMinus()));
  const roomDay = mix(recess, curtain, screen.max(drawn));
  const frame = mix(vec3(0.028, 0.021, 0.017), vec3(0.8), ice);
  return mix(frame, mix(roomDay, recess.mul(0.36), ajar), clear);
}

function revealShade({ at, extent, right }: Pane, env: Environment) {
  const sunSide = dot(env.sunDir, right);
  return smoothstep(0.0, 0.05, at.y.oneMinus().mul(extent.y).sub(max(env.sunDir.y, 0.05).mul(0.14)))
    .mul(smoothstep(0.0, 0.03, mix(at.x, at.x.oneMinus(), step(0, sunSide)).mul(extent.x).sub(abs(sunSide).mul(0.1))));
}
