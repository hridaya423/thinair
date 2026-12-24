import * as THREE from 'three/webgpu';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import { mulberry } from '../../core/math';
import { Rigid } from '../../engine/motion';
import { shared, tsl, type N } from '../../core/tsl';
import type { Environment } from '../env';
import { gatePressure } from '../avalanche/wind';
import type { Site } from '../site';
import { loadModels } from '../models';
import type { Assets } from '../world';
import { BAY } from './bay';
import type { Layout } from './layout';

export { BAY };

const { attribute, length, mix, positionGeometry, sin, smoothstep, texture, uv, vec3 } = tsl;

export function finish(group: THREE.Group, env: Environment, plan: Layout, atlas: THREE.Texture) {
  const { left, right, y } = plan;
  const canvas = new THREE.PlaneGeometry(left.distanceTo(right), 2.46, 64, 10);
  const a = uv().x;
  const v = uv().y.oneMinus();
  const slack = a.mul(a.oneMinus()).mul(4);
  const wind = sin(a.mul(23).add(v.mul(2.4)).sub(env.time.mul(3))).mul(0.12).add(sin(a.mul(54).add(env.time.mul(1.26))).mul(0.063));
  const m = new THREE.MeshStandardNodeMaterial({ roughness: 0.9, side: THREE.DoubleSide });
  // The pressure wave arrives before the powder. Both hems remain tied to
  // the uprights while the centre snaps out and the lower edge flutters.
  const flutter = sin(a.mul(18).sub(v.mul(4.1)).add(env.time.mul(16))).mul(0.17)
    .add(sin(a.mul(47).add(v.mul(6.8)).sub(env.time.mul(22))).mul(0.074));
  const billow = wind.add(0.36).sub(gatePressure.mul(flutter.add(1.41)));
  const sag = wind.mul(0.33).sub(0.55).add(gatePressure.mul(flutter.mul(0.81).add(0.48)));
  m.positionNode = positionGeometry.add(vec3(0, slack.mul(sag), slack.mul(billow).mul(v.add(0.6))));
  m.normalNode = tsl.normalize(tsl.cross(tsl.dFdx(tsl.positionView), tsl.dFdy(tsl.positionView)));
  const ink = texture(atlas, tsl.vec2(a, v.mul(298 / 1536).add(0.501))).rgb;
  const backing = mix(vec3(0.089, 0.088, 0.075), ink, 0.21);
  const edge = tsl.min(a, a.oneMinus()).mul(left.distanceTo(right));
  const lip = tsl.min(v, v.oneMinus()).mul(2.46);
  const seam = smoothstep(0.054, 0.038, tsl.min(edge, lip));
  const loop = length(tsl.vec2(edge.sub(0.17), tsl.fract(v.mul(5)).sub(0.5).mul(0.492)));
  const pleat = sin(a.mul(104).add(v.mul(3)).add(wind.mul(6))).mul(0.082);
  const stain = texture(env.noise, tsl.vec2(edge, lip).mul(0.56)).r.mul(0.14);
  const dyed = tsl.frontFacing.select(ink, backing).mul(pleat.add(stain).add(0.84).sub(seam.mul(0.36)));
  const ring = mix(vec3(0.016), vec3(0.34, 0.33, 0.3), smoothstep(0.017, 0.026, loop));
  m.colorNode = mix(dyed, ring, smoothstep(0.046, 0.035, loop));
  const banner = new THREE.Mesh(canvas, m);
  banner.castShadow = banner.receiveShadow = true;
  banner.position.lerpVectors(left, right, 0.5).setY(y - 1.23);
  banner.rotation.y = Math.atan2(left.z - right.z, right.x - left.x);
  group.add(banner);
  const clamps = [];
  for (const p of [left, right]) {
    for (const height of [y + 0.05, y - 2.48, p.y + 2.1, p.y + 2.35]) {
      clamps.push(new THREE.CylinderGeometry(0.14, 0.14, 0.13, 12).translate(p.x, height, p.z));
    }
  }
  const collars = new THREE.Mesh(mergeGeometries(clamps), new THREE.MeshStandardMaterial({ color: 0x777c81, metalness: 0.46 }));
  collars.castShadow = collars.receiveShadow = true;
  group.add(collars);
}

interface StartHut {
  doors(open: number): void;
  lamps(lit: number, go: boolean): void;
}

const shelter = shared(1);
const local = shared(new THREE.Matrix4());

export const hutLight = tsl.Fn(() => {
  const fill = vec3(0).toVar();
  tsl.If(shelter.lessThan(1), () => {
    const p = local.mul(tsl.vec4(tsl.positionWorld, 1)).xyz;
    const n = local.mul(tsl.vec4(tsl.normalWorld, 0)).xyz;
    const lamp = vec3(-1.46, 1.2, -2.34).sub(p);
    const facing = tsl.dot(n, tsl.normalize(lamp)).max(0).add(0.16);
    const warmth = vec3(2.4, 1.14, 0.42).mul(facing).div(tsl.dot(lamp, lamp).add(0.36));
    const snow = n.y.negate().mul(0.27).sub(n.z.mul(0.14)).add(0.66);
    fill.assign(warmth.add(vec3(0.66, 0.81, 1).mul(snow)).mul(shelter.oneMinus()));
  });
  return fill;
})();

export async function loadHut(assets: Assets) {
  const map = (name: string) => assets.texture(`textures/start_${name}.webp`, { flip: false, clamp: name !== 'timber' });
  const [pieces, shut, open, timber] = await Promise.all([loadModels(assets, 'models/start.glb'), map('shut'), map('open'), map('timber')]);
  return { pieces, shut, open, timber };
}

type HutData = Awaited<ReturnType<typeof loadHut>>;

function air(env: Environment, opening: N) {
  const random = mulberry(1868);
  const parts: THREE.BufferGeometry[] = [];
  const card = (x: number, y: number, z: number, w: number, h: number, kind: number, strength: number) => {
    const g = new THREE.PlaneGeometry(w, h);
    const p = g.attributes.position;
    const a = new Float32Array(12);
    const phase = random() * 64;
    for (let i = 0; i < 4; i++) {
      p.setXYZ(i, p.getX(i) + x, p.getY(i) + y, z);
      a.set([kind, strength, phase], i * 3);
    }
    g.setAttribute('dust', new THREE.BufferAttribute(a, 3));
    parts.push(g);
  };
  for (const bay of [0, BAY]) {
    for (let i = 0; i < 29; i++) {
      const u = bay + random() * 2.39 - 1.195;
      const z = -3.24 + random() * 0.92;
      card(u, z * 0.485 - u * 0.069 + 0.126, z, 0.19 + random() * 0.43, 0.15 + random() * 0.18, 1, 0.031 + random() * 0.041);
    }
    for (const slit of [-0.846, -0.426, 0, 0.427, 1.036]) {
      const x = bay + slit;
      const reach = 1.24 + random() * 1.07;
      for (let i = 0; i < 15; i++) {
        const t = random() * reach;
        const size = 0.004 + random() ** 1.4 * 0.011;
        card(x + t * 0.126, 0.71 - random() * 1.68, -3.28 + t, size, size, 2, random() ** 3 * 4);
      }
    }
  }
  const m = new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, forceSinglePass: true });
  const data = attribute('dust', 'vec3');
  const t = env.time.mul(1.5).add(data.z);
  const kind = data.x.round();
  const sparkle = kind.equal(2);
  const ripple = sin(t.mul(2.7));
  const flake = vec3(sin(t).mul(0.065), sin(t.mul(0.41)).mul(0.134), ripple.mul(0.051));
  const gust = tsl.fract(t.mul(0.54));
  const drift = vec3(gust.mul(0.28), gust.mul(0.51), gust);
  m.positionNode = positionGeometry.add(sparkle.select(flake, drift));
  const edge = smoothstep(0.5, 0.1, length(uv().sub(0.5)));
  const cloud = texture(env.noise, uv().mul(tsl.vec2(0.42, 0.87)).add(env.time.mul(0.013))).g.mul(0.71).add(0.57);
  const plume = edge.mul(cloud).mul(sin(gust.mul(Math.PI)).pow(2));
  const mask = sparkle.select(edge.mul(ripple.mul(0.5).add(0.5).pow(2)), plume);
  const tint = vec3(0.68, 0.84, 1);
  const fade = smoothstep(0.32, 1.3, tsl.positionView.z.negate());
  m.colorNode = tint.mul(data.y).mul(mask).mul(smoothstep(0.84, 0, opening)).mul(fade);
  return new THREE.Mesh(mergeGeometries(parts), m);
}

export function hut(site: Site, group: THREE.Group, data: HutData, env: Environment): StartHut {
  const { x, z, heading } = site.beside(1868, 0);
  const root = new THREE.Group();
  root.position.set(x, site.field.height(x, z), z);
  root.rotation.y = -heading;
  group.add(root);
  root.updateMatrix();
  local.value.copy(root.matrix).invert();
  const opening = tsl.uniform(0);
  const count = tsl.uniform(0);
  const start = tsl.uniform(0);
  const mat = site.terrain.shade(new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide }));
  const pos = positionGeometry;
  const code = attribute('color', 'vec4').r.mul(255).round();
  const tag = (id: number) => code.equal(id);
  const grain = texture(data.timber, uv(1)).rgb;
  const worn = grain.mul(1.52).add(0.225).pow(1.1);
  const noise = texture(env.noise, uv(1).mul(7)).rgb;
  const aggregate = texture(env.noise, pos.xz.mul(1.93)).r.mul(0.13).add(0.935);
  const detail = tag(1).select(worn, tag(2).or(tag(9)).select(vec3(aggregate), vec3(noise.r.mul(0.32).add(0.84))));
  const baked = (map: THREE.Texture) => texture(map, uv()).rgb.pow(4).mul(6);
  const light = mix(baked(data.shut).pow(0.87).mul(1.74), baked(data.open).pow(0.91), smoothstep(0, 1, opening));
  const frost = smoothstep(0.28, 0.065, pos.y.sub(pos.z.mul(0.485)).add(pos.x.mul(0.065)).add(noise.r.mul(0.18)));
  const grainLight = mix(detail, vec3(2.4, 3, 4.5), frost.mul(tag(1).select(1, 0)));
  const normal = tsl.normalView;
  const glint = normal.y.add(0.3).clamp(0, 1).pow(3);
  const enamel = glint.mul(vec3(0.12, 0.162, 0.218)).add(vec3(0.004, 0.006, 0.009));
  const external = smoothstep(3.23, 3.38, pos.x.sub(1.35).abs()).max(smoothstep(-3.29, -3.44, pos.z));
  const outside = external.max(tag(9).select(1, 0));
  const border = smoothstep(-2.35, -3.82, pos.z).max(smoothstep(2.98, 3.5, pos.x.sub(1.35).abs()));
  const packed = tag(2).select(mix(vec3(1), vec3(0.51, 0.49, 0.58), border.mul(opening)), vec3(1));
  const sky = tag(9).select(light.mul(vec3(1.63, 1.35, 1.13)), light).mul(mix(1, opening.mul(0.94).add(0.06), outside));
  const base = sky.mul(grainLight).mul(packed).add(tag(0).select(enamel, vec3(0)));
  // Trace the view through the curved globe to the wick. The painted metal
  // around it stays dark, even at the exposure of the closed hut.
  const lamp = pos.sub(vec3(-1.46, 1.2, -2.34));
  const eye = tsl.normalize(local.mul(tsl.vec4(tsl.cameraPosition, 1)).xyz.sub(pos));
  const axis = lamp.sub(eye.mul(tsl.dot(lamp, eye).max(0)));
  const flicker = sin(env.time.mul(9)).mul(0.026).add(sin(env.time.mul(13.7)).mul(0.034)).add(1);
  const height = axis.y.add(0.013).div(flicker);
  const width = height.mul(295).add(56);
  const flame = length(vec3(axis.x.mul(width), height.mul(18), axis.z.mul(width)));
  const edge = normal.z.abs().oneMinus().pow(2);
  const halo = smoothstep(0.12, 0, length(axis.mul(vec3(1, 0.84, 1))));
  const streak = smoothstep(0.095, 0.014, normal.x.add(0.56).abs()).mul(smoothstep(-0.6, 0.42, normal.y));
  const reflection = vec3(0.71, 0.82, 1).mul(streak.add(edge.mul(0.42)));
  const wick = vec3(1, 0.423, 0.087).mul(halo.pow(1.6).mul(4.2).add(0.065)).mul(flicker)
    .add(vec3(15, 9.8, 3.3).mul(smoothstep(1.35, 0.1, flame))).add(reflection);
  const signals = mix(vec3(1, 0.259, 0.009), vec3(0.003, 1, 0.089), start);
  const lit = code.greaterThan(5).and(code.lessThanEqual(count.add(5)));
  const lens = pos.z.add(3.019).mul(23.8).clamp(0, 1);
  const flute = sin(lens.mul(52)).mul(0.19).add(sin(pos.x.mul(820)).mul(0.055)).add(1);
  const bulb = signals.mul(lens.pow(3).mul(4.35).add(0.27)).mul(flute);
  // Diffuse bounce into the lip of each hood and the beam behind it.
  const bounce = (i: number) => {
    const offset = pos.sub(vec3(0.311 * (i - 1), 1.48, -2.988));
    return count.greaterThan(i).select(tsl.dot(offset, offset).mul(-70).exp(), 0);
  };
  const spill = signals.mul(bounce(0).add(bounce(1)).add(bounce(2))).mul(0.48);
  const gleam = smoothstep(0.22, 0.056, length(normal.xy.sub(tsl.vec2(-0.34, 0.41))));
  const highlight = glint.mul(vec3(0.42, 0.58, 0.77)).add(gleam.mul(vec3(1.14, 0.72, 0.31)));
  const glass = code.greaterThan(5).and(code.lessThan(9)).select(highlight, vec3(0));
  const casing = tag(0).select(smoothstep(0.46, 0.24, length(lamp)), 0);
  const patina = base.div(base.mul(5).add(1)).add(edge.mul(vec3(0.084, 0.063, 0.042)));
  const metal = mix(base, patina, casing).add(spill);
  mat.colorNode = tag(4).select(wick, metal.add(glass).add(lit.select(bulb, vec3(0))));
  const doors: { pivot: THREE.Group; motion: Rigid }[] = [];
  for (const [name, mesh] of data.pieces) {
    mesh.material = mat;
    mesh.castShadow = name !== 'globe';
    if (name.startsWith('leaf')) {
      const i = Number(name.slice(4));
      const pivot = new THREE.Group();
      pivot.position.set((i >= 2 ? BAY : 0) + (i % 2 ? 1.254 : -1.254), 0, -3.384);
      mesh.position.copy(pivot.position).negate();
      pivot.add(mesh);
      root.add(pivot);
      const motion = new Rigid(mesh);
      const leaf = site.terrain.shade(new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide }));
      leaf.colorNode = mat.colorNode;
      leaf.mrtNode = tsl.mrt({ motion: motion.motion() });
      mesh.material = leaf;
      motion.snap();
      doors[i] = { pivot, motion };
    } else root.add(mesh);
  }
  const rays = air(env, opening);
  root.add(rays);
  return {
    doors(open) {
      shelter.value = env.shelter;
      const snap = Math.abs(open - opening.value) > 0.8;
      opening.value = open;
      rays.visible = open < 0.84;
      for (let i = 0; i < doors.length; i++) {
        const { pivot, motion } = doors[i];
        pivot.rotation.y = open * Math.PI * (i % 2 ? -0.508 : 0.508);
        if (snap) motion.snap();
        else motion.advance();
      }
    },
    lamps(lit, go) {
      count.value = go ? 3 : lit;
      start.value = go ? 1 : 0;
    },
  };
}
