import * as THREE from 'three/webgpu';
import { rebound, SNOW, tsl, type N } from '../core/tsl';
import type { Tier } from '../engine/quality';
import { loadNodes } from './models';
import type { Obstacles } from './obstacles';
import { CLOSE, fractures } from './rock';
import { reachOf, Scatter } from './scatter';
import type { Terrain } from './terrain';
import { spring } from './thaw';
import { stackTextures } from './stack';
import type { Assets } from './world';

const {
  abs, attribute, cameraPosition, cross, dFdx, dFdy, dot, float, Fn, If, length, max, mix, normalGeometry, normalize,
  normalLocal, positionGeometry, positionWorld, pow, smoothstep, texture, transformNormalToView, uv, varying, vec2, vec3, vec4,
} = tsl;

const SHAPES = 9;
const DEBRIS = 8;
const STRIDE = 14;
const GNEISS = vec3(0.86, 0.7, 0.56);

interface Maps {
  albedo: THREE.DataArrayTexture;
  normal: THREE.DataArrayTexture;
  rock: THREE.DataArrayTexture;
  rockNormal: THREE.DataArrayTexture;
  noise: THREE.Texture;
}

export async function loadBoulders(assets: Assets, tier: Tier, renderer: THREE.WebGPURenderer) {
  const layers = (kind: string) => Array.from({ length: SHAPES }, (_, i) => `${assets.base}textures/boulder_${i}_${kind}.avif`);
  const size = Math.min(1024, tier.detail);
  const [nodes, data, albedo, normal] = await Promise.all([
    loadNodes(assets, 'models/boulders.glb'),
    assets.buffer('data/boulders.bin'),
    stackTextures(renderer, layers('albedo'), size, { srgb: true, anisotropy: tier.anisotropy, clamped: true }),
    stackTextures(renderer, layers('normal'), size, { anisotropy: tier.anisotropy, clamped: true }),
  ]);
  const names = [...nodes.keys()].filter((n) => n.endsWith('_lod0')).map((n) => n.slice(0, -5));
  const shapes = names.map((name, layer) => [0, 1, 2].map((lod) => {
    const geometry = (nodes.get(`${name}_lod${lod}`) as THREE.Mesh).geometry;
    geometry.setAttribute('layer', new THREE.BufferAttribute(new Float32Array(geometry.attributes.position.count).fill(layer), 1));
    return geometry;
  }));
  return { shapes, items: new Float32Array(data), albedo, normal };
}

export type BoulderAssets = Awaited<ReturnType<typeof loadBoulders>>;

export function blockBoulders({ items }: BoulderAssets, obstacles: Obstacles) {
  for (let o = 0; o < items.length; o += STRIDE) {
    const [x, z, y0, height, trunk] = items.subarray(o + 9, o + STRIDE);
    if (trunk) obstacles.addPost({ x, z, y0, height, trunk, crown: 0, kind: 'rock' });
  }
}

export class Boulders {
  readonly group = new THREE.Group();
  private readonly fields: Scatter[];

  constructor(assets: BoulderAssets, rock: Pick<Maps, 'rock' | 'rockNormal' | 'noise'>, terrain: Terrain, tier: Tier) {
    const { rich } = tier;
    const material = stone({ albedo: assets.albedo, normal: assets.normal, ...rock }, terrain, rich);
    const { items } = assets;
    const sizes = assets.shapes.map(reachOf);
    const bounds = (kind: Uint8Array, place: Float32Array) =>
      Float32Array.from(kind, (k, i) => sizes[k] * Math.abs(place[i * 4 + 3]) + 0.16);
    const reach = tier.tree[2] / 260;
    const pick = (large: boolean) => {
      const rows: number[] = [];
      for (let o = 0; o < items.length; o += STRIDE) {
        const size = items[o + 3] / 2;
        if ((size > 1.2 && items[o + 8] !== DEBRIS) === large) rows.push(o);
      }
      const place = new Float32Array(rows.length * 4);
      const extra = new Float32Array(rows.length * 4);
      const kind = new Uint8Array(rows.length);
      rows.forEach((o, i) => {
        place.set(items.subarray(o, o + 4), i * 4);
        extra.set(items.subarray(o + 4, o + 8), i * 4);
        kind[i] = items[o + 8];
      });
      return { place, extra, kind, reach: bounds(kind, place) };
    };
    const coarse = assets.shapes.map(([, b, c]) => [b, c, c]);
    this.fields = [
      new Scatter(pick(true), rich ? assets.shapes : coarse, material, [26 * reach, 110 * reach, 1100 * reach], [32, 192, 1024], rich ? 2 : 0),
    ];
    if (rich) this.fields.push(new Scatter(pick(false), coarse, material, [14 * reach, 45 * reach, 120 * reach], [64, 256, 512], 1));
    const thaw = spring.get(terrain);
    if (thaw) {
      const field = (slabs: typeof thaw.slabs, dress: THREE.Material) => {
        const place = new Float32Array(slabs.length * 4);
        const extra = new Float32Array(place.length);
        const kind = new Uint8Array(slabs.length);
        const turn = new THREE.Quaternion();
        slabs.forEach((a, i) => {
          place.set([a.x, a.y, a.z, a.size], i * 4);
          const roll = Math.sin(a.x) * 0.18;
          turn.setFromEuler(new THREE.Euler(-0.08, a.yaw, roll, 'YXZ')).toArray(extra, i * 4);
          kind[i] = a.kind;
        });
        this.fields.push(new Scatter({ place, extra, kind, reach: bounds(kind, place) }, assets.shapes, dress, [20, 60, 265], [48, 64, 160], 1));
      };
      const maps = { albedo: assets.albedo, normal: assets.normal, ...rock };
      field(thaw.slabs, stone(maps, terrain, rich));
      field(thaw.crags, stone(maps, terrain, rich, GNEISS));
    }
    for (const field of this.fields) this.group.add(field.group);
  }

  expose() {
    for (const field of this.fields) field.expose();
  }

  update(x: number, z: number) {
    for (const field of this.fields) field.update(x, z, 6);
  }
}

function stone(maps: Maps, terrain: Terrain, rich: boolean, tint = vec3(1)) {
  const m = new THREE.MeshStandardNodeMaterial({ metalness: 0 });
  const place = attribute('place', 'vec4');
  const quat = attribute('extra', 'vec4');
  const turn = (v: N, q: N) => v.add(cross(q.xyz, cross(q.xyz, v).add(v.mul(q.w))).mul(2));

  m.positionNode = Fn(() => {
    const n = turn(normalGeometry, quat);
    normalLocal.assign(n);
    const at = turn(positionGeometry.mul(place.w), quat).add(place.xyz);
    const depth = place.w.mul(0.035).add(0.035).min(0.14);
    const lip = smoothstep(0.45, 0.85, n.y).mul(depth);
    return at.add(vec3(n.x.mul(0.35), 1, n.z.mul(0.35)).mul(lip));
  })();

  const q = varying(quat, 'boulderTurn');
  const chart = varying(vec3(uv(), attribute('layer', 'float')), 'boulderChart');
  const facing = varying(vec4(turn(normalGeometry, quat), place.w.mul(0.5)), 'boulderFacing');
  const crest = varying(smoothstep(-0.05, 0.3, turn(positionGeometry, quat).y), 'boulderCrest');
  const layer = chart.z.add(0.5).toInt();
  const smooth = normalize(facing.xyz);
  const size = facing.w;
  const world = positionWorld;

  const surface = Fn(() => {
    const baked = texture(maps.normal, chart.xy).depth(layer).rgb.mul(2).sub(1);
    const normal = normalize(turn(baked, q)).toVar();
    const color = texture(maps.albedo, chart.xy).depth(layer).rgb.toVar();
    const distance = length(world.sub(cameraPosition));
    const gap = float(0).toVar();
    const rim = float(0).toVar();
    const height = float(0.6).toVar();
    const bend = vec3(0).toVar();

    if (rich) {
      const near = smoothstep(34, 15, distance).toVar();
      const split = smoothstep(120, 55, distance).toVar();
      const axis = pow(abs(normal), vec3(6)).add(1e-5);
      const blend = axis.div(axis.x.add(axis.y).add(axis.z)).toVar();
      const dx = dFdx(world).toVar();
      const dy = dFdy(world).toVar();
      If(split.greaterThan(0.001), () => {
        const plane = (w: N, flat: (v: N) => N, lift: (n: N) => N) => {
          If(w.greaterThan(0.04), () => {
            const at = (map: THREE.Texture, metres: number, offset: number) =>
              texture(map, flat(world).div(metres).add(offset)).depth(1).grad(flat(dx).div(metres), flat(dy).div(metres)) as N;
            const close = at(maps.rock, CLOSE, 0.17);
            const closer = at(maps.rockNormal, CLOSE, 0.17);
            const block = at(maps.rockNormal, 3.4, 0.83);
            color.mulAssign(mix(float(1), dot(close.rgb, vec3(0.3, 0.6, 0.1)).mul(4.1), near.mul(0.5).mul(w)));
            bend.addAssign(lift(closer.rg.sub(0.5).mul(1.1).mul(near).add(block.rg.sub(0.5).mul(0.7).mul(split))).mul(w));
            height.addAssign(block.b.sub(0.6).mul(w));
          });
        };
        plane(blend.x, (v) => vec2(v.z, v.y.negate()), (n) => vec3(0, n.y, n.x));
        plane(blend.z, (v) => vec2(v.x, v.y.negate()), (n) => vec3(n.x, n.y, 0));
        plane(blend.y, (v) => v.xz, (n) => vec3(n.x, 0, n.y.negate()));
        const cut = fractures(maps.noise, world, smooth, length(dx).add(length(dy)));
        gap.assign(cut.gap.mul(split).mul(0.7));
        rim.assign(cut.rim);
        bend.addAssign(cut.bump.mul(split).mul(0.7));
      });
    }
    normal.assign(normalize(normal.add(bend)));

    const flat = world.xz.add(world.y.mul(0.6));
    const grit = texture(maps.noise, flat.div(5.3)).g.sub(0.5);
    const crumbs = texture(maps.noise, flat.div(1.3).add(0.37)).g.sub(0.5);
    const dune = texture(maps.noise, flat.div(31)).r.sub(0.5);
    const floor = terrain.quickHeight(world.xz).toVar();
    const ground = world.y.sub(floor);
    const rise = vec2(terrain.quickHeight(world.xz.add(vec2(2, 0))).sub(floor), terrain.quickHeight(world.xz.add(vec2(0, 2))).sub(floor)).div(2);
    const snowy = smoothstep(1.5, 0.75, length(rise));
    const skirt = smoothstep(0.34, 0.08, ground.add(dune.mul(0.7)).add(crumbs.mul(0.08))).mul(snowy);
    const level = smooth.y.mul(0.86).add(normal.y.mul(0.14)).add(dune.mul(0.16)).add(grit.mul(0.05)).add(crest.sub(0.5).mul(0.3)).sub(snowy.oneMinus().mul(0.08)).toVar();
    const cap = max(smoothstep(0.72, 0.8, level), gap.mul(smoothstep(0.45, 0.65, smooth.y)).mul(0.7));
    const snow = max(cap, skirt.mul(smoothstep(-0.4, 0.2, normal.y))).toVar();
    const slush = smoothstep(0.66, 0.74, level).mul(snow.oneMinus());
    const damp = smoothstep(0.58, 0.72, level).mul(snow.oneMinus()).max(smoothstep(0.8, 0.3, ground).mul(snow.oneMinus()));

    const ochre = smoothstep(0.55, 0.72, texture(maps.noise, flat.div(47)).r);
    const patchy = texture(maps.noise, flat.div(23)).r;
    const freckle = texture(maps.noise, flat.div(6.1).add(0.11)).g;
    const rash = texture(maps.noise, flat.div(1.9).add(0.63)).g;
    const stain = ochre.mul(smoothstep(0.32, 0.67, patchy.add(grit).add(damp.mul(0.2))));
    const lit = color.mul(mix(vec3(1.05, 1.03, 0.99), vec3(1.33, 1.07, 0.72), stain)).mul(1.3).mul(tint).toVar();
    lit.assign(mix(lit, vec3(0.35, 0.35, 0.335), smoothstep(0.64, 0.74, freckle).mul(smoothstep(0.45, 0.6, patchy)).mul(0.5)));
    lit.mulAssign(smoothstep(0.62, 0.78, rash).mul(smoothstep(0.55, 0.4, patchy)).mul(0.35).oneMinus());
    lit.mulAssign(damp.mul(0.3).oneMinus());
    const straw = texture(maps.noise, vec2(flat.x.mul(2.3), world.y.mul(1.7)).div(1.3)).g;
    const litter = smoothstep(0.45, 0.62, straw).mul(smoothstep(0.55, 0.15, ground.add(dune))).mul(smoothstep(0.45, 0.6, patchy.add(grit.mul(0.3))));
    lit.assign(mix(lit, mix(vec3(0.07, 0.052, 0.034), vec3(0.25, 0.19, 0.11), smoothstep(0.4, 0.7, straw)), litter.mul(0.9)));
    lit.assign(mix(lit, SNOW.old, slush.mul(smoothstep(0.3, 0.7, rash)).mul(0.7)));

    const fresh = mix(SNOW.old, SNOW.fresh, texture(maps.noise, world.xz.div(61)).r);
    const tone = mix(lit, fresh, snow);
    const lumps = vec3(grit.mul(0.5), 1, crumbs.mul(0.5));
    const bent = normalize(mix(normal, normalize(smooth.add(lumps)), snow));
    const rough = mix(mix(float(0.86), 0.42, damp.mul(smoothstep(0.55, 0.75, patchy))), 0.78, snow);
    const occlusion = mix(float(0.55), 1, smoothstep(-0.1, 0.9, ground.div(size.min(2)))).mul(gap.mul(0.65).oneMinus());
    return tsl.mat3(tone, bent, vec3(rough, mix(occlusion, rebound(occlusion, float(0.9)), snow), 0));
  })().toVar();

  m.colorNode = vec4(surface.element(0), 1);
  m.normalNode = transformNormalToView(surface.element(1));
  m.roughnessNode = surface.element(2).x;
  m.aoNode = surface.element(2).y;
  terrain.shade(m);
  return m;
}
