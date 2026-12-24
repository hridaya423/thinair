import * as THREE from 'three/webgpu';
import { tsl, type N } from '../core/tsl';
import type { TerrainTextures } from './terrain';
import { exposure } from './thaw';

const {
  abs, cameraPosition, clamp, cross, dFdx, dFdy, dot, float, floor, Fn, fract, If, int, length, mat3, max, min, mix, mod, normalize,
  positionWorld, pow, select, sign, sin, smoothstep, step, texture, vec2, vec3, vec4,
} = tsl;

const FACE = 23;
const CLIFF = 256;
const DEEP = 32;
const BULK = 3.3;
const CLIFF_TEXEL = CLIFF / 2048;
const GRAIN = 4.3;
const BLOCK = 3.4;
export const CLOSE = 1.15;

const LUMA = vec3(0.2126, 0.7152, 0.0722);

const FINISH_DROP = [-532, -628, -572, -620] as const;

let sunward: N = vec3(0.4, 0.6, 0.5);

function jointAt(value: N, span: number) {
  const t = value.div(span);
  const key = fract(floor(t).mul(0.1031));
  const offset = fract(key.mul(key.add(31.73)).mul(17.17)).mul(0.72).add(0.14);
  return fract(t).sub(offset).mul(span);
}

const BED = [vec3(0.13, 0.985, 0.08), vec3(0.86, -0.12, 0.5), vec3(-0.45, 0.14, 0.88)].map((axis) => normalize(axis));

function blocks(world: N, base: N, size: [number, number, number]) {
  let key: N = float(0);
  const edge = float(9).toVar();
  const id = BED.map((axis, i) => {
    const facing = dot(base, axis);
    const at = dot(world, axis).div(size[i]).add(key.mul(7.31)).toVar();
    const t = jointAt(at, 1).toVar();
    const n = floor(at).add(step(0, t)).toVar();
    edge.assign(min(edge, abs(t).mul(size[i]).div(max(facing.pow2().oneMinus(), 0.05).sqrt()).add(smoothstep(0.75, 0.95, abs(facing)).mul(9))));
    key = fract(n.mul(0.6180339).add(key.mul(3.17)));
    return key;
  });
  return { seed: fract(vec3(id[0], id[1], id[2]).mul(vec3(5.13, 7.77, 9.41)).add(id[2])).toVar(), edge };
}

export function lightRock(direction: N) {
  sunward = direction;
}

export function fractures(noise: THREE.Texture, world: N, base: N, px: N) {
  const gap = float(0).toVar();
  const rim = float(0).toVar();
  const bump = vec3(0).toVar();
  const wave = texture(noise, vec2(world.x.add(world.y.mul(0.6)), world.z.sub(world.y.mul(0.4))).div(13)).level(0).rg.sub(0.5).toVar();
  const jag = texture(noise, vec2(world.x.sub(world.y.mul(0.8)), world.z.add(world.y.mul(0.7))).div(2.9)).level(0).rg.sub(0.5).toVar();
  const fracture = (axis: N, spacing: number, width: number, keep: number, shift: number) => {
    const across = max(dot(base, axis).pow2().oneMinus(), 0.12).sqrt();
    const cell = dot(world, axis).add(wave.x.mul(spacing * 0.2 + 0.12)).add(jag.y.mul(0.04)).div(spacing).add(shift);
    const n = floor(cell.add(0.5));
    const t = jointAt(cell.add(0.5), 1);
    const off = abs(t).mul(spacing).div(across);
    const broken = texture(noise, vec2(world.x.add(world.z.mul(0.7)).add(world.y.mul(0.3)).div(spacing * 9 + 5), fract(n.mul(0.6180339)))).level(0).r;
    const on = smoothstep(keep, keep + 0.09, broken.add(jag.x.mul(0.35))).mul(float(width).div(px.mul(0.8).add(width)).mul(2).min(1)).mul(smoothstep(spacing * 0.5, spacing * 0.2, px)).mul(smoothstep(0.82, 0.5, abs(dot(base, axis))));
    const lip = smoothstep(px.add(width * 5), width, off).mul(sign(t)).mul(on);
    gap.assign(max(gap, smoothstep(px.add(width), px.mul(0.3).add(width * 0.25), off).mul(on)));
    rim.addAssign(lip);
    bump.addAssign(axis.mul(lip.mul(-0.75)));
  };
  fracture(normalize(vec3(0.1, 1, 0.05)), 0.37, 0.009, 0.5, 0);
  fracture(normalize(vec3(0.13, 1, 0.02)), 1.9, 0.035, 0.36, 0.3);
  fracture(normalize(vec3(0.86, 0.14, 0.5)), 1.15, 0.012, 0.53, 0.7);
  fracture(normalize(vec3(-0.45, 0.3, 0.84)), 3.6, 0.04, 0.46, 0.1);
  return { gap, rim, bump };
}

type Noise = (project: (v: N) => N, offset?: N | number) => N;

function reveal({ world, distance, surface, broad, cover, thawed, dx, dy, ragged, rough }: Record<string, N>) {
  const wall = smoothstep(0.75, 0.49, broad.y.add(rough.mul(0.53)));
  const facet = abs(normalize(cross(dx, dy)).y);
  const steep = wall.mul(smoothstep(17, 42, distance)).mul(smoothstep(0.99, 0.89, min(surface.y, facet))).toVar();
  const soft = distance.div(1800).add(0.045);
  const edge = smoothstep(soft.oneMinus().sub(0.5), soft.add(0.5), cover.add(ragged.mul(cover.mul(cover.oneMinus()).mul(4)).mul(0.9)));
  const unskiable = max(smoothstep(0.7, 0.58, surface.y.add(rough.mul(0.5))), smoothstep(200, 420, distance));
  const [ax, az, bx, bz] = FINISH_DROP;
  const lane = vec2(bx - ax, bz - az);
  const offset = world.xz.sub(vec2(ax, az));
  const clear = length(offset.sub(lane.mul(clamp(dot(offset, lane).div(dot(lane, lane)), 0, 1))));
  const sheerest = smoothstep(0.7, 0.55, surface.y.add(rough.mul(0.4))).mul(smoothstep(0.03, 0.2, cover));
  const amount = max(edge.mul(unskiable), steep, sheerest, smoothstep(0.3, 0.6, thawed.add(ragged.mul(0.5))).mul(smoothstep(0.8, 0.7, surface.y))).mul(smoothstep(9, 18, clear.add(ragged.mul(9)))).toVar();
  return { wall, steep, amount };
}

function faces(maps: TerrainTextures, { world, dx, dy, base, split, px, near }: Record<string, N>, noise: Noise) {
  const axis = pow(abs(normalize(base.xz.add(1e-4))), vec2(6));
  const blend = axis.div(axis.x.add(axis.y)).toVar();
  const facing = step(0, base.xz).mul(2).sub(1).toVar();
  const lod = px.div(CLIFF_TEXEL * 2).max(1).log2().toVar();
  const warp = (texture(maps.noise, vec2(world.x.sub(world.z.mul(0.72)), world.y.mul(0.45).add(world.z.mul(0.12))).div(1400)).level(5) as N).rg.sub(0.5).mul(vec2(0.5, 0.3)).toVar();

  const color = vec3(0).toVar();
  const height = float(0).toVar();
  const form = vec3(0).toVar();
  const fine = vec3(0).toVar();
  const shade = float(0).toVar();
  const calm = vec3(0).toVar();
  const fill = float(0).toVar();
  const total = float(0).toVar();

  const plane = (w: N, flat: (v: N) => N, lift: (n: N) => N, sun: N) => {
    If(w.greaterThan(0.02), () => {
      const at = (map: THREE.Texture, size: number, offset: N, layer: N | number) =>
        texture(map, flat(world).div(size).add(offset)).depth(layer).grad(flat(dx).div(size), flat(dy).div(size)) as N;
      const k = noise((v) => flat(v).div(170)).r.mul(9);
      const i = floor(k);
      const variant = (n: N) => {
        const offset = fract(sin(vec2(n.mul(12.9898), n.mul(78.233))).mul(43758.5453));
        const layer = int(mod(n, 2));
        return [at(maps.rock, FACE, offset, layer), at(maps.rockNormal, FACE, offset, layer)];
      };
      const [a, na] = variant(i);
      const [b, nb] = variant(i.add(1));
      const t = smoothstep(0.3, 0.7, fract(k).add(nb.b.sub(na.b).mul(0.35)));
      const both = mix(na, nb, t);
      const scan = mix(a.rgb, b.rgb, t).toVar();
      const bump = both.rg.sub(0.5).toVar();
      If(split.greaterThan(0.001), () => {
        const block = at(maps.rockNormal, BLOCK, vec2(0.83), 1);
        const grain = at(maps.rockNormal, GRAIN, vec2(0.61), 0);
        shade.addAssign(smoothstep(0.28, 0.08, block.b).mul(split).mul(0.7).mul(w));
        bump.addAssign(block.rg.sub(0.5).mul(1.7).add(grain.rg.sub(0.5)).mul(split));
      });
      If(near.greaterThan(0.001), () => {
        const close = at(maps.rock, CLOSE, vec2(0.17), 1);
        const closer = at(maps.rockNormal, CLOSE, vec2(0.17), 1);
        const finest = at(maps.rockNormal, CLOSE * 0.31, vec2(0.53), 0);
        scan.mulAssign(mix(float(1), dot(close.rgb, LUMA).mul(4.1), near.mul(0.8)));
        bump.addAssign(closer.rg.sub(0.5).mul(0.95).add(finest.rg.sub(0.5).mul(0.45)).mul(near));
      });
      const detail = dot(scan, LUMA).div(0.235);
      const wall = at(maps.rock, CLIFF, warp, 2);
      const shape = at(maps.rockNormal, CLIFF, warp, 2);
      const bulk = at(maps.rockNormal, CLIFF * BULK, vec2(0.37, 0.19), 2);
      const round = (texture(maps.rockNormal, flat(world).div(CLIFF).add(warp)).depth(2) as N).level(lod.max(4.3));
      calm.addAssign(lift(round.rg.sub(0.5).mul(5).add(bulk.rg.sub(0.5).mul(2.4))).mul(w));
      fill.addAssign(round.b.sub(shape.b).mul(DEEP).mul(w));
      color.addAssign(wall.rgb.mul(mix(float(1), detail, split.mul(0.5).add(0.24))).mul(w));
      form.addAssign(lift(shape.rg.sub(0.5).mul(5).add(bulk.rg.sub(0.5).mul(2.4))).mul(w));
      const along = vec2(sun.x, sunward.y);
      const reach = length(along).max(0.05);
      const rise = sunward.dot(sun.yzw).div(reach).toVar();
      If(rise.greaterThan(0), () => {
        let over: N = float(0);
        const toward = vec2(along.x, along.y.negate()).div(reach);
        for (const metres of [1.1, 3.2, 8]) {
          const there = texture(maps.rockNormal, flat(world).add(toward.mul(metres)).div(CLIFF).add(warp)).depth(2).level(lod) as N;
          over = max(over, there.b.sub(shape.b).mul(DEEP).sub(rise.mul(metres)));
        }
        shade.addAssign(smoothstep(0, 0.9, over).mul(w));
      });
      height.addAssign(both.b.mul(w));
      fine.addAssign(lift(bump).mul(w));
      total.addAssign(w);
    });
  };
  const down = (v: N, along: N) => along.mul(0.6).sub(v.y.mul(0.85));
  plane(blend.x, (v) => vec2(v.z, down(v, v.x.mul(facing.x))), (n) => vec3(0, n.y, n.x), vec4(sunward.z, facing.x, 0, 0));
  plane(blend.y, (v) => vec2(v.x, down(v, v.z.mul(facing.y))), (n) => vec3(n.x, n.y, 0), vec4(sunward.x, 0, 0, facing.y));
  const sum = total.max(1e-4);
  for (const v of [color, height, form, fine, shade, calm, fill]) v.divAssign(sum);
  return { color, height, form, fine, shade, calm, fill };
}

export function cliff(maps: TerrainTextures, surface: N, broad: N, above: () => N, cover: N, thawed: N, inside: N, marked: N): N {
  return Fn(() => {
    const world = positionWorld;
    const distance = length(world.sub(cameraPosition));
    const flatly = broad.y.greaterThan(0.62);
    const eastward = abs(broad.x).greaterThan(abs(broad.z));
    const lay = (v: N) => select(flatly, v.xz, select(eastward, v.zy, v.xy)) as N;
    const spread = lay(world).toVar();
    const ragged = texture(maps.noise, spread.div(9)).g.sub(0.5).add(texture(maps.noise, spread.div(2.3).add(0.37)).g.sub(0.5).mul(0.6));
    const rough = texture(maps.noise, spread.div(47)).g.sub(0.5).mul(0.3).add(ragged.mul(0.18));
    const dx = dFdx(world).toVar();
    const dy = dFdy(world).toVar();
    const { wall, steep, amount } = reveal({ world, distance, surface, broad, cover, thawed, dx, dy, ragged, rough });
    const base = normalize(mix(surface, broad, steep.mul(0.82))).toVar();
    const stone = vec3(0).toVar();
    const tilt = vec3(0).toVar();
    const weight = float(0).toVar();
    const hidden = float(0).toVar();

    If(amount.greaterThan(0.01), () => {
      const noise = (project: (v: N) => N, offset: N | number = 0) => texture(maps.noise, project(world).add(offset)).grad(project(dx), project(dy)) as N;

      const near = smoothstep(30, 14, distance).toVar();
      const split = smoothstep(130, 60, distance).toVar();
      const px = length(dx).add(length(dy)).toVar();
      const { color, height, form, fine, shade, calm, fill } = faces(maps, { world, dx, dy, base, split, px, near }, noise);
      const jagged = world.add(vec3(1.8, -0.7, 1.4).mul(ragged)).add(vec3(9, -3.5, 7).mul(rough)).toVar();
      const big = blocks(jagged, base, [1.9, 5.2, 3.9]);
      const small = blocks(jagged, base, [0.42, 1.7, 1.2]);
      const coarse = smoothstep(1.7, 0.5, px).toVar();
      const tight = smoothstep(0.4, 0.12, px).toVar();
      const broken = normalize(mix(base, broad, coarse.mul(0.75)).add(big.seed.sub(0.5).mul(coarse).mul(0.95)).add(small.seed.sub(0.5).mul(tight).mul(0.5))).toVar();
      const crack = smoothstep(px.mul(1.2).add(0.12), px.mul(0.3), big.edge).mul(smoothstep(0.3, 0.8, big.seed.y)).mul(coarse).mul(0.5)
        .add(smoothstep(px.mul(1.2).add(0.05), px.mul(0.3), small.edge).mul(smoothstep(0.4, 0.9, small.seed.y)).mul(tight).mul(0.42));
      shade.mulAssign(smoothstep(0.86, 0.6, base.y).mul(0.7).add(0.3));
      shade.addAssign(crack);
      color.assign(mix(vec3(dot(color, LUMA)).mul(vec3(1.01, 1, 1)), color, 0.42));
      color.mulAssign(big.seed.y.sub(0.5).mul(coarse).mul(0.46).add(small.seed.y.sub(0.5).mul(tight).mul(0.22)).add(1));
      const sheer = smoothstep(0.82, 0.55, mix(base.y, broken.y, 0.25)).toVar();
      form.mulAssign(sheer.mul(1.25).add(0.6));

      const crumbs = noise((v) => lay(v).div(5.3)).g.sub(0.5);
      const patchy = noise((v) => lay(v).div(31)).r.sub(0.5);
      const ledge = normalize(mix(base, broken, 0.2).add(calm.mul(sheer.mul(0.4).add(0.2)))).y.sub(sheer.mul(0.2)).add(form.y.mul(0.34).add(fill.mul(0.7)).mul(sheer).clamp(-0.4, 0.4).mul(split.mul(0.4).add(0.6))).toVar();
      const lying = smoothstep(0.62, 0.88, ledge).add(fine.y.mul(0.15).sub(height.sub(0.55).mul(0.35)).mul(split.mul(0.8).add(0.2)).mul(sheer.mul(0.5).add(0.5))).add(sheer.oneMinus().mul(patchy.mul(0.9).add(0.32))).add(crumbs.mul(0.3)).sub(crack.mul(0.3)).toVar();
      const snow = smoothstep(mix(0.2, 0.36, sheer), mix(0.92, 0.8, sheer), lying).toVar();
      const dust = smoothstep(0, 0.5, lying).mul(smoothstep(0.42, 0.7, height.add(crumbs.mul(0.6)))).mul(split).mul(0.25);
      const turf = smoothstep(0.5, 0.72, ledge.add(height.sub(0.55).mul(0.3))).mul(smoothstep(0.02, 0.3, texture(maps.noise, spread.div(47).add(0.21)).g.sub(0.5).add(crumbs.mul(0.9)).add(big.seed.x.sub(0.5).mul(0.3))));
      const straw = mix(vec3(0.13, 0.092, 0.045), vec3(0.34, 0.235, 0.105), texture(maps.noise, spread.div(1.9)).g);
      stone.assign(mix(mix(color, straw, turf.mul(0.85)), vec3(0.62, 0.65, 0.7), dust));
      const solid = mix(amount, smoothstep(0.36, 0.6, amount.add(height.sub(0.55).mul(0.55)).add(crumbs.mul(0.25))), split).toVar();
      tilt.assign(mix(form.add(fine).add(broken.sub(base).mul(2)), vec3(0, 0.75, 0).add(form.mul(0.2)), snow).mul(solid).add(base.sub(surface)));
      weight.assign(solid.mul(snow.oneMinus()));
      const foot = smoothstep(0.06, 0.2, broad.y.sub(above())).mul(wall.mul(wall.oneMinus()).mul(4));
      const moat = foot.mul(smoothstep(0.02, 0.12, patchy.add(crumbs.mul(0.3))));
      hidden.assign(max(shade.min(1).mul(solid), moat));
    });

    const margin = mix(10, inside.negate(), marked.min(1));
    const thaw = exposure(maps, surface, sunward, margin).toVar();
    const bare = thaw.element(2).x;
    return mat3(mix(stone, thaw.element(0), bare), mix(tilt, thaw.element(1), bare), vec3(max(weight, bare), bare, mix(hidden, thaw.element(2).y, bare)));
  })();
}
