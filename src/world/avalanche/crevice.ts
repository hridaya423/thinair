import { noise1, smoothstep as ease } from '../../core/math';
import { tsl, type N } from '../../core/tsl';
import type { Environment } from '../env';
import { GRID, HALF } from '../heightfield';
import type { Terrain } from '../terrain';

const { cameraPosition, cross, dFdx, dFdy, dot, float, fwidth, max, min, mix, normalize, positionWorld, sign, smoothstep, sqrt, texture, vec2, vec3, vec4 } = tsl;

export const JAG = 0.3;
const STRAIGHT = 2.8;
const SCATTER = vec3(0.895, 0.921, 0.943);
const GAP = vec3(0.4, 0.53, 0.72);

export const gape = (metres: number, seed: number) => 0.2 + 0.8 * ease(-0.66, -0.1, noise1(metres / 5.3, seed + 7) + noise1(metres / 1.4, seed + 8) * 0.4);

function crevice(env: Environment, edge: N, half: N, toward: N) {
  const turned = cross(dFdx(positionWorld), dFdy(positionWorld));
  const up = normalize(turned.mul(sign(turned.y)));
  const level = vec3(toward.x, 0, toward.y);
  const side = normalize(level.sub(up.mul(dot(level, up))));
  const width = half.mul(2);
  const bottom = width.mul(2).add(0.2).min(1.7);

  const ray = normalize(positionWorld.sub(cameraPosition));
  const sink = max(dot(ray, up).negate(), 0.03);
  const drift = dot(ray, side).div(sink);
  const way = sign(drift);
  const wall = half.mul(edge.mul(way).oneMinus()).max(0).div(max(drift.abs(), 0.001));
  const deep = min(wall, min(sink.mul(STRAIGHT), bottom)).toVar();
  const hit = positionWorld.add(ray.mul(deep.div(sink))).toVar();
  const crumbs = texture(env.noise, hit.xz.mul(0.34).add(deep.mul(vec2(0.9, -0.6)))).level(3).rg.sub(0.5);
  const strata = texture(env.noise, vec2(hit.x.add(hit.z).mul(0.014), deep.mul(0.3).add(crumbs.x.mul(0.05)))).level(4.5).g.sub(0.5);

  const sunk = deep.div(sqrt(deep.mul(deep).add(width.mul(width)))).oneMinus().mul(0.5);
  const base = half.div(sqrt(half.mul(half).add(bottom.mul(bottom))));
  const open = mix(sunk, base, smoothstep(0.75, 1, deep.div(bottom)));
  const kept = vec3(open).div(SCATTER.mul(open.oneMinus()).oneMinus());

  const height = max(dot(env.sunDir, up), 0.02);
  const facing = dot(env.sunDir, side).mul(way.negate());
  const reach = width.mul(height).div(max(facing.abs(), 0.02));
  const lit = smoothstep(reach.mul(1.15).add(0.02), reach.mul(0.85), deep.add(crumbs.y.mul(0.06))).mul(max(facing, 0));
  const glow = env.sunColor.mul(reach.min(bottom).mul(facing.abs()).div(width.add(bottom))).mul(0.2);
  const floor = smoothstep(0.7, 1, deep.div(bottom));
  const lumps = smoothstep(0.02, 0.07, crumbs.y).mul(0.42).sub(0.2);
  const grain = crumbs.x.mul(0.5).add(strata.mul(1.5)).add(1.12).add(lumps.mul(floor));
  return env.ambientUp.div(Math.PI).add(env.sunColor.mul(height).mul(0.12)).add(glow).mul(kept).add(env.sunColor.mul(lit).mul(0.25)).mul(grain).mul(mix(vec3(1), GAP, floor));
}

export const snowed = (terrain: Terrain, xz: N): N => {
  const rock = texture(terrain.ground, xz.add(HALF).div(GRID)).depth(0).level(0).r;
  return smoothstep(0.68, 0.82, terrain.sampleNormal(xz, float(1)).y).mul(smoothstep(0.45, 0.25, rock));
};

export function torn(env: Environment, line: N, span: N, at: N, toward: N, open: N = float(1)) {
  const half = span.max(0.01);
  const coarse = texture(env.noise, at.div(3.4)).level(4).r.sub(0.5).mul(0.5);
  const crumb = texture(env.noise, at.div(2.3)).level(3) as N;
  const chips = coarse.mul(smoothstep(0, 0.4, half)).add(crumb.g.sub(0.5).mul(0.2).mul(smoothstep(0, 0.2, half))).mul(sign(line)).clamp(-JAG, JAG);
  const from = line.abs().sub(1).mul(half).add(chips);
  const soft = fwidth(line).mul(half).mul(1.5).max(0.025);
  const cut = smoothstep(0, soft.negate(), from);
  const pieces = smoothstep(0.2, 0.12, crumb.b).mul(smoothstep(0.42, 0.6, crumb.r)).mul(smoothstep(JAG, 0, from)).mul(smoothstep(0.03, 0.12, half)).mul(0.75);
  return vec4(crevice(env, line, half, toward), open.mul(max(cut, pieces)));
}
