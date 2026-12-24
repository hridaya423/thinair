import type * as THREE from 'three/webgpu';
import { hash3, tsl, type N } from '../core/tsl';
import { recall } from '../engine/motion';
import { CANOPY } from './umbra';
import type { Environment } from './env';
import { GRID, HALF } from './heightfield';
import { rays, SKYWARD } from './rays';
import type { Terrain, TerrainTextures } from './terrain';

const {
  abs, Break, clamp, dot, float, Fn, floor, fract, If, int, ivec2, length, Loop, max, mix, normalize, pow, select, smoothstep, sqrt, step, texture, textureLoad, vec2, vec3,
} = tsl;

const GLANCES = 32;

interface Sheet {
  world: N;
  view: N;
  icy: N;
}

export function frozen(noise: THREE.Texture, { world, view, icy }: Sheet, base: N, footprint: N, patch: N): N {
  const xz = world.xz;
  const incidence = dot(view, base).max(0.08);
  const inward = view.xz.div(max(length(view.xz), 1e-4)).negate();
  const bent1 = sqrt(incidence.mul(incidence).oneMinus()).div(1.31);
  const slide = inward.mul(bent1.div(sqrt(bent1.mul(bent1).oneMinus())));
  return Fn(() => {
    const out = vec3(0.01, 0.026, 0.034).toVar();
    If(icy.greaterThan(0.01), () => {
      const fade = smoothstep(0.12, 0.02, footprint);
      const seams = texture(noise, vec2(xz.x.add(xz.y.mul(0.27)).div(28), xz.y.sub(xz.x.mul(0.27)).div(4.6))) as N;
      const bloom = smoothstep(0.53, 0.73, seams.r.add(patch.g.sub(0.5).mul(0.62)));
      const frost = smoothstep(1.03, 0.28, icy).mul(patch.r.mul(0.65).add(0.35)).add(bloom.mul(0.24));
      out.addAssign(vec3(0.21, 0.32, 0.37).mul(frost));
      const crack = (p: N, size: number, wide: N) => {
        const q = p.div(size).add((texture(noise, p.div(47)).level(0) as N).rg.sub(0.5).mul(0.6));
        const i = floor(q);
        const f = fract(q);
        const a = float(9).toVar();
        const b = float(9).toVar();
        for (let j = -1; j <= 1; j++) {
          for (let k = -1; k <= 1; k++) {
            const h = hash3(i.add(vec2(k, j)));
            const d = length(vec2(k, j).add(h.xy.mul(0.85)).sub(f));
            const closer = d.lessThan(a);
            b.assign(select(closer, a, d.min(b)));
            a.assign(d.min(a));
          }
        }
        return smoothstep(wide.div(size), 0, b.sub(a));
      };
      const thick = max(float(0.02), footprint.mul(1.4));
      const near = smoothstep(0.05, 0.012, footprint);
      const seam = crack(xz, 3.1, thick);
      const clear = smoothstep(0.28, 0.64, patch.r.add(seams.g.sub(0.5).mul(0.65)));
      out.addAssign(vec3(0.42, 0.52, 0.56).mul(seam).mul(near.mul(0.51).add(0.1)).mul(clear));
      If(near.greaterThan(0.001), () => {
        Loop(4, ({ i }: N) => {
          const sunk = float(i).add(0.5).div(4);
          out.addAssign(vec3(0.2, 0.27, 0.3).mul(crack(xz.add(slide.mul(sunk.mul(0.16))), 3.1, thick)).mul(sunk.oneMinus()).mul(0.29).mul(near).mul(clear));
        });
      });
      out.addAssign(vec3(0.09, 0.14, 0.16).mul(crack(xz.add(slide.mul(0.3)), 0.9, thick.mul(0.7))).mul(patch.g.mul(1.6).sub(0.4).max(0)).mul(fade));
      for (const [deep, cell, keep] of [[0.04, 0.11, 0.8], [0.17, 0.19, 0.86], [0.42, 0.33, 0.9]] as const) {
        const q = xz.add(slide.mul(deep)).div(cell);
        const i = floor(q);
        const h = hash3(i);
        const cluster = (texture(noise, i.mul(cell).div(6.5)) as N).r;
        const radius = h.z.mul(h.z).mul(h.z).mul(0.24).add(0.035);
        const d = length(fract(q).sub(h.xy.mul(0.5).add(0.25)));
        const soft = footprint.div(cell).add(0.015);
        const on = step(keep, fract(h.x.mul(19.7)).add(cluster.sub(0.5).mul(0.9)));
        const rim = smoothstep(radius.add(soft), radius.sub(soft), d).mul(smoothstep(0, radius, d).mul(0.6).add(0.4));
        out.addAssign(vec3(0.24, 0.3, 0.34).mul(rim).mul(on).mul(fade).mul(1 - deep * 1.7));
      }
    });
    return out;
  })();
}

const treetop = (terrain: Terrain, xz: N) => (textureLoad(terrain.umbra.canopy, ivec2(xz.add(HALF).div(GRID / CANOPY)), int(0)) as N).r;

const glance = (terrain: Terrain, origin: N, dir: N) => Fn(() => {
  const t = float(3).toVar();
  const found = float(-1).toVar();
  Loop(GLANCES, () => {
    const p = origin.add(dir.mul(t));
    If(max(terrain.quickHeight(p.xz), treetop(terrain, p.xz)).greaterThan(p.y), () => {
      found.assign(t);
      Break();
    });
    t.mulAssign(1.22);
  });
  return found;
})();

const outline = (terrain: Terrain, origin: N, dir: N, reach: N) => {
  const { env } = terrain;
  const p = origin.add(dir.mul(reach));
  const albedo = mix(vec3(0.75), vec3(0.03, 0.04, 0.025), step(terrain.quickHeight(p.xz).add(0.5), p.y));
  const light = env.sunColor.mul(terrain.sunlit(p)).mul(0.4).add(env.around(vec3(0, 1, 0)));
  return select(reach.lessThan(0), env.heavens(dir, float(0.5)), env.aerialFrom(origin, albedo.div(Math.PI).mul(light), p));
};

export function mirror(terrain: Terrain, _env: Environment, maps: TerrainTextures, { world, view, icy }: Sheet, wobble: N): N {
  return Fn(() => {
    const out = vec3(0).toVar();
    If(icy.greaterThan(0.01), () => {
      const n = normalize(vec3(wobble.x.mul(0.012), 1, wobble.y.mul(0.012)));
      const r = view.negate().add(n.mul(dot(view, n).mul(2))).toVar();
      r.y.assign(abs(r.y));
      const fresnel = pow(clamp(dot(view, n), 0, 1).oneMinus(), 5).mul(0.98).add(0.02);
      const reach = (rays ? rays.march(world, r, float(1.5), float(SKYWARD)) : glance(terrain, world, r)).toVar();
      const echo = (recall(world, r, select(reach.lessThan(0), SKYWARD, reach)) as N).toVar();
      const seen = vec3(0).toVar();
      If(echo.a.lessThan(0.99), () => {
        seen.assign((rays ? rays.shade(world, r, reach) : outline(terrain, world, r, reach)).min(vec3(6)));
      });
      const film = texture(maps.noise, world.xz.div(17).add(0.31)) as N;
      const polish = smoothstep(0.31, 0.64, film.r.add(wobble.y.mul(0.32))).mul(0.21).add(0.79);
      out.assign(mix(seen, echo.rgb.min(vec3(6)), echo.a).mul(fresnel).mul(icy).mul(polish));
    });
    return out;
  })();
}
