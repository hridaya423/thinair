import * as THREE from 'three/webgpu';
import { shared, tsl, type N } from '../core/tsl';
import { RISE, SAIL } from '../rider/sail';

const { abs, atan, dot, float, Fn, fract, If, max, min, mix, normalize, smoothstep, sqrt, vec2, vec3, vec4 } = tsl;

const THICK = 0.13;
const DISC = 0.0047;
const NEAR = { from: 0.35, to: 0.8 };
const THROUGH = 0.11;
const DYED = 0.45;
const RIBS = { bow: 0.035, dense: 0.16, tail: 0.3 };

class Parasol {
  readonly into = shared(new THREE.Matrix4());
  readonly tint = shared(new THREE.Color());
  readonly open = shared(0);

  cast(matrix: THREE.Matrix4, tuck: number, colour: THREE.Color, open: number) {
    const flat = this.into.value as THREE.Matrix4;
    flat.makeScale(1 - 0.82 * tuck, 1 - 0.53 * tuck, 1 - 0.5 * tuck).premultiply(matrix).invert();
    const tint = this.tint.value as THREE.Color;
    const most = Math.max(colour.r, colour.g, colour.b, 1e-3);
    tint.setRGB(1, 1, 1).lerp(white.copy(colour).multiplyScalar(1 / most), DYED).multiplyScalar(THROUGH);
    this.open.value = open;
  }
}

const white = new THREE.Color();

export const parasols = [new Parasol(), new Parasol()] as const;

const cover = Fn(([from, along]: N[]) => {
  const p = from.xy.sub(vec2(0, RISE)).toConst();
  const a = dot(along.xy, along.xy).max(1e-5).toConst();
  const b = dot(p, along.xy).toConst();
  const inner = SAIL.radius - THICK * 0.5;
  const root = b.mul(b).sub(a.mul(dot(p, p).sub(inner * inner)));
  const out = float(0).toVar();
  If(root.greaterThan(0), () => {
    for (const side of [1, -1]) {
      const t = b.negate().add(sqrt(root).mul(side)).div(a).toConst();
      const hit = from.add(along.mul(t)).toConst();
      const radial = normalize(hit.xy.sub(vec2(0, RISE)));
      const slope = dot(along.xy, radial).toConst();
      const u = atan(hit.x, hit.y.sub(RISE)).div(SAIL.arc).toConst();
      const chord = sqrt(max(u.mul(u).mul(-0.86).add(1), 0.02)).mul(SAIL.chord).toConst();
      const sweep = u.mul(u).mul(0.32);
      const cell = abs(fract(u.mul(SAIL.cells / 2)).sub(0.5)).mul(2).toConst();
      const c = hit.z.sub(sweep).div(chord).add(0.3).add(smoothstep(0.55, 1, hit.z.sub(sweep).div(chord).add(0.3)).mul(cell.pow2()).mul(RIBS.bow)).toConst();
      const body = min(abs(slope), 1).max(0.12);
      const lean = along.z.div(slope.abs().max(0.12).mul(slope.sign())).mul(THICK).div(chord).clamp(-0.5, 0.5);
      const low = min(c, c.add(lean));
      const high = max(c, c.add(lean));
      const blur = t.mul(DISC).add(0.02).div(body).toConst();
      const soft = blur.div(chord);
      const wide = blur.div(SAIL.radius * SAIL.arc);
      const inside = smoothstep(soft.negate(), soft, high).mul(smoothstep(soft.negate(), soft, low.oneMinus())).mul(smoothstep(wide.negate(), wide, abs(u).oneMinus()));
      const rib = smoothstep(0.9, 1, cell).mul(smoothstep(0.09, 0.02, wide)).mul(RIBS.dense);
      const cloth = c.clamp(0, 1).mul(RIBS.tail).oneMinus().add(rib).min(1);
      out.assign(max(out, inside.mul(cloth).mul(smoothstep(NEAR.from, NEAR.to, t))));
    }
  });
  return out;
});

export const shelter = (world: N, sun: N): N => Fn(() => {
  const light = vec3(1).toVar();
  for (const { into, tint, open } of parasols) {
    If(open.greaterThan(0), () => {
      const shade = cover(into.mul(vec4(world, 1)).xyz, into.mul(vec4(sun, 0)).xyz).mul(open);
      light.mulAssign(mix(vec3(1), tint, shade));
    });
  }
  return light;
})();
