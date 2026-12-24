import * as THREE from 'three/webgpu';
import { shared, tsl, type N } from '../core/tsl';
import type { Environment } from './env';
import { GRID, HALF } from './heightfield';

const {
  abs, clamp, float, Fn, floor, If, int, ivec2, max, mix, select, smoothstep, step, texture, textureLoad, uniform, vec2, vec4,
} = tsl;

export const CANOPY = 1024;
const CLOSE = 1024;
const LEAPS = 8;
const REACH = 2 ** LEAPS;
const STRIDE = 64;
const DISC = Math.tan(0.00465);

export function floatTexture(data: Float32Array, size: number) {
  const t = new THREE.DataTexture(data as Float32Array<ArrayBuffer>, size, size, THREE.RedFormat, THREE.FloatType);
  t.minFilter = t.magFilter = THREE.NearestFilter;
  t.needsUpdate = true;
  return t;
}

export class Umbra {
  readonly map: THREE.RenderTarget;
  readonly canopy: THREE.DataTexture;
  private readonly passes: { quad: THREE.QuadMesh; target: THREE.RenderTarget }[] = [];
  private readonly sunStep = uniform(new THREE.Vector3());
  private readonly last = new THREE.Vector3();
  private readonly corner = shared(new THREE.Vector2(1e6, 1e6));
  private readonly close: THREE.RenderTarget;
  private readonly rays: { quad: THREE.QuadMesh; target: THREE.RenderTarget }[] = [];
  private stale = false;

  constructor(heights: THREE.DataTexture, canopy: Float32Array, private readonly env: Environment) {
    this.canopy = floatTexture(canopy, CANOPY);
    this.map = this.build(heights);
    this.close = this.trace(heights);
  }

  readonly sunlit = Fn(([world]: N[], builder: N) => {
    const uv = world.xz.add(HALF).div(GRID);
    const blocker = texture(this.map.texture, uv, 0).r;
    const inside = step(0, uv.x).mul(step(uv.x, 1)).mul(step(0, uv.y)).mul(step(uv.y, 1));
    const far = builder.camera ? smoothstep(260, 1250, tsl.length(world.sub(tsl.cameraPosition))) : float(0);
    const soft = far.mul(11).add(3.5);
    const rough = mix(1, smoothstep(blocker.sub(soft), blocker.add(soft), world.y.add(1.2).add(far.mul(7))), inside);
    const at = world.xz.add(HALF).sub(this.corner);
    const edge = abs(at.sub(CLOSE / 2));
    const near = smoothstep(CLOSE * 0.5 - 4, CLOSE * 0.5 - 90, max(edge.x, edge.y)).toVar();
    const out = float(rough).toVar();
    If(near.greaterThan(0), () => {
      const ray = this.bilinear(this.close.texture, at, CLOSE).toVar();
      const dim = ray.y.mul(DISC).add(0.07);
      out.assign(mix(rough, smoothstep(ray.x.sub(dim), ray.x.add(dim), world.y.add(0.09)), near));
    });
    return out;
  });

  private bilinear(map: THREE.Texture, p: N, size: number): N {
    const q = p.sub(0.5);
    const i = floor(q);
    const f = q.sub(i);
    const at = (x: number, y: number) => textureLoad(map, clamp(ivec2(i).add(ivec2(x, y)), ivec2(0), ivec2(size - 1)), int(0)).rg;
    return mix(mix(at(0, 0), at(1, 0), f.x), mix(at(0, 1), at(1, 1), f.x), f.y);
  }

  private trace(heights: THREE.DataTexture) {
    const make = () => new THREE.RenderTarget(CLOSE, CLOSE, { type: THREE.FloatType, format: THREE.RGFormat, depthBuffer: false, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter });
    const pixel = tsl.uv().mul(CLOSE);
    const [a, b, out] = [make(), make(), make()];
    const pass = (target: THREE.RenderTarget, look: () => N) => {
      const m = new THREE.NodeMaterial();
      m.fragmentNode = Fn(() => vec4(look(), 0, 1))();
      this.rays.push({ quad: new THREE.QuadMesh(m), target });
    };
    const { x: dx, y: dz, z: rise } = { x: this.sunStep.x, y: this.sunStep.y, z: this.sunStep.z.div(GRID / CANOPY) };
    const along = vec2(dx, dz);
    const smooth = [1 / 6, 4 / 6, 1 / 6];
    pass(a, () => {
      const c = ivec2(floor(pixel).add(this.corner));
      let height: N = float(0);
      for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) {
        height = height.add(textureLoad(heights, clamp(c.add(ivec2(i, j)), ivec2(0), ivec2(GRID - 1)), int(0)).r.mul(smooth[i + 1] * smooth[j + 1]));
      }
      return vec2(height, 0);
    });
    let [from, to] = [a, b];
    for (let i = 0; i < LEAPS; i++) {
      const [source, leap] = [from.texture, 2 ** i];
      pass(to, () => {
        const here = textureLoad(source, ivec2(floor(pixel)), int(0)).rg;
        const there = this.bilinear(source, pixel.add(along.mul(leap)), CLOSE).add(vec2(rise.mul(-leap), leap));
        return select(there.x.greaterThan(here.x), there, here);
      });
      [from, to] = [to, from];
    }
    const source = from.texture;
    pass(out, () => {
      const beyond = pixel.add(this.corner).add(along.mul(REACH + 1)).div(GRID);
      const far = vec2((texture(this.map.texture, beyond, 0) as N).r.sub(rise.mul(REACH + 1)), REACH * 1.6);
      const there = this.bilinear(source, pixel.add(along), CLOSE).add(vec2(rise.negate(), 1));
      return select(far.x.greaterThan(there.x), far, there);
    });
    return out;
  }

  private build(heights: THREE.DataTexture) {
    const size = CANOPY;
    const make = () => new THREE.RenderTarget(size, size, {
      type: THREE.FloatType, format: THREE.RGFormat, depthBuffer: false, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter,
    });
    const a = make();
    const b = make();
    const out = new THREE.RenderTarget(size, size, {
      type: THREE.FloatType, format: THREE.RGFormat, depthBuffer: false, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter,
    });
    const uv = tsl.uv();
    const pixel = ivec2(floor(uv.mul(size)));
    const first = new THREE.NodeMaterial();
    const k = GRID / size;
    first.fragmentNode = Fn(() => {
      const c = pixel.mul(k);
      let h: N = float(0);
      for (const [i, j] of [[0, 0], [2, 0], [0, 2], [2, 2]]) h = max(h, textureLoad(heights, c.add(ivec2(i, j)), int(0)).r);
      return vec4(h, max(h, textureLoad(this.canopy, pixel, int(0)).r), 0, 1);
    })();
    this.passes.push({ quad: new THREE.QuadMesh(first), target: a });
    let src = a;
    let dst = b;
    const load = (t: THREE.RenderTarget, p: N) => {
      const q = p.sub(0.5);
      const i = floor(q);
      const f = q.sub(i);
      const at = (x: number, y: number) => {
        const c = ivec2(i).add(ivec2(x, y));
        const ok = c.x.greaterThanEqual(0).and(c.y.greaterThanEqual(0)).and(c.x.lessThan(size)).and(c.y.lessThan(size));
        return select(ok, textureLoad(t.texture, clamp(c, ivec2(0), ivec2(size - 1)), int(0)).rg, vec2(-9000));
      };
      return mix(mix(at(0, 0), at(1, 0), f.x), mix(at(0, 1), at(1, 1), f.x), f.y);
    };
    for (let i = 0; i < 10; i++) {
      const m = new THREE.NodeMaterial();
      const from = src;
      const reach = 2 ** i;
      m.fragmentNode = Fn(() => {
        const here = textureLoad(from.texture, pixel, int(0)).rg;
        const there = load(from, uv.mul(size).add(this.sunStep.xy.mul(reach))).sub(this.sunStep.z.mul(reach));
        return vec4(max(here, reach >= 64 ? there.rr : there), 0, 1);
      })();
      this.passes.push({ quad: new THREE.QuadMesh(m), target: dst });
      [src, dst] = [dst, src];
    }
    const last = new THREE.NodeMaterial();
    const from = src;
    last.fragmentNode = Fn(() => {
      const at = uv.mul(size).add(this.sunStep.xy);
      const raw = load(from, at).sub(this.sunStep.z);
      const tap = (x: number, y: number) => texture(from.texture, at.add(vec2(x, y)).div(size), 0).r;
      const near = tap(-3, 0).add(tap(3, 0)).add(tap(0, 3)).add(tap(0, -3));
      const far = tap(-5, -5).add(tap(-5, 5)).add(tap(5, -5)).add(tap(5, 5));
      const ridge = near.mul(0.16).add(far.mul(0.09)).sub(this.sunStep.z);
      const extra = smoothstep(0, 0.8, raw.g.sub(raw.r));
      return vec4(mix(raw.r, ridge, 0.78), mix(raw.r.sub(22), raw.g, extra), 0, 1);
    })();
    this.passes.push({ quad: new THREE.QuadMesh(last), target: out });
    return out;
  }

  update(renderer: THREE.WebGPURenderer, x: number, z: number) {
    const d = this.env.sunDir.value as THREE.Vector3;
    const corner = this.corner.value as THREE.Vector2;
    const start = (v: number) => Math.round((v + HALF) / STRIDE) * STRIDE - CLOSE / 2;
    if (Math.max(Math.abs(x + HALF - corner.x - CLOSE / 2), Math.abs(z + HALF - corner.y - CLOSE / 2)) > STRIDE) {
      corner.set(start(x), start(z));
      this.stale = true;
    }
    if (this.last.distanceToSquared(d) > 4e-6) {
      this.last.copy(d);
      const flat = Math.hypot(d.x, d.z);
      this.sunStep.value.set(d.x / flat, d.z / flat, (d.y / flat) * (GRID / CANOPY));
      this.draw(renderer, this.passes);
      this.stale = true;
    }
    if (this.stale) this.draw(renderer, this.rays);
    this.stale = false;
  }

  private draw(renderer: THREE.WebGPURenderer, passes: typeof this.passes) {
    for (const { quad, target } of passes) {
      renderer.setRenderTarget(target);
      quad.render(renderer);
    }
    renderer.setRenderTarget(null);
  }
}
