import type * as THREE from 'three/webgpu';
import { tsl, type N } from '../core/tsl';
import type { Environment } from './env';

const { Break, clamp, dot, exp, float, Fn, If, Loop, max, mix, smoothstep, texture, texture3D, vec2, vec3, vec4 } = tsl;
const HEIGHT = 3250;
const HALF = 100;

// A broken layer above the peaks. Both the visible cloud and its penumbra
// travel in world space, so looking uphill gives the same weather as a dive.
export class HighCloud {
  constructor(private readonly env: Environment) {}

  private coords(xz: N) {
    return xz.div(vec2(8890, 5220)).add(vec2(0.96875, 0.734375));
  }

  private get wind() {
    return vec2(8, 3).mul(this.env.time);
  }

  private get amount() {
    return smoothstep(9, 14, this.env.sunEl);
  }

  readonly sun = Fn(([p]: N[]) => {
    const dir = this.env.sunDir;
    const travel = max(float(HEIGHT).sub(p.y), 0).div(max(dir.y, 0.03));
    const at = this.coords(p.xz.add(dir.xz.mul(travel)).sub(this.wind));
    // Filter out the small tufts over the long slant path to the snow.
    // This is the only tap in the ground shader, shared by every cascade.
    const veil = texture(this.env.noise, at, 3.25).rgb;
    const density = smoothstep(0.553, 0.722, dot(veil, vec3(0.77, 0.15, 0.08)));
    return density.mul(this.amount).mul(smoothstep(HEIGHT, HEIGHT - 200, p.y)).mul(0.73).oneMinus();
  });

  // A pane sees a filtered footprint of the same layer as the main view.
  // Intersect from the pane, not the pilot. Sliding past a building then
  // changes the reflection without dragging the clouds along with it.
  readonly reflection = Fn(([eye, dir, sky]: N[]) => {
    const env = this.env;
    const distance = float(HEIGHT).sub(eye.y).div(max(dir.y, 0.055));
    const q = eye.add(dir.mul(distance));
    const at = this.coords(q.xz.sub(this.wind));
    const footprint = mix(3.5, 1.6, smoothstep(0.07, 0.35, dir.y));
    const broad = dot(texture(env.noise, at, footprint).rgb, vec3(0.77, 0.15, 0.08));
    const density = smoothstep(0.587, 0.742, broad);
    const alpha = smoothstep(0.055, 0.25, dir.y).mul(this.amount).mul(density).mul(0.87);
    const cosine = dot(dir, env.sunDir).clamp(0, 1);
    const lobe = cosine.pow(9).mul(0.14).add(0.092);
    const silver = env.sunColor.mul(lobe).mul(density.mul(-0.6).add(1));
    const cloud = env.ambientUp.mul(0.34).add(silver);
    return mix(sky, cloud, alpha);
  });

  // Integrate into the reduced-resolution aerial pass behind the valley fog.
  // Reuse its volume texture, temporal jitter and depth-aware reconstruction.
  layer(eye: N, dir: N, sky: N, jitter: N, front: N, shape: THREE.Data3DTexture, steps: number) {
    const { env } = this;
    const billow = (q: N) => texture3D(shape, q.div(vec3(1270, 540, 806)), 0);
    const mass = (q: N, cloud: N) => {
      const broad = dot(texture(env.noise, this.coords(q.xz), 1.4).rgb, vec3(0.77, 0.15, 0.08));
      const h = q.y.sub(HEIGHT).div(HALF);
      // A shared condensation base with deeper tufts on the sunlit side.
      // Heterogeneous height keeps the ceiling from reading as a sheet.
      const base = h.add(0.17).negate().max(0).mul(1.93);
      const top = h.add(cloud.a.sub(0.5).mul(0.34)).max(0).mul(0.94);
      return broad.sub(0.621).mul(4.35).add(cloud.r.sub(0.56).mul(0.92)).sub(base.add(top).pow2());
    };
    If(sky.and(dir.y.greaterThan(0.055)).and(this.amount.greaterThan(0)).and(front.a.greaterThan(0.02)), () => {
      const span = float(2 * HALF).div(dir.y);
      const t0 = float(HEIGHT - HALF).sub(eye.y).div(dir.y);
      const ds = span.div(steps);
      const through = float(1).toVar();
      const light = vec3(0).toVar();
      const cosine = clamp(dot(dir, env.sunDir), 0, 1);
      const lobe = cosine.pow(9).mul(0.185).add(cosine.pow(90).mul(0.92)).add(0.092);
      const base = eye.sub(vec3(this.wind.x, 0, this.wind.y));
      Loop(steps, ({ i }: N) => {
        const q = base.add(dir.mul(t0.add(ds.mul(float(i).add(jitter)))));
        const cloud = billow(q);
        const body = mass(q, cloud);
        If(body.greaterThan(-0.34), () => {
          const wisps = texture3D(shape, q.add(cloud.gba.mul(52)).div(vec3(345, 217, 230)), 0);
          const edge = smoothstep(0.4, 0, body);
          const fray = wisps.b.mul(0.69).add(wisps.g.mul(0.31)).sub(0.5).mul(edge);
          const rho = smoothstep(-0.055, 0.42, body.add(cloud.g.sub(0.5).mul(0.31)).add(fray.mul(0.51)));
          const facing = q.add(env.sunDir.mul(114));
          const shade = max(mass(facing, billow(facing)), 0).mul(4.45).add(rho.mul(0.74));
          const sun = exp(shade.negate()).mul(lobe).add(exp(shade.mul(-0.45)).mul(0.041));
          const up = smoothstep(HEIGHT - HALF, HEIGHT + HALF, q.y);
          const diffuse = env.ambientUp.mul(mix(0.112, 0.47, up));
          const T = exp(rho.mul(ds).mul(-0.013));
          light.addAssign(env.sunColor.mul(sun).add(diffuse).mul(through).mul(T.oneMinus()));
          through.mulAssign(T);
        });
        If(through.lessThan(0.02), () => { Break(); });
      });
      If(through.lessThan(0.9999), () => {
        const center = eye.add(dir.mul(t0.add(span.mul(0.5))));
        const far = env.aerialFrom(eye, light.div(through.oneMinus()), center);
        const a = through.oneMinus().mul(smoothstep(0.055, 0.25, dir.y)).mul(this.amount);
        front.assign(vec4(front.rgb.add(far.mul(front.a).mul(a)), front.a.mul(a.oneMinus())));
      });
    });
  }
}
