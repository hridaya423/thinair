import * as THREE from 'three/webgpu';
import { smoothstep as ease } from '../../core/math';
import { tsl, type N } from '../../core/tsl';
import { FINISH, type Course } from '../../game/course';
import type { Environment } from '../env';
import { GRID, HALF } from '../heightfield';
import type { Terrain } from '../terrain';

const { Break, dot, exp, float, If, Loop, max, min, mix, normalize, sin, smoothstep, sqrt, texture, texture3D, uniform, vec3, vec4 } = tsl;

// During the turn on the lake the whole front is in view. Integrate the
// suspended snow in the same reduced-resolution pass as the mountain air.
// Local z points uphill. The dense head carries snow forward, while the
// finer, higher billows lose horizontal speed and linger over the slope.
export class Runout {
  private readonly origin = uniform(new THREE.Vector4(0, 0, 0, 0));
  private readonly track = uniform(new THREE.Vector4(0, 0, 0, 0));
  private readonly point = { x: 0, y: 0, z: 0, s: 0 };
  private readonly steps: number;

  constructor(private readonly env: Environment, private readonly terrain: Terrain, private readonly shape: THREE.Data3DTexture, steps: number) {
    this.steps = Math.round(steps * 0.74 + 8);
  }

  update(course: Course, front: number, lake: number) {
    const blend = ease(0.036, 0.092, lake);
    const weight = blend * ease(0.416, 0.408, lake);
    this.origin.value.w = weight;
    if (weight > 0) {
      const p = course.at(front, this.point);
      const h = course.heading(p.s);
      this.origin.value.set(p.x, p.y, p.z, weight);
      this.track.value.set(Math.cos(h), Math.sin(h), front - FINISH, lake);
    }
    return blend;
  }

  reset() {
    this.origin.value.set(0, 0, 0, 0);
    this.track.value.set(0, 0, 0, 0);
  }

  private local(p: N) {
    const side = this.track.xy;
    return vec3(dot(p.xz, side), p.y, dot(p.xz, tsl.vec2(side.y.negate(), side.x)));
  }

  // Return a signed distance into the suspended layer, with a pulse of
  // denser snow below each crest. Vary the source along the width of the
  // front so the upper edge is broken by clefts between neighbouring rolls.
  private body(p: N) {
    const travel = this.track.z;
    const lift = smoothstep(0, 35, p.y);
    const edge = p.x.pow2().mul(0.0032);
    const q = vec3(p.x, p.y.sub(travel.mul(0.19)), p.z.sub(travel.mul(lift.mul(0.57).add(0.18))));
    const b = texture3D(this.shape, q.div(vec3(140, 138, 165)), 0);
    const pulse = sin(p.x.mul(0.165).add(q.z.mul(0.18)).sub(travel.mul(0.063)).add(b.a.mul(3.5)));
    const aft = p.z.sub(edge).add(pulse.mul(3.4)).add(b.a.sub(0.5).mul(12));
    const crest = sqrt(aft.add(1.5).max(0.01)).mul(6.5).min(49).add(3.6);
    const shape = min(crest.sub(p.y), aft.add(2.5).sub(p.y.mul(0.36)));
    const rolling = q.add(b.gba.sub(0.5).mul(10)).add(vec3(0, p.z.mul(0.18), p.y.mul(0.46)));
    const curls = texture3D(this.shape, rolling.div(vec3(41, 44, 46)), 0);
    const bulk = b.r.sub(0.59).mul(40).add(b.g.sub(0.5).mul(13)).add(b.a.sub(0.5).mul(12));
    const tuft = curls.r.sub(0.59).mul(23).add(curls.g.sub(0.5).mul(6.1));
    const fold = bulk.mul(lift.mul(0.86).add(0.43)).add(tuft);
    const surface = shape.add(fold.mul(smoothstep(3.4, -15, shape).mul(0.4).negate().add(1)));
    const nose = min(aft.mul(1.2).add(5.3), pulse.mul(1.3).add(3.1).sub(p.y));
    return { edge: max(nose.add(tuft.mul(0.6)), surface), rolling, curls };
  }

  layer(eye: N, dir: N, reach: N, jitter: N, result: N) {
    const { env, steps } = this;
    const facing = this.local(dir);
    If(this.origin.w.greaterThan(0).and(facing.z.greaterThan(0.02)), () => {
      const at = this.local(eye.sub(this.origin.xyz));
      const reflected = float(1).toVar();
      const start = vec3(at).toVar();
      const ray = vec3(facing).toVar();
      const stop = float(reach).toVar();
      // Trace across the same billows in the ice. Only reflect at a real
      // lake pixel, before the ray has reached the advancing snow.
      If(facing.y.lessThan(-0.002).and(reach.lessThan(140)).and(at.z.add(facing.z.mul(reach)).lessThan(-1)), () => {
        const hit = eye.add(dir.mul(reach));
        const ice = texture(this.terrain.ground, hit.xz.add(HALF).div(GRID), 0).depth(1).g;
        If(ice.greaterThan(0.01), () => {
          const ripple = texture(env.noise, hit.xz.mul(0.14), 1).rg.sub(0.5);
          start.addAssign(facing.mul(reach));
          ray.assign(normalize(vec3(facing.x, facing.y.negate(), facing.z).add(vec3(ripple.mul(0.18), 0))));
          stop.assign(180);
          reflected.assign(ice.mul(facing.y.add(1).max(0).pow(5).mul(0.46).add(0.018)));
        });
      });
      const enter = max(0, start.z.add(12).negate().div(ray.z));
      const span = min(stop.sub(enter), 114);
      const ds = span.div(steps);
      const light = vec3(0).toVar();
      const through = float(1).toVar();
      const sun = this.local(env.sunDir);
      const up = normalize(sun.mul(0.8).add(vec3(0, 0.8, 0)));
      If(span.greaterThan(0), () => {
        Loop(steps, ({ i }: N) => {
          const u = float(i).add(jitter).div(steps);
          const t = enter.add(span.mul(u).mul(u.mul(0.57).add(0.43)));
          const h = ds.mul(u.mul(1.14).add(0.43));
          const p = start.add(ray.mul(t));
          If(p.y.greaterThan(78).or(p.y.lessThan(-2)).or(p.x.abs().greaterThan(122)), () => { Break(); });
          const { edge, rolling, curls } = this.body(p);
          If(edge.greaterThan(-4), () => {
            const fine = texture3D(this.shape, rolling.add(curls.gba.mul(2.05)).div(11.8), 0);
            const salt = texture3D(this.shape, rolling.add(fine.gba.mul(0.79)).div(3.65), 0);
            const fray = fine.r.sub(0.59).mul(7.4).add(fine.b.sub(0.5).mul(2.85)).add(salt.g.sub(0.5).mul(1.83));
            const rho = smoothstep(-1.95, 1.93, edge.add(fray));
            const low = smoothstep(8, 0, p.y);
            const width = smoothstep(119, 77, p.x.abs());
            const extinction = rho.mul(width).mul(low.mul(0.16).add(0.274));
            const before = this.body(p.add(up.mul(3.6))).edge;
            const ledge = this.body(p.add(up.mul(10.1))).edge;
            const occlusion = smoothstep(-7, 6, before).mul(1.25).add(smoothstep(-10, 9, ledge).mul(0.88));
            const shade = occlusion.add(rho.mul(0.3)).add(fine.b.sub(0.5).mul(0.3)).max(0);
            const open = exp(shade.negate());
            const diffuse = smoothstep(0, 32, p.y).mul(0.105).add(0.087).add(open.mul(0.31));
            const beam = open.mul(smoothstep(7, 31, p.y).mul(0.022).add(0.005)).add(0.0032);
            const scatter = env.ambientUp.mul(vec3(1.085, 1.074, 0.858)).mul(diffuse).add(env.sunColor.mul(beam));
            const trans = exp(extinction.mul(h).negate());
            light.addAssign(through.mul(trans.oneMinus()).mul(scatter));
            through.mulAssign(trans);
          });
          If(through.lessThan(0.018), () => { Break(); });
        });
      });
      const weight = this.origin.w.mul(reflected);
      const sky = vec4(light.add(result.rgb.mul(through)), through.mul(result.a));
      result.assign(mix(result, sky, weight));
    });
  }
}
