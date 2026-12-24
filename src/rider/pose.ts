import { Vector3 } from 'three';
import { lerp, wrapAngle } from '../core/math';
import type { Flight } from './flight';

const GIVE = { step: 0.08, rate: 13 };

export class Pose {
  readonly pos = new Vector3();
  heading = 0;
  bank = 0;
  climb = 0;
  load = 1;
  spin = 0;
  flip = 0;
}

export class PoseTrack {
  readonly view = new Pose();
  private readonly a = new Pose();
  private readonly b = new Pose();
  private readonly raw = new Vector3();
  private readonly jump = new Vector3();
  private readonly slack = new Vector3();

  private read(f: Flight, p: Pose) {
    p.pos.copy(f.pos);
    p.heading = f.heading;
    p.bank = f.bank;
    p.climb = f.climb;
    p.load = f.mode === 'air' ? Math.min(3, Math.hypot(Math.max(f.load, 0), Math.tan(f.bank))) : f.load;
    const k = f.trick;
    const u = k ? k.time / k.duration : 0;
    const turn = u * u * (3 - 2 * u) * Math.PI * 2;
    p.spin = k?.kind === 'roll' ? turn * k.dir : 0;
    p.flip = k?.kind === 'loop' ? turn : 0;
  }

  reset(f: Flight) {
    this.read(f, this.a);
    this.read(f, this.b);
    this.raw.copy(f.pos);
    this.slack.set(0, 0, 0);
    this.blend(1);
  }

  push(f: Flight, dt: number) {
    const { a, b, raw, jump, slack } = this;
    a.pos.copy(b.pos);
    a.heading = b.heading;
    a.bank = b.bank;
    a.climb = b.climb;
    a.load = b.load;
    a.spin = b.spin;
    a.flip = b.flip;
    this.read(f, b);
    jump.subVectors(f.pos, raw).addScaledVector(f.vel, -dt);
    raw.copy(f.pos);
    const size = jump.length();
    if (size > GIVE.step) slack.addScaledVector(jump, GIVE.step / size - 1);
    b.pos.add(slack.multiplyScalar(Math.exp(-GIVE.rate * dt)));
  }

  blend(t: number) {
    const { a, b, view: v } = this;
    v.pos.lerpVectors(a.pos, b.pos, t);
    v.heading = b.heading - wrapAngle(b.heading - a.heading) * (1 - t);
    v.bank = lerp(a.bank, b.bank, t);
    v.climb = lerp(a.climb, b.climb, t);
    v.load = lerp(a.load, b.load, t);
    v.spin = b.spin === 0 ? 0 : lerp(a.spin, b.spin, t);
    v.flip = b.flip === 0 ? 0 : lerp(a.flip, b.flip, t);
    return v;
  }
}
