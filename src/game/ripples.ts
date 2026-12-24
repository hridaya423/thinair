import { smoothstep } from '../core/math';
import type { Environment } from '../world/env';
import { CALL_SPEED } from './ride';

const DARK = { from: 0.08, to: 0.9 };
const FAR = { radius: 1000, pace: 2.6 };

export class Ripples {
  private readonly rings = [0, 1, 2].map(() => ({ age: 99, radius: 0, gain: 0 }));
  private turn = 0;

  constructor(private readonly env: Environment) {}

  send(x: number, y: number, z: number, radius: number, gain: number) {
    const i = this.turn++ % this.rings.length;
    Object.assign(this.rings[i], { age: 0, radius, gain });
    this.env.waves[i].value.set(x, y, z, 0);
  }

  still() {
    for (const ring of this.rings) ring.gain = 0;
  }

  update(dt: number) {
    const { env } = this;
    const lit = (env.lamp.value as number) * smoothstep(DARK.from, DARK.to, env.mood.night);
    this.rings.forEach((ring, i) => {
      ring.age += dt;
      const front = ring.age * CALL_SPEED * (ring.radius > FAR.radius ? FAR.pace : 1);
      env.waves[i].value.w = front;
      env.waveGain[i].value = ring.gain * (1 - smoothstep(0.55, 1.35, front / Math.max(ring.radius, 1))) * lit;
    });
  }
}
