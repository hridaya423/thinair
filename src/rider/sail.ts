import { clamp, drift, Spring } from '../core/math';
import { WIND_DIR, WIND_SPEED } from '../world/wind';

export const SAIL = { radius: 3.82, arc: 0.84, hang: 4.6, chord: 2.06, cells: 30 };
export const RISE = SAIL.hang - SAIL.radius;

const REACH = Math.sin(SAIL.arc) * SAIL.radius;

// Two damped modes, in metres. The risers take the load almost instantly,
// but the outer cells flex behind the pilot, then recover past neutral.
export class Tips {
  readonly left = new Spring(145, 12);
  readonly right = new Spring(145, 12);

  reset() {
    this.left.reset();
    this.right.reset();
  }

  update(dt: number, x: number, z: number, heading: number, time: number, load: number, brakeL: number, brakeR: number) {
    const dx = REACH * Math.cos(heading), dz = REACH * Math.sin(heading);
    x -= WIND_DIR[0] * WIND_SPEED * time;
    z -= WIND_DIR[1] * WIND_SPEED * time;
    const give = 0.13 / clamp(load, 0.7, 2);
    const bow = clamp(1 - load, -1, 0.8) * 0.065;
    const left = bow + 0.124 * brakeL + (drift(x - dx, z - dz, 7) - 0.5) * give;
    const right = bow + 0.124 * brakeR + (drift(x + dx, z + dz, 7) - 0.5) * give;
    const steps = Math.ceil(dt * 120);
    for (let i = 0; i < steps; i++) {
      this.left.step(left, dt / steps);
      this.right.step(right, dt / steps);
    }
  }
}
