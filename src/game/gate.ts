import { clamp } from '../core/math';
import type { Controls } from '../rider/flight';
import { Practice } from './practice';

export type Launch = 'perfect' | 'good' | 'plain';

const LAMPS = 3;
const PERFECT = 0.13;
const GOOD = 0.3;
const SWING = 0.6;

export const PACE = { first: 0.95, calm: 0.7, again: 0.4 };

export function grade(off: number): Launch {
  const miss = Math.abs(off);
  return miss < PERFECT ? 'perfect' : miss < GOOD ? 'good' : 'plain';
}

export class Gate {
  waiting = false;
  readonly practice = new Practice();
  private pace = PACE.again;
  private clock = 0;
  private beat = 0;
  private released = -9;

  constructor(private readonly beep: (n: 3 | 2 | 1 | 0) => void) {}

  begin(waiting: boolean, pace: number, teach = false) {
    this.waiting = waiting;
    this.practice.begin(waiting && teach);
    this.pace = pace;
    this.clock = this.beat = 0;
    this.released = -9;
  }

  get left() {
    return LAMPS * this.pace - this.clock;
  }

  get doors() {
    const u = clamp(this.clock / SWING, 0, 1);
    return 1 - (1 - u) ** 3;
  }

  update(dt: number, c: Controls) {
    if (this.waiting) {
      if (!c.hold && !c.pressed) return false;
      this.waiting = false;
    }
    if (c.released) this.released = this.clock;
    while (this.beat <= LAMPS && this.clock >= this.beat * this.pace) this.beep((LAMPS - this.beat++) as 3 | 2 | 1 | 0);
    this.clock += dt;
    return this.beat > LAMPS;
  }

  get launch(): Launch {
    return grade(this.released - LAMPS * this.pace);
  }
}
