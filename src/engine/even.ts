import type { N } from '../core/tsl';

const STEEP = 8;
const FULL = 0.9995;

export class Even {
  private readonly gain: N;

  constructor(exposure: N) {
    this.gain = exposure.mul(STEEP);
  }

  press(light: N): N {
    const c = light.mul(this.gain);
    return c.div(c.add(1));
  }

  open(print: N): N {
    const c = print.min(FULL);
    return c.div(c.oneMinus()).div(this.gain);
  }
}
