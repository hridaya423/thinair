import { FINISH } from './course';
import type { Loss } from './race';
import type { Versus } from './riders';

export const REST = 2;
export const RUN_UP = { least: 1.5, clear: 1.1, most: 4 };

export class Retake {
  by: number | null = null;
  rested = 0;
  readonly label: Versus;
  private began = -1;

  get took() {
    return this.part.took + (this.by ?? 0);
  }

  constructor(readonly part: Loss) {
    this.label = [part.name, part.name];
  }

  update(s: number, time: number, finished: boolean) {
    if (this.by !== null) return null;
    if (this.began < 0) {
      if (s >= this.part.from) this.began = time;
      return null;
    }
    if (!finished && (s < this.part.to || this.part.to === FINISH)) return null;
    return (this.by = time - this.began - this.part.took);
  }
}
