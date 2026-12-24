import { clamp, damp, saturate } from '../core/math';
import type { Shot } from './shot';

export const FIRST_LIGHT = 0.69;
export const FIRST_THAW = 0.72;
const MOVE = 3.8;
const STEP = 0.05;
const STILL = 1.2;

export interface Wish { target: number; panel: number; pointer?: { x: number; y: number } }

export class Approach {
  readonly wish: Wish = { target: 0, panel: 0 };
  readonly shot: Shot = { arrive: 0, panel: 0, dive: 0, x: 0, y: 0, time: STILL };
  share = 0;

  constructor(readonly epoch: number, readonly calm: boolean) {}

  settle(shot: Shot) {
    Object.assign(this.shot, shot);
    this.wish.target = 1;
  }

  step(delta: number) {
    const { shot, wish, calm } = this;
    const dt = clamp(delta, 0, STEP);
    this.share = damp(this.share, wish.target, 2.6, dt);
    // Ice melts as the world loads. The camera follows its own clock so
    // stalls and cache hits cannot freeze or speed up the move.
    shot.arrive = calm ? 1 : saturate(shot.arrive + dt / MOVE);
    shot.panel = calm ? wish.panel : damp(shot.panel, wish.panel, 5, dt);
    if (calm) return;
    shot.time = (performance.timeOrigin + performance.now() - this.epoch) / 1000;
    shot.x = damp(shot.x, wish.pointer?.x ?? 0, 3.2, dt);
    shot.y = damp(shot.y, wish.pointer?.y ?? 0, 3.2, dt);
  }
}
