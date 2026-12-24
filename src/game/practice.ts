// Bits let two quick taps between frames count independently.
export const LEFT = 1, RIGHT = 2, TUCK = 4, LIFT = 8;
const TURN = LEFT | RIGHT;
const SPEED = TUCK | LIFT;
const CONFIRM = 0.38;

export type Drill = 'steer' | 'pitch' | 'ready';

export class Practice {
  drill: Drill = 'ready';
  tried = 0;
  private confirmed = 0;

  get active() { return this.drill !== 'ready'; }
  get steered() { return (this.tried & TURN) === TURN; }

  begin(teach: boolean) {
    this.drill = teach ? 'steer' : 'ready';
    this.tried = this.confirmed = 0;
  }

  update(dt: number, moves: number, skip: boolean) {
    if (this.drill === 'ready') return;
    if (skip) {
      this.drill = 'ready';
      return;
    }
    this.tried |= moves;
    const target = this.drill === 'steer' ? TURN : SPEED;
    if ((this.tried & target) !== target) return;
    this.confirmed += dt;
    if (this.confirmed < CONFIRM) return;
    this.confirmed = 0;
    this.drill = this.drill === 'steer' ? 'pitch' : 'ready';
  }
}
