import { clamp, damp } from '../core/math';
import type { Controls } from '../rider/flight';
import { LEFT as TURN_LEFT, RIGHT as TURN_RIGHT, TUCK, LIFT } from './practice';

type Action = 'call' | 'restart' | 'pause' | 'mute' | 'photo' | 'retake';

const KEYS: Record<string, Action> = {
  KeyE: 'call', ShiftLeft: 'call', ShiftRight: 'call', KeyR: 'restart', Escape: 'pause', KeyP: 'photo', KeyM: 'mute', KeyT: 'retake',
};
const KEYED = 12;
const HELD = new Set(['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'KeyA', 'KeyD', 'KeyW', 'KeyS', 'KeyQ', 'KeyZ', 'KeyC', 'Space']);
const PAD: Partial<Record<number, Action>> = { 2: 'call', 1: 'call', 5: 'call', 7: 'call', 3: 'restart', 4: 'retake', 9: 'pause' };

const RIGHT = ['ArrowRight', 'KeyD'];
const LEFT = ['ArrowLeft', 'KeyA', 'KeyQ'];
const UP = ['ArrowUp', 'KeyW', 'KeyZ'];
const DOWN = ['ArrowDown', 'KeyS'];
const INTENT = 0.26;
const NONE: Pick<Gamepad, 'buttons'> = { buttons: [] };
const dead = (v: number) => (Math.abs(v) < 0.14 ? 0 : (v - Math.sign(v) * 0.14) / 0.86);
const curve = (v: number) => Math.sign(v) * Math.max(0, Math.abs(v) - 0.06) ** 1.3 * 1.08;

export type Device = 'keys' | 'mouse' | 'pad' | 'touch';

export function gamepad() {
  try {
    const pads = navigator.getGamepads?.();
    if (pads) for (const pad of pads) if (pad?.connected && pad.mapping === 'standard') return pad;
  } catch {}
  return null;
}

export class Input {
  readonly controls: Controls = { steer: 0, pitch: 0, hold: false, pressed: false, released: false };
  invert = false;
  sensitivity = 1;
  readonly look = { x: 0, y: 0 };
  enabled = false;
  atGate = false;
  device: Device = 'keys';
  skipped = false;
  moves = 0;
  onAction: (a: Action) => void = () => {};
  onDevice: (d: Device) => void = () => {};
  private readonly down = new Set<string>();
  private readonly mouse = { x: 0, y: 0, buttons: 0, held: false, centred: false };
  private readonly stick = { id: -1, x0: 0, y0: 0, x: 0, y: 0 };
  private readonly thumb = { id: -1 };
  private pad: Gamepad | null = null;
  private padButtons: boolean[] = [];
  private waitForA = false;
  private held = false;
  private steer = 0;
  private pitch = 0;

  constructor(surface: HTMLElement) {
    addEventListener('keydown', this.keydown);
    addEventListener('keyup', this.keyup);
    addEventListener('blur', this.release);
    surface.addEventListener('pointerdown', this.pointerdown);
    addEventListener('pointermove', this.pointermove);
    addEventListener('pointerup', this.pointerup);
    addEventListener('pointercancel', this.pointerup);
    surface.addEventListener('contextmenu', (e) => e.preventDefault());
  }

  use(d: Device) {
    if (d === this.device) return;
    this.release();
    this.device = d;
    this.onDevice(d);
  }

  private readonly release = () => {
    this.down.clear();
    this.mouse.buttons = 0;
    this.mouse.held = this.mouse.centred = false;
    this.mouse.x = this.mouse.y = 0;
    this.stick.id = this.thumb.id = -1;
    this.stick.x = this.stick.y = this.look.x = this.look.y = 0;
    this.controls.steer = this.controls.pitch = this.steer = this.pitch = 0;
    this.controls.hold = this.held = false;
    this.consume();
  };

  private hold(down: boolean) {
    if (down && !this.held) this.controls.pressed = true;
    if (!down && this.held) this.controls.released = true;
    this.held = this.controls.hold = down;
  }

  private readonly keydown = (e: KeyboardEvent) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.target instanceof HTMLInputElement) return;
    if ((e.code === 'Space' || e.code.endsWith('Enter')) && (e.target as HTMLElement | null)?.tagName === 'BUTTON') return;
    if (this.enabled && HELD.has(e.code)) {
      e.preventDefault();
      this.use('keys');
      this.down.add(e.code);
      if (LEFT.includes(e.code)) this.moves |= TURN_LEFT;
      if (RIGHT.includes(e.code)) this.moves |= TURN_RIGHT;
      if (UP.includes(e.code)) this.moves |= this.invert ? LIFT : TUCK;
      if (DOWN.includes(e.code)) this.moves |= this.invert ? TUCK : LIFT;
      if (e.code === 'Space') this.hold(true);
    }
    if (e.repeat) return;
    if (this.enabled && (e.code === 'Enter' || e.code === 'NumpadEnter')) this.skipped = true;
    const action = KEYS[e.code];
    if (action) this.onAction(action);
  };

  private readonly keyup = (e: KeyboardEvent) => {
    if (this.down.delete(e.code) && e.code === 'Space' && this.device === 'keys') this.hold(false);
  };

  private readonly pointerdown = (e: PointerEvent) => {
    if (!this.enabled) return;
    if (e.pointerType === 'touch') {
      this.use('touch');
      if (e.clientX < innerWidth / 2 && this.stick.id < 0) Object.assign(this.stick, { id: e.pointerId, x0: e.clientX, y0: e.clientY, x: 0, y: 0 });
      else if (this.thumb.id < 0) {
        this.thumb.id = e.pointerId;
        this.hold(true);
      }
      return;
    }
    // A focus click in the hut must not change the controls or start a run.
    // Mouse riders opt in with the control in the corner.
    if (this.atGate && this.device !== 'mouse') return;
    this.use('mouse');
    this.mouse.centred = true;
    this.press(e.buttons);
  };

  private press(buttons: number) {
    const { mouse } = this;
    const added = buttons & ~mouse.buttons;
    mouse.buttons = buttons;
    const held = (buttons & 1) === 1;
    if (held !== mouse.held) {
      mouse.held = held;
      if (this.device === 'mouse') this.hold(held);
    }
    if (added & 2) this.onAction('call');
  }

  private readonly pointermove = (e: PointerEvent) => {
    if (!this.enabled) return;
    if (e.pointerId === this.stick.id) {
      this.stick.x = clamp((e.clientX - this.stick.x0) / 70, -1, 1);
      this.stick.y = clamp((e.clientY - this.stick.y0) / 70, -1, 1);
      return;
    }
    if (this.device !== 'mouse' || e.pointerType === 'touch') return;
    if (this.mouse.buttons) this.press(e.buttons);
    const span = Math.min(innerWidth, innerHeight * 1.4) * 0.34;
    const x = (e.clientX - innerWidth / 2) / span;
    const y = (e.clientY - innerHeight * 0.52) / (span * 0.8);
    if (this.atGate && !this.mouse.centred && Math.max(Math.abs(x), Math.abs(y)) > 0.42) return;
    this.mouse.centred = true;
    this.mouse.x = clamp(x, -1, 1);
    this.mouse.y = clamp(y, -1, 1);
  };

  private readonly pointerup = (e: PointerEvent) => {
    if (e.pointerId === this.stick.id) Object.assign(this.stick, { id: -1, x: 0, y: 0 });
    else if (e.pointerId === this.thumb.id) {
      this.thumb.id = -1;
      if (this.device === 'touch') this.hold(false);
    } else if (e.pointerType !== 'touch' && this.mouse.buttons) this.press(0);
    else return;
    if (e.type === 'pointercancel') this.consume();
  };

  buttons() {
    const before = this.pad;
    this.pad = gamepad();
    if (before && !this.pad && this.device === 'pad') this.use('keys');
    const { buttons } = this.pad ?? NONE;
    if (!buttons[0]?.pressed) this.waitForA = false;
    this.padButtons.length = buttons.length;
    for (let i = 0; i < buttons.length; i++) {
      const was = this.padButtons[i];
      const now = (this.padButtons[i] = buttons[i].pressed && (i !== 0 || !this.waitForA));
      if (now && !was && PAD[i]) this.onAction(PAD[i]!);
    }
  }

  private axis(plus: string[], minus: string[]) {
    let v = 0;
    for (const k of plus) if (this.down.has(k)) v = 1;
    for (const k of minus) if (this.down.has(k)) return v - 1;
    return v;
  }

  poll(dt: number) {
    const c = this.controls;
    let x = this.axis(RIGHT, LEFT);
    let y = this.axis(UP, DOWN);
    let hold = this.down.has('Space');
    let analog = false;

    const pad = this.pad;
    if (pad) {
      const px = dead(pad.axes[0]) + (pad.buttons[15]?.pressed ? 1 : 0) - (pad.buttons[14]?.pressed ? 1 : 0);
      const py = -dead(pad.axes[1]) + (pad.buttons[12]?.pressed ? 1 : 0) - (pad.buttons[13]?.pressed ? 1 : 0);
      if (Math.abs(px) > INTENT || Math.abs(py) > INTENT || this.padButtons.includes(true)) this.use('pad');
      if (this.device === 'pad') {
        x = px;
        y = py;
        hold = this.padButtons[0];
        analog = true;
      }
    }
    if (this.device === 'mouse') {
      x = clamp(curve(this.mouse.x), -1, 1);
      y = clamp(-curve(this.mouse.y), -1, 1);
      hold = this.mouse.held;
      analog = true;
    } else if (this.device === 'touch') {
      x = this.stick.x;
      y = -this.stick.y;
      hold = this.thumb.id >= 0;
      analog = true;
    }
    if (this.invert) y = -y;
    if (x < -INTENT) this.moves |= TURN_LEFT;
    if (x > INTENT) this.moves |= TURN_RIGHT;
    if (y > INTENT) this.moves |= TUCK;
    if (y < -INTENT) this.moves |= LIFT;
    if (analog) {
      x *= this.sensitivity;
      y *= this.sensitivity;
    }
    this.look.x = this.device === 'pad' && pad ? pad.axes[2] : 0;
    this.look.y = this.down.has('KeyC') ? 1 : this.device === 'pad' && pad ? -pad.axes[3] : 0;
    const rate = analog ? 30 : KEYED;
    this.steer = damp(this.steer, clamp(x, -1, 1), rate, dt);
    this.pitch = damp(this.pitch, clamp(y, -1, 1), rate, dt);
    c.steer = this.steer;
    c.pitch = this.pitch;
    this.hold(hold);
    return c;
  }

  get skip() {
    return this.skipped || (this.device !== 'keys' && this.controls.pressed);
  }

  consume() {
    this.skipped = false;
    this.moves = 0;
    this.controls.pressed = this.controls.released = false;
  }

  still() {
    this.release();
    this.pad = gamepad();
    this.padButtons = (this.pad ?? NONE).buttons.map((b) => b.pressed);
    // A confirms menu choices as well as starting the countdown. Require
    // a fresh press after choosing a race or resuming from pause.
    this.waitForA = !!this.padButtons[0];
    if (this.waitForA) this.padButtons[0] = false;
  }

  rumble(strong: number, weak: number, ms: number) {
    if (this.device !== 'pad') return;
    this.pad?.vibrationActuator?.playEffect?.('dual-rumble', { duration: ms, strongMagnitude: strong, weakMagnitude: weak }).catch(() => {});
  }
}
