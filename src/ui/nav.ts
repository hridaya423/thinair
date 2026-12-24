import { gamepad, type Device } from '../game/input';

const direction = (axis: number) => Math.abs(axis) > 0.55 ? Math.sign(axis) : 0;

export class Nav {
  private frame = 0;
  private held = 0;
  private next = 0;

  constructor(private readonly root: HTMLElement, private readonly screen: HTMLElement, private readonly back: () => boolean, private readonly device: (device: Device) => void) {
    addEventListener('keydown', this.keydown, true);
    addEventListener('pointerdown', this.pointer, true);
  }

  open() {
    this.close();
    const pad = gamepad();
    this.held = pad ? this.buttons(pad) : 0;
    const first = this.screen.querySelector<HTMLElement>('[data-first]');
    if (!first) return;
    first.focus({ preventScroll: true });
    this.frame = requestAnimationFrame(this.poll);
  }

  close() {
    cancelAnimationFrame(this.frame);
    this.frame = 0;
  }

  private readonly pointer = (e: PointerEvent) => {
    this.root.classList.remove('nav');
    // A menu click says nothing about how the player intends to steer.
    if (this.frame && e.pointerType === 'touch') this.device('touch');
  };

  private step(by: number, zone: HTMLElement) {
    const all = [...zone.querySelectorAll<HTMLElement>('button:not([tabindex="-1"]), input, a, [tabindex="0"]')].filter((e) => e.offsetParent);
    const at = all.indexOf(document.activeElement as HTMLElement) + by;
    if (zone.matches('.pane') && !all[at]) return by < 0 ? this.rail() : this.screen.querySelector<HTMLElement>('[data-act="back"]')?.focus();
    all[(at + all.length) % all.length]?.focus();
  }

  private rail() {
    this.screen.querySelector<HTMLElement>('.rail :is([aria-current], [data-first])')?.focus();
  }

  private enter(at: 0 | -1) {
    [...this.screen.querySelectorAll<HTMLElement>('.pane :is(input, [tabindex="0"])')].at(at)?.focus();
  }

  private move(by: number) {
    const source = this.screen.querySelector<HTMLElement>('.sources');
    if (source && document.activeElement === source) {
      const at = source.scrollTop;
      source.scrollTop += by * source.clientHeight * 0.66;
      if (at !== source.scrollTop) return;
    }
    const pane = this.screen.querySelector('.pane');
    const zone = document.activeElement?.closest<HTMLElement>('.rail, .pane');
    if (pane && zone !== pane) return by > 0 && zone ? this.enter(0) : by < 0 && !zone ? this.enter(-1) : undefined;
    this.step(by, zone ?? this.screen);
  }

  private turn(x: number) {
    const el = document.activeElement;
    if (el instanceof HTMLInputElement && el.type === 'range') {
      if (x > 0) el.stepUp();
      else el.stepDown();
      el.dispatchEvent(new Event('input', { bubbles: true }));
    } else if (el instanceof HTMLElement && el.dataset.cycle) el.dispatchEvent(new CustomEvent('turn', { bubbles: true, detail: x }));
    else {
      const rail = el?.closest<HTMLElement>('.rail');
      if (rail) this.step(x, rail);
      else if (!this.screen.querySelector('.pane')) this.move(x);
    }
  }

  private go(x: number, y: number) {
    this.root.classList.add('nav');
    if (y) this.move(y);
    else if (x) this.turn(x);
  }

  private readonly keydown = (e: KeyboardEvent) => {
    if (!this.frame) return;
    if (e.code === 'Tab' || e.code.startsWith('Arrow') || e.code === 'Space' || e.code.endsWith('Enter')) this.device('keys');
    if (e.code === 'Tab') {
      this.root.classList.add('nav');
      this.step(e.shiftKey ? -1 : 1, this.screen);
      e.preventDefault();
      return;
    }
    if (e.target instanceof HTMLInputElement && e.target.readOnly && e.code.startsWith('Arrow')) return;
    const x = e.code === 'ArrowRight' ? 1 : e.code === 'ArrowLeft' ? -1 : 0;
    const y = e.code === 'ArrowDown' ? 1 : e.code === 'ArrowUp' ? -1 : 0;
    if (x || y) this.go(x, y);
    else if (!(e.code === 'Escape' && this.back())) return;
    e.preventDefault();
    e.stopImmediatePropagation();
  };

  private buttons(pad: Gamepad) {
    return Number(pad.buttons[0]?.pressed ?? false) + 2 * Number(pad.buttons[1]?.pressed ?? false);
  }

  private readonly poll = (now: number) => {
    this.frame = requestAnimationFrame(this.poll);
    const pad = gamepad();
    if (!pad) return;
    const b = pad.buttons;
    const x = direction(pad.axes[0]) || (b[15]?.pressed ? 1 : 0) - (b[14]?.pressed ? 1 : 0);
    const y = direction(pad.axes[1]) || (b[13]?.pressed ? 1 : 0) - (b[12]?.pressed ? 1 : 0);
    if (!x && !y) this.next = 0;
    else if (now >= this.next) {
      this.next = now + (this.next ? 130 : 320);
      this.device('pad');
      this.go(x, y);
    }
    const down = this.buttons(pad);
    const hit = down & ~this.held;
    this.held = down;
    if (hit) this.device('pad');
    if (hit & 2) this.back();
    else if (hit & 1) {
      this.root.classList.add('nav');
      (document.activeElement as HTMLElement | null)?.click();
    }
  };
}
