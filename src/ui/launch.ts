import type { Device } from '../game/input';
import { LEFT, RIGHT, TUCK, LIFT, type Drill, type Practice } from '../game/practice';
import { label } from '../game/riders';
import { clock, HANDS, inverted } from './words';

type Step = Drill | 'countdown';
const SKIP = { keys: 'Enter', mouse: 'Enter', touch: '', pad: 'X' };
const TURN = { keys: 'Try both turns', mouse: 'Move either side of centre', touch: 'Drag your left thumb both ways', pad: 'Tilt the left stick both ways' };
const PAIR = { keys: ['A', 'D'], mouse: ['Move left', 'Move right'], touch: ['Drag left', 'Drag right'], pad: ['Stick left', 'Stick right'] };
const key = (name: string) => `<kbd>${name}</kbd>`;
const hold = { keys: 'Hold ' + key('Space'), mouse: 'Hold the left mouse button', touch: 'Hold the right side', pad: 'Hold ' + key('A') };
const move = (flag: number, name: string, action = '') => `<span data-move="${flag}">${key(name)}${action}</span>`;

export class Launch {
  private readonly cue = document.createElement('div');
  private readonly skip = document.createElement('button');
  private readonly back = document.createElement('button');
  private readonly swap = document.createElement('button');
  private practice?: Practice;
  private goal = '';
  private step?: Step;
  private tried = 0;
  private replay = false;
  private held = false;
  private device: Device = 'keys';
  private invert = false;

  constructor(private readonly root: HTMLElement, skip: () => void, exit: () => void, switchTo: (d: Device) => void) {
    this.cue.className = 'instruction';
    this.cue.setAttribute('role', 'status');
    this.cue.setAttribute('aria-atomic', 'true');
    this.skip.className = 'skip';
    this.skip.onclick = skip;
    this.back.textContent = 'Back to title';
    this.back.className = 'return';
    this.back.onclick = exit;
    this.swap.className = 'swap';
    this.swap.onclick = () => {
      this.swap.blur();
      switchTo(this.device === 'keys' ? 'mouse' : 'keys');
    };
    root.append(this.cue, this.skip, this.back, this.swap);
  }

  open(practice: Practice, rival: { bib: number; time: number } | null, replay: boolean) {
    this.practice = practice;
    this.goal = rival ? `${label(rival.bib)}  ·  Beat ${clock(rival.time).replace(/\.00$/, '')}` : 'Solo run';
    this.replay = replay;
    this.root.hidden = false;
    this.update();
  }

  controls(device: Device, invert: boolean) {
    if (this.device === device && this.invert === invert) return;
    this.device = device;
    this.invert = invert;
    if (this.step) this.show(this.step);
  }

  update() {
    const { drill, tried } = this.practice!;
    if (this.step !== drill) this.show(drill);
    else if (this.tried !== tried) this.check(tried);
  }

  countdown(held: boolean) {
    if (this.root.hidden) return;
    this.held = held;
    this.show('countdown');
  }

  hide() {
    this.root.hidden = true;
    this.practice = this.step = undefined;
  }

  private check(tried: number) {
    this.tried = tried;
    for (const el of this.cue.querySelectorAll<HTMLElement>('[data-move]')) {
      const done = !!(tried & Number(el.dataset.move));
      el.classList.toggle('done', done);
      if (done) el.setAttribute('aria-label', el.textContent + ' done');
    }
  }

  private show(step: Step) {
    this.step = step;
    const { device, cue } = this;
    const learning = step === 'steer' || step === 'pitch';
    this.root.dataset.step = step;
    this.skip.hidden = !learning;
    this.skip.innerHTML = 'Skip practice' + (SKIP[device] ? key(SKIP[device]) : '');
    this.back.hidden = !this.replay || step === 'countdown';
    this.swap.hidden = step === 'countdown' || (device !== 'keys' && device !== 'mouse');
    this.swap.textContent = device === 'keys' ? 'Use mouse' : 'Use keyboard';
    if (learning) {
      const steering = step === 'steer';
      const [left, right] = PAIR[device];
      const [, , forward, back] = HANDS[device];
      const up = this.invert ? inverted(forward) : forward;
      const down = this.invert ? inverted(back) : back;
      const controls = steering ? move(LEFT, left) + move(RIGHT, right) : move(TUCK, up, 'Tuck or dive') + move(LIFT, down, 'Brake or climb');
      cue.innerHTML = `<small>Practice &nbsp; ${steering ? 1 : 2} / 2</small>
        <b>${steering ? TURN[device] : 'Control your speed'}</b><div class="moves">${controls}</div>`;
      this.check(this.practice!.tried);
    } else if (step === 'ready') {
      cue.innerHTML = `<small>${this.goal}</small><b>${hold[device]} to start</b><span>Release on green for a boost</span>`;
    } else {
      cue.innerHTML = this.held ? '<b>Release on green</b>' : `<b>${hold[device]} for a boost</b>`;
    }
  }
}
