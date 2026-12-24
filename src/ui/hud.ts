import type { Versus } from '../game/riders';

export interface Frame {
  time: number; against: Versus | null; gap: number; speed: number; light: number; burning: boolean; draft: boolean; hint: boolean;
}

const integers = Array.from({ length: 1000 }, (_, i) => String(i));
const seconds = integers.slice(0, 60).map((n) => n.padStart(2, '0'));
const decimals = integers.slice(0, 100).map((n) => '.' + n.padStart(2, '0'));
const tenths = integers.slice(0, 10).map((n) => '.' + n);
const fill = Array.from({ length: 101 }, (_, i) => `inset(0 ${50 - i / 2}%)`);
const canopy = 'M3 33Q17 3 98 3T193 33L185 31Q163 16 98 16T11 31Z';

export const instruments = `<div class="hud" aria-hidden="true">
  <p class="gap"><span>–</span><b><i>+</i><em>0</em><u>.00</u></b></p>
  <p class="part cue"><b></b><span></span></p>
  <p class="time"><b>0</b>:<span>00</span><i>.0</i></p>
  <div class="pace"><b>0</b><i>km/h</i>
    <svg viewBox="0 0 196 37"><path d="${canopy}" class="empty"/><path d="${canopy}" class="charge"/></svg>
    <kbd class="boost" data-key="KeyE" hidden></kbd>
  </div>
  <p class="miss cue"></p><p class="miss cue"></p><p class="miss cue"></p>
</div>`;

function write(node: Text, value: string) {
  if (node.data !== value) node.data = value;
}

export class Hud {
  private readonly minute: Text;
  private readonly second: Text;
  private readonly tenth: Text;
  private readonly speed: Text;
  private readonly chase: HTMLElement;
  private readonly name: Text;
  private readonly sign: Text;
  private readonly gap: Text;
  private readonly fraction: Text;
  private readonly wing: SVGElement;
  private level = -1;
  private burning = false;
  private draft = false;
  private leads = false;

  constructor(root: HTMLElement) {
    const node = (s: string) => root.querySelector(s)!.firstChild as Text;
    this.minute = node('.time b');
    this.second = node('.time span');
    this.tenth = node('.time i');
    this.speed = node('.pace b');
    this.chase = root.querySelector('.gap')!;
    this.name = node('.gap span');
    this.sign = node('.gap i');
    this.gap = node('.gap em');
    this.fraction = node('.gap u');
    this.wing = root.querySelector('.charge')!;
  }

  frame(f: Frame, factor: number) {
    if (this.chase.hidden !== (f.against === null)) this.chase.hidden = f.against === null;
    if (f.against !== null) {
      const gap = Math.round(Math.abs(f.gap) * 100);
      write(this.name, f.against[f.gap < 0 ? 1 : 0]);
      write(this.sign, f.gap < 0 ? '−' : '+');
      write(this.gap, integers[Math.min(999, Math.floor(gap / 100))]);
      write(this.fraction, decimals[gap % 100]);
      if (this.leads !== f.gap < 0) this.chase.classList.toggle('leads', this.leads = !this.leads);
    }
    const ticks = Math.floor(f.time * 10);
    write(this.minute, integers[Math.floor(ticks / 600)]);
    write(this.second, seconds[Math.floor(ticks / 10) % 60]);
    write(this.tenth, tenths[ticks % 10]);
    write(this.speed, integers[Math.round(f.speed * factor)]);
    const level = Math.min(100, Math.max(0, Math.round(f.light * 100)));
    if (this.level !== level) this.wing.style.clipPath = fill[this.level = level];
    if (f.draft !== this.draft) this.wing.classList.toggle('draft', this.draft = f.draft);
    if (f.burning !== this.burning) this.wing.classList.toggle('burning', this.burning = f.burning);
  }
}
