import { clamp } from '../core/math';
import { FINISH, SPLITS, START } from '../game/course';
import type { Frame } from './hud';

export interface Halt {
  line: readonly { s: number; y: number }[];
  at: number;
  rival: { name: string; at: number } | null;
  parts: number[];
  hud: Frame;
}

const SAMPLES = 90;
const TALL = 100;

const short = (name: string) => name.replace(/^The (.)/, (_, c: string) => c.toUpperCase());
const share = (s: number) => clamp((s - START) / (FINISH - START), 0, 1);

export function route({ line, at, rival, parts }: Halt) {
  const run = line.filter(({ s }) => s >= START && s <= FINISH);
  const step = Math.max(1, Math.floor(run.length / SAMPLES));
  const shape = run.filter((_, i) => i % step === 0 || i === run.length - 1);
  const [top, floor] = [Math.max(...shape.map((p) => p.y)), Math.min(...shape.map((p) => p.y))];
  const down = (y: number) => ((top - y) / (top - floor)) * TALL;
  const height = (s: number) => {
    const i = clamp(shape.findIndex((p) => p.s >= s), 1, shape.length - 1);
    const [a, b] = [shape[i - 1], shape[i]];
    return down(a.y + (b.y - a.y) * clamp((s - a.s) / (b.s - a.s), 0, 1));
  };
  const drawn = (points: typeof shape) => `M${points.map(({ s, y }) => `${(share(s) * 1000).toFixed(1)} ${down(y).toFixed(1)}`).join('L')}`;
  const here = { s: at, y: top - (height(at) / TALL) * (top - floor) };
  const place = (s: number) => `--x:${(share(s) * 100).toFixed(2)}%;--y:${height(s).toFixed(1)}%`;
  const now = SPLITS.findIndex(({ s }) => at < s);
  const names = SPLITS.map(({ name, s }, i) => {
    const from = i ? SPLITS[i - 1].s : START;
    const by = parts[i];
    const gained = by === undefined ? '' : `<b class="${by < 0 ? 'won' : ''}">${by < 0 ? '−' : '+'}${Math.abs(by).toFixed(2)}</b>`;
    return `<li class="${i === now ? 'here' : i < now || now < 0 ? 'done' : ''}" style="--from:${(share(from) * 100).toFixed(2)}%;--to:${(share(s) * 100).toFixed(2)}%">${short(name)}${gained}</li>`;
  });
  return `<figure class="route" data-seat="course" aria-label="Your place on the course"><div><svg viewBox="0 0 1000 ${TALL}" preserveAspectRatio="none" aria-hidden="true">
    <path class="ahead" d="${drawn([here, ...shape.filter((p) => p.s > at)])}"/><path class="behind" d="${drawn([...shape.filter((p) => p.s < at), here])}"/>
  </svg>${rival ? `<i class="dot rival" style="${place(rival.at)}"><span>${rival.name}</span></i>` : ''}<i class="dot me" style="${place(at)}"></i></div><ol>${names.join('')}</ol></figure>`;
}
