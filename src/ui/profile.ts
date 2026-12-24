import { FINISH, SPLITS, START } from '../game/course';
import type { Slump, Trace } from '../game/race';

const WIDE = 1000;
const HALF = 130;
const LEAST = 1;

export function chart({ gaps, parts: gained }: { gaps: Trace; parts: number[] }, name: string, loss: { name: string; slump: Slump | null } | null) {
  if (gaps.length < 2) return '';
  const won = gained.filter((by) => by < 0).length;
  const most = Math.max(LEAST, ...gaps.map(([, gap]) => Math.abs(gap)));
  const x = (s: number) => Math.round(((s - START) / (FINISH - START)) * WIDE);
  const y = (gap: number) => Math.round((gap / most) * HALF);
  const path = gaps.filter((_, i) => i % 4 === 0 || i === gaps.length - 1).map(([s, gap]) => `${x(Math.min(s, FINISH))} ${y(gap)}`).join('L');
  const parts = SPLITS.map(({ name: part, s }, i) => {
    const from = x(i ? SPLITS[i - 1].s : START);
    return `<span style="--from:${from / 10}%;--to:${x(s) / 10}%" class="${gained[i] < 0 ? 'won' : part === loss?.name ? 'worst' : ''}">${part.replace('The ', '')}</span>`;
  });
  return `<figure class="chart"><svg viewBox="0 ${-HALF - 12} ${WIDE} ${HALF * 2 + 24}" fill="none" stroke-linejoin="round" aria-hidden="true">
    ${SPLITS.slice(0, -1).map(({ s }) => `<path class="split" d="M${x(s)} ${-HALF}V${HALF}"/>`).join('')}
    <path class="level" d="M0 0H${WIDE}"/>
    <path class="run" d="M${path}"/>
    ${loss?.slump ? `<circle class="slump" cx="${x(loss.slump.s)}" cy="${y(loss.slump.gap)}" r="15"/>` : ''}
    <circle cx="${WIDE}" cy="${y(gaps.at(-1)![1])}" r="11"/>
  </svg><figcaption>${parts.join('')}</figcaption><small>Above the line you are ahead of ${name}.${won ? ` You won ${won} of ${gained.length} parts.` : ''}</small></figure>`;
}
