export const OWN = 0;
export const SHARED = -1;
export const LAST = -2;
const RIVAL = 1;
export const ghostly = (bib: number) => bib === OWN || bib === LAST;

export const LEVELS = [
  { name: 'Easy', kit: 'Blue kit' },
  { name: 'Medium', kit: 'Red kit' },
  { name: 'Difficult', kit: 'Black kit' },
] as const;

const NAMES: Record<number, string> = { [RIVAL]: 'Your rival', [OWN]: 'Your best', [SHARED]: 'Your friend', [LAST]: 'Your last run' };
const who = (bib: number) => Math.min(bib, RIVAL);
export const called = (bib: number) => NAMES[who(bib)];
export const label = (bib: number) => LEVELS[bib - 1]?.name ?? called(bib);

export type Versus = readonly [behind: string, ahead: string];
const inside = (name: string) => name.replace(/^Your/, 'your');
const VERSUS = Object.fromEntries(Object.entries(NAMES).map(([bib, name]): [string, Versus] => [bib, [`Behind ${inside(name)}`, `Ahead of ${inside(name)}`]]));
export const versus = (bib: number) => VERSUS[who(bib)];
