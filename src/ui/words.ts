import type { Device } from '../game/input';
import type { Signs } from '../game/tags';
import type { Tip } from '../game/tip';

export type Prompt = 'steer' | 'dive' | 'ease' | 'lift' | 'pop' | 'close' | 'release' | 'retake' | 'result' | 'roll' | 'loop';

export const SOURCES = 'The terrain, the buildings and the peaks come from open survey data, and they were changed for the game.';

const same: Pick<Record<Prompt, [string[], string]>, 'close' | 'ease'> = {
  close: [[], 'Fly low to build boost'],
  ease: [[], 'Ease off to turn tighter'],
};

export const PROMPTS: Record<Device, Record<Prompt, [string[], string]>> = {
  keys: {
    ...same,
    result: [['Enter'], 'Result'],
    roll: [['D', 'Space'], 'Press both for a roll'],
    loop: [['S', 'Space'], 'Press both for a loop'],
    steer: [['A', 'D'], 'Steer'],
    dive: [['W'], 'Dive for speed'],
    ease: [['W'], 'Release to turn tighter'],
    pop: [['Space'], 'Hold, then release at the blue line'],
    lift: [['S'], 'Pull up'],
    release: [['E'], 'Boost'],
    retake: [['T'], 'Retry this part'],
  },
  mouse: {
    ...same,
    result: [['Left button'], 'Result'],
    roll: [['Mouse right', 'Left button'], 'Together for a roll'],
    loop: [['Mouse down', 'Left button'], 'Together for a loop'],
    steer: [['Mouse left, right'], 'Steer'],
    dive: [['Mouse up'], 'Dive for speed'],
    pop: [['Left button'], 'Hold, then release at the blue line'],
    lift: [['Mouse down'], 'Pull up'],
    release: [['Right button'], 'Boost'],
    retake: [['T'], 'Retry this part'],
  },
  pad: {
    ...same,
    result: [['A'], 'Result'],
    roll: [['Stick right', 'A'], 'Together for a roll'],
    loop: [['Stick back', 'A'], 'Together for a loop'],
    steer: [['Left stick'], 'Steer'],
    dive: [['Stick forward'], 'Dive for speed'],
    pop: [['A'], 'Hold, then release at the blue line'],
    lift: [['Stick back'], 'Pull up'],
    release: [['X'], 'Boost'],
    retake: [['LB'], 'Retry this part'],
  },
  touch: {
    ...same,
    result: [['Tap'], 'Result'],
    roll: [['Drag right', 'Tap right'], 'Together for a roll'],
    loop: [['Drag down', 'Tap right'], 'Together for a loop'],
    steer: [['Left thumb'], 'Drag to steer'],
    dive: [['Drag up'], 'Dive for speed'],
    pop: [['Right thumb'], 'Hold, then release at the blue line'],
    lift: [['Drag down'], 'Pull up'],
    release: [['Boost'], ''],
    retake: [['Retry this part'], ''],
  },
};

export const HANDS: Record<Device, [left: string, right: string, dive: string, brake: string]> = {
  keys: ['A', 'D', 'W', 'S'],
  mouse: ['‹', '›', 'Mouse up', 'Mouse down'],
  pad: ['‹', '›', 'Stick forward', 'Stick back'],
  touch: ['‹', '›', 'Drag up', 'Drag down'],
};

const RUN: [string, string][] = [['R', 'Restart run'], ['T', 'Retry part'], ['P', 'Photo'], ['M', 'Mute'], ['Esc', 'Pause']];
const STRAP: Record<Device, [key: string, does: string][]> = { keys: RUN, mouse: RUN, pad: [['Y', 'Restart run'], ['LB', 'Retry part'], ['Start', 'Pause']], touch: [] };

export const signs = (device: Device, facing: (key: string) => string): Signs => {
  const [left, right, dive, brake] = HANDS[device];
  const { pop, release } = PROMPTS[device];
  const trick = (what: string) => `+ ${pop[0][0]} in the air: ${what}`;
  return {
    tags: {
      left: [left, 'Left', trick('roll')],
      right: [right, 'Right', trick('roll')],
      climb: [facing(brake), 'Brake or climb', trick('loop')],
      ahead: [facing(dive), 'Tuck or dive'],
      wing: [release[0][0], 'Boost'],
      skis: [pop[0][0], 'Hold, then let go to jump'],
    },
    strap: STRAP[device],
  };
};

export const STICK: ReadonlySet<Prompt> = new Set(['dive', 'ease', 'lift', 'loop']);
const TURNED: Record<string, string> = { W: 'S', S: 'W', up: 'down', down: 'up', forward: 'back', back: 'forward' };
export const inverted = (key: string) => key.replace(/\b(W|S|up|down|forward|back)\b/g, (word) => TURNED[word]);

export const LEAVE_PHOTO: Record<Device, string> = { keys: 'P goes back to the run', mouse: 'P goes back to the run', pad: 'Start goes back to the run', touch: '' };

const THINGS: Record<string, string> = {
  tree: 'a tree', pole: 'a pole', pylon: 'a pylon', rail: 'a rail', wall: 'something hard', 'snow wall': 'a snow wall', chalet: 'a chalet', building: 'a building', net: 'the net', rock: 'a rock', stone: 'a stone', ice: 'the ice', cabin: 'a beam', cable: 'a cable', edge: 'something hard',
};
const WAYS = { left: 'Keep left', right: 'Keep right', over: 'Go over it', under: 'Stay lower', fly: 'Fly here', ski: 'Stay on the snow', glide: 'Dive later' };
const HARD = 'Climb before you land';

export function mishap({ cause, at }: Pick<Tip, 'cause' | 'at'>) {
  if (cause !== 'hit') return 'You lost time';
  if (at === 'snow') return 'You landed too hard';
  return at === 'off' ? 'You left the course' : `You hit ${THINGS[at!] ?? at}`;
}

export function advice({ cause, at, way }: Tip) {
  if (cause === 'hit' && at === 'snow') return HARD;
  return way && WAYS[way];
}

export const warning = (tip: Tip) => `${mishap(tip)} here last run`;

export function told(tip: Tip, rival: string, speed: (metres: number) => string) {
  const there = tip.at ? ` at ${tip.at}` : '';
  const why = {
    hit: `${mishap(tip)} at ${speed(tip.speed)}`,
    pace: `${rival} was ${speed(tip.faster)} faster${there}`,
    line: `${rival} took a better line${there}`,
  }[tip.cause];
  return [why, advice(tip)].filter(Boolean).map((part) => `${part}.`).join(' ');
}

export function clock(seconds: number, digits = 2) {
  const unit = 10 ** digits;
  const n = Math.round(seconds * unit);
  return `${Math.floor(n / unit / 60)}:${String(Math.floor(n / unit) % 60).padStart(2, '0')}.${String(n % unit).padStart(digits, '0')}`;
}

export function gap(seconds: number) {
  return `${Math.round(seconds * 100) > 0 ? '+' : '−'}${Math.abs(seconds).toFixed(2)}`;
}

