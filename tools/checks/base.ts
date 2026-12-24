import { readFileSync } from 'node:fs';
import { type RivalFile } from '../../src/game/race';
import { unpack } from '../../src/game/save';
import { Tape } from '../../src/game/tape';
import { headless } from '../headless';

export const { ground, course } = headless();
export const { field, obstacles } = ground;
export const still = { steer: 0, pitch: 0, hold: false, pressed: false, released: false };
export const checks: [string, () => void][] = [];
export const check = (name: string, run: () => void) => checks.push([name, run]);
export const rivals: RivalFile = JSON.parse(readFileSync('public/data/rivals.json', 'utf8'));
export const tapes = rivals.map((w) => ({ ...w, tape: Tape.decode(unpack(w.tape)) }));

export const noop = () => {};

export function replace(target: object, key: string, value: unknown) {
  const before = Object.getOwnPropertyDescriptor(target, key);
  Object.defineProperty(target, key, { value, configurable: true });
  return () => before ? Object.defineProperty(target, key, before) : Reflect.deleteProperty(target, key);
}
