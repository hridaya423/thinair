import type { Settings } from './ui';

const KEY = 'whiteout.settings';

export const DEFAULTS: Settings = {
  quality: 'auto', master: 0.8, music: 0.8, effects: 0.9, mute: false, invert: false,
  roll: 1, shake: 1, blur: 1, sensitivity: 1, units: 'kmh', hud: true,
};

type Level = { key: 'master' | 'music' | 'effects' | 'roll' | 'shake' | 'blur' | 'sensitivity'; label: string; note: string; min: number; max: number };
type Choice = { key: 'quality' | 'units' | 'mute' | 'invert' | 'hud'; label: string; note: string; choices: [string | boolean, string][] };
export type Row = Level | Choice;
export type Section = 'sound' | 'picture' | 'steering';

const STEP = 0.05;
const level = (key: Level['key'], label: string, note: string, min = 0, max = 1): Row => ({ key, label, note, min, max });
const pick = (key: Choice['key'], label: string, note: string, choices: Choice['choices'] = [[false, 'Off'], [true, 'On']]): Row => ({ key, label, note, choices });

export const SECTIONS: Record<Section, Row[]> = {
  sound: [
    level('master', 'Volume', 'Everything that you hear'),
    level('music', 'Music', 'It follows your speed'),
    level('effects', 'Effects', 'Skis, wind, glider and valley'),
    pick('mute', 'Mute', 'No sound at all'),
  ],
  picture: [
    pick('quality', 'Quality', 'It changes with the next reload', [['auto', 'Auto'], ['low', 'Low'], ['medium', 'Medium'], ['high', 'High'], ['ultra', 'Ultra']]),
    level('blur', 'Motion blur', 'The smear of a real camera at speed'),
    level('shake', 'Camera shake', 'How rough snow moves your head'),
    level('roll', 'Camera roll', 'How far the horizon leans in a turn'),
    pick('hud', 'Race display', 'Time, gap and speed during a run'),
    pick('units', 'Speed', 'The unit on the race display', [['kmh', 'km/h'], ['mph', 'mph']]),
  ],
  steering: [
    level('sensitivity', 'Sensitivity', 'For mouse, gamepad and touch', 0.5, 2),
    pick('invert', 'Invert', 'Faster and slower change places'),
  ],
};
const ROWS = Object.values(SECTIONS).flat();
export const rowOf = (key: string) => ROWS.find((r) => r.key === key)!;

export function load(into: Settings) {
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) Object.assign(into, { shake: 0, blur: 0, roll: 0.25 });
  try {
    const stored = JSON.parse(localStorage.getItem(KEY) ?? '{}') as Record<string, unknown>;
    for (const row of ROWS) {
      const v = stored[row.key];
      if (typeof v !== typeof into[row.key]) continue;
      if ('choices' in row && !row.choices.some(([id]) => id === v)) continue;
      const value = 'min' in row ? Math.min(row.max, Math.max(row.min, v as number)) : v;
      Object.assign(into, { [row.key]: value });
    }
  } catch {}
}

export function save(settings: Settings) {
  try {
    localStorage.setItem(KEY, JSON.stringify(settings));
    return true;
  } catch {
    return false;
  }
}

const PERCENT = (v: number) => `${Math.round(v * 100)}%`;
const reach = (v: number, { min, max }: Level) => `--at:${(((v - min) / (max - min)) * 100).toFixed(1)}%`;

export function draw(row: Row, settings: Settings) {
  const v = settings[row.key];
  const words = `<span>${row.label}</span>`;
  if ('min' in row) {
    return `<label class="row" data-row="${row.key}" title="${row.note}">${words}<input type="range" name="${row.key}" min="${row.min}" max="${row.max}" step="${STEP}" value="${v}" style="${reach(v as number, row)}"><output>${PERCENT(v as number)}</output></label>`;
  }
  const choices = row.choices.map(([id, label]) => `<button type="button" tabindex="-1" role="radio" aria-checked="${id === v}" data-set="${id}">${label}</button>`).join('');
  return `<div class="row" role="radiogroup" tabindex="0" aria-label="${row.label}. ${row.note}" data-row="${row.key}" data-cycle="${row.key}">${words}<div class="picks">${choices}</div></div>`;
}

export function reflect(el: HTMLElement, settings: Settings) {
  const row = rowOf(el instanceof HTMLInputElement ? el.name : el.dataset.cycle!);
  const v = settings[row.key];
  if ('min' in row) {
    el.style.cssText = reach(v as number, row);
    el.nextElementSibling!.textContent = PERCENT(v as number);
  } else for (const b of el.querySelectorAll<HTMLElement>('[data-set]')) b.setAttribute('aria-checked', String(b.dataset.set === String(v)));
}
