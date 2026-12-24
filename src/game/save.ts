import { Tape } from './tape';
import { LEVELS } from './riders';

const KEY = 'thin-air.save.2';

interface Stored {
  time: number;
  tape: string;
  unrecorded?: boolean;
  lit: string;
  runs: number;
  practiced?: boolean;
  kit: number;
}

export const pack = (bytes: Uint8Array) => {
  let s = '';
  for (let i = 0; i < bytes.length; i += 4096) s += String.fromCharCode(...bytes.subarray(i, i + 4096));
  return btoa(s).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
};

export const unpack = (text: string) => Uint8Array.from(atob(text.replace(/-/g, '+').replace(/_/g, '/')), (c) => c.charCodeAt(0));

export class Save {
  time = 0;
  tape: Tape | null = null;
  lit = new Uint8Array();
  runs = 0;
  practiced = false;
  kit = 0;

  constructor() {
    try {
      const raw = JSON.parse(localStorage.getItem(KEY) ?? 'null') as Stored | null;
      if (!raw) return;
      if (Number.isSafeInteger(raw.runs) && raw.runs >= 0) this.runs = raw.runs;
      this.practiced = raw.practiced === true;
      if (LEVELS[raw.kit - 1]) this.kit = raw.kit;
      if (typeof raw.lit === 'string') {
        try { this.lit = unpack(raw.lit); } catch {}
      }
      if (!Number.isFinite(raw.time) || raw.time <= 0 || raw.time > Number.MAX_SAFE_INTEGER / 1000) return;
      if (raw.tape) this.tape = Tape.decode(unpack(raw.tape));
      if (this.tape || raw.unrecorded === true) this.time = raw.time;
    } catch {}
  }

  store() {
    const out: Stored = {
      time: this.time, tape: this.tape ? pack(this.tape.encode()) : '', lit: pack(this.lit),
      unrecorded: this.time > 0 && !this.tape,
      runs: this.runs, kit: this.kit, practiced: this.practiced,
    };
    try {
      localStorage.setItem(KEY, JSON.stringify(out));
      return true;
    } catch {
      return false;
    }
  }
}

export function sharedTape(hash: string) {
  const code = new URLSearchParams(hash.slice(1)).get('r');
  if (!code) return null;
  try {
    return Tape.decode(unpack(code));
  } catch {
    return null;
  }
}
