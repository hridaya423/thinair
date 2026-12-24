import { clamp, smoothstep } from '../core/math';
import { decode, filter, joinLoop, manifest, node, ramp } from './graph';
import type { Voices } from './voices';

interface Manifest {
  stems: Record<string, { file: string }>;
}

const BAR = 240 / 170;
const FADE = 0.018;
const score = {
  hut:      { first: 1, bars: 2, station: 0, next: 'hut' },
  rise:     { first: 3, bars: 8, station: 1868, next: 'launch' },
  launch:   { first: 11, bars: 8, station: 2250, next: 'launch' },
  open:     { first: 11, bars: 8, station: 2310, next: 'open' },
  street:   { first: 19, bars: 8, station: 2700, next: 'street' },
  birds:    { first: 30, bars: 4, station: 3396, next: 'birds' },
  dive:     { first: 34, bars: 8, station: 3560, next: 'dive' },
  release:  { first: 42, bars: 3, station: 3900, next: 'forest' },
  forest:   { first: 45, bars: 4, station: 4040, next: 'forest' },
  lake:     { first: 49, bars: 2, station: 4270, next: 'lake' },
  tail:     { first: 51, bars: 1, station: 4520, next: 'tail' },
} as const;

type Part = keyof typeof score;
type Clip = { source: AudioBufferSourceNode; gain: AudioParam; start: number; fade: number };

function station(s: number): Part {
  if (s >= score.lake.station) return 'lake';
  if (s >= score.forest.station) return 'forest';
  if (s >= score.release.station) return 'release';
  if (s >= score.dive.station) return 'dive';
  if (s >= score.birds.station) return 'birds';
  if (s >= score.street.station) return 'street';
  if (s >= score.open.station) return 'open';
  if (s >= score.launch.station) return 'launch';
  return 'rise';
}

export class Music {
  private readonly shots = new Map<string, AudioBuffer>();
  private readonly title: GainNode;
  private readonly sky: GainNode;
  private readonly accents: GainNode;
  private readonly presence: BiquadFilterNode;
  private readonly tone: BiquadFilterNode;
  private readonly race: GainNode;
  private readonly clips = new Set<Clip>();
  private current: Clip | null = null;
  private part: Part = 'hut';
  private at = 0;
  private opened = false;
  private alternate = false;
  private quiet = true;
  private thin = false;
  private recovery = 0;
  private clearAt = 0;
  private drop = 0;
  private streets = 0;
  private backing = false;

  constructor(private readonly ctx: BaseAudioContext, private readonly voices: Voices, out: AudioNode) {
    this.presence = filter(ctx, 'peaking', 3150, out, 0.84);
    this.tone = filter(ctx, 'lowpass', 18000, this.presence);
    this.accents = node(ctx, 1, this.tone);
    this.race = node(ctx, 0, this.accents);
    this.title = node(ctx, 0, out);
    this.sky = ctx.createGain();
    const split = ctx.createChannelSplitter(2);
    const wide = ctx.createChannelMerger(2);
    this.sky.connect(split);
    for (let i = 0; i < 2; i++) {
      const direct = ctx.createGain();
      const cross = ctx.createGain();
      direct.gain.value = 1.17;
      cross.gain.value = -0.27;
      split.connect(direct, i);
      split.connect(cross, i);
      direct.connect(wide, 0, i);
      cross.connect(wide, 0, 1 - i);
    }
    wide.connect(out);
  }

  async load(base: string) {
    const path = `${base}audio/music/`;
    const data = await manifest<Manifest>(path + 'music.json');
    if (!data) return;
    await Promise.all(Object.entries(data.stems).map(async ([name, stem]) => {
      const buffer = await decode(this.ctx, path + stem.file);
      if (buffer) this.shots.set(name, buffer);
    }));
    const origin = this.ctx.currentTime;
    for (const name of ['s1_bed', 's1_felt']) {
      const buffer = this.shots.get(name);
      if (buffer) {
        const source = this.ctx.createBufferSource();
        source.buffer = joinLoop(buffer);
        source.loop = true;
        source.connect(this.title);
        source.start(origin);
      }
    }
  }

  doors() {
    this.opened = true;
  }

  private stop(clip: Clip, at: number, fade: number) {
    const gain = clip.gain;
    if (at <= clip.start) {
      clip.source.stop(at);
      return;
    }
    if (at - clip.start >= clip.fade && at > this.ctx.currentTime) {
      gain.cancelScheduledValues(at);
      gain.setValueAtTime(1, at);
      gain.linearRampToValueAtTime(0, at + fade);
    } else ramp(gain, 0, at, fade);
    clip.source.stop(at + fade);
  }

  private play(part: Part, at: number, fade = FADE) {
    const buffer = this.shots.get('firn-line');
    if (!buffer) return;
    if (this.current) {
      if (at <= this.at) {
        for (const clip of this.clips) this.stop(clip, at, fade);
      } else this.stop(this.current, at, fade);
    }
    const source = this.ctx.createBufferSource();
    source.buffer = buffer;
    const level = node(this.ctx, 0, this.race);
    source.connect(level);
    const clip = { source, gain: level.gain, start: at, fade };
    this.clips.add(clip);
    source.onended = () => {
      this.clips.delete(clip);
      level.disconnect();
    };
    clip.gain.setValueAtTime(0, at);
    clip.gain.linearRampToValueAtTime(part === 'tail' ? 0.24 : 1, at + fade);
    source.start(at, (score[part].first - 1) * BAR);
    if (part === 'birds') {
      const end = at + score.birds.bars * BAR;
      clip.gain.setValueAtTime(1, end - 0.52);
      clip.gain.linearRampToValueAtTime(0, end);
      source.stop(end);
    }
    this.alternate = !!this.current && score[part].first === score[this.part].first && !this.alternate;
    if (part === 'dive' && this.part !== 'dive') this.drop = at;
    if (part === 'street') this.streets++;
    this.current = clip;
    this.part = part;
    this.at = at;
  }

  private nextBar(now: number) {
    return this.at + Math.max(1, Math.ceil((now - this.at) / BAR)) * BAR;
  }

  private conduct(now: number, wanted: Part) {
    if (!this.current) {
      this.play(wanted === 'rise' ? 'hut' : wanted, now);
      return;
    }
    if (wanted === 'open' && this.part === 'launch') this.part = 'open';
    const change = score[wanted].station > score[this.part].station;
    const end = this.at + score[this.part].bars * BAR;
    if (change) {
      const line = now <= this.at ? this.at : Math.min(end, this.nextBar(now));
      if (wanted === 'birds') this.play(wanted, now, 0.095);
      else if (wanted === 'dive') this.play(wanted, now);
      else this.play(wanted, Math.max(now, line));
    } else if (this.part !== 'birds' && end - now <= 0.1) {
      this.play(score[this.part].next, Math.max(now, end));
    }
  }

  space(amount: number, seconds: number) {
    const now = this.ctx.currentTime;
    const p = this.accents.gain;
    ramp(p, amount, now, 0.012);
    p.setTargetAtTime(1, now + seconds, 0.11);
  }

  close() {
    const now = this.ctx.currentTime;
    this.clearAt = now + 2;
    if (this.recovery !== Infinity) ramp(this.race.gain, 0, now, 0.025);
    this.recovery = Infinity;
  }

  update(phase: 'title' | 'gate' | 'ride' | 'over', s: number, speed: number, height: number, slow: number, air: boolean, passing: boolean, falling: boolean) {
    const now = this.ctx.currentTime;
    this.title.gain.setTargetAtTime(phase === 'title' ? 1 : 0, now, 0.09);
    if (phase === 'title' || phase === 'over') return;
    const gate = phase === 'gate';
    this.conduct(now, gate ? this.opened ? 'rise' : 'hut' : station(s));
    if (this.recovery === Infinity) {
      if (falling) this.clearAt = now + 2;
      if (now >= this.clearAt) this.recovery = this.nextBar(now);
    }
    const contact = !gate && !air;
    this.presence.gain.setTargetAtTime(gate ? 0 : contact ? -4.5 : -1.5, now, contact ? 0.012 : 0.115);
    const motion = smoothstep(8, 46, speed);
    if (now >= this.at) {
      this.quiet = this.part === 'hut';
      this.backing = this.part === 'street' && this.streets % 3 === 0;
      this.thin = this.alternate && this.part !== 'birds';
    }
    const open = this.quiet ? 0.33 : air ? 0.84 + 0.16 * smoothstep(1200, 2000, height) : 0.29 + 0.54 * motion;
    const hz = clamp((this.backing ? 1580 : this.thin ? 950 : 1150 + 15700 * open) * slow ** 3, 690, 18000);
    const gain = this.quiet ? 0.48 : gate ? 0.61 : this.part === 'birds' ? 1.46
      : air ? (1.02 + 0.19 * motion) * 0.708 : 0.52 + 0.14 * motion;
    const recovery = now < this.recovery ? 0 : this.recovery ? smoothstep(this.recovery, this.recovery + 1.5 * BAR, now) : 1;
    const depth = this.part === 'dive' || this.part === 'release' ? 0.83 : 1;
    const dive = now - this.drop;
    const debris = this.drop && dive > 0 ? smoothstep(0.18, 0.52, dive) * smoothstep(4.5 * BAR, 4 * BAR, dive) : 0;
    const level = gain * depth * (1 - 0.58 * debris) * (passing ? 0.79 : 1) * (this.backing ? 0.48 : this.thin ? 0.92 : 1);
    if (recovery > 0) this.race.gain.setTargetAtTime(level * recovery, now, passing ? 0.022 : 0.09);
    this.tone.frequency.setTargetAtTime(hz, now, 0.12);
  }

  finish() {
    const now = this.ctx.currentTime;
    if (this.current) this.play('tail', now);
    ramp(this.race.gain, 0, now, 0.44);
  }

  finale() {
    const at = this.ctx.currentTime + 0.8;
    this.voices.play(this.shots.get('s5_cello'), this.sky, 1.23, -0.18, 1, at, 12);
    this.voices.play(this.shots.get('s2_bed'), this.sky, 0.94, 0.1, 1, at, 24);
  }

  reset() {
    const now = this.ctx.currentTime;
    for (const clip of this.clips) this.stop(clip, now, 0.012);
    this.clips.clear();
    this.current = null;
    this.quiet = true;
    this.thin = this.opened = this.alternate = false;
    this.backing = false;
    ramp(this.accents.gain, 1, now, 0.012);
    this.streets = 0;
    this.drop = this.clearAt = this.recovery = 0;
    ramp(this.race.gain, 0, now, 0.012);
  }
}
