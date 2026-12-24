import type { Ear, Moving } from './ear';
import { node, ramp } from './graph';
import { Spot } from './spot';

const CAP = 48;
const PLACED = 12;

export interface Voice {
  source: AudioBufferSourceNode;
  gain: GainNode;
  spot: Spot | null;
}

export class Voices {
  private readonly live: Voice[] = [];

  constructor(private readonly ctx: BaseAudioContext, private readonly ear: Ear) {}

  play(buffer: AudioBuffer | null | undefined, to: AudioNode, gain: number, pan: number | Moving = 0, rate = 1, at = this.ctx.currentTime, length = 0, glide = 1) {
    if (!buffer) return null;
    if (this.live.length >= CAP) this.stop(this.live[0], 0.02);
    const out = typeof pan === 'number' ? this.flat(pan, to) : this.placed(pan, to);
    const spot = out instanceof Spot ? out : null;
    const voice: Voice = { spot, source: this.ctx.createBufferSource(), gain: node(this.ctx, gain, out instanceof Spot ? out.input : out) };
    voice.source.buffer = buffer;
    const pitch = voice.source.playbackRate;
    pitch.setValueAtTime(rate * (spot ? this.ear.doppler(spot.at) : 1), at);
    if (glide !== 1) pitch.exponentialRampToValueAtTime(rate * glide, at + 0.16);
    else if (spot) for (let t = 0.15; t < Math.min(1.5, length || buffer.duration); t += 0.15) pitch.linearRampToValueAtTime(rate * this.ear.doppler(spot.at, t), at + t);
    voice.source.connect(voice.gain);
    voice.source.addEventListener('ended', () => {
      this.drop(voice);
      if (spot) spot.wake(false);
      else (out as AudioNode).disconnect();
    });
    voice.source.start(at);
    if (length) {
      voice.gain.gain.setValueAtTime(gain, at + length * 0.4);
      voice.gain.gain.linearRampToValueAtTime(0, at + length);
      voice.source.stop(at + length);
    }
    this.live.push(voice);
    return voice;
  }

  follow(step: number, look: boolean) {
    for (const { spot } of this.live) {
      if (!spot) continue;
      spot.follow(this.ear, step);
      if (look) spot.shade(this.ear);
    }
  }

  private flat(pan: number, to: AudioNode) {
    const panner = this.ctx.createStereoPanner();
    panner.pan.value = pan;
    panner.connect(to);
    return panner;
  }

  private placed(at: Moving, to: AudioNode) {
    let count = 0;
    for (const voice of this.live) if (voice.spot) count++;
    if (count >= PLACED) this.stop(this.live.find(voice => voice.spot)!, 0.02);
    const spot = new Spot(this.ctx, to);
    spot.place(this.ear, at);
    return spot;
  }

  stop(voice: Voice, seconds: number) {
    const now = this.ctx.currentTime;
    ramp(voice.gain.gain, 0, now, seconds);
    voice.source.stop(now + seconds);
    this.drop(voice);
  }

  clear(seconds: number) {
    while (this.live.length) this.stop(this.live[0], seconds);
  }

  private drop(voice: Voice) {
    const i = this.live.indexOf(voice);
    if (i >= 0) this.live.splice(i, 1);
  }
}
