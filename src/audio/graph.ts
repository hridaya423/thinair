export const node = (ctx: BaseAudioContext, value: number, to: AudioNode | AudioParam) => {
  const g = ctx.createGain();
  g.gain.value = value;
  g.connect(to as AudioNode);
  return g;
};

export const filter = (ctx: BaseAudioContext, type: BiquadFilterType, frequency: number, to: AudioNode, q = 0.7) => {
  const f = ctx.createBiquadFilter();
  f.type = type;
  f.frequency.value = frequency;
  f.Q.value = q;
  f.connect(to);
  return f;
};

export const ramp = (p: AudioParam, value: number, at: number, seconds: number) => {
  if (p.cancelAndHoldAtTime) p.cancelAndHoldAtTime(at);
  else p.cancelScheduledValues(at);
  p.setValueAtTime(p.value, at);
  p.linearRampToValueAtTime(value, at + seconds);
};

export function joinLoop(buffer: AudioBuffer) {
  const length = Math.min(Math.round(buffer.sampleRate * 0.004), buffer.length >> 2);
  for (let c = 0; c < buffer.numberOfChannels; c++) {
    const samples = buffer.getChannelData(c);
    const last = samples.length - 1;
    const offset = (samples[last] - samples[0]) * 0.5;
    for (let i = 0; i < length; i++) {
      const taper = offset * (1 - i / length) ** 2;
      samples[i] += taper;
      samples[last - i] -= taper;
    }
  }
  return buffer;
}

export class Loop {
  readonly gain: GainNode;
  readonly tone: BiquadFilterNode;
  readonly pan: StereoPannerNode;
  private readonly source: AudioBufferSourceNode;
  private readonly rate: AudioParam;
  private active = false;
  private pitch = 1;
  private asleep = true;
  private idleAt = 0;

  constructor(ctx: BaseAudioContext, buffer: AudioBuffer, private readonly to: AudioNode, from = Math.random()) {
    this.pan = ctx.createStereoPanner();
    this.gain = node(ctx, 0, this.pan);
    this.tone = filter(ctx, 'lowpass', 8000, this.gain, 0.35);
    this.source = ctx.createBufferSource();
    this.rate = this.source.playbackRate;
    this.source.buffer = buffer;
    this.source.loop = true;
    this.source.connect(this.tone);
    this.source.start(0, from * buffer.duration);
  }

  get duration() {
    return this.source.buffer!.duration;
  }

  reset(now: number) {
    ramp(this.gain.gain, 0, now, 0.01);
    this.active = false;
    this.idleAt = now + 0.02;
  }

  set(now: number, gain: number, frequency: number, rate: number) {
    if (!gain && !this.active) {
      if (!this.asleep && now >= this.idleAt) {
        this.asleep = true;
        this.pan.disconnect();
      }
      return;
    }
    if (this.asleep) {
      this.pan.connect(this.to);
      this.asleep = false;
    }
    this.active = gain > 0;
    if (!this.active) this.idleAt = now + 0.16;
    this.gain.gain.setTargetAtTime(gain, now, 0.012);
    this.tone.frequency.setTargetAtTime(frequency, now, 0.03);
    if (rate !== this.pitch) {
      this.rate.setTargetAtTime(rate, now, 0.1);
      this.pitch = rate;
    }
  }
}

export async function manifest<T>(url: string): Promise<T | null> {
  try {
    const response = await fetch(url);
    return response.ok ? ((await response.json()) as T) : null;
  } catch {
    return null;
  }
}

export async function decode(ctx: BaseAudioContext, url: string) {
  try {
    const response = await fetch(url);
    return response.ok ? await ctx.decodeAudioData(await response.arrayBuffer()) : null;
  } catch {
    return null;
  }
}

export class Speeds {
  readonly pan: StereoPannerNode;
  readonly duration: number;
  private readonly bands: Loop[];

  constructor(ctx: BaseAudioContext, buffers: AudioBuffer[], to: AudioNode, private readonly wind = false) {
    this.pan = ctx.createStereoPanner();
    this.pan.connect(to);
    this.duration = Math.min(...buffers.map(b => b.duration));
    this.bands = buffers.map(buffer => new Loop(ctx, buffer, this.pan));
  }

  reset(now: number) {
    for (const band of this.bands) band.reset(now);
  }

  set(now: number, gain: number, frequency: number, speed: number) {
    const kmh = speed * 3.6;
    const index = this.wind && kmh < 160 ? (kmh - 40) / 60 : kmh / 40 - (this.wind ? 2 : 1);
    const band = Math.min(3, Math.max(0, index));
    for (let i = 0; i < 4; i++) {
      const mix = Math.max(0, 1 - Math.abs(band - i));
      this.bands[i].set(now, gain * Math.sqrt(mix), frequency, 1);
    }
  }
}
