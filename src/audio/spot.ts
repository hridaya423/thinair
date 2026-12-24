import type { Ear, Moving } from './ear';
import { filter, node } from './graph';

const LEVEL = 1.2;

export class Spot {
  readonly input: GainNode;
  private readonly tone: BiquadFilterNode;
  private readonly panner: PannerNode;
  readonly at = { x: 0, y: 0, z: 0, vx: 0, vy: 0, vz: 0 };
  private awake = false;

  constructor(private readonly ctx: BaseAudioContext, private readonly to: AudioNode) {
    this.panner = ctx.createPanner();
    this.panner.channelCount = 1;
    this.panner.channelCountMode = 'explicit';
    this.panner.panningModel = 'HRTF';
    this.panner.rolloffFactor = 0;
    this.tone = filter(ctx, 'lowpass', 20000, this.panner, 0.5);
    this.input = node(ctx, LEVEL, this.tone);
  }

  place(ear: Ear, { x, y, z, vx = 0, vy = 0, vz = 0 }: Moving) {
    if (!Number.isFinite(x + y + z)) return;
    Object.assign(this.at, { x, y, z, vx, vy, vz });
    this.tone.frequency.setValueAtTime(ear.brightness(this.at), this.ctx.currentTime);
    this.follow(ear, 0);
    this.wake(true);
  }

  wake(on: boolean) {
    if (on === this.awake) return;
    this.awake = on;
    if (on) this.panner.connect(this.to);
    else this.panner.disconnect();
  }

  follow(ear: Ear, step: number) {
    const { at, panner } = this;
    at.x += at.vx * step;
    at.y += at.vy * step;
    at.z += at.vz * step;
    const dx = at.x - ear.x, dz = at.z - ear.z;
    const cos = Math.cos(ear.yaw), sin = Math.sin(ear.yaw);
    panner.positionX.value = dx * cos + dz * sin;
    panner.positionY.value = at.y - ear.y;
    panner.positionZ.value = dz * cos - dx * sin;
  }

  shade(ear: Ear) {
    this.tone.frequency.setTargetAtTime(ear.brightness(this.at), this.ctx.currentTime, 0.05);
  }
}
