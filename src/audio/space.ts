import { decode, manifest, node, ramp } from './graph';

interface Place { name: string; from: number; gain: number; seconds: number }
interface Room extends Place { send: GainNode; hall: ConvolverNode; level: GainNode; until: number }

const REVERB = 1.7;
const FADE = 0.3;

export class Space {
  private rooms: Room[] = [];
  private here: Room | null = null;
  private readonly fading: Room[] = [];

  constructor(private readonly ctx: BaseAudioContext, private readonly from: AudioNode, private readonly to: AudioNode) {}

  async load(base: string) {
    const places = await manifest<Place[]>(`${base}audio/space/space.json`);
    const rooms = await Promise.all((places ?? []).map(async place => {
      const buffer = await decode(this.ctx, `${base}audio/space/${place.name}.ogg`);
      if (!buffer) return null;
      const hall = this.ctx.createConvolver();
      hall.normalize = false;
      hall.buffer = buffer;
      const level = this.ctx.createGain();
      level.gain.value = 0;
      hall.connect(level);
      return { ...place, hall, level, send: node(this.ctx, 0, hall), until: 0 };
    }));
    this.rooms = rooms.filter(room => room !== null);
  }

  enter(s: number, tube: boolean) {
    const now = this.ctx.currentTime;
    for (let i = this.fading.length - 1; i >= 0; i--) {
      const room = this.fading[i];
      if (now < room.until) continue;
      this.from.disconnect(room.send);
      room.level.disconnect();
      this.fading.splice(i, 1);
    }
    let next: Room | null = null;
    for (const room of this.rooms) {
      const bore = room.name === 'tunnel';
      if (tube ? bore : !bore && s >= room.from) next = room;
    }
    if (!next || next === this.here || this.fading.length + (this.here ? 1 : 0) > 1 || this.fading.includes(next)) return;
    if (this.here) this.leave(this.here, FADE, this.here.seconds);
    this.here = next;
    this.from.connect(next.send);
    next.level.connect(this.to);
    ramp(next.send.gain, 1, now, FADE);
    ramp(next.level.gain, next.gain * REVERB * (next.name === 'rim' ? 2.6 : 1), now, 0.01);
  }

  reset() {
    if (this.here) this.leave(this.here, 0.01, 0.01);
    this.here = null;
    for (const room of this.fading) ramp(room.level.gain, 0, this.ctx.currentTime, 0.01);
  }

  private leave(room: Room, fade: number, ring: number) {
    const now = this.ctx.currentTime;
    ramp(room.send.gain, 0, now, fade);
    ramp(room.level.gain, 0, now, fade + ring);
    room.until = now + fade + room.seconds + 0.05;
    this.fading.push(room);
  }
}
