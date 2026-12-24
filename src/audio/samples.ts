import { decode, joinLoop, manifest } from './graph';

type Effects = Record<string, { files: string[]; loop: boolean }>;

export class Samples {
  readonly shots: Record<string, AudioBuffer[]> = {};
  readonly buffers: Record<string, AudioBuffer> = {};
  private readonly takes: Record<string, number> = {};

  static async load(base: string, ctx: BaseAudioContext) {
    const samples = new Samples();
    const get = (url: string) => decode(ctx, url);
    const [effects, race] = await Promise.all([
      manifest<Effects>(`${base}audio/sfx/sfx.json`),
      manifest<Effects>(`${base}audio/sfx/race.json`),
    ]);
    await Promise.all(Object.entries({ ...effects, ...race }).map(async ([name, e]) => {
      const files = await Promise.all(e.files.map(file => get(`${base}audio/sfx/${file}`)));
      const takes = files.filter((b): b is AudioBuffer => !!b);
      if (!takes.length) return;
      if (e.loop) samples.buffers[name] = joinLoop(takes[0]);
      else samples.shots[name] = takes;
    }));

    const { shots } = samples;
    if (shots.pulse) shots.heartbeat?.push(...shots.pulse);
    shots.timber = [...(shots.wall_touch ?? []), ...(shots.door ?? [])];
    shots.glass = [...(shots.window_wake ?? []), ...(shots.frost ?? [])];
    if (shots.bell_street) shots.bell_toll?.push(...shots.bell_street);
    if (shots.frost) shots.window_wake?.push(...shots.frost);
    if (shots.twig) shots.branch_brush?.push(...shots.twig);
    if (shots.door) shots.wall_touch?.push(...shots.door);
    if (shots.ui_move) {
      shots.ui_back?.push(...shots.ui_move);
      shots.ui_select?.push(shots.ui_move[0]);
    }
    return samples;
  }

  take(name: string) {
    const takes = this.shots[name];
    if (!takes?.length) return null;
    const i = this.takes[name] ?? 0;
    if (i === 0 && takes.length > 1) {
      const last = takes[takes.length - 1];
      for (let j = takes.length - 1; j > 0; j--) {
        const k = Math.floor(Math.random() * (j + 1));
        const temp = takes[j];
        takes[j] = takes[k];
        takes[k] = temp;
      }
      if (takes[0] === last) {
        takes[0] = takes[1];
        takes[1] = last;
      }
    }
    this.takes[name] = (i + 1) % takes.length;
    return takes[i];
  }
}
