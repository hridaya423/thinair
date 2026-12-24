import type * as THREE from 'three/webgpu';
import { START } from './game/course';
import type { Game, Mode } from './game/game';
import { damp } from './core/math';
import type { Backend } from './engine/pipelines';
import { FrameQueue } from './engine/quality';
import { Pilot } from './game/pilot';
import type { Controls, Flight } from './rider/flight';

const SETTLE = 24;
const HUMAN = { late: 0.12, every: 0.09, press: 0.33, rate: 24 };

class Hands extends Pilot {
  readonly keys: Controls = { steer: 0, pitch: 0, hold: false, pressed: false, released: false };
  private readonly seen: Controls[] = [];
  private readonly want = { x: 0, y: 0 };
  private wait = 0;

  override update(f: Flight, s: number, dt: number, light = 0) {
    const { keys, seen, want } = this;
    seen.push({ ...super.update(f, s, dt, light) });
    const old = seen.length > HUMAN.late / dt ? seen.shift()! : keys;
    if ((this.wait -= dt) < 0) {
      this.wait = HUMAN.every;
      want.x = Math.abs(old.steer) > HUMAN.press ? Math.sign(old.steer) : 0;
      want.y = Math.abs(old.pitch) > HUMAN.press ? Math.sign(old.pitch) : 0;
    }
    keys.steer = damp(keys.steer, want.x, HUMAN.rate, dt);
    keys.pitch = damp(keys.pitch, want.y, HUMAN.rate, dt);
    keys.pressed = old.hold && !keys.hold && f.mode !== 'air';
    keys.released = !old.hold && keys.hold;
    keys.hold = old.hold;
    return Object.assign(this.controls, keys);
  }
}

export function rehearse(q: URLSearchParams, game: Game, renderer: THREE.WebGPURenderer, frame: (dt: number) => void) {
  const number = (key: string, or: number) => Number(q.get(key) ?? or);
  const { camera } = game.stage;
  if (q.has('bot')) game.bot = new Pilot(game.course, { bold: number('bot', 0.5) });
  if (q.has('hands')) game.bot = new Hands(game.course, { bold: 0.35, drift: 0.35, seed: number('hands', 1), height: 1.8 });
  if (q.has('steer')) {
    const held = { steer: number('steer', 0), pitch: number('pitch', 0), hold: false, pressed: false, released: false };
    game.bot = { controls: held, update: () => held } as unknown as Pilot;
  }
  if (q.has('bare')) document.querySelector<HTMLElement>('#ui')!.style.display = 'none';
  if (q.has('lit')) {
    const share = number('lit', 0);
    const { lamps } = game.stage.world;
    lamps.restore(Uint8Array.from({ length: Math.ceil(lamps.count / 8) }, () => (Math.random() < share ? 255 : 0)));
  }
  if (q.has('runs')) game.stage.save.runs = number('runs', 0);
  if (q.has('mode')) game.start(q.get('mode') as Mode);
  if (q.has('gate')) game.start(q.get('mode') as Mode ?? undefined);
  else if (!q.has('title')) game.begin(number('s', START), number('v', 8));
  if (q.get('gate') === 'go') dispatchEvent(new KeyboardEvent('keydown', { code: 'Space' }));
  game.ride.light = number('light', 0);
  game.stage.post.lens.cake.value = number('cake', 0);
  if (q.has('lead') && game.race.rival) game.ride.time = game.race.rival.timeAt(game.ride.s) + number('lead', 0);
  const fixed = number('fixed', 0);
  const queue = fixed ? null : new FrameQueue((renderer.backend as unknown as Backend).device.queue);
  const stops = (q.get('until') ?? '40').split(',').map(Number);
  const { dataset } = document.body;
  let last = performance.now();
  let frames = 0;
  let shown = 0;
  let settled = 0;
  let waiting = false;
  const outside = () => {
    if (!q.has('cam')) return;
    const [dx, dy, dz] = q.get('cam')!.split(',').map(Number);
    const { pos, heading: h } = game.track.view;
    camera.position.set(Math.cos(h) * dx - Math.sin(h) * dz, dy, Math.sin(h) * dx + Math.cos(h) * dz).add(pos);
    camera.up.set(0, 1, 0);
    camera.lookAt(pos.x, pos.y + number('aim', 2), pos.z);
    camera.fov = number('fov', 45);
    camera.updateProjectionMatrix();
  };
  game.watch = outside;
  renderer.setAnimationLoop((t) => {
    if (queue?.full) return;
    if (waiting) {
      if (dataset.go !== String(shown) || shown >= stops.length) return;
      delete dataset.go;
      settled = 0;
      waiting = game.paused = false;
    }
    const held = frames >= stops[Math.min(shown, stops.length - 1)];
    if (held && fixed) game.paused = true;
    if (!held || !fixed) {
      frame(fixed || Math.min((t - last) / 1000, 0.05));
      queue?.submitted();
    }
    last = t;
    if (!held) frames++;
    else if (settled++ === SETTLE) {
      dataset.ready = String(++shown);
      waiting = !!fixed;
    }
  });
}
