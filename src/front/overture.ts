import * as THREE from 'three/webgpu';
import { clamp, smoothstep } from '../core/math';
import type { Post } from '../engine/post';
import { Approach, type Wish } from './approach';
import type { Place } from './dawn';
import { Ink } from './ink';
import { sit } from './seat';
import { frame, type Shot, sway } from './shot';
import type { Order } from './stage';

const FLIGHT = { start: 1.15, back: 0.72, out: 0.85 };
const THROUGH = 0.6;
const FADE = { from: 0.62, to: 0.97 };
const REFRESH = 1 / 12;
const AWAY = 7;
const NEAR: Record<string, number> = { settings: 0.4, panel: 1 };

export class Overture {
  readonly fetched: Promise<unknown>;
  readonly seen: Promise<unknown>;
  readonly arrived: Promise<Shot | null>;
  private readonly approach = new Approach(performance.timeOrigin + performance.now(), matchMedia('(prefers-reduced-motion: reduce)').matches);
  private readonly root = document.querySelector<HTMLElement>('#overture')!;
  private readonly ui = document.querySelector<HTMLElement>('#ui')!;
  private readonly screen = this.ui.querySelector<HTMLElement>('.screen')!;
  private readonly worker = new Worker(new URL('./stage.ts', import.meta.url), { type: 'module' });
  private readonly pending = new AbortController();
  private readonly camera = new THREE.PerspectiveCamera(20, 16 / 9, 0.004, 40);
  private readonly rig = new THREE.Group();
  private readonly eye = new THREE.Vector3();
  private readonly ink = new Ink();
  private readonly watcher = new MutationObserver(() => void this.write());
  private seats: HTMLElement[] = [];
  private view = '';
  private page = 0;
  private inside = 0;
  private outward = true;
  private owed = false;
  home = true;
  private refresh = 1;
  private resting = false;
  private seated = false;
  private written = false;
  private chosen = 0;

  constructor(private readonly picture: HTMLCanvasElement, private readonly pixels: number, rich: boolean) {
    const canvas = document.createElement('canvas');
    this.root.prepend(canvas);
    this.worker.addEventListener('message', ({ data }) => {
      if (data.failed) console.warn(data.failed);
      else if (data === 'drawn') this.owed = false;
    });
    const heard = <T>(answer: (data: 'fetched' | 'seen' | { here: Shot } | { failed: string }) => T | undefined) => new Promise<T | null>((resolve) => {
      this.pending.signal.addEventListener('abort', () => resolve(null), { once: true });
      this.worker.addEventListener('message', ({ data }) => {
        const found = answer(data);
        if (found !== undefined) resolve(found);
        else if (data.failed) resolve(null);
      }, this.pending);
      this.worker.addEventListener('error', () => resolve(null), this.pending);
    });
    this.fetched = heard((data) => (data === 'fetched' ? true : undefined));
    this.arrived = heard((data) => (typeof data === 'object' && 'here' in data ? data.here : undefined));
    this.seen = heard((data) => (data === 'seen' ? true : undefined));
    void this.seen.then((ok) => { if (ok) this.root.classList.add('seen'); });
    const drawn = canvas.transferControlToOffscreen();
    const { epoch, calm } = this.approach;
    this.size();
    this.send({ open: { canvas: drawn, base: new URL(import.meta.env.BASE_URL, location.href).href, epoch, rich, calm } }, [drawn]);
    addEventListener('pointermove', this.point);
    addEventListener('pointerdown', this.point);
    addEventListener('resize', this.size);
    document.addEventListener('visibilitychange', this.visibility);
    if (document.hidden) this.visibility();
  }

  get entering() { return !this.outward && this.inside < 1; }

  get holding() { return this.entering && !this.home && this.approach.shot.dive < THROUGH; }

  get outside() { return this.home && this.outward; }

  private get ratio() {
    return Math.min(devicePixelRatio, 2, Math.sqrt(this.pixels / (innerWidth * innerHeight)));
  }

  private send(order: Order, transfer: Transferable[] = []) {
    this.worker.postMessage(order, transfer);
  }

  private want(wish: Partial<Wish>) {
    Object.assign(this.approach.wish, wish);
    this.send({ wish });
  }

  private readonly size = () => {
    if (!innerWidth || !innerHeight) return;
    this.send({ size: [innerWidth, innerHeight, this.ratio] });
    if (this.root.classList.contains('open')) this.layout();
  };

  private layout() {
    // Keep small-screen type and tap targets at native CSS size. The same
    // buttons become the texture and hit targets on a larger lens.
    this.seated = innerWidth >= 900 && innerHeight >= 540 && innerWidth > innerHeight;
    this.ui.classList.toggle('seated', this.seated);
    if (!this.seated) {
      this.page++;
      for (const seat of this.seats) seat.style.removeProperty('transform');
      this.seats = [];
      this.view = '';
    } else void this.write();
  }

  private readonly point = (e: PointerEvent) => {
    if (!this.resting) this.want({ pointer: { x: (e.clientX / innerWidth) * 2 - 1, y: 1 - (e.clientY / innerHeight) * 2 } });
  };

  private readonly visibility = () => {
    if (!this.resting) this.send({ rest: document.hidden });
  };

  progress(target: number) {
    this.want({ target });
  }

  open(shot: Shot) {
    this.approach.settle(shot);
    this.root.classList.add('open');
    for (const name of ['role', 'aria-label', 'aria-valuemin', 'aria-valuemax', 'aria-valuenow']) this.root.removeAttribute(name);
    this.ui.classList.add('lens');
    this.layout();
    this.watcher.observe(this.screen, { subtree: true, childList: true, attributes: true, attributeFilter: ['disabled', 'hidden', 'aria-checked', 'aria-current'] });
    void document.fonts.ready.then(() => this.write());
  }

  close() {
    this.pending.abort();
    this.watcher.disconnect();
    removeEventListener('pointermove', this.point);
    removeEventListener('pointerdown', this.point);
    removeEventListener('resize', this.size);
    document.removeEventListener('visibilitychange', this.visibility);
    this.worker.terminate();
    this.root.remove();
    this.ui.classList.remove('lens', 'seated', 'in-flight');
  }

  private async write() {
    if (!this.seated) return;
    this.seats = [...this.screen.querySelectorAll<HTMLElement>('[data-seat]')];
    if (!this.seats.length) return;
    const page = ++this.page;
    const view = `${this.screen.dataset.view} ${this.screen.querySelector<HTMLElement>('.pane')?.dataset.pane}`;
    const fresh = view !== this.view;
    this.view = view;
    const words = await this.ink.write(this.seats);
    if (page === this.page) this.send({ words, fresh }, [words]);
    else words.close();
  }

  face(outward: boolean, live: boolean) {
    const { shot, calm } = this.approach;
    if (outward && live && !this.home) {
      this.home = true;
      this.send({ place: null });
      this.send({ snow: 1 });
      this.send({ title: true });
    } else if (outward && !live && !this.outward && this.home) {
      this.home = false;
      this.send({ title: false });
    } else if (!outward && !live && this.home) this.home = false;
    if (outward === this.outward) return;
    this.outward = outward;
    if (calm || (outward && live && this.inside === 1)) {
      this.inside = outward ? 0 : 1;
    } else if (outward) this.inside = Math.cbrt(shot.dive);
    else this.inside = this.home ? 0.5 - Math.sin(Math.asin(1 - 2 * shot.dive) / 3) : 1 - Math.sqrt(1 - shot.dive);
  }

  stand(place: Place, snow: number) {
    this.send({ snow });
    this.send({ place }, place.faces.map((face) => face.buffer as ArrayBuffer));
  }

  rest() {
    if (this.resting) return;
    this.resting = true;
    this.root.hidden = true;
    this.send({ rest: true });
  }

  private wake() {
    this.resting = false;
    this.root.hidden = false;
    if (!this.inside) this.root.animate({ opacity: [0, 1] }, { duration: 260, easing: 'linear' });
    this.send({ rest: false });
  }

  position(camera: THREE.PerspectiveCamera) {
    const distance = this.outside ? AWAY : 0;
    this.eye.copy(camera.position);
    camera.translateZ(-distance);
    camera.position.y += distance * 0.08;
  }

  restore(camera: THREE.PerspectiveCamera) {
    camera.position.copy(this.eye);
  }

  show(post: Post, camera: THREE.PerspectiveCamera, sign = false) {
    post.render();
    if (!this.picture.width || !this.picture.height) return;
    this.owed ||= sign;
    const tilt = camera.rotation.x;
    createImageBitmap(this.picture).then((valley) => this.send({ valley, tilt, sign }, [valley])).catch(() => (this.owed = false));
  }

  live(post: Post, camera: THREE.PerspectiveCamera, dt: number) {
    // Leave the last mountain view on the glass as it comes up to the
    // face. From the first frame underneath it the eyes are in the hut.
    if (this.entering) return post.render();
    this.refresh += dt;
    if (this.refresh < REFRESH) return;
    this.refresh = 0;
    this.show(post, camera);
  }

  private fly(dt: number) {
    const { shot } = this.approach;
    const was = shot.dive;
    if (!this.owed) this.inside = clamp(this.inside + (this.outward ? -dt / FLIGHT.out : dt / (this.home ? FLIGHT.start : FLIGHT.back)), 0, 1);
    const { inside } = this;
    shot.dive = this.outward ? inside ** 3 : this.home ? smoothstep(0, 1, inside) : 1 - (1 - inside) ** 2;
    if (shot.dive !== was) this.send({ dive: shot.dive });
    this.ui.classList.toggle('in-flight', this.entering);
    const fitting = this.entering && this.home;
    const blend = fitting ? smoothstep(0.42, 0.84, shot.dive) : smoothstep(FADE.from, FADE.to, shot.dive);
    this.root.style.opacity = String(1 - blend);
    if (fitting) this.ui.style.setProperty('--visor', String(smoothstep(0.24, 0.6, shot.dive) * (1 - smoothstep(0.6, 0.95, shot.dive))));
    else if (was !== shot.dive) this.ui.style.removeProperty('--visor');
  }

  private mark() {
    const { ui, screen, ink } = this;
    const written = this.seated && (this.entering || !!this.seats.length);
    const on = written && ((ui.classList.contains('nav') ? null : screen.querySelector('button:hover') ?? screen.querySelector('.row:hover')) ?? document.activeElement?.closest('button, .row'));
    const chosen = on ? ink.parts.indexOf(on as HTMLElement) + 1 : 0;
    if (written === this.written && chosen === this.chosen) return;
    this.written = written;
    this.chosen = chosen;
    this.send({ written, chosen });
  }

  draw(delta: number) {
    const dt = clamp(delta, 0, 0.05);
    const { approach, camera, rig, screen } = this;
    const { shot, wish } = approach;
    if (this.resting) this.wake();
    this.fly(dt);
    this.mark();
    const panel = this.seated && this.outward ? NEAR[screen.dataset.view ?? ''] ?? 0 : 0;
    if (panel !== wish.panel) this.want({ panel });
    approach.step(dt);
    camera.aspect = innerWidth / innerHeight;
    frame(camera, shot);
    sway(rig, shot.time);
    for (const seat of this.seats) sit(seat, camera, rig);
  }
}
