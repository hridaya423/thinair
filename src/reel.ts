import * as THREE from 'three/webgpu';
import type { Desk } from './desk';
import { Hover } from './engine/hover';
import { ScaleGovernor, type Tier } from './engine/quality';
import { here } from './front/here';
import type { Overture } from './front/overture';
import type { Game } from './game/game';

export class Reel {
  private readonly governor: ScaleGovernor;
  private readonly timer: THREE.GPUTimer;
  private readonly hover: Hover;
  private stale = true;
  private caught = false;

  constructor(private readonly renderer: THREE.WebGPURenderer, private readonly game: Game, private readonly desk: Desk, tier: Tier, private readonly fixed: boolean, public lens?: Overture) {
    this.governor = new ScaleGovernor(tier);
    this.timer = new THREE.GPUTimer(renderer);
    this.hover = new Hover(game.stage.camera, matchMedia('(prefers-reduced-motion: reduce)').matches || fixed);
    this.resize();
    addEventListener('resize', () => this.resize());
  }

  readonly frame = (dt: number) => {
    const { game, lens } = this;
    const { world, post, camera, ui } = game.stage;
    const { hanging } = game;
    const halted = game.paused && !this.desk.photo && !hanging;
    lens?.face(halted || (game.phase === 'title' && !hanging), !halted && !hanging);
    world.env.outside = lens?.outside ?? false;
    if (lens && halted) {
      if (!this.caught) this.freeze(lens);
      this.caught = true;
      game.update(dt);
      return lens.draw(dt);
    }
    this.caught = false;
    if (lens?.holding) return lens.draw(dt);
    game.update(dt);
    const adrift = this.hover.step(!game.paused, halted && ui.halted, dt);
    if (halted && !this.stale && !adrift) return;
    this.stale = !game.paused;
    const front = (game.phase === 'title' && !hanging) || lens?.entering ? lens : undefined;
    front?.position(camera);
    game.watch?.();
    world.update(this.renderer, camera, innerHeight);
    game.stage.spray.update(this.renderer, game.flow, 2.4, 1.6);
    const timed = this.governor.doubts;
    if (timed) this.timer.begin();
    if (front) {
      if (front.home) front.live(post, camera, dt);
      else post.render();
      front.draw(dt);
    } else {
      lens?.rest();
      post.render();
    }
    world.surround?.update(this.renderer, world.scene, camera.position);
    front?.restore(camera);
    if (timed) void this.timer.end().then(this.governor.learn);
    this.govern(dt);
  };

  private freeze(lens: Overture) {
    const { game, renderer } = this;
    const { world, post, camera } = game.stage;
    lens.position(camera);
    world.update(renderer, camera, innerHeight);
    lens.show(post, camera, true);
    lens.restore(camera);
    if (!lens.home) void here(renderer, world, post, camera, game.show.sunny).then((place) => lens.stand(place, game.caked));
  }

  private govern(dt: number) {
    const { governor } = this;
    const { room } = governor;
    if (this.fixed || dt >= 0.2 || !governor.sample(dt * 1000)) return;
    if (governor.room !== room) this.resize();
    else this.rescale();
  }

  private resize() {
    if (!innerWidth || !innerHeight || document.body.dataset.error) return;
    const { camera } = this.game.stage;
    this.stale = true;
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2, Math.sqrt(this.governor.room.pixels / (innerWidth * innerHeight))));
    this.renderer.setSize(innerWidth, innerHeight, false);
    camera.aspect = innerWidth / innerHeight;
    camera.updateProjectionMatrix();
    this.rescale();
  }

  private rescale() {
    const { width, height } = this.renderer.domElement;
    this.game.stage.post.setScale(this.governor.over(width * height));
  }
}
