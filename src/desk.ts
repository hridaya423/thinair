import type { Sound } from './audio/sound';
import type { Game } from './game/game';
import type { Input } from './game/input';
import type { Settings, Ui } from './ui/ui';

const SAMPLE = 2600;
const LEVELS = ['master', 'music', 'effects'] as const;

export class Desk {
  photo = false;
  private heard: string;
  private hush = 0;

  constructor(private readonly game: Game, private readonly sound: Sound, private readonly input: Input, private readonly ui: Ui, settings: Settings) {
    this.heard = mix(settings);
    this.obey(settings);
    ui.root.addEventListener('focusin', () => sound.tap('ui_move'));
    ui.root.addEventListener('click', () => sound.tap('ui_select'));
    input.onDevice = (device) => ui.device(device);
    input.use(ui.deviceType);
    input.onAction = (action) => {
      if (document.body.dataset.error) return;
      if (action === 'mute') ui.toggle('mute');
      else if (game.hanging) {
        if (action === 'pause') game.hang(false);
        else if (action === 'call') game.show.boost();
      }
      else if (action === 'photo') this.shoot();
      else if (this.photo) {
        if (action === 'pause') this.shoot();
      } else if (action === 'restart') game.restart();
      else if (action === 'retake') game.retake();
      else if (action === 'pause') game.pause(!game.paused);
      else if (action === 'call') game.call();
    };
    addEventListener('blur', () => {
      if (!document.body.dataset.error && !this.photo && (game.phase === 'ride' || game.phase === 'gate')) game.pause(true);
    });
    document.addEventListener('visibilitychange', () => {
      if (document.body.dataset.error) return;
      if (document.hidden) {
        game.pause(true);
        game.keep();
      }
      sound.pause(document.hidden || game.paused);
    });
  }

  obey(s: Settings) {
    const { game, sound, input } = this;
    for (const kind of LEVELS) sound.volume(kind, s[kind]);
    sound.mute(s.mute);
    input.invert = s.invert;
    input.sensitivity = s.sensitivity;
    game.show.eyes.roll = s.roll;
    game.show.eyes.shake = s.shake;
    game.show.blur = s.blur;
  }

  change(s: Settings) {
    this.obey(s);
    const before = this.heard;
    this.heard = mix(s);
    if (this.heard === before || !this.game.paused) return;
    this.sound.pause(false);
    clearTimeout(this.hush);
    this.hush = window.setTimeout(() => this.sound.pause(document.hidden || this.game.paused), SAMPLE);
  }

  shoot() {
    const { game } = this;
    if (!this.photo && game.phase !== 'ride' && game.phase !== 'end') return;
    this.photo = !this.photo;
    game.pause(true);
    this.ui.photo(this.photo);
    if (!this.photo) game.pause(false);
  }
}

const mix = (s: Settings) => [...LEVELS.map((kind) => s[kind]), s.mute].join();
