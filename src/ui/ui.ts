import { clamp } from '../core/math';
import type { Mode } from '../game/game';
import { called, ghostly, label, LEVELS, versus } from '../game/riders';
import type { Device } from '../game/input';
import { CALL_MIN } from '../game/ride';
import { Hud, instruments, type Frame } from './hud';
import { Nav } from './nav';
import { Launch } from './launch';
import type { Loss, Slump, Trace } from '../game/race';
import type { Signs } from '../game/tags';
import type { Tip } from '../game/tip';
import { chart } from './profile';
import { SPLITS } from '../game/course';
import { route, type Halt } from './route';
import { draw, load, reflect, rowOf, save, SECTIONS, type Section } from './settings';
import { advice, clock, gap, inverted, LEAVE_PHOTO, mishap, PROMPTS, signs, SOURCES, STICK, told, type Prompt, warning } from './words';

export interface Settings { quality: 'auto' | 'low' | 'medium' | 'high' | 'ultra'; master: number; music: number; effects: number; mute: boolean; invert: boolean; roll: number; shake: number; blur: number; sensitivity: number; units: 'kmh' | 'mph'; hud: boolean }
export type { Frame, Prompt };
export interface Result {
  mode: Mode; time: number; best: number | null; last: number | null; top: number; share: number; kept: boolean;
  against: { bib: number; by: number; gaps: Trace; parts: number[] } | null;
  next: Entry;
  loss: (Loss & { slump: Slump | null; tip: Tip | null }) | null;
}
interface UiHost {
  start(mode?: Mode, level?: number, practice?: boolean): void;
  control(device: Device): void;
  skip(): void;
  restart(): void; retake(): void; resume(): void; title(): void; photo(): void; share(): Promise<string>;
  hang(on: boolean): void; kit(bib: number): void; change(s: Settings): void;
}

interface Entry { bib: number; time: number }
interface Info { rivals: Entry[]; rival: number; guest: Entry | null; own: Entry | null; kit: number; kits: number[] }
type Credits = { title: string; items: [string, string, string][] }[];
type Panel = Section | 'credits';
type View = 'title' | 'pause' | 'hang' | 'part' | 'over' | 'fail' | null;

const NAMED = 3;
const esc = (s: string) => s.replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`);
const button = (act: string, label: string, extra = '') => `<button type="button" data-act="${act}" ${extra}>${label}</button>`;
const WORD = '<h1 class="word"><span>Thin Air</span></h1>';
const RAIL: [Panel, string][] = [['sound', 'Sound'], ['picture', 'Picture'], ['steering', 'Steering']];
const lower = (name: string) => name.replace(/^[A-Z](?=[a-z]+ )/, (c) => c.toLowerCase());

export class Ui {
  host!: UiHost;
  private view: View = null;
  private panel: Panel | null = null;
  private base = '';
  private entry = 'settings';
  private current: Device = matchMedia('(pointer: coarse)').matches ? 'touch' : 'keys';
  private prompted: Prompt | null = null;
  private slow = false;
  private readonly initialQuality: Settings['quality'];
  private reload = false;
  private titleInfo?: Info;
  private dry = false;
  private unnamed = 0;
  readonly launch: Launch;
  private readonly hint: HTMLElement;
  private factor = 3.6;
  private credits: Credits = [];
  private readonly anims = new Map<HTMLElement, Animation>();
  private readonly nav: Nav;
  signs?: Signs;
  private readonly screen: HTMLElement;
  private readonly hud: Hud;
  private readonly misses: NodeListOf<HTMLElement>;
  private readonly unit: HTMLElement;
  private readonly call: HTMLElement;
  private readonly sayEl: HTMLElement;
  private readonly releaseEl: HTMLElement;
  private readonly promptEl: HTMLElement;
  private readonly partEl: HTMLElement;

  constructor(readonly root: HTMLElement, private readonly settings: Settings) {
    load(settings);
    this.initialQuality = settings.quality;
    root.innerHTML = `
      ${instruments}
      <p class="session-only" role="status" hidden>This browser stores nothing. Progress lasts for this session only.</p>
      <div class="cues">
        <section class="launch" hidden></section>
        <p class="release cue" role="status"></p>
        <p class="say cue" role="status"></p>
        <p class="prompt"></p>
      </div>
      <div class="touch">
        <button type="button" data-key="Escape" class="pause-key" aria-label="Pause"><span class="bars"></span></button>
        <button type="button" data-key="KeyE" class="call-key">Boost</button>
        <button type="button" data-key="KeyP" class="photo-key">Back</button>
      </div>
      <p class="portrait"><span>Turn your phone sideways</span><span>Make this window wider</span></p>
      <div class="screen"></div>`;
    const $ = (s: string) => root.querySelector<HTMLElement>(s)!;
    this.screen = $('.screen');
    this.hud = new Hud(root);
    this.misses = root.querySelectorAll('.miss');
    this.launch = new Launch($('.launch'), () => this.host.skip(), () => this.host.title(), (device) => this.host.control(device));
    this.hint = $('.boost');
    this.unit = $('.pace i');
    this.call = $('.call-key');
    this.sayEl = $('.say');
    this.releaseEl = $('.release');
    this.promptEl = $('.prompt');
    this.partEl = $('.part');
    this.nav = new Nav(root, this.screen, () => this.back(), (d) => this.host?.control(d));
    root.querySelector('.touch')!.addEventListener('pointerdown', this.tapped);
    this.hint.addEventListener('pointerdown', this.tapped);
    this.screen.addEventListener('click', this.click);
    this.screen.addEventListener('focusin', this.follow);
    this.screen.addEventListener('focusin', this.explain);
    this.screen.addEventListener('pointerover', this.explain);
    this.screen.addEventListener('input', this.input);
    this.screen.addEventListener('turn', this.turn);
    this.apply();
    this.device(this.current);
  }

  private save() {
    const saved = save(this.settings);
    if (!saved) this.settings.quality = this.initialQuality;
    this.reload = saved && this.settings.quality !== this.initialQuality;
    const reload = this.screen.querySelector<HTMLButtonElement>('[data-act="reload"]');
    if (reload && this.panel) reload.hidden = !this.renewed(this.panel);
    if (!saved) this.sessionOnly();
  }

  sessionOnly() {
    this.root.querySelector<HTMLElement>('.session-only')!.hidden = false;
  }

  fail(kind: 'webgpu' | 'load' | 'lost', detail?: string, saved?: number) {
    const [head, body] = {
      webgpu: ['This browser cannot run the game', 'The game needs WebGPU. Use a current version of Chrome or Edge with hardware acceleration turned on.'],
      load: ['The mountain did not load', 'Check your connection, then reload.'],
      lost: ['The picture stopped', 'The browser lost the graphics device. Reload to ride again.'],
    }[kind];
    this.hide();
    this.show('fail', `<div class="column">
      ${WORD}<h2>${head}</h2><p class="body">${body}</p>
      ${saved ? `<p class="saved">Best saved &nbsp; <b>${clock(saved)}</b></p>` : ''}
      ${kind === 'webgpu' ? '' : button('reload', 'Reload', 'class="primary" data-first')}
      ${detail ? `<p class="detail">${esc(detail)}</p>` : ''}</div>`);
  }

  notice() {
    this.slow = true;
    if (this.view === 'title' && !this.panel) this.render();
  }

  title(info: Info) {
    this.hide();
    this.titleInfo = info;
    const { rivals, rival, guest, own, kit, kits } = info;
    const gear = kits.length ? button('kit', kit ? LEVELS[kit - 1].kit : 'My kit', 'title="Change kit"') : '';
    const levels = rivals.map(({ bib, time }) => button(`level:${bib}`, `${label(bib)}<small>${clock(time).replace(/\.00$/, '')}</small>`, bib === rival && !guest ? 'data-first' : ''));
    this.show('title', `${WORD}<nav class="start">
      <div data-seat="race">
        ${guest ? `${button('start:guest', `Race ${lower(called(guest.bib))}<small>${clock(guest.time)}</small>`, 'data-first')}<br>` : '<span class="race-title">RACE</span>'}
        <div class="levels" role="group" aria-label="Race a rival">${levels.join('')}</div>
        <div class="others">${own ? button('start:self', `Your best<small>${clock(own.time)}</small>`) : ''}${button('start:alone', 'Ride alone')}</div>
      </div>
      <div data-seat="learn">
        ${button('practice', 'How to ride')}
        <div class="options">${button('controls', 'Controls')}${button('settings', 'Settings')}${button('credits', 'Credits')}</div>
        ${gear}
      </div>
    </nav>`);
  }

  private changeKit() {
    const info = this.titleInfo;
    if (!info) return;
    const kits = [0, ...info.kits.filter(Boolean)];
    info.kit = kits[(kits.indexOf(info.kit) + 1) % kits.length];
    this.host.kit(info.kit);
    this.title(info);
    this.screen.querySelector<HTMLElement>('[data-act="kit"]')!.focus();
  }

  ride(held = false) {
    this.hide();
    this.root.classList.add('riding');
    this.unnamed = NAMED;
    if (held) {
      this.releaseEl.textContent = 'Release!';
      this.flash(this.releaseEl, 300, 0);
    }
  }

  boosted(perfect: boolean) {
    this.releaseEl.textContent = perfect ? 'Perfect start' : 'Good start';
    this.flash(this.releaseEl, 1080, 0);
  }

  prompt(id: Prompt | null) {
    if (!id && !this.prompted) return;
    this.prompted = id;
    this.promptEl.classList.toggle('on', !!id);
    if (!id) {
      this.promptEl.textContent = '';
      return;
    }
    const [labels, instruction] = PROMPTS[this.current][id];
    const keys = STICK.has(id) ? labels.map(this.facing) : labels;
    this.promptEl.innerHTML = `${keys.map((k) => `<kbd>${k}</kbd>`).join('')}<span>${instruction}</span>`;
  }

  hang() {
    this.root.classList.remove('paused');
    this.root.classList.add('hanging');
    const { tags, strap } = this.signs = signs(this.current, this.facing);
    const read = [...Object.values(tags), ...strap].map(([key, does, extra]) => `<li>${key}: ${does}${extra ? `. ${extra}` : ''}</li>`).join('');
    this.show('hang', `<ul class="unseen">${read}</ul>${button('back', '‹ Back', 'class="leave"')}`);
  }

  frame(f: Frame) {
    this.hud.frame(f, this.factor);
    if (this.hint.hidden === f.hint) this.hint.hidden = !f.hint;
    if ((f.light < CALL_MIN) !== this.dry) this.call.classList.toggle('dry', this.dry = !this.dry);
  }

  say(title: string, note = '', gain = false, ms = 3000) {
    this.sayEl.innerHTML = `<b>${esc(title)}</b>${note && `<span>${esc(note)}</span>`}`;
    this.sayEl.classList.toggle('gain', gain);
    this.flash(this.sayEl, ms);
  }

  near(gap: number, side: -1 | 0 | 1) {
    const mark = this.misses[side + 1];
    mark.innerHTML = `${this.unnamed-- > 0 ? '<small>Close</small>' : ''}${gap.toFixed(1)}<i>m</i>`;
    this.flash(mark, 500);
  }

  pass(bib: number, passed: boolean) {
    this.say(ghostly(bib) ? versus(bib)[passed ? 1 : 0] : passed ? `You passed ${lower(called(bib))}` : `${called(bib)} passed you`, '', passed, 2200);
  }

  part(name: string, by: number) {
    this.partEl.innerHTML = `<b>${gap(by)}</b><span>${esc(name)}</span>`;
    this.partEl.classList.toggle('won', by < 0);
    this.flash(this.partEl, 4200);
  }

  warn(tip: Tip) {
    const act = advice(tip);
    if (act) this.say(act, warning(tip), false, 2400);
    return !!act;
  }

  private readonly pace = (speed: number) => `${Math.round(speed * this.factor)} ${this.unit.textContent}`;

  clear() {
    for (const el of [...this.misses, this.sayEl, this.partEl]) this.anims.get(el)?.cancel();
  }

  fell(what: string) {
    this.say(mishap({ cause: 'hit', at: what }), '', false, 1800);
  }

  took(name: string, time: number, before: number) {
    this.say(`${name} ${time.toFixed(2)} s`, `Last run ${before.toFixed(2)} s`, time < before, 2000);
  }

  offer(name: string, time: number, before: number) {
    this.hide();
    const by = before - time;
    this.show('part', `<div class="offer"><h2 class="${by > 0 ? 'won' : ''}">${esc(name)} ${time.toFixed(2)} s</h2><p>Last run ${before.toFixed(2)} s. You were ${Math.abs(by).toFixed(2)} s ${by > 0 ? 'faster' : 'slower'}.</p>
      <nav class="choices">${button('retake', 'Again', 'data-first')}${button('restart', 'Full run')}${button('title', 'Title')}</nav></div>`);
  }

  finish(time: number) {
    this.hide();
    this.say(clock(time), '', false, 4600);
  }

  get deviceType() { return this.current; }

  device(d: Device) {
    if (this.root.dataset.device === d) return;
    this.current = d;
    this.root.dataset.device = d;
    this.hint.textContent = PROMPTS[d].release[0][0];
    this.launch.controls(d, this.settings.invert);
    if (this.view === 'hang') this.hang();
    this.prompt(this.prompted);
  }

  get halted() {
    return this.view === 'pause' && !this.panel;
  }

  pause(on: boolean, halt?: Halt, riding = true) {
    if (on === (this.view === 'pause')) return;
    this.root.classList.toggle('paused', on);
    this.root.classList.remove('hanging');
    this.still(on);
    if (!on) return this.close();
    this.show('pause', `<nav class="start" aria-label="Paused">
      <div data-seat="left">${button('resume', 'Resume', 'data-first')}${riding ? `<br>${button('restart', 'Restart run')}` : ''}</div>
      <div data-seat="right">${button('controls', 'Controls')}${button('settings', 'Settings')}${riding ? button('photo', 'Photo') : ''}${button('title', 'Title')}</div>
    </nav>${riding && halt ? this.crown(halt.hud) + route(halt) : ''}`);
  }

  private crown({ time, against, gap: by }: Frame) {
    return `<p class="crown" data-seat="crown"><b>${clock(time)}</b>${against ? `<br><span class="${by < 0 ? 'won' : ''}">${gap(by)} ${lower(against[by < 0 ? 1 : 0])}</span>` : ''}</p>`;
  }

  over(r: Result) {
    this.hide();
    const { against, next } = r;
    const ahead = !!against && against.by < 0;
    const name = against ? called(against.bib) : '';
    const by = against ? `${Math.abs(against.by).toFixed(2)} s` : '';
    const verdict = !against ? 'You made it down' : ahead ? `You beat ${lower(label(against.bib))} by ${by}` : `${name} was ${by} faster`;
    const own = r.last !== null && r.time < r.last && (r.best === null || r.time > r.best || r.best === r.last) ? [r.last, 'last run'] as const : r.best !== null && r.time < r.best ? [r.best, 'best run'] as const : null;
    const gain = own && !ahead ? `${(own[0] - r.time).toFixed(2)} s faster than your ${own[1]}` : '';
    const margin = gain && against ? `<p class="next">${verdict}</p>` : '';
    const again = r.mode === 'rival' ? `Race ${label(next.bib)}${next.bib === against?.bib ? ' again' : ''}` : 'Again';
    const coming = r.mode === 'rival' && ahead && next.bib !== against.bib ? `<p>${label(next.bib)} &nbsp; ${clock(next.time)}</p>` : '';
    const best = r.best == null || r.time < r.best ? 'This is your best run' : `Your best run: ${clock(r.best)}`;
    const key = this.current === 'touch' ? '' : PROMPTS[this.current].retake[0][0];
    const tip = r.loss?.tip ? told(r.loss.tip, name, this.pace) : '';
    const loss = r.loss ? `<p class="loss">Part ${SPLITS.findIndex((s) => s.name === r.loss!.name) + 1}, ${esc(lower(r.loss.name))}, cost you ${r.loss.by.toFixed(2)} s${tip && `<span>${esc(tip)}</span>`}${r.loss.clock ? button('retake', `${key ? `<kbd>${key}</kbd>` : ''}Retry this part`) : ''}</p>` : '';
    this.show('over', `<div class="finish">
      <div class="result"><h2>${gain || verdict}</h2><p class="big">${clock(r.time)}</p>${margin}${loss}</div>
      <aside>${!r.kept ? '<p>This run was too long to record.</p>' : against ? chart(against, lower(name), r.loss) : ''}
        ${coming}<p>${best}</p>
        <p>Top speed ${this.pace(r.top)}</p><p>Closer than 5 m for ${Math.round(r.share * 100)}% of the run</p></aside>
      <nav class="choices">${button('restart', again, 'data-first')}${r.kept ? button('share', 'Share run') : ''}${button('title', 'Title')}<output aria-live="polite"></output></nav>
    </div>`);
  }

  private still(on: boolean) {
    for (const a of this.anims.values()) {
      if (a.playState === (on ? 'running' : 'paused')) on ? a.pause() : a.play();
    }
  }

  photo(on: boolean) {
    this.root.classList.toggle('photo-mode', on);
    this.anims.get(this.sayEl)?.cancel();
    if (!on) return this.still(false);
    this.root.classList.remove('paused');
    this.close();
    if (LEAVE_PHOTO[this.current]) this.say(LEAVE_PHOTO[this.current]);
  }

  private flash(el: HTMLElement, ms: number, rise = 120) {
    this.anims.get(el)?.cancel();
    const at = (t: number) => Math.min(1, Math.max(0, t / ms));
    const anim = el.animate([{ opacity: 0 }, { opacity: 1, offset: at(rise) }, { opacity: 1, offset: at(ms - 180) }, { opacity: 0 }], { duration: ms });
    if (this.view === 'pause') anim.pause();
    this.anims.set(el, anim);
  }

  private show(view: View, html: string) {
    this.view = view;
    this.panel = null;
    this.base = html;
    this.render();
  }

  private close() {
    this.view = this.panel = null;
    this.screen.innerHTML = '';
    delete this.screen.dataset.view;
    this.nav.close();
  }

  hide() {
    for (const a of this.anims.values()) a.cancel();
    this.anims.clear();
    this.releaseEl.textContent = this.sayEl.textContent = '';
    this.prompt(null);
    this.launch.hide();
    this.root.classList.remove('riding', 'paused', 'photo-mode', 'hanging');
    this.close();
  }

  private render() {
    const note = this.slow && this.view === 'title' && !this.panel
      ? `<p class="note">Running on the slower graphics chip. ${navigator.userAgent.includes('Windows') ? 'In Windows Settings, open Display, then Graphics, and set this browser to High performance.' : 'Set this browser to use the fast graphics chip, then restart it.'}</p>`
      : '';
    this.screen.dataset.view = this.panel ? (this.panel === 'credits' ? 'panel' : 'settings') : this.view ?? '';
    this.screen.innerHTML = this.panel ? this.shell(this.panel) : this.base + note;
    this.nav.open();
  }

  private shell(panel: Panel) {
    const pane = `data-pane="${panel}">${this.pane(panel)}</section>`;
    if (panel === 'credits') return `<nav class="rail"><h2>Credits</h2>${button('back', '‹ Back', 'data-first')}</nav><section class="pane" ${pane}`;
    const tabs = RAIL.map(([id, name]) => button(`panel:${id}`, name, id === panel ? 'aria-current="page" data-first' : '')).join('');
    return `<nav class="rail" data-seat="tabs" aria-label="Pages">${tabs}</nav><section class="pane" data-seat="rows" ${pane}
      <p data-seat="left">${button('back', '‹ Back')}</p><p class="about" data-seat="right"><span></span>${button('reload', 'Reload now', this.renewed(panel) ? '' : 'hidden')}</p>`;
  }

  private pane(panel: Panel) {
    if (panel === 'credits') return this.sources();
    return SECTIONS[panel].map((row) => draw(row, this.settings)).join('');
  }

  private renewed(panel: Panel) {
    return this.reload && panel === 'picture' && this.view === 'title';
  }

  private readonly explain = ({ target }: Event) => {
    const about = this.screen.querySelector('.about span');
    const key = (target as HTMLElement).closest<HTMLElement>('.row')?.dataset.row;
    const note = key ? rowOf(key).note : '';
    if (about && about.textContent !== note) about.textContent = note;
  };

  private turnTo(panel: Panel) {
    this.panel = panel;
    for (const el of this.screen.querySelectorAll('.rail [data-act^="panel:"]')) {
      if (el instanceof HTMLElement && el.dataset.act === `panel:${panel}`) el.setAttribute('aria-current', 'page');
      else el.removeAttribute('aria-current');
    }
    const pane = this.screen.querySelector<HTMLElement>('.pane')!;
    pane.dataset.pane = panel;
    pane.innerHTML = this.pane(panel);
    this.screen.querySelector<HTMLElement>('[data-act="reload"]')!.hidden = !this.renewed(panel);
  }

  private sources() {
    const item = ([text, url, licence]: Credits[number]['items'][number]) => `<li>${url ? `<a href="${esc(url)}" target="_blank" rel="noreferrer">${esc(text)}</a>` : esc(text)} <small>${esc(licence)}</small></li>`;
    const groups = this.credits.map(({ title, items }) => `<section><h3>${esc(title)}</h3><ul>${items.map(item).join('')}</ul></section>`).join('');
    return `<div class="sources" tabindex="0" aria-label="Credits and licences"><p>${SOURCES}</p>${groups}</div>`;
  }

  private async open(panel: Panel) {
    this.panel = panel;
    this.render();
    if (panel === 'credits' && !this.credits.length) {
      this.credits = await fetch(`${import.meta.env.BASE_URL}credits.json`).then((r) => r.json()).catch(() => []);
      if (this.panel === panel) this.render();
    }
  }

  private readonly follow = (e: Event) => {
    if (!this.root.classList.contains('nav')) return;
    const [verb, arg] = (e.target as HTMLElement).dataset.act?.split(':') ?? [];
    if (verb === 'panel' && arg !== this.panel) this.turnTo(arg as Panel);
  };

  private readonly facing = (key: string) => (this.settings.invert ? inverted(key) : key);

  private back() {
    if (this.panel) {
      const from = this.entry;
      this.panel = null;
      this.render();
      this.screen.querySelector<HTMLElement>(`[data-act="${from}"]`)?.focus();
      return true;
    }
    if (this.view === 'pause') this.host.resume();
    else if (this.view === 'hang') this.host.hang(false);
    else return false;
    return true;
  }

  private apply() {
    this.factor = this.settings.units === 'mph' ? 2.23694 : 3.6;
    this.unit.textContent = this.settings.units === 'mph' ? 'mph' : 'km/h';
    this.root.classList.toggle('no-hud', !this.settings.hud);
    this.launch.controls(this.current, this.settings.invert);
  }

  toggle(key: 'mute' | 'invert' | 'hud') {
    this.commit(key, !this.settings[key]);
    const el = this.screen.querySelector<HTMLElement>(`[data-cycle="${key}"]`);
    if (el) reflect(el, this.settings);
  }

  private commit(key: keyof Settings, value: number | string | boolean) {
    Object.assign(this.settings, { [key]: value });
    this.apply();
    this.save();
    this.host.change(this.settings);
  }

  private choose(el: HTMLElement, by: number, id?: string) {
    const row = rowOf(el.dataset.cycle!);
    if (!('choices' in row)) return;
    const { choices } = row;
    const at = choices.findIndex(([v]) => (id === undefined ? v === this.settings[row.key] : String(v) === id));
    const next = choices[id === undefined ? clamp(at + by, 0, choices.length - 1) : at][0];
    if (next !== this.settings[row.key]) this.commit(row.key, next);
    reflect(el, this.settings);
  }

  private readonly turn = (e: Event) => this.choose(e.target as HTMLElement, (e as CustomEvent<number>).detail);

  private readonly input = (e: Event) => {
    const el = e.target as HTMLInputElement;
    this.commit(el.name as keyof Settings, el.valueAsNumber);
    reflect(el, this.settings);
  };

  private readonly tapped = (e: Event) => {
    const code = (e.target as HTMLElement).closest<HTMLElement>('[data-key]')?.dataset.key;
    if (code) dispatchEvent(new KeyboardEvent('keydown', { code }));
  };

  private readonly click = (e: Event) => {
    const el = (e.target as HTMLElement).closest('button');
    if (!el) return;
    const { act, set } = el.dataset;
    if (set) return this.choose(el.closest<HTMLElement>('[data-cycle]')!, 0, set);
    const [verb, arg] = act!.split(':');
    if (verb === 'practice') this.host.start('alone', undefined, true);
    else if (verb === 'controls') this.host.hang(true);
    else if (verb === 'settings' || verb === 'credits') {
      this.entry = verb;
      void this.open(verb === 'settings' ? 'sound' : verb);
    } else if (verb === 'panel') this.turnTo(arg as Panel);
    else if (verb === 'start') this.host.start(arg as Mode);
    else if (verb === 'level') this.host.start('rival', +arg);
    else if (verb === 'kit') this.changeKit();
    else if (verb === 'back') this.back();
    else if (verb === 'reload') location.reload();
    else if (verb === 'share') void this.share(el);
    else this.host[verb as 'restart' | 'retake' | 'resume' | 'title' | 'photo']();
  };

  private async share(el: HTMLElement) {
    const out = el.parentElement!.querySelector('output')!;
    try {
      const text = await this.host.share();
      if (/^https?:/.test(text) && navigator.clipboard) {
        try {
          await navigator.clipboard.writeText(text);
          out.textContent = 'The link to this run is copied. Send it to a friend to race you.';
          return;
        } catch {}
      }
      const input = document.createElement('input');
      input.className = 'share-link';
      input.readOnly = true;
      input.setAttribute('aria-label', 'Run link');
      input.value = text;
      out.replaceChildren(input);
      input.focus();
      input.select();
    } catch {
      out.textContent = 'Could not share this run';
    }
  }
}
