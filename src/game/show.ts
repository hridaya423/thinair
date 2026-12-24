import * as THREE from 'three/webgpu';
import { clone } from 'three/addons/utils/SkeletonUtils.js';
import { SoundField } from '../audio/field';
import type { AudioFrame } from '../audio/sound';
import { damp, lerp, saturate, smoothstep } from '../core/math';
import { Avatar } from '../rider/avatar';
import { Eyes } from '../rider/eyes';
import type { Controls, RideEvent } from '../rider/flight';
import { Pack } from '../rider/pack';
import type { Pose } from '../rider/pose';
import type { Frame } from '../ui/ui';
import { Crust } from '../world/crust';
import { Flock } from '../world/flock';
import { hardness } from '../world/snowpack';
import { Torches } from '../world/torches';
import { FINISH, START } from './course';
import type { Epilogue } from './epilogue';
import type { Phase, Stage } from './game';
import type { Gate } from './gate';
import type { Hunt } from './hunt';
import { Iris } from './iris';
import { TAUGHT } from './lessons';
import type { Race, Runner } from './race';
import type { Retake } from './retake';
import { BELL, type Cue, type Ride, ROOF } from './ride';
import { versus } from './riders';
import { Ripples } from './ripples';
import type { Tape } from './tape';
import { thing } from './tip';
import { Still } from './still';
import { type Signs, Tags } from './tags';
import { type Skier, Wake } from './wake';

const NIGHT = 5000;
const LANTERN = { glow: 1, burst: 8, hut: 14, dusk: 0.08, night: 0.4 };
const EMPTY = new THREE.Vector3();
const COUNTED = 2.5;
const UNUSED = { light: 0.98, seconds: 2 };
const LOOK = { turn: 0.36, pitch: 0.145 };
const KINDLED = 3.2;
const PERCH = 3330;
const HIDDEN = 0.5;
const FLARE = { back: 0.012, up: 0.5 };
const SHUT = 0.05;
const unfurl = (s: number) => smoothstep(ROOF - 1, ROOF + 8, s);
const SEEN = 0.35;
const AJAR = 0.875;
const LANTERN_AT = new THREE.Vector3(-1.46, 1.2, -2.34);
const ANSWER = { radius: 170, gain: 3.4 };

export class Show {
  blur = 1;
  readonly avatar: Avatar;
  readonly still: Still;
  readonly eyes: Eyes;
  readonly pack: Pack;
  readonly crust: Crust;
  private readonly torches: Torches;
  private readonly flock: Flock;
  private readonly wake: Wake;
  private readonly iris: Iris;
  private readonly ripples: Ripples;
  private readonly heard: AudioFrame = {
    mode: 'wait', speed: 0, steer: 0, slip: 0, hard: 0.4, load: 1, gap: 99, side: 0, tube: false, light: 0, s: START, night: 0, slow: 1, buried: 0, burn: 0, fear: 0, draft: 0, yaw: 0, x: 0, y: 0, z: 0,
  };
  readonly hud: Frame = { time: 0, against: null, gap: 0, speed: 0, light: 0, burning: false, draft: false, hint: false };
  private readonly me: Skier;
  private readonly other: Skier;
  private full = 0;
  private trailing = false;
  private covered = true;
  private readonly spot = new THREE.Vector3();
  private signs?: Signs;

  constructor(
    private readonly stage: Stage,
    private readonly ride: Ride,
    private readonly race: Race,
    private readonly pose: Pose,
    private readonly gate: Gate,
  ) {
    const { world, rider, detail, save, camera } = stage;
    const { flight, course } = ride;
    this.heard.field = new SoundField(world.ground.trees, world.lamps.seeds, world.landmarks.find((m) => m.id === BELL), world.ground.field);
    this.avatar = new Avatar(clone(rider), detail, world.env, world.terrain);
    this.avatar.wear(save.kit);
    world.scene.add(this.avatar.group);
    this.me = { avatar: this.avatar, state: flight, pose, vel: flight.vel, slip: 0, snow: 0 };
    this.other = { ...this.me };
    this.eyes = new Eyes(camera);
    this.still = new Still(camera, this.avatar, flight, stage.flurry, new Tags(world.env, world.terrain));
    world.scene.add(this.still.tags.mesh);
    this.pack = new Pack(rider, world);
    this.torches = new Torches(world.env);
    this.crust = new Crust(world.env, world.terrain);
    this.flock = new Flock(world.env, world.terrain, course, stage.birds);
    world.scene.add(this.pack.group, this.torches.mesh, this.crust.mesh, this.flock.group);
    stage.spray.mesh.parent?.add(world.forest.shedding(stage.post.distance));
    this.wake = new Wake(world.tracks, stage.spray);
    this.iris = new Iris(world.env, world.ground.field);
    this.ripples = new Ripples(world.env);
  }

  get sunny() { return !this.iris.hidden(this.stage.camera.position); }

  parade() {
    this.crust.mesh.visible = this.flock.group.visible = this.still.tags.mesh.visible = true;
    this.torches.begin(this.race.ladder[0].tape);
  }

  reset() {
    const { flight } = this.ride;
    this.avatar.reset(this.pose, flight);
    this.eyes.snap(this.pose, flight);
    this.iris.reset();
    this.still.tags.hide();
    this.crust.reset();
    this.flock.reset();
    this.torches.reset();
    this.stage.world.props.course.resetBales();
    this.wake.clear();
    this.stage.smoke.clear();
    this.stage.blast.clear();
    this.leave();
    this.stage.world.props.course.start.doors(1);
    const { wing } = this.avatar;
    wing.level.value = wing.surge.value = 0;
    this.stage.post.cut = true;
    this.stage.post.lens.clear();
    this.ripples.still();
  }

  hut() {
    this.avatar.lantern(LANTERN_AT);
    this.stage.world.env.shelter = SHUT;
  }

  leave() {
    this.avatar.lantern(null);
    this.stage.world.env.shelter = 1;
  }

  wait() {
    const { doors } = this.gate;
    if (!doors) return;
    const { env } = this.stage.world;
    if (env.shelter === SHUT) this.stage.sound.cue({ type: 'doors' });
    env.shelter = lerp(SHUT, 1, smoothstep(0, AJAR, doors));
  }

  kindle(tape: Tape) {
    if (tape.overflow) return;
    this.torches.begin(tape);
    this.torches.update(KINDLED);
  }

  frame(
    phase: Phase, controls: Controls, hunt: Hunt, epilogue: Epilogue, part: Retake | null,
    now: number, dt: number, flow: number, slow: number, blind: boolean,
  ) {
    const { ride, avatar, pose, me } = this;
    const f = ride.flight;
    const { world, post, flurry, spray, sound, ui, input } = this.stage;
    const { env } = world;
    const sat = this.flock.sitting;
    // Sample once before landing cues. Ski buildup, thrown snow, vibration
    // and the edge / glide mix all need the same surface at the same time.
    me.snow = world.terrain.snowpack.surface(f.pos.x, f.pos.z);
    for (const cue of ride.cues) this.hear(cue, now, blind, hunt.buried);
    ride.cues.length = 0;
    const busy = phase === 'ride' || phase === 'gate';
    avatar.elapsed.value = phase === 'gate' || phase === 'title' ? 0 : Math.max(0, ride.time);
    avatar.brake = busy ? Math.max(0, -controls.pitch) : 0;
    avatar.dive = busy ? Math.max(0, controls.pitch) : 0;
    avatar.steer = busy ? controls.steer : 0;
    avatar.update(pose, f, flow, phase === 'title' ? 1 : unfurl(ride.s), me.snow);
    me.slip = f.slip;
    if (flow > 0) {
      this.wake.follow(0, me, flow);
      this.wake.rub(f, flow);
    }
    avatar.wing.level.value = damp(avatar.wing.level.value as number, ride.light, 9, dt);
    avatar.wing.surge.value = damp(avatar.wing.surge.value as number, 0, 3.2, dt);
    const dark = smoothstep(LANTERN.dusk, LANTERN.night, env.mood.night);
    avatar.light.intensity = phase === 'gate' ? LANTERN.hut : ((avatar.wing.level.value as number) * LANTERN.glow + (avatar.wing.surge.value as number) * LANTERN.burst) * dark;
    this.chase(flow, now);
    hunt.show(flow, this.stage.camera);
    this.torches.update(flow);

    const hard = hardness(me.snow);
    const waiting = phase === 'gate' && this.gate.waiting;
    this.eyes.free.yaw = input.look.x * 1.5 + (waiting ? controls.steer * LOOK.turn : 0);
    this.eyes.free.pitch = input.look.y * 1.1 - hunt.dip - (waiting ? controls.pitch * LOOK.pitch : 0);
    this.eyes.thrust = saturate(ride.burning * 3);
    this.eyes.fear = hunt.near;
    this.eyes.update(pose, f, avatar, lerp(0.75, 0.3, hard), flow);
    this.flock.update(flow, ride.s, f, this.stage.camera, this.race.rival);
    if (sat && !this.flock.sitting) sound.cue({ type: 'flock' });

    env.time.value = now;
    env.tunnel = this.stage.world.tunnelAt(this.stage.camera.position);
    const { dusk } = epilogue;
    env.setProgress(phase === 'title' || phase === 'gate' ? START : Math.max(ride.s, dusk && lerp(FINISH, NIGHT, smoothstep(0, 1, dusk))));
    epilogue.light(env);
    const cabin = phase === 'gate' ? 1 : phase === 'ride' ? 1 - smoothstep(ROOF - 2, ROOF + 12, ride.s) : 0;
    post.exposure.value = this.iris.adapt(this.stage.camera, dt, cabin);
    this.ripples.update(flow);
    this.stage.blast.update(now);
    if (f.mode === 'crash' && !this.covered && f.modeTime > SEEN) {
      this.covered = true;
      post.lens.bury(now, f.sideSign || (f.pos.x % 2 > 1 ? 1 : -1));
    }
    post.lens.shed(dt, flow, f.mode === 'crash');
    post.rush.value = damp(post.rush.value as number, smoothstep(18, 55, f.speed) + this.eyes.thrust * 0.45, 6, dt);
    post.blur.value = Math.min(2, this.iris.held / Math.max(dt, 1e-3)) * slow * this.blur;
    spray.held = this.iris.held;
    flurry.held.value = this.iris.held;
    flurry.travel.value.copy(phase === 'title' ? EMPTY : f.vel);
    flurry.density.value = 0.14 + 0.5 * env.mood.night + 0.1 * env.mood.haze;

    const a = this.heard;
    const { position } = this.stage.camera;
    a.mode = f.mode;
    a.speed = f.speed;
    a.steer = f.bank;
    a.slip = f.rubbing ? f.sideSign : f.slip;
    a.hard = hard;
    a.load = pose.load;
    a.gap = f.sideGap;
    a.burn = this.eyes.thrust;
    a.fear = hunt.near;
    a.draft = this.race.draft;
    a.side = f.sideSign;
    a.tube = !!f.tube;
    a.tear = this.crust.tearing ? this.crust.side : 0;
    a.light = phase === 'ride' ? ride.light : world.lamps.litCount / world.lamps.count;
    a.s = phase === 'ride' ? ride.s : dusk ? NIGHT : ride.s;
    a.night = env.mood.night;
    a.slow = slow;
    a.buried = Math.max(post.lens.cake.value as number, epilogue.white * 0.85);
    a.yaw = pose.heading + this.eyes.free.yaw;
    a.x = position.x;
    a.y = position.y;
    a.z = position.z;
    sound.frame(a, dt);
    const { rival } = this.race;
    if (rival?.seen && rival.fray < 0.5) sound.ghost(rival.pose.pos.x, rival.pose.pos.y, rival.pose.pos.z, rival.state.speed, rival.state.mode);

    if (!busy) return;
    const h = this.hud;
    const { race } = this;
    h.time = phase === 'ride' ? ride.time : 0;
    const judged = part?.by ?? null;
    h.against = judged !== null ? part!.label : race.rival && ride.time > COUNTED ? versus(race.rival.bib) : null;
    h.gap = judged ?? race.gap;
    h.speed = f.speed;
    h.light = ride.light;
    h.burning = ride.burning > 0;
    h.draft = race.draft > 0.3;
    this.full = ride.light > UNUSED.light ? this.full + dt : 0;
    h.hint = this.full > UNUSED.seconds || (this.stage.save.runs < TAUGHT && ride.calls < 2 && ride.light > 0.5);
    if (phase === 'ride') ui.frame(h);
  }

  hang(dt: number) {
    const { still, stage: { ui, input, post } } = this;
    if (this.signs !== ui.signs) still.tags.write(this.signs = ui.signs!);
    const controls = input.poll(dt);
    still.step(controls, this.pose.bank, dt);
    this.ripples.update(dt);
    post.blur.value = 0;
    input.consume();
  }

  boost() {
    const { ripples, eyes, avatar, still, stage: { camera: { position } } } = this;
    ripples.send(position.x, position.y, position.z, 60, 5);
    avatar.wing.surge.value = 1;
    eyes.leave(0.2);
    still.tags.boost();
  }

  private chase(flow: number, now: number) {
    const { race: { rival }, pack, other } = this;
    pack.update(rival, this.stage.camera.position, flow, rival ? unfurl(this.ride.s + rival.ahead) : 1);
    this.burn(flow, now);
    const avatar = rival && pack.near;
    if (avatar && flow > 0) {
      other.avatar = avatar;
      other.state = rival.state;
      other.pose = rival.pose;
      other.vel = rival.vel;
      other.slip = rival.slip;
      other.snow = rival.state.mode === 'snow' ? this.stage.world.terrain.snowpack.surface(rival.pose.pos.x, rival.pose.pos.z) : 0;
      this.wake.follow(2, other, flow);
    } else if (this.trailing && !avatar) this.wake.leave(2);
    this.trailing = !!avatar;
  }

  private burn(flow: number, now: number) {
    const { race: { rival }, stage: { smoke } } = this;
    smoke.update(now);
    if (!rival?.seen || rival.fray > HIDDEN) return smoke.stop();
    if (flow > 0) smoke.leave(rival.bib, this.flare(rival), rival.vel, now, flow);
  }

  private flare(rival: Runner) {
    const at = this.spot.copy(rival.pose.pos).addScaledVector(rival.vel, -FLARE.back);
    at.y += FLARE.up;
    return at;
  }

  private hear(cue: Cue, now: number, blind: boolean, buried: boolean) {
    const { sound, ui } = this.stage;
    sound.cue(cue);
    switch (cue.type) {
      case 'call':
        this.ripples.send(cue.x, cue.y + 2, cue.z, cue.radius, 2.6 + cue.light * 3);
        this.stage.blast.send(cue, this.ride.flight.heading, now);
        if (this.ride.s > PERCH) this.flock.startle();
        this.avatar.wing.surge.value = 1;
        this.eyes.leave(0.2);
        break;
      case 'landmark':
        if (cue.mark.id === BELL) this.stage.world.props.toll();
        break;
      case 'near':
        if (blind) break;
        ui.near(cue.gap, cue.side);
        this.eyes.flinch(cue.side, saturate(1 - cue.gap / 1.5));
        break;
      case 'clip':
        this.stage.world.props.course.clip(cue.id, cue.vx, cue.vz);
        break;
      case 'burst':
        this.stage.world.props.course.burst(cue.id, cue.vx, cue.vz);
        this.eyes.knock(0.25);
        break;
      case 'bell':
        this.stage.world.props.course.ring(cue.vx, cue.vz);
        this.ripples.send(cue.x, cue.y + 2, cue.z, ANSWER.radius, ANSWER.gain);
        this.avatar.wing.surge.value = 1;
        this.eyes.knock(0.15);
        ui.say('You rang the bell', 'It fills a third of the wing', true);
        break;
      case 'trick':
        ui.say(cue.kind === 'roll' ? 'Roll' : 'Loop', cue.gain < 0.01 ? 'Boost is full' : `Boost +${Math.round(cue.gain * 100)}%`, true, 1600);
        break;
      case 'leap':
        ui.say('Over the bus', '', true);
        break;
      case 'launch':
        if (!blind && cue.grade !== 'plain') ui.boosted(cue.grade === 'perfect');
        this.avatar.wing.surge.value = cue.grade === 'perfect' ? 0.8 : 0.3;
        this.eyes.leave(cue.grade === 'perfect' ? 0.7 : 0.3);
        break;
      case 'respawn':
        if (buried) {
          ui.clear();
          ui.say('The avalanche caught you', 'You go on in front of it', false, 2200);
        }
        else this.stage.post.lens.bury(now);
        this.avatar.reset(this.pose, this.ride.flight);
        this.eyes.snap(this.pose, this.ride.flight);
        break;
      case 'ride':
        if (cue.event.type === 'brush' && cue.event.label === 'tree') this.stage.world.forest.brush(this.ride.flight, cue.event.side, now);
        this.feel(cue.event, now);
        break;
    }
  }

  private feel({ type, value, label }: RideEvent, now: number) {
    const { input, post } = this.stage;
    if (type === 'touch' || type === 'land' || type === 'heavy') {
      this.avatar.land(value, this.me.snow);
      this.eyes.impact(value);
      this.wake.land(this.ride.flight, value, this.me.snow);
      post.lens.strike(value, now);
      input.rumble(saturate(value / 16), 0.3, 90 + value * 8);
    } else if (type === 'carve') {
      this.eyes.leave(value * 0.55);
      this.avatar.wing.surge.value = value * 0.5;
      input.rumble(0.2, value * 0.5, 120);
    } else if (type === 'pop' || type === 'takeoff') this.eyes.leave(type === 'pop' ? 0.6 : saturate(value / 40));
    else if (type === 'crash') {
      this.stage.ui.clear();
      this.stage.ui.fell(thing(label, this.ride.s, this.ride.flight.wall));
      this.covered = false;
      this.wake.land(this.ride.flight, 24, this.me.snow);
      input.rumble(1, 1, 260);
    } else if (type === 'wallOn' || type === 'cableOn') this.eyes.knock(0.35);
    else if (type === 'rub') {
      this.eyes.knock(0.2 + 0.4 * value);
      input.rumble(0.35, 0.5, 110);
    }
  }
}
