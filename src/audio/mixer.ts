import { filter, Loop, node, Speeds } from './graph';
import { Space } from './space';
import { Spot } from './spot';

export const OPEN_EARS = 20000;
const SHOUT = 14;
const STATION = { x: 988, y: 1968.6, z: -325 };

export function createMixer(ctx: BaseAudioContext) {
  const out = node(ctx, 1, ctx.destination);
  const ceiling = ctx.createWaveShaper();
  const curve = new Float32Array(4097);
  for (let i = 0; i < curve.length; i++) {
    const x = i / 2048 - 1;
    const m = Math.abs(x);
    curve[i] = Math.sign(x) * (m < 0.5 ? m : 0.5 + 0.28 * Math.tanh((m - 0.5) / 0.28));
  }
  ceiling.curve = curve;
  ceiling.connect(out);
  ceiling.oversample = '2x';
  const trim = node(ctx, 0.9, ceiling);
  const comp = ctx.createDynamicsCompressor();
  comp.threshold.value = -14;
  comp.knee.value = 8;
  comp.ratio.value = 3;
  comp.attack.value = 0.008;
  comp.release.value = 0.2;
  comp.connect(trim);
  const muffled = filter(ctx, 'lowpass', OPEN_EARS, comp);
  const master = node(ctx, 1, filter(ctx, 'highpass', 39, muffled, 0.1));
  const ears = filter(ctx, 'lowpass', OPEN_EARS, master);
  const buses = { master, music: node(ctx, 1, master), effects: node(ctx, 1, ears) };
  const world = node(ctx, 1, buses.effects);
  const fx = node(ctx, 1, world);
  const snowTone = filter(ctx, 'highshelf', 3450, fx);
  const gate = node(ctx, 0, snowTone);
  const loose = filter(ctx, 'lowpass', 1550, fx, 0.45);
  const ambience = node(ctx, 1, world);
  const birds = node(ctx, 0.5, filter(ctx, 'lowpass', 3400, fx));
  const breeze = node(ctx, 1, ambience);
  const crust = node(ctx, 0, filter(ctx, 'highpass', 610, world));
  const countdown = filter(ctx, 'lowpass', 3400, buses.effects);
  const creak = filter(ctx, 'lowpass', 1250, buses.effects);
  const reflections = node(ctx, 1, world);
  const far = filter(ctx, 'lowpass', 3600, ambience, 0.5);
  const send = ctx.createGain();
  fx.connect(send);
  const scene = node(ctx, 1, ambience);
  scene.connect(send);
  const loud = node(ctx, 1, fx);
  loud.connect(node(ctx, SHOUT, send));
  const space = new Space(ctx, send, reflections);
  const rival = new Spot(ctx, scene);
  const lift = new Spot(ctx, scene);
  Object.assign(lift.at, STATION);
  const echoPan = ctx.createStereoPanner();
  const echoGain = node(ctx, 0, reflections);
  echoPan.connect(echoGain);
  const echo = ctx.createDelay(0.1);
  echo.connect(filter(ctx, 'lowpass', 4500, echoPan));
  fx.connect(echo);
  ambience.connect(echo);
  const bounce = node(ctx, 0, reflections);
  const passers = [new Spot(ctx, bounce), new Spot(ctx, bounce)] as const;
  const bounceTone = ctx.createBiquadFilter();
  bounceTone.frequency.value = 2400;
  bounceTone.Q.value = 0.7;
  const passing = passers.map(spot => node(ctx, 0, spot.input));
  for (const side of passing) bounceTone.connect(side);
  const reflection = ctx.createDelay(0.05);
  breeze.connect(reflection);
  reflection.connect(bounceTone);
  const body = filter(ctx, 'lowpass', 210, fx);
  const score = node(ctx, 0.61, buses.music);
  return {
    muter: out, muffled, ears, buses, world, fx, snowTone,
    gate, loose, ambience, birds, breeze, crust, countdown,
    creak, reflections, far, scene, loud, space, rival, lift, echoPan, echoGain,
    echo, bounce, passers, passing, bounceTone, reflection, body,
    score,
  };
}

export type Mixer = ReturnType<typeof createMixer>;

export function createLoops(ctx: BaseAudioContext, mixer: Mixer, buffers: Record<string, AudioBuffer>) {
  const blank = ctx.createBuffer(1, 128, ctx.sampleRate);
  const loop = (name: string, to: AudioNode, from?: number) =>
    new Loop(ctx, buffers[name] ?? blank, to, from);
  const speeds = (name: string, top = false) => new Speeds(ctx, top
    ? [buffers.stream, buffers.stream100, buffers.stream160, buffers.blast].map(b => b ?? blank)
    : [name, name + '80', name + '120', name + '160'].map(key => buffers[key] ?? blank),
    top ? mixer.breeze : mixer.gate, top);
  const loops = {
    track: speeds('track'), powder: speeds('ski_powder'), plume: speeds('plume'),
    ice: speeds('ice_glide'), steel: speeds('steel'), edge: speeds('rail'),
    skid: loop('skid', mixer.gate), split: loop('skid', mixer.crust),
    cable: loop('pulley', mixer.gate), wood: loop('ski_wood', mixer.gate),
    plank: loop('plank', mixer.gate, 0.32), wake: loop('fabric_flutter', mixer.rival.input, 0.57),
    helmet: loop('helmet', mixer.breeze), stream: speeds('stream', true),
    cloth: loop('fabric_flutter', mixer.scene),
    ghost: loop('rail', mixer.rival.input), tow: loop('fabric_flutter', mixer.rival.input),
    quake: loop('wind_low', mixer.fx), slideL: loop('slide', mixer.fx, 0), slideR: loop('slide', mixer.fx, 0.46),
    lines: loop('rigging', mixer.scene), tube: loop('tunnel_air', mixer.scene),
    lift: loop('gondola', mixer.lift.input), cloud: loop('cloud_hush', mixer.ambience),
    forest: loop('forest_night', mixer.far), village: loop('village', mixer.far),
    hut: loop('hut', mixer.far), street: loop('street', mixer.scene), shore: loop('shore', mixer.scene),
  };
  loops.slideL.pan.pan.value = -0.8;
  loops.slideR.pan.pan.value = 0.8;
  return loops;
}
