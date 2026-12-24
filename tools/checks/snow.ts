import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { inflateSync } from 'node:zlib';
import { DataUtils, Vector3 } from 'three';
import { Wake, type Skier } from '../../src/game/wake';
import { Pose } from '../../src/rider/pose';
import { HALF } from '../../src/world/heightfield';
import { hardness, packSnow, Snowpack } from '../../src/world/snowpack';
import type { Spray } from '../../src/world/spray';
import type { Tracks } from '../../src/world/tracks';
import { check } from './base';

check('wind deposition preserves the snow budget across the mountain', () => {
  const field = inflateSync(readFileSync('public/data/snow_load.bin'));
  assert.equal(field.length, HALF * HALF);
  let sum = 0, max = 0, bare = 0;
  for (const sample of field) {
    sum += sample;
    if (sample > max) max = sample;
    if (!sample) bare++;
  }
  assert.ok(max <= 63 && max > 32 && bare > 0);
  // Six-bit quantisation clips a few exceptionally deep hollows.
  assert.ok(Math.abs(sum / field.length / 16 - 1) < 0.02);
});

function patch() {
  const data = new Uint8Array(4 * 4 * 4 * 3);
  for (let i = 3; i < 64; i += 4) data[i] = 255;
  const line = new Uint16Array([0, DataUtils.toHalfFloat(12), 0, 1]);
  const snow = new Snowpack({ data, width: 4 }, { data: line, width: 1, height: 1 });
  return { data, snow, line };
}

check('the ski, spruce and shader agree on depth and leave neighbouring channels intact', () => {
  const { data, snow } = patch();
  const before = data.slice();
  const deposits = Uint8Array.from({ length: 16 }, (_, i) => i);
  packSnow(data, 4, deposits);
  for (let i = 0; i < data.length; i++) {
    const sample = Math.floor(i / 4) - deposits.length;
    if (sample >= 0 && sample < deposits.length && i % 4 === 2) {
      assert.equal(data[i], deposits[sample] * 4);
    } else assert.equal(data[i], before[i]);
  }
  assert.equal(snow.depth(-HALF, -HALF), 0);
  assert.equal(snow.depth(HALF + 4, -HALF), 3 / 16);
  assert.equal(snow.depth(-HALF, HALF), 12 / 16);
  assert.equal(snow.depth(HALF, HALF), 15 / 16);
  assert.equal(snow.depth(0, 0), 7.5 / 16);
  assert.equal(snow.crown(0, 0), snow.depth(0, 0));
  for (const missing of [null, new Uint8Array(3)]) {
    packSnow(data, 4, missing);
    assert.equal(snow.depth(0, 0), 1);
    assert.equal(snow.crown(0, 0), 1);
  }
});

check('a scraped run, a loaded piste, wild powder and ice give distinct feedback', () => {
  const { data, snow, line } = patch();
  packSnow(data, 4, new Uint8Array(16));
  const scraped = snow.surface(0, 0);
  packSnow(data, 4, new Uint8Array(16).fill(40));
  const packed = snow.surface(0, 0);
  line[3] = 0;
  const loose = snow.surface(0, 0);
  data[64 + 10 * 4 + 1] = 255;
  const ice = snow.surface(0, 0);
  assert.ok(ice === -1 && scraped > 0 && scraped < packed && packed < loose && loose <= 1);
  assert.ok(hardness(ice) > hardness(scraped) && hardness(scraped) > hardness(packed) && hardness(packed) > hardness(loose));
});

check('on a cross slope only the planted foot leaves a groove and throws snow', () => {
  const depths = [0, 0], pressure = [0, 0];
  const tracks = {
    press(i: number, _x: number, _z: number, _width: number, depth: number) { depths[i] = depth; },
    lift(i: number) { depths[i] = 0; },
    reset() { depths.fill(0); },
  } as unknown as Tracks;
  const spray = {
    cut(i: number, _heading: number, force: number) { pressure[i] = force; },
    close(i: number) { pressure[i] = 0; },
    emit() {},
    reset() { pressure.fill(0); },
  } as unknown as Spray;
  const wake = new Wake(tracks, spray);
  const pose = new Pose();
  pose.bank = 0.62;
  pose.load = 2.3;
  const n = new Vector3(0.6, 0.8, 0);
  let raised = false;
  const me = {
    pose, slip: -0.08, vel: new Vector3(0, 0, -30), snow: 0.2,
    state: { normal: n, mode: 'snow', speed: 30 },
    avatar: {
      group: { position: new Vector3() }, brake: 0,
      ski(i: number, out: Vector3) {
        return out.set(0.16, -0.12, 0).multiplyScalar(i ? 1 : -1).addScaledVector(n, i && raised ? 0.16 : 0.02);
      },
    },
  } as unknown as Skier;
  wake.follow(0, me, 1 / 60);
  assert.ok(depths[0] > depths[1] && depths[1] > 0);
  raised = true;
  wake.follow(0, me, 1 / 60);
  assert.ok(pressure[0] > 0 && depths[0] > 0);
  assert.equal(pressure[1], 0);
  assert.equal(depths[1], 0);
  me.state.mode = 'air';
  wake.follow(0, me, 1 / 60);
  assert.deepEqual(pressure, [0, 0]);
  assert.deepEqual(depths, [0, 0]);
  wake.clear();
  me.state.mode = 'snow';
  raised = false;
  wake.follow(0, me, 1 / 60);
  assert.ok(pressure.every(v => v > 0) && depths.every(v => v > 0));
});
