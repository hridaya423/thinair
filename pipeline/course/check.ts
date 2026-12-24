import { strict as assert } from 'node:assert';
import { headless } from '../../tools/headless';
import { Flight } from '../../src/rider/flight';

const { course, ground: { field, obstacles } } = headless();
const p = course.at(3233);
const heading = course.heading(3238);
const controls = { steer: 0, pitch: 0, hold: false, pressed: false, released: false };
const rider = new Flight(field, obstacles);
for (const speed of [15, 28, 40, 56]) {
  for (const offset of [0, 2]) {
    rider.reset(p.x + Math.cos(heading) * offset, p.z + Math.sin(heading) * offset, heading, speed);
    for (let i = 0; i < 1440 / speed; i++) rider.step(1 / 120, controls);
    const strikes = rider.events.filter((e) => e.type === 'bell');
    assert.equal(strikes.length, offset === 2 ? 1 : 0, `At ${speed} m/s, ${offset} m right of centre`);
    assert.ok(!rider.events.some((e) => e.type === 'crash' || e.type === 'glance'));
  }
}

function left(start: number, offset: number, angle: number, speed: number) {
  const p = course.at(start), h = course.heading(start);
  rider.reset(p.x - Math.cos(h) * offset, p.z - Math.sin(h) * offset, h + angle, speed);
}

left(2357, 4, -0.18, 25);
let s = 2357, jumped = false;
for (let k = 0; k < 400 && s < 2400; k++) {
  const released = !jumped && s >= 2381;
  rider.step(1 / 120, { ...controls, hold: s > 2373 && s < 2381, released });
  jumped ||= released;
  s = course.project(rider.pos.x, rider.pos.z, s).s;
}
assert.ok(s >= 2400 && rider.mode === 'air' && rider.events.some((e) => e.type === 'pop'));
assert.ok(course.project(rider.pos.x, rider.pos.z, s).across < -10);
