import { Vector3 } from 'three';
import { Pose } from '../src/rider/pose';
import type { Tape } from '../src/game/tape';
import { Contact, solid } from '../src/world/course/contacts';
import type { Obstacles } from '../src/world/obstacles';

const hit = new Contact(), pose = new Pose(), vel = new Vector3();
const RATE = 240;

export function entries(tape: Tape, { contacts }: Obstacles) {
  const found = [];
  let inside = false;
  for (let i = 0; i / RATE < tape.duration; i++) {
    tape.read(i / RATE, pose, vel);
    const { x, y, z } = pose.pos;
    const matter = contacts!.capsule(x, y + 0.52, z, x, y + 1.32, z, 0.22, hit, solid);
    if (matter && !inside) found.push({ t: i / RATE, x, y, z, matter, height: hit.y - y });
    inside = !!matter;
  }
  return found;
}
