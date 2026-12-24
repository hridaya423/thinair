import { readFileSync } from 'node:fs';

export function contact(first) {
  const cable = JSON.parse(readFileSync('tools/extras.json')).cables.find(c => c.id === 'street_R');
  const seat = d => cable.points.at(d - 257);
  const frames = [];
  for (let i = 0; i < 18 * 60; i++) {
    const t = i / 60, events = [];
    const f = { ...first, x: 0, y: 0, z: 0, yaw: 0, s: 2500, t, events, speed: 28, mode: 'snow', ghost: null };
    if (!i) events.push({ type: 'count', n: 0 });
    const ride = (type, side, value, label) => events.push({ type: 'ride', event: { type, side, value, label } });
    if (t < 10) {
      const u = t % 5, side = t < 5 ? -1 : 1, x = side * 2;
      const z = 16 * (Math.max(1.55 - u, 0) - Math.max(u - 3.6, 0));
      f.mode = side < 0 ? 'snow' : 'air';
      f.ghost = [x, 0, z, z ? 44 : 28, f.mode];
      if (i % 300 === 157) ride('rub', side, side < 0 ? 0.25 : 1, 'rider');
      if (i % 300 === 235) events.push({ type: 'lost', x, y: 0, z, bib: 1 });
    } else {
      const hit = t >= 14;
      const d = hit ? Math.min(159.5, 131 + (t - 14) * 29) : 135 + (t - 10) * 30;
      const chair = d < 186 ? 161 : d < 222 ? 210 : 233;
      const [x, y, z] = seat(chair);
      const across = hit ? 0 : chair === 161 ? 2.7 : -2.8;
      f.s = 2965 + d;
      f.x = x - (d - chair) * 0.99;
      f.y = y - 3.7;
      f.z = z + (d - chair) * 0.14 + across;
      f.yaw = -1.71;
      if (i === 899) ride('crash', 0, 29, 'wall');
      if (i >= 899) {
        f.mode = 'crash';
        f.buried = 1;
        f.speed = 0;
      }
    }
    frames.push(f);
  }
  return frames;
}
