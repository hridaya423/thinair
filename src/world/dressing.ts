import * as THREE from 'three/webgpu';
import { BELL, CHAIR, type Landmark } from '../game/ride';
import type { VillageData } from './ground';
import type { WorldMeta } from './heightfield';
import type { Item, Site } from './site';
import { half, wall } from './track';
import { thaw } from './thaw';

export function lanterns(site: Site, line: WorldMeta['line']) {
  let n = 0;
  for (let i = 48; i < line.length - 32; i += 36) {
    const s = site.course.points[i].s;
    if (s < 1868 || s > 4400) continue;
    const first = n++ % 2 ? -1 : 1;
    const offset = [2, -2, 4, -4].map((o) => (half(s) + Math.abs(o)) * Math.sign(o) * first).find((o) => {
      const p = site.beside(s, o);
      return wall(s, Math.sign(o)) < 0.5 && site.slope(p.x, p.z) < 35 && site.free(p.x, p.z, half(s) + 1, 1);
    });
    if (offset === undefined) continue;
    const p = site.beside(s, offset);
    const item = site.put('lantern_post', p.x, site.field.height(p.x, p.z), p.z, -p.heading + (offset > 0 ? Math.PI : 0));
    site.post(p.x, p.z, item.y, 3.1, 0.12);
    site.lamps(item, 0.36);
  }
}

export function furnish(site: Site, village: VillageData, kit: Float32Array, mask: (x: number, z: number, c: number) => number, random: () => number) {
  thaw(site);
  const { field, course } = site;
  const stand = (name: string, x: number, z: number, yaw: number, sink = 0, more: Partial<Item> = {}) => {
    const item = site.put(name, x, field.height(x, z) - sink, z, yaw, more);
    site.lamps(item, name === 'groomer' ? 0.105 : 0.3);
    return item;
  };
  const spot = (s: number, offset: number, clear: number, flat: number, line = 5.5) => {
    for (let k = 0; k < 60; k++) {
      const p = site.beside(s + ((k % 5) - 2) * 6, offset + Math.sign(offset) * Math.floor(k / 5) * 1.6);
      if (site.slope(p.x, p.z) <= flat && site.free(p.x, p.z, Math.max(line, half(s) + clear + 1.8), clear)) return p;
    }
    return null;
  };
  const put = (name: string, s: number, offset: number, turn: number, clear: number, flat: number, sink = 0) => {
    const p = spot(s, offset, clear, flat);
    return p && stand(name, p.x, p.z, -p.heading + turn, sink);
  };

  for (const [s, offset, turn] of [[560, 14, 0.4], [2610, -15, 2.5], [4560, 23, Math.PI - 1.2]]) {
    const g = put('groomer', Math.min(s, course.length - 20), offset, turn, 3.6, 16, 0.08);
    if (!g) continue;
    site.box(g.x, g.z, g.yaw, 2.4, 3.3, g.y - 0.5, g.y + 2.6);
  }
  for (const [s, offset] of [[2885, 9], [3010, -9]]) {
    const sleigh = put('sleigh', s, offset, 0.15 * Math.sign(offset), 1.8, 14, 0.04);
    if (sleigh) site.box(sleigh.x, sleigh.z, sleigh.yaw, 0.8, 1.6, sleigh.y - 0.5, sleigh.y + 1.2);
  }
  for (const [s, offset] of [[320, 12], [1868, -10], [2700, 9], [3420, -11], [4470, 11]]) {
    const sign = put('signpost', s, offset, offset > 0 ? 0.5 : -0.5, 1.2, 35, 0.05);
    if (sign) site.post(sign.x, sign.z, sign.y, 2.4, 0.1);
  }
  for (let s = 760, k = 0; s < 2650; s += 135, k++) {
    const offset = k % 2 ? 17 : -17;
    const gun = put('snow_cannon', s, offset, offset > 0 ? Math.PI / 2 : -Math.PI / 2, 2, 24, 0.12);
    if (gun) site.post(gun.x, gun.z, gun.y, 2.8, 0.6);
  }

  for (let s = 200; s < 1840; s += 25) {
    for (const side of [-1, 1]) {
      let width = 6;
      while (width < 24) {
        const p = site.beside(s, side * (width + 2));
        if (mask(p.x, p.z, 1) < 0.5) break;
        width += 1;
      }
      const p = site.beside(s, side * Math.min(width, 16));
      if (mask(p.x, p.z, 1) < 0.3 || !site.free(p.x, p.z, 5.5, 0.8)) continue;
      stand('piste_pole', p.x, p.z, -p.heading, 0.05);
    }
  }

  const doors: number[] = [];
  for (const name of ['entrance', 'shopfront', 'bakery', 'garage']) {
    const m = village.modules[name];
    if (m) for (let i = m.offset; i < m.offset + m.count; i++) doors.push(i);
  }
  const dressing = ['bench_snow', 'woodpile', 'bench_snow', 'sled', 'skis_in_snow', 'woodpile'];
  let used = 0;
  for (const i of doors) {
    const [x, y, z, yaw] = kit.subarray(i * 8, i * 8 + 4);
    const ox = Math.sin(yaw);
    const oz = Math.cos(yaw);
    const name = dressing[used % dressing.length];
    const along = random() < 0.5 ? -2.3 : 2.3;
    const px = x + ox * 0.62 + oz * along;
    const pz = z + oz * 0.62 - ox * along;
    if (Math.abs(field.height(px, pz) - y) > 0.9 || site.lineDistance(px, pz) > 130 || !site.free(px, pz, 12, 0.45)) continue;
    used++;
    const item = stand(name, px, pz, yaw + Math.PI, 0.05, {});
    if (name === 'woodpile') site.box(px, pz, item.yaw, 1.15, 0.3, item.y - 0.5, item.y + 1.15);
  }
  const { offset: first, count } = village.modules.entrance;
  for (let i = first; i < first + count; i++) {
    const [x, , z, yaw, , , , seed] = kit.subarray(i * 8, i * 8 + 8);
    const ahead = 1.5 + seed * 1.6, along = seed * 40 % 1 < 0.5 ? -2.7 : 2.7;
    const px = x + Math.sin(yaw) * ahead + Math.cos(yaw) * along, pz = z + Math.cos(yaw) * ahead - Math.sin(yaw) * along;
    if (site.lineDistance(px, pz) < 60 && site.slope(px, pz) < 16 && site.free(px, pz, 12, 0.6)) stand(seed < 0.45 ? 'sled' : 'skis_in_snow', px, pz, yaw + seed * 9, 0.05);
  }
  for (const [s, offset] of [[318, -10], [322, -12], [4490, -10], [2690, -9]]) put('skis_in_snow', s, offset, random() * 6, 1.2, 35, 0.08);
  for (const [s, offset] of [[330, 11], [2850, -9], [4500, 12]]) put('bench_snow', s, offset, offset > 0 ? Math.PI / 2 : -Math.PI / 2, 1.2, 20, 0.08);
  for (const [s, offset] of [[2760, 9], [3150, -10], [4485, -13]]) put('sled', s, offset, random() * 6, 1, 20, 0.04);
  const garage = village.modules.garage;
  const yards: Item[] = [];
  for (let i = garage.offset; i < garage.offset + garage.count; i++) {
    const [x, y, z, yaw] = kit.subarray(i * 8, i * 8 + 4);
    const u = x + Math.sin(yaw) * 7.8;
    const v = z + Math.cos(yaw) * 7.8;
    if (Math.abs(field.height(u, v) - y) > 1.2 || site.slope(u, v) > 6 || !site.free(u, v, 29, 4.6)) continue;
    if (yards.some((p) => Math.hypot(p.x - u, p.z - v) < 95)) continue;
    let clear = true;
    site.obstacles.forPosts(u, v, 5, () => { clear = false; });
    if (clear) yards.push(site.put('groomer', u, field.height(u, v) - 0.14, v, yaw + Math.sin(x) * 0.19));
  }
}

export function landmarks(site: Site, village: VillageData, places: Record<string, THREE.Object3D>, chair19: THREE.Vector3, cabin: THREE.Vector3, last: THREE.Vector3) {
  const { field } = site;
  const centre = (b: VillageData['buildings'][number], y: number) => {
    const x = b.footprint.reduce((a, p) => a + p[0], 0) / b.footprint.length;
    const z = b.footprint.reduce((a, p) => a + p[1], 0) / b.footprint.length;
    return new THREE.Vector3(x, y, z);
  };
  const spot = (name: string, x: number, z: number, up: number) => {
    const o = places[name];
    return o ? o.position.clone().setY(o.position.y + up) : new THREE.Vector3(x, field.height(x, z) + up, z);
  };
  const bakery = village.buildings.find((b) => b.name === 'bakery')!;
  const tower = village.buildings.filter((b) => b.name === 'drum_towers').sort((a, b) => b.top - a.top)[0];
  const school = village.buildings.reduce((a, b) => (centre(b, 0).distanceTo(new THREE.Vector3(455, 0, -965)) < centre(a, 0).distanceTo(new THREE.Vector3(455, 0, -965)) ? b : a));
  const mark = (id: string, p: THREE.Vector3, reach: number): Landmark => ({ id, x: p.x, y: p.y, z: p.z, reach });
  const bell = places.chapel ? places.chapel.localToWorld(new THREE.Vector3(0, 17.8, -12.1)) : spot('chapel', 484, -930, 14);
  return [
    mark('t01', spot('refuge', 1085, 1475, 2), 12),
    mark(CHAIR, chair19, 8),
    mark('t03', new THREE.Vector3(1250, field.height(1250, -200) + 1, -200), 210),
    mark('t04', centre(bakery, bakery.base + 1.5), 14),
    mark(BELL, bell, 14),
    mark('t06', new THREE.Vector3(990.5, field.height(990.5, -624) + 3, -624), 4),
    mark('t07', centre(tower, tower.base + (tower.top - tower.base) * 0.85), 22),
    mark('t08', spot('footbridge', 365, -966, 9.5), 6),
    mark('t09', centre(school, school.base + 2), 10),
    mark('t10', centre(bakery, bakery.top + 0.5), 8),
    mark('t11', cabin, 40),
    mark('t12', last, 14),
  ];
}
