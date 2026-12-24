import * as THREE from 'three/webgpu';
import { mulberry } from '../core/math';
import { shared, tsl } from '../core/tsl';
import { Course } from '../game/course';
import { buildCourse, loadCourse } from './course';
import { cabinBody, cabinMaterial, cabinPanes, paneMaterial } from './cabin';
import type { Bay } from './course/banks';
import { STREET_SCALE } from './course/layout';
import { furnish, landmarks, lanterns } from './dressing';
import type { Environment } from './env';
import type { Ground, VillageData } from './ground';
import { GRID, HALF, type WorldMeta } from './heightfield';
import type { Lamps } from './lamps';
import { buildCableCar, buildLift } from './lift';
import { loadNodes } from './models';
import { LEAN, mergeProp, propMaterial, ropes } from './propmesh';
import { reachOf, Scatter, type ScatterView } from './scatter';
import { buildPieces, loadPieces } from './setpieces';
import { NEVER, Site, type Item } from './site';
import type { Terrain } from './terrain';
import type { Assets } from './world';


const FAMILIES = {
  wind: { names: ['lift_chair', 'lift_chair19'], ranges: [60, 800] },
  wheel: { names: ['lift_return'], ranges: [360] },
  cars: { names: ['street_cabin', 'cablecar_cabin'], ranges: [90, 2600] },
  panes: { names: ['street_cabin', 'cablecar_cabin'], ranges: [500] },
  big: { names: ['lift_pylon', 'cablecar_pylon', 'lift_station'], ranges: [170, 2600] },
  groomer: { names: ['groomer'], ranges: [100, 900] },
  small: { names: ['lantern_post', 'piste_pole', 'bench_snow', 'signpost', 'woodpile', 'sled', 'skis_in_snow', 'snow_cannon', 'sleigh'], ranges: [300] },
};
const UNSHADOWED = new Set(['sled', 'skis_in_snow', 'signpost', 'cablecar_cabin', 'street_cabin', 'cablecar_pylon']);

export type Props = ReturnType<typeof buildProps>;

function parkGroomer(site: Site, item: Item, lamps: THREE.Vector3[], lods: THREE.BufferGeometry[][]) {
  const { x, z, yaw } = item;
  if (site.lineDistance(x, z) > 35) return 0;
  const c = Math.cos(yaw), s = Math.sin(yaw);
  const ground = (u: number, v: number) => site.field.height(x + u * c + v * s, z - u * s + v * c);
  const normal = new THREE.Vector3((ground(-2, 0) - ground(2, 0)) / 4, 1, (ground(0, -2) - ground(0, 2)) / 4);
  if (normal.lengthSq() < 1.0025) return 0;
  const tilt = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), normal.normalize());
  if (item.seed) {
    const first = site.seeds.indexOf(item.seed);
    lamps.forEach((lamp, i) => Object.assign(site.seeds[first + i], site.world(item, lamp.clone().applyQuaternion(tilt))));
  }
  return lods.push(lods[0].map((g) => g.clone().applyQuaternion(tilt))) - 1;
}

export async function loadProps(assets: Assets) {
  const [nodes, pieces, race] = await Promise.all([loadNodes(assets, 'models/props.glb'), loadPieces(assets), loadCourse(assets)]);
  return { nodes, pieces, race };
}

export function buildProps(
  { nodes, pieces, race }: Awaited<ReturnType<typeof loadProps>>, snow: THREE.DataArrayTexture, meta: WorldMeta, terrain: Terrain, env: Environment,
  { field, obstacles }: Ground, village: VillageData, kitItems: Float32Array, cuts: Bay[],
) {
  const site = new Site(field, obstacles, terrain, new Course(meta.line));
  const random = mulberry(1964);
  const group = new THREE.Group();

  const shapes = new Map<string, ReturnType<typeof mergeProp>[]>();
  const panes: THREE.BufferGeometry[][] = [];
  for (const { names, ranges } of Object.values(FAMILIES)) {
    for (const name of names) {
      if (shapes.has(name)) continue;
      const source = name === 'street_cabin' ? 'cablecar_cabin' : name;
      const lods = [mergeProp(nodes.get(source)!)];
      if (ranges.length > 1) lods.push(nodes.has(`${source}_lod1`) ? mergeProp(nodes.get(`${source}_lod1`)!) : lods[0]);
      if (source === 'cablecar_cabin') {
        const stretch = name === source ? 1 : STREET_SCALE;
        [true, false].forEach((near, i) => { lods[i] = { ...lods[0], geometry: cabinBody(near, stretch) }; });
        panes.push([cabinPanes(stretch)]);
      }
      shapes.set(name, lods);
      site.lampPoints.set(name, lods[0].lamps);
    }
  }

  const set = buildPieces(site, pieces, group);
  const lift = buildLift(site);
  const car = buildCableCar(site, set.dock);
  const course = buildCourse(site, group, race, env, cuts);
  lanterns(site, meta.line);
  const lone = site.beside(4130, 34);
  const lastPost = site.put('lantern_post', lone.x, field.height(lone.x, lone.z), lone.z, 1.2);
  site.post(lone.x, lone.z, lastPost.y, 3.1, 0.12);
  site.lamps(lastPost, 0.4);
  const { data, width } = terrain.ground.image as { data: Uint8Array; width: number };
  const cell = GRID / width;
  const mask = (x: number, z: number, channel: number) => data[(Math.floor((z + HALF) / cell) * width + Math.floor((x + HALF) / cell)) * 4 + channel] / 255;
  furnish(site, village, kitItems, mask, random);

  const cables = [...lift.ropes, ...car.ropes, ...course.cables];
  for (const c of cables) obstacles.addCable(c);
  group.add(ropes(cables, terrain));

  const past = shared(1 / 60);
  const { atlas } = shapes.get('lantern_post')![0];
  const scatters = Object.entries(FAMILIES).map(([family, { names, ranges }]) => {
    const list = site.items.filter((i) => names.includes(i.name));
    const lods = family === 'panes' ? panes : names.map((n) => shapes.get(n)!.map((l) => l.geometry));
    const items = { place: new Float32Array(list.length * 4), extra: new Float32Array(list.length * 4), kind: new Uint8Array(list.length) };
    const crooked = family === 'small';
    list.forEach((it, i) => {
      if (crooked && it.seed) {
        const first = site.seeds.indexOf(it.seed);
        shapes.get(it.name)![0].lamps.forEach((lamp, k) => {
          site.seeds[first + k].x += Math.sin(it.x * 7.3) * lamp.y * LEAN;
          site.seeds[first + k].z += Math.cos(it.z * 5.13) * lamp.y * LEAN;
        });
      }
      items.place.set([it.x, it.y, it.z, it.yaw], i * 4);
      items.extra.set([it.phase, it.sway, it.lit, family === 'cars' || family === 'panes' ? it.slope : it.scale], i * 4);
      items.kind[i] = family === 'groomer' ? parkGroomer(site, it, shapes.get(it.name)![0].lamps, lods) : names.indexOf(it.name);
    });
    const material = family === 'cars' ? cabinMaterial(snow, env, terrain, past) : family === 'panes' ? paneMaterial(env, terrain, past) as unknown as THREE.MeshStandardNodeMaterial
      : propMaterial(atlas, snow, env, terrain, family === 'wind' ? past : null, family === 'groomer', crooked, family === 'big');
    if (family === 'groomer') {
      const tag = tsl.varying(tsl.attribute('tag', 'float'));
      const glass = tag.sub(4).abs().lessThan(0.5);
      const h = tsl.varying(tsl.positionGeometry.y);
      const grit = tsl.texture(env.noise, tsl.positionWorld.xz.add(tsl.positionWorld.y.mul(0.37)).mul(1.7)).rg;
      const dirt = tsl.smoothstep(1.46, 0.32, h.add(grit.r.sub(0.5).mul(0.76))).mul(grit.g).mul(tag.lessThan(0.5).select(0.54, 0));
      const pane = tsl.varying(tsl.positionGeometry);
      const streaks = tsl.texture(env.noise, tsl.vec2(pane.x.add(pane.z).mul(1.9), h.mul(0.26))).r;
      const arc = tsl.length(tsl.vec2(pane.x.abs().sub(0.82), h.sub(1.63)));
      const rim = tsl.smoothstep(0.98, 1.06, arc).max(tsl.smoothstep(1.91, 1.69, h));
      const film = tsl.smoothstep(0.34, 0.81, streaks.mul(0.63).add(grit.g.mul(0.37))).mul(rim.mul(0.69).add(0.13));
      material.roughnessNode = glass.select(film.mul(0.52).add(0.16), material.roughnessNode);
      material.colorNode = tsl.mix(material.colorNode, tsl.vec4(0.092, 0.058, 0.031, 1), dirt);
      material.colorNode = tsl.mix(material.colorNode, tsl.vec4(0.28, 0.215, 0.146, 1), glass.select(film.mul(0.5), 0));
    }
    const sizes = lods.map(reachOf);
    const reach = Float32Array.from(items.kind, (kind, i) => {
      const { phase, sway, scale } = list[i];
      const radius = sizes[kind];
      // Include the gondola pivot, pylon lean and cloth displacement.
      if (family === 'cars' || family === 'panes') return radius + 0.65;
      const height = radius * Math.max(1, Math.abs(scale));
      if (family === 'big') return height + Math.SQRT2 * (height + Math.abs(phase)) * Math.abs(sway) + 0.05;
      return height * 1.13 + 0.05;
    });
    const scatter = new Scatter({ ...items, reach }, lods, material, ranges, [1024, 1024]);
    scatter.group.children.forEach((mesh, i) => {
      const name = family === 'groomer' ? family : names[Math.floor(i / ranges.length)];
      if (UNSHADOWED.has(name) || i % ranges.length) mesh.castShadow = false;
    });
    group.add(scatter.group);
    return { scatter, items, list };
  });

  const wind = scatters.find((s) => s.list.includes(lift.parked[0]))!;
  const parked = lift.parked.map((item) => ({ item, index: wind.list.indexOf(item) * 4 + 1, wake: 0 }));
  const lit = scatters.flatMap((s) => s.list.map((item, i) => ({ item, i, owner: s, index: -1 })).filter((l) => l.item.seed));
  const lods = Object.values(set.places).filter((o) => (o as THREE.LOD).isLOD) as THREE.LOD[];
  let exposed = false;
  const reveal = (on: boolean) => {
    exposed = on;
    course.expose(on);
    for (const lod of lods) {
      lod.autoUpdate = !on;
      lod.traverse((o) => {
        o.frustumCulled = !on;
        if (on) o.visible = true;
      });
    }
  };
  const bells: THREE.Object3D[] = [];
  set.places.chapel.traverse((o) => o.name.startsWith('bell') && bells.push(o));
  let tolled = -1e3;
  let lamps: Lamps | null = null;
  let last = 0;
  const lastMark = lastPost.seed!;

  return {
    group, course,
    seeds: site.seeds,
    landmarks: landmarks(site, village, set.places, lift.chair19, car.gorgeCabin, new THREE.Vector3(lastMark.x, lastMark.y, lastMark.z)),
    expose() {
      for (const s of scatters) s.scatter.expose();
      reveal(true);
    },
    bind(target: Lamps) {
      lamps = target;
      target.shelter(terrain);
      const index = new Map(target.seeds.map((s, i) => [s, i]));
      for (const l of lit) l.index = index.get(l.item.seed!) ?? -1;
      const always = index.get(lastMark);
      if (always !== undefined) target.light(always, 0);
    },
    toll() {
      tolled = last;
    },
    update(x: number, z: number, time: number, view: ScatterView) {
      if (exposed) reveal(false);
      course.update(x, z);
      const rung = time - tolled;
      for (const b of bells) b.rotation.z = Math.sin(rung * 3.1) * 0.75 * Math.exp(-rung * 0.16);
      past.value = Math.min(Math.max(time - last, 0), 0.05);
      for (const chair of parked) {
        const { item, index } = chair;
        const distance = (item.x - x) ** 2 + (item.z - z) ** 2;
        if (distance > 36 && !chair.wake) continue;
        const impulse = Math.max(0, 1 - distance / 36);
        chair.wake = time < last ? 0 : Math.max(impulse, chair.wake * Math.exp(-past.value * 1.9));
        if (chair.wake < 0.01) chair.wake = 0;
        wind.items.extra[index] = item.sway + chair.wake * 0.045;
        wind.scatter.centre.set(1e6, 1e6);
      }
      last = time;
      if (lamps) {
        for (const l of lit) {
          if (l.index < 0 || l.owner.items.extra[l.i * 4 + 2] < NEVER || !lamps.isLit(l.index)) continue;
          l.owner.items.extra[l.i * 4 + 2] = lamps.litAt[l.index];
          l.owner.scatter.centre.set(1e6, 1e6);
        }
      }
      for (const s of scatters) s.scatter.update(x, z, 6, view);
    },
  };
}
