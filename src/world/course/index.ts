import type * as THREE from 'three/webgpu';
import type { Environment } from '../env';
import { loadModels } from '../models';
import { layout } from './layout';
import { gates } from './gates';
import type { Site } from '../site';
import type { Assets } from '../world';
import { banks, type Bay } from './banks';
import { streetBell } from './bell';
import { finish, hut, loadHut } from './hut';
import { built } from './hurdles/built';
import { wild } from './hurdles/wild';

export async function loadCourse(assets: Assets) {
  const [bank, shed, models, lodge] = await Promise.all([
    assets.texture('textures/course_bank.webp', { flip: false }),
    assets.texture('textures/course_shed.webp', { flip: false, srgb: true }),
    loadModels(assets, 'models/built.glb'),
    loadHut(assets),
  ]);
  return { bank, shed, models, lodge };
}

export function buildCourse(site: Site, group: THREE.Group, race: Awaited<ReturnType<typeof loadCourse>>, env: Environment, cuts: Bay[]) {
  const walls = banks(site, group, race.bank, cuts);
  const plan = layout(site);
  const start = hut(site, group, race.lodge, env);
  built(site, group, race.models, race.shed, env);
  const { burst, resetBales } = wild(site, group, env);
  finish(group, env, plan, race.shed);
  const markers = gates(site, group, env, plan);
  const bell = streetBell(site, group, env);
  const parts: { o: THREE.Object3D; visible: boolean; culled: boolean }[] = [];
  group.traverse((o) => parts.push({ o, visible: o.visible, culled: o.frustumCulled }));
  return {
    expose(on: boolean) {
      for (const { o, visible, culled } of parts) {
        o.visible = on || visible;
        o.frustumCulled = !on && culled;
      }
    },
    start,
    clip: markers.clip,
    burst,
    resetBales,
    ring: (vx: number, vz: number) => bell?.strike(vx, vz),
    cables: plan.cables,
    update(x: number, z: number) {
      walls(x, z);
      markers.update(x, z);
      bell?.update();
    },
  };
}
