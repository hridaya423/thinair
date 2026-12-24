import type { CSMShadowNode } from 'three/addons/csm/CSMShadowNode.js';
import * as THREE from 'three/webgpu';
import { tsl, type N } from '../core/tsl';
import type { Environment } from './env';
import { GRID, HALF } from './heightfield';
import type { Terrain } from './terrain';

const { clamp, int, ivec2, max, min, mix, smoothstep, step, texture, textureLoad, uniform, vec2, vec4 } = tsl;

export class Caster {
  private readonly depth = textureLoad(new THREE.DepthTexture(1, 1), ivec2(0), int(0));
  private readonly matrix = uniform(new THREE.Matrix4());
  private readonly span = uniform(0);

  constructor(private readonly cascade = 0, private readonly lift = 0.12) {}

  seen(world: N, sun: N): N {
    const at = this.matrix.mul(vec4(world.add(sun.mul(this.lift)), 1)).xyz;
    const xy = vec2(at.x, at.y.oneMinus());
    const inside = step(0, min(xy.x, xy.y)).mul(step(max(xy.x, xy.y), 0.999)).mul(step(0.5, this.span));
    const nearest = textureLoad(this.depth, ivec2(clamp(xy, 0, 0.999).mul(this.span)), int(0)).r;
    return mix(1, step(nearest, at.z), inside);
  }

  follow(env: Environment) {
    const { shadowNode } = env.sun.shadow as THREE.DirectionalLightShadow & { shadowNode?: CSMShadowNode };
    const shadow = shadowNode?.lights[this.cascade]?.shadow;
    if (!shadow?.map?.depthTexture) return;
    this.depth.value = shadow.map.depthTexture;
    this.matrix.value.copy(shadow.matrix);
    this.span.value = shadow.mapSize.x;
  }
}

export class Shade {
  private readonly casters: Caster[];

  constructor(private readonly env: Environment, private readonly terrain: Terrain, ...casters: Caster[]) {
    this.casters = casters.length ? casters : [new Caster(1, 0.35), new Caster(2, 0.8)];
  }

  open(p: N): N {
    const trees = texture(this.terrain.umbra.map.texture, p.xz.add(HALF).div(GRID), 0).g;
    const canopy = smoothstep(trees.sub(2), trees.add(2), p.y.add(1.2));
    return this.casters.reduce((open, caster) => open.mul(caster.seen(p, this.env.sunDir)), canopy).mul(this.terrain.sunlit(p));
  }

  follow() {
    for (const caster of this.casters) caster.follow(this.env);
  }
}
