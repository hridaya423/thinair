import { CSMShadowNode } from 'three/addons/csm/CSMShadowNode.js';
import type { NodeBuilder } from 'three/webgpu';
import { tsl, type N } from '../core/tsl';
import { shelter } from './parasol';
import type { Environment } from './env';

export class Cascades extends CSMShadowNode {
  constructor(private readonly env: Environment, ...rest: ConstructorParameters<typeof CSMShadowNode>) {
    super(...rest);
  }

  setup(builder: NodeBuilder) {
    const shadow = tsl.smoothstep(0.15, 0.85, (super.setup as (builder: NodeBuilder) => N).call(this, builder)).mul(shelter(tsl.positionWorld, this.env.sunDir));
    const { sunlightNode } = builder.material as N;
    return (sunlightNode ? sunlightNode(shadow) : shadow).mul(this.env.highCloud.sun(tsl.positionWorld));
  }
}
