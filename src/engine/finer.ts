import * as THREE from 'three/webgpu';
import { shared, tsl, type N } from '../core/tsl';

const lift = shared(0);
const spread = shared(1);
const node = (THREE as N).TextureNode.prototype;
const { setup, generateSnippet } = node;

node.setup = function (builder: N) {
  setup.call(this, builder);
  const { value, sampler } = this;
  const read = builder.getNodeProperties(this);
  if (!sampler || !(value.generateMipmaps || value.mipmaps?.length) || read.levelNode || read.gatherNode || read.compareNode || read.compareStepNode) return;
  if (read.gradNodeX) {
    read.gradNodeX = read.gradNodeX.mul(spread);
    read.gradNodeY = read.gradNodeY.mul(spread);
  } else read.biasNode = read.biasNode ? read.biasNode.add(lift) : lift;
};

node.generateSnippet = function (builder: N, property: string, at: string, level: string | null, bias: string | null, ...rest: unknown[]) {
  return generateSnippet.call(this, builder, property, at, level, builder.shaderStage === 'fragment' ? bias : null, ...rest);
};

const surface = (THREE as N).MeshStandardNodeMaterial.prototype;
const { setupVariants } = surface;

surface.setupVariants = function (builder: N) {
  setupVariants.call(this, builder);
  if (!this.normalNode && !this.normalMap) return;
  const [x, y] = [tsl.dFdx(tsl.normalView), tsl.dFdy(tsl.normalView)];
  const { roughness } = tsl;
  roughness.assign(roughness.pow(4).add(tsl.dot(x, x).add(tsl.dot(y, y)).mul(0.5).min(0.18)).pow(0.25));
};

export function finer(scale: number) {
  spread.value = scale;
  lift.value = Math.log2(scale);
}
