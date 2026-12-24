import * as THREE from 'three/webgpu';
import { tsl, type N } from '../core/tsl';

const { clamp, dot, float, Fn, If, int, ivec2, length, Loop, min, mix, rtt, screenSize, select, smoothstep, uv, vec2, vec3, vec4 } = tsl;

const TILE = 64;
const CELLS = 5;
const TAPS = 4;
const REACH = 0.025;
const PAIRS = 10;
const EDGE = 9;

const tiled = (node: N, per = 1, type: THREE.TextureDataType = THREE.HalfFloatType) => rtt(node, null, null, {
  type, depthBuffer: false, resolutionScale: per / TILE, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter,
});

const faster = (a: N, b: N) => select(dot(b, b).greaterThan(dot(a, a)), b, a);

const fastest = (side: number, read: (at: N) => N) => Fn(() => {
  const most = vec2(0).toVar();
  Loop({ start: int(0), end: int(side), type: 'int', name: 'x' }, { start: int(0), end: int(side), type: 'int', name: 'y' }, ({ x, y }: N) => {
    most.assign(faster(most, read(ivec2(x, y))));
  });
  return vec4(most, 0, 1);
})();

export function shutter(image: N, motion: N, viewZ: N, open: N, dither: N, shake: N) {
  const away = (at: N) => viewZ.sample(at.sub(shake)).r.negate();
  const travel = Fn(([at]: N[]) => {
    const v = motion.sample(at.sub(shake)).xy.mul(vec2(0.25, -0.25)).mul(open).toVar();
    const span = length(v).toConst();
    return v.mul(min(mix(0.44, 1, smoothstep(0.003, 0.015, span)), float(REACH).div(span.max(1e-6))));
  });
  const cell = () => vec2(TILE).div(screenSize);

  const cells = tiled(fastest(TAPS, (tap) => {
    const tiles = screenSize.add(0.5).div(CELLS).floor();
    return travel(uv().mul(screenSize).floor().add(vec2(tap).add(0.5).div(TAPS)).div(tiles.mul(CELLS)));
  }), CELLS, THREE.FloatType);
  const peak = tiled(fastest(CELLS, (at) => cells.load(ivec2(uv().mul(screenSize)).mul(CELLS).add(at)).xy));

  const around = tiled(Fn(() => {
    const most = vec2(0).toVar();
    for (let x = -1; x <= 1; x++) for (let y = -1; y <= 1; y++) most.assign(faster(most, peak.sample(uv().add(vec2(x, y).div(screenSize))).xy));
    return vec4(most, 0, 1);
  })());

  const swept = rtt(Fn(() => {
    const here = uv();
    const centre = image.sample(here).rgb.toVar();
    const spread = float(0).toVar();
    const wobble = vec2(dither, dither.mul(7.13).fract()).sub(0.5).mul(0.7);
    const nearby = around.sample(here.add(wobble.mul(cell()))).xy.toVar();
    const local = travel(here).toVar();
    const own = length(local.mul(screenSize)).toVar();
    const path = select(own.greaterThan(0.65), local, nearby).toVar();
    const span = length(path.mul(screenSize)).toVar();
    If(span.greaterThan(0.5), () => {
      const depth = away(here).toVar();
      const pairs = clamp(span.div(2.2).ceil(), 2, PAIRS).toVar();
      const sum = vec3(0).toVar();
      const total = float(0).toVar();
      const weigh = (at: N, gone: N) => {
        const d = away(at);
        const order = depth.sub(d).div(min(depth, d)).mul(EDGE);
        const speed = length(travel(at).mul(screenSize));
        const front = clamp(order.add(0.5), 0, 1).mul(clamp(speed.sub(gone).add(1), 0, 1));
        const back = clamp(order.negate().add(0.5), 0, 1).mul(clamp(own.sub(gone).add(1), 0, 1));
        return vec3(front.add(back), d, speed);
      };
      Loop({ start: int(0), end: int(pairs), type: 'int', condition: '<' }, ({ i }: N) => {
        const t = float(i).add(dither).div(pairs);
        const gone = t.mul(span);
        const a = here.add(path.mul(t));
        const b = here.sub(path.mul(t));
        const wa = weigh(a, gone).toVar();
        const wb = weigh(b, gone).toVar();
        const nearA = wa.y.lessThan(wb.y);
        const quickB = wb.z.greaterThan(wa.z);
        const best = wa.x.max(wb.x);
        const ka = select(nearA.not().and(quickB), best, wa.x);
        const kb = select(nearA.and(quickB.not()), best, wb.x);
        sum.addAssign(image.sample(a).rgb.mul(ka)).addAssign(image.sample(b).rgb.mul(kb));
        total.addAssign(ka.add(kb));
      });
      const count = pairs.mul(2);
      spread.assign(min(1, total.div(count)));
      centre.assign(sum.div(count).add(centre.mul(spread.oneMinus())));
    });
    return vec4(centre, spread.mul(smoothstep(0.7, 6, span)));
  })(), null, null, { depthBuffer: false, type: THREE.HalfFloatType });

  return Fn(() => {
    const here = swept.sample(uv()).toVar();
    If(here.a.greaterThan(0.01), () => {
      const sum = vec4(0).toVar();
      for (let x = -1; x <= 1; x++) for (let y = -1; y <= 1; y++) {
        const near = swept.sample(uv().add(vec2(x, y).div(screenSize)));
        sum.addAssign(vec4(near.rgb, 1).mul(near.a));
      }
      here.assign(vec4(mix(here.rgb, sum.rgb.div(sum.a), here.a), 1));
    });
    return vec4(here.rgb, 1);
  })();
}
