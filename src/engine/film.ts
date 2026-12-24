import { hash3, tsl, type N } from '../core/tsl';

const { clamp, dot, Fn, fract, mix, pow, screenCoordinate, sin, smoothstep, sqrt, sRGBTransferOETF, vec2, vec3 } = tsl;

const SHOT = 3.4e-5;
const READ = 1.1e-6;
const CHROMA = 0.4;
const LUMA = vec3(0.2126, 0.7152, 0.0722);
const CREAM = vec3(1, 0.998, 0.995);
const FILM = { print: 0.08, glare: 1.5 };
const WORLD = { white: 8, contrast: 2.63, shoulder: 0.967, grey: 0.168, toe: 0.344, foot: 0.12, chroma: 0.81, pale: 0.74, warmth: 1.03, dense: 0.68, amber: 0.16, saturation: 1.02, shade: 1.03, rose: [0.06, 0.2], black: [0.043, 0.045, 0.049] };
const PORTRAIT: typeof WORLD = { white: 40, contrast: 2.13, shoulder: 0.992, grey: 0.153, toe: 0.3, foot: 0.05, chroma: 1, pale: 1, warmth: 1, dense: 1, amber: 0.46, saturation: 0.93, shade: 0.65, rose: [0.07, 0.17], black: [0.071, 0.085, 0.093] };
const LIT = 0.25;
const COLD = { share: 0.69, squeeze: 2, dyed: 1.75, hue: 0.55, own: 0.55 };
const ROSE = { axis: 0.45, share: 0.85 };
const creamed = (g: N) => mix(vec3(1), CREAM, smoothstep(0.62, 0.88, g));

const knee = ({ white, contrast: a, shoulder, grey }: typeof WORLD) => {
  const { print } = FILM;
  const d = a * shoulder;
  const span = (white ** d - grey ** d) * print;
  return [(white ** a * print - grey ** a) / span, (white ** d * grey ** a - white ** a * grey ** d * print) / span];
};

const slate = (c: N, cold: N) => {
  const chill = c.b.sub(c.r).max(0);
  const lean = c.g.sub(c.r).div(chill.max(1e-3));
  const snowy = smoothstep(0.25, 0.45, lean);
  const kept = chill.mul(mix(1, COLD.share, snowy.mul(cold))).div(chill.mul(cold).mul(mix(COLD.dyed, COLD.squeeze, snowy)).add(1));
  const green = kept.mul(mix(COLD.hue, lean.clamp(0.34, 1), COLD.own));
  const red = dot(c, LUMA).sub(green.mul(0.7152)).sub(kept.mul(0.0722));
  return mix(c, vec3(red, red.add(green), red.add(kept)), smoothstep(0, 0.03, chill).mul(smoothstep(1.15, 0.9, lean)).mul(smoothstep(0, 0.1, cold)));
};

const heat = (c: N) => c.r.sub(c.b).div(c.r.max(c.g).max(c.b).max(1e-5));
const richness = ({ chroma, pale, warmth, dense }: typeof WORLD, c: N) => {
  const warm = heat(c).toVar();
  const stuff = warm.sub(smoothstep(0.25, 0.7, dot(c, LUMA)).mul(LIT));
  return mix(chroma, mix(mix(pale, warmth, smoothstep(0.35, 0.6, stuff)), dense, smoothstep(0.45, 0.95, stuff)), smoothstep(-0.02, 0.12, warm));
};

const unpink = (c: N, [from, to]: number[]) => {
  const chroma = c.r.max(c.g).max(c.b).sub(c.r.min(c.g).min(c.b));
  const short = mix(c.b, c.r, ROSE.axis).sub(c.g).max(0);
  return c.add(vec3(0, short.mul(smoothstep(to, from, chroma)).mul(ROSE.share), 0));
};

const scarlet = (c: N) => {
  const violet = c.b.sub(mix(c.g, c.r, 0.12)).max(0).mul(smoothstep(-0.06, 0.05, c.r.sub(c.b)));
  return vec3(c.r, c.g, c.b.sub(violet));
};

const print = (stock: typeof WORLD) => Fn(([light, cold]: N[]) => {
  const [bend, base] = knee(stock);
  let x: N = light.clamp(1e-5, stock.white);
  if (stock.chroma < 1) {
    const grey = dot(x, LUMA).toVar();
    x = pow(x.div(grey), vec3(richness(stock, x))).mul(grey).toVar();
  }
  const warm = x.r.sub(x.b).max(1e-5);
  const lean = x.g.sub(x.b).div(warm);
  x = vec3(x.r, x.g.sub(warm.mul(lean.sub(0.43).max(0)).mul(stock.amber).mul(smoothstep(1.5, 1, lean))), x.b);
  const display = pow(x, vec3(stock.contrast)).div(pow(x, vec3(stock.contrast * stock.shoulder)).mul(bend).add(base)).add(x.mul(stock.toe).div(x.div(stock.foot).pow2().add(1))).toVar();
  const least = (v: N) => v.r.min(v.g).min(v.b);
  const most = (v: N) => v.r.max(v.g).max(v.b);
  const spread = most(x).sub(least(x)).max(1e-5);
  const tint = x.sub(least(x)).div(spread);
  const kept = mix(vec3(least(display)), vec3(most(display)), tint);
  display.assign(mix(display, kept, x.r.sub(x.b).div(most(x)).mul(3).clamp(0, 1)));
  const l = dot(display, LUMA);
  const shown = unpink(slate(sRGBTransferOETF(clamp(mix(vec3(l), display, mix(stock.shade, stock.saturation, smoothstep(0, 0.16, l))), 0, 1)), cold).toConst(), stock.rose);
  const paper = sqrt(shown.mul(shown).add(vec3(...stock.black as [number, number, number]).pow2().mul(shown.oneMinus())));
  return stock === WORLD ? scarlet(paper).mul(creamed(paper.g)) : paper;
});

export const develop = print(WORLD);
export const portray = print(PORTRAIT);

export const undevelop = Fn(([paper]: N[]) => {
  const { white, contrast, shoulder, toe, black } = WORLD;
  const [bend, base] = knee(WORLD);
  const clean = paper.div(creamed(paper.g));
  const display = clean.pow2().sub(vec3(...black as [number, number, number]).pow2()).max(0).sqrt().pow(2.2);
  const seed = display.mul(base).div(display.mul(1 - base / white ** contrast).oneMinus()).max(1e-6);
  const slope = display.mul(bend).mul(seed.pow(shoulder - 1));
  const refined = display.mul(base).add(seed.mul(slope).mul(1 - shoulder)).div(slope.mul(shoulder).oneMinus().max(1e-5));
  const light = pow(refined, vec3(1 / contrast)).min(display.div(toe)).toVar();
  const grey = dot(light, LUMA).max(1e-5);
  return pow(light.div(grey), vec3(1).div(richness(WORLD, light))).mul(grey).min(FILM.glare);
});

export const sensor = Fn(([light, gain, frame]: N[]) => {
  const pixel = fract(screenCoordinate.xy.add(frame.mul(vec2(17.13, 61.7))).div(977)).mul(311);
  const noise = hash3(pixel).add(hash3(pixel.yx.add(7.3))).sub(1);
  const electrons = noise.mul(CHROMA).add(noise.g.mul(1 - CHROMA));
  return light.add(electrons.mul(sqrt(light.max(0).mul(SHOT).add(READ)).mul(sqrt(gain)))).max(0);
});

export const grain = Fn(([print, frame]: N[]) => {
  const p = screenCoordinate.xy.add(frame.mul(17.13));
  const g = fract(sin(dot(fract(p.div(977)), vec2(12.9898, 78.233)).mul(1.7)).mul(43758.5453)).sub(0.5);
  const luma = dot(print, LUMA);
  const response = smoothstep(0, 0.32, luma).mul(smoothstep(0.96, 0.55, luma));
  return print.add(g.mul(response.mul(0.005).add(0.0025)));
});
