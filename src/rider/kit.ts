import * as THREE from 'three/webgpu';
import { OWN } from '../game/riders';
import { tsl, type N } from '../core/tsl';

const { dot, float, floor, fract, mix, mx_noise_float, positionGeometry, sin, smoothstep, step, texture, uniform, uniformArray, vec2, vec3 } = tsl;

const colours = [
  ['ce4924', '23303a', 'a57d51', '202532', 'bc351e', 'ffe8bf'],
  ['1553b4', '1a2740', 'c9ced4', '1b2946', '2f78dc', 'f1ede2'],
  ['c2141d', '35191b', 'b0713f', '30201f', 'd6212a', 'f5e8ca'],
  ['1a1b1e', '101113', 'c98f1e', '15161a', 'f0a818', 'efe6d2'],
];

const BLEACH = 0.3;
const ORDER = ['shell', 'panel', 'glove', 'leg', 'trim', 'silk'] as const;

const place = (bib: number) => Math.max(OWN, bib);
export const livery = (bib: number) => place(bib) + (bib > OWN ? 0.25 : 0.75);

let dyes: N;
export function palette(code: N) {
  dyes ??= uniformArray(colours.flat().map((c) => new THREE.Color(parseInt(c, 16))), 'color');
  const slot = floor(code);
  const tint = (name: (typeof ORDER)[number]) => dyes.element(slot.mul(ORDER.length).add(ORDER.indexOf(name)).toInt());
  const pale = step(0.5, fract(code));
  return { slot, bleach: pale.mul(BLEACH), trim: mix(tint('trim'), tint('silk'), pale.mul(0.36)) };
}

type Paint = Pick<Kit, 'shell' | 'silk' | 'leg' | 'glove' | 'trim'>;

function painted(kit: Paint, p: N, source: N, sheet?: N) {
  const yellow = smoothstep(0.05, 0.22, source.r.sub(source.b));
  const cool = smoothstep(0.002, 0.008, source.b.sub(source.r));
  const legs = smoothstep(1.03, 0.95, p.y).mul(smoothstep(0.2, 0.32, p.y));
  const hat = smoothstep(1.72, 1.79, p.y);
  const mitt = smoothstep(0.47, 0.55, p.x.abs());
  const shade = source.g.mul(23).clamp(0, 1.25);
  let colour = mix(source, kit.shell.mul(source.g.mul(2.7)), yellow.mul(smoothstep(1.64, 1.56, p.y)));
  colour = mix(colour, kit.leg.mul(shade.mul(2.4)), legs.mul(cool));
  colour = mix(colour, kit.glove.mul(shade), mitt.mul(cool));
  colour = mix(colour, kit.trim.mul(shade.mul(1.5)), hat.mul(cool));
  if (sheet) {
    const limit = smoothstep(0.25, 0.45, p.z.abs()).mul(0.068).add(0.026);
    colour = mix(colour, sheet, smoothstep(0.006, 0, p.y.sub(limit)));
  }
  return colour;
}

export class Kit {
  readonly slot = uniform(0);
  readonly bleach = uniform(0);
  readonly shell = uniform(new THREE.Color());
  readonly panel = uniform(new THREE.Color());
  readonly glove = uniform(new THREE.Color());
  readonly leg = uniform(new THREE.Color());
  readonly trim = uniform(new THREE.Color());
  readonly silk = uniform(new THREE.Color());

  constructor() {
    this.wear(0);
  }

  arms(source: N, code: N) {
    const p = positionGeometry;
    const d = p.x.abs().sub(0.5835).mul(0.764).sub(p.y.sub(1.162).mul(0.641)).sub(p.z.add(0.0115).mul(0.07));
    const shell = smoothstep(0.2, 0.12, code);
    const palm = smoothstep(0.02, 0.075, source.r.sub(source.b));
    const panel = smoothstep(0.034, 0.14, source.r.sub(source.b));
    const seam = (v: N, half: number) => smoothstep(half + 0.0007, half - 0.0007, v.abs());
    const knit = smoothstep(0.41, 0.61, code);
    const rib = sin(d.mul(2100)).mul(0.07).add(1);
    const band = d.add(0.195).add(p.z.mul(0.24));
    const stripe = seam(band, 0.018).add(seam(band.add(0.033), 0.004));
    let jacket = mix(this.shell, this.silk, stripe.mul(step(1.5, this.slot)));
    jacket = mix(jacket, this.panel, panel.oneMinus().mul(0.87));
    jacket = jacket.mul(source.g.mul(4.3).add(0.18));
    const broad = seam(d.add(0.081), 0.012);
    const cuffStripe = mix(broad, seam(d.add(0.073), 0.004), this.slot.equal(1));
    const lining = mix(this.panel, this.shell, cuffStripe);
    const cuff = mix(lining, this.silk, seam(d.add(0.067), 0.0017).add(seam(d.add(0.09), 0.0012)));
    const welt = mix(cuff, this.glove, smoothstep(-0.055, -0.05, d));
    const leather = mix(this.panel, this.glove, palm.mul(0.79).add(0.16));
    let hand = mix(leather, welt, knit);
    const shade = dot(source, vec3(0.24, 0.58, 0.18)).mul(11).clamp(0, 1.12);
    const facing = seam(d.sub(0.033), 0.018).mul(smoothstep(0.01, 0.025, p.z.negate()));
    hand = mix(hand, this.panel, facing.mul(0.76));
    hand = hand.mul(shade).mul(mix(float(1), rib, seam(d.add(0.08), 0.02)));
    const strap = seam(d.add(0.034), 0.007);
    hand = mix(hand, source, strap.max(step(0.88, code)));
    const thread = seam(d.add(0.04), 0.00065).mul(step(0.42, fract(p.z.mul(230))));
    hand = mix(hand, this.silk, thread);
    const scuff = smoothstep(0.13, 0.64, mx_noise_float(p.mul(94))).mul(0.13);
    hand = hand.mul(mx_noise_float(p.mul(380)).mul(0.18).add(0.93));
    return mix(mix(hand, jacket, shell), source.add(0.1), scuff);
  }

  graphic(x: N, y: N, base: N) {
    const stripes = canopy(this.slot, x.mul(13), fract(y.mul(1.85).add(x.mul(1.75))));
    return mix(base, stripes, step(0.5, this.slot));
  }

  body(source: N, cloth: boolean, ankle?: THREE.Vector3) {
    const p = positionGeometry;
    const sheet = !cloth && ankle ? this.graphic(p.x.abs().sub(ankle.x), float(ankle.z + 0.775).sub(p.z), this.shell) : undefined;
    return painted(this, p, source, sheet);
  }

  wear(year: number, pale = false) {
    const i = place(year);
    this.slot.value = i;
    this.bleach.value = pale ? BLEACH : 0;
    const c = colours[i];
    this.shell.value.setHex(parseInt(c[0], 16));
    this.panel.value.setHex(parseInt(c[1], 16));
    this.glove.value.setHex(parseInt(c[2], 16));
    this.leg.value.setHex(parseInt(c[3], 16));
    this.trim.value.setHex(parseInt(c[4], 16));
    this.silk.value.setHex(parseInt(c[5], 16));
    if (pale) {
      this.shell.value.lerp(this.silk.value, 0.48);
      this.leg.value.lerp(this.silk.value, 0.15);
      this.trim.value.lerp(this.silk.value, 0.36);
    }
  }
}

let wings: THREE.CanvasTexture;
export function canopy(slot: N, u: N, c: N, bleach: N = float(0)) {
  if (!wings) wings = atlas(512, 160, (ctx, i) => {
    const [main, dark, glove, , trim, light] = colours[i].map(c => '#' + c);
    const rect = (colour: string, x: number, y: number, w: number, h: number) => {
      ctx.fillStyle = colour;
      ctx.fillRect(x, y, w, h);
    };
    const sweep = (colour: string, y: number, h: number, a: number) => {
      ctx.fillStyle = colour;
      ctx.beginPath();
      ctx.moveTo(0, y + a);
      ctx.quadraticCurveTo(256, y - a, 512, y + a);
      ctx.lineTo(512, y + a + h);
      ctx.quadraticCurveTo(256, y - a + h, 0, y + a + h);
      ctx.fill();
    };
    rect(main, 0, 0, 512, 160);
    if (i === 0) {
      sweep(dark, 104, 80, -55);
      sweep(light, 95, 7, -55);
      rect(glove, 68, 0, 34, 160);
      rect(glove, 410, 0, 34, 160);
    } else if (i === 1) {
      sweep(dark, 78, 32, 69);
      sweep(light, 88, 14, 69);
      sweep(trim, 117, 49, 72);
      sweep(light, 62, 4, 69);
      rect(dark, 0, 0, 34, 160);
      rect(dark, 478, 0, 34, 160);
      rect(light, 34, 0, 6, 160);
      rect(light, 472, 0, 6, 160);
    } else if (i === 2) {
      sweep(dark, 42, 58, 29);
      sweep(light, 51, 8, 29);
      sweep(light, 67, 22, 29);
    } else {
      rect(trim, 0, 0, 512, 31);
      rect(trim, 0, 0, 68, 160);
      rect(trim, 444, 0, 68, 160);
      rect(light, 68, 0, 8, 160);
      rect(light, 436, 0, 8, 160);
    }
  });
  const pigment = texture(wings, vec2(u.mul(0.5).add(0.5), slot.add(c.mul(0.96)).add(0.02).div(colours.length))).rgb;
  return mix(pigment, vec3(0.86, 0.8, 0.66), bleach);
}

function atlas(w: number, h: number, paint: (ctx: CanvasRenderingContext2D, i: number) => void) {
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h * colours.length;
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
  for (let i = 0; i < colours.length; i++) {
    ctx.save();
    ctx.translate(0, i * h);
    ctx.beginPath();
    ctx.rect(0, 0, w, h);
    ctx.clip();
    paint(ctx, i);
    ctx.restore();
  }
  const t = new THREE.CanvasTexture(canvas);
  t.flipY = false;
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 4;
  return t;
}
