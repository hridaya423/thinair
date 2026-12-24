import * as THREE from 'three/webgpu';
import { damp, smoothstep as rise } from '../core/math';
import { tsl, type N } from '../core/tsl';
import type { Dawn } from './dawn';
import { clouded, fine } from './noise';
import { PAGE } from './page';
import { glitter, HOAR } from './surface';

const { dot, Fn, If, mix, normalize, smoothstep, texture, uniform, uniformArray, vec2, vec3 } = tsl;


const SUN = vec3(1.62, 0.72, 0.14);
const RAGGED = 0.025;
const STEP = 0.16;
const PACE = { grow: 5.5, melt: 9, warm: 12 };

const WHITE = 1.62;
const weigh = (r: number, g: number, b: number) => 0.2126 * r + 0.7152 * g + 0.0722 * b;

export class Script {
  private readonly page: THREE.Texture;
  private readonly grown = uniform(0);
  private readonly gain = uniform(1);
  private readonly warm = Array.from({ length: PAGE.ids }, () => 0);
  private readonly warmth = uniformArray(this.warm);
  private chosen = 0;
  private wanted = 0;

  constructor(private readonly dawn: Dawn) {
    const blank = new OffscreenCanvas(PAGE.width, PAGE.height);
    blank.getContext('2d', { willReadFrequently: true })!.fillRect(0, 0, PAGE.width, PAGE.height);
    this.page = new THREE.Texture(blank.transferToImageBitmap() as unknown as HTMLImageElement);
    this.page.flipY = false;
    this.page.generateMipmaps = true;
    this.page.minFilter = THREE.LinearMipmapLinearFilter;
    this.page.anisotropy = 4;
    this.page.needsUpdate = true;
  }

  write(words: ImageBitmap, fresh: boolean) {
    (this.page.image as unknown as ImageBitmap).close();
    this.page.image = words;
    this.page.needsUpdate = true;
    if (fresh) this.grown.value = 0;
  }

  wish(shown: boolean, chosen: number) {
    this.wanted = shown ? 1 : 0;
    this.chosen = chosen;
  }

  step(dt: number) {
    this.meter();
    const { grown, warm, wanted, chosen } = this;
    grown.value = damp(grown.value as number, wanted, wanted ? PACE.grow : PACE.melt, dt);
    for (let i = 1; i < warm.length; i++) warm[i] = damp(warm[i], i === chosen ? 1 : 0, PACE.warm, dt);
  }

  readonly over = Fn(([glass, at, mm, normal]: N[]) => {
    // The polarised part of the lens grades off below the horizon. This
    // preserves the reflection across the lettering even over sunlit snow.
    const shade = smoothstep(0.47, 0.7, at.y).mul(this.grown).mul(0.52);
    const out = glass.mul(shade.oneMinus()).toVar();
    const near = texture(this.page, at, 3.6).r.toVar();
    If(near.mul(this.grown).greaterThan(0.004), () => {
      const span = vec2(PAGE.wide, PAGE.tall);
      const p = vec3(mm, 1.7);
      const torn = at.add(vec2(fine(p.mul(1.9)), fine(p.mul(1.9).add(3.1))).mul(RAGGED).div(span)).toVar();
      const ink = texture(this.page, torn).toVar();
      const id = texture(this.page, at, 0).g.mul(255 / 12).add(0.5).floor().toInt();
      const warm = this.warmth.element(id).toVar();
      const seed = clouded(p.mul(0.42)).mul(0.3).add(fine(p.mul(2.3)).mul(0.2)).add(0.5);
      const front = this.grown.mul(1.5).sub(seed).toVar();
      const body = ink.r.add(near.mul(warm).mul(0.2)).toVar();
      const cover = smoothstep(0.078, 0.8, body.mul(smoothstep(0, 0.24, front))).toVar();
      const slope = vec2(
        texture(this.page, torn.add(vec2(STEP / PAGE.wide, 0)), 1.2).r.sub(texture(this.page, torn.sub(vec2(STEP / PAGE.wide, 0)), 1.2).r),
        texture(this.page, torn.sub(vec2(0, STEP / PAGE.tall)), 1.2).r.sub(texture(this.page, torn.add(vec2(0, STEP / PAGE.tall)), 1.2).r),
      );
      const rough = vec2(fine(p.mul(3.7)), fine(p.mul(3.7).add(1.3)));
      const n = normalize(normal.sub(vec3(slope.mul(0.85).add(rough.mul(0.28)), 0))).toVar();
      const sun = dot(n, this.dawn.toward).mul(0.6).add(0.4).max(0);
      const frost = HOAR.mul(this.dawn.sunlight.mul(sun).mul(0.17).add(this.dawn.ambient(n).mul(1.05))).mul(fine(p.mul(6.1)).mul(0.08).add(0.96)).mul(this.gain);
      const lit = mix(frost, frost.mul(SUN).mul(1.25), warm.max(ink.b)).add(glitter(this.dawn, vec3(mm, 0), 5.2, n, 0.5).mul(0.5));
      out.mulAssign(near.mul(this.grown).mul(0.9).min(0.62).oneMinus());
      out.assign(mix(out, lit, cover.mul(0.94)));
    });
    return out;
  });

  private meter() {
    const { sunlight, exposure } = this.dawn;
    const { r, g, b } = sunlight.value as THREE.Color;
    const [above] = this.dawn.fills;
    const seen = (weigh(r, g, b) * 0.1 + weigh(above.r, above.g, above.b)) * (exposure.value as number);
    this.gain.value = Math.max(1, WHITE / Math.max(seen, 1e-3));
  }

  fade(dive: number) {
    if (dive > 0) this.grown.value = Math.min(this.grown.value as number, 1 - rise(0.12, 0.5, dive));
  }
}
