export type TierName = 'low' | 'medium' | 'high' | 'ultra';

interface Room {
  pixels: number;
  maxScale: number;
  minScale: number;
  relief?: Room;
}

export interface Tier extends Room {
  name: TierName;
  rich: boolean;
  terrain: { cells: number; levels: number; base: number; normals: number; relief: [reach: number, share: number] };
  shadow: { size: number; cascades: number; far: number };
  far: number;
  cloudSteps: number;
  cloudScale: number;
  bounce: [slices: number, steps: number] | null;
  motionBlur: boolean;
  rays: boolean;
  tree: [number, number, number];
  treeDensity: number;
  snow: number;
  spray: number;
  anisotropy: number;
  detail: number;
  cladding: number;
  kit: number;
  tracks: number;
  mirror: number;
}

export const TIERS: Record<TierName, Tier> = {
  low: {
    name: 'low', maxScale: 0.8, minScale: 0.5, rich: false, pixels: 0.5e6,
    terrain: { cells: 128, levels: 7, base: 1, normals: 2048, relief: [0, 0] },
    shadow: { size: 1024, cascades: 2, far: 110 },
    far: 3, cloudSteps: 18, cloudScale: 0.4, bounce: null, motionBlur: false, rays: false,
    tree: [0, 24, 110], treeDensity: 0.55, snow: 6000, spray: 6000, anisotropy: 2, detail: 1024, cladding: 512, kit: 150, tracks: 1024, mirror: 0,
  },
  medium: {
    name: 'medium', maxScale: 0.57, minScale: 0.45, rich: false, pixels: 3.2e6, relief: { pixels: 1.5e6, maxScale: 0.65, minScale: 0.5 },
    terrain: { cells: 288, levels: 7, base: 0.66, normals: 4096, relief: [15, 0.55] },
    shadow: { size: 1536, cascades: 3, far: 180 },
    far: 2, cloudSteps: 28, cloudScale: 0.5, bounce: null, motionBlur: true, rays: true,
    tree: [12, 45, 180], treeDensity: 0.8, snow: 14000, spray: 14000, anisotropy: 4, detail: 2048, cladding: 1024, kit: 210, tracks: 1536, mirror: 128,
  },
  high: {
    name: 'high', maxScale: 0.85, minScale: 0.55, rich: true, pixels: 3.8e6,
    terrain: { cells: 384, levels: 7, base: 0.5, normals: 4096, relief: [24, 1] },
    shadow: { size: 2048, cascades: 3, far: 280 },
    far: 1, cloudSteps: 40, cloudScale: 0.5, bounce: [1, 12], motionBlur: true, rays: true,
    tree: [22, 58, 260], treeDensity: 1, snow: 26000, spray: 26000, anisotropy: 8, detail: 4096, cladding: 1024, kit: 280, tracks: 2048, mirror: 256,
  },
  ultra: {
    name: 'ultra', maxScale: 1, minScale: 0.7, rich: true, pixels: 8.4e6,
    terrain: { cells: 448, levels: 7, base: 0.42, normals: 4096, relief: [24, 1] },
    shadow: { size: 2048, cascades: 4, far: 420 },
    far: 1, cloudSteps: 56, cloudScale: 0.6, bounce: [2, 10], motionBlur: true, rays: true,
    tree: [26, 54, 240], treeDensity: 1, snow: 40000, spray: 40000, anisotropy: 16, detail: 4096, cladding: 1024, kit: 360, tracks: 2048, mirror: 256,
  },
};

export function guessTier(vendor: string, architecture: string): TierName {
  const v = vendor.toLowerCase();
  if (/lovelace|blackwell|rdna-?[34]/i.test(architecture)) return 'ultra';
  if (v === 'nvidia' || v === 'amd') return 'high';
  if (v === 'apple') return 'medium';
  if (v === 'intel' && /xe2|battlemage|alchemist|xe-hpg/i.test(architecture)) return 'medium';
  return v ? 'low' : 'medium';
}

const TARGET = 1000 / 60;
const EVEN = { window: 120, late: 0.08, worst: 17.5 };

// A frame callback can arrive long before the GPU has finished the last
// picture. Allow one frame of overlap, then sample the latest controls
// on the next free frame instead of building a queue of obsolete poses.
export class FrameQueue {
  private pending = 0;
  private readonly finished = () => { this.pending--; };

  constructor(private readonly queue: Pick<GPUQueue, 'onSubmittedWorkDone'>) {}

  get full() { return this.pending >= 2; }

  submitted() {
    this.pending++;
    void this.queue.onSubmittedWorkDone().then(this.finished, this.finished);
  }
}

export class Cadence {
  every = 1;
  private refresh = 0;
  private tick = 0;
  private shown = 0;
  private uneven = 0;
  private readonly steps: number[] = [];

  due(now: number, judge: boolean) {
    const step = now - this.tick;
    this.tick = now;
    const gap = now - this.shown;
    if (this.every > 1 && gap < (this.every - 0.5) * this.refresh) return false;
    this.shown = now;
    if (judge && step < 100) this.steps.push(gap);
    if (this.steps.length === EVEN.window) this.review();
    return true;
  }

  private review() {
    const { steps, every } = this;
    steps.sort((a, b) => a - b);
    if (every === 1) this.refresh = steps[EVEN.window / 10];
    const long = (every + 0.5) * this.refresh;
    const late = steps.filter((gap) => gap > long).length / EVEN.window;
    this.uneven = late > EVEN.late ? this.uneven + 1 : 0;
    steps.length = 0;
    if (this.uneven < 2 || this.refresh * (every + 1) > EVEN.worst) return;
    this.uneven = 0;
    this.every++;
  }
}

export class ScaleGovernor {
  room: Room;
  scale: number;
  private slow = 0;
  private fast = 0;
  private gpu = Infinity;
  private output = Infinity;

  constructor(tier: Tier) {
    this.room = tier;
    this.scale = tier.maxScale;
  }

  private get spare() {
    return this.scale > this.room.minScale || this.output > (this.room.relief?.pixels ?? Infinity);
  }

  get doubts() {
    return this.slow > 6 && this.spare;
  }

  readonly learn = (timing: { delta: number } | null) => {
    if (timing && this.doubts) this.gpu = Math.min(this.gpu, timing.delta);
  };

  over(output: number) {
    this.output = output;
    // Smaller windows start at native resolution. When the GPU falls
    // behind, lower the actual drawing size even under the pixel budget.
    const { pixels, maxScale } = this.room;
    return Math.min(this.scale / maxScale, this.scale * Math.sqrt(Math.max(1, pixels / output)));
  }

  sample(ms: number) {
    const { minScale, maxScale, relief } = this.room;
    this.slow = ms > TARGET * 1.18 ? this.slow + 1 : Math.max(0, this.slow - 0.5);
    if (!this.slow) this.gpu = Infinity;
    this.fast = ms < TARGET * 1.06 ? this.fast + 1 : 0;
    if (this.slow > 24 && this.spare) {
      const starved = this.gpu > TARGET * 0.8;
      this.slow = 0;
      this.gpu = Infinity;
      if (!starved) return false;
      if (this.scale > minScale) this.scale = Math.max(minScale, this.scale - 0.07);
      else {
        this.room = relief!;
        this.scale = this.room.maxScale;
      }
      this.fast = -400;
      return true;
    }
    if (this.fast > 600 && this.scale < maxScale) {
      this.scale = Math.min(maxScale, this.scale + 0.04);
      this.fast = 0;
      return true;
    }
    return false;
  }
}
