import { PAGE } from './page';
import { measure, seatOf } from './seat';

const DOTS = PAGE.width / PAGE.wide;
const GOLD = '--light';
const KNOB = 0.42;

export class Ink {
  readonly parts: HTMLElement[] = [];
  private readonly page = document.createElement('canvas');
  private readonly pen: CanvasRenderingContext2D;
  private readonly range = document.createRange();
  private readonly gold: string;

  constructor() {
    this.page.width = PAGE.width;
    this.page.height = PAGE.height;
    this.pen = this.page.getContext('2d', { alpha: false, willReadFrequently: true })!;
    const probe = document.body.appendChild(document.createElement('i'));
    probe.style.color = `var(${GOLD})`;
    this.gold = getComputedStyle(probe).color;
    probe.remove();
  }

  write(blocks: Iterable<HTMLElement>) {
    const { pen, page, parts } = this;
    pen.setTransform(1, 0, 0, 1, 0, 0);
    pen.globalCompositeOperation = 'source-over';
    pen.fillStyle = '#000';
    pen.fillRect(0, 0, page.width, page.height);
    pen.textBaseline = 'alphabetic';
    pen.lineJoin = pen.lineCap = 'round';
    parts.length = 0;
    for (const block of blocks) this.block(block);
    return createImageBitmap(page);
  }

  private block(block: HTMLElement) {
    if (!block.offsetWidth) return;
    const { pen, parts } = this;
    const { x, y, tilt } = seatOf(block);
    const held = block.style.transform;
    block.style.transform = 'none';
    const box = block.getBoundingClientRect();
    const scale = measure() * 1000 * DOTS;
    pen.setTransform(1, 0, 0, 1, 0, 0);
    pen.translate((Math.asin((x * 1000) / PAGE.bend) * PAGE.bend + PAGE.wide / 2) * DOTS, (PAGE.top - y * 1000) * DOTS);
    pen.rotate(-tilt);
    pen.scale(scale, scale);
    pen.translate(-box.left - box.width / 2, -box.top - box.height / 2);
    pen.globalCompositeOperation = 'source-over';
    for (const el of block.querySelectorAll<HTMLElement>('button, .row')) {
      if (parts.push(el) >= PAGE.ids) break;
      const { left, top, width, height } = el.getBoundingClientRect();
      pen.fillStyle = `rgb(0 ${parts.length * PAGE.step} 0)`;
      pen.fillRect(left, top, width, height);
    }
    pen.globalCompositeOperation = 'lighter';
    const words = document.createTreeWalker(block, NodeFilter.SHOW_TEXT);
    while (words.nextNode()) this.text(words.currentNode as Text);
    for (const line of block.querySelectorAll<SVGPathElement>('path')) this.line(line);
    for (const dot of block.querySelectorAll<HTMLElement>('.dot')) this.dot(dot);
    for (const slider of block.querySelectorAll('input')) this.slider(slider);
    block.style.transform = held;
  }

  private tone(style: CSSStyleDeclaration, color: string) {
    return color === this.gold ? 'rgb(255 0 255)' : `rgb(${Math.round(255 * Number(style.opacity))} 0 0)`;
  }

  private text(node: Text) {
    const { pen, range } = this;
    const el = node.parentElement!;
    if (!node.data.trim() || el.closest('button:disabled, [hidden]')) return;
    const style = getComputedStyle(el);
    pen.font = `${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
    pen.fillStyle = this.tone(style, style.color);
    const { fontBoundingBoxAscent } = pen.measureText('H');
    for (let i = 0; i < node.length; i++) {
      range.setStart(node, i);
      range.setEnd(node, i + 1);
      const { left, top } = range.getBoundingClientRect();
      pen.fillText(node.data[i], left, top + fontBoundingBoxAscent);
    }
  }

  private dot(el: HTMLElement) {
    const { pen } = this;
    const { left, top, width } = el.getBoundingClientRect();
    const style = getComputedStyle(el);
    pen.beginPath();
    pen.arc(left + width / 2, top + width / 2, width / 2, 0, Math.PI * 2);
    pen.fillStyle = this.tone(style, style.backgroundColor);
    pen.fill();
  }

  private slider(input: HTMLInputElement) {
    const { pen } = this;
    const { left, top, width, height } = input.getBoundingClientRect();
    const { min, max, valueAsNumber } = input;
    const y = top + height / 2;
    const at = left + ((valueAsNumber - +min) / (+max - +min)) * (width - KNOB * height) + (KNOB * height) / 2;
    const run = (from: number, to: number, wide: number, tone: string) => {
      pen.beginPath();
      pen.moveTo(from, y);
      pen.lineTo(to, y);
      pen.lineWidth = wide * height;
      pen.strokeStyle = tone;
      pen.stroke();
    };
    run(at, left + width, 0.045, 'rgb(170 0 0)');
    run(left, at, 0.11, 'rgb(255 0 0)');
    pen.beginPath();
    pen.arc(at, y, KNOB * height / 2, 0, Math.PI * 2);
    pen.fillStyle = 'rgb(255 0 0)';
    pen.fill();
  }

  private line(path: SVGPathElement) {
    const { pen } = this;
    const { width, height } = path.ownerSVGElement!.viewBox.baseVal;
    const box = path.ownerSVGElement!.getBoundingClientRect();
    const style = getComputedStyle(path);
    const shape = new Path2D();
    shape.addPath(new Path2D(path.getAttribute('d')!), new DOMMatrix([box.width / width, 0, 0, box.height / height, box.left, box.top]));
    if (style.fill !== 'none') {
      pen.fillStyle = this.tone(style, style.fill);
      pen.fill(shape);
    }
    if (style.stroke === 'none') return;
    pen.lineWidth = Number.parseFloat(style.strokeWidth);
    pen.strokeStyle = this.tone(style, style.stroke);
    pen.stroke(shape);
  }
}
