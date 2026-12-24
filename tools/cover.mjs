// Run against the Vite dev server. Render the same shot as the title worker,
// with extra field of view above, below and out to 32:9 on desktop.
import { writeFileSync } from 'node:fs';
import { chromium } from 'playwright-core';
import { gpuArgs } from './gpu.mjs';

const browser = await chromium.launch({ channel: 'chrome', args: [...gpuArgs(), '--disable-gpu-compositing'] });
async function render(name, width, height) {
  const page = await browser.newPage({ viewport: { width, height } });
  page.on('pageerror', console.error);
  await page.goto(`http://localhost:${process.env.PORT ?? 5231}/tools/front.html?cover=${name}`);
  await page.waitForFunction(() => document.body.dataset.ready, null, { timeout: 60000 });
  const webp = await page.evaluate(async () => {
    const { renderer, draw } = window;
    const context = renderer.getContext();
    const config = context.getConfiguration();
    context.configure({ ...config, usage: config.usage | GPUTextureUsage.COPY_SRC });
    const { device } = config;
    // Refresh the six reflected faces, then read the final WebGPU surface
    // directly. This also works on build machines without a compositor.
    for (let i = 0; i < 7; i++) draw();
    const texture = context.getCurrentTexture();
    const { width, height, format } = texture;
    const buffer = device.createBuffer({ size: width * height * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow: width * 4 }, [width, height]);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const data = new Uint8ClampedArray(buffer.getMappedRange());
    if (format.startsWith('bgra')) {
      for (let i = 0; i < data.length; i += 4) {
        const r = data[i + 2];
        data[i + 2] = data[i];
        data[i] = r;
      }
    }
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    canvas.getContext('2d', { willReadFrequently: true }).putImageData(new ImageData(data, width, height), 0, 0);
    buffer.unmap();
    buffer.destroy();
    return canvas.toDataURL('image/webp', 0.86).split(',')[1];
  });
  const bytes = Buffer.from(webp, 'base64');
  if (bytes.length < 40000) throw new Error('Empty title render');
  writeFileSync(`public/front/${name}.webp`, bytes);
  console.log(name, width, height, bytes.length, 'bytes');
  await page.close();
}
try {
  await render('opening', 4096, 1584);
  // 16:9 / 2 is the portrait camera's limit. Cover cropping then
  // matches both the constant-width and constant-height portions of it.
  await render('tall', 1280, 1440);
} finally {
  await browser.close();
}
