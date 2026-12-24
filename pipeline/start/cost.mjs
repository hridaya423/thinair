import { chromium } from 'playwright-core';
import { gpuArgs, slot } from '../../tools/gpu.mjs';

const release = await slot();
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: gpuArgs() });
try {
  const page = await browser.newPage({ viewport: { width: 1280, height: 720 } });
  await page.routeWebSocket(/.*/, () => {});
  page.on('pageerror', error => console.error(error.message));
  await page.goto('http://localhost:5231/?gate&fixed=0.0167&until=40&bare');
  await page.waitForFunction(() => document.body.dataset.ready || document.body.dataset.error, null, { timeout: 45000 });
  console.log(await page.evaluate(async () => {
    const { camera, stage } = window.game;
    const { renderer, scenePass } = stage.post;
    const { scene, props } = stage.world;
    const { queue, adapterInfo } = renderer.backend.device;
    const root = scene.getObjectByName('leaf0').parent.parent;
    const only = new scene.constructor();
    only.add(root);
    renderer.setRenderTarget(scenePass.renderTarget);
    renderer.setMRT(scenePass.getMRT());
    const result = { gpu: adapterInfo?.architecture, size: [scenePass.renderTarget.width, scenePass.renderTarget.height] };
    const times = [[], [], []];
    for (let i = -2; i < 9; i++) {
      for (let k = 0; k < 3; k++) {
        const phase = (i + 3 + k) % 3;
        root.visible = phase !== 0;
        props.course.start.doors(phase === 2 ? 1 : 0);
        const now = performance.now();
        for (let n = 0; n < 10; n++) renderer.render(only, camera);
        await queue.onSubmittedWorkDone();
        if (i >= 0) times[phase].push((performance.now() - now) / 10);
      }
    }
    const [empty, shut, open] = times.map(t => t.sort((a, b) => a - b)[4]);
    return { ...result, empty, shut, open, netShut: shut - empty, netOpen: open - empty };
  }));
} finally {
  await browser.close();
  release();
}
