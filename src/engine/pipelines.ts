export interface Backend { device: GPUDevice; updateBinding(binding: { updateRanges: unknown[]; clearUpdateRanges(): void }): void }

const LISTS = 'whiteout-pipelines';

const list = (name: string) => {
  const path = new URL('pipelines-' + name, location.href);
  if (import.meta.env.PROD) path.searchParams.set('build', import.meta.url);
  return path;
};

export const returning = async (name: string) => import.meta.env.PROD && !!await globalThis.caches?.match(list(name)).catch(() => null);

export function warmPipelines(device: GPUDevice, name: string, base: string, turn?: Promise<unknown>) {
  const { createShaderModule, createBindGroupLayout, createPipelineLayout, createRenderPipeline, createRenderPipelineAsync } = device;
  const modules = new Map<string, GPUShaderModule>();
  const descriptions = new WeakMap<object, unknown>();
  const ready = new Map<string, GPURenderPipeline>();
  const pending = new Map<string, Promise<GPURenderPipeline>>();
  const used = new Map<string, string>();
  const saved = new Set<string>();
  const path = list(name);
  let active = true;
  let hits = 0;
  device.createShaderModule = (descriptor) => {
    const cached = modules.get(descriptor.code);
    if (cached) return cached;
    const module = createShaderModule.call(device, descriptor);
    descriptions.set(module, descriptor.code);
    modules.set(descriptor.code, module);
    return module;
  };
  device.createBindGroupLayout = (d) => {
    const layout = createBindGroupLayout.call(device, d);
    descriptions.set(layout, structuredClone(d.entries));
    return layout;
  };
  device.createPipelineLayout = (d) => {
    const layout = createPipelineLayout.call(device, d);
    const groups = Array.from(d.bindGroupLayouts, (g) => g && descriptions.get(g));
    if (groups.every(Boolean)) descriptions.set(layout, groups);
    return layout;
  };
  const record = (d: GPURenderPipelineDescriptor) => {
    if (d.layout === 'auto' || !descriptions.has(d.layout) || !descriptions.has(d.vertex.module) || !d.fragment || !descriptions.has(d.fragment.module)) return '';
    const key = JSON.stringify(d, (k, v) => k === 'label' ? undefined : descriptions.get(v) ?? v);
    used.set(key, d.label?.replace(/[\t\n]/g, ' ') ?? '');
    return key;
  };
  device.createRenderPipeline = (d) => {
    const key = record(d);
    const found = ready.get(key);
    if (found) hits++;
    const pipe = found ?? createRenderPipeline.call(device, d);
    if (key) ready.set(key, pipe);
    return pipe;
  };
  const compile = (key: string, d: GPURenderPipelineDescriptor) => {
    const pipe = createRenderPipelineAsync.call(device, d);
    if (key) {
      pending.set(key, pipe);
      pipe.then((p) => ready.set(key, p), () => pending.delete(key));
    }
    return pipe;
  };
  device.createRenderPipelineAsync = (d) => {
    const key = record(d);
    const found = pending.get(key);
    if (found) hits++;
    return found ?? compile(key, d);
  };
  const cache = import.meta.env.PROD ? Promise.resolve().then(() => caches.open(LISTS)).catch(() => null) : null;
  const shipped = async () => {
    const list = await fetch(`${base}pipelines/${name}.bin`);
    if (!list.ok) throw new Error(`${name}: ${list.status}`);
    return new Response(list.body!.pipeThrough(new DecompressionStream('deflate')));
  };
  const preload = async () => {
    if (!cache) return;
    await turn;
    const lines = (await (await (await cache)?.match(path) ?? await shipped()).text()).split('\n');
    for (let i = 0; active && i < lines.length; i++) {
      const line = lines[i];
      const split = line.indexOf('\t');
      const key = line.slice(split + 1);
      if (used.has(key)) continue;
      const d = JSON.parse(key);
      d.label = line.slice(0, split);
      d.layout = createPipelineLayout.call(device, { bindGroupLayouts: d.layout.map((entries: GPUBindGroupLayoutEntry[]) => createBindGroupLayout.call(device, { entries })) });
      d.vertex.module = device.createShaderModule({ code: d.vertex.module });
      d.fragment.module = device.createShaderModule({ code: d.fragment.module });
      compile(key, d);
      saved.add(key);
      if (i % 4 === 3) await new Promise((resolve) => setTimeout(resolve));
    }
  };
  void preload().catch(() => {});
  return () => {
    active = false;
    Object.assign(device, { createShaderModule, createBindGroupLayout, createPipelineLayout, createRenderPipeline, createRenderPipelineAsync });
    performance.mark('reuse-' + hits + '-' + used.size);
    if (cache && (saved.size !== used.size || Array.from(used.keys()).some((key) => !saved.has(key)))) {
      const body = Array.from(used, ([key, label]) => label + '\t' + key).join('\n');
      void cache.then(async (c) => {
        if (!c) return;
        await c.put(path, new Response(body));
        for (const old of await c.keys(path, { ignoreSearch: true })) {
          if (old.url !== path.href) await c.delete(old);
        }
      }).catch(() => {});
    }
  };
}

export function writeOnce(backend: Backend) {
  const write = backend.updateBinding.bind(backend);
  backend.updateBinding = (binding) => {
    if (binding.updateRanges.length > 1) binding.clearUpdateRanges();
    write(binding);
  };
}
