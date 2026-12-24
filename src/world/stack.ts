import * as THREE from 'three/webgpu';

interface Look {
  srgb?: boolean;
  anisotropy: number;
  clamped?: boolean;
}

interface Uploads {
  device: GPUDevice;
  get(texture: THREE.Texture): { texture: GPUTexture };
  generateMipmaps(texture: THREE.Texture): void;
}

export function spend<T extends THREE.Texture>(t: T) {
  t.onUpdate = () => {
    t.onUpdate = null;
    const { image } = t as unknown as { image: ImageBitmap | { width: number; height: number; depth?: number } };
    if (image instanceof ImageBitmap) return image.close();
    t.image = { data: null, width: image.width, height: image.height, depth: image.depth };
    t.mipmaps = t.mipmaps?.map(({ width, height }) => ({ data: null as never, width, height }));
  };
  return t;
}

async function picture(url: string, size: number) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return createImageBitmap(await r.blob(), { resizeWidth: size, resizeHeight: size, resizeQuality: 'high', colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
}

function dressed(t: THREE.DataArrayTexture, { srgb = false, anisotropy, clamped = false }: Look) {
  t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  t.wrapS = t.wrapT = clamped ? THREE.ClampToEdgeWrapping : THREE.RepeatWrapping;
  t.minFilter = THREE.LinearMipmapLinearFilter;
  t.magFilter = THREE.LinearFilter;
  t.generateMipmaps = true;
  t.anisotropy = anisotropy;
  t.needsUpdate = true;
  return t;
}

export async function readPixels(urls: string[], size: number) {
  const canvas = new OffscreenCanvas(size, size);
  const g = canvas.getContext('2d', { willReadFrequently: true })!;
  const data = new Uint8Array(size * size * 4 * urls.length);
  for (const [i, image] of (await Promise.all(urls.map((url) => picture(url, size)))).entries()) {
    g.drawImage(image, 0, 0);
    image.close();
    data.set(g.getImageData(0, 0, size, size).data, i * size * size * 4);
  }
  return data;
}

export const readable = (data: Uint8Array<ArrayBuffer>, size: number, anisotropy: number) =>
  dressed(new THREE.DataArrayTexture(data, size, size, data.length / size / size / 4), { anisotropy, clamped: true });

export async function stackTextures(renderer: THREE.WebGPURenderer, urls: string[], size: number, look: Look, t = new THREE.DataArrayTexture()) {
  const backend = renderer.backend as unknown as Uploads;
  t.image = { data: null as never, width: size, height: size, depth: urls.length };
  t.source.dataReady = t.mipmapsAutoUpdate = false;
  renderer.initTexture(dressed(t, look));
  const { texture } = backend.get(t);
  await Promise.all(urls.map(async (url, z) => {
    const image = await picture(url, size);
    backend.device.queue.copyExternalImageToTexture({ source: image }, { texture, origin: { x: 0, y: 0, z } }, [size, size]);
    image.close();
  }));
  backend.generateMipmaps(t);
  return t;
}
