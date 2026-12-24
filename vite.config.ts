import { defineConfig } from 'vite';

export default defineConfig({
  base: './',
  build: { target: 'esnext', chunkSizeWarningLimit: 4000 },
  server: { port: 5231, strictPort: true, watch: { ignored: ['**/.cache/**', '**/docs/**', '**/pipeline/**'] } },
});
