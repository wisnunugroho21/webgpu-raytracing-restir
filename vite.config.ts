import { defineConfig } from 'vite';
import vue from '@vitejs/plugin-vue';
import { wgslIncludePlugin } from './build/vitePluginWgslInclude';

export default defineConfig({
  plugins: [vue(), wgslIncludePlugin()],
  worker: {
    format: 'es',
  },
  server: {
    port: 5173,
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
    },
  },
  optimizeDeps: {
    exclude: ['draco3dgltf'],
  },
});
