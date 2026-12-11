import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  base: './',
  resolve: {
    alias: [{ find: /^three$/, replacement: 'three/webgpu' }],
  },
  server: {
    port: 3000,
    host: true,
  },
  build: {
    target: 'es2022',
    sourcemap: false,
    chunkSizeWarningLimit: 1200,
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes('node_modules')) {
            if (id.includes('three')) return 'vendor-three';
            if (id.includes('katex')) return 'vendor-katex';
            if (id.includes('react') || id.includes('lucide-react')) return 'vendor-react';
            return 'vendor-misc';
          }
          if (id.includes('/src/physics/solvers/') || id.includes('/src/physics/materials/')) {
            return 'simuview-solvers';
          }
          return undefined;
        },
      },
    },
  },
});
