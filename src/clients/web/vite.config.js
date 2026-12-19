import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import { fileURLToPath } from 'node:url'

const backend = {
  target: process.env.LIGHTMEM_BACKEND_URL || 'http://127.0.0.1:8000',
  rewrite: path => path.replace(/^\/api/, ''),
}

export default defineConfig({
  // Replay uses the standalone Node test runner and Playwright.
  test: { exclude: ['**/node_modules/**', '**/dist/**', 'src/features/video_replay/tests/**'] },
  plugins: [react()],
  build: {
    target: 'es2022',
    rollupOptions: {
      input: {
        main: fileURLToPath(new URL('./index.html', import.meta.url)),
        memories: fileURLToPath(new URL('./memories/index.html', import.meta.url)),
        history: fileURLToPath(new URL('./history-demo/index.html', import.meta.url))
      },
      output: {
        // Keep React and the CommonJS helpers out of the lazy graph chunk.
        onlyExplicitManualChunks: true,
        manualChunks(id) {
          if (/node_modules\/(cytoscape-cose-bilkent|cose-base|layout-base)\//.test(id)) return 'memory-graph-layout'
          if (/node_modules\/(cytoscape|react-cytoscapejs)\//.test(id)) return 'memory-graph-core'
          return undefined
        }
      }
    }
  },
  server: {
    host: '0.0.0.0',
    proxy: {
      // Keep the browser Host on the duplex upgrade for same-origin validation.
      '^/api/v2/sessions/[^/]+/duplex$': { ...backend, ws: true, changeOrigin: false },
      '/api': { ...backend, changeOrigin: true },
    }
  }
})
