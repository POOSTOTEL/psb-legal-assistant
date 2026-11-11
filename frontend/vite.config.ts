import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

// В разработке запросы /api проксируются на FastAPI (порт 8000).
export default defineConfig({
  plugins: [vue()],
  server: {
    port: 5173,
    proxy: { '/api': 'http://127.0.0.1:8000' },
  },
})
