import { defineConfig, loadEnv } from 'vite'
import tailwindcss from '@tailwindcss/vite'
import vue from '@vitejs/plugin-vue'

// Адрес бэкенда можно задать в frontend/.env.local: API_TARGET=http://<ip>:8000
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, '.', '')
  return {
    plugins: [vue(), tailwindcss()],
    server: {
      port: 5173,
      proxy: { '/api': env.API_TARGET || 'http://127.0.0.1:8000' },
    },
  }
})
