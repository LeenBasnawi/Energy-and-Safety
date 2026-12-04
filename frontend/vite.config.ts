import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      // Forward /api/* to the FastAPI backend during development.
      // No .env file or CORS configuration needed in the browser.
      '/api': 'http://localhost:8001',
    },
  },
})
