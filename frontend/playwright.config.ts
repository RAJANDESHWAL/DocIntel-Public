import { defineConfig } from '@playwright/test'

export default defineConfig({
  testDir: 'e2e',
  timeout: 240_000,
  use: {
    baseURL: process.env.DOCINTEL_E2E_URL ?? 'http://127.0.0.1:5173',
    channel: process.env.DOCINTEL_E2E_BROWSER_CHANNEL || undefined,
    viewport: { width: 1440, height: 960 },
    screenshot: 'only-on-failure',
    trace: 'retain-on-failure',
  },
})
