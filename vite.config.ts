import { defineConfig } from 'vitest/config';
import { storageApiPlugin } from './src/server/viteStoragePlugin.ts';

export default defineConfig({
  plugins: [storageApiPlugin()],
  test: {
    exclude: ['**/node_modules/**', '**/dist/**', 'e2e/**'],
  },
});
