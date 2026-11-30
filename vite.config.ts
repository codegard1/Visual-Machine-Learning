import { defineConfig } from 'vitest/config';
import { storageApiPlugin } from './src/server/viteStoragePlugin';

export default defineConfig({
  plugins: [storageApiPlugin()],
  test: {
    exclude: ['**/node_modules/**', '**/dist/**', 'e2e/**'],
  },
});
