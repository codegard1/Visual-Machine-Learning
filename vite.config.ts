import { defineConfig } from 'vitest/config';
import { storageApiPlugin } from './src/server/viteStoragePlugin.ts';

export default defineConfig({
  plugins: [storageApiPlugin()],
  build: {
    rolldownOptions: {
      output: {
        codeSplitting: {
          groups: [
            {
              name: 'three-core',
              test: /[\\/]node_modules[\\/]three[\\/]build[\\/]three\.core\.js$/,
              priority: 20,
            },
            {
              name: 'three-webgl',
              test: /[\\/]node_modules[\\/]three[\\/]/,
              priority: 10,
            },
          ],
        },
      },
    },
  },
  test: {
    exclude: ['**/node_modules/**', '**/dist/**', 'e2e/**'],
  },
});
