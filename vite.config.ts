import { defineConfig } from 'vite';
import { storageApiPlugin } from './src/server/viteStoragePlugin';

export default defineConfig({
  plugins: [storageApiPlugin()],
});
