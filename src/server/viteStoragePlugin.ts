import type { Plugin } from 'vite';
import { createStorageApiMiddleware } from './apiMiddleware.ts';

export interface StorageApiPluginOptions {
  readonly dbPath?: string;
}

/**
 * Vite plugin mounting local SQLite storage API endpoints during `npm run dev`.
 * Skipped during Vitest runs (`mode === 'test'`).
 */
export function storageApiPlugin(options: StorageApiPluginOptions = {}): Plugin {
  return {
    name: 'vml-sqlite-storage-api',
    configureServer(server) {
      if (server.config.mode === 'test') return;
      const { middleware, close } = createStorageApiMiddleware({ dbPath: options.dbPath });
      server.middlewares.use(middleware);
      server.httpServer?.once('close', close);
    },
  };
}
