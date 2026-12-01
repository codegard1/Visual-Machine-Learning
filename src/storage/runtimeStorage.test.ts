import { describe, expect, it, vi } from 'vitest';
import { InMemoryStorageRepository } from './memoryRepository';
import { StorageApiClient } from './apiClient';
import {
  createApiRuntimeStorage,
  createMemoryRuntimeStorage,
  probeStorageBackend,
} from './runtimeStorage';

describe('RuntimeStorage & probeStorageBackend (#22)', () => {
  it('selects api backend when /api/health returns { ok: true }', async () => {
    const fetchMock = vi.fn(async () => new Response(JSON.stringify({ ok: true }), { status: 200 }));
    const storage = await probeStorageBackend({ fetchFn: fetchMock, baseUrl: '/api' });
    expect(storage.backend).toBe('api');
    expect(fetchMock).toHaveBeenCalledWith(
      '/api/health',
      expect.objectContaining({ method: 'GET' }),
    );
    expect(storage.getExportDownloadUrl('run-1')).toBe('/api/runs/run-1/export?download=1');
  });

  it('falls back cleanly to memory backend on network failure, non-200 status, or HTML fallback', async () => {
    const netFail = await probeStorageBackend({
      fetchFn: vi.fn(async () => {
        throw new Error('ECONNREFUSED');
      }),
    });
    expect(netFail.backend).toBe('memory');
    expect(netFail.getExportDownloadUrl('run-1')).toBeNull();

    const notFound = await probeStorageBackend({
      fetchFn: vi.fn(async () => new Response('Not Found', { status: 404 })),
    });
    expect(notFound.backend).toBe('memory');

    const htmlFallback = await probeStorageBackend({
      fetchFn: vi.fn(async () => new Response('<!doctype html>', { status: 200 })),
    });
    expect(htmlFallback.backend).toBe('memory');
  });

  it('round-trips runs, Float32Array checkpoints, and JSON export/import on memory and api backends', async () => {
    const mem = createMemoryRuntimeStorage();
    const run = await mem.createRun({
      name: 'Memory Run',
      corpusName: 'default',
      vocabSize: 4,
      config: { hiddenSize: 8 },
    });
    await mem.saveCheckpoint({
      runId: run.id,
      step: 5,
      loss: 1.25,
      learningRate: 0.2,
      context: 'the',
      topPredictions: [{ token: ' ', index: 0, probability: 0.7 }],
      weights: { W1: new Float32Array([1.5, -2.25]) },
    });
    const list = await mem.listCheckpoints(run.id);
    expect(list).toHaveLength(1);
    expect(Array.from(list[0].weights.W1)).toEqual([1.5, -2.25]);

    const exported = await mem.exportRun(run.id);
    const reimported = await mem.importRun(JSON.stringify(exported), {
      newRunId: 'mem-copy',
      newName: 'Copy',
    });
    expect(reimported.id).toBe('mem-copy');

    // Mock fetch backing InMemoryStorageRepository via StorageApiClient shape
    const backing = new InMemoryStorageRepository();
    const fakeClient = {
      listRuns: async () => backing.listRuns(),
      getRun: async (id: string) => {
        const r = backing.getRun(id);
        if (!r) throw new Error('404');
        return r;
      },
      createRun: async (input: Parameters<typeof backing.createRun>[0]) => backing.createRun(input),
      deleteRun: async (id: string) => backing.deleteRun(id),
      listCheckpoints: async (id: string) => backing.listCheckpoints(id),
      saveCheckpoint: async (input: Parameters<typeof backing.saveCheckpoint>[0]) =>
        backing.saveCheckpoint(input),
      exportRun: async (id: string) => backing.exportRunToJson(id),
      importRun: async (
        payload: Parameters<typeof backing.importRunFromJson>[0],
        options?: Parameters<typeof backing.importRunFromJson>[1],
      ) => backing.importRunFromJson(payload, options),
    } as unknown as StorageApiClient;

    const api = createApiRuntimeStorage(fakeClient, '/api');
    const apiRun = await api.createRun({
      name: 'API Run',
      corpusName: 'default',
      vocabSize: 4,
      config: { hiddenSize: 8 },
    });
    expect((await api.listRuns()).map((r) => r.id)).toContain(apiRun.id);
    expect(() => api.importRun('not json')).toThrow();
  });
});
