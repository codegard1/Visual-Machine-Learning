import { ApiClientError, StorageApiClient } from './apiClient';
import { InMemoryStorageRepository } from './memoryRepository';
import { parseExportedRunPayload, StorageValidationError } from './serialization';
import type {
  CheckpointRecord,
  CreateCheckpointInput,
  CreateTrainingRunInput,
  ExportedRunPayload,
  ImportRunOptions,
  TrainingRunRecord,
} from './types';

export type StorageBackendKind = 'api' | 'memory';

/**
 * Browser-safe unified persistence interface backed either by `/api/*`
 * (`SqliteStorageRepository` via `viteStoragePlugin`) or an in-memory fallback.
 */
export interface RuntimeStorage {
  readonly backend: StorageBackendKind;
  listRuns(): Promise<TrainingRunRecord[]>;
  getRun(runId: string): Promise<TrainingRunRecord | null>;
  createRun(input: CreateTrainingRunInput): Promise<TrainingRunRecord>;
  deleteRun(runId: string): Promise<boolean>;
  listCheckpoints(runId: string): Promise<CheckpointRecord[]>;
  saveCheckpoint(input: CreateCheckpointInput): Promise<CheckpointRecord>;
  exportRun(runId: string): Promise<ExportedRunPayload>;
  importRun(
    payload: ExportedRunPayload | string,
    options?: ImportRunOptions,
  ): Promise<TrainingRunRecord>;
  getExportDownloadUrl(runId: string): string | null;
}

export interface ProbeStorageOptions {
  readonly baseUrl?: string;
  readonly fetchFn?: typeof fetch;
  readonly timeoutMs?: number;
}

/** Wraps `StorageApiClient` behind the async `RuntimeStorage` contract. */
export function createApiRuntimeStorage(
  client: StorageApiClient = new StorageApiClient('/api'),
  baseUrl = '/api',
): RuntimeStorage {
  const normalizedBase = baseUrl.replace(/\/+$/, '');
  return {
    backend: 'api',
    listRuns: () => client.listRuns(),
    getRun: async (runId) => {
      try {
        return await client.getRun(runId);
      } catch (err) {
        if (err instanceof ApiClientError && err.status === 404) return null;
        throw err;
      }
    },
    createRun: (input) => client.createRun(input),
    deleteRun: (runId) => client.deleteRun(runId),
    listCheckpoints: (runId) => client.listCheckpoints(runId),
    saveCheckpoint: (input) => client.saveCheckpoint(input),
    exportRun: (runId) => client.exportRun(runId),
    importRun: (payload, options) => {
      const parsed =
        typeof payload === 'string' ? parseExportedRunPayload(payload) : parseExportedRunPayload(payload);
      return client.importRun(parsed, options);
    },
    getExportDownloadUrl: (runId) =>
      `${normalizedBase}/runs/${encodeURIComponent(runId)}/export?download=1`,
  };
}

/** Wraps browser-safe `InMemoryStorageRepository` behind the async `RuntimeStorage` contract. */
export function createMemoryRuntimeStorage(
  repo: InMemoryStorageRepository = new InMemoryStorageRepository(),
): RuntimeStorage {
  return {
    backend: 'memory',
    listRuns: async () => repo.listRuns(),
    getRun: async (runId) => repo.getRun(runId),
    createRun: async (input) => repo.createRun(input),
    deleteRun: async (runId) => repo.deleteRun(runId),
    listCheckpoints: async (runId) => repo.listCheckpoints(runId),
    saveCheckpoint: async (input) => repo.saveCheckpoint(input),
    exportRun: async (runId) => repo.exportRunToJson(runId),
    importRun: async (payload, options) => repo.importRunFromJson(payload, options),
    getExportDownloadUrl: () => null,
  };
}

/**
 * Probes `GET ${baseUrl}/health` at startup. Uses SQLite-backed `StorageApiClient`
 * when the Vite dev API middleware responds with `{ ok: true }`, and falls back
 * cleanly to `InMemoryStorageRepository` in static `dist/` builds or offline mode.
 */
export async function probeStorageBackend(
  options: ProbeStorageOptions = {},
): Promise<RuntimeStorage> {
  const baseUrl = (options.baseUrl ?? '/api').replace(/\/+$/, '');
  const fetchFn = options.fetchFn ?? globalThis.fetch;
  const timeoutMs = options.timeoutMs ?? 1500;

  if (typeof fetchFn !== 'function') {
    return createMemoryRuntimeStorage();
  }

  const controller = new AbortController();
  const timer = globalThis.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetchFn(`${baseUrl}/health`, {
      method: 'GET',
      signal: controller.signal,
    });
    if (!res.ok) return createMemoryRuntimeStorage();
    const text = await res.text();
    const parsed = JSON.parse(text) as unknown;
    if (
      typeof parsed === 'object' &&
      parsed !== null &&
      (parsed as { ok?: unknown }).ok === true
    ) {
      return createApiRuntimeStorage(new StorageApiClient(baseUrl), baseUrl);
    }
    return createMemoryRuntimeStorage();
  } catch (err) {
    if (err instanceof StorageValidationError) {
      throw err;
    }
    return createMemoryRuntimeStorage();
  } finally {
    globalThis.clearTimeout(timer);
  }
}
