import { ApiClientError, StorageApiClient } from './apiClient';
import { InMemoryStorageRepository } from './memoryRepository';
import { parseExportedRunPayload, StorageValidationError } from './serialization';
import type {
  CheckpointRecord,
  CheckpointSummaryRecord,
  CreateCheckpointInput,
  CreateTrainingRunInput,
  ExportedRunPayload,
  ImportRunOptions,
  StorageHealthInfo,
  TrainingRunRecord,
} from './types';

export type StorageBackendKind = 'api' | 'memory';

/**
 * Browser-safe unified persistence interface backed either by `/api/*`
 * (SQLite dev middleware or Netlify Functions + MongoDB Atlas) or an in-memory fallback.
 */
export interface RuntimeStorage {
  readonly backend: StorageBackendKind;
  readonly backendLabel?: string;
  readonly authRequired?: boolean;
  listRuns(): Promise<TrainingRunRecord[]>;
  getRun(runId: string): Promise<TrainingRunRecord | null>;
  createRun(input: CreateTrainingRunInput): Promise<TrainingRunRecord>;
  deleteRun(runId: string): Promise<boolean>;
  listCheckpoints(runId: string): Promise<CheckpointRecord[]>;
  listCheckpointSummaries(runId: string): Promise<CheckpointSummaryRecord[]>;
  getCheckpoint(runId: string, checkpointId: string): Promise<CheckpointRecord | null>;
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
  readonly getAuthToken?: () => Promise<string | null> | string | null;
}

export interface ApiRuntimeStorageOptions {
  readonly backendLabel?: string;
  readonly authRequired?: boolean;
}

/** Wraps `StorageApiClient` behind the async `RuntimeStorage` contract. */
export function createApiRuntimeStorage(
  client: StorageApiClient = new StorageApiClient('/api'),
  baseUrl = '/api',
  options: ApiRuntimeStorageOptions = {},
): RuntimeStorage {
  const normalizedBase = baseUrl.replace(/\/+$/, '');
  const authRequired = Boolean(options.authRequired);
  return {
    backend: 'api',
    backendLabel: options.backendLabel ?? 'SQLITE',
    authRequired,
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
    listCheckpointSummaries: (runId) => client.listCheckpointSummaries(runId),
    getCheckpoint: async (runId, checkpointId) => {
      try {
        return await client.getCheckpoint(runId, checkpointId);
      } catch (err) {
        if (err instanceof ApiClientError && err.status === 404) return null;
        throw err;
      }
    },
    saveCheckpoint: (input) => client.saveCheckpoint(input),
    exportRun: (runId) => client.exportRun(runId),
    importRun: (payload, options) => {
      const parsed =
        typeof payload === 'string' ? parseExportedRunPayload(payload) : parseExportedRunPayload(payload);
      return client.importRun(parsed, options);
    },
    // Authenticated cloud endpoints cannot use a plain anchor download (no Bearer header),
    // so return null when authRequired so PersistenceController fetches via authorized client.
    getExportDownloadUrl: (runId) =>
      authRequired ? null : `${normalizedBase}/runs/${encodeURIComponent(runId)}/export?download=1`,
  };
}

/** Wraps browser-safe `InMemoryStorageRepository` behind the async `RuntimeStorage` contract. */
export function createMemoryRuntimeStorage(
  repo: InMemoryStorageRepository = new InMemoryStorageRepository(),
  options: { readonly backendLabel?: string; readonly authRequired?: boolean } = {},
): RuntimeStorage {
  return {
    backend: 'memory',
    ...(options.backendLabel !== undefined ? { backendLabel: options.backendLabel } : {}),
    authRequired: Boolean(options.authRequired),
    listRuns: async () => repo.listRuns(),
    getRun: async (runId) => repo.getRun(runId),
    createRun: async (input) => repo.createRun(input),
    deleteRun: async (runId) => repo.deleteRun(runId),
    listCheckpoints: async (runId) => repo.listCheckpoints(runId),
    listCheckpointSummaries: async (runId) => repo.listCheckpointSummaries(runId),
    getCheckpoint: async (runId, checkpointId) => {
      const cp = repo.getCheckpoint(checkpointId);
      return cp && cp.runId === runId ? cp : null;
    },
    saveCheckpoint: async (input) => repo.saveCheckpoint(input),
    exportRun: async (runId) => repo.exportRunToJson(runId),
    importRun: async (payload, options) => repo.importRunFromJson(payload, options),
    getExportDownloadUrl: () => null,
  };
}

/** Probes `GET ${baseUrl}/health` and returns parsed health metadata or null if unreachable. */
export async function probeStorageHealth(
  options: ProbeStorageOptions = {},
): Promise<StorageHealthInfo | null> {
  const baseUrl = (options.baseUrl ?? '/api').replace(/\/+$/, '');
  const fetchFn = options.fetchFn ?? globalThis.fetch;
  const timeoutMs = options.timeoutMs ?? 5000;

  if (typeof fetchFn !== 'function') {
    return null;
  }

  const controller = new AbortController();
  const timer = globalThis.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetchFn(`${baseUrl}/health`, {
      method: 'GET',
      signal: controller.signal,
    });
    if (!res.ok) return null;
    const text = await res.text();
    const parsed = JSON.parse(text) as unknown;
    if (
      typeof parsed === 'object' &&
      parsed !== null &&
      (parsed as { ok?: unknown }).ok === true
    ) {
      const obj = parsed as Record<string, unknown>;
      return {
        ok: true,
        backend: typeof obj.backend === 'string' ? obj.backend : undefined,
        authRequired: typeof obj.authRequired === 'boolean' ? obj.authRequired : undefined,
      };
    }
    return null;
  } catch (err) {
    if (err instanceof StorageValidationError) {
      throw err;
    }
    return null;
  } finally {
    globalThis.clearTimeout(timer);
  }
}

/**
 * Probes `GET ${baseUrl}/health` at startup. Uses `StorageApiClient` when the API
 * responds with `{ ok: true }`, and falls back cleanly to `InMemoryStorageRepository`
 * in static `dist/` builds or offline mode.
 */
export async function probeStorageBackend(
  options: ProbeStorageOptions = {},
): Promise<RuntimeStorage> {
  const baseUrl = (options.baseUrl ?? '/api').replace(/\/+$/, '');
  const health = await probeStorageHealth(options);
  if (!health?.ok) {
    return createMemoryRuntimeStorage();
  }
  const backendLabel = health.backend ? health.backend.toUpperCase() : 'SQLITE';
  if (health.authRequired && !options.getAuthToken) {
    return createMemoryRuntimeStorage(undefined, { backendLabel: 'LOCAL', authRequired: true });
  }
  return createApiRuntimeStorage(
    new StorageApiClient({ baseUrl, getAuthToken: options.getAuthToken }),
    baseUrl,
    { backendLabel, authRequired: health.authRequired },
  );
}
