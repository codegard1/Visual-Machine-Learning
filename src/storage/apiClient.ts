import { deserializeCheckpoint, serializeWeights } from './serialization';
import type {
  CheckpointRecord,
  CheckpointSummaryRecord,
  CreateCheckpointInput,
  CreateSavedPredictionInput,
  CreateTrainingRunInput,
  ExportedRunPayload,
  ImportRunOptions,
  SavedPredictionRecord,
  SerializedCheckpointRecord,
  TrainingRunRecord,
} from './types';

export interface StorageApiClientOptions {
  readonly baseUrl?: string;
  readonly getAuthToken?: () => Promise<string | null> | string | null;
}

export class ApiClientError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = 'ApiClientError';
    this.status = status;
  }
}

/**
 * Browser-safe HTTP client for the storage API (`/api/*`, backed by either
 * the Vite dev SQLite middleware or Netlify Functions + MongoDB Atlas).
 * Never imports Node, `better-sqlite3`, or `mongodb`.
 */
export class StorageApiClient {
  private readonly baseUrl: string;
  private readonly getAuthToken?: () => Promise<string | null> | string | null;

  constructor(baseUrlOrOptions: string | StorageApiClientOptions = '/api') {
    if (typeof baseUrlOrOptions === 'string') {
      this.baseUrl = baseUrlOrOptions.replace(/\/+$/, '');
    } else {
      this.baseUrl = (baseUrlOrOptions.baseUrl ?? '/api').replace(/\/+$/, '');
      this.getAuthToken = baseUrlOrOptions.getAuthToken;
    }
  }

  async listRuns(): Promise<TrainingRunRecord[]> {
    const data = await this.request<{ runs: TrainingRunRecord[] }>('GET', '/runs');
    return data.runs;
  }

  async getRun(runId: string): Promise<TrainingRunRecord> {
    const data = await this.request<{ run: TrainingRunRecord }>('GET', `/runs/${encodeURIComponent(runId)}`);
    return data.run;
  }

  async createRun(input: CreateTrainingRunInput): Promise<TrainingRunRecord> {
    const data = await this.request<{ run: TrainingRunRecord }>('POST', '/runs', input);
    return data.run;
  }

  async deleteRun(runId: string): Promise<boolean> {
    const data = await this.request<{ deleted: boolean }>('DELETE', `/runs/${encodeURIComponent(runId)}`);
    return data.deleted;
  }

  async listCheckpoints(runId: string): Promise<CheckpointRecord[]> {
    const data = await this.request<{ checkpoints: SerializedCheckpointRecord[] }>(
      'GET',
      `/runs/${encodeURIComponent(runId)}/checkpoints`,
    );
    return data.checkpoints.map(deserializeCheckpoint);
  }

  async listCheckpointSummaries(runId: string): Promise<CheckpointSummaryRecord[]> {
    const data = await this.request<{ checkpoints: CheckpointSummaryRecord[] }>(
      'GET',
      `/runs/${encodeURIComponent(runId)}/checkpoints?summary=1`,
    );
    return data.checkpoints;
  }

  async getCheckpoint(runId: string, checkpointId: string): Promise<CheckpointRecord> {
    const data = await this.request<{ checkpoint: SerializedCheckpointRecord }>(
      'GET',
      `/runs/${encodeURIComponent(runId)}/checkpoints/${encodeURIComponent(checkpointId)}`,
    );
    return deserializeCheckpoint(data.checkpoint);
  }

  async saveCheckpoint(input: CreateCheckpointInput): Promise<CheckpointRecord> {
    const body = {
      ...input,
      weights: serializeWeights(input.weights),
    };
    const data = await this.request<{ checkpoint: SerializedCheckpointRecord }>(
      'POST',
      `/runs/${encodeURIComponent(input.runId)}/checkpoints`,
      body,
    );
    return deserializeCheckpoint(data.checkpoint);
  }

  async listPredictions(runId: string): Promise<SavedPredictionRecord[]> {
    const data = await this.request<{ predictions: SavedPredictionRecord[] }>(
      'GET',
      `/runs/${encodeURIComponent(runId)}/predictions`,
    );
    return data.predictions;
  }

  async savePrediction(input: CreateSavedPredictionInput): Promise<SavedPredictionRecord> {
    const data = await this.request<{ prediction: SavedPredictionRecord }>(
      'POST',
      `/runs/${encodeURIComponent(input.runId)}/predictions`,
      input,
    );
    return data.prediction;
  }

  async exportRun(runId: string): Promise<ExportedRunPayload> {
    return this.request<ExportedRunPayload>('GET', `/runs/${encodeURIComponent(runId)}/export`);
  }

  async importRun(payload: ExportedRunPayload, options?: ImportRunOptions): Promise<TrainingRunRecord> {
    const data = await this.request<{ run: TrainingRunRecord }>('POST', '/runs/import', { payload, options });
    return data.run;
  }

  private async request<T>(method: string, path: string, body?: unknown): Promise<T> {
    const headers: Record<string, string> = {};
    if (body !== undefined) {
      headers['Content-Type'] = 'application/json';
    }
    if (this.getAuthToken) {
      const token = await this.getAuthToken();
      if (token) {
        headers['Authorization'] = `Bearer ${token}`;
      }
    }
    const response = await fetch(`${this.baseUrl}${path}`, {
      method,
      headers: Object.keys(headers).length > 0 ? headers : undefined,
      body: body !== undefined ? JSON.stringify(body) : undefined,
    });
    const text = await response.text();
    const parsed = text.length > 0 ? (JSON.parse(text) as Record<string, unknown>) : {};
    if (!response.ok) {
      const msg = typeof parsed.error === 'string' ? parsed.error : `Request failed with status ${response.status}`;
      throw new ApiClientError(response.status, msg);
    }
    return parsed as T;
  }
}
