import type { TokenProbability } from '../telemetry/types';

/** JSON-serializable configuration snapshot for a training run. */
export type TrainingRunConfig = Record<string, unknown>;

/** Metadata for a persisted training run. */
export interface TrainingRunRecord {
  readonly id: string;
  readonly name: string;
  readonly createdAt: string;
  readonly corpusName: string;
  readonly vocabSize: number;
  readonly config: TrainingRunConfig;
}

/** Named float32 parameter tensors belonging to a checkpoint (e.g. C, W1, b1, W2, b2). */
export type WeightMap = Record<string, Float32Array>;

/** Exact JSON-serializable representation of a Float32Array weight tensor. */
export type SerializedWeightTensor =
  | {
      readonly dtype: 'float32';
      readonly length: number;
      readonly encoding: 'base64';
      readonly data: string;
    }
  | {
      readonly dtype: 'float32';
      readonly length: number;
      readonly encoding: 'f32-array';
      readonly data: readonly number[];
    };

/** Persisted training checkpoint metadata without weight tensors (for lazy loading). */
export interface CheckpointSummaryRecord {
  readonly id: string;
  readonly runId: string;
  readonly step: number;
  readonly loss: number;
  readonly learningRate: number;
  readonly context: string;
  readonly topPredictions: readonly TokenProbability[];
  readonly weightByteLength: number;
  readonly createdAt: string;
}

/** Health response returned by `GET /api/health`. */
export interface StorageHealthInfo {
  readonly ok: boolean;
  readonly backend?: string;
  readonly authRequired?: boolean;
}

/** Persisted training checkpoint at a given step, including exact float32 weights. */
export interface CheckpointRecord {
  readonly id: string;
  readonly runId: string;
  readonly step: number;
  readonly loss: number;
  readonly learningRate: number;
  readonly context: string;
  readonly topPredictions: readonly TokenProbability[];
  readonly weights: WeightMap;
  readonly createdAt: string;
}

/** JSON-safe representation of a CheckpointRecord for export/import and HTTP API transport. */
export interface SerializedCheckpointRecord {
  readonly id: string;
  readonly runId: string;
  readonly step: number;
  readonly loss: number;
  readonly learningRate: number;
  readonly context: string;
  readonly topPredictions: readonly TokenProbability[];
  readonly weights: Record<string, SerializedWeightTensor>;
  readonly createdAt: string;
}

/** Persisted sample/prediction generated from a checkpoint or training step. */
export interface SavedPredictionRecord {
  readonly id: string;
  readonly runId: string;
  readonly step: number;
  readonly prompt: string;
  readonly generatedText: string;
  readonly createdAt: string;
}

/** Portable JSON snapshot of a full training run and its checkpoints/predictions. */
export interface ExportedRunPayload {
  readonly schemaVersion: 1;
  readonly exportedAt: string;
  readonly run: TrainingRunRecord;
  readonly checkpoints: readonly SerializedCheckpointRecord[];
  readonly savedPredictions: readonly SavedPredictionRecord[];
}

export interface CreateTrainingRunInput {
  readonly id?: string;
  readonly name: string;
  readonly createdAt?: string;
  readonly corpusName: string;
  readonly vocabSize: number;
  readonly config: TrainingRunConfig;
}

export interface CreateCheckpointInput {
  readonly id?: string;
  readonly runId: string;
  readonly step: number;
  readonly loss: number;
  readonly learningRate: number;
  readonly context: string;
  readonly topPredictions: readonly TokenProbability[];
  readonly weights: WeightMap;
  readonly createdAt?: string;
}

export interface CreateSavedPredictionInput {
  readonly id?: string;
  readonly runId: string;
  readonly step: number;
  readonly prompt: string;
  readonly generatedText: string;
  readonly createdAt?: string;
}

export interface ImportRunOptions {
  /** Replace an existing run with the same target ID if it already exists. */
  readonly overwrite?: boolean;
  /** Override the imported run ID (regenerating child checkpoint/prediction IDs). */
  readonly newRunId?: string;
  /** Override the imported run display name. */
  readonly newName?: string;
}

/**
 * Runtime-agnostic persistence contract implemented by both
 * `InMemoryStorageRepository` (browser-safe) and `SqliteStorageRepository` (Node-only).
 */
export interface StorageRepository {
  createRun(input: CreateTrainingRunInput): TrainingRunRecord;
  getRun(runId: string): TrainingRunRecord | null;
  listRuns(): TrainingRunRecord[];
  deleteRun(runId: string): boolean;

  saveCheckpoint(input: CreateCheckpointInput): CheckpointRecord;
  getCheckpoint(checkpointId: string): CheckpointRecord | null;
  getCheckpointByStep(runId: string, step: number): CheckpointRecord | null;
  listCheckpoints(runId: string): CheckpointRecord[];
  listCheckpointSummaries(runId: string): CheckpointSummaryRecord[];

  savePrediction(input: CreateSavedPredictionInput): SavedPredictionRecord;
  listPredictions(runId: string): SavedPredictionRecord[];
  deletePrediction(predictionId: string): boolean;

  exportRunToJson(runId: string): ExportedRunPayload;
  importRunFromJson(payload: ExportedRunPayload | string, options?: ImportRunOptions): TrainingRunRecord;

  close(): void;
}

/**
 * Asynchronous persistence contract implemented by cloud backends such as
 * `MongoStorageRepository` (MongoDB Atlas via Netlify Functions).
 */
export interface AsyncStorageRepository {
  createRun(input: CreateTrainingRunInput): Promise<TrainingRunRecord>;
  getRun(runId: string): Promise<TrainingRunRecord | null>;
  listRuns(): Promise<TrainingRunRecord[]>;
  deleteRun(runId: string): Promise<boolean>;

  saveCheckpoint(input: CreateCheckpointInput): Promise<CheckpointRecord>;
  getCheckpoint(runId: string, checkpointId: string): Promise<CheckpointRecord | null>;
  getCheckpointByStep(runId: string, step: number): Promise<CheckpointRecord | null>;
  listCheckpoints(runId: string): Promise<CheckpointRecord[]>;
  listCheckpointSummaries(runId: string): Promise<CheckpointSummaryRecord[]>;

  savePrediction(input: CreateSavedPredictionInput): Promise<SavedPredictionRecord>;
  listPredictions(runId: string): Promise<SavedPredictionRecord[]>;
  deletePrediction(predictionId: string): Promise<boolean>;

  exportRunToJson(runId: string): Promise<ExportedRunPayload>;
  importRunFromJson(
    payload: ExportedRunPayload | string,
    options?: ImportRunOptions,
  ): Promise<TrainingRunRecord>;

  close(): Promise<void>;
}
