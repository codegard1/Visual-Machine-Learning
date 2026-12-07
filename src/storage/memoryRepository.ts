import {
  cloneJson,
  cloneWeightMap,
  computeWeightByteLength,
  deserializeCheckpoint,
  generateId,
  parseExportedRunPayload,
  requireNonEmptyString,
  requireNonNegativeInt,
  requireNumber,
  requireString,
  serializeCheckpoint,
  StorageConflictError,
  StorageNotFoundError,
  validateConfig,
  validateTopPredictions,
} from './serialization';
import type {
  CheckpointRecord,
  CheckpointSummaryRecord,
  CreateCheckpointInput,
  CreateSavedPredictionInput,
  CreateTrainingRunInput,
  ExportedRunPayload,
  ImportRunOptions,
  SavedPredictionRecord,
  StorageRepository,
  TrainingRunRecord,
} from './types';

/**
 * Browser-safe in-memory implementation of `StorageRepository`.
 * Used for standalone browser runs, unit tests, and client-side state without Node/SQLite.
 */
export class InMemoryStorageRepository implements StorageRepository {
  private readonly runs = new Map<string, TrainingRunRecord>();
  private readonly checkpoints = new Map<string, CheckpointRecord>();
  private readonly predictions = new Map<string, SavedPredictionRecord>();

  createRun(input: CreateTrainingRunInput): TrainingRunRecord {
    const id = input.id !== undefined ? requireNonEmptyString(input.id, 'id') : generateId();
    if (this.runs.has(id)) {
      throw new StorageConflictError(`Training run "${id}" already exists`);
    }
    const record: TrainingRunRecord = {
      id,
      name: requireNonEmptyString(input.name, 'name'),
      createdAt: input.createdAt !== undefined ? requireNonEmptyString(input.createdAt, 'createdAt') : new Date().toISOString(),
      corpusName: requireNonEmptyString(input.corpusName, 'corpusName'),
      vocabSize: requireNonNegativeInt(input.vocabSize, 'vocabSize'),
      config: validateConfig(input.config, 'config'),
    };
    this.runs.set(id, record);
    return cloneRun(record);
  }

  getRun(runId: string): TrainingRunRecord | null {
    const run = this.runs.get(runId);
    return run ? cloneRun(run) : null;
  }

  listRuns(): TrainingRunRecord[] {
    return Array.from(this.runs.values())
      .sort((a, b) => b.createdAt.localeCompare(a.createdAt) || b.id.localeCompare(a.id))
      .map(cloneRun);
  }

  deleteRun(runId: string): boolean {
    if (!this.runs.delete(runId)) return false;
    for (const [cpId, cp] of this.checkpoints.entries()) {
      if (cp.runId === runId) this.checkpoints.delete(cpId);
    }
    for (const [predId, pred] of this.predictions.entries()) {
      if (pred.runId === runId) this.predictions.delete(predId);
    }
    return true;
  }

  saveCheckpoint(input: CreateCheckpointInput): CheckpointRecord {
    const runId = requireNonEmptyString(input.runId, 'runId');
    if (!this.runs.has(runId)) {
      throw new StorageNotFoundError(`Training run "${runId}" does not exist`);
    }
    const id = input.id !== undefined ? requireNonEmptyString(input.id, 'id') : generateId();
    if (this.checkpoints.has(id)) {
      throw new StorageConflictError(`Checkpoint "${id}" already exists`);
    }
    const record: CheckpointRecord = {
      id,
      runId,
      step: requireNonNegativeInt(input.step, 'step'),
      loss: requireNumber(input.loss, 'loss'),
      learningRate: requireNumber(input.learningRate, 'learningRate'),
      context: requireString(input.context, 'context'),
      topPredictions: validateTopPredictions(input.topPredictions, 'topPredictions'),
      weights: cloneWeightMap(input.weights),
      createdAt: input.createdAt !== undefined ? requireNonEmptyString(input.createdAt, 'createdAt') : new Date().toISOString(),
    };
    this.checkpoints.set(id, record);
    return cloneCheckpoint(record);
  }

  getCheckpoint(checkpointId: string): CheckpointRecord | null {
    const cp = this.checkpoints.get(checkpointId);
    return cp ? cloneCheckpoint(cp) : null;
  }

  getCheckpointByStep(runId: string, step: number): CheckpointRecord | null {
    let found: CheckpointRecord | null = null;
    for (const cp of this.checkpoints.values()) {
      if (cp.runId === runId && cp.step === step) {
        if (!found || cp.createdAt < found.createdAt) {
          found = cp;
        }
      }
    }
    return found ? cloneCheckpoint(found) : null;
  }

  listCheckpoints(runId: string): CheckpointRecord[] {
    return Array.from(this.checkpoints.values())
      .filter((cp) => cp.runId === runId)
      .sort((a, b) => a.step - b.step || a.createdAt.localeCompare(b.createdAt) || a.id.localeCompare(b.id))
      .map(cloneCheckpoint);
  }

  listCheckpointSummaries(runId: string): CheckpointSummaryRecord[] {
    return Array.from(this.checkpoints.values())
      .filter((cp) => cp.runId === runId)
      .sort((a, b) => a.step - b.step || a.createdAt.localeCompare(b.createdAt) || a.id.localeCompare(b.id))
      .map(toCheckpointSummary);
  }

  savePrediction(input: CreateSavedPredictionInput): SavedPredictionRecord {
    const runId = requireNonEmptyString(input.runId, 'runId');
    if (!this.runs.has(runId)) {
      throw new StorageNotFoundError(`Training run "${runId}" does not exist`);
    }
    const id = input.id !== undefined ? requireNonEmptyString(input.id, 'id') : generateId();
    if (this.predictions.has(id)) {
      throw new StorageConflictError(`Saved prediction "${id}" already exists`);
    }
    const record: SavedPredictionRecord = {
      id,
      runId,
      step: requireNonNegativeInt(input.step, 'step'),
      prompt: requireString(input.prompt, 'prompt'),
      generatedText: requireString(input.generatedText, 'generatedText'),
      createdAt: input.createdAt !== undefined ? requireNonEmptyString(input.createdAt, 'createdAt') : new Date().toISOString(),
    };
    this.predictions.set(id, record);
    return { ...record };
  }

  listPredictions(runId: string): SavedPredictionRecord[] {
    return Array.from(this.predictions.values())
      .filter((p) => p.runId === runId)
      .sort((a, b) => a.step - b.step || a.createdAt.localeCompare(b.createdAt) || a.id.localeCompare(b.id))
      .map((p) => ({ ...p }));
  }

  deletePrediction(predictionId: string): boolean {
    return this.predictions.delete(predictionId);
  }

  exportRunToJson(runId: string): ExportedRunPayload {
    const run = this.getRun(runId);
    if (!run) {
      throw new StorageNotFoundError(`Training run "${runId}" not found`);
    }
    const checkpoints = this.listCheckpoints(runId).map(serializeCheckpoint);
    const savedPredictions = this.listPredictions(runId);
    return {
      schemaVersion: 1,
      exportedAt: new Date().toISOString(),
      run,
      checkpoints,
      savedPredictions,
    };
  }

  importRunFromJson(payload: ExportedRunPayload | string, options: ImportRunOptions = {}): TrainingRunRecord {
    const parsed = parseExportedRunPayload(payload);
    const targetRunId = options.newRunId !== undefined
      ? requireNonEmptyString(options.newRunId, 'options.newRunId')
      : parsed.run.id;
    const remappingId = targetRunId !== parsed.run.id;
    const overwrite = Boolean(options.overwrite);

    if (this.runs.has(targetRunId) && !overwrite) {
      throw new StorageConflictError(`Training run "${targetRunId}" already exists (pass overwrite: true to replace)`);
    }

    const nextRun: TrainingRunRecord = {
      id: targetRunId,
      name: options.newName !== undefined ? requireNonEmptyString(options.newName, 'options.newName') : parsed.run.name,
      createdAt: parsed.run.createdAt,
      corpusName: parsed.run.corpusName,
      vocabSize: parsed.run.vocabSize,
      config: cloneJson(parsed.run.config),
    };

    const nextCheckpoints: CheckpointRecord[] = parsed.checkpoints.map((cp) => {
      const decoded = deserializeCheckpoint(cp);
      const cpId = remappingId ? generateId() : decoded.id;
      if (!overwrite && !remappingId && this.checkpoints.has(cpId)) {
        throw new StorageConflictError(`Checkpoint "${cpId}" already exists`);
      }
      return {
        ...decoded,
        id: cpId,
        runId: targetRunId,
      };
    });

    const nextPredictions: SavedPredictionRecord[] = parsed.savedPredictions.map((pred) => {
      const predId = remappingId ? generateId() : pred.id;
      if (!overwrite && !remappingId && this.predictions.has(predId)) {
        throw new StorageConflictError(`Saved prediction "${predId}" already exists`);
      }
      return {
        ...pred,
        id: predId,
        runId: targetRunId,
      };
    });

    // All validation succeeded — apply atomically.
    if (overwrite) {
      this.deleteRun(targetRunId);
      for (const cp of nextCheckpoints) this.checkpoints.delete(cp.id);
      for (const pred of nextPredictions) this.predictions.delete(pred.id);
    }

    this.runs.set(nextRun.id, nextRun);
    for (const cp of nextCheckpoints) {
      this.checkpoints.set(cp.id, cp);
    }
    for (const pred of nextPredictions) {
      this.predictions.set(pred.id, pred);
    }

    return cloneRun(nextRun);
  }

  close(): void {
    // Nothing to release for in-memory storage.
  }
}

function cloneRun(run: TrainingRunRecord): TrainingRunRecord {
  return {
    ...run,
    config: cloneJson(run.config),
  };
}

function cloneCheckpoint(cp: CheckpointRecord): CheckpointRecord {
  return {
    ...cp,
    topPredictions: cloneJson(cp.topPredictions),
    weights: cloneWeightMap(cp.weights),
  };
}

function toCheckpointSummary(cp: CheckpointRecord): CheckpointSummaryRecord {
  return {
    id: cp.id,
    runId: cp.runId,
    step: cp.step,
    loss: cp.loss,
    learningRate: cp.learningRate,
    context: cp.context,
    topPredictions: cloneJson(cp.topPredictions),
    weightByteLength: computeWeightByteLength(cp.weights),
    createdAt: cp.createdAt,
  };
}
