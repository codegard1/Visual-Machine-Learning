import fs from 'node:fs';
import path from 'node:path';
import { DatabaseSync, type StatementSync } from 'node:sqlite';
import type { TokenProbability } from '../telemetry/types';
import {
  cloneJson,
  decodeWeightsFromBinary,
  deserializeCheckpoint,
  encodeWeightsToBinary,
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
} from './serialization.ts';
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
  TrainingRunConfig,
  TrainingRunRecord,
} from './types';

export const DEFAULT_DB_PATH = 'data/telemetry.db';

interface RunRow {
  readonly id: string;
  readonly name: string;
  readonly created_at: string;
  readonly corpus_name: string;
  readonly vocab_size: number;
  readonly config_json: string;
}

interface CheckpointRow {
  readonly id: string;
  readonly run_id: string;
  readonly step: number;
  readonly loss: number;
  readonly learning_rate: number;
  readonly context: string;
  readonly top_predictions_json: string;
  readonly weights_blob: Uint8Array;
  readonly created_at: string;
}

interface CheckpointSummaryRow {
  readonly id: string;
  readonly run_id: string;
  readonly step: number;
  readonly loss: number;
  readonly learning_rate: number;
  readonly context: string;
  readonly top_predictions_json: string;
  readonly weight_byte_length: number;
  readonly created_at: string;
}

interface SavedPredictionRow {
  readonly id: string;
  readonly run_id: string;
  readonly step: number;
  readonly prompt: string;
  readonly generated_text: string;
  readonly created_at: string;
}

const SCHEMA_SQL = `
  CREATE TABLE IF NOT EXISTS training_runs (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    corpus_name TEXT NOT NULL,
    vocab_size INTEGER NOT NULL,
    config_json TEXT NOT NULL
  );

  CREATE TABLE IF NOT EXISTS checkpoints (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    step INTEGER NOT NULL,
    loss REAL NOT NULL,
    learning_rate REAL NOT NULL,
    context TEXT NOT NULL,
    top_predictions_json TEXT NOT NULL,
    weights_blob BLOB NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES training_runs(id) ON DELETE CASCADE
  );

  CREATE INDEX IF NOT EXISTS idx_checkpoints_run_step
    ON checkpoints(run_id, step);

  CREATE TABLE IF NOT EXISTS saved_predictions (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    step INTEGER NOT NULL,
    prompt TEXT NOT NULL,
    generated_text TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES training_runs(id) ON DELETE CASCADE
  );

  CREATE INDEX IF NOT EXISTS idx_saved_predictions_run_step
    ON saved_predictions(run_id, step);
`;

/**
 * Node-only SQLite3 implementation of `StorageRepository` using built-in `node:sqlite`.
 * Never import this module from browser code.
 */
export class SqliteStorageRepository implements StorageRepository {
  readonly dbPath: string;
  private readonly db: DatabaseSync;
  private closed = false;
  private savepointCounter = 0;

  private readonly insertRunStmt: StatementSync;
  private readonly getRunStmt: StatementSync;
  private readonly listRunsStmt: StatementSync;
  private readonly deleteRunStmt: StatementSync;

  private readonly insertCheckpointStmt: StatementSync;
  private readonly getCheckpointStmt: StatementSync;
  private readonly getCheckpointByStepStmt: StatementSync;
  private readonly listCheckpointsStmt: StatementSync;
  private readonly listCheckpointSummariesStmt: StatementSync;
  private readonly deleteCheckpointStmt: StatementSync;

  private readonly insertPredictionStmt: StatementSync;
  private readonly listPredictionsStmt: StatementSync;
  private readonly deletePredictionStmt: StatementSync;

  constructor(dbPath: string = DEFAULT_DB_PATH) {
    this.dbPath = dbPath;
    if (dbPath !== ':memory:') {
      fs.mkdirSync(path.dirname(dbPath), { recursive: true });
    }

    this.db = new DatabaseSync(dbPath, {
      enableForeignKeyConstraints: true,
      timeout: 5000,
    });
    this.db.exec(`
      PRAGMA journal_mode = WAL;
      PRAGMA foreign_keys = ON;
      PRAGMA synchronous = NORMAL;
      PRAGMA busy_timeout = 5000;
    `);
    this.db.exec(SCHEMA_SQL);

    this.insertRunStmt = this.db.prepare(
      `INSERT INTO training_runs (id, name, created_at, corpus_name, vocab_size, config_json)
       VALUES (?, ?, ?, ?, ?, ?)`,
    );
    this.getRunStmt = this.db.prepare(
      `SELECT id, name, created_at, corpus_name, vocab_size, config_json
       FROM training_runs
       WHERE id = ?`,
    );
    this.listRunsStmt = this.db.prepare(
      `SELECT id, name, created_at, corpus_name, vocab_size, config_json
       FROM training_runs
       ORDER BY created_at DESC, id DESC`,
    );
    this.deleteRunStmt = this.db.prepare(`DELETE FROM training_runs WHERE id = ?`);

    this.insertCheckpointStmt = this.db.prepare(
      `INSERT INTO checkpoints (
         id, run_id, step, loss, learning_rate, context, top_predictions_json, weights_blob, created_at
       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    );
    this.getCheckpointStmt = this.db.prepare(
      `SELECT id, run_id, step, loss, learning_rate, context, top_predictions_json, weights_blob, created_at
       FROM checkpoints
       WHERE id = ?`,
    );
    this.getCheckpointByStepStmt = this.db.prepare(
      `SELECT id, run_id, step, loss, learning_rate, context, top_predictions_json, weights_blob, created_at
       FROM checkpoints
       WHERE run_id = ? AND step = ?
       ORDER BY created_at ASC, id ASC
       LIMIT 1`,
    );
    this.listCheckpointsStmt = this.db.prepare(
      `SELECT id, run_id, step, loss, learning_rate, context, top_predictions_json, weights_blob, created_at
       FROM checkpoints
       WHERE run_id = ?
       ORDER BY step ASC, created_at ASC, id ASC`,
    );
    this.listCheckpointSummariesStmt = this.db.prepare(
      `SELECT id, run_id, step, loss, learning_rate, context, top_predictions_json,
              LENGTH(weights_blob) AS weight_byte_length, created_at
       FROM checkpoints
       WHERE run_id = ?
       ORDER BY step ASC, created_at ASC, id ASC`,
    );
    this.deleteCheckpointStmt = this.db.prepare(`DELETE FROM checkpoints WHERE id = ?`);

    this.insertPredictionStmt = this.db.prepare(
      `INSERT INTO saved_predictions (id, run_id, step, prompt, generated_text, created_at)
       VALUES (?, ?, ?, ?, ?, ?)`,
    );
    this.listPredictionsStmt = this.db.prepare(
      `SELECT id, run_id, step, prompt, generated_text, created_at
       FROM saved_predictions
       WHERE run_id = ?
       ORDER BY step ASC, created_at ASC, id ASC`,
    );
    this.deletePredictionStmt = this.db.prepare(`DELETE FROM saved_predictions WHERE id = ?`);
  }

  private runInTransaction<T>(fn: () => T): T {
    const savepoint = this.db.isTransaction ? `sp_${++this.savepointCounter}` : null;
    this.db.exec(savepoint ? `SAVEPOINT ${savepoint}` : 'BEGIN');
    try {
      const result = fn();
      this.db.exec(savepoint ? `RELEASE SAVEPOINT ${savepoint}` : 'COMMIT');
      return result;
    } catch (err) {
      if (this.db.isOpen && this.db.isTransaction) {
        this.db.exec(
          savepoint
            ? `ROLLBACK TO SAVEPOINT ${savepoint}; RELEASE SAVEPOINT ${savepoint}`
            : 'ROLLBACK',
        );
      }
      throw err;
    }
  }

  getPragmas(): { journalMode: string; foreignKeys: number } {
    const journalRow = this.db.prepare('PRAGMA journal_mode').get() as
      | { journal_mode?: string }
      | undefined;
    const fkRow = this.db.prepare('PRAGMA foreign_keys').get() as
      | { foreign_keys?: number }
      | undefined;
    return {
      journalMode: String(journalRow?.journal_mode ?? ''),
      foreignKeys: Number(fkRow?.foreign_keys ?? 0),
    };
  }

  createRun(input: CreateTrainingRunInput): TrainingRunRecord {
    const id = input.id !== undefined ? requireNonEmptyString(input.id, 'id') : generateId();
    const name = requireNonEmptyString(input.name, 'name');
    const createdAt =
      input.createdAt !== undefined
        ? requireNonEmptyString(input.createdAt, 'createdAt')
        : new Date().toISOString();
    const corpusName = requireNonEmptyString(input.corpusName, 'corpusName');
    const vocabSize = requireNonNegativeInt(input.vocabSize, 'vocabSize');
    const config = validateConfig(input.config, 'config');

    try {
      this.insertRunStmt.run(id, name, createdAt, corpusName, vocabSize, JSON.stringify(config));
    } catch (err) {
      if (isConstraintError(err)) {
        throw new StorageConflictError(`Training run "${id}" already exists`);
      }
      throw err;
    }

    return { id, name, createdAt, corpusName, vocabSize, config };
  }

  getRun(runId: string): TrainingRunRecord | null {
    const row = this.getRunStmt.get(runId) as unknown as RunRow | undefined;
    return row ? mapRunRow(row) : null;
  }

  listRuns(): TrainingRunRecord[] {
    const rows = this.listRunsStmt.all() as unknown as RunRow[];
    return rows.map(mapRunRow);
  }

  deleteRun(runId: string): boolean {
    const info = this.deleteRunStmt.run(runId);
    return Number(info.changes) > 0;
  }

  saveCheckpoint(input: CreateCheckpointInput): CheckpointRecord {
    const runId = requireNonEmptyString(input.runId, 'runId');
    if (!this.getRunStmt.get(runId)) {
      throw new StorageNotFoundError(`Training run "${runId}" does not exist`);
    }

    const id = input.id !== undefined ? requireNonEmptyString(input.id, 'id') : generateId();
    const step = requireNonNegativeInt(input.step, 'step');
    const loss = requireNumber(input.loss, 'loss');
    const learningRate = requireNumber(input.learningRate, 'learningRate');
    const context = requireString(input.context, 'context');
    const topPredictions = validateTopPredictions(input.topPredictions, 'topPredictions');
    const createdAt =
      input.createdAt !== undefined
        ? requireNonEmptyString(input.createdAt, 'createdAt')
        : new Date().toISOString();

    const encoded = encodeWeightsToBinary(input.weights);

    try {
      this.insertCheckpointStmt.run(
        id,
        runId,
        step,
        loss,
        learningRate,
        context,
        JSON.stringify(topPredictions),
        encoded,
        createdAt,
      );
    } catch (err) {
      if (isConstraintError(err)) {
        throw new StorageConflictError(`Checkpoint "${id}" already exists`);
      }
      throw err;
    }

    return {
      id,
      runId,
      step,
      loss,
      learningRate,
      context,
      topPredictions,
      weights: decodeWeightsFromBinary(encoded),
      createdAt,
    };
  }

  getCheckpoint(checkpointId: string): CheckpointRecord | null {
    const row = this.getCheckpointStmt.get(checkpointId) as unknown as CheckpointRow | undefined;
    return row ? mapCheckpointRow(row) : null;
  }

  getCheckpointByStep(runId: string, step: number): CheckpointRecord | null {
    const row = this.getCheckpointByStepStmt.get(runId, step) as unknown as CheckpointRow | undefined;
    return row ? mapCheckpointRow(row) : null;
  }

  listCheckpoints(runId: string): CheckpointRecord[] {
    const rows = this.listCheckpointsStmt.all(runId) as unknown as CheckpointRow[];
    return rows.map(mapCheckpointRow);
  }

  listCheckpointSummaries(runId: string): CheckpointSummaryRecord[] {
    const rows = this.listCheckpointSummariesStmt.all(runId) as unknown as CheckpointSummaryRow[];
    return rows.map(mapCheckpointSummaryRow);
  }

  savePrediction(input: CreateSavedPredictionInput): SavedPredictionRecord {
    const runId = requireNonEmptyString(input.runId, 'runId');
    if (!this.getRunStmt.get(runId)) {
      throw new StorageNotFoundError(`Training run "${runId}" does not exist`);
    }

    const id = input.id !== undefined ? requireNonEmptyString(input.id, 'id') : generateId();
    const step = requireNonNegativeInt(input.step, 'step');
    const prompt = requireString(input.prompt, 'prompt');
    const generatedText = requireString(input.generatedText, 'generatedText');
    const createdAt =
      input.createdAt !== undefined
        ? requireNonEmptyString(input.createdAt, 'createdAt')
        : new Date().toISOString();

    try {
      this.insertPredictionStmt.run(id, runId, step, prompt, generatedText, createdAt);
    } catch (err) {
      if (isConstraintError(err)) {
        throw new StorageConflictError(`Saved prediction "${id}" already exists`);
      }
      throw err;
    }

    return { id, runId, step, prompt, generatedText, createdAt };
  }

  listPredictions(runId: string): SavedPredictionRecord[] {
    const rows = this.listPredictionsStmt.all(runId) as unknown as SavedPredictionRow[];
    return rows.map(mapPredictionRow);
  }

  deletePrediction(predictionId: string): boolean {
    const info = this.deletePredictionStmt.run(predictionId);
    return Number(info.changes) > 0;
  }

  exportRunToJson(runId: string): ExportedRunPayload {
    return this.runInTransaction((): ExportedRunPayload => {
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
    });
  }

  importRunFromJson(payload: ExportedRunPayload | string, options: ImportRunOptions = {}): TrainingRunRecord {
    return this.runInTransaction((): TrainingRunRecord => {
      const parsed = parseExportedRunPayload(payload);
      const targetRunId =
        options.newRunId !== undefined
          ? requireNonEmptyString(options.newRunId, 'options.newRunId')
          : parsed.run.id;
      const remappingId = targetRunId !== parsed.run.id;
      const overwrite = Boolean(options.overwrite);

      const existing = this.getRunStmt.get(targetRunId);
      if (existing && !overwrite) {
        throw new StorageConflictError(
          `Training run "${targetRunId}" already exists (pass overwrite: true to replace)`,
        );
      }

      const nextRun: TrainingRunRecord = {
        id: targetRunId,
        name:
          options.newName !== undefined
            ? requireNonEmptyString(options.newName, 'options.newName')
            : parsed.run.name,
        createdAt: parsed.run.createdAt,
        corpusName: parsed.run.corpusName,
        vocabSize: parsed.run.vocabSize,
        config: cloneJson(parsed.run.config),
      };

      const decodedCheckpoints = parsed.checkpoints.map((cp) => {
        const decoded = deserializeCheckpoint(cp);
        return {
          ...decoded,
          id: remappingId ? generateId() : decoded.id,
          runId: targetRunId,
        };
      });

      const nextPredictions = parsed.savedPredictions.map((pred) => ({
        ...pred,
        id: remappingId ? generateId() : pred.id,
        runId: targetRunId,
      }));

      if (overwrite) {
        if (existing) {
          this.deleteRunStmt.run(targetRunId);
        }
        for (const cp of decodedCheckpoints) {
          this.deleteCheckpointStmt.run(cp.id);
        }
        for (const pred of nextPredictions) {
          this.deletePredictionStmt.run(pred.id);
        }
      }

      try {
        this.insertRunStmt.run(
          nextRun.id,
          nextRun.name,
          nextRun.createdAt,
          nextRun.corpusName,
          nextRun.vocabSize,
          JSON.stringify(nextRun.config),
        );

        for (const cp of decodedCheckpoints) {
          const encoded = encodeWeightsToBinary(cp.weights);
          this.insertCheckpointStmt.run(
            cp.id,
            cp.runId,
            cp.step,
            cp.loss,
            cp.learningRate,
            cp.context,
            JSON.stringify(cp.topPredictions),
            encoded,
            cp.createdAt,
          );
        }

        for (const pred of nextPredictions) {
          this.insertPredictionStmt.run(
            pred.id,
            pred.runId,
            pred.step,
            pred.prompt,
            pred.generatedText,
            pred.createdAt,
          );
        }
      } catch (err) {
        if (isConstraintError(err)) {
          throw new StorageConflictError(
            `Conflict while importing training run "${targetRunId}": ${(err as Error).message}`,
          );
        }
        throw err;
      }

      return nextRun;
    });
  }

  close(): void {
    if (this.closed) return;
    this.closed = true;
    if (this.db.isOpen) {
      this.db.close();
    }
  }
}

function mapRunRow(row: RunRow): TrainingRunRecord {
  return {
    id: row.id,
    name: row.name,
    createdAt: row.created_at,
    corpusName: row.corpus_name,
    vocabSize: row.vocab_size,
    config: JSON.parse(row.config_json) as TrainingRunConfig,
  };
}

function mapCheckpointRow(row: CheckpointRow): CheckpointRecord {
  const blob = row.weights_blob;
  const bytes =
    blob instanceof Uint8Array
      ? new Uint8Array(blob.buffer, blob.byteOffset, blob.byteLength)
      : new Uint8Array(0);
  return {
    id: row.id,
    runId: row.run_id,
    step: row.step,
    loss: row.loss,
    learningRate: row.learning_rate,
    context: row.context,
    topPredictions: JSON.parse(row.top_predictions_json) as TokenProbability[],
    weights: decodeWeightsFromBinary(bytes),
    createdAt: row.created_at,
  };
}

function mapCheckpointSummaryRow(row: CheckpointSummaryRow): CheckpointSummaryRecord {
  return {
    id: row.id,
    runId: row.run_id,
    step: row.step,
    loss: row.loss,
    learningRate: row.learning_rate,
    context: row.context,
    topPredictions: JSON.parse(row.top_predictions_json) as TokenProbability[],
    weightByteLength: row.weight_byte_length,
    createdAt: row.created_at,
  };
}

function mapPredictionRow(row: SavedPredictionRow): SavedPredictionRecord {
  return {
    id: row.id,
    runId: row.run_id,
    step: row.step,
    prompt: row.prompt,
    generatedText: row.generated_text,
    createdAt: row.created_at,
  };
}

const SQLITE_CONSTRAINT = 19;

function isConstraintError(err: unknown): boolean {
  if (typeof err !== 'object' || err === null) return false;
  const sqliteErr = err as { code?: unknown; errcode?: unknown; errstr?: unknown };
  if (typeof sqliteErr.errcode === 'number' && (sqliteErr.errcode & 0xff) === SQLITE_CONSTRAINT) {
    return true;
  }
  if (sqliteErr.errstr === 'constraint failed') {
    return true;
  }
  return typeof sqliteErr.code === 'string' && sqliteErr.code.startsWith('SQLITE_CONSTRAINT');
}
