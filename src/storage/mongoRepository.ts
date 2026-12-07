import { Binary, MongoClient, type Collection, type Db } from 'mongodb';
import { API_LIMITS, RATE_LIMIT_POLICIES, type RateLimitTier } from '../server/apiGuards.ts';
import type { TokenProbability } from '../telemetry/types';
import {
  cloneJson,
  computeWeightByteLength,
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
  StorageQuotaError,
  StorageRateLimitError,
  validateConfig,
  validateTopPredictions,
} from './serialization.ts';
import type {
  AsyncStorageRepository,
  CheckpointRecord,
  CheckpointSummaryRecord,
  CreateCheckpointInput,
  CreateSavedPredictionInput,
  CreateTrainingRunInput,
  ExportedRunPayload,
  ImportRunOptions,
  SavedPredictionRecord,
  TrainingRunConfig,
  TrainingRunRecord,
} from './types';

export const DEFAULT_MONGO_DB_NAME = 'vml_cad';

interface RunDocument {
  readonly ownerId: string;
  readonly id: string;
  readonly name: string;
  readonly createdAt: string;
  readonly corpusName: string;
  readonly vocabSize: number;
  readonly config: TrainingRunConfig;
}

interface CheckpointDocument {
  readonly ownerId: string;
  readonly id: string;
  readonly runId: string;
  readonly step: number;
  readonly loss: number;
  readonly learningRate: number;
  readonly context: string;
  readonly topPredictions: readonly TokenProbability[];
  readonly weightByteLength: number;
  readonly weightsBlob: Binary;
  readonly createdAt: string;
}

interface SavedPredictionDocument {
  readonly ownerId: string;
  readonly id: string;
  readonly runId: string;
  readonly step: number;
  readonly prompt: string;
  readonly generatedText: string;
  readonly createdAt: string;
}

interface RateLimitDocument {
  readonly key: string;
  readonly windowStart: number;
  readonly count: number;
  readonly expiresAt: Date;
}

let cachedClientPromise: Promise<MongoClient> | null = null;
let cachedIndexesPromise: Promise<void> | null = null;

/**
 * Connects to MongoDB Atlas using `MONGODB_URI` and `MONGODB_DB_NAME` env vars,
 * caching the client and index initialization across warm Netlify Function invocations.
 */
export async function getAtlasDb(): Promise<Db> {
  const uri = process.env.MONGODB_URI;
  if (!uri || uri.trim().length === 0) {
    throw new Error('MONGODB_URI environment variable is not configured');
  }
  const dbName = process.env.MONGODB_DB_NAME?.trim() || DEFAULT_MONGO_DB_NAME;

  if (!cachedClientPromise) {
    const client = new MongoClient(uri, {
      maxPoolSize: 5,
      minPoolSize: 0,
      maxIdleTimeMS: 60_000,
      serverSelectionTimeoutMS: 5_000,
      connectTimeoutMS: 5_000,
    });
    cachedClientPromise = client.connect().catch((err) => {
      cachedClientPromise = null;
      throw err;
    });
  }

  const client = await cachedClientPromise;
  const db = client.db(dbName);

  if (!cachedIndexesPromise) {
    cachedIndexesPromise = ensureAtlasIndexes(db).catch((err) => {
      cachedIndexesPromise = null;
      throw err;
    });
  }
  await cachedIndexesPromise;
  return db;
}

/** Creates required compound and TTL indexes once per cold start. */
export async function ensureAtlasIndexes(db: Db): Promise<void> {
  await Promise.all([
    db.collection<RunDocument>('training_runs').createIndexes([
      { key: { ownerId: 1, id: 1 }, unique: true, name: 'idx_runs_owner_id' },
      { key: { ownerId: 1, createdAt: -1, id: -1 }, name: 'idx_runs_owner_created' },
    ]),
    db.collection<CheckpointDocument>('checkpoints').createIndexes([
      { key: { ownerId: 1, id: 1 }, unique: true, name: 'idx_ckpts_owner_id' },
      { key: { ownerId: 1, runId: 1, step: 1, createdAt: 1, id: 1 }, name: 'idx_ckpts_owner_run_step' },
    ]),
    db.collection<SavedPredictionDocument>('saved_predictions').createIndexes([
      { key: { ownerId: 1, id: 1 }, unique: true, name: 'idx_preds_owner_id' },
      { key: { ownerId: 1, runId: 1, step: 1, createdAt: 1, id: 1 }, name: 'idx_preds_owner_run_step' },
    ]),
    db.collection<RateLimitDocument>('rate_limits').createIndexes([
      { key: { key: 1, windowStart: 1 }, unique: true, name: 'idx_ratelimit_key_window' },
      { key: { expiresAt: 1 }, expireAfterSeconds: 0, name: 'idx_ratelimit_ttl' },
    ]),
  ]);
}

/**
 * Distributed fixed-window rate limiter backed by MongoDB Atlas `rate_limits` collection
 * with automatic TTL cleanup.
 */
export async function enforceAtlasRateLimit(
  db: Db,
  ownerId: string,
  tier: RateLimitTier,
  nowMs = Date.now(),
): Promise<void> {
  const policy = RATE_LIMIT_POLICIES[tier];
  const windowStart = Math.floor(nowMs / policy.windowMs) * policy.windowMs;
  const expiresAt = new Date(windowStart + policy.windowMs + 5_000);
  const key = `${tier}:${ownerId}`;

  const collection = db.collection<RateLimitDocument>('rate_limits');
  const updated = await collection.findOneAndUpdate(
    { key, windowStart },
    {
      $inc: { count: 1 },
      $setOnInsert: { key, windowStart, expiresAt },
    },
    { upsert: true, returnDocument: 'after' },
  );

  const count = updated?.count ?? 1;
  if (count > policy.limit) {
    const retryAfterSec = Math.max(1, Math.ceil((windowStart + policy.windowMs - nowMs) / 1000));
    throw new StorageRateLimitError(
      `Rate limit exceeded for ${tier} operations; retry in ${retryAfterSec}s`,
      retryAfterSec,
    );
  }
}

/**
 * Per-account MongoDB Atlas implementation of `AsyncStorageRepository`.
 * Every query and mutation is strictly scoped to `ownerId` (Netlify Identity `sub`).
 * Never import this module from browser code.
 */
export class MongoStorageRepository implements AsyncStorageRepository {
  private readonly ownerId: string;
  private readonly runs: Collection<RunDocument>;
  private readonly checkpoints: Collection<CheckpointDocument>;
  private readonly predictions: Collection<SavedPredictionDocument>;

  constructor(db: Db, ownerId: string) {
    this.ownerId = requireNonEmptyString(ownerId, 'ownerId');
    this.runs = db.collection<RunDocument>('training_runs');
    this.checkpoints = db.collection<CheckpointDocument>('checkpoints');
    this.predictions = db.collection<SavedPredictionDocument>('saved_predictions');
  }

  async createRun(input: CreateTrainingRunInput): Promise<TrainingRunRecord> {
    const existingCount = await this.runs.countDocuments({ ownerId: this.ownerId });
    if (existingCount >= API_LIMITS.MAX_RUNS_PER_ACCOUNT) {
      throw new StorageQuotaError(
        `Account run limit reached (${API_LIMITS.MAX_RUNS_PER_ACCOUNT} runs). Delete an old run to save a new one.`,
      );
    }

    const id = input.id !== undefined ? requireNonEmptyString(input.id, 'id') : generateId();
    const name = requireNonEmptyString(input.name, 'name');
    const createdAt =
      input.createdAt !== undefined
        ? requireNonEmptyString(input.createdAt, 'createdAt')
        : new Date().toISOString();
    const corpusName = requireNonEmptyString(input.corpusName, 'corpusName');
    const vocabSize = requireNonNegativeInt(input.vocabSize, 'vocabSize');
    const config = validateConfig(input.config, 'config');

    const doc: RunDocument = {
      ownerId: this.ownerId,
      id,
      name,
      createdAt,
      corpusName,
      vocabSize,
      config,
    };

    try {
      await this.runs.insertOne(doc);
    } catch (err) {
      if (isMongoDuplicateKeyError(err)) {
        throw new StorageConflictError(`Training run "${id}" already exists`);
      }
      throw err;
    }

    return mapRunDoc(doc);
  }

  async getRun(runId: string): Promise<TrainingRunRecord | null> {
    const doc = await this.runs.findOne({ ownerId: this.ownerId, id: runId });
    return doc ? mapRunDoc(doc) : null;
  }

  async listRuns(): Promise<TrainingRunRecord[]> {
    const docs = await this.runs
      .find({ ownerId: this.ownerId })
      .sort({ createdAt: -1, id: -1 })
      .toArray();
    return docs.map(mapRunDoc);
  }

  async deleteRun(runId: string): Promise<boolean> {
    const res = await this.runs.deleteOne({ ownerId: this.ownerId, id: runId });
    if (res.deletedCount === 0) return false;
    await Promise.all([
      this.checkpoints.deleteMany({ ownerId: this.ownerId, runId }),
      this.predictions.deleteMany({ ownerId: this.ownerId, runId }),
    ]);
    return true;
  }

  async saveCheckpoint(input: CreateCheckpointInput): Promise<CheckpointRecord> {
    const runId = requireNonEmptyString(input.runId, 'runId');
    const run = await this.runs.findOne({ ownerId: this.ownerId, id: runId }, { projection: { id: 1 } });
    if (!run) {
      throw new StorageNotFoundError(`Training run "${runId}" does not exist`);
    }

    const cpCount = await this.checkpoints.countDocuments({ ownerId: this.ownerId, runId });
    if (cpCount >= API_LIMITS.MAX_CHECKPOINTS_PER_RUN) {
      throw new StorageQuotaError(
        `Checkpoint limit reached for run "${runId}" (${API_LIMITS.MAX_CHECKPOINTS_PER_RUN} checkpoints).`,
      );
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
    const weightByteLength = computeWeightByteLength(input.weights);
    const doc: CheckpointDocument = {
      ownerId: this.ownerId,
      id,
      runId,
      step,
      loss,
      learningRate,
      context,
      topPredictions,
      weightByteLength,
      weightsBlob: new Binary(encoded),
      createdAt,
    };

    try {
      await this.checkpoints.insertOne(doc);
    } catch (err) {
      if (isMongoDuplicateKeyError(err)) {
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

  async getCheckpoint(runId: string, checkpointId: string): Promise<CheckpointRecord | null> {
    const doc = await this.checkpoints.findOne({
      ownerId: this.ownerId,
      runId,
      id: checkpointId,
    });
    return doc ? mapCheckpointDoc(doc) : null;
  }

  async getCheckpointByStep(runId: string, step: number): Promise<CheckpointRecord | null> {
    const doc = await this.checkpoints.findOne(
      { ownerId: this.ownerId, runId, step },
      { sort: { createdAt: 1, id: 1 } },
    );
    return doc ? mapCheckpointDoc(doc) : null;
  }

  async listCheckpoints(runId: string): Promise<CheckpointRecord[]> {
    const docs = await this.checkpoints
      .find({ ownerId: this.ownerId, runId })
      .sort({ step: 1, createdAt: 1, id: 1 })
      .toArray();
    return docs.map(mapCheckpointDoc);
  }

  async listCheckpointSummaries(runId: string): Promise<CheckpointSummaryRecord[]> {
    const docs = await this.checkpoints
      .find({ ownerId: this.ownerId, runId }, { projection: { weightsBlob: 0 } })
      .sort({ step: 1, createdAt: 1, id: 1 })
      .toArray();
    return docs.map(mapCheckpointSummaryDoc);
  }

  async savePrediction(input: CreateSavedPredictionInput): Promise<SavedPredictionRecord> {
    const runId = requireNonEmptyString(input.runId, 'runId');
    const run = await this.runs.findOne({ ownerId: this.ownerId, id: runId }, { projection: { id: 1 } });
    if (!run) {
      throw new StorageNotFoundError(`Training run "${runId}" does not exist`);
    }

    const predCount = await this.predictions.countDocuments({ ownerId: this.ownerId, runId });
    if (predCount >= API_LIMITS.MAX_PREDICTIONS_PER_RUN) {
      throw new StorageQuotaError(
        `Saved prediction limit reached for run "${runId}" (${API_LIMITS.MAX_PREDICTIONS_PER_RUN} predictions).`,
      );
    }

    const id = input.id !== undefined ? requireNonEmptyString(input.id, 'id') : generateId();
    const step = requireNonNegativeInt(input.step, 'step');
    const prompt = requireString(input.prompt, 'prompt');
    const generatedText = requireString(input.generatedText, 'generatedText');
    const createdAt =
      input.createdAt !== undefined
        ? requireNonEmptyString(input.createdAt, 'createdAt')
        : new Date().toISOString();

    const doc: SavedPredictionDocument = {
      ownerId: this.ownerId,
      id,
      runId,
      step,
      prompt,
      generatedText,
      createdAt,
    };

    try {
      await this.predictions.insertOne(doc);
    } catch (err) {
      if (isMongoDuplicateKeyError(err)) {
        throw new StorageConflictError(`Saved prediction "${id}" already exists`);
      }
      throw err;
    }

    return mapPredictionDoc(doc);
  }

  async listPredictions(runId: string): Promise<SavedPredictionRecord[]> {
    const docs = await this.predictions
      .find({ ownerId: this.ownerId, runId })
      .sort({ step: 1, createdAt: 1, id: 1 })
      .toArray();
    return docs.map(mapPredictionDoc);
  }

  async deletePrediction(predictionId: string): Promise<boolean> {
    const res = await this.predictions.deleteOne({ ownerId: this.ownerId, id: predictionId });
    return res.deletedCount > 0;
  }

  async exportRunToJson(runId: string): Promise<ExportedRunPayload> {
    const run = await this.getRun(runId);
    if (!run) {
      throw new StorageNotFoundError(`Training run "${runId}" not found`);
    }
    const [checkpoints, savedPredictions] = await Promise.all([
      this.listCheckpoints(runId),
      this.listPredictions(runId),
    ]);
    return {
      schemaVersion: 1,
      exportedAt: new Date().toISOString(),
      run,
      checkpoints: checkpoints.map(serializeCheckpoint),
      savedPredictions,
    };
  }

  async importRunFromJson(
    payload: ExportedRunPayload | string,
    options: ImportRunOptions = {},
  ): Promise<TrainingRunRecord> {
    const parsed = parseExportedRunPayload(payload);
    const targetRunId =
      options.newRunId !== undefined
        ? requireNonEmptyString(options.newRunId, 'options.newRunId')
        : parsed.run.id;
    const remappingId = targetRunId !== parsed.run.id;
    const overwrite = Boolean(options.overwrite);

    const existing = await this.runs.findOne({ ownerId: this.ownerId, id: targetRunId });
    if (existing && !overwrite) {
      throw new StorageConflictError(
        `Training run "${targetRunId}" already exists (pass overwrite: true to replace)`,
      );
    }

    if (!existing) {
      const existingCount = await this.runs.countDocuments({ ownerId: this.ownerId });
      if (existingCount >= API_LIMITS.MAX_RUNS_PER_ACCOUNT) {
        throw new StorageQuotaError(
          `Account run limit reached (${API_LIMITS.MAX_RUNS_PER_ACCOUNT} runs). Delete an old run before importing.`,
        );
      }
    }

    const nextRunDoc: RunDocument = {
      ownerId: this.ownerId,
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

    const nextCheckpointDocs: CheckpointDocument[] = parsed.checkpoints.map((cp) => {
      const decoded = deserializeCheckpoint(cp);
      const encoded = encodeWeightsToBinary(decoded.weights);
      return {
        ownerId: this.ownerId,
        id: remappingId ? generateId() : decoded.id,
        runId: targetRunId,
        step: decoded.step,
        loss: decoded.loss,
        learningRate: decoded.learningRate,
        context: decoded.context,
        topPredictions: decoded.topPredictions,
        weightByteLength: computeWeightByteLength(decoded.weights),
        weightsBlob: new Binary(encoded),
        createdAt: decoded.createdAt,
      };
    });

    const nextPredictionDocs: SavedPredictionDocument[] = parsed.savedPredictions.map((pred) => ({
      ownerId: this.ownerId,
      id: remappingId ? generateId() : pred.id,
      runId: targetRunId,
      step: pred.step,
      prompt: pred.prompt,
      generatedText: pred.generatedText,
      createdAt: pred.createdAt,
    }));

    if (overwrite && existing) {
      await this.deleteRun(targetRunId);
    }

    try {
      await this.runs.insertOne(nextRunDoc);
      if (nextCheckpointDocs.length > 0) {
        await this.checkpoints.insertMany(nextCheckpointDocs);
      }
      if (nextPredictionDocs.length > 0) {
        await this.predictions.insertMany(nextPredictionDocs);
      }
    } catch (err) {
      // Best-effort rollback if a partial insert fails
      await this.deleteRun(targetRunId);
      if (isMongoDuplicateKeyError(err)) {
        throw new StorageConflictError(
          `Conflict while importing training run "${targetRunId}": ${(err as Error).message}`,
        );
      }
      throw err;
    }

    return mapRunDoc(nextRunDoc);
  }

  async close(): Promise<void> {
    // Connection lifecycle is managed at module scope for serverless container reuse.
  }
}

function mapRunDoc(doc: RunDocument): TrainingRunRecord {
  return {
    id: doc.id,
    name: doc.name,
    createdAt: doc.createdAt,
    corpusName: doc.corpusName,
    vocabSize: doc.vocabSize,
    config: cloneJson(doc.config),
  };
}

function mapCheckpointDoc(doc: CheckpointDocument): CheckpointRecord {
  const raw = doc.weightsBlob.buffer;
  const bytes = new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);
  return {
    id: doc.id,
    runId: doc.runId,
    step: doc.step,
    loss: doc.loss,
    learningRate: doc.learningRate,
    context: doc.context,
    topPredictions: cloneJson(doc.topPredictions),
    weights: decodeWeightsFromBinary(bytes),
    createdAt: doc.createdAt,
  };
}

function mapCheckpointSummaryDoc(
  doc: Omit<CheckpointDocument, 'weightsBlob'>,
): CheckpointSummaryRecord {
  return {
    id: doc.id,
    runId: doc.runId,
    step: doc.step,
    loss: doc.loss,
    learningRate: doc.learningRate,
    context: doc.context,
    topPredictions: cloneJson(doc.topPredictions),
    weightByteLength: doc.weightByteLength ?? 0,
    createdAt: doc.createdAt,
  };
}

function mapPredictionDoc(doc: SavedPredictionDocument): SavedPredictionRecord {
  return {
    id: doc.id,
    runId: doc.runId,
    step: doc.step,
    prompt: doc.prompt,
    generatedText: doc.generatedText,
    createdAt: doc.createdAt,
  };
}

function isMongoDuplicateKeyError(err: unknown): boolean {
  if (typeof err !== 'object' || err === null) return false;
  return (err as { code?: number }).code === 11000;
}
