import {
  computeWeightByteLength,
  deserializeCheckpoint,
  deserializeWeights,
  isPlainObject,
  parseExportedRunPayload,
  requireNonEmptyString,
  requireNonNegativeInt,
  requireNumber,
  requireString,
  StorageRateLimitError,
  StorageValidationError,
  validateTopPredictions,
} from '../storage/serialization.ts';
import type {
  CreateCheckpointInput,
  CreateSavedPredictionInput,
  CreateTrainingRunInput,
  ExportedRunPayload,
  ImportRunOptions,
  SerializedWeightTensor,
  TrainingRunConfig,
} from '../storage/types';
import type { TokenProbability } from '../telemetry/types';

/** Known algorithm IDs accepted in persisted run configs. */
export const ALLOWED_ALGORITHM_IDS: ReadonlySet<string> = new Set([
  'char-mlp',
  'gradient-optimizers',
  'kmeans-gmm',
  'logistic-softmax',
  'pca-svd',
  'knn-dbscan',
  'tree-forest',
  'svm-kernels',
  'mlp-space-folding',
  'tiny-transformer',
  'autoencoder-vae',
  'tiny-cnn-2d',
  'multi-armed-bandits',
  'gridworld-rl',
]);

/** Known embedding probe IDs accepted in persisted pipeline run configs. */
export const ALLOWED_PROBE_IDS: ReadonlySet<string> = new Set([
  'none',
  'pca-svd',
  'kmeans-gmm',
  'knn-dbscan',
  'logistic-softmax',
  'svm-kernels',
  'tree-forest',
]);

/** Hard schema, payload, quota, and rate-limit bounds protecting Atlas M0 free tier. */
export const API_LIMITS = {
  MAX_BODY_BYTES: 512 * 1024,
  MAX_IMPORT_BODY_BYTES: 2 * 1024 * 1024,
  MAX_EXPORT_RESPONSE_BYTES: 4 * 1024 * 1024,
  MAX_ID_LENGTH: 128,
  MAX_NAME_LENGTH: 120,
  MAX_CORPUS_NAME_LENGTH: 64,
  MAX_CONTEXT_LENGTH: 256,
  MAX_PROMPT_LENGTH: 512,
  MAX_GENERATED_TEXT_LENGTH: 2048,
  MAX_STEP: 10_000_000,
  MAX_VOCAB_SIZE: 10_000,
  MAX_CONFIG_BYTES: 8 * 1024,
  MAX_CONFIG_DEPTH: 3,
  MAX_TOP_PREDICTIONS: 20,
  MAX_WEIGHT_TENSORS: 32,
  MAX_TENSOR_NAME_LENGTH: 64,
  MAX_WEIGHT_BYTES_PER_CHECKPOINT: 256 * 1024,
  MAX_RUNS_PER_ACCOUNT: 25,
  MAX_CHECKPOINTS_PER_RUN: 200,
  MAX_PREDICTIONS_PER_RUN: 100,
} as const;

export type RateLimitTier = 'read' | 'write' | 'transfer';

export interface RateLimitPolicy {
  readonly limit: number;
  readonly windowMs: number;
}

export const RATE_LIMIT_POLICIES: Readonly<Record<RateLimitTier, RateLimitPolicy>> = {
  read: { limit: 60, windowMs: 60_000 },
  write: { limit: 30, windowMs: 60_000 },
  transfer: { limit: 5, windowMs: 60_000 },
};

const SAFE_ID_RE = /^[a-zA-Z0-9._-]+$/;
const SAFE_TENSOR_KEY_RE = /^[a-zA-Z0-9._-]+$/;
const ISO_TIMESTAMP_RE = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})$/;

const CREATE_RUN_KEYS = new Set(['id', 'name', 'createdAt', 'corpusName', 'vocabSize', 'config']);
const CREATE_CHECKPOINT_KEYS = new Set([
  'id',
  'runId',
  'step',
  'loss',
  'learningRate',
  'context',
  'topPredictions',
  'weights',
  'createdAt',
]);
const CREATE_PREDICTION_KEYS = new Set([
  'id',
  'runId',
  'step',
  'prompt',
  'generatedText',
  'createdAt',
]);
const IMPORT_WRAPPER_KEYS = new Set(['payload', 'options']);
const IMPORT_OPTIONS_KEYS = new Set(['overwrite', 'newRunId', 'newName']);

/** Rejects any unknown top-level keys on a request object. */
export function assertAllowedKeys(
  obj: Record<string, unknown>,
  allowed: ReadonlySet<string>,
  context: string,
): void {
  for (const key of Object.keys(obj)) {
    if (!allowed.has(key)) {
      throw new StorageValidationError(`Unexpected field "${key}" in ${context}`);
    }
  }
}

/** Validates an ID against safe characters and maximum length. */
export function validateSafeId(value: unknown, field: string): string {
  const id = requireNonEmptyString(value, field);
  if (id.length > API_LIMITS.MAX_ID_LENGTH) {
    throw new StorageValidationError(`${field} exceeds max length of ${API_LIMITS.MAX_ID_LENGTH}`);
  }
  if (!SAFE_ID_RE.test(id)) {
    throw new StorageValidationError(`${field} contains invalid characters`);
  }
  return id;
}

/** Validates an optional ISO-8601 timestamp string. */
function validateOptionalTimestamp(value: unknown, field: string): string | undefined {
  if (value === undefined) return undefined;
  const ts = requireNonEmptyString(value, field);
  if (ts.length > 40 || !ISO_TIMESTAMP_RE.test(ts) || Number.isNaN(Date.parse(ts))) {
    throw new StorageValidationError(`${field} must be a valid ISO-8601 timestamp`);
  }
  return ts;
}

/** Validates bounded string length. */
function requireBoundedString(
  value: unknown,
  field: string,
  maxLength: number,
  allowEmpty: boolean,
): string {
  const str = allowEmpty ? requireString(value, field) : requireNonEmptyString(value, field);
  if (str.length > maxLength) {
    throw new StorageValidationError(`${field} exceeds max length of ${maxLength}`);
  }
  return str;
}

/**
 * Recursively rejects MongoDB operator keys (`$`-prefixed), dotted keys (`.`),
 * prototype pollution keys, and excessive nesting depth.
 */
export function assertNoUnsafeMongoKeys(
  value: unknown,
  path: string,
  maxDepth: number,
  depth = 0,
): void {
  if (depth > maxDepth) {
    throw new StorageValidationError(`${path} exceeds maximum nesting depth of ${maxDepth}`);
  }
  if (Array.isArray(value)) {
    if (value.length > 100) {
      throw new StorageValidationError(`${path} array exceeds maximum length of 100`);
    }
    for (let i = 0; i < value.length; i++) {
      assertNoUnsafeMongoKeys(value[i], `${path}[${i}]`, maxDepth, depth + 1);
    }
    return;
  }
  if (value !== null && typeof value === 'object') {
    if (!isPlainObject(value)) {
      throw new StorageValidationError(`${path} must be a plain JSON object`);
    }
    for (const key of Object.keys(value)) {
      if (
        key.startsWith('$') ||
        key.includes('.') ||
        key === '__proto__' ||
        key === 'constructor' ||
        key === 'prototype'
      ) {
        throw new StorageValidationError(`Disallowed key "${key}" in ${path}`);
      }
      assertNoUnsafeMongoKeys(value[key], `${path}.${key}`, maxDepth, depth + 1);
    }
  }
}

/** Validates and bounds a run `config` object. */
export function validateStrictConfig(value: unknown, field = 'config'): TrainingRunConfig {
  if (!isPlainObject(value)) {
    throw new StorageValidationError(`${field} must be a plain object`);
  }
  assertNoUnsafeMongoKeys(value, field, API_LIMITS.MAX_CONFIG_DEPTH);
  const serialized = JSON.stringify(value);
  if (Buffer.byteLength(serialized, 'utf8') > API_LIMITS.MAX_CONFIG_BYTES) {
    throw new StorageValidationError(
      `${field} exceeds max serialized size of ${API_LIMITS.MAX_CONFIG_BYTES} bytes`,
    );
  }
  if (value.algorithmId !== undefined) {
    if (typeof value.algorithmId !== 'string' || !ALLOWED_ALGORITHM_IDS.has(value.algorithmId)) {
      throw new StorageValidationError(`Unsupported algorithmId "${String(value.algorithmId)}"`);
    }
  }
  if (value.hiddenLayers !== undefined) {
    if (
      typeof value.hiddenLayers !== 'number' ||
      !Number.isInteger(value.hiddenLayers) ||
      value.hiddenLayers < 1 ||
      value.hiddenLayers > 3
    ) {
      throw new StorageValidationError('config.hiddenLayers must be an integer between 1 and 3');
    }
  }
  if (value.probe !== undefined) {
    if (typeof value.probe !== 'string' || !ALLOWED_PROBE_IDS.has(value.probe)) {
      throw new StorageValidationError(`Unsupported config.probe "${String(value.probe)}"`);
    }
  }
  if (value.architecture !== undefined) {
    if (typeof value.architecture !== 'string' || !ALLOWED_ALGORITHM_IDS.has(value.architecture)) {
      throw new StorageValidationError(`Unsupported config.architecture "${String(value.architecture)}"`);
    }
  }
  return JSON.parse(serialized) as TrainingRunConfig;
}

/** Validates and decodes checkpoint weight tensors under strict tensor count and byte caps. */
export function validateStrictWeights(
  rawWeights: unknown,
): Record<string, Float32Array> {
  if (!isPlainObject(rawWeights)) {
    throw new StorageValidationError('weights must be a plain object');
  }
  const keys = Object.keys(rawWeights);
  if (keys.length === 0) {
    throw new StorageValidationError('weights must contain at least one tensor');
  }
  if (keys.length > API_LIMITS.MAX_WEIGHT_TENSORS) {
    throw new StorageValidationError(
      `weights exceeds max tensor count of ${API_LIMITS.MAX_WEIGHT_TENSORS}`,
    );
  }
  for (const key of keys) {
    if (key.length === 0 || key.length > API_LIMITS.MAX_TENSOR_NAME_LENGTH || !SAFE_TENSOR_KEY_RE.test(key)) {
      throw new StorageValidationError(`Invalid weight tensor name "${key}"`);
    }
  }
  const decoded = deserializeWeights(
    rawWeights as Record<string, SerializedWeightTensor | readonly number[]>,
  );
  const totalBytes = computeWeightByteLength(decoded);
  if (totalBytes > API_LIMITS.MAX_WEIGHT_BYTES_PER_CHECKPOINT) {
    throw new StorageValidationError(
      `weights total size (${totalBytes} bytes) exceeds max of ${API_LIMITS.MAX_WEIGHT_BYTES_PER_CHECKPOINT} bytes`,
    );
  }
  return decoded;
}

/** Strictly validates `POST /api/runs` body. */
export function validateCreateRunPayload(body: Record<string, unknown>): CreateTrainingRunInput {
  assertAllowedKeys(body, CREATE_RUN_KEYS, 'createRun');
  const id = body.id !== undefined ? validateSafeId(body.id, 'id') : undefined;
  const name = requireBoundedString(body.name, 'name', API_LIMITS.MAX_NAME_LENGTH, false);
  const createdAt = validateOptionalTimestamp(body.createdAt, 'createdAt');
  const corpusName = requireBoundedString(
    body.corpusName,
    'corpusName',
    API_LIMITS.MAX_CORPUS_NAME_LENGTH,
    false,
  );
  const vocabSize = requireNonNegativeInt(body.vocabSize, 'vocabSize');
  if (vocabSize > API_LIMITS.MAX_VOCAB_SIZE) {
    throw new StorageValidationError(`vocabSize exceeds max of ${API_LIMITS.MAX_VOCAB_SIZE}`);
  }
  const config = validateStrictConfig(body.config, 'config');
  return { id, name, createdAt, corpusName, vocabSize, config };
}

/** Strictly validates `POST /api/runs/:id/checkpoints` body. */
export function validateCreateCheckpointPayload(
  runId: string,
  body: Record<string, unknown>,
): CreateCheckpointInput {
  assertAllowedKeys(body, CREATE_CHECKPOINT_KEYS, 'saveCheckpoint');
  const safeRunId = validateSafeId(runId, 'runId');
  if (body.runId !== undefined && body.runId !== safeRunId) {
    throw new StorageValidationError('body.runId does not match URL runId');
  }
  const id = body.id !== undefined ? validateSafeId(body.id, 'id') : undefined;
  const step = requireNonNegativeInt(body.step, 'step');
  if (step > API_LIMITS.MAX_STEP) {
    throw new StorageValidationError(`step exceeds max of ${API_LIMITS.MAX_STEP}`);
  }
  const loss = requireNumber(body.loss, 'loss');
  const learningRate = requireNumber(body.learningRate, 'learningRate');
  const context = requireBoundedString(body.context, 'context', API_LIMITS.MAX_CONTEXT_LENGTH, true);
  const topPredictions = validateTopPredictions(
    body.topPredictions as readonly TokenProbability[],
    'topPredictions',
  );
  if (topPredictions.length > API_LIMITS.MAX_TOP_PREDICTIONS) {
    throw new StorageValidationError(
      `topPredictions exceeds max length of ${API_LIMITS.MAX_TOP_PREDICTIONS}`,
    );
  }
  const weights = validateStrictWeights(body.weights);
  const createdAt = validateOptionalTimestamp(body.createdAt, 'createdAt');
  return {
    id,
    runId: safeRunId,
    step,
    loss,
    learningRate,
    context,
    topPredictions,
    weights,
    createdAt,
  };
}

/** Strictly validates `POST /api/runs/:id/predictions` body. */
export function validateCreatePredictionPayload(
  runId: string,
  body: Record<string, unknown>,
): CreateSavedPredictionInput {
  assertAllowedKeys(body, CREATE_PREDICTION_KEYS, 'savePrediction');
  const safeRunId = validateSafeId(runId, 'runId');
  if (body.runId !== undefined && body.runId !== safeRunId) {
    throw new StorageValidationError('body.runId does not match URL runId');
  }
  const id = body.id !== undefined ? validateSafeId(body.id, 'id') : undefined;
  const step = requireNonNegativeInt(body.step, 'step');
  if (step > API_LIMITS.MAX_STEP) {
    throw new StorageValidationError(`step exceeds max of ${API_LIMITS.MAX_STEP}`);
  }
  const prompt = requireBoundedString(body.prompt, 'prompt', API_LIMITS.MAX_PROMPT_LENGTH, true);
  const generatedText = requireBoundedString(
    body.generatedText,
    'generatedText',
    API_LIMITS.MAX_GENERATED_TEXT_LENGTH,
    true,
  );
  const createdAt = validateOptionalTimestamp(body.createdAt, 'createdAt');
  return { id, runId: safeRunId, step, prompt, generatedText, createdAt };
}

/** Strictly validates `POST /api/runs/import` body and all embedded runs/checkpoints/predictions. */
export function validateImportRunPayload(body: Record<string, unknown>): {
  readonly payload: ExportedRunPayload;
  readonly options: ImportRunOptions;
} {
  let rawPayload: unknown;
  let options: ImportRunOptions = {};

  if ('payload' in body) {
    assertAllowedKeys(body, IMPORT_WRAPPER_KEYS, 'importRun');
    rawPayload = body.payload;
    if (body.options !== undefined) {
      if (!isPlainObject(body.options)) {
        throw new StorageValidationError('options must be a plain object');
      }
      assertAllowedKeys(body.options, IMPORT_OPTIONS_KEYS, 'importRun.options');
      if (body.options.overwrite !== undefined && typeof body.options.overwrite !== 'boolean') {
        throw new StorageValidationError('options.overwrite must be a boolean');
      }
      options = {
        overwrite: body.options.overwrite as boolean | undefined,
        newRunId:
          body.options.newRunId !== undefined
            ? validateSafeId(body.options.newRunId, 'options.newRunId')
            : undefined,
        newName:
          body.options.newName !== undefined
            ? requireBoundedString(body.options.newName, 'options.newName', API_LIMITS.MAX_NAME_LENGTH, false)
            : undefined,
      };
    }
  } else {
    rawPayload = body;
  }

  const parsed = parseExportedRunPayload(rawPayload as ExportedRunPayload | string);

  // Enforce strict bounds on imported run metadata
  validateSafeId(parsed.run.id, 'run.id');
  requireBoundedString(parsed.run.name, 'run.name', API_LIMITS.MAX_NAME_LENGTH, false);
  requireBoundedString(parsed.run.corpusName, 'run.corpusName', API_LIMITS.MAX_CORPUS_NAME_LENGTH, false);
  if (parsed.run.vocabSize > API_LIMITS.MAX_VOCAB_SIZE) {
    throw new StorageValidationError(`run.vocabSize exceeds max of ${API_LIMITS.MAX_VOCAB_SIZE}`);
  }
  validateStrictConfig(parsed.run.config, 'run.config');

  if (parsed.checkpoints.length > API_LIMITS.MAX_CHECKPOINTS_PER_RUN) {
    throw new StorageValidationError(
      `Imported run contains ${parsed.checkpoints.length} checkpoints (max ${API_LIMITS.MAX_CHECKPOINTS_PER_RUN})`,
    );
  }
  for (let i = 0; i < parsed.checkpoints.length; i++) {
    const cp = parsed.checkpoints[i];
    validateSafeId(cp.id, `checkpoints[${i}].id`);
    if (cp.step > API_LIMITS.MAX_STEP) {
      throw new StorageValidationError(`checkpoints[${i}].step exceeds max of ${API_LIMITS.MAX_STEP}`);
    }
    requireBoundedString(cp.context, `checkpoints[${i}].context`, API_LIMITS.MAX_CONTEXT_LENGTH, true);
    if (cp.topPredictions.length > API_LIMITS.MAX_TOP_PREDICTIONS) {
      throw new StorageValidationError(
        `checkpoints[${i}].topPredictions exceeds max length of ${API_LIMITS.MAX_TOP_PREDICTIONS}`,
      );
    }
    const decoded = deserializeCheckpoint(cp);
    const bytes = computeWeightByteLength(decoded.weights);
    if (bytes > API_LIMITS.MAX_WEIGHT_BYTES_PER_CHECKPOINT) {
      throw new StorageValidationError(
        `checkpoints[${i}].weights (${bytes} bytes) exceeds max of ${API_LIMITS.MAX_WEIGHT_BYTES_PER_CHECKPOINT} bytes`,
      );
    }
  }

  if (parsed.savedPredictions.length > API_LIMITS.MAX_PREDICTIONS_PER_RUN) {
    throw new StorageValidationError(
      `Imported run contains ${parsed.savedPredictions.length} predictions (max ${API_LIMITS.MAX_PREDICTIONS_PER_RUN})`,
    );
  }
  for (let i = 0; i < parsed.savedPredictions.length; i++) {
    const pred = parsed.savedPredictions[i];
    validateSafeId(pred.id, `savedPredictions[${i}].id`);
    requireBoundedString(pred.prompt, `savedPredictions[${i}].prompt`, API_LIMITS.MAX_PROMPT_LENGTH, true);
    requireBoundedString(
      pred.generatedText,
      `savedPredictions[${i}].generatedText`,
      API_LIMITS.MAX_GENERATED_TEXT_LENGTH,
      true,
    );
  }

  return { payload: parsed, options };
}

/**
 * Fast-path in-memory fixed-window rate limiter for warm serverless containers.
 * Drops burst spam before hitting MongoDB Atlas.
 */
export class InMemoryBurstRateLimiter {
  private readonly counters = new Map<string, { count: number; resetAt: number }>();

  check(key: string, tier: RateLimitTier, nowMs = Date.now()): void {
    const policy = RATE_LIMIT_POLICIES[tier];
    const bucketKey = `${tier}:${key}`;
    const existing = this.counters.get(bucketKey);

    if (!existing || nowMs >= existing.resetAt) {
      // Opportunistic cleanup to keep map bounded in long-lived containers.
      if (this.counters.size > 1000) {
        for (const [k, v] of this.counters.entries()) {
          if (nowMs >= v.resetAt) this.counters.delete(k);
        }
      }
      this.counters.set(bucketKey, { count: 1, resetAt: nowMs + policy.windowMs });
      return;
    }

    if (existing.count >= policy.limit) {
      const retryAfterSec = Math.max(1, Math.ceil((existing.resetAt - nowMs) / 1000));
      throw new StorageRateLimitError(
        `Rate limit exceeded for ${tier} operations; retry in ${retryAfterSec}s`,
        retryAfterSec,
      );
    }

    existing.count += 1;
  }
}
