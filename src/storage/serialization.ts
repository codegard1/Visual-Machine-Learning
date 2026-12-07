import type { TokenProbability } from '../telemetry/types';
import type {
  CheckpointRecord,
  ExportedRunPayload,
  SavedPredictionRecord,
  SerializedCheckpointRecord,
  SerializedWeightTensor,
  TrainingRunConfig,
  TrainingRunRecord,
  WeightMap,
} from './types';

const MAGIC = 'VMLW';
const BINARY_VERSION = 1;
const HEADER_BYTES = 12; // 4 magic + 4 version + 4 manifestLength

const BASE64_ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
const BASE64_LOOKUP = new Int16Array(128).fill(-1);
for (let i = 0; i < BASE64_ALPHABET.length; i++) {
  BASE64_LOOKUP[BASE64_ALPHABET.charCodeAt(i)] = i;
}

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder();

/** Error thrown when storage payload validation fails (HTTP 400). */
export class StorageValidationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'StorageValidationError';
  }
}

/** Error thrown when a referenced record does not exist (HTTP 404). */
export class StorageNotFoundError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'StorageNotFoundError';
  }
}

/** Error thrown on duplicate ID conflicts when overwrite is disabled (HTTP 409). */
export class StorageConflictError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'StorageConflictError';
  }
}

/** Error thrown when authentication is missing or invalid (HTTP 401). */
export class StorageAuthError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'StorageAuthError';
  }
}

/** Error thrown when an account exceeds per-user storage quotas (HTTP 403). */
export class StorageQuotaError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'StorageQuotaError';
  }
}

/** Error thrown when an account exceeds API rate limits (HTTP 429). */
export class StorageRateLimitError extends Error {
  readonly retryAfterSec: number;

  constructor(message: string, retryAfterSec = 60) {
    super(message);
    this.name = 'StorageRateLimitError';
    this.retryAfterSec = retryAfterSec;
  }
}

/** Generates a collision-resistant ID without requiring Node APIs. */
export function generateId(): string {
  if (typeof globalThis.crypto !== 'undefined' && typeof globalThis.crypto.randomUUID === 'function') {
    return globalThis.crypto.randomUUID();
  }
  const bytes = new Uint8Array(16);
  if (typeof globalThis.crypto !== 'undefined' && typeof globalThis.crypto.getRandomValues === 'function') {
    globalThis.crypto.getRandomValues(bytes);
  } else {
    for (let i = 0; i < bytes.length; i++) {
      bytes[i] = Math.floor(Math.random() * 256);
    }
  }
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex: string[] = [];
  for (let i = 0; i < bytes.length; i++) {
    hex.push(bytes[i].toString(16).padStart(2, '0'));
  }
  return `${hex.slice(0, 4).join('')}-${hex.slice(4, 6).join('')}-${hex.slice(6, 8).join('')}-${hex.slice(8, 10).join('')}-${hex.slice(10, 16).join('')}`;
}

/** Deep-clones JSON-serializable values. */
export function cloneJson<T>(value: T): T {
  if (value === undefined) return value;
  return JSON.parse(JSON.stringify(value)) as T;
}

/** Creates an independent deep copy of a WeightMap. */
export function cloneWeightMap(weights: WeightMap): WeightMap {
  const out: WeightMap = {};
  for (const key of Object.keys(weights)) {
    out[key] = new Float32Array(weights[key]);
  }
  return out;
}

/** Computes total raw float32 byte length of all tensors in a WeightMap. */
export function computeWeightByteLength(weights: WeightMap): number {
  let total = 0;
  for (const key of Object.keys(weights)) {
    total += weights[key].byteLength;
  }
  return total;
}

/** Checks exact bit-for-bit equality of two Float32Arrays (preserving -0 and exact IEEE-754 bits). */
export function areFloat32ArraysBitEqual(a: Float32Array, b: Float32Array): boolean {
  if (a.length !== b.length) return false;
  const viewA = new DataView(a.buffer, a.byteOffset, a.byteLength);
  const viewB = new DataView(b.buffer, b.byteOffset, b.byteLength);
  for (let offset = 0; offset < a.byteLength; offset += 4) {
    if (viewA.getUint32(offset, true) !== viewB.getUint32(offset, true)) {
      return false;
    }
  }
  return true;
}

/** Pure-JS base64 encoder over Uint8Array (works identically in browser & Node). */
export function encodeBase64(bytes: Uint8Array): string {
  if (bytes.length === 0) return '';
  const chunks: string[] = [];
  for (let i = 0; i < bytes.length; i += 3) {
    const b0 = bytes[i];
    const has1 = i + 1 < bytes.length;
    const has2 = i + 2 < bytes.length;
    const b1 = has1 ? bytes[i + 1] : 0;
    const b2 = has2 ? bytes[i + 2] : 0;

    const triple = (b0 << 16) | (b1 << 8) | b2;
    chunks.push(
      BASE64_ALPHABET[(triple >> 18) & 0x3f],
      BASE64_ALPHABET[(triple >> 12) & 0x3f],
      has1 ? BASE64_ALPHABET[(triple >> 6) & 0x3f] : '=',
      has2 ? BASE64_ALPHABET[triple & 0x3f] : '=',
    );
  }
  return chunks.join('');
}

/** Pure-JS base64 decoder into Uint8Array (strictly validates length and characters). */
export function decodeBase64(encoded: string): Uint8Array {
  const clean = encoded.trim();
  if (clean.length === 0) return new Uint8Array(0);
  if (clean.length % 4 !== 0) {
    throw new StorageValidationError(`Invalid base64 length: ${clean.length}`);
  }

  let padding = 0;
  if (clean.endsWith('==')) padding = 2;
  else if (clean.endsWith('=')) padding = 1;

  const outputLength = (clean.length / 4) * 3 - padding;
  const out = new Uint8Array(outputLength);
  let outIndex = 0;

  for (let i = 0; i < clean.length; i += 4) {
    const c0 = decodeBase64Char(clean.charCodeAt(i), false);
    const c1 = decodeBase64Char(clean.charCodeAt(i + 1), false);
    const isLastBlock = i + 4 === clean.length;
    const c2Code = clean.charCodeAt(i + 2);
    const c3Code = clean.charCodeAt(i + 3);

    const c2 = isLastBlock && c2Code === 61 ? 0 : decodeBase64Char(c2Code, false);
    const c3 = isLastBlock && c3Code === 61 ? 0 : decodeBase64Char(c3Code, false);

    if (isLastBlock && c2Code === 61 && c3Code !== 61) {
      throw new StorageValidationError('Malformed base64 padding');
    }

    const triple = (c0 << 18) | (c1 << 12) | (c2 << 6) | c3;
    if (outIndex < outputLength) out[outIndex++] = (triple >> 16) & 0xff;
    if (outIndex < outputLength) out[outIndex++] = (triple >> 8) & 0xff;
    if (outIndex < outputLength) out[outIndex++] = triple & 0xff;
  }

  return out;
}

function decodeBase64Char(code: number, allowPad: boolean): number {
  if (allowPad && code === 61) return 0;
  if (code >= BASE64_LOOKUP.length || BASE64_LOOKUP[code] === -1) {
    throw new StorageValidationError(`Invalid base64 character code: ${code}`);
  }
  return BASE64_LOOKUP[code];
}

function encodeFloat32ToLittleEndianBytes(tensor: Float32Array): Uint8Array {
  const bytes = new Uint8Array(tensor.length * 4);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let i = 0; i < tensor.length; i++) {
    view.setFloat32(i * 4, tensor[i], true);
  }
  return bytes;
}

function decodeLittleEndianBytesToFloat32(bytes: Uint8Array, expectedLength?: number): Float32Array {
  if (bytes.byteLength % 4 !== 0) {
    throw new StorageValidationError(`Float32 byte length must be a multiple of 4, got ${bytes.byteLength}`);
  }
  const length = bytes.byteLength / 4;
  if (expectedLength !== undefined && length !== expectedLength) {
    throw new StorageValidationError(`Tensor length mismatch: expected ${expectedLength} float32 values, got ${length}`);
  }
  const out = new Float32Array(length);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let i = 0; i < length; i++) {
    out[i] = view.getFloat32(i * 4, true);
  }
  return out;
}

interface BinaryManifestEntry {
  readonly name: string;
  readonly length: number;
}

/**
 * Encodes a WeightMap into a deterministic binary blob with exact little-endian IEEE-754 float32 values.
 * Format: "VMLW" (4B) | version=1 (u32 LE) | manifestLen (u32 LE) | UTF-8 JSON manifest | packed float32 LE bytes.
 */
export function encodeWeightsToBinary(weights: WeightMap): Uint8Array {
  const names = Object.keys(weights).sort();
  const manifest: BinaryManifestEntry[] = [];
  let totalElements = 0;

  for (const name of names) {
    const tensor = weights[name];
    if (!(tensor instanceof Float32Array)) {
      throw new StorageValidationError(`Weight "${name}" must be a Float32Array`);
    }
    manifest.push({ name, length: tensor.length });
    totalElements += tensor.length;
  }

  const manifestBytes = textEncoder.encode(JSON.stringify(manifest));
  const totalBytes = HEADER_BYTES + manifestBytes.byteLength + totalElements * 4;
  const out = new Uint8Array(totalBytes);
  const view = new DataView(out.buffer, out.byteOffset, out.byteLength);

  for (let i = 0; i < 4; i++) {
    out[i] = MAGIC.charCodeAt(i);
  }
  view.setUint32(4, BINARY_VERSION, true);
  view.setUint32(8, manifestBytes.byteLength, true);
  out.set(manifestBytes, HEADER_BYTES);

  let dataOffset = HEADER_BYTES + manifestBytes.byteLength;
  for (const entry of manifest) {
    const tensor = weights[entry.name];
    for (let i = 0; i < tensor.length; i++) {
      view.setFloat32(dataOffset, tensor[i], true);
      dataOffset += 4;
    }
  }

  return out;
}

/** Decodes a binary weight blob produced by `encodeWeightsToBinary`. */
export function decodeWeightsFromBinary(bytes: Uint8Array): WeightMap {
  if (bytes.byteLength < HEADER_BYTES) {
    throw new StorageValidationError(`Corrupt weight blob: too short (${bytes.byteLength} bytes)`);
  }
  for (let i = 0; i < 4; i++) {
    if (bytes[i] !== MAGIC.charCodeAt(i)) {
      throw new StorageValidationError('Corrupt weight blob: invalid magic header');
    }
  }

  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const version = view.getUint32(4, true);
  if (version !== BINARY_VERSION) {
    throw new StorageValidationError(`Unsupported weight blob version: ${version}`);
  }

  const manifestLength = view.getUint32(8, true);
  const manifestEnd = HEADER_BYTES + manifestLength;
  if (manifestEnd > bytes.byteLength) {
    throw new StorageValidationError('Corrupt weight blob: manifest exceeds buffer length');
  }

  let parsedManifest: unknown;
  try {
    parsedManifest = JSON.parse(textDecoder.decode(bytes.subarray(HEADER_BYTES, manifestEnd)));
  } catch {
    throw new StorageValidationError('Corrupt weight blob: invalid manifest JSON');
  }

  if (!Array.isArray(parsedManifest)) {
    throw new StorageValidationError('Corrupt weight blob: manifest must be an array');
  }

  let expectedDataBytes = 0;
  const entries: BinaryManifestEntry[] = [];
  for (const item of parsedManifest) {
    if (
      typeof item !== 'object' ||
      item === null ||
      typeof (item as BinaryManifestEntry).name !== 'string' ||
      !Number.isInteger((item as BinaryManifestEntry).length) ||
      (item as BinaryManifestEntry).length < 0
    ) {
      throw new StorageValidationError('Corrupt weight blob: invalid manifest entry');
    }
    const entry = item as BinaryManifestEntry;
    entries.push(entry);
    expectedDataBytes += entry.length * 4;
  }

  const actualDataBytes = bytes.byteLength - manifestEnd;
  if (actualDataBytes !== expectedDataBytes) {
    throw new StorageValidationError(
      `Corrupt weight blob: expected ${expectedDataBytes} data bytes, got ${actualDataBytes}`,
    );
  }

  const weights: WeightMap = {};
  let dataOffset = manifestEnd;
  for (const entry of entries) {
    const tensor = new Float32Array(entry.length);
    for (let i = 0; i < entry.length; i++) {
      tensor[i] = view.getFloat32(dataOffset, true);
      dataOffset += 4;
    }
    weights[entry.name] = tensor;
  }

  return weights;
}

/** Serializes a WeightMap into exact IEEE-754 little-endian base64 tensors for JSON. */
export function serializeWeights(weights: WeightMap): Record<string, SerializedWeightTensor> {
  const out: Record<string, SerializedWeightTensor> = {};
  for (const name of Object.keys(weights).sort()) {
    const tensor = weights[name];
    if (!(tensor instanceof Float32Array)) {
      throw new StorageValidationError(`Weight "${name}" must be a Float32Array`);
    }
    const bytes = encodeFloat32ToLittleEndianBytes(tensor);
    out[name] = {
      dtype: 'float32',
      length: tensor.length,
      encoding: 'base64',
      data: encodeBase64(bytes),
    };
  }
  return out;
}

/** Deserializes JSON weight representations back into Float32Arrays. */
export function deserializeWeights(
  input: Record<string, SerializedWeightTensor | readonly number[]>,
): WeightMap {
  if (!isPlainObject(input)) {
    throw new StorageValidationError('weights must be an object');
  }
  const out: WeightMap = {};
  for (const name of Object.keys(input)) {
    const raw = input[name];
    if (Array.isArray(raw)) {
      out[name] = toValidatedFloat32Array(raw, name);
      continue;
    }
    if (!isPlainObject(raw)) {
      throw new StorageValidationError(`Weight "${name}" must be a serialized tensor or number array`);
    }
    if (raw.dtype !== 'float32') {
      throw new StorageValidationError(`Weight "${name}" has unsupported dtype: ${String(raw.dtype)}`);
    }
    if (typeof raw.length !== 'number' || !Number.isInteger(raw.length) || raw.length < 0) {
      throw new StorageValidationError(`Weight "${name}" has invalid length`);
    }
    if (raw.encoding === 'base64') {
      if (typeof raw.data !== 'string') {
        throw new StorageValidationError(`Weight "${name}" base64 data must be a string`);
      }
      out[name] = decodeLittleEndianBytesToFloat32(decodeBase64(raw.data), raw.length);
    } else if (raw.encoding === 'f32-array') {
      if (!Array.isArray(raw.data)) {
        throw new StorageValidationError(`Weight "${name}" f32-array data must be an array`);
      }
      if (raw.data.length !== raw.length) {
        throw new StorageValidationError(
          `Weight "${name}" length mismatch: expected ${raw.length}, got ${raw.data.length}`,
        );
      }
      out[name] = toValidatedFloat32Array(raw.data, name);
    } else {
      const encoding = (raw as { encoding?: unknown }).encoding;
      throw new StorageValidationError(`Weight "${name}" has unsupported encoding: ${String(encoding)}`);
    }
  }
  return out;
}

function toValidatedFloat32Array(values: readonly unknown[], name: string): Float32Array {
  const arr = new Float32Array(values.length);
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (typeof v !== 'number') {
      throw new StorageValidationError(`Weight "${name}" element ${i} must be a number`);
    }
    arr[i] = v;
  }
  return arr;
}

export function serializeCheckpoint(record: CheckpointRecord): SerializedCheckpointRecord {
  return {
    id: record.id,
    runId: record.runId,
    step: record.step,
    loss: record.loss,
    learningRate: record.learningRate,
    context: record.context,
    topPredictions: cloneJson(record.topPredictions),
    weights: serializeWeights(record.weights),
    createdAt: record.createdAt,
  };
}

export function deserializeCheckpoint(record: SerializedCheckpointRecord): CheckpointRecord {
  if (!isPlainObject(record)) {
    throw new StorageValidationError('Checkpoint must be an object');
  }
  const id = requireNonEmptyString(record.id, 'checkpoint.id');
  const runId = requireNonEmptyString(record.runId, 'checkpoint.runId');
  const step = requireNonNegativeInt(record.step, 'checkpoint.step');
  const loss = requireNumber(record.loss, 'checkpoint.loss');
  const learningRate = requireNumber(record.learningRate, 'checkpoint.learningRate');
  const context = requireString(record.context, 'checkpoint.context');
  const createdAt = requireNonEmptyString(record.createdAt, 'checkpoint.createdAt');
  const topPredictions = validateTopPredictions(record.topPredictions, 'checkpoint.topPredictions');
  const weights = deserializeWeights(record.weights);

  return {
    id,
    runId,
    step,
    loss,
    learningRate,
    context,
    topPredictions,
    weights,
    createdAt,
  };
}

/** Parses and validates an ExportedRunPayload from an object or JSON string. */
export function parseExportedRunPayload(payload: ExportedRunPayload | string): ExportedRunPayload {
  let raw: unknown = payload;
  if (typeof payload === 'string') {
    try {
      raw = JSON.parse(payload);
    } catch {
      throw new StorageValidationError('Invalid JSON string for run import payload');
    }
  }
  if (!isPlainObject(raw)) {
    throw new StorageValidationError('Import payload must be an object');
  }
  if (raw.schemaVersion !== 1) {
    throw new StorageValidationError(`Unsupported export schemaVersion: ${String(raw.schemaVersion)}`);
  }
  const exportedAt = requireNonEmptyString(raw.exportedAt, 'exportedAt');
  const run = validateRunRecord(raw.run);

  if (!Array.isArray(raw.checkpoints)) {
    throw new StorageValidationError('Import payload checkpoints must be an array');
  }
  const checkpoints: SerializedCheckpointRecord[] = raw.checkpoints.map((cp, index) => {
    const deserialized = deserializeCheckpoint(cp as SerializedCheckpointRecord);
    if (deserialized.runId !== run.id) {
      throw new StorageValidationError(
        `Checkpoint[${index}] runId (${deserialized.runId}) does not match run.id (${run.id})`,
      );
    }
    return serializeCheckpoint(deserialized);
  });

  if (!Array.isArray(raw.savedPredictions)) {
    throw new StorageValidationError('Import payload savedPredictions must be an array');
  }
  const savedPredictions: SavedPredictionRecord[] = raw.savedPredictions.map((pred, index) => {
    const validated = validateSavedPredictionRecord(pred);
    if (validated.runId !== run.id) {
      throw new StorageValidationError(
        `savedPredictions[${index}] runId (${validated.runId}) does not match run.id (${run.id})`,
      );
    }
    return validated;
  });

  return {
    schemaVersion: 1,
    exportedAt,
    run,
    checkpoints,
    savedPredictions,
  };
}

export function validateRunRecord(raw: unknown): TrainingRunRecord {
  if (!isPlainObject(raw)) {
    throw new StorageValidationError('run must be an object');
  }
  return {
    id: requireNonEmptyString(raw.id, 'run.id'),
    name: requireNonEmptyString(raw.name, 'run.name'),
    createdAt: requireNonEmptyString(raw.createdAt, 'run.createdAt'),
    corpusName: requireNonEmptyString(raw.corpusName, 'run.corpusName'),
    vocabSize: requireNonNegativeInt(raw.vocabSize, 'run.vocabSize'),
    config: validateConfig(raw.config, 'run.config'),
  };
}

export function validateSavedPredictionRecord(raw: unknown): SavedPredictionRecord {
  if (!isPlainObject(raw)) {
    throw new StorageValidationError('savedPrediction must be an object');
  }
  return {
    id: requireNonEmptyString(raw.id, 'savedPrediction.id'),
    runId: requireNonEmptyString(raw.runId, 'savedPrediction.runId'),
    step: requireNonNegativeInt(raw.step, 'savedPrediction.step'),
    prompt: requireString(raw.prompt, 'savedPrediction.prompt'),
    generatedText: requireString(raw.generatedText, 'savedPrediction.generatedText'),
    createdAt: requireNonEmptyString(raw.createdAt, 'savedPrediction.createdAt'),
  };
}

export function validateTopPredictions(raw: unknown, field: string): TokenProbability[] {
  if (!Array.isArray(raw)) {
    throw new StorageValidationError(`${field} must be an array`);
  }
  return raw.map((item, idx) => {
    if (!isPlainObject(item)) {
      throw new StorageValidationError(`${field}[${idx}] must be an object`);
    }
    return {
      token: requireString(item.token, `${field}[${idx}].token`),
      index: requireNonNegativeInt(item.index, `${field}[${idx}].index`),
      probability: requireNumber(item.probability, `${field}[${idx}].probability`),
    };
  });
}

export function validateConfig(raw: unknown, field: string): TrainingRunConfig {
  if (!isPlainObject(raw)) {
    throw new StorageValidationError(`${field} must be a JSON object`);
  }
  return cloneJson(raw);
}

export function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

export function requireString(value: unknown, field: string): string {
  if (typeof value !== 'string') {
    throw new StorageValidationError(`${field} must be a string`);
  }
  return value;
}

export function requireNonEmptyString(value: unknown, field: string): string {
  const s = requireString(value, field);
  if (s.trim().length === 0) {
    throw new StorageValidationError(`${field} must be a non-empty string`);
  }
  return s;
}

export function requireNonNegativeInt(value: unknown, field: string): number {
  if (typeof value !== 'number' || !Number.isInteger(value) || value < 0) {
    throw new StorageValidationError(`${field} must be a non-negative integer`);
  }
  return value;
}

export function requireNumber(value: unknown, field: string): number {
  if (typeof value !== 'number' || Number.isNaN(value)) {
    throw new StorageValidationError(`${field} must be a valid number`);
  }
  return value;
}
