import { HOT_SWAPPABLE_STAGE_KEYS } from './pipelineStage';

/**
 * Checkpoints carry the hot-swappable stage components that were mounted when
 * they were captured, so a saved run remembers mid-run swaps. The record rides
 * in the weight map as a text tensor (one char code per element): every
 * storage backend already round-trips named float32 tensors exactly, so no
 * schema change is needed and older checkpoints simply have no record.
 */
export const STAGE_RECORD_KEY = 'meta.stage';

/** Weight-map keys with this prefix are metadata, not model parameters. */
export const WEIGHT_META_PREFIX = 'meta.';

/** Step counters of the mounted update rule and LR policy, which restart at a hot swap. */
export const STAGE_CLOCKS_KEY = 'meta.clocks';

export interface StageClocks {
  /** Updates applied since the update rule was mounted. */
  readonly ruleSteps: number;
  /** Updates applied since the LR policy was mounted. */
  readonly policySteps: number;
}

/** Engines whose optimizer or schedule clocks can differ from the global step after a hot swap. */
export interface StageClocked {
  getStageClocks(): StageClocks;
  setStageClocks(clocks: StageClocks): void;
}

export function isStageClocked(engine: unknown): engine is StageClocked {
  const candidate = engine as Partial<StageClocked> | null;
  return typeof candidate?.getStageClocks === 'function' && typeof candidate.setStageClocks === 'function';
}

function decodeStageClocks(tensor: unknown): StageClocks | null {
  if (!(tensor instanceof Float32Array) || tensor.length !== 2) return null;
  const [ruleSteps, policySteps] = tensor;
  const valid = (n: number | undefined): n is number => n !== undefined && Number.isInteger(n) && n >= 0;
  return valid(ruleSteps) && valid(policySteps) ? { ruleSteps, policySteps } : null;
}

const MAX_RECORD_CHARS = 512;
const SAFE_TOKEN = /^[A-Za-z0-9_.-]{1,48}$/;

/** Stage keys worth recording: hot swaps that change how the run trains. */
export const RECORDED_STAGE_KEYS: readonly string[] = [...HOT_SWAPPABLE_STAGE_KEYS].filter((k) => k !== 'probe');

export function encodeStageRecord(values: Readonly<Record<string, unknown>>): Float32Array | null {
  const parts: string[] = [];
  for (const key of RECORDED_STAGE_KEYS) {
    const value = values[key];
    if (typeof value === 'string' && SAFE_TOKEN.test(value)) parts.push(`${key}=${value}`);
  }
  if (parts.length === 0) return null;
  const text = parts.join(';');
  const out = new Float32Array(text.length);
  for (let i = 0; i < text.length; i++) out[i] = text.charCodeAt(i);
  return out;
}

export function decodeStageRecord(tensor: unknown): Record<string, string> {
  const out: Record<string, string> = {};
  if (!(tensor instanceof Float32Array) || tensor.length === 0 || tensor.length > MAX_RECORD_CHARS) return out;
  let text = '';
  for (const code of tensor) {
    if (!Number.isInteger(code) || code < 32 || code > 126) return out;
    text += String.fromCharCode(code);
  }
  for (const part of text.split(';')) {
    const eq = part.indexOf('=');
    if (eq <= 0) continue;
    const key = part.slice(0, eq);
    const value = part.slice(eq + 1);
    if (RECORDED_STAGE_KEYS.includes(key) && SAFE_TOKEN.test(value)) out[key] = value;
  }
  return out;
}

/** Returns `weights` with the stage record (and clocks, when given) attached. */
export function withStageRecord<T extends Readonly<Record<string, Float32Array>>>(
  weights: T,
  values: Readonly<Record<string, unknown>>,
  clocks?: StageClocks | null,
): Record<string, Float32Array> {
  const out: Record<string, Float32Array> = { ...weights };
  const record = encodeStageRecord(values);
  if (record) out[STAGE_RECORD_KEY] = record;
  if (clocks) out[STAGE_CLOCKS_KEY] = new Float32Array([clocks.ruleSteps, clocks.policySteps]);
  return out;
}

/** Separates model parameters from checkpoint metadata. */
export function splitStageRecord(weights: Readonly<Record<string, Float32Array>>): {
  weights: Record<string, Float32Array>;
  stage: Record<string, string>;
  /** Null for checkpoints saved before clocks were recorded. */
  clocks: StageClocks | null;
} {
  const params: Record<string, Float32Array> = {};
  for (const [key, tensor] of Object.entries(weights)) {
    if (!key.startsWith(WEIGHT_META_PREFIX)) params[key] = tensor;
  }
  return {
    weights: params,
    stage: decodeStageRecord(weights[STAGE_RECORD_KEY]),
    clocks: decodeStageClocks(weights[STAGE_CLOCKS_KEY]),
  };
}
