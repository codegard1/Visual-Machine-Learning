import type { Handler, HandlerContext, HandlerEvent, HandlerResponse } from '@netlify/functions';
import type { Db } from 'mongodb';
import {
  API_LIMITS,
  InMemoryBurstRateLimiter,
  type RateLimitTier,
  validateCreateCheckpointPayload,
  validateCreatePredictionPayload,
  validateCreateRunPayload,
  validateImportRunPayload,
  validateSafeId,
} from '../../src/server/apiGuards.ts';
import type { PhotoSetDocument } from '../../src/datasets/photoSet.ts';
import { DATASET_CACHE_CONTROL, readAtlasDataset } from '../../src/server/datasets.ts';
import {
  enforceAtlasRateLimit,
  getAtlasDb,
  MongoStorageRepository,
} from '../../src/storage/mongoRepository.ts';
import {
  isPlainObject,
  serializeCheckpoint,
  StorageAuthError,
  StorageConflictError,
  StorageNotFoundError,
  StorageQuotaError,
  StorageRateLimitError,
  StorageValidationError,
} from '../../src/storage/serialization.ts';

class PayloadTooLargeError extends Error {
  readonly code?: string;

  constructor(message: string, code?: string) {
    super(message);
    this.name = 'PayloadTooLargeError';
    this.code = code;
  }
}

class MethodNotAllowedError extends Error {
  readonly allowed: readonly string[];

  constructor(method: string, allowed: readonly string[]) {
    super(`Method ${method} not allowed`);
    this.name = 'MethodNotAllowedError';
    this.allowed = allowed;
  }
}

export interface NetlifyApiDependencies {
  readonly getDb?: () => Promise<Db>;
  readonly enforceRateLimit?: (db: Db, ownerId: string, tier: RateLimitTier) => Promise<void>;
  readonly burstLimiter?: InMemoryBurstRateLimiter;
  /** Data sets already read by this container; injected by tests to keep them apart. */
  readonly datasetCache?: Map<string, PhotoSetDocument>;
}

const defaultBurstLimiter = new InMemoryBurstRateLimiter();
const defaultDatasetCache = new Map<string, PhotoSetDocument>();
/** How long a data set found missing is not looked up again, so strangers cannot make Atlas work. */
const DATASET_MISS_TTL_MS = 60_000;

/**
 * Creates a Netlify Functions v1 handler backed by MongoDB Atlas and secured by
 * Netlify Identity edge JWT verification (`context.clientContext.user.sub`).
 *
 * Uses Functions v1 so Netlify's edge validates the Identity JWT before invocation
 * with zero extra outbound HTTP calls, minimizing free-tier latency and bandwidth.
 */
export function createApiHandler(deps: NetlifyApiDependencies = {}): Handler {
  const getDb = deps.getDb ?? getAtlasDb;
  const enforceRateLimit = deps.enforceRateLimit ?? enforceAtlasRateLimit;
  const burstLimiter = deps.burstLimiter ?? defaultBurstLimiter;
  const datasetCache = deps.datasetCache ?? defaultDatasetCache;
  const datasetMisses = new Map<string, number>();

  return async (event: HandlerEvent, context: HandlerContext): Promise<HandlerResponse> => {
    try {
      const method = (event.httpMethod ?? 'GET').toUpperCase();
      const pathname = normalizeApiPath(event.path ?? '/');

      if (pathname === '/api/health') {
        assertMethod(method, ['GET']);
        return jsonResponse(200, { ok: true, backend: 'atlas', authRequired: true });
      }

      // Data sets are public and read-only: the Monograph is read without signing in. Requests
      // are limited per caller address, and a warm container answers repeats from memory, so
      // Atlas is read once per data set (or once a minute while one is missing).
      const datasetMatch = /^\/api\/datasets\/([^/]+)$/.exec(pathname);
      if (datasetMatch) {
        assertMethod(method, ['GET']);
        const datasetId = validateSafeId(decodePathParam(datasetMatch[1]), 'datasetId');
        burstLimiter.check(`anon:${clientAddress(event)}`, 'read');
        let dataset = datasetCache.get(datasetId) ?? null;
        if (!dataset && Date.now() - (datasetMisses.get(datasetId) ?? -Infinity) >= DATASET_MISS_TTL_MS) {
          dataset = await readAtlasDataset(await getDb(), datasetId);
          if (dataset) datasetCache.set(datasetId, dataset);
          else {
            if (datasetMisses.size > 100) datasetMisses.clear();
            datasetMisses.set(datasetId, Date.now());
          }
        }
        if (!dataset) throw new StorageNotFoundError(`Data set "${datasetId}" is not installed`);
        return jsonResponse(200, { dataset }, { 'Cache-Control': DATASET_CACHE_CONTROL });
      }

      // Authenticate via Netlify Identity edge-verified clientContext
      const ownerId = extractAuthenticatedUserId(context);

      // Determine rate-limit tier and enforce warm-container burst guard before touching Atlas
      const tier = resolveRateLimitTier(method, pathname);
      burstLimiter.check(ownerId, tier);

      const db = await getDb();
      await enforceRateLimit(db, ownerId, tier);

      const repo = new MongoStorageRepository(db, ownerId);

      if (pathname === '/api/runs') {
        if (method === 'GET') {
          const runs = await repo.listRuns();
          return jsonResponse(200, { runs });
        }
        if (method === 'POST') {
          const body = parseJsonBody(event, API_LIMITS.MAX_BODY_BYTES);
          const input = validateCreateRunPayload(body);
          const run = await repo.createRun(input);
          return jsonResponse(201, { run });
        }
        throw new MethodNotAllowedError(method, ['GET', 'POST']);
      }

      // Match `/api/runs/import` before `/api/runs/:id`
      if (pathname === '/api/runs/import') {
        assertMethod(method, ['POST']);
        const body = parseJsonBody(event, API_LIMITS.MAX_IMPORT_BODY_BYTES);
        const { payload, options } = validateImportRunPayload(body);
        const run = await repo.importRunFromJson(payload, options);
        return jsonResponse(201, { run });
      }

      const runMatch = /^\/api\/runs\/([^/]+)$/.exec(pathname);
      if (runMatch) {
        const runId = validateSafeId(decodePathParam(runMatch[1]), 'runId');
        if (method === 'GET') {
          const run = await repo.getRun(runId);
          if (!run) throw new StorageNotFoundError(`Training run "${runId}" not found`);
          return jsonResponse(200, { run });
        }
        if (method === 'DELETE') {
          const deleted = await repo.deleteRun(runId);
          if (!deleted) throw new StorageNotFoundError(`Training run "${runId}" not found`);
          return jsonResponse(200, { deleted: true });
        }
        throw new MethodNotAllowedError(method, ['GET', 'DELETE']);
      }

      // Lazy single-checkpoint fetch (returns full float32 weights for one checkpoint)
      const checkpointItemMatch = /^\/api\/runs\/([^/]+)\/checkpoints\/([^/]+)$/.exec(pathname);
      if (checkpointItemMatch) {
        assertMethod(method, ['GET']);
        const runId = validateSafeId(decodePathParam(checkpointItemMatch[1]), 'runId');
        const checkpointId = validateSafeId(decodePathParam(checkpointItemMatch[2]), 'checkpointId');
        const checkpoint = await repo.getCheckpoint(runId, checkpointId);
        if (!checkpoint) {
          throw new StorageNotFoundError(`Checkpoint "${checkpointId}" not found`);
        }
        return jsonResponse(200, { checkpoint: serializeCheckpoint(checkpoint) });
      }

      // Checkpoint list ALWAYS returns lightweight summaries (weights excluded) to prevent 6 MB payload caps
      const checkpointsMatch = /^\/api\/runs\/([^/]+)\/checkpoints$/.exec(pathname);
      if (checkpointsMatch) {
        const runId = validateSafeId(decodePathParam(checkpointsMatch[1]), 'runId');
        if (method === 'GET') {
          const run = await repo.getRun(runId);
          if (!run) throw new StorageNotFoundError(`Training run "${runId}" not found`);
          const checkpoints = await repo.listCheckpointSummaries(runId);
          return jsonResponse(200, { checkpoints });
        }
        if (method === 'POST') {
          const body = parseJsonBody(event, API_LIMITS.MAX_BODY_BYTES);
          const input = validateCreateCheckpointPayload(runId, body);
          const checkpoint = await repo.saveCheckpoint(input);
          return jsonResponse(201, { checkpoint: serializeCheckpoint(checkpoint) });
        }
        throw new MethodNotAllowedError(method, ['GET', 'POST']);
      }

      const predictionsMatch = /^\/api\/runs\/([^/]+)\/predictions$/.exec(pathname);
      if (predictionsMatch) {
        const runId = validateSafeId(decodePathParam(predictionsMatch[1]), 'runId');
        if (method === 'GET') {
          const run = await repo.getRun(runId);
          if (!run) throw new StorageNotFoundError(`Training run "${runId}" not found`);
          const predictions = await repo.listPredictions(runId);
          return jsonResponse(200, { predictions });
        }
        if (method === 'POST') {
          const body = parseJsonBody(event, API_LIMITS.MAX_BODY_BYTES);
          const input = validateCreatePredictionPayload(runId, body);
          const prediction = await repo.savePrediction(input);
          return jsonResponse(201, { prediction });
        }
        throw new MethodNotAllowedError(method, ['GET', 'POST']);
      }

      const exportMatch = /^\/api\/runs\/([^/]+)\/export$/.exec(pathname);
      if (exportMatch) {
        assertMethod(method, ['GET']);
        const runId = validateSafeId(decodePathParam(exportMatch[1]), 'runId');
        const run = await repo.getRun(runId);
        if (!run) throw new StorageNotFoundError(`Training run "${runId}" not found`);
        const summaries = await repo.listCheckpointSummaries(runId);
        // Base64 expands binary by ~4/3; reject early before loading blobs if export would exceed safe cap
        const estimatedBytes = summaries.reduce((acc, s) => acc + Math.ceil(s.weightByteLength * 1.4) + 512, 0);
        if (estimatedBytes > API_LIMITS.MAX_EXPORT_RESPONSE_BYTES) {
          throw new PayloadTooLargeError(
            'Run export exceeds single-response limit; use client-side batched export',
            'EXPORT_TOO_LARGE',
          );
        }
        const payload = await repo.exportRunToJson(runId);
        const serialized = JSON.stringify(payload);
        if (Buffer.byteLength(serialized, 'utf8') > API_LIMITS.MAX_EXPORT_RESPONSE_BYTES) {
          throw new PayloadTooLargeError(
            'Run export exceeds single-response limit; use client-side batched export',
            'EXPORT_TOO_LARGE',
          );
        }
        return {
          statusCode: 200,
          headers: {
            'Content-Type': 'application/json; charset=utf-8',
            'Cache-Control': 'no-store',
          },
          body: serialized,
        };
      }

      throw new StorageNotFoundError(`API endpoint not found: ${pathname}`);
    } catch (err) {
      return errorResponse(err);
    }
  };
}

export const handler: Handler = createApiHandler();

function normalizeApiPath(rawPath: string): string {
  // Handle both direct `/.netlify/functions/api/...` and rewritten `/api/...` paths
  const stripped = rawPath.replace(/^\/\.netlify\/functions\/api(?=\/|$)/, '/api');
  if (stripped === '' || stripped === '/') return '/api';
  return stripped.length > 1 && stripped.endsWith('/') ? stripped.slice(0, -1) : stripped;
}

function extractAuthenticatedUserId(context: HandlerContext): string {
  const user = (context.clientContext as { user?: { sub?: unknown } } | undefined)?.user;
  if (!user || typeof user.sub !== 'string' || user.sub.trim().length === 0) {
    throw new StorageAuthError('Authentication required. Please sign in with Netlify Identity.');
  }
  return user.sub.trim();
}

/** The caller's address as Netlify reports it; anonymous requests are rate-limited by it. */
function clientAddress(event: HandlerEvent): string {
  return getHeader(event.headers, 'x-nf-client-connection-ip')?.trim() || 'unknown';
}

function resolveRateLimitTier(method: string, pathname: string): RateLimitTier {
  if (pathname === '/api/runs/import' || pathname.endsWith('/export')) {
    return 'transfer';
  }
  if (method === 'GET' || method === 'HEAD') {
    return 'read';
  }
  return 'write';
}

function assertMethod(method: string, allowed: readonly string[]): void {
  if (!allowed.includes(method)) {
    throw new MethodNotAllowedError(method, allowed);
  }
}

function decodePathParam(raw: string): string {
  try {
    return decodeURIComponent(raw);
  } catch {
    throw new StorageValidationError(`Malformed URL path parameter: ${raw}`);
  }
}

function parseJsonBody(event: HandlerEvent, maxBytes: number): Record<string, unknown> {
  const contentType = getHeader(event.headers, 'content-type') ?? '';
  if (!contentType.toLowerCase().includes('application/json')) {
    throw new StorageValidationError('Content-Type must be application/json');
  }
  const rawBody = event.body ?? '';
  const bodyText = event.isBase64Encoded
    ? Buffer.from(rawBody, 'base64').toString('utf8')
    : rawBody;

  const byteLength = Buffer.byteLength(bodyText, 'utf8');
  if (byteLength > maxBytes) {
    throw new PayloadTooLargeError(`Request body exceeds ${maxBytes} bytes`);
  }
  const trimmed = bodyText.trim();
  if (trimmed.length === 0) {
    throw new StorageValidationError('Request body must not be empty');
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(trimmed);
  } catch {
    throw new StorageValidationError('Invalid JSON request body');
  }
  if (!isPlainObject(parsed)) {
    throw new StorageValidationError('JSON request body must be an object');
  }
  return parsed;
}

function getHeader(
  headers: Record<string, string | undefined> | undefined,
  name: string,
): string | undefined {
  if (!headers) return undefined;
  const lower = name.toLowerCase();
  for (const [k, v] of Object.entries(headers)) {
    if (k.toLowerCase() === lower) return v;
  }
  return undefined;
}

function jsonResponse(
  statusCode: number,
  body: unknown,
  extraHeaders: Record<string, string> = {},
): HandlerResponse {
  return {
    statusCode,
    headers: {
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': 'no-store',
      ...extraHeaders,
    },
    body: JSON.stringify(body),
  };
}

function errorResponse(err: unknown): HandlerResponse {
  if (err instanceof StorageAuthError) {
    return jsonResponse(401, { error: err.message });
  }
  if (err instanceof StorageValidationError) {
    return jsonResponse(400, { error: err.message });
  }
  if (err instanceof StorageQuotaError) {
    return jsonResponse(403, { error: err.message });
  }
  if (err instanceof StorageNotFoundError) {
    return jsonResponse(404, { error: err.message });
  }
  if (err instanceof MethodNotAllowedError) {
    return jsonResponse(405, { error: err.message }, { Allow: err.allowed.join(', ') });
  }
  if (err instanceof StorageConflictError) {
    return jsonResponse(409, { error: err.message });
  }
  if (err instanceof PayloadTooLargeError) {
    return jsonResponse(413, { error: err.message, ...(err.code ? { code: err.code } : {}) });
  }
  if (err instanceof StorageRateLimitError) {
    return jsonResponse(
      429,
      { error: err.message },
      { 'Retry-After': String(err.retryAfterSec) },
    );
  }
  return jsonResponse(500, { error: 'Internal server error' });
}
