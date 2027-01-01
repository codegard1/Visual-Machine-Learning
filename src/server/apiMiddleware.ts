import type { IncomingMessage, ServerResponse } from 'node:http';
import {
  deserializeWeights,
  isPlainObject,
  serializeCheckpoint,
  StorageConflictError,
  StorageNotFoundError,
  StorageValidationError,
} from '../storage/serialization.ts';
import { DEFAULT_DB_PATH, SqliteStorageRepository } from '../storage/sqliteRepository.ts';
import { isPhotoSetId } from '../datasets/photoSet.ts';
import { DEFAULT_DATASET_DIR, readLocalDataset } from './datasets.ts';
import type {
  CreateSavedPredictionInput,
  CreateTrainingRunInput,
  ExportedRunPayload,
  ImportRunOptions,
  SerializedWeightTensor,
  StorageRepository,
} from '../storage/types';
import type { TokenProbability } from '../telemetry/types';

const DEFAULT_MAX_BODY_BYTES = 16 * 1024 * 1024;

export interface StorageApiMiddlewareOptions {
  readonly dbPath?: string;
  readonly repository?: StorageRepository;
  readonly maxBodyBytes?: number;
  /** Folder that `GET /api/datasets/:id` serves from; see `npm run dataset:import`. */
  readonly datasetDir?: string;
}

export type ConnectMiddleware = (
  req: IncomingMessage,
  res: ServerResponse,
  next: (err?: unknown) => void,
) => void;

export interface StorageApiMiddlewareHandle {
  readonly middleware: ConnectMiddleware;
  readonly close: () => void;
}

class PayloadTooLargeError extends Error {
  constructor(maxBytes: number) {
    super(`Request body exceeds ${maxBytes} bytes`);
    this.name = 'PayloadTooLargeError';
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

/**
 * Creates a Connect-compatible middleware exposing local `/api/*` JSON endpoints
 * backed by `SqliteStorageRepository` (or an injected `StorageRepository`).
 */
export function createStorageApiMiddleware(
  options: StorageApiMiddlewareOptions = {},
): StorageApiMiddlewareHandle {
  const dbPath = options.dbPath ?? DEFAULT_DB_PATH;
  const maxBodyBytes = options.maxBodyBytes ?? DEFAULT_MAX_BODY_BYTES;
  const datasetDir = options.datasetDir ?? DEFAULT_DATASET_DIR;
  let ownedRepo: SqliteStorageRepository | null = null;
  let closed = false;

  const getRepo = (): StorageRepository => {
    if (options.repository) return options.repository;
    if (!ownedRepo) {
      ownedRepo = new SqliteStorageRepository(dbPath);
    }
    return ownedRepo;
  };

  const close = (): void => {
    if (closed) return;
    closed = true;
    if (ownedRepo) {
      ownedRepo.close();
      ownedRepo = null;
    }
  };

  const middleware: ConnectMiddleware = (req, res, next) => {
    const rawUrl = req.url ?? '/';
    const parsedUrl = new URL(rawUrl, 'http://localhost');
    if (!parsedUrl.pathname.startsWith('/api')) {
      next();
      return;
    }

    void handleApiRequest(req, res, parsedUrl, getRepo, maxBodyBytes, datasetDir).catch((err) => {
      sendError(res, err);
    });
  };

  return { middleware, close };
}

async function handleApiRequest(
  req: IncomingMessage,
  res: ServerResponse,
  url: URL,
  getRepo: () => StorageRepository,
  maxBodyBytes: number,
  datasetDir: string,
): Promise<void> {
  const method = (req.method ?? 'GET').toUpperCase();
  const pathname = url.pathname;

  if (pathname === '/api/health') {
    assertMethod(method, ['GET']);
    sendJson(res, 200, { ok: true });
    return;
  }

  // Data sets (the Monograph's photo set) are read from a local folder in development.
  const datasetMatch = /^\/api\/datasets\/([^/]+)$/.exec(pathname);
  if (datasetMatch) {
    assertMethod(method, ['GET']);
    const datasetId = decodePathParam(datasetMatch[1]);
    if (!isPhotoSetId(datasetId)) throw new StorageValidationError('datasetId contains invalid characters');
    const dataset = readLocalDataset(datasetDir, datasetId);
    if (!dataset) {
      throw new StorageNotFoundError(
        `Data set "${datasetId}" is not installed. Run: npm run dataset:import -- <file.json>`,
      );
    }
    sendJson(res, 200, { dataset }, { 'Cache-Control': 'no-cache' });
    return;
  }

  if (pathname === '/api/runs') {
    if (method === 'GET') {
      const runs = getRepo().listRuns();
      sendJson(res, 200, { runs });
      return;
    }
    if (method === 'POST') {
      const body = await readJsonObject(req, maxBodyBytes);
      const run = getRepo().createRun(body as unknown as CreateTrainingRunInput);
      sendJson(res, 201, { run });
      return;
    }
    throw new MethodNotAllowedError(method, ['GET', 'POST']);
  }

  // Must match `/api/runs/import` BEFORE `/api/runs/:id`.
  if (pathname === '/api/runs/import') {
    assertMethod(method, ['POST']);
    const body = await readJsonObject(req, maxBodyBytes);
    let payload: ExportedRunPayload | string;
    let importOptions: ImportRunOptions | undefined;
    if ('payload' in body) {
      payload = body.payload as ExportedRunPayload | string;
      if (body.options !== undefined) {
        if (!isPlainObject(body.options)) {
          throw new StorageValidationError('options must be an object');
        }
        importOptions = body.options as ImportRunOptions;
      }
    } else {
      payload = body as unknown as ExportedRunPayload;
    }
    const run = getRepo().importRunFromJson(payload, importOptions);
    sendJson(res, 201, { run });
    return;
  }

  const runMatch = /^\/api\/runs\/([^/]+)$/.exec(pathname);
  if (runMatch) {
    const runId = decodePathParam(runMatch[1]);
    if (method === 'GET') {
      const run = getRepo().getRun(runId);
      if (!run) throw new StorageNotFoundError(`Training run "${runId}" not found`);
      sendJson(res, 200, { run });
      return;
    }
    if (method === 'DELETE') {
      const deleted = getRepo().deleteRun(runId);
      if (!deleted) throw new StorageNotFoundError(`Training run "${runId}" not found`);
      sendJson(res, 200, { deleted: true });
      return;
    }
    throw new MethodNotAllowedError(method, ['GET', 'DELETE']);
  }

  const checkpointItemMatch = /^\/api\/runs\/([^/]+)\/checkpoints\/([^/]+)$/.exec(pathname);
  if (checkpointItemMatch) {
    assertMethod(method, ['GET']);
    const runId = decodePathParam(checkpointItemMatch[1]);
    const checkpointId = decodePathParam(checkpointItemMatch[2]);
    const repo = getRepo();
    if (!repo.getRun(runId)) {
      throw new StorageNotFoundError(`Training run "${runId}" not found`);
    }
    const checkpoint = repo.getCheckpoint(checkpointId);
    if (!checkpoint || checkpoint.runId !== runId) {
      throw new StorageNotFoundError(`Checkpoint "${checkpointId}" not found`);
    }
    sendJson(res, 200, { checkpoint: serializeCheckpoint(checkpoint) });
    return;
  }

  const checkpointsMatch = /^\/api\/runs\/([^/]+)\/checkpoints$/.exec(pathname);
  if (checkpointsMatch) {
    const runId = decodePathParam(checkpointsMatch[1]);
    if (method === 'GET') {
      const repo = getRepo();
      if (!repo.getRun(runId)) {
        throw new StorageNotFoundError(`Training run "${runId}" not found`);
      }
      if (url.searchParams.get('summary') === '1') {
        const checkpoints = repo.listCheckpointSummaries(runId);
        sendJson(res, 200, { checkpoints });
        return;
      }
      const checkpoints = repo.listCheckpoints(runId).map(serializeCheckpoint);
      sendJson(res, 200, { checkpoints });
      return;
    }
    if (method === 'POST') {
      const body = await readJsonObject(req, maxBodyBytes);
      const weightsRaw = body.weights as Record<string, SerializedWeightTensor | readonly number[]> | undefined;
      if (!weightsRaw || !isPlainObject(weightsRaw)) {
        throw new StorageValidationError('weights must be an object');
      }
      const checkpoint = getRepo().saveCheckpoint({
        id: typeof body.id === 'string' ? body.id : undefined,
        runId,
        step: body.step as number,
        loss: body.loss as number,
        learningRate: body.learningRate as number,
        context: body.context as string,
        topPredictions: body.topPredictions as readonly TokenProbability[],
        weights: deserializeWeights(weightsRaw),
        createdAt: typeof body.createdAt === 'string' ? body.createdAt : undefined,
      });
      sendJson(res, 201, { checkpoint: serializeCheckpoint(checkpoint) });
      return;
    }
    throw new MethodNotAllowedError(method, ['GET', 'POST']);
  }

  const predictionsMatch = /^\/api\/runs\/([^/]+)\/predictions$/.exec(pathname);
  if (predictionsMatch) {
    const runId = decodePathParam(predictionsMatch[1]);
    if (method === 'GET') {
      const repo = getRepo();
      if (!repo.getRun(runId)) {
        throw new StorageNotFoundError(`Training run "${runId}" not found`);
      }
      const predictions = repo.listPredictions(runId);
      sendJson(res, 200, { predictions });
      return;
    }
    if (method === 'POST') {
      const body = await readJsonObject(req, maxBodyBytes);
      const input: CreateSavedPredictionInput = {
        id: typeof body.id === 'string' ? body.id : undefined,
        runId,
        step: body.step as number,
        prompt: body.prompt as string,
        generatedText: body.generatedText as string,
        createdAt: typeof body.createdAt === 'string' ? body.createdAt : undefined,
      };
      const prediction = getRepo().savePrediction(input);
      sendJson(res, 201, { prediction });
      return;
    }
    throw new MethodNotAllowedError(method, ['GET', 'POST']);
  }

  const exportMatch = /^\/api\/runs\/([^/]+)\/export$/.exec(pathname);
  if (exportMatch) {
    assertMethod(method, ['GET']);
    const runId = decodePathParam(exportMatch[1]);
    const payload = getRepo().exportRunToJson(runId);
    const headers: Record<string, string> = {};
    if (url.searchParams.get('download') === '1') {
      const safeId = runId.replace(/[^a-zA-Z0-9._-]+/g, '_');
      headers['Content-Disposition'] = `attachment; filename="run-${safeId}.json"`;
    }
    sendJson(res, 200, payload, headers);
    return;
  }

  throw new StorageNotFoundError(`API endpoint not found: ${pathname}`);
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

async function readJsonObject(
  req: IncomingMessage,
  maxBodyBytes: number,
): Promise<Record<string, unknown>> {
  const chunks: Buffer[] = [];
  let totalBytes = 0;

  for await (const chunk of req) {
    const buf = typeof chunk === 'string' ? Buffer.from(chunk, 'utf8') : (chunk as Buffer);
    totalBytes += buf.byteLength;
    if (totalBytes > maxBodyBytes) {
      throw new PayloadTooLargeError(maxBodyBytes);
    }
    chunks.push(buf);
  }

  const rawText = Buffer.concat(chunks).toString('utf8').trim();
  if (rawText.length === 0) {
    throw new StorageValidationError('Request body must not be empty');
  }

  let parsed: unknown;
  try {
    parsed = JSON.parse(rawText);
  } catch {
    throw new StorageValidationError('Invalid JSON request body');
  }

  if (!isPlainObject(parsed)) {
    throw new StorageValidationError('JSON request body must be an object');
  }

  return parsed;
}

function sendJson(
  res: ServerResponse,
  status: number,
  body: unknown,
  extraHeaders: Record<string, string> = {},
): void {
  const json = JSON.stringify(body);
  res.statusCode = status;
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  for (const [key, value] of Object.entries(extraHeaders)) {
    res.setHeader(key, value);
  }
  res.end(json);
}

function sendError(res: ServerResponse, err: unknown): void {
  if (res.headersSent) {
    res.end();
    return;
  }
  if (err instanceof StorageValidationError) {
    sendJson(res, 400, { error: err.message });
    return;
  }
  if (err instanceof StorageNotFoundError) {
    sendJson(res, 404, { error: err.message });
    return;
  }
  if (err instanceof MethodNotAllowedError) {
    sendJson(res, 405, { error: err.message }, { Allow: err.allowed.join(', ') });
    return;
  }
  if (err instanceof StorageConflictError) {
    sendJson(res, 409, { error: err.message });
    return;
  }
  if (err instanceof PayloadTooLargeError) {
    sendJson(res, 413, { error: err.message });
    return;
  }
  const message = err instanceof Error ? err.message : 'Internal server error';
  sendJson(res, 500, { error: message });
}
