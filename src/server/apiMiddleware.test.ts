import type { IncomingMessage, ServerResponse } from 'node:http';
import { PassThrough } from 'node:stream';
import { afterEach, describe, expect, it } from 'vitest';
import { createStorageApiMiddleware } from './apiMiddleware';
import { areFloat32ArraysBitEqual, deserializeCheckpoint, serializeWeights } from '../storage/serialization';
import { SqliteStorageRepository } from '../storage/sqliteRepository';
import type { ExportedRunPayload, SerializedCheckpointRecord, TrainingRunRecord } from '../storage/types';

interface MockHttpResult {
  readonly status: number;
  readonly headers: Record<string, string>;
  readonly bodyText: string;
  readonly json: <T>() => T;
}

function invokeMiddleware(
  middleware: (req: IncomingMessage, res: ServerResponse, next: (err?: unknown) => void) => void,
  method: string,
  url: string,
  body?: unknown,
): Promise<MockHttpResult> {
  return new Promise((resolve, reject) => {
    const reqStream = new PassThrough();
    const req = reqStream as unknown as IncomingMessage;
    req.method = method;
    req.url = url;
    req.headers = body !== undefined ? { 'content-type': 'application/json' } : {};

    const chunks: Buffer[] = [];
    const headerMap: Record<string, string> = {};
    const resObj = {
      statusCode: 200,
      headersSent: false,
      setHeader(name: string, value: string | number | readonly string[]) {
        headerMap[name.toLowerCase()] = Array.isArray(value) ? value.join(', ') : String(value);
      },
      end(chunk?: string | Buffer) {
        if (chunk !== undefined) {
          chunks.push(typeof chunk === 'string' ? Buffer.from(chunk, 'utf8') : chunk);
        }
        resObj.headersSent = true;
        const bodyText = Buffer.concat(chunks).toString('utf8');
        resolve({
          status: resObj.statusCode,
          headers: headerMap,
          bodyText,
          json: <T>() => JSON.parse(bodyText) as T,
        });
      },
    };
    const res = resObj as unknown as ServerResponse;

    middleware(req, res, (err) => {
      if (err) {
        reject(err);
        return;
      }
      resolve({
        status: 404,
        headers: headerMap,
        bodyText: '',
        json: <T>() => ({}) as T,
      });
    });

    if (body !== undefined) {
      const serialized = typeof body === 'string' ? body : JSON.stringify(body);
      reqStream.end(serialized);
    } else {
      reqStream.end();
    }
  });
}

describe('Storage API middleware', () => {
  const handles: { close: () => void }[] = [];

  function setup() {
    const repo = new SqliteStorageRepository(':memory:');
    const handle = createStorageApiMiddleware({ repository: repo });
    handles.push({
      close: () => {
        handle.close();
        repo.close();
      },
    });
    return handle.middleware;
  }

  afterEach(() => {
    while (handles.length > 0) {
      handles.pop()?.close();
    }
  });

  it('serves health, run CRUD, checkpoints, predictions, export, and import with exact weight fidelity', async () => {
    const mw = setup();

    const health = await invokeMiddleware(mw, 'GET', '/api/health');
    expect(health.status).toBe(200);
    expect(health.json<{ ok: boolean }>()).toEqual({ ok: true });

    const created = await invokeMiddleware(mw, 'POST', '/api/runs', {
      id: 'api-run-1',
      name: 'API Test Run',
      corpusName: 'default',
      vocabSize: 30,
      config: { hiddenSize: 24, learningRate: 0.2 },
    });
    expect(created.status).toBe(201);
    expect(created.json<{ run: TrainingRunRecord }>().run.id).toBe('api-run-1');

    const listed = await invokeMiddleware(mw, 'GET', '/api/runs');
    expect(listed.status).toBe(200);
    expect(listed.json<{ runs: TrainingRunRecord[] }>().runs).toHaveLength(1);

    const weights0 = new Float32Array([0.125, -0.5, 3.25, -0]);
    const savedCp = await invokeMiddleware(mw, 'POST', '/api/runs/api-run-1/checkpoints', {
      step: 0,
      loss: 3.4,
      learningRate: 0.2,
      context: 'the',
      topPredictions: [{ token: ' ', index: 0, probability: 0.42 }],
      weights: serializeWeights({ W1: weights0 }),
    });
    expect(savedCp.status).toBe(201);

    const cpList = await invokeMiddleware(mw, 'GET', '/api/runs/api-run-1/checkpoints');
    expect(cpList.status).toBe(200);
    const decodedCp = deserializeCheckpoint(
      cpList.json<{ checkpoints: SerializedCheckpointRecord[] }>().checkpoints[0],
    );
    expect(areFloat32ArraysBitEqual(decodedCp.weights.W1, weights0)).toBe(true);

    const savedPred = await invokeMiddleware(mw, 'POST', '/api/runs/api-run-1/predictions', {
      step: 0,
      prompt: 'the',
      generatedText: 'the plotter draws',
    });
    expect(savedPred.status).toBe(201);

    const exported = await invokeMiddleware(mw, 'GET', '/api/runs/api-run-1/export?download=1');
    expect(exported.status).toBe(200);
    expect(exported.headers['content-disposition']).toContain('run-api-run-1.json');
    const payload = exported.json<ExportedRunPayload>();
    expect(payload.schemaVersion).toBe(1);
    expect(payload.checkpoints).toHaveLength(1);
    expect(payload.savedPredictions).toHaveLength(1);

    // Conflict when importing duplicate ID without overwrite
    const conflict = await invokeMiddleware(mw, 'POST', '/api/runs/import', payload);
    expect(conflict.status).toBe(409);

    // Import with newRunId
    const imported = await invokeMiddleware(mw, 'POST', '/api/runs/import', {
      payload,
      options: { newRunId: 'api-run-2', newName: 'API Imported' },
    });
    expect(imported.status).toBe(201);
    expect(imported.json<{ run: TrainingRunRecord }>().run.id).toBe('api-run-2');

    const importedCps = await invokeMiddleware(mw, 'GET', '/api/runs/api-run-2/checkpoints');
    const importedDecoded = deserializeCheckpoint(
      importedCps.json<{ checkpoints: SerializedCheckpointRecord[] }>().checkpoints[0],
    );
    expect(areFloat32ArraysBitEqual(importedDecoded.weights.W1, weights0)).toBe(true);

    const deleted = await invokeMiddleware(mw, 'DELETE', '/api/runs/api-run-1');
    expect(deleted.status).toBe(200);
    const missing = await invokeMiddleware(mw, 'GET', '/api/runs/api-run-1');
    expect(missing.status).toBe(404);
  });

  it('returns 400 for malformed JSON, 404 for unknown routes, and 405 for unsupported methods', async () => {
    const mw = setup();
    const badJson = await invokeMiddleware(mw, 'POST', '/api/runs', '{invalid');
    expect(badJson.status).toBe(400);

    const unknownRoute = await invokeMiddleware(mw, 'GET', '/api/unknown');
    expect(unknownRoute.status).toBe(404);

    const badMethod = await invokeMiddleware(mw, 'PUT', '/api/health');
    expect(badMethod.status).toBe(405);
    expect(badMethod.headers.allow).toBe('GET');
  });
});
