import type { HandlerContext, HandlerEvent, HandlerResponse } from '@netlify/functions';
import type { Db } from 'mongodb';
import { describe, expect, it } from 'vitest';
import { InMemoryBurstRateLimiter } from '../../src/server/apiGuards';
import { areFloat32ArraysBitEqual, deserializeCheckpoint, serializeWeights } from '../../src/storage/serialization';
import type { CheckpointSummaryRecord, SerializedCheckpointRecord, TrainingRunRecord } from '../../src/storage/types';
import { createApiHandler } from './api';

type Doc = Record<string, unknown>;

function createMockDb(): Db {
  const store = new Map<string, Doc[]>();
  const getList = (name: string) => {
    let arr = store.get(name);
    if (!arr) {
      arr = [];
      store.set(name, arr);
    }
    return arr;
  };
  const matches = (doc: Doc, filter: Doc) => Object.entries(filter).every(([k, v]) => doc[k] === v);

  return {
    collection: (name: string) => ({
      async insertOne(doc: Doc) {
        getList(name).push({ ...doc });
        return { acknowledged: true };
      },
      async insertMany(docs: Doc[]) {
        for (const d of docs) getList(name).push({ ...d });
        return { acknowledged: true };
      },
      async countDocuments(filter: Doc) {
        return getList(name).filter((d) => matches(d, filter)).length;
      },
      async findOne(filter: Doc, options?: { projection?: Record<string, 0 | 1> }) {
        const found = getList(name).find((d) => matches(d, filter));
        if (!found) return null;
        const copy = { ...found };
        if (options?.projection) {
          for (const [k, v] of Object.entries(options.projection)) {
            if (v === 0) delete copy[k];
          }
        }
        return copy;
      },
      find(filter: Doc, options?: { projection?: Record<string, 0 | 1> }) {
        const rows = getList(name).filter((d) => matches(d, filter));
        return {
          sort() {
            return this;
          },
          async toArray() {
            return rows.map((d) => {
              const copy = { ...d };
              if (options?.projection) {
                for (const [k, v] of Object.entries(options.projection)) {
                  if (v === 0) delete copy[k];
                }
              }
              return copy;
            });
          },
        };
      },
      async deleteOne(filter: Doc) {
        const list = getList(name);
        const idx = list.findIndex((d) => matches(d, filter));
        if (idx < 0) return { deletedCount: 0 };
        list.splice(idx, 1);
        return { deletedCount: 1 };
      },
      async deleteMany(filter: Doc) {
        const list = getList(name);
        let count = 0;
        for (let i = list.length - 1; i >= 0; i--) {
          if (matches(list[i], filter)) {
            list.splice(i, 1);
            count++;
          }
        }
        return { deletedCount: count };
      },
    }),
  } as unknown as Db;
}

function makeEvent(method: string, path: string, body?: unknown): HandlerEvent {
  return {
    rawUrl: `https://example.netlify.app${path}`,
    rawQuery: '',
    path,
    httpMethod: method,
    headers: body !== undefined ? { 'content-type': 'application/json' } : {},
    multiValueHeaders: {},
    queryStringParameters: null,
    multiValueQueryStringParameters: null,
    body: body !== undefined ? JSON.stringify(body) : null,
    isBase64Encoded: false,
  };
}

function makeContext(sub?: string): HandlerContext {
  return {
    callbackWaitsForEmptyEventLoop: false,
    functionName: 'api',
    functionVersion: '1',
    invokedFunctionArn: 'arn',
    memoryLimitInMB: '1024',
    awsRequestId: 'req-1',
    logGroupName: 'lg',
    logStreamName: 'ls',
    clientContext: sub ? { user: { sub, email: `${sub}@example.com` } } : undefined,
    getRemainingTimeInMillis: () => 10_000,
    done: () => {},
    fail: () => {},
    succeed: () => {},
  };
}

describe('Netlify Functions API handler', () => {
  it('allows unauthenticated /api/health and rejects unauthenticated data endpoints with 401', async () => {
    const db = createMockDb();
    const api = createApiHandler({
      getDb: async () => db,
      enforceRateLimit: async () => {},
      burstLimiter: new InMemoryBurstRateLimiter(),
    });

    const health = (await api(makeEvent('GET', '/api/health'), makeContext())) as HandlerResponse;
    expect(health.statusCode).toBe(200);
    expect(JSON.parse(health.body ?? '{}')).toEqual({
      ok: true,
      backend: 'atlas',
      authRequired: true,
    });

    const unauth = (await api(makeEvent('GET', '/api/runs'), makeContext())) as HandlerResponse;
    expect(unauth.statusCode).toBe(401);
  });

  it('enforces per-account isolation, lazy checkpoint summaries, and strict schema validation', async () => {
    const db = createMockDb();
    const api = createApiHandler({
      getDb: async () => db,
      enforceRateLimit: async () => {},
      burstLimiter: new InMemoryBurstRateLimiter(),
    });

    // Reject unknown field
    const badRun = (await api(
      makeEvent('POST', '/api/runs', {
        name: 'Bad',
        corpusName: 'default',
        vocabSize: 27,
        config: { algorithmId: 'char-mlp' },
        extraField: true,
      }),
      makeContext('acct-a'),
    )) as HandlerResponse;
    expect(badRun.statusCode).toBe(400);

    // Create run for Account A
    const created = (await api(
      makeEvent('POST', '/.netlify/functions/api/runs', {
        id: 'run-a1',
        name: 'Account A Run',
        corpusName: 'default',
        vocabSize: 27,
        config: { algorithmId: 'char-mlp', learningRate: 0.1 },
      }),
      makeContext('acct-a'),
    )) as HandlerResponse;
    expect(created.statusCode).toBe(201);
    expect((JSON.parse(created.body ?? '{}') as { run: TrainingRunRecord }).run.id).toBe('run-a1');

    // Save checkpoint for Account A
    const weights = new Float32Array([0.25, -1.5, 2.75]);
    const savedCp = (await api(
      makeEvent('POST', '/api/runs/run-a1/checkpoints', {
        id: 'cp-a1',
        step: 100,
        loss: 1.5,
        learningRate: 0.1,
        context: 'abc',
        topPredictions: [],
        weights: serializeWeights({ W1: weights }),
      }),
      makeContext('acct-a'),
    )) as HandlerResponse;
    expect(savedCp.statusCode).toBe(201);

    // Listing checkpoints returns summaries ONLY (no weights)
    const listed = (await api(
      makeEvent('GET', '/api/runs/run-a1/checkpoints'),
      makeContext('acct-a'),
    )) as HandlerResponse;
    expect(listed.statusCode).toBe(200);
    const summaries = (JSON.parse(listed.body ?? '{}') as { checkpoints: CheckpointSummaryRecord[] }).checkpoints;
    expect(summaries).toHaveLength(1);
    expect(summaries[0].weightByteLength).toBe(12);
    expect((summaries[0] as unknown as Record<string, unknown>).weights).toBeUndefined();

    // Lazy fetch of single checkpoint returns exact weights
    const single = (await api(
      makeEvent('GET', '/api/runs/run-a1/checkpoints/cp-a1'),
      makeContext('acct-a'),
    )) as HandlerResponse;
    expect(single.statusCode).toBe(200);
    const decoded = deserializeCheckpoint(
      (JSON.parse(single.body ?? '{}') as { checkpoint: SerializedCheckpointRecord }).checkpoint,
    );
    expect(areFloat32ArraysBitEqual(decoded.weights.W1, weights)).toBe(true);

    // Account B cannot access Account A's run or checkpoint (404, never leaks existence)
    const crossRun = (await api(
      makeEvent('GET', '/api/runs/run-a1'),
      makeContext('acct-b'),
    )) as HandlerResponse;
    expect(crossRun.statusCode).toBe(404);

    const crossCp = (await api(
      makeEvent('GET', '/api/runs/run-a1/checkpoints/cp-a1'),
      makeContext('acct-b'),
    )) as HandlerResponse;
    expect(crossCp.statusCode).toBe(404);
  });
});
