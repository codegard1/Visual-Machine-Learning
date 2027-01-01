import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import type { IncomingMessage, ServerResponse } from 'node:http';
import { PassThrough } from 'node:stream';
import type { HandlerContext, HandlerEvent, HandlerResponse } from '@netlify/functions';
import type { Db } from 'mongodb';
import { afterEach, describe, expect, it } from 'vitest';
import { createApiHandler } from '../../netlify/functions/api';
import { encodePhotoSet, type PhotoSetDocument } from '../datasets/photoSet';
import { makeTestPhotoSet } from '../datasets/photoSetTestKit';
import { SqliteStorageRepository } from '../storage/sqliteRepository';
import { InMemoryBurstRateLimiter } from './apiGuards';
import { createStorageApiMiddleware } from './apiMiddleware';
import {
  DATASET_COLLECTION,
  describeAtlasFailure,
  readAtlasDataset,
  readLocalDataset,
  upsertAtlasDataset,
  writeLocalDataset,
} from './datasets';

const sample = (id = 'test-xor'): PhotoSetDocument => ({
  ...encodePhotoSet(makeTestPhotoSet({ kind: 'xor', count: 12, heldOut: 4 })),
  id,
});

type Doc = Record<string, unknown>;

/** The two MongoDB calls the data-set code makes, over a plain map, with a count of the reads. */
function createDatasetDb(): { db: Db; stored: Map<string, Doc>; reads: () => number; collections: string[] } {
  const stored = new Map<string, Doc>();
  const collections: string[] = [];
  let reads = 0;
  const db = {
    collection: (name: string) => {
      collections.push(name);
      return {
        async findOne(filter: { _id: string }) {
          reads++;
          const found = stored.get(filter._id);
          return found ? { ...found } : null;
        },
        async replaceOne(filter: { _id: string }, doc: Doc, options?: { upsert?: boolean }) {
          if (!stored.has(filter._id) && !options?.upsert) return { matchedCount: 0 };
          stored.set(filter._id, { _id: filter._id, ...doc });
          return { matchedCount: 1 };
        },
      };
    },
  } as unknown as Db;
  return { db, stored, reads: () => reads, collections };
}

function makeEvent(method: string, urlPath: string, headers: Record<string, string> = {}): HandlerEvent {
  return {
    rawUrl: `https://example.netlify.app${urlPath}`,
    rawQuery: '',
    path: urlPath,
    httpMethod: method,
    headers,
    multiValueHeaders: {},
    queryStringParameters: null,
    multiValueQueryStringParameters: null,
    body: null,
    isBase64Encoded: false,
  };
}

/** A request with no signed-in user, as every Monograph reader's is. */
const anonymous = { clientContext: undefined } as unknown as HandlerContext;

const tempDirs: string[] = [];
function tempDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'vml-datasets-'));
  tempDirs.push(dir);
  return dir;
}

afterEach(() => {
  while (tempDirs.length > 0) fs.rmSync(tempDirs.pop()!, { recursive: true, force: true });
});

describe('data sets in the local folder', () => {
  it('writes a data set as <id>.json and reads it back', () => {
    const dir = path.join(tempDir(), 'not', 'made', 'yet');
    const doc = sample();

    expect(readLocalDataset(dir, doc.id)).toBeNull();
    const file = writeLocalDataset(dir, doc);
    expect(file).toBe(path.join(dir, 'test-xor.json'));
    expect(readLocalDataset(dir, doc.id)).toEqual(doc);
  });

  it('refuses ids that could leave the folder', () => {
    const dir = tempDir();
    expect(() => readLocalDataset(dir, '../outside')).toThrow('not a valid data set id');
    expect(() => writeLocalDataset(dir, { ...sample(), id: '../outside' })).toThrow('not a valid data set id');
    expect(fs.readdirSync(path.dirname(dir)).includes('outside.json')).toBe(false);
  });

  it('rejects a file that is not a valid data set', () => {
    const dir = tempDir();
    fs.writeFileSync(path.join(dir, 'broken.json'), JSON.stringify({ id: 'broken', kind: 'photo-set' }));
    expect(() => readLocalDataset(dir, 'broken')).toThrow();
  });
});

describe('data sets in MongoDB', () => {
  it('stores a data set under its id, replaces it on a second import, and reads it back clean', async () => {
    const { db, stored, collections } = createDatasetDb();
    const doc = sample();

    expect(await readAtlasDataset(db, doc.id)).toBeNull();
    await upsertAtlasDataset(db, doc);
    await upsertAtlasDataset(db, { ...doc, source: 'imported again' });

    expect([...stored.keys()]).toEqual(['test-xor']);
    expect(stored.get('test-xor')?.updatedAt).toEqual(expect.any(String));
    expect(new Set(collections)).toEqual(new Set([DATASET_COLLECTION]));
    // What comes back is the data set alone: no _id, no updatedAt.
    expect(await readAtlasDataset(db, doc.id)).toEqual({ ...doc, source: 'imported again' });
  });

  it('does not query for an id that is not a valid data set id', async () => {
    const { db, reads } = createDatasetDb();
    expect(await readAtlasDataset(db, '$where')).toBeNull();
    expect(reads()).toBe(0);
  });
});

describe('explaining a failed MongoDB step', () => {
  /** An error shaped like the driver's: a name, a message, sometimes a numeric code. */
  function driverError(name: string, message: string, code?: number): Error {
    const error = new Error(message);
    error.name = name;
    if (code !== undefined) Object.assign(error, { code, codeName: 'AtlasError' });
    return error;
  }

  it('names the user name and password when Atlas rejects the sign-in', () => {
    const atlas = describeAtlasFailure(driverError('MongoServerError', 'bad auth : authentication failed', 8000));
    expect(atlas).toContain('rejected the user name or password in MONGODB_URI');
    expect(atlas).toContain('Database Access');
    expect(atlas).toContain('<db_password> placeholder');
    expect(atlas).toContain('percent-encode');
    expect(atlas).not.toContain('\n');

    // A self-hosted server answers code 18, whatever its wording; some drivers give only the words.
    const selfHosted = describeAtlasFailure(driverError('MongoServerError', 'Authentication failed.', 18));
    const codeOnly = describeAtlasFailure(driverError('MongoServerError', 'credentials were refused', 18));
    const wordsOnly = describeAtlasFailure(driverError('MongoServerError', 'bad auth : authentication failed'));
    expect(selfHosted).toBe(atlas);
    expect(codeOnly).toBe(atlas);
    expect(wordsOnly).toBe(atlas);
  });

  it('does not blame the password for other refusals that carry the Atlas code', () => {
    expect(describeAtlasFailure(driverError('MongoServerError', 'cluster tier does not allow this', 8000))).toBe(
      'The MongoDB step failed: MongoServerError: cluster tier does not allow this',
    );
  });

  it('says a sign-in is missing when the connection string carries no user', () => {
    const text = describeAtlasFailure(driverError('MongoServerError', 'command update requires authentication', 13));
    expect(text).toContain('wants a sign-in');
    expect(text).toContain('user name and password');
    expect(text).not.toContain('may not write');
  });

  it('points at the address list and the host name when the cluster cannot be reached', () => {
    for (const error of [
      driverError('MongoServerSelectionError', 'Server selection timed out after 5000 ms'),
      // What Atlas does to an address that is not on its list: it just closes the connection.
      driverError('MongoServerSelectionError', 'connection <monitor> to 203.0.113.7:27017 closed'),
      driverError('MongoNetworkError', 'connection 1 to 10.0.0.1:27017 closed'),
      driverError('Error', 'querySrv ENOTFOUND _mongodb._tcp.cluster0.example.mongodb.net'),
      driverError('Error', 'connect ECONNREFUSED 127.0.0.1:27017'),
    ]) {
      const text = describeAtlasFailure(error);
      expect(text).toContain('Could not reach the MongoDB cluster');
      expect(text).toContain('Network Access');
      expect(text).toContain(error.message);
      expect(text).not.toContain('\n');
    }
  });

  it('says so when the connection string itself is malformed', () => {
    const text = describeAtlasFailure(
      driverError('MongoParseError', 'Invalid scheme, expected connection string to start with "mongodb://"'),
    );
    expect(text).toContain('MONGODB_URI is not a valid connection string');
    expect(text).toContain('Invalid scheme');
  });

  it('tells a signed-in user without write access apart from a rejected sign-in', () => {
    const text = describeAtlasFailure(
      // Atlas uses the same code, 8000, as for a rejected sign-in.
      driverError('MongoServerError', 'user is not allowed to do action [update] on [vml_cad.datasets]', 8000),
    );
    expect(text).toContain('may not write');
    expect(text).toContain('readWrite');
    expect(describeAtlasFailure(driverError('MongoServerError', 'not authorized on vml_cad', 13))).toContain(
      'may not write',
    );
    expect(describeAtlasFailure(driverError('MongoServerError', 'Unauthorized', 13))).toContain('may not write');
  });

  it('never repeats credentials that a message quotes from the connection string', () => {
    for (const error of [
      driverError('MongoParseError', 'Unable to parse mongodb+srv://reader:s3cret%21@cluster0.example.mongodb.net/ as a connection string'),
      driverError('MongoServerSelectionError', 'getaddrinfo ENOTFOUND for mongodb://reader:s3cret@db.internal:27017'),
      driverError('SomethingElse', 'failed against MONGODB://reader:s3cret@db.internal'),
    ]) {
      const text = describeAtlasFailure(error);
      expect(text).not.toContain('s3cret');
      expect(text).not.toContain('reader');
      expect(text).toContain('<credentials>@');
    }
  });

  it('still says something useful about an error it does not recognise', () => {
    expect(describeAtlasFailure(driverError('MongoBulkWriteError', 'document too large'))).toBe(
      'The MongoDB step failed: MongoBulkWriteError: document too large',
    );
    expect(describeAtlasFailure('plain string')).toBe('The MongoDB step failed: Error: plain string');
    expect(describeAtlasFailure(null)).toBe('The MongoDB step failed: Error: null');
  });
});

describe('GET /api/datasets/:id on the production API', () => {
  function setup() {
    const atlas = createDatasetDb();
    let ownerChecks = 0;
    const api = createApiHandler({
      getDb: async () => atlas.db,
      enforceRateLimit: async () => {
        ownerChecks++;
      },
      burstLimiter: new InMemoryBurstRateLimiter(),
      datasetCache: new Map(),
    });
    const get = async (urlPath: string, method = 'GET', ip = '203.0.113.7'): Promise<HandlerResponse> =>
      (await api(makeEvent(method, urlPath, { 'x-nf-client-connection-ip': ip }), anonymous)) as HandlerResponse;
    return { ...atlas, get, ownerChecks: () => ownerChecks };
  }

  it('serves a data set to a reader who is not signed in, cacheable for a day', async () => {
    const { db, get, ownerChecks } = setup();
    const doc = sample();
    await upsertAtlasDataset(db, doc);

    const res = await get('/api/datasets/test-xor');

    expect(res.statusCode).toBe(200);
    expect(JSON.parse(res.body ?? '{}')).toEqual({ dataset: doc });
    expect(res.headers?.['Cache-Control']).toBe('public, max-age=86400');
    expect(String(res.headers?.['Content-Type'])).toContain('application/json');
    // The per-owner limiter is for signed-in storage; it is not consulted here.
    expect(ownerChecks()).toBe(0);
  });

  it('reads MongoDB once per data set and answers repeats from memory', async () => {
    const { db, get, reads } = setup();
    await upsertAtlasDataset(db, sample());

    for (let i = 0; i < 5; i++) expect((await get('/api/datasets/test-xor')).statusCode).toBe(200);

    expect(reads()).toBe(1);
  });

  it('answers 404 for a data set that is not installed, without asking MongoDB every time', async () => {
    const { get, reads } = setup();

    for (let i = 0; i < 5; i++) {
      const res = await get('/api/datasets/not-there');
      expect(res.statusCode).toBe(404);
      expect(JSON.parse(res.body ?? '{}').error).toContain('not installed');
    }

    expect(reads()).toBe(1);
  });

  it('is read-only and still refuses everything else without a sign-in', async () => {
    const { get, stored } = setup();

    for (const method of ['POST', 'PUT', 'DELETE', 'PATCH']) {
      const res = await get('/api/datasets/test-xor', method);
      expect(res.statusCode).toBe(405);
      expect(res.headers?.Allow).toBe('GET');
    }
    expect(stored.size).toBe(0);
    expect((await get('/api/datasets')).statusCode).toBe(401);
    expect((await get('/api/datasets/a/b')).statusCode).toBe(401);
    expect((await get('/api/runs')).statusCode).toBe(401);
  });

  it('refuses ids that are not plain names before touching MongoDB', async () => {
    const { get, reads } = setup();

    for (const bad of ['..%2Fsecrets', '%24where', 'a%20b', 'x'.repeat(200)]) {
      expect((await get(`/api/datasets/${bad}`)).statusCode).toBe(400);
    }
    expect(reads()).toBe(0);
  });

  it('limits how fast one address may ask, separately from other addresses', async () => {
    const { db, get } = setup();
    await upsertAtlasDataset(db, sample());

    for (let i = 0; i < 60; i++) expect((await get('/api/datasets/test-xor')).statusCode).toBe(200);
    const limited = await get('/api/datasets/test-xor');
    expect(limited.statusCode).toBe(429);
    expect(limited.headers?.['Retry-After']).toBeDefined();

    expect((await get('/api/datasets/test-xor', 'GET', '198.51.100.9')).statusCode).toBe(200);
  });

  it('answers 500, not the stored bytes, when the stored record is not a valid data set', async () => {
    const { stored, get } = setup();
    stored.set('broken', { _id: 'broken', id: 'broken', kind: 'photo-set', secret: 'do not leak' });

    const res = await get('/api/datasets/broken');

    expect(res.statusCode).toBeGreaterThanOrEqual(400);
    expect(res.body ?? '').not.toContain('do not leak');
  });
});

describe('GET /api/datasets/:id on the development server', () => {
  interface Result {
    readonly status: number;
    readonly headers: Record<string, string>;
    readonly body: string;
  }

  function request(
    middleware: (req: IncomingMessage, res: ServerResponse, next: (err?: unknown) => void) => void,
    method: string,
    url: string,
  ): Promise<Result> {
    return new Promise((resolve, reject) => {
      const req = new PassThrough() as unknown as IncomingMessage;
      req.method = method;
      req.url = url;
      req.headers = {};
      const headers: Record<string, string> = {};
      const res = {
        statusCode: 200,
        headersSent: false,
        setHeader(name: string, value: string | number | readonly string[]) {
          headers[name.toLowerCase()] = Array.isArray(value) ? value.join(', ') : String(value);
        },
        end(chunk?: string | Buffer) {
          res.headersSent = true;
          resolve({ status: res.statusCode, headers, body: chunk === undefined ? '' : chunk.toString() });
        },
      };
      middleware(req, res as unknown as ServerResponse, (err) =>
        err ? reject(err) : resolve({ status: -1, headers, body: '' }),
      );
      (req as unknown as PassThrough).end();
    });
  }

  function setup() {
    // Served from a folder inside the temporary one, so a file beside it is ours to plant.
    const dir = path.join(tempDir(), 'served');
    fs.mkdirSync(dir);
    const repo = new SqliteStorageRepository(':memory:');
    const handle = createStorageApiMiddleware({ repository: repo, datasetDir: dir });
    const close = (): void => {
      handle.close();
      repo.close();
    };
    return { dir, middleware: handle.middleware, close };
  }

  it('serves a data set from the local folder, and picks up a fresh import without a restart', async () => {
    const { dir, middleware, close } = setup();
    const doc = sample();

    const before = await request(middleware, 'GET', '/api/datasets/test-xor');
    expect(before.status).toBe(404);
    expect(JSON.parse(before.body).error).toContain('npm run dataset:import');

    writeLocalDataset(dir, doc);
    const after = await request(middleware, 'GET', '/api/datasets/test-xor');
    expect(after.status).toBe(200);
    expect(JSON.parse(after.body)).toEqual({ dataset: doc });
    expect(after.headers['cache-control']).toBe('no-cache');
    close();
  });

  it('refuses other methods and ids that could leave the folder', async () => {
    const { dir, middleware, close } = setup();
    fs.writeFileSync(path.join(path.dirname(dir), 'outside.json'), JSON.stringify(sample('outside')));

    const post = await request(middleware, 'POST', '/api/datasets/test-xor');
    expect(post.status).toBe(405);
    for (const bad of ['..%2Foutside', '%2E%2E%2Foutside', 'Upper', 'a.b']) {
      expect((await request(middleware, 'GET', `/api/datasets/${bad}`)).status).toBe(400);
    }
    close();
  });
});
