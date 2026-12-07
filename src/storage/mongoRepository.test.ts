import type { Db } from 'mongodb';
import { describe, expect, it } from 'vitest';
import { API_LIMITS } from '../server/apiGuards';
import { enforceAtlasRateLimit, MongoStorageRepository } from './mongoRepository';
import {
  areFloat32ArraysBitEqual,
  StorageConflictError,
  StorageQuotaError,
  StorageRateLimitError,
} from './serialization';

type Doc = Record<string, unknown>;

/** Minimal in-memory MongoDB Collection mock for deterministic unit tests without a live cluster. */
class FakeCollection {
  private readonly docs: Doc[] = [];
  private readonly uniqueKeyFields: readonly string[];

  constructor(uniqueKeyFields: readonly string[]) {
    this.uniqueKeyFields = uniqueKeyFields;
  }

  private matches(doc: Doc, filter: Doc): boolean {
    return Object.entries(filter).every(([k, v]) => doc[k] === v);
  }

  private checkUnique(doc: Doc): void {
    const exists = this.docs.some((d) =>
      this.uniqueKeyFields.every((k) => d[k] === doc[k]),
    );
    if (exists) {
      const err = new Error('E11000 duplicate key error') as Error & { code: number };
      err.code = 11000;
      throw err;
    }
  }

  async insertOne(doc: Doc): Promise<{ acknowledged: boolean }> {
    this.checkUnique(doc);
    this.docs.push({ ...doc });
    return { acknowledged: true };
  }

  async insertMany(docs: Doc[]): Promise<{ acknowledged: boolean }> {
    for (const d of docs) {
      await this.insertOne(d);
    }
    return { acknowledged: true };
  }

  async countDocuments(filter: Doc): Promise<number> {
    return this.docs.filter((d) => this.matches(d, filter)).length;
  }

  async findOne(
    filter: Doc,
    options?: { projection?: Record<string, 0 | 1>; sort?: Record<string, 1 | -1> },
  ): Promise<Doc | null> {
    const matched = this.docs.filter((d) => this.matches(d, filter));
    if (matched.length === 0) return null;
    if (options?.sort) {
      sortDocs(matched, options.sort);
    }
    return applyProjection(matched[0], options?.projection);
  }

  find(filter: Doc, options?: { projection?: Record<string, 0 | 1> }) {
    const matched = this.docs.filter((d) => this.matches(d, filter));
    let sortSpec: Record<string, 1 | -1> | undefined;
    return {
      sort(spec: Record<string, 1 | -1>) {
        sortSpec = spec;
        return this;
      },
      async toArray(): Promise<Doc[]> {
        const copy = [...matched];
        if (sortSpec) sortDocs(copy, sortSpec);
        return copy.map((d) => applyProjection(d, options?.projection));
      },
    };
  }

  async deleteOne(filter: Doc): Promise<{ deletedCount: number }> {
    const idx = this.docs.findIndex((d) => this.matches(d, filter));
    if (idx < 0) return { deletedCount: 0 };
    this.docs.splice(idx, 1);
    return { deletedCount: 1 };
  }

  async deleteMany(filter: Doc): Promise<{ deletedCount: number }> {
    let removed = 0;
    for (let i = this.docs.length - 1; i >= 0; i--) {
      if (this.matches(this.docs[i], filter)) {
        this.docs.splice(i, 1);
        removed++;
      }
    }
    return { deletedCount: removed };
  }

  async findOneAndUpdate(
    filter: Doc,
    update: { $inc?: Record<string, number>; $setOnInsert?: Doc },
    options?: { upsert?: boolean; returnDocument?: 'after' | 'before' },
  ): Promise<Doc | null> {
    let found = this.docs.find((d) => this.matches(d, filter));
    if (!found && options?.upsert) {
      found = { ...(update.$setOnInsert ?? {}), ...filter, count: 0 };
      this.docs.push(found);
    }
    if (!found) return null;
    if (update.$inc) {
      for (const [k, delta] of Object.entries(update.$inc)) {
        found[k] = (Number(found[k]) || 0) + delta;
      }
    }
    return { ...found };
  }
}

function sortDocs(docs: Doc[], spec: Record<string, 1 | -1>): void {
  const entries = Object.entries(spec);
  docs.sort((a, b) => {
    for (const [key, dir] of entries) {
      const av = a[key];
      const bv = b[key];
      if (av === bv) continue;
      if (typeof av === 'number' && typeof bv === 'number') {
        return (av - bv) * dir;
      }
      return String(av).localeCompare(String(bv)) * dir;
    }
    return 0;
  });
}

function applyProjection(doc: Doc, projection?: Record<string, 0 | 1>): Doc {
  const copy: Doc = { ...doc };
  if (!projection) return copy;
  for (const [k, v] of Object.entries(projection)) {
    if (v === 0) delete copy[k];
  }
  return copy;
}

function createFakeDb(): Db {
  const collections: Record<string, FakeCollection> = {
    training_runs: new FakeCollection(['ownerId', 'id']),
    checkpoints: new FakeCollection(['ownerId', 'id']),
    saved_predictions: new FakeCollection(['ownerId', 'id']),
    rate_limits: new FakeCollection(['key', 'windowStart']),
  };
  return {
    collection: (name: string) => {
      if (!collections[name]) {
        collections[name] = new FakeCollection(['id']);
      }
      return collections[name];
    },
  } as unknown as Db;
}

describe('MongoStorageRepository', () => {
  it('isolates all runs, checkpoints, and predictions strictly per account', async () => {
    const db = createFakeDb();
    const userA = new MongoStorageRepository(db, 'user-sub-a');
    const userB = new MongoStorageRepository(db, 'user-sub-b');

    const runA = await userA.createRun({
      id: 'shared-run-id',
      name: 'User A Run',
      corpusName: 'default',
      vocabSize: 27,
      config: { algorithmId: 'char-mlp', learningRate: 0.1 },
    });
    expect(runA.id).toBe('shared-run-id');
    expect((runA as unknown as Record<string, unknown>).ownerId).toBeUndefined();

    // User B cannot see, get, or delete User A's run
    expect(await userB.listRuns()).toEqual([]);
    expect(await userB.getRun('shared-run-id')).toBeNull();
    expect(await userB.deleteRun('shared-run-id')).toBe(false);

    // User B can create their own run with the same ID without conflict
    const runB = await userB.createRun({
      id: 'shared-run-id',
      name: 'User B Run',
      corpusName: 'default',
      vocabSize: 27,
      config: { algorithmId: 'char-mlp' },
    });
    expect(runB.name).toBe('User B Run');

    // Save checkpoint for User A and verify exact float32 fidelity & lazy summary
    const w1 = new Float32Array([0.125, -0.5, 3.25, -0]);
    const cpA = await userA.saveCheckpoint({
      id: 'cp-1',
      runId: 'shared-run-id',
      step: 50,
      loss: 1.85,
      learningRate: 0.1,
      context: 'the',
      topPredictions: [{ token: ' ', index: 0, probability: 0.5 }],
      weights: { W1: w1 },
    });
    expect(areFloat32ArraysBitEqual(cpA.weights.W1, w1)).toBe(true);

    // Summaries omit weights and expose weightByteLength
    const summariesA = await userA.listCheckpointSummaries('shared-run-id');
    expect(summariesA).toHaveLength(1);
    expect(summariesA[0].id).toBe('cp-1');
    expect(summariesA[0].weightByteLength).toBe(16);
    expect((summariesA[0] as unknown as Record<string, unknown>).weights).toBeUndefined();
    expect((summariesA[0] as unknown as Record<string, unknown>).weightsBlob).toBeUndefined();

    // Single checkpoint lazy fetch returns bit-exact weights
    const loadedCpA = await userA.getCheckpoint('shared-run-id', 'cp-1');
    expect(loadedCpA).not.toBeNull();
    expect(areFloat32ArraysBitEqual(loadedCpA!.weights.W1, w1)).toBe(true);

    // User B cannot fetch User A's checkpoint
    expect(await userB.listCheckpointSummaries('shared-run-id')).toEqual([]);
    expect(await userB.getCheckpoint('shared-run-id', 'cp-1')).toBeNull();

    // Deleting User A's run cascades only User A's data
    expect(await userA.deleteRun('shared-run-id')).toBe(true);
    expect(await userA.listCheckpointSummaries('shared-run-id')).toEqual([]);
    expect(await userB.getRun('shared-run-id')).not.toBeNull();
  });

  it('enforces duplicate conflict errors and per-account run quotas', async () => {
    const db = createFakeDb();
    const repo = new MongoStorageRepository(db, 'user-quota');

    await repo.createRun({
      id: 'dup-run',
      name: 'First',
      corpusName: 'default',
      vocabSize: 27,
      config: { algorithmId: 'char-mlp' },
    });

    await expect(
      repo.createRun({
        id: 'dup-run',
        name: 'Second',
        corpusName: 'default',
        vocabSize: 27,
        config: { algorithmId: 'char-mlp' },
      }),
    ).rejects.toThrow(StorageConflictError);

    for (let i = 1; i < API_LIMITS.MAX_RUNS_PER_ACCOUNT; i++) {
      await repo.createRun({
        name: `Run ${i}`,
        corpusName: 'default',
        vocabSize: 27,
        config: { algorithmId: 'char-mlp' },
      });
    }

    await expect(
      repo.createRun({
        name: 'One Too Many',
        corpusName: 'default',
        vocabSize: 27,
        config: { algorithmId: 'char-mlp' },
      }),
    ).rejects.toThrow(StorageQuotaError);
  });

  it('enforces distributed per-user rate limits in MongoDB', async () => {
    const db = createFakeDb();
    const now = 1_700_000_000_000;
    for (let i = 0; i < 5; i++) {
      await enforceAtlasRateLimit(db, 'user-rl', 'transfer', now + i * 100);
    }
    await expect(enforceAtlasRateLimit(db, 'user-rl', 'transfer', now + 1000)).rejects.toThrow(
      StorageRateLimitError,
    );
    // Other account is unaffected
    await expect(enforceAtlasRateLimit(db, 'user-other', 'transfer', now + 1000)).resolves.toBeUndefined();
  });
});
