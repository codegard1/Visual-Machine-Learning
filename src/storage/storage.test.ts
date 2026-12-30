import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import { Trainer } from '../model/trainer';
import { InMemoryStorageRepository } from './memoryRepository';
import {
  areFloat32ArraysBitEqual,
  decodeWeightsFromBinary,
  encodeWeightsToBinary,
  serializeWeights,
  StorageConflictError,
  StorageNotFoundError,
  StorageValidationError,
} from './serialization';
import { SqliteStorageRepository } from './sqliteRepository';
import type { StorageRepository, WeightMap } from './types';

function captureTrainerWeights(trainer: Trainer): WeightMap {
  return {
    C: trainer.model.C.slice(),
    W1: trainer.model.W1.slice(),
    b1: trainer.model.b1.slice(),
    W2: trainer.model.W2.slice(),
    b2: trainer.model.b2.slice(),
  };
}

function runRepositoryContractTests(label: string, createRepo: () => StorageRepository): void {
  describe(`StorageRepository contract (${label})`, () => {
    const openRepos: StorageRepository[] = [];
    const makeRepo = (): StorageRepository => {
      const repo = createRepo();
      openRepos.push(repo);
      return repo;
    };

    afterEach(() => {
      while (openRepos.length > 0) {
        openRepos.pop()?.close();
      }
    });

    it('creates, retrieves, lists, and deletes runs with cascade', () => {
      const repo = makeRepo();
      const runA = repo.createRun({
        id: 'run-a',
        name: 'Alpha',
        createdAt: '2026-01-01T00:00:00.000Z',
        corpusName: 'default',
        vocabSize: 32,
        config: { contextSize: 3, hiddenSize: 24 },
      });
      const runB = repo.createRun({
        id: 'run-b',
        name: 'Beta',
        createdAt: '2026-01-02T00:00:00.000Z',
        corpusName: 'custom',
        vocabSize: 16,
        config: { contextSize: 2, hiddenSize: 12 },
      });

      expect(repo.getRun('run-a')).toEqual(runA);
      expect(repo.getRun('missing')).toBeNull();
      expect(repo.listRuns().map((r) => r.id)).toEqual([runB.id, runA.id]);

      repo.saveCheckpoint({
        runId: runA.id,
        step: 0,
        loss: 3.1,
        learningRate: 0.2,
        context: 'the',
        topPredictions: [{ token: ' ', index: 0, probability: 0.5 }],
        weights: { W1: new Float32Array([1, 2, 3]) },
      });
      repo.savePrediction({
        runId: runA.id,
        step: 0,
        prompt: 'the',
        generatedText: 'the plotter',
      });

      expect(repo.deleteRun(runA.id)).toBe(true);
      expect(repo.deleteRun(runA.id)).toBe(false);
      expect(repo.getRun(runA.id)).toBeNull();
      expect(repo.listCheckpoints(runA.id)).toEqual([]);
      expect(repo.listPredictions(runA.id)).toEqual([]);
    });

    it('enforces foreign keys and sorts checkpoints/predictions by step', () => {
      const repo = makeRepo();
      expect(() =>
        repo.saveCheckpoint({
          runId: 'does-not-exist',
          step: 0,
          loss: 1,
          learningRate: 0.1,
          context: 'abc',
          topPredictions: [],
          weights: { W1: new Float32Array([0]) },
        }),
      ).toThrow(StorageNotFoundError);

      expect(() =>
        repo.savePrediction({
          runId: 'does-not-exist',
          step: 0,
          prompt: 'abc',
          generatedText: 'def',
        }),
      ).toThrow(StorageNotFoundError);

      const run = repo.createRun({
        name: 'Ordered Run',
        corpusName: 'default',
        vocabSize: 10,
        config: { seed: 42 },
      });

      repo.saveCheckpoint({
        runId: run.id,
        step: 10,
        loss: 2.1,
        learningRate: 0.2,
        context: 'ab',
        topPredictions: [],
        weights: { W1: new Float32Array([10]) },
      });
      repo.saveCheckpoint({
        runId: run.id,
        step: 0,
        loss: 3.4,
        learningRate: 0.2,
        context: 'cd',
        topPredictions: [],
        weights: { W1: new Float32Array([0]) },
      });

      const cps = repo.listCheckpoints(run.id);
      expect(cps.map((c) => c.step)).toEqual([0, 10]);
      expect(repo.getCheckpointByStep(run.id, 10)?.loss).toBe(2.1);
      expect(repo.getCheckpointByStep(run.id, 999)).toBeNull();

      const p10 = repo.savePrediction({
        runId: run.id,
        step: 10,
        prompt: 'x',
        generatedText: 'xyz',
      });
      const p0 = repo.savePrediction({
        runId: run.id,
        step: 0,
        prompt: 'a',
        generatedText: 'abc',
      });
      expect(repo.listPredictions(run.id).map((p) => p.step)).toEqual([0, 10]);
      expect(repo.deletePrediction(p0.id)).toBe(true);
      expect(repo.deletePrediction(p0.id)).toBe(false);
      expect(repo.listPredictions(run.id)).toEqual([p10]);
    });

    it('preserves exact Float32Array bit fidelity (including -0, subnormals, empty, and Trainer weights) across storage and JSON export/import', () => {
      const repo = makeRepo();
      const trainer = new Trainer({ seed: 1337 });
      const run = repo.createRun({
        id: 'fidelity-run',
        name: 'Fidelity Run',
        corpusName: 'default',
        vocabSize: trainer.vocab.size,
        config: { ...trainer.config, corpus: '[default]' },
      });

      const edgeWeights = new Float32Array([-0, 0, 1e-42, -1e-42, 3.1415927, -12345.678, 1e30]);
      const emptyWeights = new Float32Array(0);
      const step0Weights: WeightMap = {
        ...captureTrainerWeights(trainer),
        edge: edgeWeights,
        empty: emptyWeights,
      };
      const snap0 = trainer.snapshot();
      repo.saveCheckpoint({
        id: 'cp-0',
        runId: run.id,
        step: 0,
        loss: snap0.loss,
        learningRate: snap0.learningRate,
        context: snap0.prediction.context,
        topPredictions: snap0.prediction.topK,
        weights: step0Weights,
      });

      for (let i = 0; i < 10; i++) trainer.trainStep();
      const snap10 = trainer.snapshot();
      const step10Weights = captureTrainerWeights(trainer);
      repo.saveCheckpoint({
        id: 'cp-10',
        runId: run.id,
        step: 10,
        loss: snap10.loss,
        learningRate: snap10.learningRate,
        context: snap10.prediction.context,
        topPredictions: snap10.prediction.topK,
        weights: step10Weights,
      });

      repo.savePrediction({
        id: 'pred-10',
        runId: run.id,
        step: 10,
        prompt: snap10.prediction.context,
        generatedText: 'sample text',
      });

      const exported = repo.exportRunToJson(run.id);
      const jsonText = JSON.stringify(exported);

      // Duplicate ID without overwrite must throw StorageConflictError.
      expect(() => repo.importRunFromJson(jsonText)).toThrow(StorageConflictError);

      // Re-import under a new run ID.
      const remapped = repo.importRunFromJson(jsonText, {
        newRunId: 'fidelity-run-copy',
        newName: 'Fidelity Copy',
      });
      expect(remapped.id).toBe('fidelity-run-copy');
      expect(remapped.name).toBe('Fidelity Copy');

      const importedCps = repo.listCheckpoints(remapped.id);
      expect(importedCps).toHaveLength(2);
      for (const name of Object.keys(step0Weights)) {
        expect(areFloat32ArraysBitEqual(importedCps[0].weights[name], step0Weights[name])).toBe(true);
      }
      for (const name of Object.keys(step10Weights)) {
        expect(areFloat32ArraysBitEqual(importedCps[1].weights[name], step10Weights[name])).toBe(true);
      }
      expect(repo.listPredictions(remapped.id)).toHaveLength(1);

      // Overwrite existing run ID.
      const overwritten = repo.importRunFromJson(jsonText, {
        overwrite: true,
        newName: 'Fidelity Overwritten',
      });
      expect(overwritten.id).toBe(run.id);
      expect(overwritten.name).toBe('Fidelity Overwritten');
      expect(repo.listCheckpoints(run.id)).toHaveLength(2);
    });

    it('maps duplicate primary keys to StorageConflictError and rolls back conflicting imports atomically', () => {
      const repo = makeRepo();
      repo.createRun({
        id: 'dup-run',
        name: 'First',
        corpusName: 'default',
        vocabSize: 8,
        config: {},
      });
      expect(() =>
        repo.createRun({
          id: 'dup-run',
          name: 'Second',
          corpusName: 'default',
          vocabSize: 8,
          config: {},
        }),
      ).toThrow(StorageConflictError);

      repo.saveCheckpoint({
        id: 'dup-cp',
        runId: 'dup-run',
        step: 0,
        loss: 1.5,
        learningRate: 0.1,
        context: 'ab',
        topPredictions: [],
        weights: { W1: new Float32Array([1, 2]) },
      });
      expect(() =>
        repo.saveCheckpoint({
          id: 'dup-cp',
          runId: 'dup-run',
          step: 1,
          loss: 1.4,
          learningRate: 0.1,
          context: 'bc',
          topPredictions: [],
          weights: { W1: new Float32Array([3, 4]) },
        }),
      ).toThrow(StorageConflictError);

      repo.savePrediction({
        id: 'dup-pred',
        runId: 'dup-run',
        step: 0,
        prompt: 'a',
        generatedText: 'abc',
      });
      expect(() =>
        repo.savePrediction({
          id: 'dup-pred',
          runId: 'dup-run',
          step: 1,
          prompt: 'b',
          generatedText: 'bcd',
        }),
      ).toThrow(StorageConflictError);

      // Importing a payload under a fresh run ID whose checkpoint ID collides with an
      // existing checkpoint ('dup-cp') must throw StorageConflictError and roll back
      // the newly inserted run row atomically.
      const exported = repo.exportRunToJson('dup-run');
      const collidingPayload = {
        ...exported,
        run: {
          ...exported.run,
          id: 'atomic-rollback-run',
          name: 'Should Roll Back',
        },
        checkpoints: exported.checkpoints.map((cp) => ({
          ...cp,
          runId: 'atomic-rollback-run',
        })),
        savedPredictions: exported.savedPredictions.map((pred) => ({
          ...pred,
          runId: 'atomic-rollback-run',
        })),
      };
      expect(() => repo.importRunFromJson(collidingPayload)).toThrow(StorageConflictError);
      expect(repo.getRun('atomic-rollback-run')).toBeNull();
    });
  });
}

runRepositoryContractTests('InMemoryStorageRepository', () => new InMemoryStorageRepository());
runRepositoryContractTests('SqliteStorageRepository', () => new SqliteStorageRepository(':memory:'));

describe('SqliteStorageRepository disk pragmas & binary codec', () => {
  const tempDirs: string[] = [];

  afterEach(() => {
    while (tempDirs.length > 0) {
      const dir = tempDirs.pop();
      if (dir) fs.rmSync(dir, { recursive: true, force: true });
    }
  });

  it('enables WAL mode and foreign_keys on disk', () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'vml-sqlite-'));
    tempDirs.push(dir);
    const dbPath = path.join(dir, 'nested', 'telemetry.db');
    const repo = new SqliteStorageRepository(dbPath);
    try {
      const pragmas = repo.getPragmas();
      expect(pragmas.journalMode.toLowerCase()).toBe('wal');
      expect(pragmas.foreignKeys).toBe(1);
    } finally {
      repo.close();
    }
  });

  it('validates corrupt binary blobs and base64 weight tensors', () => {
    const encoded = encodeWeightsToBinary({ a: new Float32Array([1.5, -2.5]) });
    const decoded = decodeWeightsFromBinary(encoded);
    expect(areFloat32ArraysBitEqual(decoded.a, new Float32Array([1.5, -2.5]))).toBe(true);

    expect(() => decodeWeightsFromBinary(new Uint8Array([1, 2, 3]))).toThrow(StorageValidationError);
    const badMagic = encoded.slice();
    badMagic[0] = 0;
    expect(() => decodeWeightsFromBinary(badMagic)).toThrow(StorageValidationError);

    const serialized = serializeWeights({ w: new Float32Array([0.25, -0.75]) });
    expect(serialized.w.encoding).toBe('base64');
  });
});
