import { describe, expect, it } from 'vitest';
import {
  API_LIMITS,
  InMemoryBurstRateLimiter,
  validateCreateCheckpointPayload,
  validateCreatePredictionPayload,
  validateCreateRunPayload,
  validateImportRunPayload,
} from './apiGuards';
import { serializeWeights, StorageRateLimitError, StorageValidationError } from '../storage/serialization';

describe('API strict schema and rate-limit guards', () => {
  it('accepts valid run payloads and rejects unknown keys or NoSQL operators', () => {
    const valid = validateCreateRunPayload({
      id: 'run_01',
      name: 'Char MLP Run',
      corpusName: 'default',
      vocabSize: 27,
      config: { algorithmId: 'char-mlp', hiddenSize: 24, learningRate: 0.1 },
    });
    expect(valid.id).toBe('run_01');
    expect(valid.config.algorithmId).toBe('char-mlp');

    expect(() =>
      validateCreateRunPayload({
        name: 'Run',
        corpusName: 'default',
        vocabSize: 27,
        config: { algorithmId: 'char-mlp' },
        ownerId: 'spoofed-owner',
      }),
    ).toThrow(StorageValidationError);

    expect(() =>
      validateCreateRunPayload({
        name: 'Run',
        corpusName: 'default',
        vocabSize: 27,
        config: { $where: '1 == 1' },
      }),
    ).toThrow(StorageValidationError);

    expect(() =>
      validateCreateRunPayload({
        name: 'Run',
        corpusName: 'default',
        vocabSize: 27,
        config: { nested: { 'a.b': 1 } },
      }),
    ).toThrow(StorageValidationError);

    expect(() =>
      validateCreateRunPayload({
        name: 'Run',
        corpusName: 'default',
        vocabSize: 27,
        config: { algorithmId: 'unknown-algo' },
      }),
    ).toThrow(StorageValidationError);

    // Valid pipeline slot keys accepted
    const multiLayer = validateCreateRunPayload({
      name: '3-Layer Run',
      corpusName: 'cad-manual',
      vocabSize: 27,
      config: { algorithmId: 'char-mlp', hiddenLayers: 3, probe: 'pca-svd' },
    });
    expect(multiLayer.config.hiddenLayers).toBe(3);
    expect(multiLayer.config.probe).toBe('pca-svd');

    // Out-of-range hiddenLayers or unsupported probe rejected
    expect(() =>
      validateCreateRunPayload({
        name: 'Bad Layers',
        corpusName: 'cad-manual',
        vocabSize: 27,
        config: { algorithmId: 'char-mlp', hiddenLayers: 99 },
      }),
    ).toThrow(StorageValidationError);

    expect(() =>
      validateCreateRunPayload({
        name: 'Bad Probe',
        corpusName: 'cad-manual',
        vocabSize: 27,
        config: { algorithmId: 'char-mlp', probe: 'invalid-probe' },
      }),
    ).toThrow(StorageValidationError);
  });

  it('enforces checkpoint weight byte limits and rejects mismatched runId', () => {
    const ok = validateCreateCheckpointPayload('run-1', {
      step: 50,
      loss: 2.1,
      learningRate: 0.1,
      context: 'the',
      topPredictions: [{ token: ' ', index: 0, probability: 0.5 }],
      weights: serializeWeights({ W1: new Float32Array([1, 2, 3, 4]) }),
    });
    expect(ok.step).toBe(50);

    // Oversized tensor > 256 KB
    const huge = new Float32Array(API_LIMITS.MAX_WEIGHT_BYTES_PER_CHECKPOINT / 4 + 10);
    expect(() =>
      validateCreateCheckpointPayload('run-1', {
        step: 50,
        loss: 2.1,
        learningRate: 0.1,
        context: 'the',
        topPredictions: [],
        weights: serializeWeights({ W1: huge }),
      }),
    ).toThrow(StorageValidationError);

    // Mismatched runId
    expect(() =>
      validateCreateCheckpointPayload('run-1', {
        runId: 'run-2',
        step: 1,
        loss: 1,
        learningRate: 0.1,
        context: '',
        topPredictions: [],
        weights: serializeWeights({ W1: new Float32Array([1]) }),
      }),
    ).toThrow(StorageValidationError);
  });

  it('enforces prediction length bounds and import limits', () => {
    expect(() =>
      validateCreatePredictionPayload('run-1', {
        step: 1,
        prompt: 'ok',
        generatedText: 'x'.repeat(API_LIMITS.MAX_GENERATED_TEXT_LENGTH + 1),
      }),
    ).toThrow(StorageValidationError);

    const imported = validateImportRunPayload({
      payload: {
        schemaVersion: 1,
        exportedAt: new Date().toISOString(),
        run: {
          id: 'imp-1',
          name: 'Imported',
          createdAt: new Date().toISOString(),
          corpusName: 'default',
          vocabSize: 27,
          config: { algorithmId: 'char-mlp' },
        },
        checkpoints: [],
        savedPredictions: [],
      },
      options: { newRunId: 'imp-2', overwrite: true },
    });
    expect(imported.options.newRunId).toBe('imp-2');
    expect(imported.options.overwrite).toBe(true);
  });

  it('enforces per-tier burst rate limits and resets after window', () => {
    const limiter = new InMemoryBurstRateLimiter();
    const t0 = 1_000_000;
    for (let i = 0; i < 5; i++) {
      limiter.check('user-1', 'transfer', t0 + i * 100);
    }
    expect(() => limiter.check('user-1', 'transfer', t0 + 1000)).toThrow(StorageRateLimitError);
    // Different user unaffected
    expect(() => limiter.check('user-2', 'transfer', t0 + 1000)).not.toThrow();
    // Window reset after 60s
    expect(() => limiter.check('user-1', 'transfer', t0 + 61_000)).not.toThrow();
  });
});
