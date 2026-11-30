import { Rng } from '../model/rng';
import { serializeWeights } from '../storage/serialization';
import type { ExportedRunPayload } from '../storage/types';
import { createNetworkFixture } from './networks';

/**
 * Generates a deterministic, valid `ExportedRunPayload` (schemaVersion: 1)
 * with Step 0 and Step 10 checkpoints and a saved prediction.
 */
export function createExportedRunFixture(seed = 1337): ExportedRunPayload {
  const seq = createNetworkFixture('tiny', seed);
  const step0 = seq.getStep(0);
  const step10 = seq.getStep(10);
  const rng = new Rng(seed);

  const vocabSize = step0.topology.vocab.length;
  const runId = `fixture-run-${seed}`;
  const createdAt = '2026-01-01T00:00:00.000Z';

  const makeBias = (len: number) => {
    const arr = new Float32Array(len);
    for (let i = 0; i < len; i++) arr[i] = rng.gaussian() * 0.05;
    return arr;
  };

  return {
    schemaVersion: 1,
    exportedAt: '2026-01-01T00:01:00.000Z',
    run: {
      id: runId,
      name: `Synthetic Fixture Run (${seed})`,
      createdAt,
      corpusName: 'synthetic-tiny',
      vocabSize,
      config: {
        contextSize: 2,
        embedDim: 3,
        hiddenSize: 8,
        batchSize: 16,
        learningRate: 0.2,
        seed,
      },
    },
    checkpoints: [
      {
        id: `${runId}-cp-0`,
        runId,
        step: step0.snapshot.step,
        loss: step0.snapshot.loss,
        learningRate: step0.snapshot.learningRate,
        context: step0.snapshot.prediction.context,
        topPredictions: step0.snapshot.prediction.topK,
        weights: serializeWeights({
          W1: step0.snapshot.weights[0].values,
          b1: makeBias(8),
          W2: step0.snapshot.weights[1].values,
          b2: makeBias(vocabSize),
        }),
        createdAt: '2026-01-01T00:00:10.000Z',
      },
      {
        id: `${runId}-cp-10`,
        runId,
        step: step10.snapshot.step,
        loss: step10.snapshot.loss,
        learningRate: step10.snapshot.learningRate,
        context: step10.snapshot.prediction.context,
        topPredictions: step10.snapshot.prediction.topK,
        weights: serializeWeights({
          W1: step10.snapshot.weights[0].values,
          b1: makeBias(8),
          W2: step10.snapshot.weights[1].values,
          b2: makeBias(vocabSize),
        }),
        createdAt: '2026-01-01T00:00:30.000Z',
      },
    ],
    savedPredictions: [
      {
        id: `${runId}-pred-10`,
        runId,
        step: 10,
        prompt: step10.snapshot.prediction.context,
        generatedText: step10.snapshot.sample,
        createdAt: '2026-01-01T00:00:35.000Z',
      },
    ],
  };
}
