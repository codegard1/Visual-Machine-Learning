import assert from 'node:assert/strict';
import { Trainer } from '../src/model/trainer';
import { areFloat32ArraysBitEqual } from '../src/storage/serialization';
import { DEFAULT_DB_PATH, SqliteStorageRepository } from '../src/storage/sqliteRepository';
import type { WeightMap } from '../src/storage/types';

const RUN_ID = 'smoke-verify-run';
const REIMPORTED_RUN_ID = 'smoke-verify-run-reimported';
const TENSOR_NAMES = ['C', 'W1', 'b1', 'W2', 'b2'] as const;

function captureModelWeights(trainer: Trainer): WeightMap {
  return {
    C: trainer.model.C.slice(),
    W1: trainer.model.W1.slice(),
    b1: trainer.model.b1.slice(),
    W2: trainer.model.W2.slice(),
    b2: trainer.model.b2.slice(),
  };
}

function assertWeightMapsBitEqual(expected: WeightMap, actual: WeightMap, label: string): void {
  const expectedKeys = Object.keys(expected).sort();
  const actualKeys = Object.keys(actual).sort();
  assert.deepEqual(actualKeys, expectedKeys, `${label}: tensor keys mismatch`);
  for (const key of expectedKeys) {
    assert.ok(
      areFloat32ArraysBitEqual(expected[key], actual[key]),
      `${label}: Float32Array "${key}" did not match bit-for-bit after round-trip`,
    );
  }
}

const repo = new SqliteStorageRepository(DEFAULT_DB_PATH);
try {
  const pragmas = repo.getPragmas();
  assert.equal(pragmas.journalMode.toLowerCase(), 'wal', `Expected WAL mode, got ${pragmas.journalMode}`);
  assert.equal(pragmas.foreignKeys, 1, `Expected foreign_keys = 1, got ${pragmas.foreignKeys}`);

  // Keep `npm run db:verify` idempotent across repeated invocations.
  repo.deleteRun(RUN_ID);
  repo.deleteRun(REIMPORTED_RUN_ID);

  const trainer = new Trainer({ seed: 1337 });
  const run = repo.createRun({
    id: RUN_ID,
    name: 'Smoke Verify Run',
    corpusName: 'default-corpus',
    vocabSize: trainer.vocab.size,
    config: {
      contextSize: trainer.config.contextSize,
      embedDim: trainer.config.embedDim,
      hiddenSize: trainer.config.hiddenSize,
      batchSize: trainer.config.batchSize,
      learningRate: trainer.config.learningRate,
      seed: trainer.config.seed,
    },
  });

  const snap0 = trainer.snapshot();
  const weights0 = captureModelWeights(trainer);
  const cp0 = repo.saveCheckpoint({
    id: `${RUN_ID}-step-0`,
    runId: run.id,
    step: snap0.step,
    loss: snap0.loss,
    learningRate: snap0.learningRate,
    context: snap0.prediction.context,
    topPredictions: snap0.prediction.topK,
    weights: weights0,
  });
  assert.equal(cp0.step, 0, 'Expected Step 0 checkpoint');

  for (let i = 0; i < 10; i++) {
    trainer.trainStep();
  }
  const snap10 = trainer.snapshot();
  const weights10 = captureModelWeights(trainer);
  const cp10 = repo.saveCheckpoint({
    id: `${RUN_ID}-step-10`,
    runId: run.id,
    step: snap10.step,
    loss: snap10.loss,
    learningRate: snap10.learningRate,
    context: snap10.prediction.context,
    topPredictions: snap10.prediction.topK,
    weights: weights10,
  });
  assert.equal(cp10.step, 10, 'Expected Step 10 checkpoint');

  const prediction = repo.savePrediction({
    id: `${RUN_ID}-pred-10`,
    runId: run.id,
    step: 10,
    prompt: snap10.prediction.context,
    generatedText: trainer.generate(32),
  });

  const exportedPayload = repo.exportRunToJson(run.id);
  const serializedJson = JSON.stringify(exportedPayload);
  const reimportedRun = repo.importRunFromJson(serializedJson, {
    newRunId: REIMPORTED_RUN_ID,
    newName: 'Smoke Verify Run (Re-imported)',
  });

  assert.equal(reimportedRun.id, REIMPORTED_RUN_ID);
  assert.equal(reimportedRun.vocabSize, run.vocabSize);
  assert.deepEqual(reimportedRun.config, run.config);

  const originalCheckpoints = repo.listCheckpoints(run.id);
  const reimportedCheckpoints = repo.listCheckpoints(reimportedRun.id);
  assert.equal(originalCheckpoints.length, 2);
  assert.equal(reimportedCheckpoints.length, 2);

  assert.equal(originalCheckpoints[0].step, 0);
  assert.equal(reimportedCheckpoints[0].step, 0);
  assert.equal(reimportedCheckpoints[0].loss, originalCheckpoints[0].loss);
  assert.equal(reimportedCheckpoints[0].learningRate, originalCheckpoints[0].learningRate);
  assert.equal(reimportedCheckpoints[0].context, originalCheckpoints[0].context);
  assert.deepEqual(reimportedCheckpoints[0].topPredictions, originalCheckpoints[0].topPredictions);
  assertWeightMapsBitEqual(weights0, originalCheckpoints[0].weights, 'SQLite Step 0');
  assertWeightMapsBitEqual(weights0, reimportedCheckpoints[0].weights, 'Re-imported Step 0');

  assert.equal(originalCheckpoints[1].step, 10);
  assert.equal(reimportedCheckpoints[1].step, 10);
  assert.equal(reimportedCheckpoints[1].loss, originalCheckpoints[1].loss);
  assert.equal(reimportedCheckpoints[1].learningRate, originalCheckpoints[1].learningRate);
  assert.equal(reimportedCheckpoints[1].context, originalCheckpoints[1].context);
  assert.deepEqual(reimportedCheckpoints[1].topPredictions, originalCheckpoints[1].topPredictions);
  assertWeightMapsBitEqual(weights10, originalCheckpoints[1].weights, 'SQLite Step 10');
  assertWeightMapsBitEqual(weights10, reimportedCheckpoints[1].weights, 'Re-imported Step 10');

  const reimportedPredictions = repo.listPredictions(reimportedRun.id);
  assert.equal(reimportedPredictions.length, 1);
  assert.equal(reimportedPredictions[0].step, prediction.step);
  assert.equal(reimportedPredictions[0].prompt, prediction.prompt);
  assert.equal(reimportedPredictions[0].generatedText, prediction.generatedText);

  const totalElements = TENSOR_NAMES.reduce((sum, name) => sum + weights0[name].length, 0);
  console.log(
    JSON.stringify(
      {
        ok: true,
        dbPath: DEFAULT_DB_PATH,
        journalMode: pragmas.journalMode,
        foreignKeys: pragmas.foreignKeys,
        originalRunId: run.id,
        reimportedRunId: reimportedRun.id,
        verifiedSteps: [0, 10],
        tensorsVerifiedPerCheckpoint: TENSOR_NAMES,
        elementsPerCheckpoint: totalElements,
        jsonPayloadBytes: Buffer.byteLength(serializedJson, 'utf8'),
      },
      null,
      2,
    ),
  );
} finally {
  repo.close();
}
