import { describe, expect, it } from 'vitest';
import { CharModel } from './charModel';
import { CORPUS_CATALOG, DEFAULT_CORPUS_ID, Vocabulary } from './corpus';
import { Rng } from './rng';
import { Trainer } from './trainer';
import { TrainingLoop } from './loop';
import { SimulationLoop } from './simulationLoop';
import {
  EmbeddingManifoldProjector,
  classifyToken,
  computeNearestNeighbors6D,
} from './embeddingProjection';
import {
  SPEED_STOPS,
  findSpeedStopIndex,
  formatSpeedLabel,
  speedStopAt,
} from './speedScale';
import type { AlgorithmWeights } from './engine';
import { TelemetryStore } from '../telemetry/store';

describe('Vocabulary', () => {
  it('round-trips text', () => {
    const v = new Vocabulary('hello world');
    expect(v.decode(v.encode('low old'))).toBe('low old');
    expect(() => v.encode('z')).toThrow();
  });
});

describe('CharModel', () => {
  it('analytic gradients match numerical gradients', () => {
    const shape = { vocabSize: 5, contextSize: 2, embedDim: 3, hiddenSize: 4 };
    for (const activation of ['tanh', 'relu', 'gelu', 'linear'] as const) {
      const model = new CharModel(shape, new Rng(7), activation);
      const contexts = new Int32Array([0, 1, 2, 3, 4, 0]);
      const targets = new Int32Array([2, 4, 1]);
      const B = 3;
      const grads = model.gradients(model.forward(contexts, B), contexts, targets);
      const lossAt = () => model.loss(model.forward(contexts, B), targets);
      const eps = 1e-2;
      const params: [Float32Array, Float32Array][] = [
        [model.C, grads.dC],
        [model.W1, grads.dW1],
        [model.b1, grads.db1],
        [model.W2, grads.dW2],
        [model.b2, grads.db2],
      ];
      for (const [p, g] of params) {
        for (let i = 0; i < p.length; i += Math.max(1, Math.floor(p.length / 6))) {
          const orig = p[i];
          p[i] = orig + eps;
          const up = lossAt();
          p[i] = orig - eps;
          const down = lossAt();
          p[i] = orig;
          expect(g[i], `${activation} grad mismatch`).toBeCloseTo((up - down) / (2 * eps), 2);
        }
      }
    }
  });
});

describe('Trainer', () => {
  it('starts near ln(V) and reduces loss with training', () => {
    const trainer = new Trainer({ seed: 1 });
    const first = trainer.trainStep();
    expect(Math.abs(first - Math.log(trainer.vocab.size))).toBeLessThan(0.5);
    let recent = 0;
    for (let i = 0; i < 400; i++) {
      const l = trainer.trainStep();
      if (i >= 350) recent += l / 50;
    }
    expect(recent).toBeLessThan(first - 0.5);
  });

  it('supports optimizer, activation, and bandit LR modifiers while preserving 5-key checkpoints', () => {
    for (const optimizer of ['momentum', 'rmsprop', 'adam'] as const) {
      const t = new Trainer({ seed: 3, optimizer, activation: 'gelu', lrPolicy: 'bandit' });
      const initial = t.loss;
      for (let i = 0; i < 40; i++) t.trainStep();
      const snap = t.snapshot();
      expect(Number.isFinite(snap.loss)).toBe(true);
      expect(snap.smoothedLoss).toBeLessThan(initial);
      expect(Object.keys(t.getWeights()).sort()).toEqual(['C', 'W1', 'W2', 'b1', 'b2']);
    }

    const linear = new Trainer({ seed: 5, activation: 'linear' });
    for (let i = 0; i < 15; i++) linear.trainStep();
    const beforeActSnap = linear.snapshot();
    expect(linear.topology().layers[1].label).toMatch(/^LINEAR /);
    linear.setHyperparameter('activation', 'relu');
    const afterActSnap = linear.snapshot();
    expect(linear.topology().layers[1].label).toMatch(/^RELU /);
    expect(afterActSnap.loss).not.toBeCloseTo(beforeActSnap.loss, 5);
    expect(afterActSnap.smoothedLoss).toBeCloseTo(afterActSnap.loss, 6);
    linear.setHyperparameter('optimizer', 'adam');
    linear.setHyperparameter('lrPolicy', 'bandit');
    expect(linear.getHyperparameters()).toMatchObject({
      activation: 'relu',
      optimizer: 'adam',
      lrPolicy: 'bandit',
    });
  });

  it('accepts custom corpora without spaces and rejects too-short ones', () => {
    const trainer = new Trainer({ corpus: 'abcabcabd' });
    trainer.trainStep();
    expect(Number.isFinite(trainer.snapshot().prediction.targetProbability)).toBe(true);
    expect(() => new Trainer({ corpus: 'abc' })).toThrow();
  });

  it('provides 6000-8000 char built-in corpora, switches corpus cleanly, and streams probe cursor sequentially', () => {
    expect(CORPUS_CATALOG.length).toBeGreaterThanOrEqual(4);
    for (const entry of CORPUS_CATALOG) {
      expect(entry.text.length, entry.id).toBeGreaterThanOrEqual(6000);
      expect(entry.text.length, entry.id).toBeLessThanOrEqual(8000);
      const vocab = new Vocabulary(entry.text);
      for (let code = 97; code <= 122; code++) {
        expect(vocab.tokens, `${entry.id} missing ${String.fromCharCode(code)}`).toContain(
          String.fromCharCode(code),
        );
      }
      expect(vocab.decode(vocab.encode(entry.text))).toBe(entry.text);
    }

    const trainer = new Trainer({ seed: 11 });
    expect(trainer.corpusId).toBe(DEFAULT_CORPUS_ID);
    const pos0 = trainer.snapshot().embedding?.corpusPosition;
    trainer.trainStep();
    const pos1 = trainer.snapshot().embedding?.corpusPosition;
    trainer.trainStep();
    const pos2 = trainer.snapshot().embedding?.corpusPosition;
    expect(pos0).toBe(3);
    expect(pos1).toBe(4);
    expect(pos2).toBe(5);

    trainer.setHyperparameter('corpus', 'names');
    expect(trainer.corpusId).toBe('names');
    expect(trainer.step).toBe(0);
    expect(trainer.vocab.size).toBe(27);
    expect(trainer.topology().layers[2].label).toBe('SOFTMAX 27');
    expect(trainer.getHyperparameters().corpus).toBe('names');
    trainer.trainStep();
    const snapNames = trainer.snapshot();
    expect(snapNames.embedding?.corpusLabel).toBe('Names Lexicon');
    expect(snapNames.embedding?.corpusPosition).toBe(4);
  });

  it('produces well-formed telemetry', () => {
    const trainer = new Trainer({ seed: 2, topK: 5 });
    const step0 = trainer.snapshot();
    expect(step0.embedding?.tableBefore).toBeUndefined();
    expect(step0.embedding?.tableDelta).toBeUndefined();

    trainer.trainStep();
    const snap = trainer.snapshot();
    const topo = trainer.topology();
    expect(snap.step).toBe(1);
    expect(snap.layers.map((l) => l.activations.length)).toEqual(topo.layers.map((l) => l.size));
    for (const c of topo.connections) {
      const w = snap.weights.find((x) => x.id === c.id);
      expect(w?.values.length).toBe(c.rows * c.cols);
    }
    expect(snap.prediction.topK).toHaveLength(5);
    expect(snap.prediction.context).toHaveLength(trainer.config.contextSize);
    const output = snap.layers[2].activations;
    expect(output.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 4);
    expect(snap.prediction.topK[0].probability).toBeGreaterThanOrEqual(snap.prediction.topK[1].probability);

    // Embedding metadata & telemetry (including pre-update C & delta)
    expect(topo.layers[0].rows).toBe(trainer.config.contextSize);
    expect(topo.layers[0].cols).toBe(trainer.config.embedDim);
    expect(topo.embedding).toEqual({
      layerId: 'embed',
      contextSize: trainer.config.contextSize,
      embedDim: trainer.config.embedDim,
      vocabSize: trainer.vocab.size,
    });
    expect(snap.embedding).toBeDefined();
    expect(snap.embedding?.contextIndices).toHaveLength(trainer.config.contextSize);
    const expectedTableLen = trainer.vocab.size * trainer.config.embedDim;
    expect(snap.embedding?.table.length).toBe(expectedTableLen);
    expect(snap.embedding?.tableBefore?.length).toBe(expectedTableLen);
    expect(snap.embedding?.tableDelta?.length).toBe(expectedTableLen);
    expect(snap.embedding?.maxDeltaAbs).toBeGreaterThan(0);
    for (let i = 0; i < expectedTableLen; i++) {
      expect(snap.embedding!.tableBefore![i] + snap.embedding!.tableDelta![i]).toBeCloseTo(
        snap.embedding!.table[i],
        5,
      );
    }
    const { snippet, snippetContextStart, snippetContextLength } = snap.embedding!;
    expect(
      snippet.slice(snippetContextStart, snippetContextStart + snippetContextLength),
    ).toBe(snap.prediction.context);

    // Exact forward-pass layerMath telemetry identities
    expect(snap.layerMath).toBeDefined();
    const math = snap.layerMath!;
    const H = trainer.config.hiddenSize;
    const V = trainer.vocab.size;
    expect(math.hiddenPreAct).toHaveLength(H);
    expect(math.hiddenBias).toHaveLength(H);
    expect(math.logits).toHaveLength(V);
    expect(math.outputBias).toHaveLength(V);
    expect(topo.vocab[math.targetIndex]).toBe(snap.prediction.target);

    const x = snap.layers[0].activations;
    const h = snap.layers[1].activations;
    const probs = snap.layers[2].activations;
    const W1 = snap.weights.find((w) => w.id === 'W1')!.values;
    const W2 = snap.weights.find((w) => w.id === 'W2')!.values;
    for (let j = 0; j < H; j++) {
      let z1 = math.hiddenBias[j];
      for (let i = 0; i < x.length; i++) z1 += x[i] * W1[i * H + j];
      expect(math.hiddenPreAct[j]).toBeCloseTo(z1, 5);
      expect(h[j]).toBeCloseTo(Math.tanh(math.hiddenPreAct[j]), 5);
    }
    for (let k = 0; k < V; k++) {
      let z2 = math.outputBias[k];
      for (let j = 0; j < H; j++) z2 += h[j] * W2[j * V + k];
      expect(math.logits[k]).toBeCloseTo(z2, 5);
      const expectedProb = Math.exp(math.logits[k] - math.logitMax) / math.expSum;
      expect(probs[k]).toBeCloseTo(expectedProb, 5);
    }

    // Checkpoint restore clears transient step delta
    trainer.restoreCheckpoint({
      step: 1,
      loss: snap.loss,
      learningRate: snap.learningRate,
      context: snap.prediction.context,
      weights: trainer.getWeights(),
    });
    const restoredSnap = trainer.snapshot();
    expect(restoredSnap.embedding?.tableBefore).toBeUndefined();
    expect(restoredSnap.embedding?.tableDelta).toBeUndefined();
  });

  it('hydrates exact independent weight checkpoints', () => {
    const source = new Trainer({ seed: 8 });
    for (let i = 0; i < 5; i++) source.trainStep();
    const checkpoint = source.getWeights();
    checkpoint.C[0] = -0;
    checkpoint.C[1] = 1e-42;

    const target = new Trainer({ seed: 9 });
    target.trainStep();
    target.loadWeights(checkpoint);
    expect(Object.keys(checkpoint).sort()).toEqual(['C', 'W1', 'W2', 'b1', 'b2']);
    expect(target.step).toBe(1);
    expect(new Uint32Array(target.model.C.buffer)).toEqual(new Uint32Array(checkpoint.C.buffer));

    checkpoint.C[0] = checkpoint.C[0] + 1;
    expect(target.model.C[0]).not.toBe(checkpoint.C[0]);
  });

  it('rejects incomplete or wrongly sized checkpoints atomically', () => {
    const trainer = new Trainer({ seed: 10 });
    const before = trainer.getWeights();
    const incomplete: AlgorithmWeights = { C: new Float32Array(trainer.model.C.length) };

    expect(() => trainer.loadWeights(incomplete)).toThrow(/exactly/);
    expect(trainer.getWeights()).toEqual(before);

    const wrongSize = { ...trainer.getWeights(), W1: new Float32Array(1) };
    expect(() => trainer.loadWeights(wrongSize)).toThrow(/length/);
    expect(trainer.getWeights()).toEqual(before);
  });
});

describe('TrainingLoop', () => {
  it('supports play/pause/step/reset and clamps controls', () => {
    const store = new TelemetryStore(10);
    const events: string[] = [];
    store.subscribe((e) => events.push(e.type));
    const loop = new TrainingLoop(store, { seed: 3 }, 3);
    expect(store.getState().latest?.step).toBe(0);

    expect(loop.tick()).toBe(false);
    loop.stepOnce();
    expect(store.getState().latest?.step).toBe(1);

    loop.play();
    expect(store.getState().status.running).toBe(true);
    loop.tick();
    expect(store.getState().latest?.step).toBe(4);
    loop.pause();
    expect(loop.tick()).toBe(false);

    loop.setLearningRate(1e9);
    expect(store.getState().status.learningRate).toBe(2);
    loop.setStepsPerTick(-5);
    expect(store.getState().status.stepsPerTick).toBe(1);

    loop.reset();
    expect(store.getState().latest?.step).toBe(0);
    expect(store.getState().lossHistory).toHaveLength(1);
    expect(store.getState().status.learningRate).toBe(2);
    expect(events).toContain('reset');
  });

  it('restores checkpoints with exact Float32Array weights, pauses playback, and resumes cleanly', () => {
    const store = new TelemetryStore(20);
    const loop = new TrainingLoop(store, { seed: 6 }, 1);
    loop.play();
    for (let i = 0; i < 6; i++) loop.tick();

    const step6Weights = loop.getWeights();
    const step6Snap = loop.currentTrainer.snapshot();

    for (let i = 0; i < 6; i++) loop.tick();
    expect(store.getState().latest?.step).toBe(12);
    expect(loop.isRunning).toBe(true);

    loop.restoreCheckpoint(
      {
        step: step6Snap.step,
        loss: step6Snap.loss,
        learningRate: 0.35,
        context: step6Snap.prediction.context,
        weights: step6Weights,
      },
      [3.1, 2.8],
    );

    expect(loop.isRunning).toBe(false);
    expect(loop.currentTrainer.step).toBe(6);
    expect(store.getState().latest?.step).toBe(6);
    expect(store.getState().status.learningRate).toBe(0.35);
    expect(store.getState().lossHistory).toEqual([3.1, 2.8, step6Snap.loss]);
    expect(new Uint32Array(loop.currentTrainer.model.W1.buffer)).toEqual(
      new Uint32Array(step6Weights.W1.buffer),
    );

    // Restoring context updates probeTarget consistently with the restored context (from explicit target or corpus lookup).
    const probeTrainer = new Trainer({ corpus: 'abcdefgh', contextSize: 3, seed: 11 });
    probeTrainer.restoreCheckpoint({
      step: 1,
      loss: 1.2,
      learningRate: 0.2,
      context: 'abc',
      weights: probeTrainer.getWeights(),
    });
    expect(probeTrainer.snapshot().prediction.target).toBe('d');

    probeTrainer.restoreCheckpoint({
      step: 1,
      loss: 1.2,
      learningRate: 0.2,
      context: 'abc',
      target: 'h',
      weights: probeTrainer.getWeights(),
    });
    expect(probeTrainer.snapshot().prediction.target).toBe('h');

    // Invalid weight shape leaves existing step/weights untouched.
    expect(() =>
      loop.restoreCheckpoint({
        step: 99,
        loss: 1,
        learningRate: 0.1,
        weights: { W1: new Float32Array(1) },
      }),
    ).toThrow(/exactly/);
    expect(loop.currentTrainer.step).toBe(6);

    loop.stepOnce();
    expect(loop.currentTrainer.step).toBe(7);
  });
});

describe('SimulationLoop', () => {
  it('recreates an engine with carried hyperparameters', () => {
    const seeds: number[] = [];
    const loop = new SimulationLoop(
      ({ seed, hyperparameters }) => {
        seeds.push(seed);
        const trainer = new Trainer({
          seed,
          corpus: 'abcdabcd',
          learningRate:
            typeof hyperparameters.learningRate === 'number'
              ? hyperparameters.learningRate
              : 0.2,
        });
        return trainer;
      },
      { seed: 17, stepsPerTick: 2 },
    );

    loop.play();
    expect(loop.tick()).toBe(true);
    loop.pause();
    const checkpoint = loop.getWeights();
    loop.setHyperparameter('learningRate', 0.4);
    loop.loadWeights(checkpoint);
    loop.reset();

    expect(seeds).toEqual([17, 18]);
    expect(loop.currentEngine.step).toBe(0);
    expect(loop.currentEngine.getHyperparameters()).toMatchObject({ learningRate: 0.4 });
    expect(loop.isRunning).toBe(false);
  });

  it('clamps the scheduling batch size and updates generic status', () => {
    let running = false;
    const loop = new SimulationLoop(
      ({ seed }) => new Trainer({ seed, corpus: 'abcdabcd' }),
      {
        seed: 21,
        hooks: { onStatus: (status) => (running = status.running) },
      },
    );

    loop.setStepsPerTick(1000);
    expect(loop.stepsPerTick).toBe(64);
    expect(loop.stepIntervalSec).toBe(0);
    loop.play();
    expect(running).toBe(true);
    loop.pause();
    expect(running).toBe(false);
  });

  it('supports time-paced slow-mo intervals and transitions cleanly back to frame-paced', () => {
    const store = new TelemetryStore(10);
    const loop = new TrainingLoop(store, { seed: 11 }, 1, 2.0);
    expect(store.getState().status.stepIntervalSec).toBe(2.0);

    // Pausing prevents ticks; playing primes one immediate step, then paces every 2s.
    expect(loop.tick(1.0)).toBe(false);
    loop.play();
    expect(loop.tick(0.016)).toBe(true);
    expect(store.getState().latest?.step).toBe(1);

    expect(loop.tick(0.5)).toBe(false);
    expect(loop.tick(1.0)).toBe(false);
    expect(loop.tick(0.6)).toBe(true);
    expect(store.getState().latest?.step).toBe(2);

    loop.setStepsPerTick(4);
    expect(store.getState().status.stepIntervalSec).toBe(0);
    expect(store.getState().status.stepsPerTick).toBe(4);
    expect(loop.tick(0.016)).toBe(true);
    expect(store.getState().latest?.step).toBe(6);
  });
});

describe('speedScale', () => {
  it('maps exponential speed stops monotonically and formats labels', () => {
    expect(speedStopAt(-5)).toEqual(SPEED_STOPS[0]);
    expect(speedStopAt(999)).toEqual(SPEED_STOPS[SPEED_STOPS.length - 1]);
    expect(findSpeedStopIndex(1, 2)).toBe(SPEED_STOPS.findIndex((s) => s.label === '0.5/s'));
    expect(findSpeedStopIndex(16, 0)).toBe(SPEED_STOPS.findIndex((s) => s.label === '16/f'));
    expect(formatSpeedLabel(1, 4)).toBe('0.25/s');
    expect(formatSpeedLabel(32, 0)).toBe('32/f');
  });
});

describe('TelemetryStore', () => {
  it('caps loss history and supports unsubscribe', () => {
    const store = new TelemetryStore(3);
    const trainer = new Trainer({ seed: 4 });
    let count = 0;
    const off = store.subscribe(() => count++);
    for (let i = 0; i < 5; i++) {
      trainer.trainStep();
      store.publish(trainer.snapshot());
    }
    expect(store.getState().lossHistory).toHaveLength(3);
    expect(count).toBe(5);
    off();
    store.publish(trainer.snapshot());
    expect(count).toBe(5);
  });
});

describe('EmbeddingManifoldProjector', () => {
  it('projects embeddings into bounded 3D PCA space with continuous signs, velocities, clusters, and KNN', () => {
    const trainer = new Trainer({ seed: 13 });
    const projector = new EmbeddingManifoldProjector();
    const vocab = trainer.vocab.tokens;
    const E = trainer.config.embedDim;

    expect(classifyToken('e')).toBe('vowels');
    expect(classifyToken('n')).toBe('consonants');
    expect(classifyToken(' ')).toBe('delim');

    const snap0 = trainer.snapshot();
    const p0 = projector.project(snap0.embedding!.table, vocab, E);
    expect(p0.vocabSize).toBe(vocab.length);
    expect(p0.maxVelocitySpeed).toBe(0);
    expect(p0.varianceRatio[0] + p0.varianceRatio[1] + p0.varianceRatio[2]).toBeLessThanOrEqual(
      1.001,
    );
    for (let i = 0; i < p0.positions.length; i++) {
      expect(Math.abs(p0.positions[i])).toBeLessThanOrEqual(1.001);
    }

    trainer.trainStep();
    const snap1 = trainer.snapshot();
    const p1 = projector.project(
      snap1.embedding!.table,
      vocab,
      E,
      snap1.embedding!.tableBefore,
    );

    expect(p1.maxVelocitySpeed).toBeGreaterThan(0);
    for (let i = 0; i < p1.positions.length; i++) {
      expect(Number.isFinite(p1.positions[i])).toBe(true);
      expect(p1.beforePositions[i] + p1.velocities3D[i]).toBeCloseTo(p1.positions[i], 5);
    }

    // Check cluster ellipsoids have finite centers, positive radii, and orthonormal 3D axes
    expect(p1.clusters.map((c) => c.label)).toEqual(['VOWELS', 'CONSONANTS', 'DELIM']);
    for (const c of p1.clusters) {
      for (const r of c.radii) expect(r).toBeGreaterThan(0);
      const dot01 =
        c.axes[0][0] * c.axes[1][0] +
        c.axes[0][1] * c.axes[1][1] +
        c.axes[0][2] * c.axes[1][2];
      expect(Math.abs(dot01)).toBeLessThan(1e-4);
    }

    // Nearest neighbors exclude self and are sorted ascending by 6D distance
    const nbrs = computeNearestNeighbors6D(snap1.embedding!.table, vocab.length, E, 0, 3);
    expect(nbrs).toHaveLength(3);
    expect(nbrs.every((n) => n.index !== 0)).toBe(true);
    expect(nbrs[0].distance).toBeLessThanOrEqual(nbrs[1].distance);
    expect(nbrs[1].distance).toBeLessThanOrEqual(nbrs[2].distance);
  });
});
