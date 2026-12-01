import { describe, expect, it } from 'vitest';
import { CharModel } from './charModel';
import { Vocabulary } from './corpus';
import { Rng } from './rng';
import { Trainer } from './trainer';
import { TrainingLoop } from './loop';
import { SimulationLoop } from './simulationLoop';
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
    const model = new CharModel(shape, new Rng(7));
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
        expect(g[i]).toBeCloseTo((up - down) / (2 * eps), 2);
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

  it('accepts custom corpora without spaces and rejects too-short ones', () => {
    const trainer = new Trainer({ corpus: 'abcabcabd' });
    trainer.trainStep();
    expect(Number.isFinite(trainer.snapshot().prediction.targetProbability)).toBe(true);
    expect(() => new Trainer({ corpus: 'abc' })).toThrow();
  });

  it('produces well-formed telemetry', () => {
    const trainer = new Trainer({ seed: 2, topK: 5 });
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
    expect(loop.currentEngine.getHyperparameters()).toEqual({ learningRate: 0.4 });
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
    loop.play();
    expect(running).toBe(true);
    loop.pause();
    expect(running).toBe(false);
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
