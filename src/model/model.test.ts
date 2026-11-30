import { describe, expect, it } from 'vitest';
import { CharModel } from './charModel';
import { Vocabulary } from './corpus';
import { Rng } from './rng';
import { Trainer } from './trainer';
import { TrainingLoop } from './loop';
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
