import { describe, expect, it } from 'vitest';
import { LogisticEngine } from './logistic';

describe('LogisticEngine', () => {
  it('learns a deterministic multiclass softmax classifier on blobs', () => {
    const first = new LogisticEngine({ seed: 5, sampleCount: 90, learningRate: 0.3 });
    const second = new LogisticEngine({ seed: 5, sampleCount: 90, learningRate: 0.3 });
    const initial = first.snapshot().logLoss;
    for (let i = 0; i < 180; i++) {
      first.trainStep();
      second.trainStep();
    }
    const snapshot = first.snapshot();

    expect(snapshot).toEqual(second.snapshot());
    expect(snapshot.logLoss).toBeLessThan(initial);
    expect(snapshot.accuracy).toBeGreaterThan(0.98);
    expect(snapshot.confusionMatrix.length).toBe(9);
    expect(snapshot.probabilities.length).toBe(270);
    expect(snapshot.highlighted).toHaveLength(Math.round((1 - snapshot.accuracy) * 90));
  });

  it('supports binary moons with thresholded predictions', () => {
    const engine = new LogisticEngine({
      seed: 11,
      mode: 'binary',
      dataset: 'moons',
      sampleCount: 80,
      learningRate: 0.08,
    });
    for (let i = 0; i < 180; i++) engine.trainStep();
    const learned = engine.snapshot();
    engine.setHyperparameter('threshold', 0.7);
    const shifted = engine.snapshot();

    expect(learned.accuracy).toBeGreaterThan(0.7);
    expect(learned.probabilities.length).toBe(80);
    expect(shifted.predicted).not.toEqual(learned.predicted);
    expect(shifted.confusionMatrix.reduce((sum, value) => sum + value, 0)).toBe(80);
  });

  it('hydrates weights exactly and rejects incompatible checkpoints', () => {
    const source = new LogisticEngine({ seed: 3, mode: 'binary' });
    for (let i = 0; i < 12; i++) source.trainStep();
    const weights = source.getWeights();
    const restored = new LogisticEngine({ seed: 3, mode: 'binary' });

    restored.loadWeights(weights);
    expect(restored.getWeights()).toEqual(weights);
    source.trainStep();
    restored.trainStep();
    expect(restored.getWeights()).toEqual(source.getWeights());
    expect(() => restored.loadWeights({ weights: new Float32Array(2) })).toThrow();
  });

  it('rejects non-finite and out-of-range threshold values in constructor and setter', () => {
    for (const bad of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, 0, 1]) {
      expect(() => new LogisticEngine({ mode: 'binary', threshold: bad })).toThrow(/threshold/);
    }

    const engine = new LogisticEngine({ mode: 'binary', threshold: 0.5 });
    for (const bad of [Number.NaN, Number.POSITIVE_INFINITY, Number.NEGATIVE_INFINITY, 0, 1]) {
      expect(() => engine.setHyperparameter('threshold', bad)).toThrow(/threshold/);
    }
  });

  it('starts from adversarial weights, emits decision planes and grids, and switches mode/dataset', () => {
    const multi = new LogisticEngine({ seed: 5, sampleCount: 90, learningRate: 0.3 });
    const snap0 = multi.snapshot();
    expect(snap0.accuracy).toBeLessThan(0.6);
    expect(snap0.decisionPlanes).toHaveLength(3);
    expect(snap0.decisionGrid).toBeDefined();
    expect(snap0.decisionGrid!.classes.length).toBe(snap0.decisionGrid!.width * snap0.decisionGrid!.depth);

    for (let i = 0; i < 180; i++) multi.trainStep();
    const learnedMulti = multi.snapshot();
    expect(learnedMulti.accuracy).toBeGreaterThan(0.98);

    multi.setHyperparameter('mode', 'binary');
    expect(multi.step).toBe(0);
    const bin0 = multi.snapshot();
    expect(bin0.planeNormal).toBeDefined();
    const offsetAtHalf = bin0.planeOffset!;
    multi.setHyperparameter('threshold', 0.8);
    expect(multi.snapshot().planeOffset).not.toBeCloseTo(offsetAtHalf, 4);

    multi.setHyperparameter('dataset', 'moons');
    expect(multi.step).toBe(0);
    expect(multi.getHyperparameters().dataset).toBe('moons');
  });
});
