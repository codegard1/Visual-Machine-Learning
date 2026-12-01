import { describe, expect, it } from 'vitest';
import { CNN_CONV_DIM, CnnEngine } from './cnn';

describe('CnnEngine (Wave 3 Tiny 2D CNN)', () => {
  it('analytic gradients match central finite differences across convW, convB, denseW, and denseB', () => {
    const engine = new CnnEngine({
      seed: 23,
      sampleCount: 12,
      filterCount: 3,
      l2: 1e-3,
    });

    const grads = engine.computeGradients();
    const eps = 1e-4;
    const tensors: readonly [string, Float32Array, Float32Array][] = [
      ['convW', engine.convW, grads.dConvW],
      ['convB', engine.convB, grads.dConvB],
      ['denseW', engine.denseW, grads.dDenseW],
      ['denseB', engine.denseB, grads.dDenseB],
    ];

    for (const [, param, grad] of tensors) {
      const stride = Math.max(1, Math.floor(param.length / 8));
      for (let i = 0; i < param.length; i += stride) {
        const orig = param[i];
        param[i] = orig + eps;
        const pUp = param[i];
        const up = engine.evaluateLoss();
        param[i] = orig - eps;
        const pDown = param[i];
        const down = engine.evaluateLoss();
        param[i] = orig;

        const numeric = (up - down) / (pUp - pDown);
        expect(grad[i]).toBeCloseTo(numeric, 2);
      }
    }
  });

  it('learns 8x8 glyph classes cleanly and exposes finite 6x6 filter feature maps', () => {
    const engine = new CnnEngine({ seed: 3002, sampleCount: 32, filterCount: 4, learningRate: 0.04 });
    const initialLoss = engine.snapshot().loss;
    for (let i = 0; i < 120; i++) engine.trainStep();
    const snap = engine.snapshot();

    expect(snap.loss).toBeLessThan(Math.log(4) * 0.25);
    expect(snap.loss).toBeLessThan(initialLoss);
    expect(snap.accuracy).toBeGreaterThan(0.95);
    expect(snap.rows).toBe(CNN_CONV_DIM);
    expect(snap.cols).toBe(CNN_CONV_DIM);
    expect(snap.values).toHaveLength(CNN_CONV_DIM * CNN_CONV_DIM);
    expect(snap.values.every(Number.isFinite)).toBe(true);
    expect(snap.confusionMatrix.reduce((a, b) => a + b, 0)).toBe(32);

    const probSum = snap.probabilities.reduce((a, b) => a + b, 0);
    expect(probSum).toBeCloseTo(1, 5);
  });

  it('hydrates checkpoints atomically, continues deterministically, and validates hyperparameters', () => {
    const source = new CnnEngine({ seed: 77, sampleCount: 16, filterCount: 4 });
    for (let i = 0; i < 8; i++) source.trainStep();
    const checkpoint = source.getWeights();

    const restored = new CnnEngine({ seed: 77, sampleCount: 16, filterCount: 4 });
    restored.loadWeights(checkpoint);
    source.trainStep();
    restored.trainStep();
    expect(restored.getWeights()).toEqual(source.getWeights());

    const before = restored.getWeights();
    expect(() => restored.loadWeights({ convW: new Float32Array(1) })).toThrow(/exactly/);
    expect(() =>
      restored.loadWeights({ ...before, denseB: new Float32Array(9) }),
    ).toThrow(/length/);
    expect(restored.getWeights()).toEqual(before);

    expect(() => restored.setHyperparameter('activeFilter', -1)).toThrow();
    expect(() => restored.setHyperparameter('activeFilter', 4)).toThrow();
    expect(() => restored.setHyperparameter('activeFilter', 1.5)).toThrow();
    expect(() => restored.setHyperparameter('learningRate', 0)).toThrow();
    expect(() => restored.setHyperparameter('l2', -0.1)).toThrow();

    restored.setHyperparameter('activeFilter', 2);
    expect(restored.snapshot().activeFilter).toBe(2);
  });
});
