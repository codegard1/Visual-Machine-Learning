import { describe, expect, it } from 'vitest';
import { MlpEngine, type MlpActivation } from './mlp';

describe('MlpEngine (Wave 3 Space-Folding MLP)', () => {
  it.each<MlpActivation>(['relu', 'tanh', 'gelu'])(
    'analytic gradients match central finite differences across all tensors for %s',
    (activation) => {
      const engine = new MlpEngine({
        seed: 19,
        activation,
        sampleCount: 16,
        hiddenSize: 4,
        l2: 1e-3,
      });

      const grads = engine.computeGradients();
      const eps = 1e-2;
      const tensors: readonly [string, Float32Array, Float32Array][] = [
        ['W1', engine.W1, grads.dW1],
        ['b1', engine.b1, grads.db1],
        ['W2', engine.W2, grads.dW2],
        ['b2', engine.b2, grads.db2],
        ['W3', engine.W3, grads.dW3],
        ['b3', engine.b3, grads.db3],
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
          // ReLU kinks near pre == 0 can straddle zero with finite step; all smooth points match tightly.
          expect(grad[i]).toBeCloseTo(numeric, 2);
        }
      }
    },
  );

  it('folds XOR and spiral manifolds into linearly separable coordinates', () => {
    const xor = new MlpEngine({ seed: 3001, dataset: 'xor', activation: 'tanh', learningRate: 0.05 });
    const xorInitLoss = xor.snapshot().loss;
    for (let i = 0; i < 200; i++) xor.trainStep();
    const xorSnap = xor.snapshot();
    expect(xorSnap.loss).toBeLessThan(xorInitLoss * 0.25);
    expect(xorSnap.accuracy).toBeGreaterThan(0.95);
    expect(xorSnap.warpedGrid).toHaveLength(xorSnap.gridResolution * xorSnap.gridResolution * 3);
    expect(xorSnap.warpedGrid.every(Number.isFinite)).toBe(true);
    expect(xorSnap.layerSaturation[0]).toBeGreaterThanOrEqual(0);
    expect(xorSnap.layerSaturation[0]).toBeLessThanOrEqual(1);

    const spiral = new MlpEngine({
      seed: 42,
      dataset: 'spiral',
      activation: 'tanh',
      hiddenSize: 10,
      sampleCount: 80,
      learningRate: 0.04,
      l2: 1e-5,
    });
    const spiralInitLoss = spiral.snapshot().loss;
    for (let i = 0; i < 650; i++) spiral.trainStep();
    const spiralSnap = spiral.snapshot();
    expect(spiralSnap.loss).toBeLessThan(spiralInitLoss * 0.35);
    expect(spiralSnap.accuracy).toBeGreaterThan(0.9);
  });

  it('hydrates exact checkpoints atomically, continues deterministically, and validates hyperparameters', () => {
    const source = new MlpEngine({ seed: 11, dataset: 'xor' });
    for (let i = 0; i < 12; i++) source.trainStep();
    const checkpoint = source.getWeights();

    const restored = new MlpEngine({ seed: 11, dataset: 'xor' });
    restored.loadWeights(checkpoint);
    source.trainStep();
    restored.trainStep();
    expect(restored.getWeights()).toEqual(source.getWeights());

    const before = restored.getWeights();
    expect(() => restored.loadWeights({ W1: new Float32Array(1) })).toThrow(/exactly/);
    expect(() =>
      restored.loadWeights({ ...before, W2: new Float32Array(1) }),
    ).toThrow(/length/);
    expect(restored.getWeights()).toEqual(before);

    expect(() => restored.setHyperparameter('learningRate', 0)).toThrow();
    expect(() => restored.setHyperparameter('activation', 'swish')).toThrow();
    expect(() => restored.setHyperparameter('l2', -1)).toThrow();
    restored.setHyperparameter('activation', 'gelu');
    expect(restored.getHyperparameters().activation).toBe('gelu');
  });
});
