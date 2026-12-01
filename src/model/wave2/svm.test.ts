import { describe, expect, it } from 'vitest';
import { SvmEngine } from './svm';

describe('SvmEngine', () => {
  it('finds a large positive linear margin on separable blobs', () => {
    const engine = new SvmEngine({ seed: 2, kernel: 'linear', sampleCount: 80 });
    const initial = engine.snapshot().hingeLoss;
    for (let i = 0; i < 40; i++) engine.trainStep();
    const snapshot = engine.snapshot();

    expect(snapshot.hingeLoss).toBeLessThan(initial);
    expect(snapshot.accuracy).toBeGreaterThan(0.98);
    expect(snapshot.margin).toBeGreaterThan(0.4);
    expect(snapshot.supportVectorCount).toBeGreaterThan(0);
    expect(snapshot.supportVectorCount).toBeLessThan(snapshot.alphas.length);
    for (const index of snapshot.supportVectorIndices) expect(snapshot.alphas[index]).toBeGreaterThan(0);
  });

  it('uses an RBF kernel to separate interleaving moons', () => {
    const engine = new SvmEngine({
      seed: 7,
      kernel: 'rbf',
      dataset: 'moons',
      sampleCount: 100,
      gamma: 2.5,
      c: 8,
    });
    const initialLoss = engine.snapshot().hingeLoss;
    for (let i = 0; i < 80; i++) engine.trainStep();
    const snapshot = engine.snapshot();

    expect(snapshot.accuracy).toBeGreaterThan(0.97);
    expect(snapshot.hingeLoss).toBeLessThan(initialLoss);
    expect(snapshot.hingeLoss).toBeLessThan(0.3);
    expect(snapshot.planeNormal).toBeUndefined();
  });

  it('hydrates SMO state and continues deterministically', () => {
    const source = new SvmEngine({ seed: 4, kernel: 'rbf', dataset: 'moons' });
    for (let i = 0; i < 15; i++) source.trainStep();
    const checkpoint = source.getWeights();
    const restored = new SvmEngine({ seed: 4, kernel: 'rbf', dataset: 'moons' });

    restored.loadWeights(checkpoint);
    source.trainStep();
    restored.trainStep();
    expect(restored.getWeights()).toEqual(source.getWeights());
    expect(() => restored.setHyperparameter('gamma', 0)).toThrow();
  });

  it('keeps dual alphas within updated box constraints when C is reduced', () => {
    const engine = new SvmEngine({ seed: 3, kernel: 'linear', c: 10 });
    for (let i = 0; i < 20; i++) engine.trainStep();
    expect(engine.snapshot().alphas.some((a) => a > 0.5)).toBe(true);

    engine.setHyperparameter('c', 0.25);
    engine.trainStep();
    const after = engine.snapshot();
    expect(after.alphas.every((a) => a >= 0 && a <= 0.25 + 1e-6)).toBe(true);
  });
});
