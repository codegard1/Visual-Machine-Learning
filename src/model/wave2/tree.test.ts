import { describe, expect, it } from 'vitest';
import { TreeEngine } from './tree';

describe('TreeEngine', () => {
  it('grows CART splits with strictly improved impurity and useful partitions', () => {
    const engine = new TreeEngine({ seed: 5, mode: 'cart', sampleCount: 90 });
    const stump = engine.snapshot();
    for (let i = 0; i < 5; i++) engine.trainStep();
    const trained = engine.snapshot();

    expect(stump.depth).toBe(0);
    expect(trained.depth).toBeGreaterThan(0);
    expect(trained.leafCount).toBeGreaterThan(1);
    expect(trained.impurityReduction).toBeGreaterThan(0);
    expect(trained.accuracy).toBeGreaterThan(0.95);
    expect(trained.partitions.length).toBeGreaterThan(0);
    expect(trained.featureImportance.reduce((sum, value) => sum + value, 0)).toBeCloseTo(1);
  });

  it('builds deterministic entropy random forests with voting', () => {
    const first = new TreeEngine({
      seed: 11,
      mode: 'forest',
      criterion: 'entropy',
      treeCount: 9,
      maxDepth: 5,
      maxFeatures: 1,
    });
    const second = new TreeEngine({
      seed: 11,
      mode: 'forest',
      criterion: 'entropy',
      treeCount: 9,
      maxDepth: 5,
      maxFeatures: 1,
    });
    for (let i = 0; i < 5; i++) {
      first.trainStep();
      second.trainStep();
    }

    expect(first.snapshot()).toEqual(second.snapshot());
    expect(first.snapshot().accuracy).toBeGreaterThan(0.94);
  });

  it('hydrates serialized tree topology exactly', () => {
    const source = new TreeEngine({ seed: 8, mode: 'forest', treeCount: 5 });
    for (let i = 0; i < 4; i++) source.trainStep();
    const checkpoint = source.getWeights();
    const restored = new TreeEngine({ seed: 8, mode: 'forest', treeCount: 5 });

    restored.loadWeights(checkpoint);
    expect(restored.getWeights()).toEqual(checkpoint);
    expect(restored.snapshot().predictions).toEqual(source.snapshot().predictions);
    expect(restored.snapshot().accuracy).toBe(source.snapshot().accuracy);
    expect(restored.snapshot().leafCount).toBe(source.snapshot().leafCount);
    expect(() => restored.setHyperparameter('maxDepth', 0)).toThrow();
  });

  it('rejects malformed serialized node buffers atomically and requires integer maxFeatures', () => {
    expect(() => new TreeEngine({ maxFeatures: 1.5 })).toThrow(/maxFeatures/);
    expect(() => new TreeEngine({ maxFeatures: Number.NaN })).toThrow(/maxFeatures/);

    const engine = new TreeEngine({ seed: 9, mode: 'cart' });
    engine.trainStep();
    const before = engine.getWeights();

    const zeroNodes = new Float32Array(before.nodes.length);
    expect(() =>
      engine.loadWeights({ step: new Float32Array([4]), nodes: zeroNodes }),
    ).toThrow(/out-of-bounds/);
    expect(engine.step).toBe(1);
    expect(engine.getWeights()).toEqual(before);

    const badFeature = before.nodes.slice();
    badFeature[0] = 0; // internal
    badFeature[1] = 9; // invalid feature
    expect(() =>
      engine.loadWeights({ step: new Float32Array([4]), nodes: badFeature }),
    ).toThrow(/feature/);
    expect(engine.step).toBe(1);
    expect(engine.getWeights()).toEqual(before);
  });
});
