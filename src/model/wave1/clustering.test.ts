import { describe, expect, it } from 'vitest';
import { ClusteringEngine } from './clustering';

describe('ClusteringEngine', () => {
  it('reduces inertia with deterministic Lloyd updates', () => {
    const first = new ClusteringEngine({ seed: 2, sampleCount: 90 });
    const second = new ClusteringEngine({ seed: 2, sampleCount: 90 });
    const initial = first.snapshot().inertia;
    for (let i = 0; i < 8; i++) {
      first.trainStep();
      second.trainStep();
    }
    const snapshot = first.snapshot();

    expect(snapshot).toEqual(second.snapshot());
    expect(snapshot.inertia).toBeLessThan(initial);
    expect(snapshot.clusterSizes.reduce((sum, value) => sum + value, 0)).toBe(90);
    expect([...snapshot.clusterSizes].every((size) => size >= 20)).toBe(true);
    expect(snapshot.centroids).toHaveLength(9);
    expect(snapshot.responsibilityEntropy).toBe(0);
  });

  it('increases Gaussian mixture likelihood and emits valid responsibilities', () => {
    const engine = new ClusteringEngine({
      seed: 8,
      algorithm: 'gmm',
      sampleCount: 90,
      clusterCount: 3,
    });
    const initial = engine.snapshot().logLikelihood;
    for (let i = 0; i < 20; i++) engine.trainStep();
    const snapshot = engine.snapshot();

    expect(snapshot.logLikelihood).toBeGreaterThan(initial);
    expect(Number.isFinite(snapshot.logLikelihood)).toBe(true);
    expect(snapshot.ellipsoids).toHaveLength(3);
    expect(snapshot.responsibilityEntropy).toBeGreaterThan(0);
    for (let i = 0; i < 90; i++) {
      let sum = 0;
      for (let c = 0; c < 3; c++) sum += snapshot.responsibilities[i * 3 + c];
      expect(sum).toBeCloseTo(1, 6);
    }
  });

  it('hydrates centroids, covariance, and mixture state exactly', () => {
    const source = new ClusteringEngine({
      seed: 12,
      algorithm: 'gmm',
      sampleCount: 60,
    });
    for (let i = 0; i < 5; i++) source.trainStep();
    const checkpoint = source.getWeights();
    const restored = new ClusteringEngine({
      seed: 12,
      algorithm: 'gmm',
      sampleCount: 60,
    });

    restored.loadWeights(checkpoint);
    expect(restored.getWeights()).toEqual(checkpoint);
    source.trainStep();
    restored.trainStep();
    expect(restored.getWeights()).toEqual(source.getWeights());
    expect(() => restored.setHyperparameter('regularization', 0)).toThrow();
  });
});
