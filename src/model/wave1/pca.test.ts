import { describe, expect, it } from 'vitest';
import { PcaEngine } from './pca';

describe('PcaEngine', () => {
  it('Jacobi-diagonalizes covariance into an orthonormal PCA basis', () => {
    const first = new PcaEngine({ seed: 9, sampleCount: 120 });
    const second = new PcaEngine({ seed: 9, sampleCount: 120 });
    const initial = first.snapshot().reconstructionError;
    for (let i = 0; i < 30; i++) {
      first.trainStep();
      second.trainStep();
    }
    const snapshot = first.snapshot();

    expect(snapshot).toEqual(second.snapshot());
    expect(snapshot.converged).toBe(true);
    expect(snapshot.reconstructionError).toBeLessThan(initial);
    expect(snapshot.reconstructionError).toBeLessThan(0.001);
    expect(snapshot.explainedVarianceRatio[0]).toBeGreaterThan(0.98);
    expect(snapshot.explainedVarianceRatio.reduce((sum, value) => sum + value, 0)).toBeCloseTo(1, 6);

    for (let a = 0; a < 3; a++) {
      let length = 0;
      for (let d = 0; d < 3; d++) length += snapshot.eigenvectors[a * 3 + d] ** 2;
      expect(length).toBeCloseTo(1, 6);
      for (let b = a + 1; b < 3; b++) {
        let dot = 0;
        for (let d = 0; d < 3; d++) {
          dot += snapshot.eigenvectors[a * 3 + d] * snapshot.eigenvectors[b * 3 + d];
        }
        expect(dot).toBeCloseTo(0, 6);
      }
    }
  });

  it('links singular values to eigenvalues and retained-component projections', () => {
    const engine = new PcaEngine({ seed: 4, sampleCount: 60, componentCount: 1 });
    for (let i = 0; i < 20; i++) engine.trainStep();
    const one = engine.snapshot();
    engine.setHyperparameter('componentCount', 3);
    const three = engine.snapshot();

    for (let i = 0; i < 3; i++) {
      expect(one.singularValues[i] ** 2).toBeCloseTo(one.eigenvalues[i] * 59, 4);
    }
    expect(one.projection).toHaveLength(60);
    expect(three.projection).toHaveLength(180);
    expect(three.reconstructionError).toBeLessThan(1e-10);
  });

  it('hydrates the Jacobi state and continues identically', () => {
    const source = new PcaEngine({ seed: 15 });
    for (let i = 0; i < 4; i++) source.trainStep();
    const checkpoint = source.getWeights();
    const restored = new PcaEngine({ seed: 15 });

    restored.loadWeights(checkpoint);
    expect(restored.getWeights()).toEqual(checkpoint);
    source.trainStep();
    restored.trainStep();
    expect(restored.snapshot()).toEqual(source.snapshot());
    expect(() => restored.setHyperparameter('componentCount', 4)).toThrow();
  });

  it('starts from a misaligned basis, converges over multiple damped steps, and emits variance lengths and projection targets', () => {
    const engine = new PcaEngine({ seed: 9, sampleCount: 120, componentCount: 2 });
    const snap0 = engine.snapshot();
    expect(snap0.converged).toBe(false);
    expect(snap0.eigenvectorLengths).toHaveLength(3);
    expect(snap0.projectionTargets).toEqual(snap0.reconstruction);
    expect(snap0.planeNormal).toBeDefined();

    engine.trainStep();
    expect(engine.snapshot().converged).toBe(false);

    for (let i = 0; i < 24; i++) engine.trainStep();
    const snap25 = engine.snapshot();
    expect(snap25.converged).toBe(true);
    expect(snap25.eigenvectorLengths[0]).toBeGreaterThan(snap25.eigenvectorLengths[1]);

    engine.setHyperparameter('componentCount', 1);
    expect(engine.snapshot().planeNormal).toBeUndefined();
  });
});
