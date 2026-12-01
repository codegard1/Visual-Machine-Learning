import { describe, expect, it } from 'vitest';
import { NeighborEngine } from './neighbors';

describe('NeighborEngine', () => {
  it('classifies clustered samples accurately with exact KNN voting', () => {
    const engine = new NeighborEngine({ seed: 3, sampleCount: 90, k: 5 });
    const snapshot = engine.snapshot();

    expect(snapshot.accuracy).toBeGreaterThan(0.98);
    expect(snapshot.neighborIndices).toHaveLength(5);
    expect(snapshot.neighborIndices).not.toContain(0);
    expect(snapshot.voteBreakdown.reduce((sum, value) => sum + value, 0)).toBe(5);
    engine.trainStep();
    expect(engine.snapshot().step).toBe(1);
  });

  it('labels DBSCAN points as mutually exclusive core, border, or noise', () => {
    const engine = new NeighborEngine({
      seed: 8,
      algorithm: 'dbscan',
      sampleCount: 120,
      epsilon: 0.65,
      minPoints: 5,
    });
    const snapshot = engine.snapshot();

    expect(snapshot.clusterCount).toBe(3);
    expect(snapshot.coreCount + snapshot.borderCount + snapshot.noiseCount).toBe(120);
    expect(snapshot.noiseRatio).toBe(snapshot.noiseCount / 120);
    for (let i = 0; i < snapshot.pointTypes.length; i++) {
      if (snapshot.pointTypes[i] === 2) expect(snapshot.labels[i]).toBe(-1);
      else expect(snapshot.labels[i]).toBeGreaterThanOrEqual(0);
    }
  });

  it('restores deterministic probe state and responds to neighborhood controls', () => {
    const engine = new NeighborEngine({ seed: 12, sampleCount: 60 });
    for (let i = 0; i < 7; i++) engine.trainStep();
    const checkpoint = engine.getWeights();
    const restored = new NeighborEngine({ seed: 12, sampleCount: 60 });

    restored.loadWeights(checkpoint);
    expect(restored.getWeights()).toEqual(checkpoint);
    expect(restored.snapshot()).toEqual(engine.snapshot());
    restored.setHyperparameter('k', 3);
    expect(restored.snapshot().neighborIndices).toHaveLength(3);
    expect(() => restored.setHyperparameter('epsilon', 0)).toThrow();
  });
});
