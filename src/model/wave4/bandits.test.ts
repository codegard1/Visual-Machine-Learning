import { describe, expect, it } from 'vitest';
import { BanditEngine } from './bandits';

describe('BanditEngine (Wave 4 Multi-Armed Bandits)', () => {
  it('exhibits sub-linear regret on stationary Bernoulli arms for UCB1 and Thompson Sampling', () => {
    const engine = new BanditEngine({ seed: 4002, armCount: 6, epsilon: 0.1 });

    for (let i = 0; i < 1000; i++) engine.trainStep();
    const mid = engine.snapshot();
    const firstHalfRegret = mid.strategies.map((s) => s.cumulativeRegret);

    for (let i = 0; i < 1000; i++) engine.trainStep();
    const end = engine.snapshot();

    const meanOfArms = end.trueMeans.reduce((a, b) => a + b, 0) / end.armCount;
    const randomBaselineTotal = 2000 * (end.bestMean - meanOfArms);

    for (let idx = 0; idx < end.strategies.length; idx++) {
      const strat = end.strategies[idx];
      const secondHalfRegret = strat.cumulativeRegret - firstHalfRegret[idx];

      expect(strat.cumulativeRegret).toBeLessThan(randomBaselineTotal * 0.45);
      expect(strat.pulls.reduce((a, b) => a + b, 0)).toBe(2000);

      if (strat.strategy === 'ucb1' || strat.strategy === 'thompson') {
        expect(secondHalfRegret).toBeLessThan(firstHalfRegret[idx]);
        expect(strat.averageRegret).toBeLessThan(0.08);
        expect(strat.optimalPullRate).toBeGreaterThan(0.6);
      }
    }
  });

  it('maintains Beta-Bernoulli posterior parameters and finite MatrixHeatmapPayload', () => {
    const engine = new BanditEngine({
      seed: 17,
      armCount: 4,
      trueMeans: [0.2, 0.45, 0.85, 0.3],
    });

    for (let i = 0; i < 120; i++) engine.trainStep();
    const snap = engine.snapshot();

    expect(snap.bestArm).toBe(2);
    expect(snap.bestMean).toBeCloseTo(0.85, 5);
    expect(snap.rows).toBe(3);
    expect(snap.cols).toBe(4);
    expect(snap.values).toHaveLength(12);
    expect(snap.values.every(Number.isFinite)).toBe(true);

    for (const strat of snap.strategies) {
      for (let k = 0; k < 4; k++) {
        expect(strat.betaAlphas[k]).toBe(1 + strat.successes[k]);
        expect(strat.betaBetas[k]).toBe(1 + strat.pulls[k] - strat.successes[k]);
      }
    }
  });

  it('hydrates checkpoints atomically, continues deterministically, and validates hyperparameters', () => {
    const source = new BanditEngine({ seed: 88, armCount: 5 });
    for (let i = 0; i < 25; i++) source.trainStep();
    const checkpoint = source.getWeights();

    const restored = new BanditEngine({ seed: 88, armCount: 5 });
    restored.loadWeights(checkpoint);
    source.trainStep();
    restored.trainStep();
    expect(restored.getWeights()).toEqual(source.getWeights());

    const before = restored.getWeights();
    expect(() => restored.loadWeights({ pulls: new Float32Array(1) })).toThrow(/exactly/);
    expect(() =>
      restored.loadWeights({ ...before, successes: new Float32Array(2) }),
    ).toThrow(/length/);
    expect(restored.getWeights()).toEqual(before);

    expect(() => restored.setHyperparameter('activeStrategy', 'exp3')).toThrow();
    expect(() => restored.setHyperparameter('epsilon', -0.1)).toThrow();
    expect(() => restored.setHyperparameter('ucbC', 0)).toThrow();

    restored.setHyperparameter('activeStrategy', 'ucb1');
    expect(restored.snapshot().activeStrategy).toBe('ucb1');
  });
});
