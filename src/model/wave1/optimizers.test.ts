import { describe, expect, it } from 'vitest';
import { OptimizerEngine } from './optimizers';

describe('OptimizerEngine', () => {
  it('uses the same deterministic objective for every optimizer and converges', () => {
    const first = new OptimizerEngine({ seed: 1, learningRate: 0.04 });
    const second = new OptimizerEngine({ seed: 1, learningRate: 0.04 });
    const initial = first.snapshot();

    for (let i = 0; i < 250; i++) {
      first.trainStep();
      second.trainStep();
    }
    const snapshot = first.snapshot();

    expect(snapshot).toEqual(second.snapshot());
    expect(snapshot.metrics.map((run) => run.kind)).toEqual([
      'sgd',
      'momentum',
      'rmsprop',
      'adam',
    ]);
    for (let i = 0; i < snapshot.metrics.length; i++) {
      expect(snapshot.metrics[i].loss).toBeLessThan(initial.metrics[i].loss);
      expect(snapshot.metrics[i].r2).toBeGreaterThan(0.99);
      expect(snapshot.trajectories[i].points.length).toBeGreaterThan(3);
    }
  });

  it('restores optimizer moments and continues exactly', () => {
    const source = new OptimizerEngine({ seed: 7 });
    for (let i = 0; i < 20; i++) source.trainStep();
    const checkpoint = source.getWeights();

    const restored = new OptimizerEngine({ seed: 7 });
    restored.loadWeights(checkpoint);
    expect(restored.step).toBe(source.step);
    expect(restored.getWeights()).toEqual(checkpoint);

    source.trainStep();
    restored.trainStep();
    expect(restored.getWeights()).toEqual(source.getWeights());
    checkpoint.step[0] = 0;
    expect(restored.step).toBe(source.step);
  });

  it('publishes finite loss-surface geometry and validates controls', () => {
    const engine = new OptimizerEngine({ seed: 4, gridSize: 9 });
    engine.setHyperparameter('learningRate', 0.05);
    const snapshot = engine.snapshot();

    expect(snapshot.gridWidth).toBe(9);
    expect(snapshot.heights).toHaveLength(81);
    expect([...snapshot.heights].every(Number.isFinite)).toBe(true);
    expect(() => engine.setHyperparameter('learningRate', 0)).toThrow();
    expect(() => engine.loadWeights({ step: new Float32Array([1]) })).toThrow(/exactly/);
  });

  it('supports ravine, rosenbrock, and saddle surfaces with velocity/gradient telemetry and convergence', () => {
    for (const surface of ['ravine', 'rosenbrock', 'saddle'] as const) {
      const engine = new OptimizerEngine({ seed: 11, surface, learningRate: 0.14 });
      const initial = engine.snapshot();
      expect(initial.heightScale).toBe('log');
      expect(initial.converged).toBe(false);

      for (let i = 0; i < 250; i++) engine.trainStep();
      const end = engine.snapshot();
      expect(end.trajectories).toHaveLength(4);
      for (let i = 0; i < end.trajectories.length; i++) {
        expect(end.metrics[i].loss).toBeLessThan(initial.metrics[i].loss);
        expect(end.trajectories[i].velocity).toHaveLength(2);
        expect(end.trajectories[i].gradient).toHaveLength(2);
        expect(end.trajectories[i].velocity!.every(Number.isFinite)).toBe(true);
        expect(end.trajectories[i].gradient!.every(Number.isFinite)).toBe(true);
      }
      if (surface === 'ravine') {
        expect(end.converged).toBe(true);
      }
    }

    const switcher = new OptimizerEngine({ seed: 11, surface: 'ravine', learningRate: 0.14 });
    switcher.trainStep();
    expect(switcher.step).toBe(1);
    switcher.setHyperparameter('surface', 'saddle');
    expect(switcher.step).toBe(0);
    expect(switcher.getHyperparameters().surface).toBe('saddle');
    expect(() => switcher.setHyperparameter('surface', 'invalid')).toThrow();
  });
});
