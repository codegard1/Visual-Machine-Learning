import { describe, expect, it } from 'vitest';
import { AlgorithmRegistry, BASELINE_LINKABLE_ALGORITHMS } from './model/registry';
import { assertFiniteGeometry, trackDisposals } from './scene/testHelpers';

describe('AlgorithmRegistry & leak-free switching (#26)', () => {
  it('registers all 14 Wave 0–4 algorithms with finite telemetry, snapshots, and weight round-trips', () => {
    const registry = new AlgorithmRegistry();
    const descriptors = registry.listDescriptors();
    expect(descriptors).toHaveLength(14);

    for (const desc of descriptors) {
      const entry = registry.get(desc.id);
      const engine = entry.createEngine(1337, desc.defaultHyperparams);
      const scene = entry.createScene(engine);
      const tracker = trackDisposals(scene.root);

      const snap0 = engine.snapshot();
      entry.applySnapshot(scene, snap0);
      scene.update(0.1);
      assertFiniteGeometry(scene.root);

      engine.trainStep();
      const snap1 = engine.snapshot();
      entry.applySnapshot(scene, snap1);
      scene.update(0.1);
      assertFiniteGeometry(scene.root);

      const summary = entry.summarize(snap1, engine);
      expect(summary.step).toBe(1);
      expect(Number.isFinite(summary.loss)).toBe(true);
      expect(summary.primaryLabel.length).toBeGreaterThan(0);
      expect(summary.primaryValue.length).toBeGreaterThan(0);

      // Weight checkpoint round-trip
      const weights = engine.getWeights();
      engine.trainStep();
      engine.loadWeights(weights);
      expect(engine.getWeights()).toEqual(weights);

      scene.dispose();
      tracker.assertAllDisposed();
    }
  });

  it('switches sequentially across Wave 0–4 scenes without leaking GPU geometries, materials, or textures', () => {
    const registry = new AlgorithmRegistry();
    const sequence = [
      'char-mlp',
      'gradient-optimizers',
      'logistic-softmax',
      'kmeans-gmm',
      'pca-svd',
      'tree-forest',
      'tiny-transformer',
      'gridworld-rl',
      'multi-armed-bandits',
      'char-mlp',
    ];

    for (const id of sequence) {
      const entry = registry.get(id);
      const engine = entry.createEngine(42);
      const scene = entry.createScene(engine);
      const tracker = trackDisposals(scene.root);

      for (let i = 0; i < 3; i++) {
        engine.trainStep();
        entry.applySnapshot(scene, engine.snapshot());
        scene.update(0.1);
      }
      assertFiniteGeometry(scene.root);

      scene.dispose();
      tracker.assertAllDisposed();
    }
  });

  it('supports optimizer series filtering and baseline ghost trajectories on LossSurfaceView', () => {
    const registry = new AlgorithmRegistry();
    const entry = registry.get('gradient-optimizers');
    const engine = entry.createEngine(99);
    const scene = entry.createScene(engine);
    const tracker = trackDisposals(scene.root);

    engine.trainStep();
    const snapA = engine.snapshot();
    for (let i = 0; i < 4; i++) engine.trainStep();
    const snapB = engine.snapshot();

    const summary = entry.summarize(snapB, engine);
    expect(summary.series).toHaveLength(4);

    entry.applySnapshot(scene, snapB, {
      enabledSeriesIds: new Set(['sgd', 'adam']),
      baselineSnapshot: snapA,
    });
    scene.update(0.1);
    assertFiniteGeometry(scene.root);

    scene.dispose();
    tracker.assertAllDisposed();
  });

  it('configures deliberate Wave 1 pacing and surfaces converged flags on summaries', () => {
    const registry = new AlgorithmRegistry();
    const expectedIntervals: Record<string, number> = {
      'gradient-optimizers': 0.125,
      'logistic-softmax': 0.125,
      'kmeans-gmm': 0.5,
      'pca-svd': 0.25,
    };

    for (const [id, interval] of Object.entries(expectedIntervals)) {
      const entry = registry.get(id);
      expect(entry.defaultStepIntervalSec).toBe(interval);
      const engine = entry.createEngine(1337, entry.descriptor.defaultHyperparams);
      const snap0 = engine.snapshot();
      expect(entry.summarize(snap0, engine).converged).toBe(false);
      for (let i = 0; i < 60; i++) engine.trainStep();
      const snapEnd = engine.snapshot();
      expect(typeof entry.summarize(snapEnd, engine).converged).toBe('boolean');
    }

    const charDesc = registry.get('char-mlp').descriptor;
    expect(charDesc.hyperparameters.map((h) => h.key)).toEqual([
      'corpus',
      'hiddenLayers',
      'optimizer',
      'activation',
      'lrPolicy',
      'init',
      'probe',
      'learningRate',
    ]);
    expect(BASELINE_LINKABLE_ALGORITHMS.has('char-mlp')).toBe(true);
    expect(BASELINE_LINKABLE_ALGORITHMS.has('gradient-optimizers')).toBe(true);
    expect(BASELINE_LINKABLE_ALGORITHMS.has('pca-svd')).toBe(true);
    expect(BASELINE_LINKABLE_ALGORITHMS.has('svm-kernels')).toBe(true);
  });
});
