import { describe, expect, it } from 'vitest';
import { computeWeightDistance } from '../hud/comparisonPanel';
import { LossSurfaceView, PointCloudView } from '../scene';
import { assertFiniteGeometry, trackDisposals } from '../scene/testHelpers';
import type { AlgorithmDescriptor, PointCloudPayload } from '../telemetry/types';
import type { AlgorithmEngine, BaselinePointCloudConsumer } from './engine';
import {
  BaselineOptimizerBridge,
  BaselineProbeBridge,
  LinkedProbeEngine,
  LiveEmbeddingFeed,
  ShadowBaselineComparator,
} from './baselineBridge';
import { Trainer } from './trainer';
import { ClusteringEngine } from './wave1/clustering';
import { LogisticEngine } from './wave1/logistic';
import { PcaEngine } from './wave1/pca';
import { SvmEngine } from './wave2/svm';

describe('Baseline-linking bridge', () => {
  it('ShadowBaselineComparator tracks lockstep divergence between unmodified SGD and modified char-mlp', () => {
    const active = new Trainer({ seed: 1337, optimizer: 'adam', activation: 'tanh' });
    const shadow = new ShadowBaselineComparator({ seed: 1337, learningRate: active.learningRate });

    for (let i = 0; i < 12; i++) active.trainStep();
    const activeSnap = active.snapshot();
    const comp = shadow.getComparison(active, activeSnap);

    expect(comp.series).toHaveLength(2);
    expect(comp.series[0].id).toBe('baseline-sgd');
    expect(comp.series[1].label).toContain('ADAM');
    expect(comp.baselineEndpoint.step).toBe(12);
    const dist = computeWeightDistance(comp.baselineEndpoint.weights, active.getWeights());
    expect(dist).toBeGreaterThan(0);

    // Stepping backward / reset resynchronizes shadow cleanly
    const fresh = new Trainer({ seed: 1337, optimizer: 'sgd', activation: 'tanh' });
    fresh.trainStep();
    const synced = shadow.getComparison(fresh, fresh.snapshot());
    expect(synced.baselineEndpoint.step).toBe(1);
    expect(computeWeightDistance(synced.baselineEndpoint.weights, fresh.getWeights())).toBeCloseTo(
      0,
      6,
    );
  });

  it('BaselineProbeBridge + LinkedProbeEngine drive Wave 1–2 point-cloud engines on live char-mlp embeddings with zero GPU leaks', () => {
    const factories: readonly (() => AlgorithmEngine<PointCloudPayload, AlgorithmDescriptor> &
      BaselinePointCloudConsumer)[] = [
      () => new PcaEngine({ seed: 11 }),
      () => new ClusteringEngine({ seed: 11, algorithm: 'gmm' }),
      () => new LogisticEngine({ seed: 11, mode: 'multiclass' }),
      () => new SvmEngine({ seed: 11, kernel: 'linear' }),
    ];

    for (const createInner of factories) {
      const inner = createInner();
      const bridge = new BaselineProbeBridge({ seed: 1337, stepsPerProbeTick: 4 });
      const linked = new LinkedProbeEngine(inner, bridge);
      const view = new PointCloudView();
      const tracker = trackDisposals(view.root);

      const snap0 = linked.snapshot();
      expect(snap0.positions.length).toBeGreaterThanOrEqual(27 * 3);
      expect(snap0.pointLabels?.length).toBeGreaterThanOrEqual(27);
      view.apply(snap0);
      view.update(0.25);
      assertFiniteGeometry(view.root);

      for (let i = 0; i < 4; i++) {
        linked.trainStep();
      }
      const snap4 = linked.snapshot();
      expect(snap4.step).toBe(4);
      expect(bridge.getStatus().step).toBe(16);
      view.apply(snap4);
      view.update(0.016);
      assertFiniteGeometry(view.root);

      // Checkpoint save/restore rewinds BaselineProbeBridge in lockstep with inner engine
      const savedLinked = linked.getWeights();
      linked.trainStep();
      expect(bridge.getStatus().step).toBe(20);
      linked.loadWeights(savedLinked);
      expect(bridge.getStatus().step).toBe(16);

      inner.clearExternalCloud();
      expect(inner.snapshot().pointLabels).toBeUndefined();

      view.dispose();
      tracker.assertAllDisposed();
    }
  });

  it('BaselineOptimizerBridge races 4 live CharModel trainers on a finite 2D cross-entropy surface with weight round-trip and zero GPU leaks', () => {
    const bridge = new BaselineOptimizerBridge({ seed: 1337, learningRate: 0.2 });
    const view = new LossSurfaceView();
    const tracker = trackDisposals(view.root);

    const snap0 = bridge.snapshot();
    expect(snap0.heightScale).toBe('log');
    expect(snap0.trajectories).toHaveLength(4);
    expect([...snap0.heights].every(Number.isFinite)).toBe(true);

    view.apply(snap0);
    view.update(0.25);
    assertFiniteGeometry(view.root);

    for (let i = 0; i < 6; i++) bridge.trainStep();
    const snap6 = bridge.snapshot();
    expect(snap6.step).toBe(6);
    for (const traj of snap6.trajectories) {
      expect(traj.points.length).toBe(7 * 3);
      expect(traj.velocity).toHaveLength(2);
    }

    view.apply(snap6);
    view.update(0.016);
    assertFiniteGeometry(view.root);

    const saved = bridge.getWeights();
    const restored = new BaselineOptimizerBridge({ seed: 1337, learningRate: 0.2 });
    restored.loadWeights(saved);
    expect(restored.step).toBe(6);
    expect(restored.getWeights()).toEqual(saved);

    // Continued stepping after checkpoint restore matches the original run deterministically
    const origLoss7 = bridge.trainStep();
    const restoredLoss7 = restored.trainStep();
    expect(restoredLoss7).toBeCloseTo(origLoss7, 6);
    expect(restored.getWeights()).toEqual(bridge.getWeights());

    // Unsupported synthetic surface hyperparameter is omitted from topology and rejected
    expect(bridge.topology().hyperparameters.map((h) => h.key)).toEqual(['learningRate']);
    expect(() => bridge.setHyperparameter('surface', 'rosenbrock')).toThrow();

    view.dispose();
    tracker.assertAllDisposed();
  });

  it('LiveEmbeddingFeed pushes the on-stage trainer embeddings, following corpus swaps and resets (#40)', () => {
    let trainer = new Trainer({ seed: 11 });
    const feed = new LiveEmbeddingFeed(() => trainer);
    const clouds: { positions: Float32Array; tokens: readonly string[] }[] = [];
    const consumer: BaselinePointCloudConsumer = {
      setExternalCloud: (positions, _labels, tokens) => {
        clouds.push({ positions: positions.slice(), tokens: tokens ?? [] });
      },
      clearExternalCloud: () => undefined,
    };

    feed.push(consumer);
    expect(clouds[0].tokens).toEqual(trainer.vocab.tokens);
    expect(clouds[0].positions).toHaveLength(trainer.vocab.size * 3);

    // The cloud tracks the live weights: training the on-stage trainer moves the points.
    for (let i = 0; i < 20; i++) trainer.trainStep();
    feed.push(consumer);
    expect(Array.from(clouds[1].positions)).not.toEqual(Array.from(clouds[0].positions));

    // Swapping the corpus slot changes the vocabulary the probe sees.
    trainer.setHyperparameter('corpus', 'names');
    feed.push(consumer);
    expect(clouds[2].tokens).toEqual(trainer.vocab.tokens);
    expect(clouds[2].positions).toHaveLength(trainer.vocab.size * 3);

    // A reset replaces the engine; the feed follows the getter rather than a stale instance.
    trainer = new Trainer({ seed: 12 });
    feed.push(consumer);
    expect(clouds[3].tokens).toEqual(trainer.vocab.tokens);
    for (const cloud of clouds) {
      for (const v of cloud.positions) expect(Number.isFinite(v)).toBe(true);
    }
  });

  it('BaselineOptimizerBridge races on the stage corpus and hidden unit (#40)', () => {
    const baseline = new BaselineOptimizerBridge({ seed: 5 });
    const staged = new BaselineOptimizerBridge({
      seed: 5,
      stage: { corpusId: 'names', activation: 'relu' },
    });
    for (let i = 0; i < 3; i++) {
      baseline.trainStep();
      staged.trainStep();
    }
    const a = baseline.snapshot();
    const b = staged.snapshot();
    expect(b.trajectories).toHaveLength(4);
    for (const t of b.trajectories) expect(Number.isFinite(t.currentLoss)).toBe(true);
    expect(b.trajectories.map((t) => t.currentLoss)).not.toEqual(
      a.trajectories.map((t) => t.currentLoss),
    );
  });
});
