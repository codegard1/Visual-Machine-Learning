import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import {
  assertFiniteGeometry,
  assertSceneLifecycle,
  trackDisposals,
} from '../../scene/testHelpers';
import { PerceptronFoldEngine } from './perceptronFoldEngine';
import { SpaceFoldView } from './spaceFoldView';

describe('Chapter 01 — PerceptronFoldEngine & SpaceFoldView', () => {
  it('converges Rosenblatt Perceptron to 100% on OR, AND, and linear cloud while emitting mistake telemetry', () => {
    for (const dataset of ['or', 'and', 'linear-blobs'] as const) {
      const engine = new PerceptronFoldEngine({
        seed: 1958,
        mode: 'perceptron',
        dataset,
      });
      const snap0 = engine.snapshot();
      expect(snap0.errorCount).toBeGreaterThan(0);
      expect(snap0.converged).toBe(false);

      let sawMistakeTelemetry = false;
      for (let step = 0; step < 30 && !engine.snapshot().converged; step++) {
        engine.trainStep();
        if (engine.snapshot().linearModel?.lastMistake) {
          sawMistakeTelemetry = true;
        }
      }

      const finalSnap = engine.snapshot();
      expect(sawMistakeTelemetry).toBe(true);
      expect(finalSnap.errorCount).toBe(0);
      expect(finalSnap.accuracy).toBe(1);
      expect(finalSnap.converged).toBe(true);
    }
  });

  it('hits the 1969 Minsky & Papert linear wall (<= 75% accuracy) on XOR', () => {
    const engine = new PerceptronFoldEngine({
      seed: 1958,
      mode: 'perceptron',
      dataset: 'xor-corners',
    });

    for (let step = 0; step < 80; step++) {
      const snap = engine.snapshot();
      expect(snap.accuracy).toBeLessThanOrEqual(0.75);
      expect(snap.errorCount).toBeGreaterThanOrEqual(1);
      expect(snap.converged).toBe(false);
      expect(snap.linearModel?.showXorDiagonals).toBe(true);
      engine.trainStep();
    }
  });

  it('supports direct manual 2D weight & bias updates for canvas handle dragging', () => {
    const engine = new PerceptronFoldEngine({
      seed: 1958,
      mode: 'perceptron',
      dataset: 'or',
    });
    expect(engine.snapshot().errorCount).toBeGreaterThan(0);

    // Manually place hyperplane w1=1, w2=1, b=0.5 -> separates OR corners (-1,-1) vs rest
    engine.setLinearWeights(1.0, 1.0, 0.5);
    const snap = engine.snapshot();
    expect(snap.errorCount).toBe(0);
    expect(snap.accuracy).toBe(1);

    // Guard against degenerate zero-norm drag input
    engine.setLinearWeights(0, 0, 0);
    const guarded = engine.getLinearWeights();
    expect(Math.hypot(guarded.w1, guarded.w2)).toBeGreaterThanOrEqual(0.14);
  });

  it('folds space to 100% accuracy across H in {3, 9, 81} and preserves exact 3D hyperplane classification', () => {
    const unitCounts = [3, 9, 81] as const;
    const activations = ['tanh', 'relu'] as const;
    const datasets = ['xor-cloud', 'rings'] as const;

    for (const hiddenUnits of unitCounts) {
      for (const activation of activations) {
        for (const dataset of datasets) {
          const engine = new PerceptronFoldEngine({
            seed: 1958,
            mode: 'mlp-fold',
            dataset,
            activation,
            hiddenUnits,
          });

          const snap0 = engine.snapshot();
          expect(snap0.accuracy).toBeLessThan(1);
          expect(snap0.literalAxes).toBe(hiddenUnits === 3);

          for (let s = 0; s < 180 && engine.snapshot().errorCount > 0; s++) {
            engine.trainStep();
          }

          const solved = engine.snapshot();
          expect(
            solved.errorCount,
            `Expected 0 errors for H=${hiddenUnits}, act=${activation}, data=${dataset}`,
          ).toBe(0);
          expect(solved.accuracy).toBe(1);
          expect(solved.plane3D).toBeDefined();

          // Verify 0 projection lie: every 3D point sits on the exact side of plane3D matching its prediction
          const [nx, ny, nz] = solved.plane3D!.normal;
          const d = solved.plane3D!.offset;
          for (let i = 0; i < solved.totalCount; i++) {
            const px = solved.positions3D[i * 3];
            const py = solved.positions3D[i * 3 + 1];
            const pz = solved.positions3D[i * 3 + 2];
            const signedSide = nx * px + ny * py + nz * pz + d;
            if (solved.predictions[i] === 1) {
              expect(signedSide).toBeGreaterThan(-1e-4);
            } else {
              expect(signedSide).toBeLessThan(1e-4);
            }
          }
        }
      }
    }
  });

  it('passes assertSceneLifecycle, finite geometry checks across foldMorph sweeps, and zero-leak disposal', () => {
    const pOr = new PerceptronFoldEngine({ mode: 'perceptron', dataset: 'or' });
    pOr.trainStep();
    const pXor = new PerceptronFoldEngine({ mode: 'perceptron', dataset: 'xor-corners' });
    pXor.trainStep();
    const mlp3 = new PerceptronFoldEngine({
      mode: 'mlp-fold',
      dataset: 'xor-cloud',
      activation: 'tanh',
      hiddenUnits: 3,
    });
    for (let i = 0; i < 10; i++) mlp3.trainStep();
    const mlp81 = new PerceptronFoldEngine({
      mode: 'mlp-fold',
      dataset: 'rings',
      activation: 'relu',
      hiddenUnits: 81,
    });
    for (let i = 0; i < 10; i++) mlp81.trainStep();

    assertSceneLifecycle< ReturnType<typeof pOr.snapshot> >(() => new SpaceFoldView(), [
      pOr.snapshot(),
      pXor.snapshot(),
      mlp3.snapshot(),
      mlp81.snapshot(),
    ]);

    // Explicit foldMorph animation sweep + disposal check
    const view = new SpaceFoldView();
    const tracker = trackDisposals(view.root);
    view.apply(mlp81.snapshot());
    tracker.track(view.root);

    for (const morph of [0, 0.25, 0.6, 1.0, 0.4, 0]) {
      view.setFoldMorph(morph, false);
      view.update(1 / 60);
      view.update(0.25);
      tracker.track(view.root);
      assertFiniteGeometry(view.root);
    }

    view.dispose();
    tracker.assertAllDisposed();
  });

  it('ray-picks and drags both weight-tip and bias-anchor handles on the CAD floor', () => {
    const engine = new PerceptronFoldEngine({ mode: 'perceptron', dataset: 'or' });
    const dragged: { w1: number; w2: number; bias: number }[] = [];
    const view = new SpaceFoldView({
      onLinearWeightsDrag: (w1, w2, bias) => {
        dragged.push({ w1, w2, bias });
        engine.setLinearWeights(w1, w2, bias);
      },
    });
    const tracker = trackDisposals(view.root);

    const snap = engine.snapshot();
    view.apply(snap);
    tracker.track(view.root);

    const [tx, tz] = snap.linearModel!.weightTipWorldXZ;
    const tipRay = new THREE.Ray(new THREE.Vector3(tx, 10, tz), new THREE.Vector3(0, -1, 0));
    expect(view.pickHandle(tipRay)).toBe('weight-tip');

    const dragTipRay = new THREE.Ray(
      new THREE.Vector3(tx + 1.2, 10, tz - 0.8),
      new THREE.Vector3(0, -1, 0),
    );
    view.dragHandle('weight-tip', dragTipRay);
    view.endDragHandle();
    expect(dragged.length).toBe(1);
    expect(Number.isFinite(dragged[0].w1)).toBe(true);

    view.apply(engine.snapshot());
    tracker.track(view.root);
    const [ax, az] = engine.snapshot().linearModel!.anchorWorldXZ;
    const anchorRay = new THREE.Ray(new THREE.Vector3(ax, 10, az), new THREE.Vector3(0, -1, 0));
    expect(view.pickHandle(anchorRay)).toBe('bias-anchor');
    view.dragHandle(
      'bias-anchor',
      new THREE.Ray(new THREE.Vector3(ax - 0.6, 10, az + 0.5), new THREE.Vector3(0, -1, 0)),
    );
    view.endDragHandle();
    expect(dragged.length).toBe(2);

    view.dispose();
    tracker.assertAllDisposed();
  });
});
