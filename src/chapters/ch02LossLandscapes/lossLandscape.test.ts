import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import {
  assertFiniteGeometry,
  assertSceneLifecycle,
  trackDisposals,
} from '../../scene/testHelpers';
import {
  evaluateGradient,
  evaluateLoss,
  LossLandscapeEngine,
  weightToWorldXZ,
} from './lossLandscapeEngine';
import { LossLandscapeView, TERRAIN_CENTER_X } from './lossLandscapeView';

describe('Chapter 02 — LossLandscapeEngine & LossLandscapeView', () => {
  it('matches analytic gradients against central finite differences across all differentiable landscapes', () => {
    const smoothKinds = ['smooth-bowl', 'ravine', 'saddle', 'banana', 'dual-minima'] as const;
    const testPoints: readonly [number, number][] = [
      [-1.2, 0.9],
      [0.45, -0.7],
      [0.05, 1.1],
      [-0.6, -1.05],
    ];
    const eps = 1e-5;

    for (const kind of smoothKinds) {
      for (const [w1, w2] of testPoints) {
        const [gx, gy] = evaluateGradient(kind, w1, w2);
        const numGx = (evaluateLoss(kind, w1 + eps, w2) - evaluateLoss(kind, w1 - eps, w2)) / (2 * eps);
        const numGy = (evaluateLoss(kind, w1, w2 + eps) - evaluateLoss(kind, w1, w2 - eps)) / (2 * eps);
        expect(gx).toBeCloseTo(numGx, 3);
        expect(gy).toBeCloseTo(numGy, 3);
      }
    }
  });

  it('stalls gradient descent on the 1958 0-1 step staircase and converges smoothly on the 1960 ADALINE bowl', () => {
    const engine = new LossLandscapeEngine({
      landscape: 'step-staircase',
      activeRacers: ['sgd'],
      startW1: -1.35,
      startW2: 1.25,
    });
    const snap0 = engine.snapshot();
    expect(snap0.stalledOnPlateau).toBe(true);
    expect(snap0.primaryGradNorm).toBe(0);

    engine.trainStep();
    expect(engine.snapshot().primaryW1).toBeCloseTo(-1.35, 5);
    expect(engine.snapshot().primaryW2).toBeCloseTo(1.25, 5);

    // Melt staircase into smooth MSE bowl while preserving start coordinate
    engine.configure({ landscape: 'smooth-bowl', learningRate: 0.35, preserveStart: true });
    const startResidualSum = engine
      .snapshot()
      .coupledSamples.reduce((acc, s) => acc + Math.abs(s.predictedY - s.targetY), 0);

    for (let i = 0; i < 45; i++) engine.trainStep();
    const solved = engine.snapshot();
    expect(solved.primaryLoss).toBeLessThan(0.01);
    expect(solved.converged).toBe(true);

    // Coupled Data-Space residuals shrink near zero at the bowl minimum
    const endResidualSum = solved.coupledSamples.reduce(
      (acc, s) => acc + Math.abs(s.predictedY - s.targetY),
      0,
    );
    expect(endResidualSum).toBeLessThan(startResidualSum * 0.25);
  });

  it('demonstrates Momentum/Adam outperforming wall-bouncing SGD in ravines and escaping saddle ridges', () => {
    const ravine = new LossLandscapeEngine({
      landscape: 'ravine',
      learningRate: 0.148,
      activeRacers: ['sgd', 'momentum', 'rmsprop', 'adam'],
    });
    for (let i = 0; i < 30; i++) ravine.trainStep();
    const rSnap = ravine.snapshot();
    const sgdRavine = rSnap.racers.find((r) => r.id === 'sgd')!;
    const momRavine = rSnap.racers.find((r) => r.id === 'momentum')!;
    const adamRavine = rSnap.racers.find((r) => r.id === 'adam')!;
    expect(momRavine.loss).toBeLessThan(sgdRavine.loss);
    expect(adamRavine.loss).toBeLessThan(sgdRavine.loss);

    const saddle = new LossLandscapeEngine({
      landscape: 'saddle',
      learningRate: 0.24,
      activeRacers: ['sgd', 'momentum', 'rmsprop', 'adam'],
    });
    for (let i = 0; i < 18; i++) saddle.trainStep();
    const sSnap = saddle.snapshot();
    const sgdSaddle = sSnap.racers.find((r) => r.id === 'sgd')!;
    const adamSaddle = sSnap.racers.find((r) => r.id === 'adam')!;
    // Adaptive second-moment normalization escapes the saddle plateau dramatically faster than SGD
    expect(Math.abs(adamSaddle.w1)).toBeGreaterThan(Math.abs(sgdSaddle.w1) * 3);
    expect(adamSaddle.loss).toBeLessThan(sgdSaddle.loss - 0.15);
  });

  it('passes assertSceneLifecycle, reliefMorph & terrain-morph sweeps, and zero-leak GPU disposal', () => {
    const eStep = new LossLandscapeEngine({ landscape: 'step-staircase' });
    const eBowl = new LossLandscapeEngine({ landscape: 'smooth-bowl' });
    for (let i = 0; i < 8; i++) eBowl.trainStep();
    const eRace = new LossLandscapeEngine({
      landscape: 'dual-minima',
      activeRacers: ['sgd', 'momentum', 'rmsprop', 'adam'],
    });
    for (let i = 0; i < 12; i++) eRace.trainStep();

    assertSceneLifecycle<ReturnType<typeof eStep.snapshot>>(() => new LossLandscapeView(), [
      eStep.snapshot(),
      eBowl.snapshot(),
      eRace.snapshot(),
    ]);

    const view = new LossLandscapeView();
    const tracker = trackDisposals(view.root);
    view.apply(eStep.snapshot());
    tracker.track(view.root);
    view.apply(eRace.snapshot());
    tracker.track(view.root);

    for (const relief of [1.0, 0.5, 0.0, 0.75, 1.0]) {
      view.setReliefMorph(relief, false);
      view.update(1 / 60);
      view.update(0.25);
      tracker.track(view.root);
      assertFiniteGeometry(view.root);
    }

    view.dispose();
    tracker.assertAllDisposed();
  });

  it('ray-picks and drags the 3D start-weight handle across the terrain surface', () => {
    const engine = new LossLandscapeEngine({ landscape: 'smooth-bowl' });
    const dragged: [number, number][] = [];
    const view = new LossLandscapeView({
      onStartWeightDrag: (w1, w2) => {
        dragged.push([w1, w2]);
        engine.setStartWeights(w1, w2);
      },
    });
    const tracker = trackDisposals(view.root);
    const snap = engine.snapshot();
    view.apply(snap);
    tracker.track(view.root);

    const [locX, locZ] = weightToWorldXZ(snap.startW1, snap.startW2);
    const pickRay = new THREE.Ray(
      new THREE.Vector3(TERRAIN_CENTER_X + locX, 8, locZ),
      new THREE.Vector3(0, -1, 0),
    );
    expect(view.pickHandle(pickRay)).toBe('start-weight');

    const dragRay = new THREE.Ray(
      new THREE.Vector3(TERRAIN_CENTER_X + 0.9, 8, -0.7),
      new THREE.Vector3(0, -1, 0),
    );
    view.dragHandle('start-weight', dragRay);
    view.endDragHandle();

    expect(dragged.length).toBe(1);
    expect(dragged[0][0]).toBeGreaterThan(0);
    expect(dragged[0][1]).toBeGreaterThan(0);

    view.dispose();
    tracker.assertAllDisposed();
  });
});
