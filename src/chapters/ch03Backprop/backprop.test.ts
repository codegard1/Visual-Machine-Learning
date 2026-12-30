import * as THREE from 'three';
import { describe, expect, it, vi } from 'vitest';
import {
  BackpropEngine,
  formatBackpropInspectPopup,
  type BackpropEdgeId,
  type BackpropParamId,
} from './backpropEngine';
import { BackpropView } from './backpropView';

const ALL_PARAMS: readonly BackpropParamId[] = [
  'w11',
  'w12',
  'b1',
  'w21',
  'w22',
  'b2',
  'v1',
  'v2',
  'bo',
];
const ALL_EDGES: readonly BackpropEdgeId[] = ['w11', 'w12', 'w21', 'w22', 'v1', 'v2'];

describe('BackpropEngine (Chapter 03 // DWG-003)', () => {
  it('matches central finite-difference gradients across all weights & biases (tanh and relu)', () => {
    for (const mode of ['single-sample', 'xor-batch'] as const) {
      for (const activation of ['tanh', 'relu'] as const) {
        const engine = new BackpropEngine();
        engine.configure({
          mode,
          activation,
          selectedSample: 3,
          saturationDrive: 0,
          resetWeights: true,
        });
        const snap = engine.snapshot();
        for (const paramId of ALL_PARAMS) {
          const analytic =
            paramId === 'b1' || paramId === 'b2' || paramId === 'bo'
              ? snap.biasGrads[paramId]
              : snap.edges[paramId].grad;
          const numeric = engine.computeNumericGrad(paramId, 1e-5);
          expect(
            analytic,
            `Mismatch for ${paramId} (${mode}, ${activation})`,
          ).toBeCloseTo(numeric, 4);
        }
      }
    }
  });

  it('attenuates tanh gradients under saturation and zeros ReLU gradients when dead', () => {
    const tanhEngine = new BackpropEngine();
    tanhEngine.configure({
      mode: 'single-sample',
      activation: 'tanh',
      selectedSample: 3,
      saturationDrive: 0,
      resetWeights: true,
    });
    const activeGrad = Math.abs(tanhEngine.snapshot().edges.w11.grad);

    tanhEngine.setSaturationDrive(3.1);
    const satSnap = tanhEngine.snapshot();
    expect(satSnap.h1Saturated).toBe(true);
    expect(satSnap.nodes.h1.localSlope).toBeLessThan(0.02);
    expect(Math.abs(satSnap.edges.w11.grad)).toBeLessThan(activeGrad * 0.05);

    const reluEngine = new BackpropEngine();
    reluEngine.configure({
      mode: 'single-sample',
      activation: 'relu',
      selectedSample: 3,
      saturationDrive: -1.4,
      resetWeights: true,
    });
    const deadSnap = reluEngine.snapshot();
    expect(deadSnap.h1Saturated).toBe(true);
    expect(deadSnap.nodes.h1.localSlope).toBe(0);
    expect(deadSnap.edges.w11.grad).toBe(0);
    expect(deadSnap.edges.w12.grad).toBe(0);
  });

  it('converges XOR batch training to 100% accuracy within 80 steps for both tanh and relu', () => {
    for (const activation of ['tanh', 'relu'] as const) {
      const engine = new BackpropEngine();
      engine.configure({ mode: 'xor-batch', activation, resetWeights: true });
      const initial = engine.snapshot();
      expect(initial.batchAccuracy).toBeLessThan(1);

      for (let i = 0; i < 80 && !engine.snapshot().converged; i++) {
        engine.trainStep();
      }
      const done = engine.snapshot();
      expect(done.batchAccuracy, `${activation} should reach 100% XOR accuracy`).toBe(1);
      expect(done.errorCount).toBe(0);
      expect(done.converged).toBe(true);
    }
  });

  it('formats chain-rule popups for every node and edge ID', () => {
    const engine = new BackpropEngine();
    engine.configure({ mode: 'single-sample', activation: 'tanh', selectedSample: 3, resetWeights: true });
    const snap = engine.snapshot();

    for (const nodeId of ['x1', 'x2', 'h1', 'h2', 'yhat', 'loss'] as const) {
      const popup = formatBackpropInspectPopup(`node:${nodeId}`, snap);
      expect(popup).not.toBeNull();
      expect(popup!.body.length).toBeGreaterThan(10);
      expect(popup!.sceneKey).toBe(`node:${nodeId}`);
    }
    for (const edgeId of ALL_EDGES) {
      const popup = formatBackpropInspectPopup(`edge:${edgeId}`, snap);
      expect(popup).not.toBeNull();
      expect(popup!.body).toContain('Chain rule');
      expect(popup!.sceneKey).toBe(`edge:${edgeId}`);
    }
    expect(formatBackpropInspectPopup('unknown:id', snap)).toBeNull();
  });
});

describe('BackpropView 3D lifecycle & ray-picking', () => {
  it('applies snapshots, picks nodes and edges, emphasizes groups, updates, and disposes cleanly', () => {
    const onGraphHover = vi.fn();
    const onGraphClick = vi.fn();
    const view = new BackpropView({ onGraphHover, onGraphClick });
    const engine = new BackpropEngine();
    engine.configure({ mode: 'xor-batch', activation: 'tanh', resetWeights: true });

    view.apply(engine.snapshot());
    view.update(0.25);
    view.setEmphasis('bwd-pass');
    view.setOption('links', false);
    view.setOption('links', true);
    view.setOption('pulses', false);
    view.setOption('pulses', true);

    // Ray straight through hidden node h1 (-1.15, 1.48, -1.55)
    const nodeRay = new THREE.Ray(
      new THREE.Vector3(-1.15, 1.48, 5),
      new THREE.Vector3(0, 0, -1),
    );
    expect(view.pickInspectable(nodeRay)).toBe('node:h1');

    // Ray straight through midpoint of edge w11 (x between -3.6 and -1.65, z=-1.55)
    const edgeRay = new THREE.Ray(
      new THREE.Vector3(-2.6, 5, -1.55),
      new THREE.Vector3(0, -1, 0),
    );
    expect(view.pickInspectable(edgeRay)).toBe('edge:w11');

    view.onInspectableHover('node:h1', 200, 180);
    view.onInspectableClick('node:h1', 200, 180);
    expect(onGraphHover).toHaveBeenCalledWith('node:h1', 200, 180);
    expect(onGraphClick).toHaveBeenCalledWith('node:h1', 200, 180);

    view.clearTransient();
    view.dispose();
  });
});
