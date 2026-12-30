import * as THREE from 'three';
import { describe, expect, it, vi } from 'vitest';
import {
  BackpropEngine,
  DEEP_LAYER_COUNT,
  formatBackpropInspectPopup,
  XOR_GRID_RES,
  type BackpropEdgeId,
  type BackpropParamId,
} from './backpropEngine';
import {
  BackpropView,
  DEEP_STATION_X,
  SCOPE_CENTER,
  SHALLOW_NODE_POS,
  VERNIER_SPECS,
  xorToPlateXZ,
} from './backpropView';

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

  it('computes finite-difference-verified deep gradients across all 6 layers (plain, skip, and Pre-Norm)', () => {
    for (const deepActivation of ['sigmoid', 'tanh', 'relu'] as const) {
      for (const skipConnections of [false, true]) {
        for (const layerNorm of [false, true]) {
          const engine = new BackpropEngine();
          engine.configure({
            mode: 'deep-chain',
            deepActivation,
            deepWeightScale: 0.9,
            skipConnections,
            layerNorm,
            clipGradients: false,
            resetWeights: true,
          });
          for (let l = 0; l < DEEP_LAYER_COUNT; l++) {
            for (const r of [0, 1] as const) {
              for (const c of [0, 1] as const) {
                const analytic = engine.getDeepWeightGrad(l, r, c);
                const numeric = engine.computeDeepNumericGrad(l, r, c, 1e-5);
                expect(
                  analytic,
                  `Mismatch L${l + 1}[${r},${c}] (${deepActivation}, skip=${skipConnections}, norm=${layerNorm})`,
                ).toBeCloseTo(numeric, 4);
              }
            }
          }
        }
      }
    }
  });

  it('stabilizes WIDE 1.65x RELU + SKIP blowup with Pre-RMSNorm and formats Next STEP + scope popups', () => {
    const engine = new BackpropEngine();
    engine.configure({
      mode: 'deep-chain',
      deepActivation: 'relu',
      deepWeightScale: 1.65,
      skipConnections: true,
      layerNorm: false,
      clipGradients: false,
      resetWeights: true,
    });
    const raw = engine.snapshot();
    expect(raw.deepLayers.some((l) => l.actBlowup)).toBe(true);
    expect(raw.deepGlobalGradNorm).toBeGreaterThan(100);

    engine.setLayerNorm(true);
    const normed = engine.snapshot();
    expect(normed.deepLayers.every((l) => !l.actBlowup)).toBe(true);
    expect(normed.deepGlobalGradNorm).toBeLessThan(raw.deepGlobalGradNorm * 0.02);
    expect(normed.deepGlobalGradNorm).toBeLessThan(50);

    const shallow = new BackpropEngine();
    shallow.configure({ mode: 'single-sample', activation: 'tanh', selectedSample: 3, resetWeights: true });
    const sSnap = shallow.snapshot();
    const edgePop = formatBackpropInspectPopup('edge:w11', sSnap);
    expect(edgePop?.body).toContain('Next STEP (η=');
    const scopePop = formatBackpropInspectPopup('scope:f1', sSnap);
    expect(scopePop?.heading).toContain('ACTIVATION SCOPE');
  });

  it('shows 6-layer sigmoid vanishing, +x skip highway rescue, exploding relu clipping & 2D XOR grid', () => {
    const engine = new BackpropEngine();
    engine.configure({
      mode: 'deep-chain',
      deepActivation: 'sigmoid',
      deepWeightScale: 1.0,
      skipConnections: false,
      clipGradients: false,
      resetWeights: true,
    });
    const plain = engine.snapshot();
    expect(plain.deepGradRatio).toBeLessThan(0.01);
    expect(plain.deepLayers[0].status).toBe('frozen');
    expect(plain.xorGridProbs.length).toBe(XOR_GRID_RES * XOR_GRID_RES);
    expect(plain.xorHingeLines.length).toBeGreaterThanOrEqual(1);

    engine.setSkipConnections(true);
    const skipped = engine.snapshot();
    expect(skipped.deepGradRatio).toBeGreaterThan(0.4);
    expect(skipped.deepLayers[0].status).toBe('healthy');

    engine.configure({
      deepActivation: 'relu',
      deepWeightScale: 1.65,
      skipConnections: false,
      clipGradients: true,
      resetWeights: true,
    });
    const exploding = engine.snapshot();
    expect(exploding.deepLayers.some((l) => l.status === 'exploding')).toBe(true);
    expect(exploding.deepClipScale).toBeLessThan(1.0);
    engine.trainStep();
    expect(Number.isFinite(engine.snapshot().deepLoss)).toBe(true);

    expect(formatBackpropInspectPopup('corner:3', plain)).not.toBeNull();
    expect(formatBackpropInspectPopup('deep:L1', plain)).not.toBeNull();
    expect(formatBackpropInspectPopup('deep:skip1', skipped)).not.toBeNull();
  });
});

describe('BackpropView 3D lifecycle & ray-picking', () => {
  it('applies shallow & deep snapshots, waves, picks nodes/edges/corners/scope/handles/skip arches, and disposes cleanly', () => {
    const onGraphHover = vi.fn();
    const onGraphClick = vi.fn();
    const onWeightHandleDrag = vi.fn();
    const onDriveHandleDrag = vi.fn();
    const view = new BackpropView({
      onGraphHover,
      onGraphClick,
      onWeightHandleDrag,
      onDriveHandleDrag,
    });
    const engine = new BackpropEngine();
    engine.configure({ mode: 'single-sample', activation: 'tanh', resetWeights: true });

    view.setHandleMode('weights');
    view.apply(engine.snapshot());
    view.triggerWave(1.5);
    view.update(0.15);
    view.update(0.25);
    view.setEmphasis('bwd-pass');
    view.setOption('links', false);
    view.setOption('links', true);
    view.setOption('pulses', false);
    view.setOption('pulses', true);

    // 3D vernier weight handle pick & drag
    const wSpec = VERNIER_SPECS['weight:w11'];
    const wVal = engine.snapshot().edges.w11.weight;
    const wY = wSpec.minY + ((wVal - wSpec.minVal) / (wSpec.maxVal - wSpec.minVal)) * (wSpec.maxY - wSpec.minY);
    const wRay = new THREE.Ray(new THREE.Vector3(wSpec.x, wY, 5), new THREE.Vector3(0, 0, -1));
    expect(view.pickHandle(wRay)).toBe('weight:w11');
    view.setHoveredHandle('weight:w11');
    view.dragHandle('weight:w11', new THREE.Ray(new THREE.Vector3(wSpec.x, wSpec.maxY, 5), new THREE.Vector3(0, 0, -1)));
    expect(onWeightHandleDrag).toHaveBeenCalledWith('w11', 1.5);
    view.endDragHandle();

    // 3D vernier drive handle pick & drag
    view.setHandleMode('drive');
    const dSpec = VERNIER_SPECS['drive:z1'];
    const dY = dSpec.minY + ((0 - dSpec.minVal) / (dSpec.maxVal - dSpec.minVal)) * (dSpec.maxY - dSpec.minY);
    const dRay = new THREE.Ray(new THREE.Vector3(dSpec.x, dY, 5), new THREE.Vector3(0, 0, -1));
    expect(view.pickHandle(dRay)).toBe('drive:z1');
    view.dragHandle('drive:z1', new THREE.Ray(new THREE.Vector3(dSpec.x, dSpec.maxY, 5), new THREE.Vector3(0, 0, -1)));
    expect(onDriveHandleDrag).toHaveBeenCalledWith(3.5);
    view.setHandleMode('none');
    expect(view.pickHandle(dRay)).toBeNull();

    // Ray through activation scope
    const scopeRay = new THREE.Ray(
      new THREE.Vector3(SCOPE_CENTER.x, SCOPE_CENTER.y, 5),
      new THREE.Vector3(0, 0, -1),
    );
    expect(view.pickInspectable(scopeRay)).toBe('scope:f1');

    // Ray straight through hidden node h1
    const h1 = SHALLOW_NODE_POS.h1;
    const nodeRay = new THREE.Ray(
      new THREE.Vector3(h1.x, h1.y, 5),
      new THREE.Vector3(0, 0, -1),
    );
    expect(view.pickInspectable(nodeRay)).toBe('node:h1');

    // Ray straight through midpoint of edge w11
    const edgeMidX = 0.5 * (SHALLOW_NODE_POS.x1.x + SHALLOW_NODE_POS.h1.x);
    const edgeRay = new THREE.Ray(
      new THREE.Vector3(edgeMidX, 5, SHALLOW_NODE_POS.h1.z),
      new THREE.Vector3(0, -1, 0),
    );
    expect(view.pickInspectable(edgeRay)).toBe('edge:w11');

    // Ray straight through XOR plate corner 3: (1,1)
    const [cx, cz] = xorToPlateXZ(1, 1);
    const cornerRay = new THREE.Ray(
      new THREE.Vector3(cx, 5, cz),
      new THREE.Vector3(0, -1, 0),
    );
    expect(view.pickInspectable(cornerRay)).toBe('corner:3');

    // Switch to deep-chain mode with skip connections
    engine.configure({
      mode: 'deep-chain',
      deepActivation: 'sigmoid',
      deepWeightScale: 1.0,
      skipConnections: true,
      resetWeights: true,
    });
    view.apply(engine.snapshot());
    view.update(0.25);

    const deepBarRay = new THREE.Ray(
      new THREE.Vector3(DEEP_STATION_X[0], 1.0, 5),
      new THREE.Vector3(0, 0, -1),
    );
    expect(view.pickInspectable(deepBarRay)).toBe('deep:L1');

    const skipArchRay = new THREE.Ray(
      new THREE.Vector3(DEEP_STATION_X[0] - 0.42, 2.48, 5),
      new THREE.Vector3(0, 0, -1),
    );
    expect(view.pickInspectable(skipArchRay)).toBe('deep:skip1');

    view.onInspectableHover('node:h1', 200, 180);
    view.onInspectableClick('node:h1', 200, 180);
    expect(onGraphHover).toHaveBeenCalledWith('node:h1', 200, 180);
    expect(onGraphClick).toHaveBeenCalledWith('node:h1', 200, 180);

    view.clearTransient();
    view.dispose();
  });
});
