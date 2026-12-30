import type { BackpropPassMode, FoldActivation } from '../types';

export type BackpropMode = 'single-sample' | 'xor-batch';

export type BackpropNodeId = 'x1' | 'x2' | 'h1' | 'h2' | 'yhat' | 'loss';
export type BackpropEdgeId = 'w11' | 'w12' | 'w21' | 'w22' | 'v1' | 'v2';
export type BackpropBiasId = 'b1' | 'b2' | 'bo';
export type BackpropParamId = BackpropEdgeId | BackpropBiasId;

export interface XorSampleSpec {
  readonly index: number;
  readonly label: string;
  readonly x1: number;
  readonly x2: number;
  readonly y: number;
}

export const XOR_SAMPLES: readonly XorSampleSpec[] = [
  { index: 0, label: '(0,0)→0', x1: 0, x2: 0, y: 0 },
  { index: 1, label: '(0,1)→1', x1: 0, x2: 1, y: 1 },
  { index: 2, label: '(1,0)→1', x1: 1, x2: 0, y: 1 },
  { index: 3, label: '(1,1)→0', x1: 1, x2: 1, y: 0 },
];

export interface BackpropNodeSnapshot {
  readonly id: BackpropNodeId;
  readonly label: string;
  readonly layer: 'input' | 'hidden' | 'output' | 'loss';
  /** Pre-activation sum `z` (equals `value` for inputs and loss). */
  readonly preAct: number;
  /** Effective bias added to `preAct` (0 for inputs/loss). */
  readonly bias: number;
  /** Forward node activation / output value. */
  readonly value: number;
  /** Local derivative `∂value/∂preAct` (or `∂L/∂ŷ` on output loss boundary). */
  readonly localSlope: number;
  /** Upstream blame arriving from the right (`∂L/∂value`). */
  readonly upstreamGrad: number;
  /** Downstream gradient passed to incoming edges (`∂L/∂preAct`). */
  readonly downstreamGrad: number;
  /** Whether a hidden unit is saturated (`tanh' < 0.08`) or dead (`ReLU z <= 0`). */
  readonly saturated: boolean;
}

export interface BackpropEdgeSnapshot {
  readonly id: BackpropEdgeId;
  readonly label: string;
  readonly from: BackpropNodeId;
  readonly to: BackpropNodeId;
  readonly weight: number;
  /** Forward signal carried along this edge (`weight * fromValue`). */
  readonly forwardSignal: number;
  /** Local derivative with respect to this weight (`∂preAct_to / ∂weight = fromValue`). */
  readonly localSlope: number;
  /** Upstream blame arriving at the destination node's pre-activation (`∂L / ∂preAct_to`). */
  readonly upstreamGrad: number;
  /** Single-sample gradient `∂L/∂weight` for the currently inspected corner. */
  readonly singleGrad: number;
  /** Batch gradient `Σ ∂L/∂weight` summed across all 4 XOR corners. */
  readonly batchGrad: number;
  /** Active gradient displayed/applied in the current engine mode. */
  readonly grad: number;
}

export interface BackpropCornerSnapshot {
  readonly index: number;
  readonly label: string;
  readonly x1: number;
  readonly x2: number;
  readonly targetY: number;
  readonly predictedY: number;
  readonly loss: number;
  readonly correct: boolean;
}

export interface BackpropPayload {
  readonly mode: BackpropMode;
  readonly step: number;
  readonly activation: FoldActivation;
  readonly passMode: BackpropPassMode;
  readonly selectedSample: number;
  readonly saturationDrive: number;
  readonly learningRate: number;
  /** Current inspected corner's loss `L = ½(ŷ − y)²`. */
  readonly loss: number;
  /** Mean loss across all 4 XOR corners. */
  readonly batchLoss: number;
  /** Fraction of XOR corners correctly classified (`0..1`). */
  readonly batchAccuracy: number;
  readonly errorCount: number;
  readonly converged: boolean;
  readonly nodes: Readonly<Record<BackpropNodeId, BackpropNodeSnapshot>>;
  readonly edges: Readonly<Record<BackpropEdgeId, BackpropEdgeSnapshot>>;
  readonly biases: Readonly<Record<BackpropBiasId, number>>;
  readonly biasGrads: Readonly<Record<BackpropBiasId, number>>;
  readonly corners: readonly BackpropCornerSnapshot[];
  readonly maxAbsGrad: number;
  readonly h1Saturated: boolean;
}

export interface BackpropConfigureOptions {
  readonly mode?: BackpropMode;
  readonly activation?: FoldActivation;
  readonly selectedSample?: number;
  readonly passMode?: BackpropPassMode;
  readonly saturationDrive?: number;
  readonly resetWeights?: boolean;
}

interface Params {
  w11: number;
  w12: number;
  b1: number;
  w21: number;
  w22: number;
  b2: number;
  v1: number;
  v2: number;
  bo: number;
}

interface SampleEval {
  z1: number;
  h1: number;
  dh1: number;
  h1Saturated: boolean;
  z2: number;
  h2: number;
  dh2: number;
  h2Saturated: boolean;
  zOut: number;
  yhat: number;
  dOut: number;
  loss: number;
  dL_dyhat: number;
  deltaOut: number;
  dL_dh1: number;
  dL_dh2: number;
  delta1: number;
  delta2: number;
  grads: Params;
}

/**
 * Deterministic starting weights (starts at 50% XOR accuracy, distinct `z1 = 0.42` vs `z2 = 0.24`
 * on `(1,1)`, converges to 100% XOR accuracy & `batchLoss < 0.015` at step 54 for tanh and step 37 for relu).
 */
const INITIAL_PARAMS: Readonly<Params> = {
  w11: 0.6,
  w12: -0.32,
  b1: 0.14,
  w21: -0.42,
  w22: 0.58,
  b2: 0.08,
  v1: 0.75,
  v2: 0.62,
  bo: 0.22,
};

const WEIGHT_CLAMP = 2.5;
const DRIVE_MIN = -2.5;
const DRIVE_MAX = 3.5;

function sigmoid(z: number): number {
  if (z >= 0) {
    const e = Math.exp(-z);
    return 1 / (1 + e);
  }
  const e = Math.exp(z);
  return e / (1 + e);
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function evalSample(
  p: Readonly<Params>,
  x1: number,
  x2: number,
  y: number,
  activation: FoldActivation,
  saturationDrive: number,
): SampleEval {
  const z1 = p.w11 * x1 + p.w12 * x2 + p.b1 + saturationDrive;
  const z2 = p.w21 * x1 + p.w22 * x2 + p.b2;

  const h1 = activation === 'tanh' ? Math.tanh(z1) : z1 > 0 ? z1 : 0;
  const dh1 = activation === 'tanh' ? 1 - h1 * h1 : z1 > 0 ? 1 : 0;
  const h1Saturated = activation === 'tanh' ? Math.abs(z1) > 2.1 || dh1 < 0.08 : z1 <= 0;

  const h2 = activation === 'tanh' ? Math.tanh(z2) : z2 > 0 ? z2 : 0;
  const dh2 = activation === 'tanh' ? 1 - h2 * h2 : z2 > 0 ? 1 : 0;
  const h2Saturated = activation === 'tanh' ? Math.abs(z2) > 2.1 || dh2 < 0.08 : z2 <= 0;

  const zOut = p.v1 * h1 + p.v2 * h2 + p.bo;
  const yhat = sigmoid(zOut);
  const dOut = yhat * (1 - yhat);
  const diff = yhat - y;
  const loss = 0.5 * diff * diff;
  const dL_dyhat = diff;
  const deltaOut = dL_dyhat * dOut;

  const dL_dh1 = deltaOut * p.v1;
  const dL_dh2 = deltaOut * p.v2;
  const delta1 = dL_dh1 * dh1;
  const delta2 = dL_dh2 * dh2;

  const grads: Params = {
    w11: delta1 * x1,
    w12: delta1 * x2,
    b1: delta1,
    w21: delta2 * x1,
    w22: delta2 * x2,
    b2: delta2,
    v1: deltaOut * h1,
    v2: deltaOut * h2,
    bo: deltaOut,
  };

  return {
    z1,
    h1,
    dh1,
    h1Saturated,
    z2,
    h2,
    dh2,
    h2Saturated,
    zOut,
    yhat,
    dOut,
    loss,
    dL_dyhat,
    deltaOut,
    dL_dh1,
    dL_dh2,
    delta1,
    delta2,
    grads,
  };
}

/**
 * Pure TypeScript 2-2-1 backpropagation & chain-rule simulation engine (`DWG-003`).
 * Zero Three.js or DOM imports.
 */
export class BackpropEngine {
  private params: Params = { ...INITIAL_PARAMS };
  private _mode: BackpropMode = 'single-sample';
  private _activation: FoldActivation = 'tanh';
  private _passMode: BackpropPassMode = 'both';
  private _selectedSample = 3;
  private _saturationDrive = 0;
  private _step = 0;

  get mode(): BackpropMode {
    return this._mode;
  }

  get activation(): FoldActivation {
    return this._activation;
  }

  get passMode(): BackpropPassMode {
    return this._passMode;
  }

  get selectedSample(): number {
    return this._selectedSample;
  }

  get saturationDrive(): number {
    return this._saturationDrive;
  }

  get step(): number {
    return this._step;
  }

  get learningRate(): number {
    if (this._mode === 'single-sample') return 0.65;
    return this._activation === 'tanh' ? 1.15 : 0.85;
  }

  configure(opts: BackpropConfigureOptions): void {
    if (opts.mode !== undefined) this._mode = opts.mode;
    if (opts.activation !== undefined) this._activation = opts.activation;
    if (opts.passMode !== undefined) this._passMode = opts.passMode;
    if (opts.selectedSample !== undefined) {
      this._selectedSample = Math.max(0, Math.min(3, Math.trunc(opts.selectedSample)));
    }
    if (opts.saturationDrive !== undefined) {
      this._saturationDrive = clamp(opts.saturationDrive, DRIVE_MIN, DRIVE_MAX);
    }
    if (opts.resetWeights) {
      this.params = { ...INITIAL_PARAMS };
      this._step = 0;
    }
  }

  setWeight(edgeId: BackpropEdgeId, value: number): void {
    if (!Number.isFinite(value)) return;
    this.params[edgeId] = clamp(value, -WEIGHT_CLAMP, WEIGHT_CLAMP);
  }

  setSaturationDrive(drive: number): void {
    if (!Number.isFinite(drive)) return;
    this._saturationDrive = clamp(drive, DRIVE_MIN, DRIVE_MAX);
  }

  setSelectedSample(index: number): void {
    if (!Number.isFinite(index)) return;
    this._selectedSample = Math.max(0, Math.min(3, Math.trunc(index)));
  }

  setPassMode(mode: BackpropPassMode): void {
    this._passMode = mode;
  }

  reset(): void {
    this.params = { ...INITIAL_PARAMS };
    this._step = 0;
  }

  trainStep(): void {
    const lr = this.learningRate;
    const grads = this.computeActiveGrads();
    this.params.w11 -= lr * grads.w11;
    this.params.w12 -= lr * grads.w12;
    this.params.b1 -= lr * grads.b1;
    this.params.w21 -= lr * grads.w21;
    this.params.w22 -= lr * grads.w22;
    this.params.b2 -= lr * grads.b2;
    this.params.v1 -= lr * grads.v1;
    this.params.v2 -= lr * grads.v2;
    this.params.bo -= lr * grads.bo;
    this._step++;
  }

  /**
   * Central finite-difference derivative matching the active mode's objective:
   * single-sample loss in `'single-sample'`, sum of all 4 XOR losses in `'xor-batch'`.
   */
  computeNumericGrad(paramId: BackpropParamId, eps = 1e-5): number {
    const base = this.params[paramId];
    this.params[paramId] = base + eps;
    const plusLoss = this.computeObjectiveLoss();
    this.params[paramId] = base - eps;
    const minusLoss = this.computeObjectiveLoss();
    this.params[paramId] = base;
    return (plusLoss - minusLoss) / (2 * eps);
  }

  snapshot(): BackpropPayload {
    const evals = XOR_SAMPLES.map((s) =>
      evalSample(this.params, s.x1, s.x2, s.y, this._activation, this._saturationDrive),
    );
    const activeSample = XOR_SAMPLES[this._selectedSample];
    const activeEval = evals[this._selectedSample];

    const batchGrads: Params = {
      w11: 0,
      w12: 0,
      b1: 0,
      w21: 0,
      w22: 0,
      b2: 0,
      v1: 0,
      v2: 0,
      bo: 0,
    };
    let sumLoss = 0;
    let correctCount = 0;
    const corners: BackpropCornerSnapshot[] = XOR_SAMPLES.map((s, i) => {
      const ev = evals[i];
      sumLoss += ev.loss;
      const predClass = ev.yhat >= 0.5 ? 1 : 0;
      const correct = predClass === s.y;
      if (correct) correctCount++;
      batchGrads.w11 += ev.grads.w11;
      batchGrads.w12 += ev.grads.w12;
      batchGrads.b1 += ev.grads.b1;
      batchGrads.w21 += ev.grads.w21;
      batchGrads.w22 += ev.grads.w22;
      batchGrads.b2 += ev.grads.b2;
      batchGrads.v1 += ev.grads.v1;
      batchGrads.v2 += ev.grads.v2;
      batchGrads.bo += ev.grads.bo;
      return {
        index: s.index,
        label: s.label,
        x1: s.x1,
        x2: s.x2,
        targetY: s.y,
        predictedY: ev.yhat,
        loss: ev.loss,
        correct,
      };
    });

    const batchLoss = sumLoss / XOR_SAMPLES.length;
    const batchAccuracy = correctCount / XOR_SAMPLES.length;
    const errorCount = XOR_SAMPLES.length - correctCount;
    const converged =
      this._mode === 'xor-batch'
        ? errorCount === 0 && batchLoss < 0.015
        : activeEval.loss < 0.005;

    const p = this.params;
    const useBatch = this._mode === 'xor-batch';
    const sg = activeEval.grads;

    const nodes: Record<BackpropNodeId, BackpropNodeSnapshot> = {
      x1: {
        id: 'x1',
        label: 'x₁',
        layer: 'input',
        preAct: activeSample.x1,
        bias: 0,
        value: activeSample.x1,
        localSlope: 1,
        upstreamGrad: activeEval.delta1 * p.w11 + activeEval.delta2 * p.w21,
        downstreamGrad: activeEval.delta1 * p.w11 + activeEval.delta2 * p.w21,
        saturated: false,
      },
      x2: {
        id: 'x2',
        label: 'x₂',
        layer: 'input',
        preAct: activeSample.x2,
        bias: 0,
        value: activeSample.x2,
        localSlope: 1,
        upstreamGrad: activeEval.delta1 * p.w12 + activeEval.delta2 * p.w22,
        downstreamGrad: activeEval.delta1 * p.w12 + activeEval.delta2 * p.w22,
        saturated: false,
      },
      h1: {
        id: 'h1',
        label: 'h₁',
        layer: 'hidden',
        preAct: activeEval.z1,
        bias: p.b1 + this._saturationDrive,
        value: activeEval.h1,
        localSlope: activeEval.dh1,
        upstreamGrad: activeEval.dL_dh1,
        downstreamGrad: activeEval.delta1,
        saturated: activeEval.h1Saturated,
      },
      h2: {
        id: 'h2',
        label: 'h₂',
        layer: 'hidden',
        preAct: activeEval.z2,
        bias: p.b2,
        value: activeEval.h2,
        localSlope: activeEval.dh2,
        upstreamGrad: activeEval.dL_dh2,
        downstreamGrad: activeEval.delta2,
        saturated: activeEval.h2Saturated,
      },
      yhat: {
        id: 'yhat',
        label: 'ŷ',
        layer: 'output',
        preAct: activeEval.zOut,
        bias: p.bo,
        value: activeEval.yhat,
        localSlope: activeEval.dOut,
        upstreamGrad: activeEval.dL_dyhat,
        downstreamGrad: activeEval.deltaOut,
        saturated: activeEval.dOut < 0.05,
      },
      loss: {
        id: 'loss',
        label: 'L',
        layer: 'loss',
        preAct: activeEval.loss,
        bias: 0,
        value: activeEval.loss,
        localSlope: 1,
        upstreamGrad: 1,
        downstreamGrad: activeEval.dL_dyhat,
        saturated: false,
      },
    };

    const mkEdge = (
      id: BackpropEdgeId,
      label: string,
      from: BackpropNodeId,
      to: BackpropNodeId,
      upstreamGrad: number,
    ): BackpropEdgeSnapshot => {
      const weight = p[id];
      const fromVal = nodes[from].value;
      const singleGrad = sg[id];
      const batchGrad = batchGrads[id];
      return {
        id,
        label,
        from,
        to,
        weight,
        forwardSignal: weight * fromVal,
        localSlope: fromVal,
        upstreamGrad,
        singleGrad,
        batchGrad,
        grad: useBatch ? batchGrad : singleGrad,
      };
    };

    const edges: Record<BackpropEdgeId, BackpropEdgeSnapshot> = {
      w11: mkEdge('w11', 'w₁₁', 'x1', 'h1', activeEval.delta1),
      w12: mkEdge('w12', 'w₁₂', 'x2', 'h1', activeEval.delta1),
      w21: mkEdge('w21', 'w₂₁', 'x1', 'h2', activeEval.delta2),
      w22: mkEdge('w22', 'w₂₂', 'x2', 'h2', activeEval.delta2),
      v1: mkEdge('v1', 'v₁', 'h1', 'yhat', activeEval.deltaOut),
      v2: mkEdge('v2', 'v₂', 'h2', 'yhat', activeEval.deltaOut),
    };

    let maxAbsGrad = 1e-4;
    for (const id of Object.keys(edges) as BackpropEdgeId[]) {
      maxAbsGrad = Math.max(maxAbsGrad, Math.abs(edges[id].grad));
    }

    return {
      mode: this._mode,
      step: this._step,
      activation: this._activation,
      passMode: this._passMode,
      selectedSample: this._selectedSample,
      saturationDrive: this._saturationDrive,
      learningRate: this.learningRate,
      loss: activeEval.loss,
      batchLoss,
      batchAccuracy,
      errorCount,
      converged,
      nodes,
      edges,
      biases: { b1: p.b1, b2: p.b2, bo: p.bo },
      biasGrads: {
        b1: useBatch ? batchGrads.b1 : sg.b1,
        b2: useBatch ? batchGrads.b2 : sg.b2,
        bo: useBatch ? batchGrads.bo : sg.bo,
      },
      corners,
      maxAbsGrad,
      h1Saturated: activeEval.h1Saturated,
    };
  }

  private computeActiveGrads(): Params {
    if (this._mode === 'single-sample') {
      const s = XOR_SAMPLES[this._selectedSample];
      return evalSample(this.params, s.x1, s.x2, s.y, this._activation, this._saturationDrive)
        .grads;
    }
    const total: Params = {
      w11: 0,
      w12: 0,
      b1: 0,
      w21: 0,
      w22: 0,
      b2: 0,
      v1: 0,
      v2: 0,
      bo: 0,
    };
    for (const s of XOR_SAMPLES) {
      const g = evalSample(this.params, s.x1, s.x2, s.y, this._activation, this._saturationDrive)
        .grads;
      total.w11 += g.w11;
      total.w12 += g.w12;
      total.b1 += g.b1;
      total.w21 += g.w21;
      total.w22 += g.w22;
      total.b2 += g.b2;
      total.v1 += g.v1;
      total.v2 += g.v2;
      total.bo += g.bo;
    }
    return total;
  }

  private computeObjectiveLoss(): number {
    if (this._mode === 'single-sample') {
      const s = XOR_SAMPLES[this._selectedSample];
      return evalSample(this.params, s.x1, s.x2, s.y, this._activation, this._saturationDrive).loss;
    }
    let total = 0;
    for (const s of XOR_SAMPLES) {
      total += evalSample(this.params, s.x1, s.x2, s.y, this._activation, this._saturationDrive)
        .loss;
    }
    return total;
  }
}

function fmt(n: number): string {
  const clean = Math.abs(n) < 0.0005 ? 0 : n;
  return clean >= 0 ? `+${clean.toFixed(3)}` : clean.toFixed(3);
}

/**
 * Formats a concise multi-line chain-rule popup readout for any inspected 3D node or edge ID.
 */
export function formatBackpropInspectPopup(
  inspectId: string,
  payload: BackpropPayload,
): { heading: string; body: string; sceneKey: string } | null {
  const sample = XOR_SAMPLES[payload.selectedSample];
  if (inspectId.startsWith('node:')) {
    const id = inspectId.slice(5) as BackpropNodeId;
    const node = payload.nodes[id];
    if (!node) return null;

    if (id === 'x1' || id === 'x2') {
      return {
        heading: `INPUT ${node.label} · CORNER ${sample.label}`,
        body: [
          `Forward value: ${node.value.toFixed(0)}`,
          `Upstream blame (∂L/∂${node.label}): ${fmt(node.upstreamGrad)}`,
          `Inputs are fixed data, so no weight update runs here.`,
        ].join('\n'),
        sceneKey: inspectId,
      };
    }

    if (id === 'h1' || id === 'h2') {
      const actLabel = payload.activation === 'tanh' ? 'tanh' : 'ReLU';
      const status = node.saturated
        ? payload.activation === 'tanh'
          ? '⚠ SATURATED (slope ≈ 0 blocks blame!)'
          : '⚠ DEAD RELU (slope = 0 stops blame!)'
        : 'ACTIVE (blame flows through)';
      return {
        heading: `HIDDEN ${node.label} · ${actLabel.toUpperCase()}`,
        body: [
          `Forward: z=${fmt(node.preAct)} → ${node.label}=${fmt(node.value)}`,
          `Local slope (${actLabel}′): ${node.localSlope.toFixed(3)}`,
          `Upstream blame (∂L/∂${node.label}): ${fmt(node.upstreamGrad)}`,
          `Chain rule (∂L/∂z): ${fmt(node.upstreamGrad)} × ${node.localSlope.toFixed(3)} = ${fmt(node.downstreamGrad)}`,
          status,
        ].join('\n'),
        sceneKey: inspectId,
      };
    }

    if (id === 'yhat') {
      return {
        heading: `OUTPUT ŷ · SIGMOID`,
        body: [
          `Forward: z=${fmt(node.preAct)} → ŷ=${node.value.toFixed(3)} (target ${sample.y})`,
          `Local slope (σ′): ${node.localSlope.toFixed(3)}`,
          `Upstream blame (∂L/∂ŷ): ${fmt(node.upstreamGrad)}`,
          `Chain rule (∂L/∂z): ${fmt(node.upstreamGrad)} × ${node.localSlope.toFixed(3)} = ${fmt(node.downstreamGrad)}`,
        ].join('\n'),
        sceneKey: inspectId,
      };
    }

    if (id === 'loss') {
      return {
        heading: `LOSS L = ½(ŷ − y)²`,
        body: [
          `Corner ${sample.label}: L = ${node.value.toFixed(4)}`,
          `Batch mean (4 corners): ${payload.batchLoss.toFixed(4)}`,
          `Initial blame (∂L/∂ŷ = ŷ − y): ${fmt(node.downstreamGrad)}`,
        ].join('\n'),
        sceneKey: inspectId,
      };
    }
  }

  if (inspectId.startsWith('edge:')) {
    const id = inspectId.slice(5) as BackpropEdgeId;
    const edge = payload.edges[id];
    if (!edge) return null;
    const fromNode = payload.nodes[edge.from];
    const toNode = payload.nodes[edge.to];
    const gradLine =
      payload.mode === 'xor-batch'
        ? `Corner ∂L/∂${edge.label}: ${fmt(edge.upstreamGrad)} × ${edge.localSlope.toFixed(3)} = ${fmt(edge.singleGrad)}\nBatch sum (4 corners): ${fmt(edge.batchGrad)}`
        : `Chain rule (∂L/∂${edge.label}): ${fmt(edge.upstreamGrad)} × ${edge.localSlope.toFixed(3)} = ${fmt(edge.singleGrad)}`;
    return {
      heading: `WEIGHT ${edge.label} (${fromNode.label} → ${toNode.label})`,
      body: [
        `Weight: ${fmt(edge.weight)}  ·  Forward signal: ${fmt(edge.forwardSignal)}`,
        `Local slope (∂z/∂${edge.label} = ${fromNode.label}): ${edge.localSlope.toFixed(3)}`,
        `Upstream blame (∂L/∂z_${toNode.label}): ${fmt(edge.upstreamGrad)}`,
        gradLine,
      ].join('\n'),
      sceneKey: inspectId,
    };
  }

  return null;
}
