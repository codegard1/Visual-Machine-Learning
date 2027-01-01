import type { BackpropPassMode, DeepActivation, FoldActivation } from '../types';

export type BackpropMode = 'single-sample' | 'xor-batch' | 'deep-chain';

export const XOR_GRID_RES = 13;
export const XOR_GRID_MIN = -0.2;
export const XOR_GRID_MAX = 1.2;
export const DEEP_LAYER_COUNT = 6;
/** Most steps one deep-chain run takes before it stops. */
export const DEEP_STEP_BUDGET = 1500;
/** The deep chain counts as trained while its loss is under this. */
export const DEEP_SOLVED_LOSS = 0.015;
/**
 * Past this loss a deep run is a runaway and stops. Measured over all 96 settings of the chain: the runs that
 * come back peak at 15,927 or less, and the four that pass this never return below it.
 */
export const DEEP_RUNAWAY_LOSS = 1e6;
/** Under this gradient size a step moves no weight by anything a reader could see. */
export const DEEP_NO_GRADIENT = 1e-6;
/** Towers turn amber past this activation size. */
export const DEEP_LARGE_ACTIVATION = 15;

export interface XorHingeLine {
  readonly id: 'h1' | 'h2';
  readonly x1: number;
  readonly y1: number;
  readonly x2: number;
  readonly y2: number;
  readonly saturated: boolean;
}

export interface DeepLayerSnapshot {
  readonly index: number;
  readonly label: string;
  readonly actNorm: number;
  readonly actBlowup: boolean;
  readonly meanLocalSlope: number;
  readonly upstreamGradNorm: number;
  readonly weightGradNorm: number;
  readonly effectiveWeightGradNorm: number;
  readonly status: 'frozen' | 'healthy' | 'exploding';
}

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
  /** Coupled 2D XOR probability grid (`XOR_GRID_RES^2` row-major over `[XOR_GRID_MIN, XOR_GRID_MAX]^2`). */
  readonly xorGridRes: number;
  readonly xorGridProbs: Float32Array;
  readonly xorHingeLines: readonly XorHingeLine[];
  /** Deep 6-layer chain state & gradient skyline (`'deep-chain'` mode). */
  readonly deepActivation: DeepActivation;
  readonly deepWeightScale: number;
  readonly skipConnections: boolean;
  readonly layerNorm: boolean;
  readonly clipGradients: boolean;
  readonly deepLoss: number;
  /** Loss before the first step of this run. */
  readonly deepStartLoss: number;
  /** Highest loss this run has reached, and the step it was reached on. */
  readonly deepPeakLoss: number;
  readonly deepPeakStep: number;
  /** The loss passed `DEEP_RUNAWAY_LOSS` or stopped being a number, and the step it did so on. */
  readonly deepRanAway: boolean;
  readonly deepRanAwayStep: number | null;
  /** The loss is under `DEEP_SOLVED_LOSS` now. */
  readonly deepConverged: boolean;
  /** First step of the current unbroken stay under `DEEP_SOLVED_LOSS`. */
  readonly deepSolvedSince: number | null;
  /** No weight has a gradient left, so no step can change anything. */
  readonly deepNoGradient: boolean;
  readonly deepStepBudget: number;
  /** The run has nothing more to show: trained, ran away, out of gradient or out of steps. */
  readonly deepFinished: boolean;
  readonly deepGlobalGradNorm: number;
  readonly deepClipScale: number;
  /** `‖∂L/∂a‖` at Layer 1 divided by the same at Layer 6. */
  readonly deepGradRatio: number;
  /** `deepGradRatio` for these same weights with the +x rails off. */
  readonly deepGradRatioNoSkip: number;
  readonly deepLayers: readonly DeepLayerSnapshot[];
}

export interface BackpropConfigureOptions {
  readonly mode?: BackpropMode;
  readonly activation?: FoldActivation;
  readonly selectedSample?: number;
  readonly passMode?: BackpropPassMode;
  readonly saturationDrive?: number;
  readonly deepActivation?: DeepActivation;
  readonly deepWeightScale?: number;
  readonly skipConnections?: boolean;
  readonly layerNorm?: boolean;
  readonly clipGradients?: boolean;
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

const DEEP_SAMPLES: readonly { readonly x: readonly [number, number]; readonly y: number }[] = [
  { x: [-0.8, -0.6], y: -0.6 },
  { x: [-0.7, 0.8], y: 0.7 },
  { x: [0.8, -0.7], y: 0.7 },
  { x: [0.7, 0.8], y: -0.6 },
];
const DEEP_ANGLES: readonly number[] = [0.45, -0.62, 0.53, -0.48, 0.58, -0.41];
const DEEP_LR = 0.12;
const DEEP_WEIGHT_CLAMP = 50;

interface DeepParams {
  W: number[][][];
  b: number[][];
  v: [number, number];
  bo: number;
}

interface DeepEvalResult {
  loss: number;
  gW: number[][][];
  gb: number[][];
  gv: [number, number];
  gbo: number;
  globalGradNorm: number;
  clipScale: number;
  layers: DeepLayerSnapshot[];
}

function createDeepParams(scale: number): DeepParams {
  const W = DEEP_ANGLES.map((th) => {
    const c = Math.cos(th) * scale;
    const s = Math.sin(th) * scale;
    return [
      [c, -s],
      [s, c],
    ];
  });
  const b = DEEP_ANGLES.map(() => [0.22, 0.21]);
  return { W, b, v: [0.7, -0.7], bo: 0 };
}

function evalDeepAct(z: number, kind: DeepActivation): readonly [number, number] {
  if (kind === 'sigmoid') {
    const s = sigmoid(z);
    return [s, s * (1 - s)];
  }
  if (kind === 'tanh') {
    const t = Math.tanh(z);
    return [t, 1 - t * t];
  }
  return z > 0 ? [z, 1] : [0, 0];
}

function rmsNormFwd(
  x0: number,
  x1: number,
  eps = 1e-4,
): { y0: number; y1: number; r: number } {
  const r = Math.sqrt(0.5 * (x0 * x0 + x1 * x1) + eps);
  return { y0: x0 / r, y1: x1 / r, r };
}

function rmsNormBwd(
  g0: number,
  g1: number,
  y0: number,
  y1: number,
  r: number,
): readonly [number, number] {
  const dot = 0.5 * (y0 * g0 + y1 * g1);
  return [(g0 - y0 * dot) / r, (g1 - y1 * dot) / r];
}

function evalDeepNetwork(
  p: DeepParams,
  kind: DeepActivation,
  skipConnections: boolean,
  clipGradients: boolean,
  layerNorm: boolean,
): DeepEvalResult {
  const gW = Array.from({ length: DEEP_LAYER_COUNT }, () => [
    [0, 0],
    [0, 0],
  ]);
  const gb = Array.from({ length: DEEP_LAYER_COUNT }, () => [0, 0]);
  const gv: [number, number] = [0, 0];
  let gbo = 0;
  let sumLoss = 0;

  const actSq = new Float64Array(DEEP_LAYER_COUNT);
  const slopeSum = new Float64Array(DEEP_LAYER_COUNT);
  const upSq = new Float64Array(DEEP_LAYER_COUNT);

  const n = DEEP_SAMPLES.length;
  for (const s of DEEP_SAMPLES) {
    const a: [number, number][] = [[s.x[0], s.x[1]]];
    const normed: { y0: number; y1: number; r: number }[] = [];
    const dfs: [number, number][] = [];
    for (let l = 0; l < DEEP_LAYER_COUNT; l++) {
      const prev = a[l];
      const rn = layerNorm ? rmsNormFwd(prev[0], prev[1]) : { y0: prev[0], y1: prev[1], r: 1 };
      normed.push(rn);
      const W = p.W[l];
      const z0 = W[0][0] * rn.y0 + W[0][1] * rn.y1 + p.b[l][0];
      const z1 = W[1][0] * rn.y0 + W[1][1] * rn.y1 + p.b[l][1];
      const [f0, df0] = evalDeepAct(z0, kind);
      const [f1, df1] = evalDeepAct(z1, kind);
      const next: [number, number] = skipConnections ? [prev[0] + f0, prev[1] + f1] : [f0, f1];
      a.push(next);
      dfs.push([df0, df1]);
      actSq[l] += next[0] * next[0] + next[1] * next[1];
      slopeSum[l] += 0.5 * (df0 + df1);
    }

    const last = a[DEEP_LAYER_COUNT];
    const yhat = p.v[0] * last[0] + p.v[1] * last[1] + p.bo;
    const diff = yhat - s.y;
    sumLoss += 0.5 * diff * diff;

    gv[0] += diff * last[0];
    gv[1] += diff * last[1];
    gbo += diff;

    let da0 = diff * p.v[0];
    let da1 = diff * p.v[1];
    for (let l = DEEP_LAYER_COUNT - 1; l >= 0; l--) {
      upSq[l] += da0 * da0 + da1 * da1;
      const [df0, df1] = dfs[l];
      const dz0 = da0 * df0;
      const dz1 = da1 * df1;
      const rn = normed[l];
      gW[l][0][0] += dz0 * rn.y0;
      gW[l][0][1] += dz0 * rn.y1;
      gW[l][1][0] += dz1 * rn.y0;
      gW[l][1][1] += dz1 * rn.y1;
      gb[l][0] += dz0;
      gb[l][1] += dz1;
      const W = p.W[l];
      let dIn0 = W[0][0] * dz0 + W[1][0] * dz1;
      let dIn1 = W[0][1] * dz0 + W[1][1] * dz1;
      if (layerNorm) {
        [dIn0, dIn1] = rmsNormBwd(dIn0, dIn1, rn.y0, rn.y1, rn.r);
      }
      da0 = dIn0 + (skipConnections ? da0 : 0);
      da1 = dIn1 + (skipConnections ? da1 : 0);
    }
  }

  let globalSq = 0;
  for (let l = 0; l < DEEP_LAYER_COUNT; l++) {
    for (let r = 0; r < 2; r++) {
      gb[l][r] /= n;
      globalSq += gb[l][r] * gb[l][r];
      for (let c = 0; c < 2; c++) {
        gW[l][r][c] /= n;
        globalSq += gW[l][r][c] * gW[l][r][c];
      }
    }
  }
  gv[0] /= n;
  gv[1] /= n;
  gbo /= n;
  globalSq += gv[0] * gv[0] + gv[1] * gv[1] + gbo * gbo;

  const globalGradNorm = Math.sqrt(globalSq);
  const clipScale =
    clipGradients && Number.isFinite(globalGradNorm) && globalGradNorm > 1.0
      ? 1.0 / globalGradNorm
      : 1.0;

  const layers: DeepLayerSnapshot[] = [];
  for (let l = 0; l < DEEP_LAYER_COUNT; l++) {
    const wSq =
      gW[l][0][0] * gW[l][0][0] +
      gW[l][0][1] * gW[l][0][1] +
      gW[l][1][0] * gW[l][1][0] +
      gW[l][1][1] * gW[l][1][1];
    const weightGradNorm = Math.sqrt(wSq);
    const upstreamGradNorm = Math.sqrt(upSq[l] / n);
    const status: DeepLayerSnapshot['status'] =
      weightGradNorm < 0.008
        ? 'frozen'
        : weightGradNorm > 2.5 || upstreamGradNorm > 4.0
          ? 'exploding'
          : 'healthy';
    const actNorm = Math.sqrt(actSq[l] / n);
    layers.push({
      index: l + 1,
      label: `L${l + 1}`,
      actNorm,
      actBlowup: actNorm > DEEP_LARGE_ACTIVATION,
      meanLocalSlope: slopeSum[l] / n,
      upstreamGradNorm,
      weightGradNorm,
      effectiveWeightGradNorm: weightGradNorm * clipScale,
      status,
    });
  }

  return {
    loss: sumLoss / n,
    gW,
    gb,
    gv,
    gbo,
    globalGradNorm,
    clipScale,
    layers,
  };
}

function clipLineToBox(
  w1: number,
  w2: number,
  b: number,
  minV: number,
  maxV: number,
): readonly [number, number, number, number] | null {
  const pts: [number, number][] = [];
  const addIfUnique = (x: number, y: number): void => {
    if (x < minV - 1e-6 || x > maxV + 1e-6 || y < minV - 1e-6 || y > maxV + 1e-6) return;
    const cx = clamp(x, minV, maxV);
    const cy = clamp(y, minV, maxV);
    if (pts.some((p) => Math.hypot(p[0] - cx, p[1] - cy) < 1e-4)) return;
    pts.push([cx, cy]);
  };
  if (Math.abs(w2) > 1e-6) {
    addIfUnique(minV, -(w1 * minV + b) / w2);
    addIfUnique(maxV, -(w1 * maxV + b) / w2);
  }
  if (Math.abs(w1) > 1e-6) {
    addIfUnique(-(w2 * minV + b) / w1, minV);
    addIfUnique(-(w2 * maxV + b) / w1, maxV);
  }
  if (pts.length < 2) return null;
  return [pts[0][0], pts[0][1], pts[1][0], pts[1][1]];
}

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

  private _deepActivation: DeepActivation = 'sigmoid';
  private _deepWeightScale = 1.0;
  private _skipConnections = false;
  private _layerNorm = false;
  private _clipGradients = false;
  private deepParams: DeepParams = createDeepParams(1.0);
  private _deepStartLoss = 0;
  private _deepPeakLoss = 0;
  private _deepPeakStep = 0;
  private _deepRanAwayStep: number | null = null;
  private _deepSolvedSince: number | null = null;

  constructor() {
    this.restartDeepRun();
  }

  /** Fresh deep weights at step 0, with the run's record cleared. */
  private restartDeepRun(): void {
    this.deepParams = createDeepParams(this._deepWeightScale);
    this._step = 0;
    const start = this.evalDeep().loss;
    this._deepStartLoss = start;
    this._deepPeakLoss = start;
    this._deepPeakStep = 0;
    this._deepRanAwayStep = null;
    this._deepSolvedSince = null;
  }

  private evalDeep(skipConnections = this._skipConnections): DeepEvalResult {
    return evalDeepNetwork(
      this.deepParams,
      this._deepActivation,
      skipConnections,
      this._clipGradients,
      this._layerNorm,
    );
  }

  /**
   * A deep run that trained, ran away or used its steps takes no more. The shell takes several steps
   * a frame before it asks whether to halt, so the stop has to be here for the step counter to end on
   * the step the run ended at.
   */
  private deepRunStopped(): boolean {
    return this._deepRanAwayStep !== null || this._deepSolvedSince !== null || this._step >= DEEP_STEP_BUDGET;
  }

  private recordDeepLoss(loss: number): void {
    const finite = Number.isFinite(loss);
    if (!finite || loss > DEEP_RUNAWAY_LOSS) this._deepRanAwayStep ??= this._step;
    if (finite && loss > this._deepPeakLoss) {
      this._deepPeakLoss = loss;
      this._deepPeakStep = this._step;
    }
    this._deepSolvedSince = finite && loss < DEEP_SOLVED_LOSS ? (this._deepSolvedSince ?? this._step) : null;
  }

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

  get deepActivation(): DeepActivation {
    return this._deepActivation;
  }

  get deepWeightScale(): number {
    return this._deepWeightScale;
  }

  get skipConnections(): boolean {
    return this._skipConnections;
  }

  get layerNorm(): boolean {
    return this._layerNorm;
  }

  get clipGradients(): boolean {
    return this._clipGradients;
  }

  get learningRate(): number {
    if (this._mode === 'deep-chain') return DEEP_LR;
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
    let wiringChanged = false;
    if (opts.deepActivation !== undefined) {
      wiringChanged ||= opts.deepActivation !== this._deepActivation;
      this._deepActivation = opts.deepActivation;
    }
    let scaleChanged = false;
    if (opts.deepWeightScale !== undefined) {
      const next = clamp(opts.deepWeightScale, 0.25, 2.0);
      scaleChanged = Math.abs(next - this._deepWeightScale) > 1e-6;
      this._deepWeightScale = next;
    }
    if (opts.skipConnections !== undefined) {
      wiringChanged ||= opts.skipConnections !== this._skipConnections;
      this._skipConnections = opts.skipConnections;
    }
    if (opts.layerNorm !== undefined) {
      wiringChanged ||= opts.layerNorm !== this._layerNorm;
      this._layerNorm = opts.layerNorm;
    }
    if (opts.clipGradients !== undefined) {
      this._clipGradients = opts.clipGradients;
    }
    if (opts.resetWeights || scaleChanged) {
      this.params = { ...INITIAL_PARAMS };
      this.restartDeepRun();
    } else if (wiringChanged) {
      this.restartDeepRun();
    }
  }

  setDeepActivation(act: DeepActivation): void {
    this._deepActivation = act;
    this.restartDeepRun();
  }

  setDeepWeightScale(scale: number): void {
    if (!Number.isFinite(scale)) return;
    this._deepWeightScale = clamp(scale, 0.25, 2.0);
    this.restartDeepRun();
  }

  setSkipConnections(enabled: boolean): void {
    this._skipConnections = enabled;
    this.restartDeepRun();
  }

  setLayerNorm(enabled: boolean): void {
    this._layerNorm = enabled;
    this.restartDeepRun();
  }

  setClipGradients(enabled: boolean): void {
    this._clipGradients = enabled;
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
    this.restartDeepRun();
  }

  trainStep(): void {
    if (this._mode === 'deep-chain') {
      if (this.deepRunStopped()) return;
      const res = this.evalDeep();
      if (!Number.isFinite(res.globalGradNorm)) {
        this._step++;
        this.recordDeepLoss(Number.NaN);
        return;
      }
      const scale = DEEP_LR * res.clipScale;
      for (let l = 0; l < DEEP_LAYER_COUNT; l++) {
        for (let r = 0; r < 2; r++) {
          this.deepParams.b[l][r] = clamp(
            this.deepParams.b[l][r] - scale * res.gb[l][r],
            -DEEP_WEIGHT_CLAMP,
            DEEP_WEIGHT_CLAMP,
          );
          for (let c = 0; c < 2; c++) {
            this.deepParams.W[l][r][c] = clamp(
              this.deepParams.W[l][r][c] - scale * res.gW[l][r][c],
              -DEEP_WEIGHT_CLAMP,
              DEEP_WEIGHT_CLAMP,
            );
          }
        }
      }
      this.deepParams.v[0] = clamp(
        this.deepParams.v[0] - scale * res.gv[0],
        -DEEP_WEIGHT_CLAMP,
        DEEP_WEIGHT_CLAMP,
      );
      this.deepParams.v[1] = clamp(
        this.deepParams.v[1] - scale * res.gv[1],
        -DEEP_WEIGHT_CLAMP,
        DEEP_WEIGHT_CLAMP,
      );
      this.deepParams.bo = clamp(
        this.deepParams.bo - scale * res.gbo,
        -DEEP_WEIGHT_CLAMP,
        DEEP_WEIGHT_CLAMP,
      );
      this._step++;
      this.recordDeepLoss(this.evalDeep().loss);
      return;
    }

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

  /** Analytic unclipped mean gradient `∂L/∂W[l][row][col]` for unit-test verification. */
  getDeepWeightGrad(layerIdx0Based: number, row: 0 | 1, col: 0 | 1): number {
    return evalDeepNetwork(
      this.deepParams,
      this._deepActivation,
      this._skipConnections,
      false,
      this._layerNorm,
    ).gW[layerIdx0Based][row][col];
  }

  /** Central finite-difference derivative of mean deep loss w.r.t. `W[l][row][col]`. */
  computeDeepNumericGrad(layerIdx0Based: number, row: 0 | 1, col: 0 | 1, eps = 1e-5): number {
    const base = this.deepParams.W[layerIdx0Based][row][col];
    this.deepParams.W[layerIdx0Based][row][col] = base + eps;
    const plus = evalDeepNetwork(
      this.deepParams,
      this._deepActivation,
      this._skipConnections,
      false,
      this._layerNorm,
    ).loss;
    this.deepParams.W[layerIdx0Based][row][col] = base - eps;
    const minus = evalDeepNetwork(
      this.deepParams,
      this._deepActivation,
      this._skipConnections,
      false,
      this._layerNorm,
    ).loss;
    this.deepParams.W[layerIdx0Based][row][col] = base;
    return (plus - minus) / (2 * eps);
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

    // Coupled 2D XOR decision plate grid & hidden crease lines
    const xorGridProbs = new Float32Array(XOR_GRID_RES * XOR_GRID_RES);
    const span = XOR_GRID_MAX - XOR_GRID_MIN;
    for (let row = 0; row < XOR_GRID_RES; row++) {
      const x2 = XOR_GRID_MIN + (row / (XOR_GRID_RES - 1)) * span;
      for (let col = 0; col < XOR_GRID_RES; col++) {
        const x1 = XOR_GRID_MIN + (col / (XOR_GRID_RES - 1)) * span;
        xorGridProbs[row * XOR_GRID_RES + col] = evalSample(
          p,
          x1,
          x2,
          0,
          this._activation,
          this._saturationDrive,
        ).yhat;
      }
    }
    const xorHingeLines: XorHingeLine[] = [];
    const h1Seg = clipLineToBox(p.w11, p.w12, p.b1 + this._saturationDrive, XOR_GRID_MIN, XOR_GRID_MAX);
    if (h1Seg) {
      xorHingeLines.push({
        id: 'h1',
        x1: h1Seg[0],
        y1: h1Seg[1],
        x2: h1Seg[2],
        y2: h1Seg[3],
        saturated: activeEval.h1Saturated,
      });
    }
    const h2Seg = clipLineToBox(p.w21, p.w22, p.b2, XOR_GRID_MIN, XOR_GRID_MAX);
    if (h2Seg) {
      xorHingeLines.push({
        id: 'h2',
        x1: h2Seg[0],
        y1: h2Seg[1],
        x2: h2Seg[2],
        y2: h2Seg[3],
        saturated: activeEval.h2Saturated,
      });
    }

    const deepEval = this.evalDeep();
    const gradRatio = (layers: readonly DeepLayerSnapshot[]): number =>
      layers[0].upstreamGradNorm / Math.max(1e-9, layers[DEEP_LAYER_COUNT - 1].upstreamGradNorm);
    const deepGradRatio = gradRatio(deepEval.layers);
    const deepGradRatioNoSkip = this._skipConnections ? gradRatio(this.evalDeep(false).layers) : deepGradRatio;
    const deepRanAway = this._deepRanAwayStep !== null;
    const deepConverged = !deepRanAway && Number.isFinite(deepEval.loss) && deepEval.loss < DEEP_SOLVED_LOSS;
    const deepNoGradient =
      !deepRanAway && Number.isFinite(deepEval.globalGradNorm) && deepEval.globalGradNorm < DEEP_NO_GRADIENT;
    const deepFinished = deepRanAway || deepConverged || deepNoGradient || this._step >= DEEP_STEP_BUDGET;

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
      converged: this._mode === 'deep-chain' ? deepConverged : converged,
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
      xorGridRes: XOR_GRID_RES,
      xorGridProbs,
      xorHingeLines,
      deepActivation: this._deepActivation,
      deepWeightScale: this._deepWeightScale,
      skipConnections: this._skipConnections,
      layerNorm: this._layerNorm,
      clipGradients: this._clipGradients,
      deepLoss: deepEval.loss,
      deepStartLoss: this._deepStartLoss,
      deepPeakLoss: this._deepPeakLoss,
      deepPeakStep: this._deepPeakStep,
      deepRanAway,
      deepRanAwayStep: this._deepRanAwayStep,
      deepConverged,
      deepSolvedSince: this._deepSolvedSince,
      deepNoGradient,
      deepStepBudget: DEEP_STEP_BUDGET,
      deepFinished,
      deepGlobalGradNorm: deepEval.globalGradNorm,
      deepClipScale: deepEval.clipScale,
      deepGradRatio,
      deepGradRatioNoSkip,
      deepLayers: deepEval.layers,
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
        : `Chain rule (∂L/∂${edge.label}): ${fmt(edge.upstreamGrad)} × ${edge.localSlope.toFixed(3)} = ${fmt(edge.singleGrad)}\nNext STEP (η=${payload.learningRate.toFixed(2)}): ${fmt(edge.weight)} − ${payload.learningRate.toFixed(2)}×(${fmt(edge.grad)}) = ${fmt(edge.weight - payload.learningRate * edge.grad)}`;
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

  if (inspectId.startsWith('corner:')) {
    const idx = Number(inspectId.slice(7));
    const c = payload.corners[idx];
    if (!c) return null;
    return {
      heading: `XOR CORNER ${c.label}`,
      body: [
        `Prediction ŷ: ${c.predictedY.toFixed(3)}  (target ${c.targetY})`,
        `Corner loss L: ${c.loss.toFixed(4)}`,
        c.correct ? '✓ SOLVED — click to trace this corner' : '✗ MISCLASSIFIED — click to trace this corner',
      ].join('\n'),
      sceneKey: inspectId,
    };
  }

  if (inspectId === 'scope:f1') {
    const h1 = payload.nodes.h1;
    const actLabel = payload.activation === 'tanh' ? 'tanh' : 'ReLU';
    return {
      heading: `ACTIVATION SCOPE · ${actLabel}(z₁) & TANGENT`,
      body: [
        `Input z₁ = ${fmt(h1.preAct)} → ${actLabel}(z₁) = ${fmt(h1.value)}`,
        `Tangent tilt (${actLabel}′) = ${h1.localSlope.toFixed(3)}`,
        `Upstream blame ∂L/∂h₁ = ${fmt(h1.upstreamGrad)}`,
        `Passed to weights: ${fmt(h1.upstreamGrad)} × ${h1.localSlope.toFixed(3)} = ${fmt(h1.downstreamGrad)}`,
      ].join('\n'),
      sceneKey: 'scope:f1',
    };
  }

  if (inspectId.startsWith('deep:L')) {
    const idx = Number(inspectId.slice(6)) - 1;
    const layer = payload.deepLayers[idx];
    if (!layer) return null;
    const clipLine =
      payload.deepClipScale < 0.999
        ? `\nClipped ‖∂L/∂W‖: ${layer.effectiveWeightGradNorm.toFixed(4)} (scale ${payload.deepClipScale.toFixed(2)})`
        : '';
    const statusText =
      layer.status === 'frozen'
        ? '⚠ FROZEN (gradient vanished!)'
        : layer.status === 'exploding'
          ? '⚠ EXPLODING (gradient amplified!)'
          : 'HEALTHY (gradient flows cleanly)';
    return {
      heading: `DEEP LAYER ${layer.label} · ${payload.deepActivation.toUpperCase()}`,
      body: [
        `Forward norm ‖a${layer.index}‖: ${layer.actNorm.toFixed(3)}`,
        `Pre-Norm: ${payload.layerNorm ? 'ON (unit-RMS stabilized)' : 'OFF (raw activations)'}`,
        `Mean local slope f′: ${layer.meanLocalSlope.toFixed(3)}`,
        `Upstream blame ‖∂L/∂a${layer.index}‖: ${layer.upstreamGradNorm.toFixed(4)}`,
        `Weight grad ‖∂L/∂W${layer.index}‖: ${layer.weightGradNorm.toFixed(4)}${clipLine}`,
        statusText,
      ].join('\n'),
      sceneKey: inspectId,
    };
  }

  if (inspectId.startsWith('deep:skip')) {
    const idx = Number(inspectId.slice(9));
    const layer = payload.deepLayers[idx - 1];
    if (!layer) return null;
    return {
      heading: `RESIDUAL SKIP ARCH (+x) · L${idx}`,
      body: [
        `Forward: a${idx} = a${idx - 1} + F(a${idx - 1})`,
        `Backward Jacobian: 1 + ∂F/∂a${idx - 1}`,
        `The +1 identity highway carries blame straight past weak f′ slopes (${layer.meanLocalSlope.toFixed(3)}).`,
      ].join('\n'),
      sceneKey: inspectId,
    };
  }

  return null;
}
