import { Rng } from '../../model/rng';
import type {
  DecisionGridDescriptor,
  PointCloudPayload,
} from '../../telemetry/types';
import type { Chapter01Dataset, FoldActivation, HiddenUnitCount } from '../types';

export type EngineMode = 'perceptron' | 'mlp-fold';

/** Scale mapping 2D feature space `[-1.5, 1.5]` onto the CAD drafting floor `[-3.6, 3.6]`. */
export const FLOOR_WORLD_SCALE = 2.4;
export const FLOOR_POINT_Y = 0.08;
export const FOLD_GRID_RES = 25;
export const FLOOR_DECISION_RES = 37;
const FEATURE_EXTENT = 1.5;
const MIN_WEIGHT_NORM = 0.15;
const MAX_WEIGHT_NORM = 3.2;

export function featureToFloorXZ(x1: number, x2: number): readonly [number, number] {
  return [x1 * FLOOR_WORLD_SCALE, -x2 * FLOOR_WORLD_SCALE];
}

export function floorXZToFeature(worldX: number, worldZ: number): readonly [number, number] {
  return [worldX / FLOOR_WORLD_SCALE, -worldZ / FLOOR_WORLD_SCALE];
}

/** Mistake-driven Rosenblatt update telemetry for rendering the vector-addition triangle. */
export interface PerceptronMistakeTelemetry {
  readonly pointIndex: number;
  readonly pointWorldXZ: readonly [number, number];
  readonly anchorWorldXZ: readonly [number, number];
  readonly prevTipWorldXZ: readonly [number, number];
  readonly nextTipWorldXZ: readonly [number, number];
  readonly targetClass: number;
}

/** Clipped 2D segment on the CAD floor (`[xA, zA, xB, zB]`). */
export interface FloorLineSegment {
  readonly x1: number;
  readonly z1: number;
  readonly x2: number;
  readonly z2: number;
}

export interface SpaceFoldPayload extends PointCloudPayload {
  readonly kind: 'point-cloud';
  readonly step: number;
  readonly mode: EngineMode;
  readonly dataset: Chapter01Dataset;
  readonly activation: FoldActivation;
  readonly hiddenUnits: HiddenUnitCount;
  readonly accuracy: number;
  readonly loss: number;
  readonly errorCount: number;
  readonly totalCount: number;
  /** The fewest points any straight line leaves on the wrong side of this set: 0 when one line sorts it. */
  readonly bestLinearErrorCount: number;
  readonly converged: boolean;
  /** Flat 2D floor world coordinates `(N * 3)` at `y = FLOOR_POINT_Y`. */
  readonly positions2D: Float32Array;
  /** Folded 3D hidden-space world coordinates `(N * 3)`. Equals `positions2D` in perceptron mode. */
  readonly positions3D: Float32Array;
  readonly labels: Int32Array;
  readonly predictions: Int32Array;
  readonly highlighted: readonly number[];
  readonly pointLabels?: readonly string[];
  /** Flat 2D drafting mesh vertices `(gridRes * gridRes * 3)` on the CAD floor. */
  readonly grid2D: Float32Array;
  /** Folded 3D drafting mesh vertices `(gridRes * gridRes * 3)` in hidden space. */
  readonly grid3D: Float32Array;
  readonly gridResolution: number;
  /** Floor classification & confidence grid (`y = 0.025`). */
  readonly decisionGrid: DecisionGridDescriptor;
  /** Linear Perceptron floor handles & equation (present in `'perceptron'` mode). */
  readonly linearModel?: {
    readonly w1: number;
    readonly w2: number;
    readonly bias: number;
    readonly boundarySegment: FloorLineSegment | null;
    readonly anchorWorldXZ: readonly [number, number];
    readonly weightTipWorldXZ: readonly [number, number];
    readonly lastMistake: PerceptronMistakeTelemetry | null;
    readonly showXorDiagonals: boolean;
  };
  /** 3D output decision hyperplane `n · p + offset = 0` in world coordinates (`'mlp-fold'` mode). */
  readonly plane3D?: {
    readonly normal: readonly [number, number, number];
    readonly offset: number;
  };
  /** Hidden-unit 2D crease/hinge lines (`W1_j · x + b1_j = 0`) clipped to the floor square. */
  readonly hingeSegments: readonly FloorLineSegment[];
  /** Whether the 3D axes represent literal 3 neurons (`true`) or an output-aligned 3D slice (`false`). */
  readonly literalAxes: boolean;
}

export interface PerceptronFoldConfig {
  readonly seed?: number;
  readonly mode?: EngineMode;
  readonly dataset?: Chapter01Dataset;
  readonly activation?: FoldActivation;
  readonly hiddenUnits?: HiddenUnitCount;
}

/**
 * Unified deterministic simulation engine for Chapter 01:
 * - Act I & II (`mode: 'perceptron'`): Rosenblatt's discrete mistake-driven Perceptron + direct 60 FPS manual weight dragging.
 * - Act III & IV (`mode: 'mlp-fold'`): 2 -> {3, 9, 81} -> 1 space-folding neural network with exact 3D hidden geometry.
 */
export class PerceptronFoldEngine {
  #seed: number;
  #mode: EngineMode;
  #dataset: Chapter01Dataset;
  #activation: FoldActivation;
  #hiddenUnits: HiddenUnitCount;

  #features = new Float32Array(0);
  #labels = new Int32Array(0);
  #pointLabels: string[] | undefined;

  // Perceptron parameters
  #linW1 = -0.85;
  #linW2 = 0.55;
  #linBias = 0.15;
  #scanCursor = 0;
  #perceptronLr = 0.45;
  #lastMistake: PerceptronMistakeTelemetry | null = null;
  #bestLinearErrors = 0;

  // MLP 2 -> H -> 1 parameters
  #W1 = new Float32Array(0); // [H * 2]: row j has (w_{j,0}, w_{j,1})
  #b1 = new Float32Array(0); // [H]
  #w2 = new Float32Array(0); // [H]
  #b2 = 0;
  #adamM = new Float32Array(0);
  #adamV = new Float32Array(0);
  #mlpStep = 0;

  #step = 0;

  constructor(config: PerceptronFoldConfig = {}) {
    this.#seed = config.seed ?? 1958;
    this.#mode = config.mode ?? 'perceptron';
    this.#dataset = config.dataset ?? 'or';
    this.#activation = config.activation ?? 'tanh';
    this.#hiddenUnits = config.hiddenUnits ?? 3;
    this.rebuild();
  }

  get step(): number {
    return this.#step;
  }

  get mode(): EngineMode {
    return this.#mode;
  }

  get dataset(): Chapter01Dataset {
    return this.#dataset;
  }

  get activation(): FoldActivation {
    return this.#activation;
  }

  get hiddenUnits(): HiddenUnitCount {
    return this.#hiddenUnits;
  }

  configure(next: {
    readonly mode?: EngineMode;
    readonly dataset?: Chapter01Dataset;
    readonly activation?: FoldActivation;
    readonly hiddenUnits?: HiddenUnitCount;
    readonly seed?: number;
  }): void {
    const modeChanged = next.mode !== undefined && next.mode !== this.#mode;
    const dataChanged = next.dataset !== undefined && next.dataset !== this.#dataset;
    const actChanged = next.activation !== undefined && next.activation !== this.#activation;
    const unitsChanged = next.hiddenUnits !== undefined && next.hiddenUnits !== this.#hiddenUnits;
    const seedChanged = next.seed !== undefined && next.seed !== this.#seed;

    if (next.mode !== undefined) this.#mode = next.mode;
    if (next.dataset !== undefined) this.#dataset = next.dataset;
    if (next.activation !== undefined) this.#activation = next.activation;
    if (next.hiddenUnits !== undefined) this.#hiddenUnits = next.hiddenUnits;
    if (next.seed !== undefined) this.#seed = next.seed;

    if (modeChanged || dataChanged || actChanged || unitsChanged || seedChanged) {
      this.rebuild();
    }
  }

  reset(newSeed?: number): void {
    if (newSeed !== undefined) this.#seed = newSeed;
    this.rebuild();
  }

  /** Directly sets the 2D Perceptron parameters during live canvas handle dragging. */
  setLinearWeights(w1: number, w2: number, bias: number): void {
    if (!Number.isFinite(w1) || !Number.isFinite(w2) || !Number.isFinite(bias)) return;
    let nw1 = w1;
    let nw2 = w2;
    const norm = Math.hypot(nw1, nw2);
    if (norm < MIN_WEIGHT_NORM) {
      if (norm < 1e-6) {
        nw1 = MIN_WEIGHT_NORM;
        nw2 = 0;
      } else {
        const s = MIN_WEIGHT_NORM / norm;
        nw1 *= s;
        nw2 *= s;
      }
    } else if (norm > MAX_WEIGHT_NORM) {
      const s = MAX_WEIGHT_NORM / norm;
      nw1 *= s;
      nw2 *= s;
    }
    this.#linW1 = nw1;
    this.#linW2 = nw2;
    this.#linBias = Math.max(-4.5, Math.min(4.5, bias));
    this.#lastMistake = null;
  }

  getLinearWeights(): { readonly w1: number; readonly w2: number; readonly bias: number } {
    return { w1: this.#linW1, w2: this.#linW2, bias: this.#linBias };
  }

  trainStep(): void {
    if (this.#mode === 'perceptron') {
      this.stepPerceptron();
    } else {
      this.stepMlp();
    }
  }

  snapshot(): SpaceFoldPayload {
    if (this.#mode === 'perceptron') {
      return this.snapshotPerceptron();
    }
    return this.snapshotMlp();
  }

  private rebuild(): void {
    this.#step = 0;
    this.#mlpStep = 0;
    this.#scanCursor = 0;
    this.#lastMistake = null;

    const rng = new Rng(this.#seed);
    this.buildDataset(rng);

    if (this.#mode === 'perceptron') {
      this.initPerceptronWeights();
    } else {
      this.initMlpWeights(rng);
    }
  }

  private buildDataset(rng: Rng): void {
    this.buildPoints(rng);
    this.#bestLinearErrors = fewestLinearErrors(this.#features, this.#labels);
  }

  private buildPoints(rng: Rng): void {
    this.#pointLabels = undefined;

    if (this.#dataset === 'or' || this.#dataset === 'and' || this.#dataset === 'xor-corners') {
      const corners: readonly [number, number][] = [
        [-1, -1],
        [-1, 1],
        [1, -1],
        [1, 1],
      ];
      this.#features = new Float32Array(8);
      this.#labels = new Int32Array(4);
      const names: string[] = [];
      for (let i = 0; i < 4; i++) {
        const [cx, cy] = corners[i];
        this.#features[i * 2] = cx;
        this.#features[i * 2 + 1] = cy;
        // An input is −1 for off and +1 for on, the same numbers the cut's equation is written in.
        const b0 = cx > 0 ? 1 : 0;
        const b1 = cy > 0 ? 1 : 0;
        const y =
          this.#dataset === 'or'
            ? b0 | b1
            : this.#dataset === 'and'
              ? b0 & b1
              : b0 ^ b1;
        this.#labels[i] = y;
        names.push(`(${signedUnit(cx)},${signedUnit(cy)})→${y}`);
      }
      this.#pointLabels = names;
      return;
    }

    if (this.#dataset === 'linear-blobs') {
      const N = 28;
      this.#features = new Float32Array(N * 2);
      this.#labels = new Int32Array(N);
      for (let i = 0; i < N; i++) {
        const cls = i < N / 2 ? 0 : 1;
        const cx = cls === 1 ? 0.72 : -0.72;
        const cy = cls === 1 ? 0.68 : -0.68;
        this.#features[i * 2] = clampFeature(cx + rng.gaussian() * 0.34);
        this.#features[i * 2 + 1] = clampFeature(cy + rng.gaussian() * 0.34);
        this.#labels[i] = cls;
      }
      return;
    }

    if (this.#dataset === 'rings') {
      const innerCount = 24;
      const outerCount = 32;
      const N = innerCount + outerCount;
      this.#features = new Float32Array(N * 2);
      this.#labels = new Int32Array(N);
      for (let i = 0; i < innerCount; i++) {
        const theta = (2 * Math.PI * i) / innerCount + rng.gaussian() * 0.06;
        const r = 0.28 + rng.gaussian() * 0.09;
        this.#features[i * 2] = clampFeature(r * Math.cos(theta));
        this.#features[i * 2 + 1] = clampFeature(r * Math.sin(theta));
        this.#labels[i] = 1; // Inner peak -> amber (Class 1)
      }
      for (let j = 0; j < outerCount; j++) {
        const idx = innerCount + j;
        const theta = (2 * Math.PI * j) / outerCount + rng.gaussian() * 0.04;
        const r = 1.12 + rng.gaussian() * 0.08;
        this.#features[idx * 2] = clampFeature(r * Math.cos(theta));
        this.#features[idx * 2 + 1] = clampFeature(r * Math.sin(theta));
        this.#labels[idx] = 0; // Outer ring -> phosphor (Class 0)
      }
      return;
    }

    // Default: 'xor-cloud' (36 points across the 4 XOR quadrants)
    const N = 36;
    this.#features = new Float32Array(N * 2);
    this.#labels = new Int32Array(N);
    for (let i = 0; i < N; i++) {
      const q = i & 3;
      const sx = q === 0 || q === 3 ? 1 : -1;
      const sy = q === 0 || q === 2 ? 1 : -1;
      this.#features[i * 2] = clampFeature(sx * 0.88 + rng.gaussian() * 0.17);
      this.#features[i * 2 + 1] = clampFeature(sy * 0.88 + rng.gaussian() * 0.17);
      this.#labels[i] = sx * sy < 0 ? 1 : 0;
    }
  }

  private initPerceptronWeights(): void {
    if (this.#dataset === 'or') {
      // Misaligned initial cut so 3 of 4 corners are wrong at step 0
      this.#linW1 = -0.75;
      this.#linW2 = -0.55;
      this.#linBias = -0.25;
    } else if (this.#dataset === 'and') {
      this.#linW1 = -0.7;
      this.#linW2 = 0.6;
      this.#linBias = 0.35;
    } else if (this.#dataset === 'linear-blobs') {
      this.#linW1 = -0.8;
      this.#linW2 = 0.65;
      this.#linBias = 0.3;
    } else {
      // XOR: separates 3 corners cleanly, leaving 1 stubborn contradiction corner
      this.#linW1 = 0.85;
      this.#linW2 = -0.75;
      this.#linBias = -0.65;
    }
  }

  /**
   * Initializes `2 -> H -> 1` weights with evenly distributed angular hinges
   * across the active data domain so step 0 starts un-converged (~50% accuracy)
   * with zero dead ReLU units and converges reliably across H in {3, 9, 81}.
   */
  private initMlpWeights(rng: Rng): void {
    const H = this.#hiddenUnits;
    this.#W1 = new Float32Array(H * 2);
    this.#b1 = new Float32Array(H);
    this.#w2 = new Float32Array(H);
    this.#b2 = 0;

    const phaseOffset = 0.37 + (this.#seed % 17) * 0.11;
    const radiusScale = this.#activation === 'relu' ? 1.18 : 1.55;

    for (let j = 0; j < H; j++) {
      const theta = phaseOffset + (2 * Math.PI * j) / H + rng.gaussian() * (0.1 / Math.sqrt(H));
      const mag = radiusScale * (0.94 + 0.12 * rng.next());
      this.#W1[j * 2] = mag * Math.cos(theta);
      this.#W1[j * 2 + 1] = mag * Math.sin(theta);
      // Positive bias places every initial hinge chord across the data domain, breaking odd
      // tanh(-z) = -tanh(z) symmetry at step 0 and preventing dead ReLU units.
      this.#b1[j] =
        this.#activation === 'relu'
          ? 0.55 + rng.gaussian() * 0.08
          : 0.78 + rng.gaussian() * 0.1;
      const outScale = 0.32 / Math.sqrt(H);
      this.#w2[j] = (j % 2 === 0 ? 1 : -1) * outScale * (0.65 + 0.4 * rng.next());
    }
    this.#b2 = this.#activation === 'relu' ? -0.15 : -0.25;

    const totalParams = H * 2 + H + H + 1;
    this.#adamM = new Float32Array(totalParams);
    this.#adamV = new Float32Array(totalParams);
  }

  private stepPerceptron(): void {
    const N = this.#labels.length;
    if (N === 0) return;

    let mistakeIdx = -1;
    for (let offset = 0; offset < N; offset++) {
      const idx = (this.#scanCursor + offset) % N;
      const x1 = this.#features[idx * 2];
      const x2 = this.#features[idx * 2 + 1];
      const pred = this.#linW1 * x1 + this.#linW2 * x2 + this.#linBias >= 0 ? 1 : 0;
      if (pred !== this.#labels[idx]) {
        mistakeIdx = idx;
        break;
      }
    }

    this.#step++;
    if (mistakeIdx < 0) {
      this.#lastMistake = null;
      return;
    }

    const prevHandles = computeLinearHandles(this.#linW1, this.#linW2, this.#linBias);
    const x1 = this.#features[mistakeIdx * 2];
    const x2 = this.#features[mistakeIdx * 2 + 1];
    const target = this.#labels[mistakeIdx];
    const pred = this.#linW1 * x1 + this.#linW2 * x2 + this.#linBias >= 0 ? 1 : 0;
    const delta = target - pred; // +1 or -1

    this.#linW1 += this.#perceptronLr * delta * x1;
    this.#linW2 += this.#perceptronLr * delta * x2;
    this.#linBias += this.#perceptronLr * delta;
    this.#scanCursor = (mistakeIdx + 1) % N;

    const nextHandles = computeLinearHandles(this.#linW1, this.#linW2, this.#linBias);
    this.#lastMistake = {
      pointIndex: mistakeIdx,
      pointWorldXZ: featureToFloorXZ(x1, x2),
      anchorWorldXZ: prevHandles.anchorWorldXZ,
      prevTipWorldXZ: prevHandles.weightTipWorldXZ,
      nextTipWorldXZ: nextHandles.weightTipWorldXZ,
      targetClass: target,
    };
  }

  private stepMlp(): void {
    const N = this.#labels.length;
    const H = this.#hiddenUnits;
    if (N === 0) return;

    const dW1 = new Float32Array(H * 2);
    const db1 = new Float32Array(H);
    const dw2 = new Float32Array(H);
    let db2 = 0;

    const invN = 1 / N;
    const pre = new Float32Array(H);
    const act = new Float32Array(H);

    for (let i = 0; i < N; i++) {
      const x1 = this.#features[i * 2];
      const x2 = this.#features[i * 2 + 1];
      let logit = this.#b2;
      for (let j = 0; j < H; j++) {
        const z = this.#W1[j * 2] * x1 + this.#W1[j * 2 + 1] * x2 + this.#b1[j];
        const h = applyActivation(z, this.#activation);
        pre[j] = z;
        act[j] = h;
        logit += this.#w2[j] * h;
      }
      const p = sigmoid(logit);
      const dLogit = (p - this.#labels[i]) * invN;
      db2 += dLogit;
      for (let j = 0; j < H; j++) {
        dw2[j] += dLogit * act[j];
        const dh = dLogit * this.#w2[j];
        const dz = dh * applyActivationDeriv(pre[j], act[j], this.#activation);
        db1[j] += dz;
        dW1[j * 2] += dz * x1;
        dW1[j * 2 + 1] += dz * x2;
      }
    }

    const l2 = 1e-4;
    for (let i = 0; i < dW1.length; i++) dW1[i] += l2 * this.#W1[i];
    for (let j = 0; j < H; j++) dw2[j] += l2 * this.#w2[j];

    this.#step++;
    this.#mlpStep++;

    const baseLr = H === 81 ? 0.035 : H === 9 ? 0.062 : 0.085;
    const lr = this.#activation === 'tanh' ? baseLr * 1.18 : baseLr;
    const b1Pow = 1 - Math.pow(0.9, this.#mlpStep);
    const b2Pow = 1 - Math.pow(0.999, this.#mlpStep);

    let offset = 0;
    const updateParam = (val: number, grad: number): number => {
      const m = 0.9 * this.#adamM[offset] + 0.1 * grad;
      const v = 0.999 * this.#adamV[offset] + 0.001 * grad * grad;
      this.#adamM[offset] = m;
      this.#adamV[offset] = v;
      offset++;
      const mHat = m / b1Pow;
      const vHat = v / b2Pow;
      return val - (lr * mHat) / (Math.sqrt(vHat) + 1e-8);
    };

    for (let i = 0; i < this.#W1.length; i++) {
      this.#W1[i] = updateParam(this.#W1[i], dW1[i]);
    }
    for (let j = 0; j < H; j++) {
      this.#b1[j] = updateParam(this.#b1[j], db1[j]);
    }
    for (let j = 0; j < H; j++) {
      this.#w2[j] = updateParam(this.#w2[j], dw2[j]);
    }
    this.#b2 = updateParam(this.#b2, db2);
  }

  private snapshotPerceptron(): SpaceFoldPayload {
    const N = this.#labels.length;
    const positions2D = new Float32Array(N * 3);
    const predictions = new Int32Array(N);
    const highlighted: number[] = [];
    let correct = 0;
    let hingeLoss = 0;

    for (let i = 0; i < N; i++) {
      const x1 = this.#features[i * 2];
      const x2 = this.#features[i * 2 + 1];
      const [wx, wz] = featureToFloorXZ(x1, x2);
      positions2D[i * 3] = wx;
      positions2D[i * 3 + 1] = FLOOR_POINT_Y;
      positions2D[i * 3 + 2] = wz;

      const margin = this.#linW1 * x1 + this.#linW2 * x2 + this.#linBias;
      const pred = margin >= 0 ? 1 : 0;
      predictions[i] = pred;
      const signedY = this.#labels[i] === 1 ? 1 : -1;
      hingeLoss += Math.max(0, -signedY * margin);

      if (pred === this.#labels[i]) correct++;
      else highlighted.push(i);
    }

    const grid2D = buildFlatFloorGrid(FOLD_GRID_RES);
    const decisionGrid = buildFloorDecisionGrid((x1, x2) =>
      sigmoid((this.#linW1 * x1 + this.#linW2 * x2 + this.#linBias) * 2.4),
    );
    const handles = computeLinearHandles(this.#linW1, this.#linW2, this.#linBias);
    const boundarySegment = clipLineToFloor(this.#linW1, this.#linW2, this.#linBias);
    const isXor = this.#dataset === 'xor-corners' || this.#dataset === 'xor-cloud';

    return {
      kind: 'point-cloud',
      step: this.#step,
      mode: 'perceptron',
      dataset: this.#dataset,
      activation: this.#activation,
      hiddenUnits: this.#hiddenUnits,
      accuracy: N > 0 ? correct / N : 1,
      loss: N > 0 ? hingeLoss / N : 0,
      errorCount: N - correct,
      totalCount: N,
      bestLinearErrorCount: this.#bestLinearErrors,
      converged: correct === N,
      positions: positions2D,
      positions2D,
      positions3D: positions2D.slice(),
      labels: this.#labels.slice(),
      predictions,
      highlighted,
      pointLabels: this.#pointLabels ? [...this.#pointLabels] : undefined,
      grid2D,
      grid3D: grid2D.slice(),
      gridResolution: FOLD_GRID_RES,
      decisionGrid,
      linearModel: {
        w1: this.#linW1,
        w2: this.#linW2,
        bias: this.#linBias,
        boundarySegment,
        anchorWorldXZ: handles.anchorWorldXZ,
        weightTipWorldXZ: handles.weightTipWorldXZ,
        lastMistake: this.#lastMistake,
        showXorDiagonals: isXor,
      },
      hingeSegments: [],
      literalAxes: true,
    };
  }

  private snapshotMlp(): SpaceFoldPayload {
    const N = this.#labels.length;
    const H = this.#hiddenUnits;
    const positions2D = new Float32Array(N * 3);
    const pointHidden = new Float32Array(N * H);
    const pointLogits = new Float32Array(N);
    const predictions = new Int32Array(N);
    const highlighted: number[] = [];

    let correct = 0;
    let bceSum = 0;

    for (let i = 0; i < N; i++) {
      const x1 = this.#features[i * 2];
      const x2 = this.#features[i * 2 + 1];
      const [wx, wz] = featureToFloorXZ(x1, x2);
      positions2D[i * 3] = wx;
      positions2D[i * 3 + 1] = FLOOR_POINT_Y;
      positions2D[i * 3 + 2] = wz;

      let logit = this.#b2;
      for (let j = 0; j < H; j++) {
        const z = this.#W1[j * 2] * x1 + this.#W1[j * 2 + 1] * x2 + this.#b1[j];
        const h = applyActivation(z, this.#activation);
        pointHidden[i * H + j] = h;
        logit += this.#w2[j] * h;
      }
      pointLogits[i] = logit;
      const p = sigmoid(logit);
      const y = this.#labels[i];
      bceSum -= y * Math.log(Math.max(p, 1e-7)) + (1 - y) * Math.log(Math.max(1 - p, 1e-7));

      const pred = logit >= 0 ? 1 : 0;
      predictions[i] = pred;
      if (pred === y) correct++;
      else highlighted.push(i);
    }

    // Evaluate hidden vectors across the 2D drafting mesh
    const res = FOLD_GRID_RES;
    const gridCount = res * res;
    const grid2D = new Float32Array(gridCount * 3);
    const gridHidden = new Float32Array(gridCount * H);
    const gridLogits = new Float32Array(gridCount);

    for (let r = 0; r < res; r++) {
      const x2 = FEATURE_EXTENT - (2 * FEATURE_EXTENT * r) / (res - 1);
      for (let c = 0; c < res; c++) {
        const x1 = -FEATURE_EXTENT + (2 * FEATURE_EXTENT * c) / (res - 1);
        const gIdx = r * res + c;
        const [wx, wz] = featureToFloorXZ(x1, x2);
        grid2D[gIdx * 3] = wx;
        grid2D[gIdx * 3 + 1] = 0.035;
        grid2D[gIdx * 3 + 2] = wz;

        let logit = this.#b2;
        for (let j = 0; j < H; j++) {
          const z = this.#W1[j * 2] * x1 + this.#W1[j * 2 + 1] * x2 + this.#b1[j];
          const h = applyActivation(z, this.#activation);
          gridHidden[gIdx * H + j] = h;
          logit += this.#w2[j] * h;
        }
        gridLogits[gIdx] = logit;
      }
    }

    const { positions3D, grid3D, plane3D, literalAxes } = this.projectHiddenToWorld3D(
      pointHidden,
      pointLogits,
      gridHidden,
      gridLogits,
    );

    const decisionGrid = buildFloorDecisionGrid((x1, x2) => {
      let logit = this.#b2;
      for (let j = 0; j < H; j++) {
        const z = this.#W1[j * 2] * x1 + this.#W1[j * 2 + 1] * x2 + this.#b1[j];
        logit += this.#w2[j] * applyActivation(z, this.#activation);
      }
      return sigmoid(logit);
    });

    // Clip hidden-unit hinge lines W1_j · x + b1_j = 0 onto the 2D drafting square
    const hingeSegments: FloorLineSegment[] = [];
    for (let j = 0; j < H; j++) {
      const seg = clipLineToFloor(this.#W1[j * 2], this.#W1[j * 2 + 1], this.#b1[j]);
      if (seg) hingeSegments.push(seg);
    }

    const avgLoss = N > 0 ? bceSum / N : 0;
    return {
      kind: 'point-cloud',
      step: this.#step,
      mode: 'mlp-fold',
      dataset: this.#dataset,
      activation: this.#activation,
      hiddenUnits: H,
      accuracy: N > 0 ? correct / N : 1,
      loss: avgLoss,
      errorCount: N - correct,
      totalCount: N,
      bestLinearErrorCount: this.#bestLinearErrors,
      converged: correct === N && avgLoss < 0.12,
      positions: positions3D,
      positions2D,
      positions3D,
      labels: this.#labels.slice(),
      predictions,
      highlighted,
      pointLabels: this.#pointLabels ? [...this.#pointLabels] : undefined,
      grid2D,
      grid3D,
      gridResolution: res,
      decisionGrid,
      plane3D,
      hingeSegments,
      literalAxes,
    };
  }

  /**
   * Maps H-dimensional hidden representations into the 3D CAD envelope:
   * - For `H === 3`: Literal neuron axes `(X = H1, Y = H2, Z = H3)` with exact affine output plane.
   * - For `H === 9` or `81`: Affine output-aligned Gram-Schmidt basis `(e_x, e_y = w2/||w2||, e_z)`
   *   preserving every flat ReLU origami facet and guaranteeing an exact horizontal cut plane `Y = Y_cut`.
   */
  private projectHiddenToWorld3D(
    pointHidden: Float32Array,
    pointLogits: Float32Array,
    gridHidden: Float32Array,
    gridLogits: Float32Array,
  ): {
    readonly positions3D: Float32Array;
    readonly grid3D: Float32Array;
    readonly plane3D: { readonly normal: readonly [number, number, number]; readonly offset: number };
    readonly literalAxes: boolean;
  } {
    const H = this.#hiddenUnits;
    const N = Math.floor(pointHidden.length / H);
    const G = Math.floor(gridHidden.length / H);
    const positions3D = new Float32Array(N * 3);
    const grid3D = new Float32Array(G * 3);

    if (H === 3) {
      // Affine scale chosen so both tanh (-1..1) and relu (0..~3) sit comfortably in [-4, 4] x [0.35, 4.6]
      const isRelu = this.#activation === 'relu';
      const sx = isRelu ? 1.35 : 2.35;
      const sy = isRelu ? 1.25 : 1.75;
      const sz = isRelu ? 1.35 : 2.35;
      const ox = isRelu ? -1.25 : 0;
      const oy = isRelu ? 0.45 : 2.25;
      const oz = isRelu ? -1.25 : 0;

      for (let i = 0; i < N; i++) {
        positions3D[i * 3] = ox + sx * pointHidden[i * 3];
        positions3D[i * 3 + 1] = oy + sy * pointHidden[i * 3 + 1];
        positions3D[i * 3 + 2] = oz + sz * pointHidden[i * 3 + 2];
      }
      for (let g = 0; g < G; g++) {
        grid3D[g * 3] = ox + sx * gridHidden[g * 3];
        grid3D[g * 3 + 1] = oy + sy * gridHidden[g * 3 + 1];
        grid3D[g * 3 + 2] = oz + sz * gridHidden[g * 3 + 2];
      }

      // Exact affine inverse of p = o + S * h substituted into w2 · h + b2 = 0:
      const nx = this.#w2[0] / sx;
      const ny = this.#w2[1] / sy;
      const nz = this.#w2[2] / sz;
      const offset = this.#b2 - (nx * ox + ny * oy + nz * oz);
      const norm = Math.hypot(nx, ny, nz);
      const plane3D =
        norm > 1e-6
          ? {
              normal: [nx / norm, ny / norm, nz / norm] as const,
              offset: offset / norm,
            }
          : { normal: [0, 1, 0] as const, offset: -2.2 };

      return { positions3D, grid3D, plane3D, literalAxes: true };
    }

    // H in {9, 81}: Orthonormal basis anchored to w2 (vertical Y) and W1 columns (floor X and -Z)
    const ey = new Float32Array(H);
    let w2Norm = 0;
    for (let j = 0; j < H; j++) w2Norm += this.#w2[j] * this.#w2[j];
    w2Norm = Math.sqrt(w2Norm);
    if (w2Norm > 1e-7) {
      for (let j = 0; j < H; j++) ey[j] = this.#w2[j] / w2Norm;
    } else {
      ey[0] = 1;
    }

    const vx = new Float32Array(H);
    const vz = new Float32Array(H);
    for (let j = 0; j < H; j++) {
      vx[j] = this.#W1[j * 2];
      vz[j] = -this.#W1[j * 2 + 1]; // Align +x2 with -Z_world
    }

    const ex = orthonormalizeAgainst(vx, [ey]);
    const ez = orthonormalizeAgainst(vz, [ey, ex]);

    // Grid mean hidden vector so horizontal coordinates stay centered at X=0, Z=0
    const meanH = new Float32Array(H);
    if (G > 0) {
      const invG = 1 / G;
      for (let g = 0; g < G; g++) {
        const base = g * H;
        for (let j = 0; j < H; j++) meanH[j] += gridHidden[base + j] * invG;
      }
    }

    // Measure spread to scale smoothly into CAD bounds while remaining strictly affine in h
    let maxHoriz = 0.6;
    let maxAbsLogit = 1.2;
    const widthNorm = 1 / Math.sqrt(H / 3);

    for (let g = 0; g < G; g++) {
      const base = g * H;
      let ux = 0;
      let uz = 0;
      for (let j = 0; j < H; j++) {
        const dh = gridHidden[base + j] - meanH[j];
        ux += ex[j] * dh;
        uz += ez[j] * dh;
      }
      ux *= widthNorm;
      uz *= widthNorm;
      maxHoriz = Math.max(maxHoriz, Math.abs(ux), Math.abs(uz));
      maxAbsLogit = Math.max(maxAbsLogit, Math.abs(gridLogits[g]));
    }
    for (let i = 0; i < N; i++) {
      maxAbsLogit = Math.max(maxAbsLogit, Math.abs(pointLogits[i]));
    }

    const horizScale = 3.2 / maxHoriz;
    const yCut = 2.15;
    const logitScale = 1.75 / maxAbsLogit;

    for (let i = 0; i < N; i++) {
      const base = i * H;
      let ux = 0;
      let uz = 0;
      for (let j = 0; j < H; j++) {
        const dh = pointHidden[base + j] - meanH[j];
        ux += ex[j] * dh;
        uz += ez[j] * dh;
      }
      positions3D[i * 3] = ux * widthNorm * horizScale;
      positions3D[i * 3 + 1] = yCut + pointLogits[i] * logitScale;
      positions3D[i * 3 + 2] = uz * widthNorm * horizScale;
    }

    for (let g = 0; g < G; g++) {
      const base = g * H;
      let ux = 0;
      let uz = 0;
      for (let j = 0; j < H; j++) {
        const dh = gridHidden[base + j] - meanH[j];
        ux += ex[j] * dh;
        uz += ez[j] * dh;
      }
      grid3D[g * 3] = ux * widthNorm * horizScale;
      grid3D[g * 3 + 1] = yCut + gridLogits[g] * logitScale;
      grid3D[g * 3 + 2] = uz * widthNorm * horizScale;
    }

    return {
      positions3D,
      grid3D,
      plane3D: { normal: [0, 1, 0], offset: -yCut },
      literalAxes: false,
    };
  }
}

/** `−1` or `+1`, as a corner's coordinate is written on the stage and in the text. */
function signedUnit(v: number): string {
  return v > 0 ? '+1' : '−1';
}

/**
 * The fewest points any straight line leaves on the wrong side, whichever side it calls class 1.
 *
 * Any line can be slid and turned, with no point crossing it, until it passes through two of the
 * points. So it is enough to try the line through every pair and count the points strictly off it:
 * the two on the line can each be put on their own side by a nudge. With three points in a row the
 * count is still never too high; none of the chapter's sets has three in a row, and the test checks
 * the answer against lines that exist.
 */
export function fewestLinearErrors(features: ArrayLike<number>, labels: ArrayLike<number>): number {
  const n = labels.length;
  let ones = 0;
  for (let i = 0; i < n; i++) if (labels[i] === 1) ones++;
  let best = Math.min(ones, n - ones);
  for (let a = 0; a < n && best > 0; a++) {
    const ax = features[a * 2];
    const ay = features[a * 2 + 1];
    for (let b = a + 1; b < n; b++) {
      const nx = ay - features[b * 2 + 1];
      const ny = features[b * 2] - ax;
      let onesAhead = 0;
      let zerosAhead = 0;
      let onesBehind = 0;
      let zerosBehind = 0;
      for (let k = 0; k < n; k++) {
        if (k === a || k === b) continue;
        const side = nx * (features[k * 2] - ax) + ny * (features[k * 2 + 1] - ay);
        if (side > 0) {
          if (labels[k] === 1) onesAhead++;
          else zerosAhead++;
        } else if (side < 0) {
          if (labels[k] === 1) onesBehind++;
          else zerosBehind++;
        }
      }
      best = Math.min(best, zerosAhead + onesBehind, onesAhead + zerosBehind);
    }
  }
  return best;
}

function clampFeature(v: number): number {
  return Math.max(-1.42, Math.min(1.42, v));
}

function applyActivation(z: number, kind: FoldActivation): number {
  return kind === 'relu' ? (z > 0 ? z : 0) : Math.tanh(z);
}

function applyActivationDeriv(pre: number, act: number, kind: FoldActivation): number {
  return kind === 'relu' ? (pre > 0 ? 1 : 0) : 1 - act * act;
}

function sigmoid(x: number): number {
  if (x >= 0) return 1 / (1 + Math.exp(-x));
  const e = Math.exp(x);
  return e / (1 + e);
}

function buildFlatFloorGrid(res: number): Float32Array {
  const out = new Float32Array(res * res * 3);
  for (let r = 0; r < res; r++) {
    const x2 = FEATURE_EXTENT - (2 * FEATURE_EXTENT * r) / (res - 1);
    for (let c = 0; c < res; c++) {
      const x1 = -FEATURE_EXTENT + (2 * FEATURE_EXTENT * c) / (res - 1);
      const idx = (r * res + c) * 3;
      const [wx, wz] = featureToFloorXZ(x1, x2);
      out[idx] = wx;
      out[idx + 1] = 0.035;
      out[idx + 2] = wz;
    }
  }
  return out;
}

function buildFloorDecisionGrid(
  probFn: (x1: number, x2: number) => number,
): DecisionGridDescriptor {
  const res = FLOOR_DECISION_RES;
  const worldMax = FEATURE_EXTENT * FLOOR_WORLD_SCALE;
  const classes = new Int32Array(res * res);
  const confidences = new Float32Array(res * res);

  for (let r = 0; r < res; r++) {
    const wz = -worldMax + (2 * worldMax * r) / (res - 1);
    for (let c = 0; c < res; c++) {
      const wx = -worldMax + (2 * worldMax * c) / (res - 1);
      const [x1, x2] = floorXZToFeature(wx, wz);
      const p = probFn(x1, x2);
      const idx = r * res + c;
      classes[idx] = p >= 0.5 ? 1 : 0;
      confidences[idx] = Math.min(1, Math.abs(p - 0.5) * 2);
    }
  }

  return {
    width: res,
    depth: res,
    xRange: [-worldMax, worldMax],
    zRange: [-worldMax, worldMax],
    classes,
    confidences,
  };
}

function computeLinearHandles(
  w1: number,
  w2: number,
  bias: number,
): {
  readonly anchorWorldXZ: readonly [number, number];
  readonly weightTipWorldXZ: readonly [number, number];
} {
  const normSq = Math.max(1e-6, w1 * w1 + w2 * w2);
  // Closest point on w · x + b = 0 to the origin, clamped inside the visible floor square
  let ax = (-bias * w1) / normSq;
  let ay = (-bias * w2) / normSq;
  const clampLim = 1.28;
  if (Math.abs(ax) > clampLim || Math.abs(ay) > clampLim) {
    const seg = clipLineToFloorFeature(w1, w2, bias, clampLim);
    if (seg) {
      ax = 0.5 * (seg[0] + seg[2]);
      ay = 0.5 * (seg[1] + seg[3]);
    } else {
      const scale = clampLim / Math.max(Math.abs(ax), Math.abs(ay), 1);
      ax *= scale;
      ay *= scale;
    }
  }
  const anchorWorldXZ = featureToFloorXZ(ax, ay);
  // Keep handle tip well separated from anchor (>= 0.42 feature units = ~1.0 world unit)
  const norm = Math.sqrt(normSq);
  const ux = w1 / norm;
  const uy = w2 / norm;
  const featureArrowLen = Math.max(0.42, Math.min(1.05, norm * 0.72));
  const weightTipWorldXZ = featureToFloorXZ(ax + ux * featureArrowLen, ay + uy * featureArrowLen);
  return { anchorWorldXZ, weightTipWorldXZ };
}

function clipLineToFloorFeature(
  a: number,
  b: number,
  c: number,
  lim = FEATURE_EXTENT,
): readonly [number, number, number, number] | null {
  const pts: [number, number][] = [];
  const eps = 1e-7;

  if (Math.abs(b) > eps) {
    const yLeft = (-c - a * -lim) / b;
    if (yLeft >= -lim - 1e-5 && yLeft <= lim + 1e-5) {
      pts.push([-lim, Math.max(-lim, Math.min(lim, yLeft))]);
    }
    const yRight = (-c - a * lim) / b;
    if (yRight >= -lim - 1e-5 && yRight <= lim + 1e-5) {
      pts.push([lim, Math.max(-lim, Math.min(lim, yRight))]);
    }
  }

  if (Math.abs(a) > eps) {
    const xBot = (-c - b * -lim) / a;
    if (xBot >= -lim - 1e-5 && xBot <= lim + 1e-5) {
      pts.push([Math.max(-lim, Math.min(lim, xBot)), -lim]);
    }
    const xTop = (-c - b * lim) / a;
    if (xTop >= -lim - 1e-5 && xTop <= lim + 1e-5) {
      pts.push([Math.max(-lim, Math.min(lim, xTop)), lim]);
    }
  }

  // Deduplicate corner intersections
  const unique: [number, number][] = [];
  for (const p of pts) {
    if (!unique.some((q) => Math.hypot(p[0] - q[0], p[1] - q[1]) < 1e-3)) {
      unique.push(p);
    }
  }
  if (unique.length < 2) return null;
  return [unique[0][0], unique[0][1], unique[1][0], unique[1][1]];
}

function clipLineToFloor(a: number, b: number, c: number): FloorLineSegment | null {
  const feat = clipLineToFloorFeature(a, b, c, FEATURE_EXTENT);
  if (!feat) return null;
  const [x1, z1] = featureToFloorXZ(feat[0], feat[1]);
  const [x2, z2] = featureToFloorXZ(feat[2], feat[3]);
  return { x1, z1, x2, z2 };
}

function orthonormalizeAgainst(
  candidate: Float32Array,
  basis: readonly Float32Array[],
): Float32Array {
  const H = candidate.length;
  const out = candidate.slice();

  const subtractBasis = (vec: Float32Array): number => {
    for (const b of basis) {
      let dot = 0;
      for (let j = 0; j < H; j++) dot += vec[j] * b[j];
      for (let j = 0; j < H; j++) vec[j] -= dot * b[j];
    }
    let normSq = 0;
    for (let j = 0; j < H; j++) normSq += vec[j] * vec[j];
    return Math.sqrt(normSq);
  };

  let norm = subtractBasis(out);
  if (norm < 1e-5) {
    for (let axis = 0; axis < H && norm < 1e-5; axis++) {
      out.fill(0);
      out[axis] = 1;
      norm = subtractBasis(out);
    }
  }
  if (norm > 1e-8) {
    for (let j = 0; j < H; j++) out[j] /= norm;
  }
  return out;
}
