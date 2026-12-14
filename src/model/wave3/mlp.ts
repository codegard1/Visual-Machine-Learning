import type { StageClocks } from '../stageRecord';
import type {
  AlgorithmDescriptor,
  HyperparameterValue,
  PointCloudPayload,
} from '../../telemetry/types';
import type { AlgorithmEngine, AlgorithmWeights } from '../engine';
import { Rng } from '../rng';
import {
  SLOT_OPTIMIZER_DEFAULTS,
  SLOT_OPTIMIZER_SPECS,
  SlotOptimizer,
  type SlotLrPolicy,
  type SlotOptimizerKind,
} from '../slotOptimizer';

export type MlpActivation = 'relu' | 'tanh' | 'gelu';
export type MlpDataset = 'xor' | 'spiral';

export interface MlpEngineConfig {
  readonly seed: number;
  readonly dataset: MlpDataset;
  readonly activation: MlpActivation;
  readonly sampleCount: number;
  readonly hiddenSize: number;
  readonly learningRate: number;
  /** Update rule mounted in the OPTIMIZER slot (default Adam). */
  readonly optimizer: SlotOptimizerKind;
  /** Schedule mounted in the LR POLICY slot (default fixed). */
  readonly lrPolicy: SlotLrPolicy;
  readonly l2: number;
  readonly gridResolution: number;
}

export const DEFAULT_MLP_CONFIG: MlpEngineConfig = {
  seed: 3001,
  dataset: 'xor',
  activation: 'tanh',
  sampleCount: 80,
  hiddenSize: 6,
  learningRate: 0.04,
  optimizer: 'adam',
  lrPolicy: 'fixed',
  l2: 1e-4,
  gridResolution: 9,
};

export interface MlpSnapshot extends PointCloudPayload {
  readonly loss: number;
  readonly accuracy: number;
  readonly gradientNorm: number;
  readonly activation: MlpActivation;
  readonly inputPositions: Float32Array;
  readonly probabilities: Float32Array;
  readonly warpedGrid: Float32Array;
  readonly gridResolution: number;
  readonly layerSaturation: readonly [number, number];
}

export interface MlpGradients {
  readonly loss: number;
  readonly dW1: Float32Array;
  readonly db1: Float32Array;
  readonly dW2: Float32Array;
  readonly db2: Float32Array;
  readonly dW3: Float32Array;
  readonly db3: Float32Array;
}

export const MLP_DESCRIPTOR: AlgorithmDescriptor = {
  id: 'mlp-space-folding',
  name: 'Space-Folding MLP Classifier',
  shortName: 'MLP Fold',
  wave: 3,
  category: 'classification',
  description: '2 -> H -> H -> 1 neural network folding non-linear 2D manifolds into linearly separable 3D space.',
  supportedViews: ['point-cloud', 'network'],
  hyperparameters: [
    {
      kind: 'number',
      key: 'learningRate',
      label: 'Learning rate',
      min: 0.001,
      max: 0.5,
      step: 0.001,
      defaultValue: DEFAULT_MLP_CONFIG.learningRate,
      logScale: true,
    },
    {
      kind: 'select',
      key: 'activation',
      label: 'Activation',
      options: [
        { value: 'tanh', label: 'Tanh' },
        { value: 'relu', label: 'ReLU' },
        { value: 'gelu', label: 'GELU' },
      ],
      defaultValue: DEFAULT_MLP_CONFIG.activation,
    },
    {
      kind: 'number',
      key: 'l2',
      label: 'L2 decay',
      min: 0,
      max: 0.05,
      step: 0.0001,
      defaultValue: DEFAULT_MLP_CONFIG.l2,
    },
    ...SLOT_OPTIMIZER_SPECS,
  ],
  defaultHyperparams: {
    ...SLOT_OPTIMIZER_DEFAULTS,
    learningRate: DEFAULT_MLP_CONFIG.learningRate,
    activation: DEFAULT_MLP_CONFIG.activation,
    l2: DEFAULT_MLP_CONFIG.l2,
  },
};

const GELU_SQRT_2_OVER_PI = Math.sqrt(2 / Math.PI);
const GELU_COEFF = 0.044715;

/**
 * Pure TypeScript 2 -> H -> H -> 1 MLP classifier with exact analytic backprop
 * and Adam optimization, exposing both internal folded coordinates and warped
 * 2D grid coordinates.
 */
export class MlpEngine implements AlgorithmEngine<MlpSnapshot, AlgorithmDescriptor> {
  readonly #config: MlpEngineConfig;
  readonly #features: Float32Array;
  readonly #labels: Int32Array;

  readonly W1: Float32Array;
  readonly b1: Float32Array;
  readonly W2: Float32Array;
  readonly b2: Float32Array;
  readonly W3: Float32Array;
  readonly b3: Float32Array;

  readonly #adamM: Float32Array;
  readonly #adamV: Float32Array;
  readonly #opt: SlotOptimizer;

  #learningRate: number;
  #activation: MlpActivation;
  #l2: number;
  #step = 0;
  #lastGradientNorm = 0;

  constructor(config: Partial<MlpEngineConfig> = {}) {
    this.#config = { ...DEFAULT_MLP_CONFIG, ...config };
    this.#opt = new SlotOptimizer(this.#config.optimizer, this.#config.lrPolicy);
    const { sampleCount, hiddenSize, learningRate, l2, gridResolution, activation } = this.#config;
    if (!Number.isInteger(sampleCount) || sampleCount < 8) {
      throw new Error('sampleCount must be an integer >= 8');
    }
    if (!Number.isInteger(hiddenSize) || hiddenSize < 3) {
      throw new Error('hiddenSize must be an integer >= 3');
    }
    if (!Number.isInteger(gridResolution) || gridResolution < 2) {
      throw new Error('gridResolution must be an integer >= 2');
    }
    if (!Number.isFinite(learningRate) || learningRate <= 0) {
      throw new Error('learningRate must be positive and finite');
    }
    if (!Number.isFinite(l2) || l2 < 0) {
      throw new Error('l2 must be non-negative and finite');
    }
    assertActivation(activation);

    this.#learningRate = learningRate;
    this.#activation = activation;
    this.#l2 = l2;

    this.#features = new Float32Array(sampleCount * 2);
    this.#labels = new Int32Array(sampleCount);

    const rng = new Rng(this.#config.seed);
    if (this.#config.dataset === 'spiral') this.generateSpiral(rng);
    else this.generateXor(rng);

    const H = hiddenSize;
    const gain1 = activation === 'tanh' ? 1.2 / Math.sqrt(2) : Math.sqrt(2 / 2);
    const gain2 = activation === 'tanh' ? 1.2 / Math.sqrt(H) : Math.sqrt(2 / H);
    const gain3 = 1 / Math.sqrt(H);

    this.W1 = randnArray(2 * H, gain1, rng);
    this.b1 = randnArray(H, 0.05, rng);
    this.W2 = randnArray(H * H, gain2, rng);
    this.b2 = randnArray(H, 0.05, rng);
    this.W3 = randnArray(H, gain3, rng);
    this.b3 = new Float32Array(1);

    const totalParams = this.totalParamCount();
    this.#adamM = new Float32Array(totalParams);
    this.#adamV = new Float32Array(totalParams);
  }

  get step(): number {
    return this.#step;
  }

  evaluateLoss(): number {
    return this.forwardBatch().loss;
  }

  computeGradients(): MlpGradients {
    const N = this.#labels.length;
    const H = this.#config.hiddenSize;
    const cache = this.forwardBatch();

    const dW1 = new Float32Array(2 * H);
    const db1 = new Float32Array(H);
    const dW2 = new Float32Array(H * H);
    const db2 = new Float32Array(H);
    const dW3 = new Float32Array(H);
    const db3 = new Float32Array(1);

    const invN = 1 / N;
    const dh2 = new Float32Array(H);
    const dz2 = new Float32Array(H);
    const dh1 = new Float32Array(H);
    const dz1 = new Float32Array(H);

    for (let i = 0; i < N; i++) {
      const p = cache.probs[i];
      const y = this.#labels[i];
      const dLogit = (p - y) * invN;

      db3[0] += dLogit;
      for (let j = 0; j < H; j++) {
        dW3[j] += cache.h2[i * H + j] * dLogit;
        dh2[j] = dLogit * this.W3[j];
      }

      for (let j = 0; j < H; j++) {
        dz2[j] = dh2[j] * activateDeriv(cache.z2[i * H + j], cache.h2[i * H + j], this.#activation);
        db2[j] += dz2[j];
      }

      for (let r = 0; r < H; r++) {
        const a1 = cache.h1[i * H + r];
        let acc = 0;
        for (let c = 0; c < H; c++) {
          dW2[r * H + c] += a1 * dz2[c];
          acc += dz2[c] * this.W2[r * H + c];
        }
        dh1[r] = acc;
      }

      for (let r = 0; r < H; r++) {
        dz1[r] = dh1[r] * activateDeriv(cache.z1[i * H + r], cache.h1[i * H + r], this.#activation);
        db1[r] += dz1[r];
      }

      const x0 = this.#features[i * 2];
      const x1 = this.#features[i * 2 + 1];
      for (let r = 0; r < H; r++) {
        dW1[r] += x0 * dz1[r];
        dW1[H + r] += x1 * dz1[r];
      }
    }

    if (this.#l2 > 0) {
      for (let i = 0; i < dW1.length; i++) dW1[i] += this.#l2 * this.W1[i];
      for (let i = 0; i < dW2.length; i++) dW2[i] += this.#l2 * this.W2[i];
      for (let i = 0; i < dW3.length; i++) dW3[i] += this.#l2 * this.W3[i];
    }

    return { loss: cache.loss, dW1, db1, dW2, db2, dW3, db3 };
  }

  trainStep(): number {
    const grads = this.computeGradients();
    const pairs: readonly [Float32Array, Float32Array][] = [
      [this.W1, grads.dW1],
      [this.b1, grads.db1],
      [this.W2, grads.dW2],
      [this.b2, grads.db2],
      [this.W3, grads.dW3],
      [this.b3, grads.db3],
    ];

    this.#step++;
    this.#opt.beginStep(this.#learningRate);

    let normSq = 0;
    let offset = 0;
    for (const [param, grad] of pairs) {
      for (let i = 0; i < param.length; i++) {
        const g = grad[i];
        normSq += g * g;
        param[i] -= this.#opt.delta(offset, g, this.#adamM, this.#adamV);
        offset++;
      }
    }

    this.#lastGradientNorm = Math.sqrt(normSq);
    return this.evaluateLoss();
  }

  snapshot(): MlpSnapshot {
    const N = this.#labels.length;
    const H = this.#config.hiddenSize;
    const cache = this.forwardBatch();

    const positions = new Float32Array(N * 3);
    const highlighted: number[] = [];
    let correct = 0;
    for (let i = 0; i < N; i++) {
      positions[i * 3] = cache.h2[i * H];
      positions[i * 3 + 1] = cache.h2[i * H + 1];
      positions[i * 3 + 2] = cache.h2[i * H + 2];
      const pred = cache.probs[i] >= 0.5 ? 1 : 0;
      if (pred === this.#labels[i]) correct++;
      else highlighted.push(i);
    }

    const res = this.#config.gridResolution;
    const warpedGrid = new Float32Array(res * res * 3);
    const extent = 1.8;
    const tmpZ1 = new Float32Array(H);
    const tmpH1 = new Float32Array(H);
    for (let r = 0; r < res; r++) {
      const gx = -extent + (r / (res - 1)) * (2 * extent);
      for (let c = 0; c < res; c++) {
        const gy = -extent + (c / (res - 1)) * (2 * extent);
        for (let j = 0; j < H; j++) {
          const z = this.b1[j] + gx * this.W1[j] + gy * this.W1[H + j];
          tmpZ1[j] = z;
          tmpH1[j] = activate(z, this.#activation);
        }
        const idx = (r * res + c) * 3;
        for (let k = 0; k < 3; k++) {
          let s = this.b2[k];
          for (let j = 0; j < H; j++) s += tmpH1[j] * this.W2[j * H + k];
          warpedGrid[idx + k] = activate(s, this.#activation);
        }
      }
    }

    const sat1 = measureSaturation(cache.z1, cache.h1, this.#activation);
    const sat2 = measureSaturation(cache.z2, cache.h2, this.#activation);

    return {
      kind: 'point-cloud',
      step: this.#step,
      positions,
      labels: this.#labels.slice(),
      highlighted,
      planeNormal: [this.W3[0], this.W3[1], this.W3[2]],
      planeOffset: this.b3[0],
      loss: cache.loss,
      accuracy: correct / N,
      gradientNorm: this.#lastGradientNorm,
      activation: this.#activation,
      inputPositions: this.#features.slice(),
      probabilities: cache.probs,
      warpedGrid,
      gridResolution: res,
      layerSaturation: [sat1, sat2],
    };
  }

  topology(): AlgorithmDescriptor {
    return MLP_DESCRIPTOR;
  }

  getHyperparameters(): Readonly<Record<string, HyperparameterValue>> {
    return {
      learningRate: this.#learningRate,
      optimizer: this.#opt.kind,
      lrPolicy: this.#opt.lrPolicy,
      activation: this.#activation,
      l2: this.#l2,
    };
  }

  setHyperparameter(key: string, value: HyperparameterValue): void {
    if (this.#opt.setHyperparameter(key, value, this.#adamM, this.#adamV)) return;
    if (key === 'learningRate') {
      if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
        throw new Error('learningRate must be positive and finite');
      }
      this.#learningRate = value;
      return;
    }
    if (key === 'activation') {
      if (value !== 'relu' && value !== 'tanh' && value !== 'gelu') {
        throw new Error(`Unknown MLP activation "${String(value)}"`);
      }
      this.#activation = value;
      return;
    }
    if (key === 'l2') {
      if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
        throw new Error('l2 must be non-negative and finite');
      }
      this.#l2 = value;
      return;
    }
    throw new Error(`Unknown MLP hyperparameter "${key}"`);
  }

  getWeights(): AlgorithmWeights {
    return {
      step: new Float32Array([this.#step]),
      W1: this.W1.slice(),
      b1: this.b1.slice(),
      W2: this.W2.slice(),
      b2: this.b2.slice(),
      W3: this.W3.slice(),
      b3: this.b3.slice(),
      adamM: this.#adamM.slice(),
      adamV: this.#adamV.slice(),
    };
  }

  getStageClocks(): StageClocks {
    return this.#opt.clocks;
  }

  setStageClocks(clocks: StageClocks): void {
    this.#opt.setClocks(clocks);
  }

  loadWeights(weights: AlgorithmWeights): void {
    const targets: readonly [string, Float32Array | null, number][] = [
      ['step', null, 1],
      ['W1', this.W1, this.W1.length],
      ['b1', this.b1, this.b1.length],
      ['W2', this.W2, this.W2.length],
      ['b2', this.b2, this.b2.length],
      ['W3', this.W3, this.W3.length],
      ['b3', this.b3, this.b3.length],
      ['adamM', this.#adamM, this.#adamM.length],
      ['adamV', this.#adamV, this.#adamV.length],
    ];
    if (
      Object.keys(weights).length !== targets.length ||
      targets.some(([key]) => !Object.hasOwn(weights, key))
    ) {
      throw new Error(`Weights must contain exactly: ${targets.map(([k]) => k).join(', ')}`);
    }
    for (const [key, , len] of targets) {
      const arr = weights[key];
      if (!(arr instanceof Float32Array) || arr.length !== len) {
        throw new Error(`Weight "${key}" must be a Float32Array of length ${len}`);
      }
    }
    this.#step = weights.step[0];
    this.#opt.syncToStep(this.#step);
    for (const [key, dest] of targets) {
      if (dest) dest.set(weights[key]);
    }
  }

  private totalParamCount(): number {
    return (
      this.W1.length +
      this.b1.length +
      this.W2.length +
      this.b2.length +
      this.W3.length +
      this.b3.length
    );
  }

  private generateXor(rng: Rng): void {
    const N = this.#labels.length;
    for (let i = 0; i < N; i++) {
      const q = i & 3;
      const sx = q === 0 || q === 3 ? 1 : -1;
      const sy = q === 0 || q === 2 ? 1 : -1;
      const x = sx * 0.95 + rng.gaussian() * 0.22;
      const y = sy * 0.95 + rng.gaussian() * 0.22;
      this.#features[i * 2] = x;
      this.#features[i * 2 + 1] = y;
      this.#labels[i] = sx * sy < 0 ? 1 : 0;
    }
  }

  private generateSpiral(rng: Rng): void {
    const N = this.#labels.length;
    const perClass = Math.ceil(N / 2);
    for (let i = 0; i < N; i++) {
      const cls = i & 1;
      const idx = Math.floor(i / 2);
      const frac = perClass > 1 ? idx / (perClass - 1) : 0;
      const r = 0.25 + 1.35 * frac;
      const theta = frac * 1.25 * 2 * Math.PI + (cls === 1 ? Math.PI : 0);
      this.#features[i * 2] = r * Math.cos(theta) + rng.gaussian() * 0.06;
      this.#features[i * 2 + 1] = r * Math.sin(theta) + rng.gaussian() * 0.06;
      this.#labels[i] = cls;
    }
  }

  private forwardBatch(): {
    z1: Float32Array;
    h1: Float32Array;
    z2: Float32Array;
    h2: Float32Array;
    probs: Float32Array;
    loss: number;
  } {
    const N = this.#labels.length;
    const H = this.#config.hiddenSize;
    const z1 = new Float32Array(N * H);
    const h1 = new Float32Array(N * H);
    const z2 = new Float32Array(N * H);
    const h2 = new Float32Array(N * H);
    const probs = new Float32Array(N);

    let bce = 0;
    for (let i = 0; i < N; i++) {
      const x0 = this.#features[i * 2];
      const x1 = this.#features[i * 2 + 1];

      for (let j = 0; j < H; j++) {
        const pre = this.b1[j] + x0 * this.W1[j] + x1 * this.W1[H + j];
        z1[i * H + j] = pre;
        h1[i * H + j] = activate(pre, this.#activation);
      }

      for (let c = 0; c < H; c++) {
        let pre = this.b2[c];
        for (let r = 0; r < H; r++) {
          pre += h1[i * H + r] * this.W2[r * H + c];
        }
        z2[i * H + c] = pre;
        h2[i * H + c] = activate(pre, this.#activation);
      }

      let logit = this.b3[0];
      for (let j = 0; j < H; j++) logit += h2[i * H + j] * this.W3[j];
      const p = sigmoid(logit);
      probs[i] = p;
      const y = this.#labels[i];
      bce -= y * Math.log(Math.max(p, 1e-7)) + (1 - y) * Math.log(Math.max(1 - p, 1e-7));
    }

    let reg = 0;
    if (this.#l2 > 0) {
      for (const arr of [this.W1, this.W2, this.W3]) {
        for (let i = 0; i < arr.length; i++) reg += arr[i] * arr[i];
      }
      reg *= 0.5 * this.#l2;
    }

    return { z1, h1, z2, h2, probs, loss: bce / N + reg };
  }
}

function assertActivation(value: MlpActivation): void {
  if (value !== 'relu' && value !== 'tanh' && value !== 'gelu') {
    throw new Error(`Unsupported activation "${String(value)}"`);
  }
}

function activate(x: number, kind: MlpActivation): number {
  if (kind === 'relu') return x > 0 ? x : 0;
  if (kind === 'tanh') return Math.tanh(x);
  const u = GELU_SQRT_2_OVER_PI * (x + GELU_COEFF * x * x * x);
  return 0.5 * x * (1 + Math.tanh(u));
}

function activateDeriv(pre: number, act: number, kind: MlpActivation): number {
  if (kind === 'relu') return pre > 0 ? 1 : 0;
  if (kind === 'tanh') return 1 - act * act;
  const x2 = pre * pre;
  const u = GELU_SQRT_2_OVER_PI * (pre + GELU_COEFF * pre * x2);
  const th = Math.tanh(u);
  const du = GELU_SQRT_2_OVER_PI * (1 + 3 * GELU_COEFF * x2);
  return 0.5 * (1 + th) + 0.5 * pre * (1 - th * th) * du;
}

function measureSaturation(
  pre: Float32Array,
  act: Float32Array,
  kind: MlpActivation,
): number {
  if (act.length === 0) return 0;
  let saturated = 0;
  for (let i = 0; i < act.length; i++) {
    if (kind === 'relu') {
      if (pre[i] <= 0) saturated++;
    } else if (kind === 'tanh') {
      if (Math.abs(act[i]) > 0.9) saturated++;
    } else {
      if (pre[i] < -2 || pre[i] > 2) saturated++;
    }
  }
  return saturated / act.length;
}

function sigmoid(x: number): number {
  if (x >= 0) return 1 / (1 + Math.exp(-x));
  const e = Math.exp(x);
  return e / (1 + e);
}

function randnArray(len: number, scale: number, rng: Rng): Float32Array {
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) out[i] = rng.gaussian() * scale;
  return out;
}
