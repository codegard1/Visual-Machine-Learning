import type { StageClocks } from '../stageRecord';
import type {
  AlgorithmDescriptor,
  HyperparameterValue,
  MatrixHeatmapPayload,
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

export const CNN_GLYPH_SIZE = 8;
export const CNN_KERNEL_SIZE = 3;
export const CNN_CONV_DIM = 6; // 8 - 3 + 1
export const CNN_POOL_DIM = 3; // 6 / 2
export const CNN_CLASS_LABELS = ['H-BAR', 'V-BAR', 'CROSS', 'RING'] as const;

export interface CnnEngineConfig {
  readonly seed: number;
  readonly sampleCount: number;
  readonly filterCount: number;
  readonly learningRate: number;
  /** Update rule mounted in the OPTIMIZER slot (default Adam). */
  readonly optimizer: SlotOptimizerKind;
  /** Schedule mounted in the LR POLICY slot (default fixed). */
  readonly lrPolicy: SlotLrPolicy;
  readonly l2: number;
  readonly activeFilter: number;
}

export const DEFAULT_CNN_CONFIG: CnnEngineConfig = {
  seed: 3002,
  sampleCount: 32,
  filterCount: 4,
  learningRate: 0.04,
  optimizer: 'adam',
  lrPolicy: 'fixed',
  l2: 1e-4,
  activeFilter: 0,
};

export interface CnnSnapshot extends MatrixHeatmapPayload {
  readonly loss: number;
  readonly accuracy: number;
  readonly gradientNorm: number;
  readonly activeFilter: number;
  readonly classLabels: readonly string[];
  readonly probeInput: Float32Array;
  readonly probeLabel: number;
  readonly probePredicted: number;
  readonly filters: Float32Array;
  readonly featureMaps: Float32Array;
  readonly pooledMaps: Float32Array;
  readonly probabilities: Float32Array;
  readonly confusionMatrix: Int32Array;
}

export interface CnnGradients {
  readonly loss: number;
  readonly dConvW: Float32Array;
  readonly dConvB: Float32Array;
  readonly dDenseW: Float32Array;
  readonly dDenseB: Float32Array;
}

export const CNN_DESCRIPTOR: AlgorithmDescriptor = {
  id: 'tiny-cnn-2d',
  name: 'Tiny 2D Convolutional Network',
  shortName: 'Tiny CNN',
  wave: 3,
  category: 'classification',
  description: 'Conv2D(3x3) -> ReLU -> MaxPool(2x2) -> Dense softmax trained on synthetic 8x8 glyphs.',
  supportedViews: ['matrix-heatmap'],
  hyperparameters: [
    {
      kind: 'number',
      key: 'learningRate',
      label: 'Learning rate',
      min: 0.001,
      max: 0.3,
      step: 0.001,
      defaultValue: DEFAULT_CNN_CONFIG.learningRate,
      logScale: true,
    },
    {
      kind: 'number',
      key: 'activeFilter',
      label: 'Active filter',
      min: 0,
      max: DEFAULT_CNN_CONFIG.filterCount - 1,
      step: 1,
      defaultValue: DEFAULT_CNN_CONFIG.activeFilter,
    },
    {
      kind: 'number',
      key: 'l2',
      label: 'L2 decay',
      min: 0,
      max: 0.05,
      step: 0.0001,
      defaultValue: DEFAULT_CNN_CONFIG.l2,
    },
    ...SLOT_OPTIMIZER_SPECS,
  ],
  defaultHyperparams: {
    ...SLOT_OPTIMIZER_DEFAULTS,
    learningRate: DEFAULT_CNN_CONFIG.learningRate,
    activeFilter: DEFAULT_CNN_CONFIG.activeFilter,
    l2: DEFAULT_CNN_CONFIG.l2,
  },
};

const CLASS_COUNT = CNN_CLASS_LABELS.length;
const IMAGE_PIXELS = CNN_GLYPH_SIZE * CNN_GLYPH_SIZE;
const CONV_AREA = CNN_CONV_DIM * CNN_CONV_DIM;
const POOL_AREA = CNN_POOL_DIM * CNN_POOL_DIM;

/**
 * Pure TypeScript 2D CNN (`1x8x8 -> Conv2D(F,3x3) -> ReLU -> MaxPool(2x2) -> Dense(4)`)
 * with exact analytic backpropagation and Adam optimization.
 */
export class CnnEngine implements AlgorithmEngine<CnnSnapshot, AlgorithmDescriptor> {
  readonly #config: CnnEngineConfig;
  readonly #images: Float32Array;
  readonly #labels: Int32Array;

  readonly convW: Float32Array;
  readonly convB: Float32Array;
  readonly denseW: Float32Array;
  readonly denseB: Float32Array;

  readonly #adamM: Float32Array;
  readonly #adamV: Float32Array;
  readonly #opt: SlotOptimizer;

  #learningRate: number;
  #l2: number;
  #activeFilter: number;
  #step = 0;
  #lastGradientNorm = 0;

  constructor(config: Partial<CnnEngineConfig> = {}) {
    this.#config = { ...DEFAULT_CNN_CONFIG, ...config };
    this.#opt = new SlotOptimizer(this.#config.optimizer, this.#config.lrPolicy);
    const { sampleCount, filterCount, learningRate, l2, activeFilter } = this.#config;
    if (!Number.isInteger(sampleCount) || sampleCount < 8) {
      throw new Error('sampleCount must be an integer >= 8');
    }
    if (!Number.isInteger(filterCount) || filterCount < 1) {
      throw new Error('filterCount must be an integer >= 1');
    }
    if (!Number.isFinite(learningRate) || learningRate <= 0) {
      throw new Error('learningRate must be positive and finite');
    }
    if (!Number.isFinite(l2) || l2 < 0) {
      throw new Error('l2 must be non-negative and finite');
    }
    if (!Number.isInteger(activeFilter) || activeFilter < 0 || activeFilter >= filterCount) {
      throw new Error(`activeFilter must be an integer in [0, ${filterCount - 1}]`);
    }

    this.#learningRate = learningRate;
    this.#l2 = l2;
    this.#activeFilter = activeFilter;

    this.#images = new Float32Array(sampleCount * IMAGE_PIXELS);
    this.#labels = new Int32Array(sampleCount);

    const rng = new Rng(this.#config.seed);
    this.generateGlyphDataset(rng);

    this.convW = randnArray(filterCount * 9, Math.sqrt(2 / 9), rng);
    this.convB = randnArray(filterCount, 0.05, rng);
    const flatDim = filterCount * POOL_AREA;
    this.denseW = randnArray(flatDim * CLASS_COUNT, Math.sqrt(1 / flatDim), rng);
    this.denseB = new Float32Array(CLASS_COUNT);

    const paramCount =
      this.convW.length + this.convB.length + this.denseW.length + this.denseB.length;
    this.#adamM = new Float32Array(paramCount);
    this.#adamV = new Float32Array(paramCount);
  }

  get step(): number {
    return this.#step;
  }

  evaluateLoss(): number {
    return this.forwardBatch().loss;
  }

  computeGradients(): CnnGradients {
    const N = this.#labels.length;
    const F = this.#config.filterCount;
    const flatDim = F * POOL_AREA;
    const cache = this.forwardBatch();

    const dConvW = new Float32Array(this.convW.length);
    const dConvB = new Float32Array(this.convB.length);
    const dDenseW = new Float32Array(this.denseW.length);
    const dDenseB = new Float32Array(this.denseB.length);

    const dFlat = new Float32Array(flatDim);
    const invN = 1 / N;

    for (let s = 0; s < N; s++) {
      const target = this.#labels[s];
      const flatOffset = s * flatDim;
      dFlat.fill(0);

      for (let c = 0; c < CLASS_COUNT; c++) {
        const dLogit = (cache.probs[s * CLASS_COUNT + c] - (c === target ? 1 : 0)) * invN;
        dDenseB[c] += dLogit;
        for (let k = 0; k < flatDim; k++) {
          dDenseW[k * CLASS_COUNT + c] += cache.pooled[flatOffset + k] * dLogit;
          dFlat[k] += dLogit * this.denseW[k * CLASS_COUNT + c];
        }
      }

      const imgOffset = s * IMAGE_PIXELS;
      for (let f = 0; f < F; f++) {
        for (let p = 0; p < POOL_AREA; p++) {
          const dPoolVal = dFlat[f * POOL_AREA + p];
          if (dPoolVal === 0) continue;
          const argmaxIdx = cache.poolArgmax[flatOffset + f * POOL_AREA + p];
          const convPre = cache.convPre[s * F * CONV_AREA + f * CONV_AREA + argmaxIdx];
          if (convPre <= 0) continue;

          const outR = Math.floor(argmaxIdx / CNN_CONV_DIM);
          const outC = argmaxIdx % CNN_CONV_DIM;
          dConvB[f] += dPoolVal;

          for (let kr = 0; kr < CNN_KERNEL_SIZE; kr++) {
            for (let kc = 0; kc < CNN_KERNEL_SIZE; kc++) {
              const pix = this.#images[imgOffset + (outR + kr) * CNN_GLYPH_SIZE + (outC + kc)];
              dConvW[f * 9 + kr * 3 + kc] += dPoolVal * pix;
            }
          }
        }
      }
    }

    if (this.#l2 > 0) {
      for (let i = 0; i < dConvW.length; i++) dConvW[i] += this.#l2 * this.convW[i];
      for (let i = 0; i < dDenseW.length; i++) dDenseW[i] += this.#l2 * this.denseW[i];
    }

    return { loss: cache.loss, dConvW, dConvB, dDenseW, dDenseB };
  }

  trainStep(): number {
    const grads = this.computeGradients();
    const pairs: readonly [Float32Array, Float32Array][] = [
      [this.convW, grads.dConvW],
      [this.convB, grads.dConvB],
      [this.denseW, grads.dDenseW],
      [this.denseB, grads.dDenseB],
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

  snapshot(): CnnSnapshot {
    const N = this.#labels.length;
    const F = this.#config.filterCount;
    const flatDim = F * POOL_AREA;
    const cache = this.forwardBatch();

    const confusionMatrix = new Int32Array(CLASS_COUNT * CLASS_COUNT);
    let correct = 0;
    let probePredicted = 0;

    for (let s = 0; s < N; s++) {
      let best = 0;
      for (let c = 1; c < CLASS_COUNT; c++) {
        if (cache.probs[s * CLASS_COUNT + c] > cache.probs[s * CLASS_COUNT + best]) {
          best = c;
        }
      }
      if (s === 0) probePredicted = best;
      const target = this.#labels[s];
      confusionMatrix[target * CLASS_COUNT + best]++;
      if (best === target) correct++;
    }

    const probeFeatureOffset = this.#activeFilter * CONV_AREA;
    const probeFeatureMap = new Float32Array(
      cache.convAct.subarray(probeFeatureOffset, probeFeatureOffset + CONV_AREA),
    );

    return {
      kind: 'matrix-heatmap',
      step: this.#step,
      label: `FILTER #${this.#activeFilter + 1} // ${CNN_CLASS_LABELS[probePredicted]}`,
      rows: CNN_CONV_DIM,
      cols: CNN_CONV_DIM,
      values: probeFeatureMap,
      rowLabels: ['r0', 'r1', 'r2', 'r3', 'r4', 'r5'],
      colLabels: ['c0', 'c1', 'c2', 'c3', 'c4', 'c5'],
      loss: cache.loss,
      accuracy: correct / N,
      gradientNorm: this.#lastGradientNorm,
      activeFilter: this.#activeFilter,
      classLabels: CNN_CLASS_LABELS,
      probeInput: this.#images.slice(0, IMAGE_PIXELS),
      probeLabel: this.#labels[0],
      probePredicted,
      filters: this.convW.slice(),
      featureMaps: new Float32Array(cache.convAct.subarray(0, F * CONV_AREA)),
      pooledMaps: new Float32Array(cache.pooled.subarray(0, flatDim)),
      probabilities: new Float32Array(cache.probs.subarray(0, CLASS_COUNT)),
      confusionMatrix,
    };
  }

  topology(): AlgorithmDescriptor {
    return CNN_DESCRIPTOR;
  }

  getHyperparameters(): Readonly<Record<string, HyperparameterValue>> {
    return {
      learningRate: this.#learningRate,
      optimizer: this.#opt.kind,
      lrPolicy: this.#opt.lrPolicy,
      activeFilter: this.#activeFilter,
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
    if (key === 'activeFilter') {
      if (
        typeof value !== 'number' ||
        !Number.isInteger(value) ||
        value < 0 ||
        value >= this.#config.filterCount
      ) {
        throw new Error(`activeFilter must be an integer in [0, ${this.#config.filterCount - 1}]`);
      }
      this.#activeFilter = value;
      return;
    }
    if (key === 'l2') {
      if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
        throw new Error('l2 must be non-negative and finite');
      }
      this.#l2 = value;
      return;
    }
    throw new Error(`Unknown CNN hyperparameter "${key}"`);
  }

  getWeights(): AlgorithmWeights {
    return {
      step: new Float32Array([this.#step]),
      convW: this.convW.slice(),
      convB: this.convB.slice(),
      denseW: this.denseW.slice(),
      denseB: this.denseB.slice(),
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
      ['convW', this.convW, this.convW.length],
      ['convB', this.convB, this.convB.length],
      ['denseW', this.denseW, this.denseW.length],
      ['denseB', this.denseB, this.denseB.length],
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

  private generateGlyphDataset(rng: Rng): void {
    const N = this.#labels.length;
    for (let s = 0; s < N; s++) {
      const cls = s % CLASS_COUNT;
      this.#labels[s] = cls;
      const offset = s * IMAGE_PIXELS;
      const contrast = 0.8 + rng.next() * 0.2;

      for (let r = 0; r < CNN_GLYPH_SIZE; r++) {
        for (let c = 0; c < CNN_GLYPH_SIZE; c++) {
          let active = false;
          if (cls === 0) {
            // H-BAR: two strong horizontal bars
            active = (r === 1 || r === 2 || r === 5 || r === 6) && c >= 1 && c <= 6;
          } else if (cls === 1) {
            // V-BAR: two strong vertical bars
            active = (c === 1 || c === 2 || c === 5 || c === 6) && r >= 1 && r <= 6;
          } else if (cls === 2) {
            // CROSS: main and anti-diagonal strokes
            active = r === c || r + c === CNN_GLYPH_SIZE - 1;
          } else {
            // RING: hollow square frame
            active =
              r >= 1 &&
              r <= 6 &&
              c >= 1 &&
              c <= 6 &&
              (r === 1 || r === 6 || c === 1 || c === 6);
          }
          const base = active ? contrast : 0.05;
          const noisy = base + rng.gaussian() * 0.03;
          this.#images[offset + r * CNN_GLYPH_SIZE + c] = Math.max(0, Math.min(1, noisy));
        }
      }
    }
  }

  private forwardBatch(): {
    convPre: Float64Array;
    convAct: Float64Array;
    pooled: Float64Array;
    poolArgmax: Int32Array;
    probs: Float64Array;
    loss: number;
  } {
    const N = this.#labels.length;
    const F = this.#config.filterCount;
    const flatDim = F * POOL_AREA;

    const convPre = new Float64Array(N * F * CONV_AREA);
    const convAct = new Float64Array(N * F * CONV_AREA);
    const pooled = new Float64Array(N * flatDim);
    const poolArgmax = new Int32Array(N * flatDim);
    const probs = new Float64Array(N * CLASS_COUNT);

    let crossEntropy = 0;

    for (let s = 0; s < N; s++) {
      const imgOffset = s * IMAGE_PIXELS;

      for (let f = 0; f < F; f++) {
        const wOff = f * 9;
        const cOff = (s * F + f) * CONV_AREA;
        const bias = this.convB[f];

        for (let r = 0; r < CNN_CONV_DIM; r++) {
          for (let c = 0; c < CNN_CONV_DIM; c++) {
            let sum = bias;
            for (let kr = 0; kr < CNN_KERNEL_SIZE; kr++) {
              for (let kc = 0; kc < CNN_KERNEL_SIZE; kc++) {
                sum +=
                  this.#images[imgOffset + (r + kr) * CNN_GLYPH_SIZE + (c + kc)] *
                  this.convW[wOff + kr * 3 + kc];
              }
            }
            const idx = cOff + r * CNN_CONV_DIM + c;
            convPre[idx] = sum;
            convAct[idx] = sum > 0 ? sum : 0;
          }
        }

        const pOff = s * flatDim + f * POOL_AREA;
        for (let pr = 0; pr < CNN_POOL_DIM; pr++) {
          for (let pc = 0; pc < CNN_POOL_DIM; pc++) {
            let maxVal = -Infinity;
            let bestIdx = 0;
            for (let dr = 0; dr < 2; dr++) {
              for (let dc = 0; dc < 2; dc++) {
                const rr = pr * 2 + dr;
                const cc = pc * 2 + dc;
                const localIdx = rr * CNN_CONV_DIM + cc;
                const val = convAct[cOff + localIdx];
                if (val > maxVal) {
                  maxVal = val;
                  bestIdx = localIdx;
                }
              }
            }
            pooled[pOff + pr * CNN_POOL_DIM + pc] = maxVal;
            poolArgmax[pOff + pr * CNN_POOL_DIM + pc] = bestIdx;
          }
        }
      }

      const probOff = s * CLASS_COUNT;
      const flatOff = s * flatDim;
      let maxLogit = -Infinity;
      for (let c = 0; c < CLASS_COUNT; c++) {
        let logit = this.denseB[c];
        for (let k = 0; k < flatDim; k++) {
          logit += pooled[flatOff + k] * this.denseW[k * CLASS_COUNT + c];
        }
        probs[probOff + c] = logit;
        if (logit > maxLogit) maxLogit = logit;
      }

      let expSum = 0;
      for (let c = 0; c < CLASS_COUNT; c++) {
        const e = Math.exp(probs[probOff + c] - maxLogit);
        probs[probOff + c] = e;
        expSum += e;
      }
      for (let c = 0; c < CLASS_COUNT; c++) {
        probs[probOff + c] /= expSum;
      }

      const target = this.#labels[s];
      crossEntropy -= Math.log(Math.max(probs[probOff + target], 1e-7));
    }

    let reg = 0;
    if (this.#l2 > 0) {
      for (const arr of [this.convW, this.denseW]) {
        for (let i = 0; i < arr.length; i++) reg += arr[i] * arr[i];
      }
      reg *= 0.5 * this.#l2;
    }

    return {
      convPre,
      convAct,
      pooled,
      poolArgmax,
      probs,
      loss: crossEntropy / N + reg,
    };
  }
}

function randnArray(len: number, scale: number, rng: Rng): Float32Array {
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) out[i] = rng.gaussian() * scale;
  return out;
}
