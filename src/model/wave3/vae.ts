import type { StageClocks } from '../stageRecord';
import type {
  AlgorithmDescriptor,
  EllipsoidDescriptor,
  HyperparameterValue,
  PaletteColorKey,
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

export type AutoencoderMode = 'autoencoder' | 'vae';

export interface VaeEngineConfig {
  readonly seed: number;
  readonly mode: AutoencoderMode;
  readonly sampleCount: number;
  readonly inputDim: number;
  readonly hiddenDim: number;
  readonly latentDim: number;
  readonly learningRate: number;
  /** Update rule mounted in the OPTIMIZER slot (default Adam). */
  readonly optimizer: SlotOptimizerKind;
  /** Schedule mounted in the LR POLICY slot (default fixed). */
  readonly lrPolicy: SlotLrPolicy;
  readonly beta: number;
  readonly probeX: number;
  readonly probeY: number;
}

export const DEFAULT_VAE_CONFIG: VaeEngineConfig = {
  seed: 3004,
  mode: 'vae',
  sampleCount: 90,
  inputDim: 8,
  hiddenDim: 6,
  latentDim: 2,
  learningRate: 0.03,
  optimizer: 'adam',
  lrPolicy: 'fixed',
  beta: 0.15,
  probeX: 0,
  probeY: 0,
};

export interface VaeSnapshot extends PointCloudPayload {
  readonly mode: AutoencoderMode;
  readonly totalLoss: number;
  readonly reconLoss: number;
  readonly klLoss: number;
  readonly beta: number;
  readonly gradientNorm: number;
  readonly latentMu: Float32Array;
  readonly latentStd: Float32Array;
  readonly inputs: Float32Array;
  readonly reconstructions: Float32Array;
  readonly probeLatent: Float32Array;
  readonly probeReconstruction: Float32Array;
}

export interface VaeLossBreakdown {
  readonly totalLoss: number;
  readonly reconLoss: number;
  readonly klLoss: number;
}

export interface VaeGradients extends VaeLossBreakdown {
  readonly dWEnc1: Float32Array;
  readonly dbEnc1: Float32Array;
  readonly dWMu: Float32Array;
  readonly dbMu: Float32Array;
  readonly dWLogVar: Float32Array;
  readonly dbLogVar: Float32Array;
  readonly dWDec1: Float32Array;
  readonly dbDec1: Float32Array;
  readonly dWDec2: Float32Array;
  readonly dbDec2: Float32Array;
}

export const VAE_DESCRIPTOR: AlgorithmDescriptor = {
  id: 'autoencoder-vae',
  name: 'Autoencoder & Variational Autoencoder',
  shortName: 'AE / VAE',
  wave: 3,
  category: 'dimensionality',
  description: 'Symmetric hourglass bottleneck with reparameterized Gaussian latent space and live decoder probe.',
  supportedViews: ['point-cloud', 'network'],
  hyperparameters: [
    {
      kind: 'number',
      key: 'learningRate',
      label: 'Learning rate',
      min: 0.001,
      max: 0.25,
      step: 0.001,
      defaultValue: DEFAULT_VAE_CONFIG.learningRate,
      logScale: true,
    },
    {
      kind: 'number',
      key: 'beta',
      label: 'KL beta',
      min: 0,
      max: 2,
      step: 0.01,
      defaultValue: DEFAULT_VAE_CONFIG.beta,
    },
    {
      kind: 'number',
      key: 'probeX',
      label: 'Latent probe X',
      min: -3,
      max: 3,
      step: 0.05,
      defaultValue: DEFAULT_VAE_CONFIG.probeX,
    },
    {
      kind: 'number',
      key: 'probeY',
      label: 'Latent probe Y',
      min: -3,
      max: 3,
      step: 0.05,
      defaultValue: DEFAULT_VAE_CONFIG.probeY,
    },
    ...SLOT_OPTIMIZER_SPECS,
  ],
  defaultHyperparams: {
    ...SLOT_OPTIMIZER_DEFAULTS,
    learningRate: DEFAULT_VAE_CONFIG.learningRate,
    beta: DEFAULT_VAE_CONFIG.beta,
    probeX: DEFAULT_VAE_CONFIG.probeX,
    probeY: DEFAULT_VAE_CONFIG.probeY,
  },
};

const LOGVAR_BOUND = 4;
const STEP_RNG_STRIDE = 2654435761;
const CLUSTER_COUNT = 3;
const CLUSTER_COLORS: readonly PaletteColorKey[] = ['phosphor', 'amber', 'cyan'];

interface VaeForwardCache {
  readonly hEnc: Float64Array;
  readonly mu: Float64Array;
  readonly lvTanh: Float64Array;
  readonly logVar: Float64Array;
  readonly std: Float64Array;
  readonly z: Float64Array;
  readonly hDec: Float64Array;
  readonly xHat: Float64Array;
  readonly reconLoss: number;
  readonly klLoss: number;
  readonly totalLoss: number;
}

/**
 * Pure TypeScript symmetric hourglass Autoencoder / Variational Autoencoder
 * (`D -> H -> (mu, logVar in R^Z) -> H -> D`) with exact analytic backprop,
 * Adam optimization, and live latent decoding.
 */
export class VaeEngine implements AlgorithmEngine<VaeSnapshot, AlgorithmDescriptor> {
  readonly #config: VaeEngineConfig;
  readonly #inputs: Float32Array;
  readonly #labels: Int32Array;

  readonly WEnc1: Float32Array;
  readonly bEnc1: Float32Array;
  readonly WMu: Float32Array;
  readonly bMu: Float32Array;
  readonly WLogVar: Float32Array;
  readonly bLogVar: Float32Array;
  readonly WDec1: Float32Array;
  readonly bDec1: Float32Array;
  readonly WDec2: Float32Array;
  readonly bDec2: Float32Array;

  readonly #adamM: Float32Array;
  readonly #adamV: Float32Array;
  readonly #opt: SlotOptimizer;

  #learningRate: number;
  #beta: number;
  #probeX: number;
  #probeY: number;
  #step = 0;
  #lastGradientNorm = 0;

  constructor(config: Partial<VaeEngineConfig> = {}) {
    this.#config = { ...DEFAULT_VAE_CONFIG, ...config };
    this.#opt = new SlotOptimizer(this.#config.optimizer, this.#config.lrPolicy);
    const {
      mode,
      sampleCount,
      inputDim,
      hiddenDim,
      latentDim,
      learningRate,
      beta,
      probeX,
      probeY,
    } = this.#config;

    if (mode !== 'autoencoder' && mode !== 'vae') {
      throw new Error(`Unsupported mode "${String(mode)}"`);
    }
    if (!Number.isInteger(sampleCount) || sampleCount < 6) {
      throw new Error('sampleCount must be an integer >= 6');
    }
    if (!Number.isInteger(inputDim) || inputDim < 3) {
      throw new Error('inputDim must be an integer >= 3');
    }
    if (!Number.isInteger(hiddenDim) || hiddenDim < 2) {
      throw new Error('hiddenDim must be an integer >= 2');
    }
    if (!Number.isInteger(latentDim) || latentDim < 2) {
      throw new Error('latentDim must be an integer >= 2');
    }
    if (!Number.isFinite(learningRate) || learningRate <= 0) {
      throw new Error('learningRate must be positive and finite');
    }
    if (!Number.isFinite(beta) || beta < 0) {
      throw new Error('beta must be non-negative and finite');
    }
    if (!Number.isFinite(probeX) || !Number.isFinite(probeY)) {
      throw new Error('probeX and probeY must be finite');
    }

    this.#learningRate = learningRate;
    this.#beta = beta;
    this.#probeX = probeX;
    this.#probeY = probeY;

    this.#inputs = new Float32Array(sampleCount * inputDim);
    this.#labels = new Int32Array(sampleCount);

    const rng = new Rng(this.#config.seed);
    this.generateDataset(rng);

    const D = inputDim;
    const H = hiddenDim;
    const Z = latentDim;

    this.WEnc1 = randnArray(D * H, 1 / Math.sqrt(D), rng);
    this.bEnc1 = randnArray(H, 0.05, rng);
    this.WMu = randnArray(H * Z, 1 / Math.sqrt(H), rng);
    this.bMu = new Float32Array(Z);
    this.WLogVar = randnArray(H * Z, 0.25 / Math.sqrt(H), rng);
    this.bLogVar = new Float32Array(Z).fill(-0.5);
    this.WDec1 = randnArray(Z * H, 1 / Math.sqrt(Z), rng);
    this.bDec1 = randnArray(H, 0.05, rng);
    this.WDec2 = randnArray(H * D, 1 / Math.sqrt(H), rng);
    this.bDec2 = new Float32Array(D);

    const paramCount = this.paramEntries().reduce((sum, [, arr]) => sum + arr.length, 0);
    this.#adamM = new Float32Array(paramCount);
    this.#adamV = new Float32Array(paramCount);
  }

  get step(): number {
    return this.#step;
  }

  evaluateLoss(fixedEps?: Float32Array): VaeLossBreakdown {
    const eps = this.resolveEps(fixedEps);
    const cache = this.forwardBatch(eps);
    return {
      totalLoss: cache.totalLoss,
      reconLoss: cache.reconLoss,
      klLoss: cache.klLoss,
    };
  }

  computeGradients(fixedEps?: Float32Array): VaeGradients {
    const N = this.#labels.length;
    const D = this.#config.inputDim;
    const H = this.#config.hiddenDim;
    const Z = this.#config.latentDim;
    const eps = this.resolveEps(fixedEps);
    const cache = this.forwardBatch(eps);

    const dWEnc1 = new Float32Array(D * H);
    const dbEnc1 = new Float32Array(H);
    const dWMu = new Float32Array(H * Z);
    const dbMu = new Float32Array(Z);
    const dWLogVar = new Float32Array(H * Z);
    const dbLogVar = new Float32Array(Z);
    const dWDec1 = new Float32Array(Z * H);
    const dbDec1 = new Float32Array(H);
    const dWDec2 = new Float32Array(H * D);
    const dbDec2 = new Float32Array(D);

    const invND = 2 / (N * D);
    const isVae = this.#config.mode === 'vae';
    const invNZ = isVae ? this.#beta / (N * Z) : 0;

    const dXHat = new Float64Array(D);
    const dhDec = new Float64Array(H);
    const dZ = new Float64Array(Z);
    const dhEnc = new Float64Array(H);

    for (let i = 0; i < N; i++) {
      const xOff = i * D;
      const hOff = i * H;
      const zOff = i * Z;

      for (let d = 0; d < D; d++) {
        const dx = (cache.xHat[xOff + d] - this.#inputs[xOff + d]) * invND;
        dXHat[d] = dx;
        dbDec2[d] += dx;
      }

      for (let h = 0; h < H; h++) {
        const aDec = cache.hDec[hOff + h];
        let acc = 0;
        for (let d = 0; d < D; d++) {
          dWDec2[h * D + d] += aDec * dXHat[d];
          acc += dXHat[d] * this.WDec2[h * D + d];
        }
        dhDec[h] = acc * (1 - aDec * aDec);
        dbDec1[h] += dhDec[h];
      }

      for (let z = 0; z < Z; z++) {
        const zVal = cache.z[zOff + z];
        let acc = 0;
        for (let h = 0; h < H; h++) {
          dWDec1[z * H + h] += zVal * dhDec[h];
          acc += dhDec[h] * this.WDec1[z * H + h];
        }
        dZ[z] = acc;
      }

      dhEnc.fill(0);
      for (let z = 0; z < Z; z++) {
        const muVal = cache.mu[zOff + z];
        const dMu = dZ[z] + invNZ * muVal;
        dbMu[z] += dMu;

        let dRawLv = 0;
        if (isVae) {
          const dLvRecon = dZ[z] * (0.5 * cache.std[zOff + z] * eps[zOff + z]);
          const dLvKl = 0.5 * invNZ * (Math.exp(cache.logVar[zOff + z]) - 1);
          const lvT = cache.lvTanh[zOff + z];
          dRawLv = (dLvRecon + dLvKl) * (1 - lvT * lvT);
          dbLogVar[z] += dRawLv;
        }

        for (let h = 0; h < H; h++) {
          const aEnc = cache.hEnc[hOff + h];
          dWMu[h * Z + z] += aEnc * dMu;
          dhEnc[h] += dMu * this.WMu[h * Z + z];
          if (isVae) {
            dWLogVar[h * Z + z] += aEnc * dRawLv;
            dhEnc[h] += dRawLv * this.WLogVar[h * Z + z];
          }
        }
      }

      for (let h = 0; h < H; h++) {
        const aEnc = cache.hEnc[hOff + h];
        const dzEnc = dhEnc[h] * (1 - aEnc * aEnc);
        dbEnc1[h] += dzEnc;
        for (let d = 0; d < D; d++) {
          dWEnc1[d * H + h] += this.#inputs[xOff + d] * dzEnc;
        }
      }
    }

    return {
      totalLoss: cache.totalLoss,
      reconLoss: cache.reconLoss,
      klLoss: cache.klLoss,
      dWEnc1,
      dbEnc1,
      dWMu,
      dbMu,
      dWLogVar,
      dbLogVar,
      dWDec1,
      dbDec1,
      dWDec2,
      dbDec2,
    };
  }

  trainStep(): number {
    const stepRng = new Rng((this.#config.seed + this.#step * STEP_RNG_STRIDE) >>> 0);
    const eps = this.sampleEps(stepRng);
    const grads = this.computeGradients(eps);

    const gradArrays: readonly [Float32Array, Float32Array][] = [
      [this.WEnc1, grads.dWEnc1],
      [this.bEnc1, grads.dbEnc1],
      [this.WMu, grads.dWMu],
      [this.bMu, grads.dbMu],
      [this.WLogVar, grads.dWLogVar],
      [this.bLogVar, grads.dbLogVar],
      [this.WDec1, grads.dWDec1],
      [this.bDec1, grads.dbDec1],
      [this.WDec2, grads.dWDec2],
      [this.bDec2, grads.dbDec2],
    ];

    this.#step++;
    this.#opt.beginStep(this.#learningRate);

    let normSq = 0;
    let offset = 0;
    for (const [param, grad] of gradArrays) {
      for (let i = 0; i < param.length; i++) {
        const g = grad[i];
        normSq += g * g;
        param[i] -= this.#opt.delta(offset, g, this.#adamM, this.#adamV);
        offset++;
      }
    }

    this.#lastGradientNorm = Math.sqrt(normSq);
    return this.evaluateLoss(new Float32Array(this.#labels.length * this.#config.latentDim)).totalLoss;
  }

  decodeLatent(latent: ArrayLike<number>): Float32Array {
    const Z = this.#config.latentDim;
    const H = this.#config.hiddenDim;
    const D = this.#config.inputDim;
    const hDec = new Float64Array(H);
    for (let h = 0; h < H; h++) {
      let sum = this.bDec1[h];
      for (let z = 0; z < Z; z++) {
        sum += (latent[z] ?? 0) * this.WDec1[z * H + h];
      }
      hDec[h] = Math.tanh(sum);
    }
    const out = new Float32Array(D);
    for (let d = 0; d < D; d++) {
      let sum = this.bDec2[d];
      for (let h = 0; h < H; h++) sum += hDec[h] * this.WDec2[h * D + d];
      out[d] = sum;
    }
    return out;
  }

  snapshot(): VaeSnapshot {
    const N = this.#labels.length;
    const D = this.#config.inputDim;
    const Z = this.#config.latentDim;
    const zeroEps = new Float32Array(N * Z);
    const cache = this.forwardBatch(zeroEps);

    const positions = new Float32Array(N * 3);
    const clusterSums = Array.from({ length: CLUSTER_COUNT }, () => [0, 0, 0, 0]);
    for (let i = 0; i < N; i++) {
      let errSq = 0;
      for (let d = 0; d < D; d++) {
        const diff = cache.xHat[i * D + d] - this.#inputs[i * D + d];
        errSq += diff * diff;
      }
      const sampleErr = errSq / D;
      const mx = cache.mu[i * Z];
      const my = cache.mu[i * Z + 1];
      positions[i * 3] = mx;
      positions[i * 3 + 1] = sampleErr;
      positions[i * 3 + 2] = my;

      const c = this.#labels[i] % CLUSTER_COUNT;
      clusterSums[c][0] += mx;
      clusterSums[c][1] += sampleErr;
      clusterSums[c][2] += my;
      clusterSums[c][3] += 1;
    }

    const ellipsoids: EllipsoidDescriptor[] = [];
    for (let c = 0; c < CLUSTER_COUNT; c++) {
      const count = clusterSums[c][3];
      if (count === 0) continue;
      const cx = clusterSums[c][0] / count;
      const cy = clusterSums[c][1] / count;
      const cz = clusterSums[c][2] / count;
      let vx = 0;
      let vz = 0;
      for (let i = 0; i < N; i++) {
        if (this.#labels[i] % CLUSTER_COUNT !== c) continue;
        const dx = positions[i * 3] - cx;
        const dz = positions[i * 3 + 2] - cz;
        vx += dx * dx;
        vz += dz * dz;
      }
      ellipsoids.push({
        center: [cx, cy, cz],
        axes: [
          Math.max(0.15, Math.sqrt(vx / count) * 1.5),
          0.12,
          Math.max(0.15, Math.sqrt(vz / count) * 1.5),
        ],
        colorKey: CLUSTER_COLORS[c],
      });
    }

    const probeLatent = new Float32Array(Z);
    probeLatent[0] = this.#probeX;
    probeLatent[1] = this.#probeY;

    return {
      kind: 'point-cloud',
      step: this.#step,
      positions,
      labels: this.#labels.slice(),
      ellipsoids,
      mode: this.#config.mode,
      totalLoss: cache.totalLoss,
      reconLoss: cache.reconLoss,
      klLoss: cache.klLoss,
      beta: this.#config.mode === 'vae' ? this.#beta : 0,
      gradientNorm: this.#lastGradientNorm,
      latentMu: new Float32Array(cache.mu),
      latentStd: new Float32Array(cache.std),
      inputs: this.#inputs.slice(),
      reconstructions: new Float32Array(cache.xHat),
      probeLatent,
      probeReconstruction: this.decodeLatent(probeLatent),
    };
  }

  topology(): AlgorithmDescriptor {
    return VAE_DESCRIPTOR;
  }

  getHyperparameters(): Readonly<Record<string, HyperparameterValue>> {
    return {
      learningRate: this.#learningRate,
      optimizer: this.#opt.kind,
      lrPolicy: this.#opt.lrPolicy,
      beta: this.#beta,
      probeX: this.#probeX,
      probeY: this.#probeY,
    };
  }

  setHyperparameter(key: string, value: HyperparameterValue): void {
    if (this.#opt.setHyperparameter(key, value, this.#adamM, this.#adamV)) return;
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      throw new Error(`${key} must be a finite number`);
    }
    if (key === 'learningRate') {
      if (value <= 0) throw new Error('learningRate must be positive and finite');
      this.#learningRate = value;
      return;
    }
    if (key === 'beta') {
      if (value < 0) throw new Error('beta must be non-negative and finite');
      this.#beta = value;
      return;
    }
    if (key === 'probeX') {
      this.#probeX = value;
      return;
    }
    if (key === 'probeY') {
      this.#probeY = value;
      return;
    }
    throw new Error(`Unknown VAE hyperparameter "${key}"`);
  }

  getWeights(): AlgorithmWeights {
    const out: Record<string, Float32Array> = {
      step: new Float32Array([this.#step]),
      scalars: new Float32Array([this.#lastGradientNorm]),
      adamM: this.#adamM.slice(),
      adamV: this.#adamV.slice(),
    };
    for (const [key, arr] of this.paramEntries()) {
      out[key] = arr.slice();
    }
    return out;
  }

  getStageClocks(): StageClocks {
    return this.#opt.clocks;
  }

  setStageClocks(clocks: StageClocks): void {
    this.#opt.setClocks(clocks);
  }

  loadWeights(weights: AlgorithmWeights): void {
    const entries = this.paramEntries();
    const expected: readonly [string, Float32Array | null, number][] = [
      ['step', null, 1],
      ['scalars', null, 1],
      ...entries.map(([k, arr]): [string, Float32Array, number] => [k, arr, arr.length]),
      ['adamM', this.#adamM, this.#adamM.length],
      ['adamV', this.#adamV, this.#adamV.length],
    ];

    if (
      Object.keys(weights).length !== expected.length ||
      expected.some(([key]) => !Object.hasOwn(weights, key))
    ) {
      throw new Error(`Weights must contain exactly: ${expected.map(([k]) => k).join(', ')}`);
    }
    for (const [key, , len] of expected) {
      const arr = weights[key];
      if (!(arr instanceof Float32Array) || arr.length !== len) {
        throw new Error(`Weight "${key}" must be a Float32Array of length ${len}`);
      }
    }

    this.#step = weights.step[0];
    this.#opt.syncToStep(this.#step);
    this.#lastGradientNorm = weights.scalars[0];
    for (const [key, dest] of expected) {
      if (dest) dest.set(weights[key]);
    }
  }

  private paramEntries(): readonly [string, Float32Array][] {
    return [
      ['WEnc1', this.WEnc1],
      ['bEnc1', this.bEnc1],
      ['WMu', this.WMu],
      ['bMu', this.bMu],
      ['WLogVar', this.WLogVar],
      ['bLogVar', this.bLogVar],
      ['WDec1', this.WDec1],
      ['bDec1', this.bDec1],
      ['WDec2', this.WDec2],
      ['bDec2', this.bDec2],
    ];
  }

  private resolveEps(fixedEps?: Float32Array): Float32Array {
    const expectedLen = this.#labels.length * this.#config.latentDim;
    if (!fixedEps) return new Float32Array(expectedLen);
    if (fixedEps.length !== expectedLen) {
      throw new Error(`fixedEps must have length ${expectedLen}`);
    }
    return fixedEps;
  }

  private sampleEps(rng: Rng): Float32Array {
    const out = new Float32Array(this.#labels.length * this.#config.latentDim);
    if (this.#config.mode !== 'vae') return out;
    for (let i = 0; i < out.length; i++) out[i] = rng.gaussian();
    return out;
  }

  private generateDataset(rng: Rng): void {
    const N = this.#labels.length;
    const D = this.#config.inputDim;
    for (let i = 0; i < N; i++) {
      const cls = i % CLUSTER_COUNT;
      this.#labels[i] = cls;
      for (let d = 0; d < D; d++) {
        const group = d % CLUSTER_COUNT;
        const prototype = group === cls ? 1.2 : -0.6;
        this.#inputs[i * D + d] = prototype + rng.gaussian() * 0.12;
      }
    }
  }

  private forwardBatch(eps: Float32Array): VaeForwardCache {
    const N = this.#labels.length;
    const D = this.#config.inputDim;
    const H = this.#config.hiddenDim;
    const Z = this.#config.latentDim;
    const isVae = this.#config.mode === 'vae';

    const hEnc = new Float64Array(N * H);
    const mu = new Float64Array(N * Z);
    const lvTanh = new Float64Array(N * Z);
    const logVar = new Float64Array(N * Z);
    const std = new Float64Array(N * Z);
    const z = new Float64Array(N * Z);
    const hDec = new Float64Array(N * H);
    const xHat = new Float64Array(N * D);

    let reconSqSum = 0;
    let klSum = 0;

    for (let i = 0; i < N; i++) {
      const xOff = i * D;
      const hOff = i * H;
      const zOff = i * Z;

      for (let h = 0; h < H; h++) {
        let sum = this.bEnc1[h];
        for (let d = 0; d < D; d++) sum += this.#inputs[xOff + d] * this.WEnc1[d * H + h];
        hEnc[hOff + h] = Math.tanh(sum);
      }

      for (let zIdx = 0; zIdx < Z; zIdx++) {
        let mSum = this.bMu[zIdx];
        let lSum = this.bLogVar[zIdx];
        for (let h = 0; h < H; h++) {
          const a = hEnc[hOff + h];
          mSum += a * this.WMu[h * Z + zIdx];
          if (isVae) lSum += a * this.WLogVar[h * Z + zIdx];
        }
        mu[zOff + zIdx] = mSum;
        if (isVae) {
          const lvt = Math.tanh(lSum / LOGVAR_BOUND);
          const lv = LOGVAR_BOUND * lvt;
          const sd = Math.exp(0.5 * lv);
          lvTanh[zOff + zIdx] = lvt;
          logVar[zOff + zIdx] = lv;
          std[zOff + zIdx] = sd;
          z[zOff + zIdx] = mSum + sd * eps[zOff + zIdx];
          klSum += -0.5 * (1 + lv - mSum * mSum - Math.exp(lv));
        } else {
          z[zOff + zIdx] = mSum;
        }
      }

      for (let h = 0; h < H; h++) {
        let sum = this.bDec1[h];
        for (let zIdx = 0; zIdx < Z; zIdx++) {
          sum += z[zOff + zIdx] * this.WDec1[zIdx * H + h];
        }
        hDec[hOff + h] = Math.tanh(sum);
      }

      for (let d = 0; d < D; d++) {
        let sum = this.bDec2[d];
        for (let h = 0; h < H; h++) sum += hDec[hOff + h] * this.WDec2[h * D + d];
        xHat[xOff + d] = sum;
        const diff = sum - this.#inputs[xOff + d];
        reconSqSum += diff * diff;
      }
    }

    const reconLoss = reconSqSum / (N * D);
    const klLoss = isVae ? klSum / (N * Z) : 0;
    const effectiveBeta = isVae ? this.#beta : 0;

    return {
      hEnc,
      mu,
      lvTanh,
      logVar,
      std,
      z,
      hDec,
      xHat,
      reconLoss,
      klLoss,
      totalLoss: reconLoss + effectiveBeta * klLoss,
    };
  }
}

function randnArray(len: number, scale: number, rng: Rng): Float32Array {
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) out[i] = rng.gaussian() * scale;
  return out;
}
