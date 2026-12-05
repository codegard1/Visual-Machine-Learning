import type {
  AlgorithmDescriptor,
  HyperparameterValue,
  PointCloudPayload,
} from '../../telemetry/types';
import type { AlgorithmEngine, AlgorithmWeights, BaselinePointCloudConsumer } from '../engine';
import { Rng } from '../rng';

export type SvmKernel = 'linear' | 'rbf';
export type SvmDataset = 'blobs' | 'moons';

export interface SvmEngineConfig {
  readonly seed: number;
  readonly kernel: SvmKernel;
  readonly dataset: SvmDataset;
  readonly sampleCount: number;
  readonly c: number;
  readonly gamma: number;
  readonly tolerance: number;
  readonly epsilon: number;
}

export const DEFAULT_SVM_CONFIG: SvmEngineConfig = {
  seed: 1618,
  kernel: 'linear',
  dataset: 'blobs',
  sampleCount: 100,
  c: 4,
  gamma: 1.2,
  tolerance: 1e-3,
  epsilon: 1e-5,
};

export interface SvmSnapshot extends PointCloudPayload {
  readonly accuracy: number;
  readonly hingeLoss: number;
  readonly margin: number;
  readonly supportVectorCount: number;
  readonly supportVectorIndices: readonly number[];
  readonly alphas: Float32Array;
  readonly decisionValues: Float32Array;
}

export const SVM_DESCRIPTOR: AlgorithmDescriptor = {
  id: 'svm-kernels',
  name: 'Support Vector Machine (Linear & RBF Kernel)',
  shortName: 'SVM',
  wave: 2,
  category: 'classification',
  description: 'Sequential minimal optimization for linear and RBF-kernel binary SVMs.',
  supportedViews: ['point-cloud'],
  hyperparameters: [
    {
      kind: 'number',
      key: 'c',
      label: 'Regularization C',
      min: 0.01,
      max: 100,
      step: 0.01,
      defaultValue: DEFAULT_SVM_CONFIG.c,
      logScale: true,
    },
    {
      kind: 'number',
      key: 'gamma',
      label: 'RBF gamma',
      min: 0.01,
      max: 10,
      step: 0.01,
      defaultValue: DEFAULT_SVM_CONFIG.gamma,
      logScale: true,
    },
  ],
  defaultHyperparams: {
    c: DEFAULT_SVM_CONFIG.c,
    gamma: DEFAULT_SVM_CONFIG.gamma,
  },
};

/** Binary kernel SVM trained by deterministic sequential minimal optimization. */
export class SvmEngine
  implements AlgorithmEngine<SvmSnapshot, AlgorithmDescriptor>, BaselinePointCloudConsumer
{
  readonly #config: SvmEngineConfig;
  #features: Float32Array;
  #labels: Float32Array;
  #alphas: Float32Array;
  #externalTokenLabels: readonly string[] | undefined;
  #c: number;
  #gamma: number;
  #bias = 0;
  #step = 0;

  constructor(config: Partial<SvmEngineConfig> = {}) {
    this.#config = { ...DEFAULT_SVM_CONFIG, ...config };
    if (this.#config.sampleCount < 4) throw new Error('sampleCount must be at least 4');
    if (!Number.isFinite(this.#config.c) || this.#config.c <= 0) {
      throw new Error('c must be positive and finite');
    }
    if (!Number.isFinite(this.#config.gamma) || this.#config.gamma <= 0) {
      throw new Error('gamma must be positive and finite');
    }
    this.#c = this.#config.c;
    this.#gamma = this.#config.gamma;
    this.#features = new Float32Array(this.#config.sampleCount * 2);
    this.#labels = new Float32Array(this.#config.sampleCount);
    this.#alphas = new Float32Array(this.#config.sampleCount);
    this.generateData(new Rng(this.#config.seed));
  }

  setExternalCloud(
    positions3D: Float32Array,
    labels: Int32Array,
    tokenLabels?: readonly string[],
  ): void {
    if (labels.length < 4 || positions3D.length < labels.length * 3) {
      throw new Error('External cloud requires at least 4 3D points');
    }
    const count = labels.length;
    this.#features = new Float32Array(count * 2);
    this.#labels = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      this.#features[i * 2] = positions3D[i * 3];
      this.#features[i * 2 + 1] = positions3D[i * 3 + 2];
      this.#labels[i] = labels[i] === 0 ? 1 : -1;
    }
    if (this.#alphas.length !== count) {
      this.#alphas = new Float32Array(count);
      this.#bias = 0;
    }
    this.#externalTokenLabels = tokenLabels ? [...tokenLabels] : undefined;
  }

  clearExternalCloud(): void {
    this.#externalTokenLabels = undefined;
    this.#features = new Float32Array(this.#config.sampleCount * 2);
    this.#labels = new Float32Array(this.#config.sampleCount);
    this.#alphas = new Float32Array(this.#config.sampleCount);
    this.#bias = 0;
    this.#step = 0;
    this.generateData(new Rng(this.#config.seed));
  }

  get step(): number {
    return this.#step;
  }

  trainStep(): number {
    for (let i = 0; i < this.#labels.length; i++) {
      const errorI = this.decision(i) - this.#labels[i];
      const violates =
        (this.#labels[i] * errorI < -this.#config.tolerance && this.#alphas[i] < this.#c) ||
        (this.#labels[i] * errorI > this.#config.tolerance && this.#alphas[i] > 0);
      if (!violates) continue;

      let bestJ = -1;
      let largestErrorDelta = -1;
      for (let j = 0; j < this.#labels.length; j++) {
        if (j === i) continue;
        const delta = Math.abs(errorI - (this.decision(j) - this.#labels[j]));
        if (delta > largestErrorDelta) {
          largestErrorDelta = delta;
          bestJ = j;
        }
      }
      if (bestJ >= 0) this.updatePair(i, bestJ);
    }
    this.#step++;
    return this.hingeLoss();
  }

  snapshot(): SvmSnapshot {
    const decisionValues = new Float32Array(this.#labels.length);
    const predicted = new Int32Array(this.#labels.length);
    const supportVectorIndices: number[] = [];
    let correct = 0;
    for (let i = 0; i < this.#labels.length; i++) {
      decisionValues[i] = this.decision(i);
      predicted[i] = decisionValues[i] >= 0 ? 1 : -1;
      if (predicted[i] === this.#labels[i]) correct++;
      if (this.#alphas[i] > this.#config.epsilon) supportVectorIndices.push(i);
    }

    const positions = new Float32Array(this.#labels.length * 3);
    const labels = new Int32Array(this.#labels.length);
    for (let i = 0; i < this.#labels.length; i++) {
      positions[i * 3] = this.#features[i * 2];
      positions[i * 3 + 1] = decisionValues[i];
      positions[i * 3 + 2] = this.#features[i * 2 + 1];
      labels[i] = this.#labels[i] === 1 ? 1 : 0;
    }
    const [w0, w1, norm] = this.linearNormal();
    return {
      kind: 'point-cloud',
      step: this.#step,
      positions,
      labels,
      ...(this.#externalTokenLabels ? { pointLabels: [...this.#externalTokenLabels] } : {}),
      highlighted: supportVectorIndices,
      planeNormal: this.#config.kernel === 'linear' ? [w0, -1, w1] : undefined,
      planeOffset: this.#config.kernel === 'linear' ? -this.#bias : undefined,
      accuracy: correct / this.#labels.length,
      hingeLoss: this.hingeLoss(),
      margin: norm > 0 ? 2 / norm : Number.POSITIVE_INFINITY,
      supportVectorCount: supportVectorIndices.length,
      supportVectorIndices,
      alphas: this.#alphas.slice(),
      decisionValues,
    };
  }

  topology(): AlgorithmDescriptor {
    return SVM_DESCRIPTOR;
  }

  getHyperparameters(): Readonly<Record<string, HyperparameterValue>> {
    return { c: this.#c, gamma: this.#gamma };
  }

  setHyperparameter(key: string, value: HyperparameterValue): void {
    if (key !== 'c' && key !== 'gamma') throw new Error(`Unknown SVM hyperparameter "${key}"`);
    if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
      throw new Error(`${key} must be positive and finite`);
    }
    if (key === 'c') {
      this.#c = value;
      if (this.#alphas.some((alpha) => alpha > value)) {
        // Re-feasible dual variables so box constraints 0 <= alpha_i <= C stay satisfied.
        this.#alphas.fill(0);
        this.#bias = 0;
      }
    } else {
      this.#gamma = value;
    }
  }

  getWeights(): AlgorithmWeights {
    return {
      step: new Float32Array([this.#step]),
      alphas: this.#alphas.slice(),
      bias: new Float32Array([this.#bias]),
    };
  }

  loadWeights(weights: AlgorithmWeights): void {
    const destinations: Record<string, Float32Array> = {
      step: new Float32Array(1),
      alphas: this.#alphas,
      bias: new Float32Array(1),
    };
    const keys = Object.keys(destinations);
    if (Object.keys(weights).length !== keys.length || keys.some((key) => !Object.hasOwn(weights, key))) {
      throw new Error(`Weights must contain exactly: ${keys.join(', ')}`);
    }
    for (const key of keys) {
      if (!(weights[key] instanceof Float32Array) || weights[key].length !== destinations[key].length) {
        throw new Error(`Weight "${key}" must be a Float32Array of length ${destinations[key].length}`);
      }
    }
    this.#step = weights.step[0];
    this.#alphas.set(weights.alphas);
    this.#bias = weights.bias[0];
  }

  private generateData(rng: Rng): void {
    if (this.#config.dataset === 'moons') {
      for (let i = 0; i < this.#labels.length; i++) {
        const label = i & 1;
        const angle = (Math.floor(i / 2) / Math.ceil(this.#labels.length / 2)) * Math.PI;
        const x = label === 0 ? Math.cos(angle) - 0.5 : -Math.cos(angle) + 0.5;
        const y = label === 0 ? Math.sin(angle) - 0.15 : -Math.sin(angle) + 0.6;
        this.#features[i * 2] = x + rng.gaussian() * 0.04;
        this.#features[i * 2 + 1] = y + rng.gaussian() * 0.04;
        this.#labels[i] = label === 0 ? -1 : 1;
      }
      return;
    }
    for (let i = 0; i < this.#labels.length; i++) {
      const label = i & 1;
      this.#features[i * 2] = (label === 0 ? -1.2 : 1.2) + rng.gaussian() * 0.38;
      this.#features[i * 2 + 1] = (label === 0 ? -0.6 : 0.6) + rng.gaussian() * 0.38;
      this.#labels[i] = label === 0 ? -1 : 1;
    }
  }

  private decision(index: number): number {
    let value = this.#bias;
    for (let j = 0; j < this.#labels.length; j++) {
      if (this.#alphas[j] <= 0) continue;
      value += this.#alphas[j] * this.#labels[j] * this.kernel(index, j);
    }
    return value;
  }

  private kernel(i: number, j: number): number {
    const ix = this.#features[i * 2];
    const iy = this.#features[i * 2 + 1];
    const jx = this.#features[j * 2];
    const jy = this.#features[j * 2 + 1];
    if (this.#config.kernel === 'linear') return ix * jx + iy * jy;
    const dx = ix - jx;
    const dy = iy - jy;
    return Math.exp(-this.#gamma * (dx * dx + dy * dy));
  }

  private updatePair(i: number, j: number): boolean {
    const ai = this.#alphas[i];
    const aj = this.#alphas[j];
    if (i === j) return false;
    const yi = this.#labels[i];
    const yj = this.#labels[j];
    const ei = this.decision(i) - yi;
    const ej = this.decision(j) - yj;
    let low: number;
    let high: number;
    if (yi !== yj) {
      low = Math.max(0, aj - ai);
      high = Math.min(this.#c, this.#c + aj - ai);
    } else {
      low = Math.max(0, ai + aj - this.#c);
      high = Math.min(this.#c, ai + aj);
    }
    if (low >= high) return false;

    const eta = 2 * this.kernel(i, j) - this.kernel(i, i) - this.kernel(j, j);
    if (eta >= 0) return false;
    const nextJ = Math.min(high, Math.max(low, aj - (yj * (ei - ej)) / eta));
    if (Math.abs(nextJ - aj) < this.#config.epsilon * (nextJ + aj + this.#config.epsilon)) {
      return false;
    }
    const nextI = ai + yi * yj * (aj - nextJ);
    const oldBias = this.#bias;
    const b1 =
      oldBias -
      ei -
      yi * (nextI - ai) * this.kernel(i, i) -
      yj * (nextJ - aj) * this.kernel(i, j);
    const b2 =
      oldBias -
      ej -
      yi * (nextI - ai) * this.kernel(i, j) -
      yj * (nextJ - aj) * this.kernel(j, j);
    this.#alphas[i] = nextI;
    this.#alphas[j] = nextJ;
    if (nextI > 0 && nextI < this.#c) this.#bias = b1;
    else if (nextJ > 0 && nextJ < this.#c) this.#bias = b2;
    else this.#bias = (b1 + b2) / 2;
    return true;
  }

  private hingeLoss(): number {
    let loss = 0;
    for (let i = 0; i < this.#labels.length; i++) {
      loss += Math.max(0, 1 - this.#labels[i] * this.decision(i));
    }
    return loss / this.#labels.length;
  }

  private linearNormal(): [number, number, number] {
    let w0 = 0;
    let w1 = 0;
    for (let i = 0; i < this.#labels.length; i++) {
      const coefficient = this.#alphas[i] * this.#labels[i];
      w0 += coefficient * this.#features[i * 2];
      w1 += coefficient * this.#features[i * 2 + 1];
    }
    return [w0, w1, Math.hypot(w0, w1)];
  }
}
