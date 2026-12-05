import type {
  AlgorithmDescriptor,
  DecisionGridDescriptor,
  DecisionPlaneDescriptor,
  HyperparameterValue,
  PaletteColorKey,
  PointCloudPayload,
} from '../../telemetry/types';
import type { AlgorithmEngine, AlgorithmWeights, BaselinePointCloudConsumer } from '../engine';
import { Rng } from '../rng';

export type ClassificationMode = 'binary' | 'multiclass';
export type ClassificationDataset = 'blobs' | 'moons';

export interface LogisticEngineConfig {
  readonly seed: number;
  readonly learningRate: number;
  readonly l2: number;
  readonly sampleCount: number;
  readonly mode: ClassificationMode;
  readonly dataset: ClassificationDataset;
  readonly threshold: number;
}

export const DEFAULT_LOGISTIC_CONFIG: LogisticEngineConfig = {
  seed: 7331,
  learningRate: 0.12,
  l2: 0.001,
  sampleCount: 120,
  mode: 'multiclass',
  dataset: 'blobs',
  threshold: 0.5,
};

export interface LogisticSnapshot extends PointCloudPayload {
  readonly accuracy: number;
  readonly logLoss: number;
  readonly gradientNorm: number;
  readonly confusionMatrix: Int32Array;
  readonly probabilities: Float32Array;
  readonly predicted: Int32Array;
  readonly converged: boolean;
}

export const LOGISTIC_DESCRIPTOR: AlgorithmDescriptor = {
  id: 'logistic-softmax',
  name: 'Logistic Regression & Softmax Classifier',
  shortName: 'Logistic',
  wave: 1,
  category: 'classification',
  description: 'Binary logistic regression and multiclass softmax with sweeping decision boundaries.',
  supportedViews: ['point-cloud'],
  hyperparameters: [
    {
      kind: 'select',
      key: 'mode',
      label: 'Classifier mode',
      options: [
        { value: 'multiclass', label: 'Multiclass Softmax' },
        { value: 'binary', label: 'Binary Logistic' },
      ],
      defaultValue: DEFAULT_LOGISTIC_CONFIG.mode,
    },
    {
      kind: 'select',
      key: 'dataset',
      label: 'Dataset',
      options: [
        { value: 'blobs', label: 'Gaussian Blobs' },
        { value: 'moons', label: 'Interleaving Moons' },
      ],
      defaultValue: DEFAULT_LOGISTIC_CONFIG.dataset,
    },
    {
      kind: 'number',
      key: 'learningRate',
      label: 'Learning rate',
      min: 0.001,
      max: 1,
      step: 0.001,
      defaultValue: DEFAULT_LOGISTIC_CONFIG.learningRate,
      logScale: true,
    },
    {
      kind: 'number',
      key: 'threshold',
      label: 'Decision threshold',
      min: 0.05,
      max: 0.95,
      step: 0.01,
      defaultValue: DEFAULT_LOGISTIC_CONFIG.threshold,
    },
  ],
  defaultHyperparams: {
    mode: DEFAULT_LOGISTIC_CONFIG.mode,
    dataset: DEFAULT_LOGISTIC_CONFIG.dataset,
    learningRate: DEFAULT_LOGISTIC_CONFIG.learningRate,
    threshold: DEFAULT_LOGISTIC_CONFIG.threshold,
  },
};

const DECISION_GRID_SIZE = 21;
const DECISION_PLANE_COLORS: readonly PaletteColorKey[] = ['cyan', 'amber', 'magenta'];

/** Full-batch binary logistic or multiclass softmax classifier with L2 penalty. */
export class LogisticEngine
  implements AlgorithmEngine<LogisticSnapshot, AlgorithmDescriptor>, BaselinePointCloudConsumer
{
  readonly #config: LogisticEngineConfig;
  #features: Float32Array;
  #labels: Int32Array;
  #externalTokenLabels: readonly string[] | undefined;
  #weights: Float32Array;
  #mode: ClassificationMode;
  #dataset: ClassificationDataset;
  #classCount: number;
  #outputCount: number;
  #learningRate: number;
  #threshold: number;
  #step = 0;
  #lastLogLoss = 0;
  #lastGradientNorm = 0;

  constructor(config: Partial<LogisticEngineConfig> = {}) {
    this.#config = { ...DEFAULT_LOGISTIC_CONFIG, ...config };
    if (!Number.isFinite(this.#config.learningRate) || this.#config.learningRate <= 0) {
      throw new Error('learningRate must be positive and finite');
    }
    if (
      !Number.isFinite(this.#config.threshold) ||
      this.#config.threshold <= 0 ||
      this.#config.threshold >= 1
    ) {
      throw new Error('threshold must be between 0 and 1');
    }
    if (this.#config.sampleCount < 4) throw new Error('sampleCount must be at least 4');
    this.#mode = this.#config.mode;
    this.#dataset = this.#config.dataset;
    this.#learningRate = this.#config.learningRate;
    this.#threshold = this.#config.threshold;
    this.#features = new Float32Array(this.#config.sampleCount * 2);
    this.#labels = new Int32Array(this.#config.sampleCount);
    this.#classCount = 2;
    this.#outputCount = 1;
    this.#weights = new Float32Array(3);
    this.rebuildProblem();
  }

  get step(): number {
    return this.#step;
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
    this.#labels = new Int32Array(count);
    for (let i = 0; i < count; i++) {
      this.#features[i * 2] = positions3D[i * 3];
      this.#features[i * 2 + 1] = positions3D[i * 3 + 2];
      this.#labels[i] =
        this.#mode === 'binary'
          ? labels[i] === 0
            ? 1
            : 0
          : Math.max(0, Math.min(this.#classCount - 1, labels[i]));
    }
    this.#externalTokenLabels = tokenLabels ? [...tokenLabels] : undefined;
    this.#lastLogLoss = this.evaluate().logLoss;
    this.#lastGradientNorm = norm(this.gradient());
  }

  clearExternalCloud(): void {
    this.#externalTokenLabels = undefined;
    this.rebuildProblem();
  }

  trainStep(): number {
    const gradient = this.gradient();
    for (let i = 0; i < this.#weights.length; i++) {
      this.#weights[i] -= this.#learningRate * gradient[i];
    }
    this.#step++;
    this.#lastGradientNorm = norm(gradient);
    this.#lastLogLoss = this.evaluate().logLoss;
    return this.#lastLogLoss;
  }

  snapshot(): LogisticSnapshot {
    const evaluation = this.evaluate();
    const predicted = new Int32Array(this.#labels.length);
    const highlighted: number[] = [];
    for (let i = 0; i < predicted.length; i++) {
      predicted[i] = this.predict(evaluation.probabilities, i);
      if (predicted[i] !== this.#labels[i]) highlighted.push(i);
    }
    const classCount = this.#classCount;
    const confusionMatrix = new Int32Array(classCount * classCount);
    for (let i = 0; i < predicted.length; i++) {
      confusionMatrix[this.#labels[i] * classCount + predicted[i]]++;
    }

    const positions = new Float32Array(this.#labels.length * 3);
    for (let i = 0; i < this.#labels.length; i++) {
      const prob =
        this.#mode === 'binary'
          ? evaluation.probabilities[i]
          : evaluation.probabilities[i * classCount + this.#labels[i]];
      positions[i * 3] = this.#features[i * 2];
      positions[i * 3 + 1] = 0.25 + prob * 2.2;
      positions[i * 3 + 2] = this.#features[i * 2 + 1];
    }

    const boundary = this.buildDecisionBoundaries();
    const decisionGrid = this.buildDecisionGrid();

    this.#lastLogLoss = evaluation.logLoss;
    return {
      kind: 'point-cloud',
      step: this.#step,
      positions,
      labels: this.#labels.slice(),
      ...(this.#externalTokenLabels ? { pointLabels: [...this.#externalTokenLabels] } : {}),
      highlighted,
      ...boundary,
      decisionGrid,
      accuracy: evaluation.correct / this.#labels.length,
      logLoss: evaluation.logLoss,
      gradientNorm: this.#lastGradientNorm,
      confusionMatrix,
      probabilities: evaluation.probabilities,
      predicted,
      converged: this.#step > 0 && this.#lastGradientNorm < 0.02,
    };
  }

  topology(): AlgorithmDescriptor {
    return LOGISTIC_DESCRIPTOR;
  }

  getHyperparameters(): Readonly<Record<string, HyperparameterValue>> {
    return {
      mode: this.#mode,
      dataset: this.#dataset,
      learningRate: this.#learningRate,
      threshold: this.#threshold,
    };
  }

  setHyperparameter(key: string, value: HyperparameterValue): void {
    if (key === 'mode') {
      if (value !== 'binary' && value !== 'multiclass') {
        throw new Error(`Invalid logistic mode "${String(value)}"`);
      }
      if (value !== this.#mode) {
        this.#mode = value;
        this.rebuildProblem();
      }
      return;
    }
    if (key === 'dataset') {
      if (value !== 'blobs' && value !== 'moons') {
        throw new Error(`Invalid logistic dataset "${String(value)}"`);
      }
      if (value !== this.#dataset) {
        this.#dataset = value;
        this.rebuildProblem();
      }
      return;
    }
    if (key === 'learningRate') {
      if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
        throw new Error('learningRate must be positive and finite');
      }
      this.#learningRate = value;
      return;
    }
    if (key === 'threshold') {
      if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0 || value >= 1) {
        throw new Error('threshold must be between 0 and 1');
      }
      this.#threshold = value;
      return;
    }
    throw new Error(`Unknown logistic hyperparameter "${key}"`);
  }

  getWeights(): AlgorithmWeights {
    return {
      step: new Float32Array([this.#step]),
      weights: this.#weights.slice(),
    };
  }

  loadWeights(weights: AlgorithmWeights): void {
    if (
      Object.keys(weights).length !== 2 ||
      !Object.hasOwn(weights, 'step') ||
      !Object.hasOwn(weights, 'weights')
    ) {
      throw new Error('Weights must contain exactly: step, weights');
    }
    if (!(weights.step instanceof Float32Array) || weights.step.length !== 1) {
      throw new Error('Weight "step" must be a Float32Array of length 1');
    }
    if (
      !(weights.weights instanceof Float32Array) ||
      weights.weights.length !== this.#weights.length
    ) {
      throw new Error(`Weight "weights" must be a Float32Array of length ${this.#weights.length}`);
    }
    this.#step = weights.step[0];
    this.#weights.set(weights.weights);
    this.#lastLogLoss = this.evaluate().logLoss;
    this.#lastGradientNorm = norm(this.gradient());
  }

  private rebuildProblem(): void {
    this.#step = 0;
    this.#classCount =
      this.#mode === 'binary' || this.#dataset === 'moons' ? 2 : 3;
    this.#outputCount = this.#mode === 'binary' ? 1 : this.#classCount;
    this.#weights = new Float32Array(this.#outputCount * 3);

    const rng = new Rng(this.#config.seed);
    this.#features = new Float32Array(this.#config.sampleCount * 2);
    this.#labels = new Int32Array(this.#config.sampleCount);
    const centers = this.blobCenters();
    if (this.#dataset === 'moons') this.generateMoons(rng);
    else this.generateBlobs(rng, centers);
    this.initializeAdversarialWeights(rng, centers);
    this.#lastLogLoss = this.evaluate().logLoss;
    this.#lastGradientNorm = norm(this.gradient());
  }

  private blobCenters(): readonly [number, number][] {
    return this.#classCount === 2
      ? [
          [-0.9, -0.6],
          [0.9, 0.6],
        ]
      : [
          [-1.2, -0.7],
          [1.2, -0.55],
          [0, 1.15],
        ];
  }

  private generateBlobs(rng: Rng, centers: readonly [number, number][]): void {
    for (let i = 0; i < this.#labels.length; i++) {
      const label = i % this.#classCount;
      this.#labels[i] = label;
      this.#features[i * 2] = centers[label][0] + rng.gaussian() * 0.34;
      this.#features[i * 2 + 1] = centers[label][1] + rng.gaussian() * 0.34;
    }
  }

  private initializeAdversarialWeights(rng: Rng, centers: readonly [number, number][]): void {
    if (this.#mode === 'binary') {
      this.#weights[0] = 0.65;
      this.#weights[1] = -1.55 + rng.gaussian() * 0.15;
      this.#weights[2] = 1.35 + rng.gaussian() * 0.15;
      return;
    }
    for (let c = 0; c < this.#classCount; c++) {
      const [cx, cz] = centers[c] ?? [Math.cos((2 * Math.PI * c) / this.#classCount), Math.sin((2 * Math.PI * c) / this.#classCount)];
      const angle = Math.atan2(cz, cx) + 2.55;
      this.#weights[c * 3] = 0.25 * (c - 1);
      this.#weights[c * 3 + 1] = 1.5 * Math.cos(angle);
      this.#weights[c * 3 + 2] = 1.5 * Math.sin(angle);
    }
  }

  private buildDecisionBoundaries(): {
    readonly planeNormal?: readonly [number, number, number];
    readonly planeOffset?: number;
    readonly decisionPlanes?: readonly DecisionPlaneDescriptor[];
  } {
    if (this.#mode === 'binary') {
      const logitThresh = Math.log(this.#threshold / (1 - this.#threshold));
      return {
        planeNormal: [this.#weights[1], 0, this.#weights[2]],
        planeOffset: this.#weights[0] - logitThresh,
      };
    }
    const decisionPlanes: DecisionPlaneDescriptor[] = [];
    let pairIdx = 0;
    for (let a = 0; a < this.#classCount; a++) {
      for (let b = a + 1; b < this.#classCount; b++) {
        decisionPlanes.push({
          normal: [
            this.#weights[a * 3 + 1] - this.#weights[b * 3 + 1],
            0,
            this.#weights[a * 3 + 2] - this.#weights[b * 3 + 2],
          ],
          offset: this.#weights[a * 3] - this.#weights[b * 3],
          colorKey: DECISION_PLANE_COLORS[pairIdx % DECISION_PLANE_COLORS.length],
        });
        pairIdx++;
      }
    }
    return { decisionPlanes };
  }

  private buildDecisionGrid(): DecisionGridDescriptor {
    const width = DECISION_GRID_SIZE;
    const depth = DECISION_GRID_SIZE;
    const xRange: readonly [number, number] = [-2.6, 2.6];
    const zRange: readonly [number, number] = [-2.6, 2.6];
    const classes = new Int32Array(width * depth);
    const confidences = new Float32Array(width * depth);
    const scores = new Float32Array(this.#classCount);

    for (let r = 0; r < depth; r++) {
      const z = zRange[0] + ((zRange[1] - zRange[0]) * r) / (depth - 1);
      for (let c = 0; c < width; c++) {
        const x = xRange[0] + ((xRange[1] - xRange[0]) * c) / (width - 1);
        const idx = r * width + c;
        if (this.#mode === 'binary') {
          const p = sigmoid(this.#weights[0] + this.#weights[1] * x + this.#weights[2] * z);
          classes[idx] = p >= this.#threshold ? 1 : 0;
          const denom = Math.max(this.#threshold, 1 - this.#threshold);
          confidences[idx] = Math.min(1, Math.abs(p - this.#threshold) / denom);
        } else {
          let max = -Infinity;
          for (let cls = 0; cls < this.#classCount; cls++) {
            const s =
              this.#weights[cls * 3] +
              this.#weights[cls * 3 + 1] * x +
              this.#weights[cls * 3 + 2] * z;
            scores[cls] = s;
            if (s > max) max = s;
          }
          let sum = 0;
          for (let cls = 0; cls < this.#classCount; cls++) {
            scores[cls] = Math.exp(scores[cls] - max);
            sum += scores[cls];
          }
          let best = 0;
          let bestP = -1;
          let secondP = -1;
          for (let cls = 0; cls < this.#classCount; cls++) {
            const p = scores[cls] / sum;
            if (p > bestP) {
              secondP = bestP;
              bestP = p;
              best = cls;
            } else if (p > secondP) {
              secondP = p;
            }
          }
          classes[idx] = best;
          confidences[idx] = Math.max(0, Math.min(1, bestP - Math.max(0, secondP)));
        }
      }
    }
    return { width, depth, xRange, zRange, classes, confidences };
  }

  private generateMoons(rng: Rng): void {
    for (let i = 0; i < this.#labels.length; i++) {
      const label = i & 1;
      const angle = (Math.floor(i / 2) / Math.ceil(this.#labels.length / 2)) * Math.PI;
      const x = label === 0 ? Math.cos(angle) - 0.5 : -Math.cos(angle) + 0.5;
      const y = label === 0 ? Math.sin(angle) : -Math.sin(angle) + 0.45;
      this.#labels[i] = label;
      this.#features[i * 2] = x + rng.gaussian() * 0.06;
      this.#features[i * 2 + 1] = y + rng.gaussian() * 0.06;
    }
  }

  private gradient(): Float32Array {
    const gradient = new Float32Array(this.#weights.length);
    const probabilities = this.evaluate().probabilities;
    for (let i = 0; i < this.#labels.length; i++) {
      const x = this.#features[i * 2];
      const y = this.#features[i * 2 + 1];
      if (this.#mode === 'binary') {
        const error = probabilities[i] - this.#labels[i];
        gradient[0] += error;
        gradient[1] += error * x;
        gradient[2] += error * y;
      } else {
        for (let c = 0; c < this.#classCount; c++) {
          const error =
            probabilities[i * this.#classCount + c] - (c === this.#labels[i] ? 1 : 0);
          gradient[c * 3] += error;
          gradient[c * 3 + 1] += error * x;
          gradient[c * 3 + 2] += error * y;
        }
      }
    }
    const scale = 1 / this.#labels.length;
    for (let i = 0; i < gradient.length; i++) {
      gradient[i] *= scale;
      if (i % 3 !== 0) gradient[i] += this.#config.l2 * this.#weights[i];
    }
    return gradient;
  }

  private evaluate(): { probabilities: Float32Array; logLoss: number; correct: number } {
    const probabilities = new Float32Array(
      this.#labels.length * (this.#mode === 'binary' ? 1 : this.#classCount),
    );
    let logLoss = 0;
    let correct = 0;
    for (let i = 0; i < this.#labels.length; i++) {
      const x = this.#features[i * 2];
      const y = this.#features[i * 2 + 1];
      if (this.#mode === 'binary') {
        const logit = this.#weights[0] + this.#weights[1] * x + this.#weights[2] * y;
        const probability = sigmoid(logit);
        probabilities[i] = probability;
        const target = this.#labels[i];
        logLoss -= target * Math.log(Math.max(probability, 1e-7));
        logLoss -= (1 - target) * Math.log(Math.max(1 - probability, 1e-7));
        correct += (probability >= this.#threshold ? 1 : 0) === target ? 1 : 0;
      } else {
        let max = -Infinity;
        for (let c = 0; c < this.#classCount; c++) {
          const score = this.#weights[c * 3] + this.#weights[c * 3 + 1] * x +
            this.#weights[c * 3 + 2] * y;
          probabilities[i * this.#classCount + c] = score;
          if (score > max) max = score;
        }
        let sum = 0;
        for (let c = 0; c < this.#classCount; c++) {
          const probability = Math.exp(probabilities[i * this.#classCount + c] - max);
          probabilities[i * this.#classCount + c] = probability;
          sum += probability;
        }
        for (let c = 0; c < this.#classCount; c++) {
          probabilities[i * this.#classCount + c] /= sum;
        }
        const target = this.#labels[i];
        logLoss -= Math.log(Math.max(probabilities[i * this.#classCount + target], 1e-7));
        let best = 0;
        for (let c = 1; c < this.#classCount; c++) {
          if (
            probabilities[i * this.#classCount + c] >
            probabilities[i * this.#classCount + best]
          ) {
            best = c;
          }
        }
        correct += best === target ? 1 : 0;
      }
    }
    return { probabilities, logLoss: logLoss / this.#labels.length, correct };
  }

  private predict(probabilities: Float32Array, index: number): number {
    if (this.#mode === 'binary') {
      return probabilities[index] >= this.#threshold ? 1 : 0;
    }
    let best = 0;
    for (let c = 1; c < this.#classCount; c++) {
      if (
        probabilities[index * this.#classCount + c] >
        probabilities[index * this.#classCount + best]
      ) {
        best = c;
      }
    }
    return best;
  }
}

function sigmoid(value: number): number {
  if (value >= 0) return 1 / (1 + Math.exp(-value));
  const exponential = Math.exp(value);
  return exponential / (1 + exponential);
}

function norm(values: Float32Array): number {
  let sum = 0;
  for (const value of values) sum += value * value;
  return Math.sqrt(sum);
}
