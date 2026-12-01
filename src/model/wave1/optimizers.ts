import type {
  AlgorithmDescriptor,
  HyperparameterValue,
  LossSurfacePayload,
  OptimizerTrajectory,
} from '../../telemetry/types';
import type { AlgorithmEngine, AlgorithmWeights } from '../engine';
import { Rng } from '../rng';

export type OptimizerKind = 'sgd' | 'momentum' | 'rmsprop' | 'adam';

export interface OptimizerRun {
  readonly kind: OptimizerKind;
  readonly weights: Float32Array;
  readonly loss: number;
  readonly gradientNorm: number;
  readonly stepNorm: number;
  readonly r2: number;
}

export interface OptimizerSnapshot extends LossSurfacePayload {
  readonly metrics: readonly OptimizerRun[];
}

export interface OptimizerEngineConfig {
  readonly seed: number;
  readonly learningRate: number;
  readonly sampleCount: number;
  readonly gridSize: number;
  readonly range: number;
  readonly momentum: number;
  readonly rmsDecay: number;
  readonly epsilon: number;
}

export const DEFAULT_OPTIMIZER_CONFIG: OptimizerEngineConfig = {
  seed: 1337,
  learningRate: 0.08,
  sampleCount: 96,
  gridSize: 25,
  range: 3,
  momentum: 0.9,
  rmsDecay: 0.99,
  epsilon: 1e-8,
};

const RUNS: readonly { kind: OptimizerKind; label: string; colorKey: 'phosphor' | 'amber' | 'cyan' | 'magenta' }[] = [
  { kind: 'sgd', label: 'SGD', colorKey: 'phosphor' },
  { kind: 'momentum', label: 'Momentum', colorKey: 'amber' },
  { kind: 'rmsprop', label: 'RMSProp', colorKey: 'cyan' },
  { kind: 'adam', label: 'Adam', colorKey: 'magenta' },
];

interface OptimizerState {
  readonly weights: Float32Array;
  readonly velocity: Float32Array;
  readonly squareAverage: Float32Array;
  readonly firstMoment: Float32Array;
  readonly secondMoment: Float32Array;
  readonly history: number[];
  loss: number;
  gradientNorm: number;
  stepNorm: number;
  r2: number;
}

export const OPTIMIZER_DESCRIPTOR: AlgorithmDescriptor = {
  id: 'gradient-optimizers',
  name: 'Linear / Polynomial Regression & Optimizers',
  shortName: 'Optimizers',
  wave: 1,
  category: 'optimization',
  description: 'Compare SGD, Momentum, RMSProp, and Adam on a polynomial MSE surface.',
  supportedViews: ['loss-surface'],
  hyperparameters: [
    {
      kind: 'number',
      key: 'learningRate',
      label: 'Learning rate',
      min: 0.001,
      max: 0.5,
      step: 0.001,
      defaultValue: DEFAULT_OPTIMIZER_CONFIG.learningRate,
      logScale: true,
    },
  ],
  defaultHyperparams: { learningRate: DEFAULT_OPTIMIZER_CONFIG.learningRate },
};

/**
 * Fits y = w1*x + w2*x^2 on deterministic synthetic data and independently
 * advances SGD, Momentum, RMSProp, and Adam over the same MSE objective.
 */
export class OptimizerEngine implements AlgorithmEngine<OptimizerSnapshot, AlgorithmDescriptor> {
  readonly #config: OptimizerEngineConfig;
  readonly #features: Float32Array;
  readonly #targets: Float32Array;
  readonly #states: readonly OptimizerState[];
  #learningRate: number;
  #step = 0;

  constructor(config: Partial<OptimizerEngineConfig> = {}) {
    this.#config = { ...DEFAULT_OPTIMIZER_CONFIG, ...config };
    this.#learningRate = this.#config.learningRate;
    const rng = new Rng(this.#config.seed);
    this.#features = new Float32Array(this.#config.sampleCount * 2);
    this.#targets = new Float32Array(this.#config.sampleCount);
    for (let i = 0; i < this.#config.sampleCount; i++) {
      const x = rng.next() * 2 - 1;
      this.#features[i * 2] = x;
      this.#features[i * 2 + 1] = x * x;
      this.#targets[i] = 1.25 * x - 0.6 * x * x;
    }

    const initial = new Float32Array([-2.2, 1.8]);
    this.#states = RUNS.map(() => ({
      weights: initial.slice(),
      velocity: new Float32Array(2),
      squareAverage: new Float32Array(2),
      firstMoment: new Float32Array(2),
      secondMoment: new Float32Array(2),
      history: point(initial, this.loss(initial)),
      loss: this.loss(initial),
      gradientNorm: 0,
      stepNorm: 0,
      r2: 0,
    }));
  }

  get step(): number {
    return this.#step;
  }

  trainStep(): number {
    let totalLoss = 0;
    for (let i = 0; i < RUNS.length; i++) {
      const state = this.#states[i];
      const gradient = this.gradient(state.weights);
      const before = state.weights.slice();
      this.applyUpdate(RUNS[i].kind, state, gradient);
      const updatedLoss = this.loss(state.weights);
      totalLoss += updatedLoss;
      state.loss = updatedLoss;
      state.gradientNorm = Math.hypot(gradient[0], gradient[1]);
      state.stepNorm = Math.hypot(
        state.weights[0] - before[0],
        state.weights[1] - before[1],
      );
      state.r2 = this.rSquared(state.weights);
      state.history.push(...point(state.weights, updatedLoss));
    }
    this.#step++;
    return totalLoss / RUNS.length;
  }

  snapshot(): OptimizerSnapshot {
    const grid = this.#config.gridSize;
    const range = this.#config.range;
    const heights = new Float32Array(grid * grid);
    for (let row = 0; row < grid; row++) {
      const z = -range + (2 * range * row) / (grid - 1);
      for (let col = 0; col < grid; col++) {
        const x = -range + (2 * range * col) / (grid - 1);
        heights[row * grid + col] = this.loss(new Float32Array([x, z]));
      }
    }

    const trajectories: OptimizerTrajectory[] = RUNS.map((run, i) => {
      const state = this.#states[i];
      return {
        id: run.kind,
        label: run.label,
        colorKey: run.colorKey,
        points: new Float32Array(state.history),
        currentLoss: state.loss,
        gradNorm: state.gradientNorm,
      };
    });
    const metrics = RUNS.map((run, i) => ({
      kind: run.kind,
      weights: this.#states[i].weights.slice(),
      loss: this.#states[i].loss,
      gradientNorm: this.#states[i].gradientNorm,
      stepNorm: this.#states[i].stepNorm,
      r2: this.#states[i].r2,
    }));

    return {
      kind: 'loss-surface',
      step: this.#step,
      gridWidth: grid,
      gridDepth: grid,
      xRange: [-range, range],
      zRange: [-range, range],
      heights,
      trajectories,
      metrics,
    };
  }

  topology(): AlgorithmDescriptor {
    return OPTIMIZER_DESCRIPTOR;
  }

  getHyperparameters(): Readonly<Record<string, HyperparameterValue>> {
    return { learningRate: this.#learningRate };
  }

  setHyperparameter(key: string, value: HyperparameterValue): void {
    if (key !== 'learningRate' || typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
      throw new Error(`Invalid optimizer hyperparameter "${key}"`);
    }
    this.#learningRate = value;
  }

  getWeights(): AlgorithmWeights {
    const weights: Record<string, Float32Array> = { step: new Float32Array([this.#step]) };
    for (let i = 0; i < RUNS.length; i++) {
      const prefix = RUNS[i].kind;
      const state = this.#states[i];
      weights[`${prefix}.weights`] = state.weights.slice();
      weights[`${prefix}.velocity`] = state.velocity.slice();
      weights[`${prefix}.squareAverage`] = state.squareAverage.slice();
      weights[`${prefix}.firstMoment`] = state.firstMoment.slice();
      weights[`${prefix}.secondMoment`] = state.secondMoment.slice();
    }
    return weights;
  }

  loadWeights(weights: AlgorithmWeights): void {
    const destinations = this.weightDestinations();
    validateWeights(weights, destinations);
    for (const [key, destination] of Object.entries(destinations)) destination.set(weights[key]);
    this.#step = weights.step[0];
    this.refreshMetrics();
  }

  private applyUpdate(kind: OptimizerKind, state: OptimizerState, gradient: Float32Array): void {
    const { momentum, rmsDecay, epsilon } = this.#config;
    for (let i = 0; i < 2; i++) {
      let delta: number;
      if (kind === 'sgd') {
        delta = this.#learningRate * gradient[i];
      } else if (kind === 'momentum') {
        state.velocity[i] = momentum * state.velocity[i] + gradient[i];
        delta = this.#learningRate * state.velocity[i];
      } else if (kind === 'rmsprop') {
        state.squareAverage[i] =
          rmsDecay * state.squareAverage[i] + (1 - rmsDecay) * gradient[i] * gradient[i];
        delta =
          (this.#learningRate * gradient[i]) / (Math.sqrt(state.squareAverage[i]) + epsilon);
      } else {
        const time = this.#step + 1;
        state.firstMoment[i] = momentum * state.firstMoment[i] + (1 - momentum) * gradient[i];
        state.secondMoment[i] =
          rmsDecay * state.secondMoment[i] + (1 - rmsDecay) * gradient[i] * gradient[i];
        const correctedFirst = state.firstMoment[i] / (1 - momentum ** time);
        const correctedSecond = state.secondMoment[i] / (1 - rmsDecay ** time);
        delta = (this.#learningRate * correctedFirst) / (Math.sqrt(correctedSecond) + epsilon);
      }
      state.weights[i] -= delta;
    }
  }

  private gradient(weights: Float32Array): Float32Array {
    let g1 = 0;
    let g2 = 0;
    for (let i = 0; i < this.#targets.length; i++) {
      const error =
        weights[0] * this.#features[i * 2] +
        weights[1] * this.#features[i * 2 + 1] -
        this.#targets[i];
      g1 += error * this.#features[i * 2];
      g2 += error * this.#features[i * 2 + 1];
    }
    const scale = 2 / this.#targets.length;
    return new Float32Array([g1 * scale, g2 * scale]);
  }

  private loss(weights: Float32Array): number {
    let sum = 0;
    for (let i = 0; i < this.#targets.length; i++) {
      const error =
        weights[0] * this.#features[i * 2] +
        weights[1] * this.#features[i * 2 + 1] -
        this.#targets[i];
      sum += error * error;
    }
    return sum / this.#targets.length;
  }

  private rSquared(weights: Float32Array): number {
    let mean = 0;
    for (const target of this.#targets) mean += target;
    mean /= this.#targets.length;
    let residual = 0;
    let total = 0;
    for (let i = 0; i < this.#targets.length; i++) {
      const error =
        weights[0] * this.#features[i * 2] +
        weights[1] * this.#features[i * 2 + 1] -
        this.#targets[i];
      residual += error * error;
      const centered = this.#targets[i] - mean;
      total += centered * centered;
    }
    return 1 - residual / total;
  }

  private weightDestinations(): Record<string, Float32Array> {
    const destinations: Record<string, Float32Array> = {
      step: new Float32Array([this.#step]),
    };
    for (let i = 0; i < RUNS.length; i++) {
      const prefix = RUNS[i].kind;
      const state = this.#states[i];
      destinations[`${prefix}.weights`] = state.weights;
      destinations[`${prefix}.velocity`] = state.velocity;
      destinations[`${prefix}.squareAverage`] = state.squareAverage;
      destinations[`${prefix}.firstMoment`] = state.firstMoment;
      destinations[`${prefix}.secondMoment`] = state.secondMoment;
    }
    return destinations;
  }

  private refreshMetrics(): void {
    for (const state of this.#states) {
      const gradient = this.gradient(state.weights);
      state.loss = this.loss(state.weights);
      state.gradientNorm = Math.hypot(gradient[0], gradient[1]);
      state.r2 = this.rSquared(state.weights);
    }
  }
}

function point(weights: Float32Array, loss: number): number[] {
  return [weights[0], loss, weights[1]];
}

function validateWeights(
  weights: AlgorithmWeights,
  destinations: Readonly<Record<string, Float32Array>>,
): void {
  const expected = Object.keys(destinations);
  const supplied = Object.keys(weights);
  if (expected.some((key) => !Object.hasOwn(weights, key)) || supplied.some((key) => !Object.hasOwn(destinations, key))) {
    throw new Error(`Weights must contain exactly: ${expected.join(', ')}`);
  }
  for (const key of expected) {
    if (!(weights[key] instanceof Float32Array) || weights[key].length !== destinations[key].length) {
      throw new Error(`Weight "${key}" must be a Float32Array of length ${destinations[key].length}`);
    }
  }
}
