import type {
  AlgorithmDescriptor,
  HyperparameterValue,
  LossSurfacePayload,
  OptimizerTrajectory,
} from '../../telemetry/types';
import type { AlgorithmEngine, AlgorithmWeights } from '../engine';
import { Rng } from '../rng';

export type OptimizerKind = 'sgd' | 'momentum' | 'rmsprop' | 'adam';
export type OptimizerSurfaceKind = 'ravine' | 'rosenbrock' | 'saddle' | 'polynomial';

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
  readonly converged: boolean;
}

export interface OptimizerEngineConfig {
  readonly seed: number;
  readonly surface: OptimizerSurfaceKind;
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
  surface: 'polynomial',
  learningRate: 0.08,
  sampleCount: 96,
  gridSize: 25,
  range: 3,
  momentum: 0.9,
  rmsDecay: 0.99,
  epsilon: 1e-8,
};

const WORKSTATION_DEFAULT_LR = 0.14;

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
  readonly lastVelocity: Float32Array;
  readonly lastGradient: Float32Array;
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
  description: 'Compare SGD, Momentum, RMSProp, and Adam across ravines, saddles, Rosenbrock, and MSE bowls.',
  supportedViews: ['loss-surface'],
  hyperparameters: [
    {
      kind: 'select',
      key: 'surface',
      label: 'Loss surface',
      options: [
        { value: 'ravine', label: 'Ill-Conditioned Ravine' },
        { value: 'rosenbrock', label: 'Rosenbrock Valley' },
        { value: 'saddle', label: 'Saddle Double-Well' },
        { value: 'polynomial', label: 'Polynomial MSE' },
      ],
      defaultValue: 'ravine',
    },
    {
      kind: 'number',
      key: 'learningRate',
      label: 'Learning rate',
      min: 0.001,
      max: 0.5,
      step: 0.001,
      defaultValue: WORKSTATION_DEFAULT_LR,
      logScale: true,
    },
  ],
  defaultHyperparams: {
    surface: 'ravine',
    learningRate: WORKSTATION_DEFAULT_LR,
  },
};

interface SurfaceDomain {
  readonly xRange: readonly [number, number];
  readonly zRange: readonly [number, number];
  readonly start: readonly [number, number];
  readonly heightScale: 'linear' | 'log';
}

/**
 * Fits analytic benchmark surfaces or y = w1*x + w2*x^2 on deterministic
 * synthetic data and independently advances SGD, Momentum, RMSProp, and Adam.
 */
export class OptimizerEngine implements AlgorithmEngine<OptimizerSnapshot, AlgorithmDescriptor> {
  readonly #config: OptimizerEngineConfig;
  readonly #features: Float32Array;
  readonly #targets: Float32Array;
  #states: OptimizerState[] = [];
  #surface: OptimizerSurfaceKind;
  #learningRate: number;
  #initialLoss = 1;
  #step = 0;

  constructor(config: Partial<OptimizerEngineConfig> = {}) {
    this.#config = { ...DEFAULT_OPTIMIZER_CONFIG, ...config };
    this.#surface = this.#config.surface;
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

    this.resetStates();
  }

  get step(): number {
    return this.#step;
  }

  trainStep(): number {
    const domain = this.surfaceDomain();
    const xSpan = domain.xRange[1] - domain.xRange[0];
    const zSpan = domain.zRange[1] - domain.zRange[0];
    const xMin = domain.xRange[0] - 0.15 * xSpan;
    const xMax = domain.xRange[1] + 0.15 * xSpan;
    const zMin = domain.zRange[0] - 0.15 * zSpan;
    const zMax = domain.zRange[1] + 0.15 * zSpan;

    let totalLoss = 0;
    for (let i = 0; i < RUNS.length; i++) {
      const state = this.#states[i];
      const gradient = this.gradient(state.weights);
      const before0 = state.weights[0];
      const before1 = state.weights[1];
      this.applyUpdate(RUNS[i].kind, state, gradient);
      state.weights[0] = Math.max(xMin, Math.min(xMax, state.weights[0]));
      state.weights[1] = Math.max(zMin, Math.min(zMax, state.weights[1]));

      const dx = state.weights[0] - before0;
      const dz = state.weights[1] - before1;
      state.lastVelocity[0] = dx;
      state.lastVelocity[1] = dz;
      state.lastGradient[0] = gradient[0];
      state.lastGradient[1] = gradient[1];

      const updatedLoss = this.loss(state.weights);
      totalLoss += updatedLoss;
      state.loss = updatedLoss;
      state.gradientNorm = Math.hypot(gradient[0], gradient[1]);
      state.stepNorm = Math.hypot(dx, dz);
      state.r2 = this.scoreR2(state.weights, updatedLoss);
      state.history.push(...point(state.weights, updatedLoss));
    }
    this.#step++;
    return totalLoss / RUNS.length;
  }

  snapshot(): OptimizerSnapshot {
    const grid = this.#config.gridSize;
    const domain = this.surfaceDomain();
    const [xMin, xMax] = domain.xRange;
    const [zMin, zMax] = domain.zRange;
    const heights = new Float32Array(grid * grid);
    const probe = new Float32Array(2);
    for (let row = 0; row < grid; row++) {
      const z = zMin + ((zMax - zMin) * row) / (grid - 1);
      for (let col = 0; col < grid; col++) {
        const x = xMin + ((xMax - xMin) * col) / (grid - 1);
        probe[0] = x;
        probe[1] = z;
        heights[row * grid + col] = this.loss(probe);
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
        velocity: [state.lastVelocity[0], state.lastVelocity[1]],
        gradient: [state.lastGradient[0], state.lastGradient[1]],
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
      xRange: domain.xRange,
      zRange: domain.zRange,
      heights,
      heightScale: domain.heightScale,
      trajectories,
      metrics,
      converged:
        this.#step > 0 &&
        this.#states.every((s) => s.gradientNorm < 0.035 || s.stepNorm < 1e-3),
    };
  }

  topology(): AlgorithmDescriptor {
    return OPTIMIZER_DESCRIPTOR;
  }

  getHyperparameters(): Readonly<Record<string, HyperparameterValue>> {
    return { surface: this.#surface, learningRate: this.#learningRate };
  }

  setHyperparameter(key: string, value: HyperparameterValue): void {
    if (key === 'surface') {
      if (
        value !== 'ravine' &&
        value !== 'rosenbrock' &&
        value !== 'saddle' &&
        value !== 'polynomial'
      ) {
        throw new Error(`Invalid optimizer surface "${String(value)}"`);
      }
      if (value !== this.#surface) {
        this.#surface = value;
        this.resetStates();
      }
      return;
    }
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

  private resetStates(): void {
    this.#step = 0;
    const domain = this.surfaceDomain();
    const initial = new Float32Array(domain.start);
    const initialLoss = this.loss(initial);
    const initialGrad = this.gradient(initial);
    this.#initialLoss = Math.max(initialLoss, 1e-8);
    this.#states = RUNS.map(() => ({
      weights: initial.slice(),
      velocity: new Float32Array(2),
      squareAverage: new Float32Array(2),
      firstMoment: new Float32Array(2),
      secondMoment: new Float32Array(2),
      lastVelocity: new Float32Array(2),
      lastGradient: initialGrad.slice(),
      history: point(initial, initialLoss),
      loss: initialLoss,
      gradientNorm: Math.hypot(initialGrad[0], initialGrad[1]),
      stepNorm: 0,
      r2: this.scoreR2(initial, initialLoss),
    }));
  }

  private surfaceDomain(): SurfaceDomain {
    if (this.#surface === 'ravine') {
      return {
        xRange: [-3, 3],
        zRange: [-3, 3],
        start: [-2.35, 2.1],
        heightScale: 'log',
      };
    }
    if (this.#surface === 'rosenbrock') {
      return {
        xRange: [-2.2, 2.2],
        zRange: [-1.2, 3.2],
        start: [-1.65, 2.35],
        heightScale: 'log',
      };
    }
    if (this.#surface === 'saddle') {
      return {
        xRange: [-2.8, 2.8],
        zRange: [-2.8, 2.8],
        start: [-0.16, 2.25],
        heightScale: 'log',
      };
    }
    const range = this.#config.range;
    return {
      xRange: [-range, range],
      zRange: [-range, range],
      start: [-2.2, 1.8],
      heightScale: 'linear',
    };
  }

  private gradient(weights: Float32Array): Float32Array {
    const w1 = weights[0];
    const w2 = weights[1];
    if (this.#surface === 'ravine') {
      return new Float32Array([0.44 * (w1 - 1.5), 10.4 * (w2 + 0.7)]);
    }
    if (this.#surface === 'rosenbrock') {
      const a = 1 - w1;
      const b = w2 - w1 * w1;
      const s = 0.035;
      return new Float32Array([s * (-2 * a - 64 * w1 * b), s * (32 * b)]);
    }
    if (this.#surface === 'saddle') {
      return new Float32Array([1.12 * w1 * (w1 * w1 - 1.8) + 0.14, 2.2 * w2]);
    }
    let g1 = 0;
    let g2 = 0;
    for (let i = 0; i < this.#targets.length; i++) {
      const error =
        w1 * this.#features[i * 2] +
        w2 * this.#features[i * 2 + 1] -
        this.#targets[i];
      g1 += error * this.#features[i * 2];
      g2 += error * this.#features[i * 2 + 1];
    }
    const scale = 2 / this.#targets.length;
    return new Float32Array([g1 * scale, g2 * scale]);
  }

  private loss(weights: Float32Array): number {
    const w1 = weights[0];
    const w2 = weights[1];
    if (this.#surface === 'ravine') {
      return 0.22 * (w1 - 1.5) ** 2 + 5.2 * (w2 + 0.7) ** 2;
    }
    if (this.#surface === 'rosenbrock') {
      const a = 1 - w1;
      const b = w2 - w1 * w1;
      return 0.035 * (a * a + 16 * b * b);
    }
    if (this.#surface === 'saddle') {
      return 0.28 * (w1 * w1 - 1.8) ** 2 + 1.1 * w2 * w2 + 0.14 * w1;
    }
    let sum = 0;
    for (let i = 0; i < this.#targets.length; i++) {
      const error =
        w1 * this.#features[i * 2] +
        w2 * this.#features[i * 2 + 1] -
        this.#targets[i];
      sum += error * error;
    }
    return sum / this.#targets.length;
  }

  private scoreR2(weights: Float32Array, currentLoss: number): number {
    if (this.#surface === 'polynomial') {
      return this.rSquared(weights);
    }
    return 1 - currentLoss / this.#initialLoss;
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
      state.lastVelocity.fill(0);
      state.lastGradient.set(gradient);
      state.r2 = this.scoreR2(state.weights, state.loss);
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
