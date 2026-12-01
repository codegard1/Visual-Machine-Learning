import type {
  AlgorithmDescriptor,
  HyperparameterValue,
  MatrixHeatmapPayload,
} from '../../telemetry/types';
import type { AlgorithmEngine, AlgorithmWeights } from '../engine';
import { Rng } from '../rng';

export type BanditStrategy = 'epsilon-greedy' | 'ucb1' | 'thompson';

const STRATEGIES: readonly BanditStrategy[] = ['epsilon-greedy', 'ucb1', 'thompson'];
const STRATEGY_LABELS: readonly string[] = ['EPS-GREEDY', 'UCB1', 'THOMPSON'];
const STRATEGY_COUNT = STRATEGIES.length;
const STEP_RNG_STRIDE = 2654435761;

export interface BanditEngineConfig {
  readonly seed: number;
  readonly armCount: number;
  readonly trueMeans?: readonly number[];
  readonly epsilon: number;
  readonly ucbC: number;
  readonly activeStrategy: BanditStrategy;
}

export const DEFAULT_BANDIT_CONFIG: BanditEngineConfig = {
  seed: 4002,
  armCount: 6,
  epsilon: 0.1,
  ucbC: Math.SQRT2,
  activeStrategy: 'thompson',
};

export interface BanditStrategyMetrics {
  readonly strategy: BanditStrategy;
  readonly pulls: Int32Array;
  readonly successes: Int32Array;
  readonly estimatedMeans: Float32Array;
  readonly betaAlphas: Float32Array;
  readonly betaBetas: Float32Array;
  readonly cumulativeRegret: number;
  readonly averageRegret: number;
  readonly optimalPullRate: number;
  readonly lastArm: number;
}

export interface BanditSnapshot extends MatrixHeatmapPayload {
  readonly activeStrategy: BanditStrategy;
  readonly armCount: number;
  readonly bestArm: number;
  readonly bestMean: number;
  readonly trueMeans: Float32Array;
  readonly strategies: readonly BanditStrategyMetrics[];
}

export const BANDIT_DESCRIPTOR: AlgorithmDescriptor = {
  id: 'multi-armed-bandits',
  name: 'Multi-Armed Bandits (ε-Greedy, UCB1, Thompson Sampling)',
  shortName: 'Bandits',
  wave: 4,
  category: 'reinforcement',
  description: 'Side-by-side epsilon-greedy, UCB1, and Beta-Bernoulli Thompson Sampling on stationary Bernoulli arms.',
  supportedViews: ['matrix-heatmap'],
  hyperparameters: [
    {
      kind: 'select',
      key: 'activeStrategy',
      label: 'Active strategy',
      options: [
        { value: 'thompson', label: 'Thompson Sampling' },
        { value: 'ucb1', label: 'UCB1' },
        { value: 'epsilon-greedy', label: 'Epsilon-Greedy' },
      ],
      defaultValue: DEFAULT_BANDIT_CONFIG.activeStrategy,
    },
    {
      kind: 'number',
      key: 'epsilon',
      label: 'Exploration epsilon',
      min: 0,
      max: 1,
      step: 0.01,
      defaultValue: DEFAULT_BANDIT_CONFIG.epsilon,
    },
    {
      kind: 'number',
      key: 'ucbC',
      label: 'UCB1 exploration c',
      min: 0.1,
      max: 4,
      step: 0.05,
      defaultValue: Number(DEFAULT_BANDIT_CONFIG.ucbC.toFixed(2)),
    },
  ],
  defaultHyperparams: {
    activeStrategy: DEFAULT_BANDIT_CONFIG.activeStrategy,
    epsilon: DEFAULT_BANDIT_CONFIG.epsilon,
    ucbC: DEFAULT_BANDIT_CONFIG.ucbC,
  },
};

/**
 * Pure TypeScript stationary Bernoulli K-armed bandit simulation advancing
 * epsilon-greedy, UCB1, and Beta-Bernoulli Thompson Sampling side by side.
 */
export class BanditEngine implements AlgorithmEngine<BanditSnapshot, AlgorithmDescriptor> {
  readonly #config: BanditEngineConfig;
  readonly #trueMeans: Float32Array;
  readonly #bestArm: number;
  readonly #bestMean: number;

  readonly #pulls: Int32Array;
  readonly #successes: Int32Array;
  readonly #cumulativeRegret: Float64Array;
  readonly #optimalPulls: Int32Array;
  readonly #lastArm: Int32Array;

  #epsilon: number;
  #ucbC: number;
  #activeStrategy: BanditStrategy;
  #step = 0;

  constructor(config: Partial<BanditEngineConfig> = {}) {
    this.#config = { ...DEFAULT_BANDIT_CONFIG, ...config };
    const { seed, armCount, trueMeans, epsilon, ucbC, activeStrategy } = this.#config;

    if (!Number.isInteger(armCount) || armCount < 2) {
      throw new Error('armCount must be an integer >= 2');
    }
    if (!Number.isFinite(epsilon) || epsilon < 0 || epsilon > 1) {
      throw new Error('epsilon must be in [0, 1]');
    }
    if (!Number.isFinite(ucbC) || ucbC <= 0) {
      throw new Error('ucbC must be positive and finite');
    }
    assertStrategy(activeStrategy);

    this.#epsilon = epsilon;
    this.#ucbC = ucbC;
    this.#activeStrategy = activeStrategy;

    if (trueMeans) {
      if (trueMeans.length !== armCount) {
        throw new Error(`trueMeans must have length ${armCount}`);
      }
      this.#trueMeans = new Float32Array(armCount);
      for (let i = 0; i < armCount; i++) {
        const m = trueMeans[i];
        if (!Number.isFinite(m) || m < 0 || m > 1) {
          throw new Error(`trueMeans[${i}] must be in [0, 1]`);
        }
        this.#trueMeans[i] = m;
      }
    } else {
      this.#trueMeans = buildDefaultMeans(armCount, new Rng(seed));
    }

    let bestArm = 0;
    let bestMean = this.#trueMeans[0];
    for (let k = 1; k < armCount; k++) {
      if (this.#trueMeans[k] > bestMean) {
        bestMean = this.#trueMeans[k];
        bestArm = k;
      }
    }
    this.#bestArm = bestArm;
    this.#bestMean = bestMean;

    this.#pulls = new Int32Array(STRATEGY_COUNT * armCount);
    this.#successes = new Int32Array(STRATEGY_COUNT * armCount);
    this.#cumulativeRegret = new Float64Array(STRATEGY_COUNT);
    this.#optimalPulls = new Int32Array(STRATEGY_COUNT);
    this.#lastArm = new Int32Array(STRATEGY_COUNT).fill(-1);
  }

  get step(): number {
    return this.#step;
  }

  trainStep(): number {
    const K = this.#config.armCount;
    const stepRng = new Rng((this.#config.seed + this.#step * STEP_RNG_STRIDE) >>> 0);
    const rewards = new Uint8Array(K);
    for (let k = 0; k < K; k++) {
      rewards[k] = stepRng.next() < this.#trueMeans[k] ? 1 : 0;
    }

    const t = this.#step;
    for (let s = 0; s < STRATEGY_COUNT; s++) {
      const strategy = STRATEGIES[s];
      const off = s * K;
      let chosen = 0;

      if (strategy === 'epsilon-greedy') {
        chosen = this.selectEpsilonGreedy(off, K, stepRng);
      } else if (strategy === 'ucb1') {
        chosen = this.selectUcb1(off, K, t);
      } else {
        chosen = this.selectThompson(off, K, stepRng);
      }

      this.#pulls[off + chosen]++;
      this.#successes[off + chosen] += rewards[chosen];
      this.#cumulativeRegret[s] += this.#bestMean - this.#trueMeans[chosen];
      if (chosen === this.#bestArm) this.#optimalPulls[s]++;
      this.#lastArm[s] = chosen;
    }

    this.#step++;
    const activeIdx = STRATEGIES.indexOf(this.#activeStrategy);
    return this.#cumulativeRegret[activeIdx] / this.#step;
  }

  snapshot(): BanditSnapshot {
    const K = this.#config.armCount;
    const heatmapValues = new Float32Array(STRATEGY_COUNT * K);
    const strategies: BanditStrategyMetrics[] = [];

    for (let s = 0; s < STRATEGY_COUNT; s++) {
      const off = s * K;
      const pulls = this.#pulls.slice(off, off + K);
      const successes = this.#successes.slice(off, off + K);
      const estimatedMeans = new Float32Array(K);
      const betaAlphas = new Float32Array(K);
      const betaBetas = new Float32Array(K);

      for (let k = 0; k < K; k++) {
        const p = pulls[k];
        const succ = successes[k];
        const mean = p > 0 ? succ / p : 0;
        estimatedMeans[k] = mean;
        heatmapValues[off + k] = mean;
        betaAlphas[k] = 1 + succ;
        betaBetas[k] = 1 + (p - succ);
      }

      const cumRegret = this.#cumulativeRegret[s];
      strategies.push({
        strategy: STRATEGIES[s],
        pulls,
        successes,
        estimatedMeans,
        betaAlphas,
        betaBetas,
        cumulativeRegret: cumRegret,
        averageRegret: this.#step > 0 ? cumRegret / this.#step : 0,
        optimalPullRate: this.#step > 0 ? this.#optimalPulls[s] / this.#step : 0,
        lastArm: this.#lastArm[s],
      });
    }

    return {
      kind: 'matrix-heatmap',
      step: this.#step,
      label: 'BANDITS // ESTIMATED ARM MEANS',
      rows: STRATEGY_COUNT,
      cols: K,
      values: heatmapValues,
      rowLabels: STRATEGY_LABELS,
      colLabels: Array.from({ length: K }, (_, i) => `ARM ${i + 1}`),
      activeStrategy: this.#activeStrategy,
      armCount: K,
      bestArm: this.#bestArm,
      bestMean: this.#bestMean,
      trueMeans: this.#trueMeans.slice(),
      strategies,
    };
  }

  topology(): AlgorithmDescriptor {
    return BANDIT_DESCRIPTOR;
  }

  getHyperparameters(): Readonly<Record<string, HyperparameterValue>> {
    return {
      activeStrategy: this.#activeStrategy,
      epsilon: this.#epsilon,
      ucbC: this.#ucbC,
    };
  }

  setHyperparameter(key: string, value: HyperparameterValue): void {
    if (key === 'activeStrategy') {
      if (value !== 'epsilon-greedy' && value !== 'ucb1' && value !== 'thompson') {
        throw new Error(`Unknown bandit strategy "${String(value)}"`);
      }
      this.#activeStrategy = value;
      return;
    }
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      throw new Error(`${key} must be a finite number`);
    }
    if (key === 'epsilon') {
      if (value < 0 || value > 1) throw new Error('epsilon must be in [0, 1]');
      this.#epsilon = value;
      return;
    }
    if (key === 'ucbC') {
      if (value <= 0) throw new Error('ucbC must be positive and finite');
      this.#ucbC = value;
      return;
    }
    throw new Error(`Unknown bandit hyperparameter "${key}"`);
  }

  getWeights(): AlgorithmWeights {
    return {
      step: new Float32Array([this.#step]),
      pulls: new Float32Array(this.#pulls),
      successes: new Float32Array(this.#successes),
      cumulativeRegret: new Float32Array(this.#cumulativeRegret),
      optimalPulls: new Float32Array(this.#optimalPulls),
      lastArm: new Float32Array(this.#lastArm),
    };
  }

  loadWeights(weights: AlgorithmWeights): void {
    const K = this.#config.armCount;
    const expected: readonly [string, number][] = [
      ['step', 1],
      ['pulls', STRATEGY_COUNT * K],
      ['successes', STRATEGY_COUNT * K],
      ['cumulativeRegret', STRATEGY_COUNT],
      ['optimalPulls', STRATEGY_COUNT],
      ['lastArm', STRATEGY_COUNT],
    ];
    if (
      Object.keys(weights).length !== expected.length ||
      expected.some(([key]) => !Object.hasOwn(weights, key))
    ) {
      throw new Error(`Weights must contain exactly: ${expected.map(([k]) => k).join(', ')}`);
    }
    for (const [key, len] of expected) {
      const arr = weights[key];
      if (!(arr instanceof Float32Array) || arr.length !== len) {
        throw new Error(`Weight "${key}" must be a Float32Array of length ${len}`);
      }
    }

    this.#step = weights.step[0];
    for (let i = 0; i < this.#pulls.length; i++) {
      this.#pulls[i] = Math.round(weights.pulls[i]);
      this.#successes[i] = Math.round(weights.successes[i]);
    }
    this.#cumulativeRegret.set(weights.cumulativeRegret);
    for (let s = 0; s < STRATEGY_COUNT; s++) {
      this.#optimalPulls[s] = Math.round(weights.optimalPulls[s]);
      this.#lastArm[s] = Math.round(weights.lastArm[s]);
    }
  }

  private selectEpsilonGreedy(off: number, armCount: number, rng: Rng): number {
    if (rng.next() < this.#epsilon) {
      return rng.int(armCount);
    }
    let bestArm = 0;
    let bestMean = -1;
    for (let k = 0; k < armCount; k++) {
      const p = this.#pulls[off + k];
      const mean = p > 0 ? this.#successes[off + k] / p : 0;
      if (mean > bestMean) {
        bestMean = mean;
        bestArm = k;
      }
    }
    return bestArm;
  }

  private selectUcb1(off: number, armCount: number, stepIndex: number): number {
    for (let k = 0; k < armCount; k++) {
      if (this.#pulls[off + k] === 0) return k;
    }
    const logHorizon = Math.log(stepIndex + 1);
    let bestArm = 0;
    let bestScore = -Infinity;
    for (let k = 0; k < armCount; k++) {
      const p = this.#pulls[off + k];
      const mean = this.#successes[off + k] / p;
      const bonus = this.#ucbC * Math.sqrt(logHorizon / p);
      const score = mean + bonus;
      if (score > bestScore) {
        bestScore = score;
        bestArm = k;
      }
    }
    return bestArm;
  }

  private selectThompson(off: number, armCount: number, rng: Rng): number {
    let bestArm = 0;
    let bestSample = -1;
    for (let k = 0; k < armCount; k++) {
      const succ = this.#successes[off + k];
      const fail = this.#pulls[off + k] - succ;
      const alpha = 1 + succ;
      const beta = 1 + fail;
      const sample = sampleBeta(alpha, beta, rng);
      if (sample > bestSample) {
        bestSample = sample;
        bestArm = k;
      }
    }
    return bestArm;
  }
}

function buildDefaultMeans(armCount: number, rng: Rng): Float32Array {
  const means = new Float32Array(armCount);
  const subCount = armCount - 1;
  for (let i = 0; i < subCount; i++) {
    const frac = subCount > 1 ? i / (subCount - 1) : 0;
    means[i] = 0.18 + frac * 0.48;
  }
  means[armCount - 1] = 0.84;

  // Fisher-Yates shuffle with seeded RNG so bestArm index varies by seed.
  for (let i = armCount - 1; i > 0; i--) {
    const j = rng.int(i + 1);
    const tmp = means[i];
    means[i] = means[j];
    means[j] = tmp;
  }
  return means;
}

function sampleBeta(alpha: number, beta: number, rng: Rng): number {
  const gA = sampleGammaAtLeastOne(alpha, rng);
  const gB = sampleGammaAtLeastOne(beta, rng);
  const denom = gA + gB;
  return denom > 0 ? gA / denom : 0.5;
}

/** Marsaglia-Tsang sampler for Gamma(shape, 1) with shape >= 1. */
function sampleGammaAtLeastOne(shape: number, rng: Rng): number {
  const d = shape - 1 / 3;
  const c = 1 / Math.sqrt(9 * d);
  for (;;) {
    const x = rng.gaussian();
    const t = 1 + c * x;
    if (t <= 0) continue;
    const v = t * t * t;
    const u = rng.next();
    if (u < 1 - 0.0331 * x * x * x * x) return d * v;
    if (Math.log(u) < 0.5 * x * x + d * (1 - v + Math.log(v))) return d * v;
  }
}

function assertStrategy(strategy: BanditStrategy): void {
  if (strategy !== 'epsilon-greedy' && strategy !== 'ucb1' && strategy !== 'thompson') {
    throw new Error(`Unsupported bandit strategy "${String(strategy)}"`);
  }
}
