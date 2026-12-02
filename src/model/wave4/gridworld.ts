import type {
  AlgorithmDescriptor,
  GridWorldPayload,
  HyperparameterValue,
} from '../../telemetry/types';
import type { AlgorithmEngine, AlgorithmWeights } from '../engine';
import { Rng } from '../rng';

export type GridWorldAlgorithm = 'value-iteration' | 'q-learning' | 'td0';

export interface GridWorldEngineConfig {
  readonly seed: number;
  readonly algorithm: GridWorldAlgorithm;
  readonly rows: number;
  readonly cols: number;
  readonly walls: readonly number[];
  readonly startIndex: number;
  readonly goalIndex: number;
  readonly gamma: number;
  readonly alpha: number;
  readonly epsilon: number;
  readonly stepReward: number;
  readonly goalReward: number;
  readonly maxEpisodeSteps: number;
}

export const DEFAULT_GRIDWORLD_CONFIG: GridWorldEngineConfig = {
  seed: 4001,
  algorithm: 'value-iteration',
  rows: 6,
  cols: 6,
  walls: [7, 8, 13, 21, 22, 27],
  startIndex: 0,
  goalIndex: 35,
  gamma: 0.9,
  alpha: 0.35,
  epsilon: 0.2,
  stepReward: -0.01,
  goalReward: 1.0,
  maxEpisodeSteps: 144,
};

export interface GridWorldSnapshot extends GridWorldPayload {
  readonly algorithm: GridWorldAlgorithm;
  readonly bellmanDelta: number;
  readonly episodeReturn: number;
  readonly reachedGoal: boolean;
  readonly qTable: Float32Array;
  readonly visitCounts: Int32Array;
}

export const GRIDWORLD_DESCRIPTOR: AlgorithmDescriptor = {
  id: 'gridworld-rl',
  name: 'GridWorld Q-Learning, TD(0) & Value Iteration',
  shortName: 'GridWorld RL',
  wave: 4,
  category: 'reinforcement',
  description: 'Tabular Bellman optimality sweeps, TD(0) state-value prediction, and epsilon-greedy Q-learning.',
  supportedViews: ['gridworld'],
  hyperparameters: [
    {
      kind: 'select',
      key: 'algorithm',
      label: 'Algorithm',
      options: [
        { value: 'value-iteration', label: 'Value Iteration' },
        { value: 'q-learning', label: 'Q-Learning' },
        { value: 'td0', label: 'TD(0)' },
      ],
      defaultValue: DEFAULT_GRIDWORLD_CONFIG.algorithm,
    },
    {
      kind: 'number',
      key: 'gamma',
      label: 'Discount gamma',
      min: 0.1,
      max: 0.99,
      step: 0.01,
      defaultValue: DEFAULT_GRIDWORLD_CONFIG.gamma,
    },
    {
      kind: 'number',
      key: 'alpha',
      label: 'Step size alpha',
      min: 0.01,
      max: 1.0,
      step: 0.01,
      defaultValue: DEFAULT_GRIDWORLD_CONFIG.alpha,
    },
    {
      kind: 'number',
      key: 'epsilon',
      label: 'Exploration epsilon',
      min: 0,
      max: 1.0,
      step: 0.01,
      defaultValue: DEFAULT_GRIDWORLD_CONFIG.epsilon,
    },
  ],
  defaultHyperparams: {
    algorithm: DEFAULT_GRIDWORLD_CONFIG.algorithm,
    gamma: DEFAULT_GRIDWORLD_CONFIG.gamma,
    alpha: DEFAULT_GRIDWORLD_CONFIG.alpha,
    epsilon: DEFAULT_GRIDWORLD_CONFIG.epsilon,
  },
};

// Action deltas ordered to match GridWorldPayload.policy: 0=N, 1=E, 2=S, 3=W.
const ACTION_DELTAS: readonly (readonly [number, number])[] = [
  [-1, 0],
  [0, 1],
  [1, 0],
  [0, -1],
];
const ACTION_COUNT = ACTION_DELTAS.length;
const STEP_RNG_STRIDE = 2654435761;

/**
 * Pure TypeScript tabular GridWorld RL engine supporting Value Iteration,
 * Q-Learning, and TD(0) with deterministic episode seeding and checkpoints.
 */
export class GridWorldEngine
  implements AlgorithmEngine<GridWorldSnapshot, AlgorithmDescriptor>
{
  readonly #config: GridWorldEngineConfig;
  readonly #walls: Uint8Array;
  readonly #values: Float32Array;
  readonly #qTable: Float32Array;
  readonly #visitCounts: Int32Array;

  #algorithm: GridWorldAlgorithm;
  #gamma: number;
  #alpha: number;
  #epsilon: number;
  #step = 0;
  #bellmanDelta = 0;
  #episodeReturn = 0;
  #reachedGoal = false;
  #agentPath: number[];

  constructor(config: Partial<GridWorldEngineConfig> = {}) {
    this.#config = { ...DEFAULT_GRIDWORLD_CONFIG, ...config };
    const {
      algorithm,
      rows,
      cols,
      walls,
      startIndex,
      goalIndex,
      gamma,
      alpha,
      epsilon,
      stepReward,
      goalReward,
      maxEpisodeSteps,
    } = this.#config;

    assertAlgorithm(algorithm);
    if (!Number.isInteger(rows) || rows < 2 || !Number.isInteger(cols) || cols < 2) {
      throw new Error('rows and cols must be integers >= 2');
    }
    const cellCount = rows * cols;
    if (!Number.isInteger(startIndex) || startIndex < 0 || startIndex >= cellCount) {
      throw new Error('startIndex out of bounds');
    }
    if (!Number.isInteger(goalIndex) || goalIndex < 0 || goalIndex >= cellCount) {
      throw new Error('goalIndex out of bounds');
    }
    if (startIndex === goalIndex) {
      throw new Error('startIndex and goalIndex must differ');
    }
    if (!Number.isFinite(gamma) || gamma <= 0 || gamma >= 1) {
      throw new Error('gamma must be in (0, 1)');
    }
    if (!Number.isFinite(alpha) || alpha <= 0 || alpha > 1) {
      throw new Error('alpha must be in (0, 1]');
    }
    if (!Number.isFinite(epsilon) || epsilon < 0 || epsilon > 1) {
      throw new Error('epsilon must be in [0, 1]');
    }
    if (!Number.isFinite(stepReward) || !Number.isFinite(goalReward)) {
      throw new Error('rewards must be finite');
    }
    if (!Number.isInteger(maxEpisodeSteps) || maxEpisodeSteps < 1) {
      throw new Error('maxEpisodeSteps must be an integer >= 1');
    }

    this.#walls = new Uint8Array(cellCount);
    for (const wallIdx of walls) {
      if (!Number.isInteger(wallIdx) || wallIdx < 0 || wallIdx >= cellCount) {
        throw new Error(`wall index ${wallIdx} out of bounds`);
      }
      this.#walls[wallIdx] = 1;
    }
    if (this.#walls[startIndex] === 1 || this.#walls[goalIndex] === 1) {
      throw new Error('startIndex and goalIndex cannot be walls');
    }

    this.#algorithm = algorithm;
    this.#gamma = gamma;
    this.#alpha = alpha;
    this.#epsilon = epsilon;

    this.#values = new Float32Array(cellCount);
    this.#values[goalIndex] = goalReward;
    this.#qTable = new Float32Array(cellCount * ACTION_COUNT);
    this.#visitCounts = new Int32Array(cellCount);
    this.#agentPath = [startIndex];
  }

  get step(): number {
    return this.#step;
  }

  trainStep(): number {
    this.#step++;
    if (this.#algorithm === 'value-iteration') {
      this.runValueIterationSweep();
    } else if (this.#algorithm === 'q-learning') {
      const stepRng = new Rng((this.#config.seed + this.#step * STEP_RNG_STRIDE) >>> 0);
      this.runQLearningEpisode(stepRng);
    } else {
      const stepRng = new Rng((this.#config.seed + this.#step * STEP_RNG_STRIDE) >>> 0);
      this.runTd0Episode(stepRng);
    }
    return this.#bellmanDelta;
  }

  snapshot(): GridWorldSnapshot {
    const policy = this.derivePolicy();
    return {
      kind: 'gridworld',
      step: this.#step,
      rows: this.#config.rows,
      cols: this.#config.cols,
      values: this.#values.slice(),
      policy,
      walls: this.#walls.slice(),
      goalIndex: this.#config.goalIndex,
      agentPath: this.#agentPath.slice(),
      algorithm: this.#algorithm,
      bellmanDelta: this.#bellmanDelta,
      episodeReturn: this.#episodeReturn,
      reachedGoal: this.#reachedGoal,
      qTable: this.#qTable.slice(),
      visitCounts: this.#visitCounts.slice(),
    };
  }

  topology(): AlgorithmDescriptor {
    return GRIDWORLD_DESCRIPTOR;
  }

  getHyperparameters(): Readonly<Record<string, HyperparameterValue>> {
    return {
      algorithm: this.#algorithm,
      gamma: this.#gamma,
      alpha: this.#alpha,
      epsilon: this.#epsilon,
    };
  }

  setHyperparameter(key: string, value: HyperparameterValue): void {
    if (key === 'algorithm') {
      if (value !== 'value-iteration' && value !== 'q-learning' && value !== 'td0') {
        throw new Error(`Unknown GridWorld algorithm "${String(value)}"`);
      }
      this.#algorithm = value;
      return;
    }
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      throw new Error(`${key} must be a finite number`);
    }
    if (key === 'gamma') {
      if (value <= 0 || value >= 1) throw new Error('gamma must be in (0, 1)');
      this.#gamma = value;
      return;
    }
    if (key === 'alpha') {
      if (value <= 0 || value > 1) throw new Error('alpha must be in (0, 1]');
      this.#alpha = value;
      return;
    }
    if (key === 'epsilon') {
      if (value < 0 || value > 1) throw new Error('epsilon must be in [0, 1]');
      this.#epsilon = value;
      return;
    }
    throw new Error(`Unknown GridWorld hyperparameter "${key}"`);
  }

  getWeights(): AlgorithmWeights {
    return {
      step: new Float32Array([this.#step]),
      scalars: new Float32Array([
        this.#bellmanDelta,
        this.#episodeReturn,
        this.#reachedGoal ? 1 : 0,
      ]),
      values: this.#values.slice(),
      qTable: this.#qTable.slice(),
      visitCounts: new Float32Array(this.#visitCounts),
    };
  }

  loadWeights(weights: AlgorithmWeights): void {
    const cellCount = this.#values.length;
    const expected: readonly [string, number][] = [
      ['step', 1],
      ['scalars', 3],
      ['values', cellCount],
      ['qTable', cellCount * ACTION_COUNT],
      ['visitCounts', cellCount],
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
    this.#bellmanDelta = weights.scalars[0];
    this.#episodeReturn = weights.scalars[1];
    this.#reachedGoal = weights.scalars[2] >= 0.5;
    this.#values.set(weights.values);
    this.#qTable.set(weights.qTable);
    for (let i = 0; i < cellCount; i++) {
      this.#visitCounts[i] = Math.round(weights.visitCounts[i]);
    }
    const rollout = this.rolloutGreedyPath();
    this.#agentPath = rollout.path;
  }

  private runValueIterationSweep(): void {
    const cellCount = this.#values.length;
    const { goalIndex, stepReward, goalReward } = this.#config;
    const prevValues = this.#values.slice();
    let maxDelta = 0;

    this.#values[goalIndex] = goalReward;
    for (let s = 0; s < cellCount; s++) {
      if (this.#walls[s] === 1 || s === goalIndex) continue;

      let bestQ = -Infinity;
      for (let a = 0; a < ACTION_COUNT; a++) {
        const nextS = this.nextState(s, a);
        const q = stepReward + this.#gamma * prevValues[nextS];
        this.#qTable[s * ACTION_COUNT + a] = q;
        if (q > bestQ) bestQ = q;
      }
      const delta = Math.abs(bestQ - prevValues[s]);
      if (delta > maxDelta) maxDelta = delta;
      this.#values[s] = bestQ;
    }

    this.#bellmanDelta = maxDelta;
    const rollout = this.rolloutGreedyPath();
    this.#agentPath = rollout.path;
    this.#episodeReturn = rollout.totalReturn;
    this.#reachedGoal = rollout.reachedGoal;
  }

  private runQLearningEpisode(rng: Rng): void {
    const { startIndex, goalIndex, stepReward, goalReward, maxEpisodeSteps } = this.#config;
    const path: number[] = [startIndex];
    let state = startIndex;
    let totalReturn = 0;
    let maxDelta = 0;
    let discount = 1;
    let reached = false;

    for (let t = 0; t < maxEpisodeSteps; t++) {
      this.#visitCounts[state]++;
      const action =
        rng.next() < this.#epsilon
          ? rng.int(ACTION_COUNT)
          : this.bestActionFromQ(state);

      const nextS = this.nextState(state, action);
      path.push(nextS);
      totalReturn += discount * stepReward;
      discount *= this.#gamma;
      if (nextS === goalIndex) {
        totalReturn += discount * goalReward;
      }

      const nextBest =
        nextS === goalIndex ? goalReward : this.maxQ(nextS);
      const tdError = stepReward + this.#gamma * nextBest - this.#qTable[state * ACTION_COUNT + action];
      this.#qTable[state * ACTION_COUNT + action] += this.#alpha * tdError;
      this.#values[state] = this.maxQ(state);

      const absErr = Math.abs(tdError);
      if (absErr > maxDelta) maxDelta = absErr;

      state = nextS;
      if (state === goalIndex) {
        this.#visitCounts[goalIndex]++;
        this.#values[goalIndex] = goalReward;
        reached = true;
        break;
      }
    }

    this.#bellmanDelta = maxDelta;
    this.#agentPath = path;
    this.#episodeReturn = totalReturn;
    this.#reachedGoal = reached;
  }

  private runTd0Episode(rng: Rng): void {
    const { startIndex, goalIndex, stepReward, goalReward, maxEpisodeSteps } = this.#config;
    const cellCount = this.#values.length;
    const path: number[] = [startIndex];
    let state = startIndex;
    let totalReturn = 0;
    let maxDelta = 0;
    let discount = 1;
    let reached = false;

    this.#values[goalIndex] = goalReward;
    for (let t = 0; t < maxEpisodeSteps; t++) {
      this.#visitCounts[state]++;
      const action =
        rng.next() < this.#epsilon
          ? rng.int(ACTION_COUNT)
          : this.bestActionFromValues(state);

      const nextS = this.nextState(state, action);
      path.push(nextS);
      totalReturn += discount * stepReward;
      discount *= this.#gamma;
      if (nextS === goalIndex) {
        totalReturn += discount * goalReward;
      }

      const nextVal = nextS === goalIndex ? goalReward : this.#values[nextS];
      const tdError = stepReward + this.#gamma * nextVal - this.#values[state];
      this.#values[state] += this.#alpha * tdError;

      const absErr = Math.abs(tdError);
      if (absErr > maxDelta) maxDelta = absErr;

      state = nextS;
      if (state === goalIndex) {
        this.#visitCounts[goalIndex]++;
        reached = true;
        break;
      }
    }

    // Keep Q-table synchronized with one-step lookahead over learned V(s).
    for (let s = 0; s < cellCount; s++) {
      if (this.#walls[s] === 1 || s === goalIndex) continue;
      for (let a = 0; a < ACTION_COUNT; a++) {
        const nextS = this.nextState(s, a);
        this.#qTable[s * ACTION_COUNT + a] = stepReward + this.#gamma * this.#values[nextS];
      }
    }

    this.#bellmanDelta = maxDelta;
    this.#agentPath = path;
    this.#episodeReturn = totalReturn;
    this.#reachedGoal = reached;
  }

  private nextState(state: number, action: number): number {
    const { rows, cols } = this.#config;
    const r = Math.floor(state / cols);
    const c = state % cols;
    const nr = r + ACTION_DELTAS[action][0];
    const nc = c + ACTION_DELTAS[action][1];
    if (nr < 0 || nr >= rows || nc < 0 || nc >= cols) return state;
    const nextIdx = nr * cols + nc;
    return this.#walls[nextIdx] === 1 ? state : nextIdx;
  }

  private bestActionFromQ(state: number): number {
    const off = state * ACTION_COUNT;
    let bestAction = 0;
    let bestVal = this.#qTable[off];
    for (let a = 1; a < ACTION_COUNT; a++) {
      const val = this.#qTable[off + a];
      if (val > bestVal) {
        bestVal = val;
        bestAction = a;
      }
    }
    return bestAction;
  }

  private bestActionFromValues(state: number): number {
    const { goalIndex, stepReward, goalReward } = this.#config;
    let bestAction = 0;
    let bestVal = -Infinity;
    for (let a = 0; a < ACTION_COUNT; a++) {
      const nextS = this.nextState(state, a);
      const nextVal = nextS === goalIndex ? goalReward : this.#values[nextS];
      const q = stepReward + this.#gamma * nextVal;
      if (q > bestVal) {
        bestVal = q;
        bestAction = a;
      }
    }
    return bestAction;
  }

  private maxQ(state: number): number {
    const off = state * ACTION_COUNT;
    let best = this.#qTable[off];
    for (let a = 1; a < ACTION_COUNT; a++) {
      if (this.#qTable[off + a] > best) best = this.#qTable[off + a];
    }
    return best;
  }

  private derivePolicy(): Int8Array {
    const cellCount = this.#values.length;
    const policy = new Int8Array(cellCount).fill(-1);
    for (let s = 0; s < cellCount; s++) {
      if (this.#walls[s] === 1 || s === this.#config.goalIndex) continue;
      policy[s] = this.bestActionFromQ(s);
    }
    return policy;
  }

  private rolloutGreedyPath(): { path: number[]; totalReturn: number; reachedGoal: boolean } {
    const { startIndex, goalIndex, rows, cols, stepReward, goalReward } = this.#config;
    const path: number[] = [startIndex];
    const visited = new Set<number>([startIndex]);
    let cur = startIndex;
    let totalReturn = 0;
    let discount = 1;

    for (let t = 0; t < rows * cols; t++) {
      if (cur === goalIndex) return { path, totalReturn, reachedGoal: true };
      const action = this.bestActionFromQ(cur);
      const nextS = this.nextState(cur, action);
      path.push(nextS);
      totalReturn += discount * stepReward;
      discount *= this.#gamma;
      cur = nextS;
      if (cur === goalIndex) {
        totalReturn += discount * goalReward;
        return { path, totalReturn, reachedGoal: true };
      }
      if (visited.has(cur)) break;
      visited.add(cur);
    }

    return { path, totalReturn, reachedGoal: false };
  }
}

function assertAlgorithm(algorithm: GridWorldAlgorithm): void {
  if (algorithm !== 'value-iteration' && algorithm !== 'q-learning' && algorithm !== 'td0') {
    throw new Error(`Unsupported GridWorld algorithm "${String(algorithm)}"`);
  }
}
