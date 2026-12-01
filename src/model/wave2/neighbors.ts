import type {
  AlgorithmDescriptor,
  HyperparameterValue,
  PointCloudPayload,
} from '../../telemetry/types';
import type { AlgorithmEngine, AlgorithmWeights } from '../engine';
import { Rng } from '../rng';

export type NeighborAlgorithm = 'knn' | 'dbscan';

export interface NeighborEngineConfig {
  readonly seed: number;
  readonly algorithm: NeighborAlgorithm;
  readonly sampleCount: number;
  readonly k: number;
  readonly epsilon: number;
  readonly minPoints: number;
  readonly classCount: number;
}

export const DEFAULT_NEIGHBOR_CONFIG: NeighborEngineConfig = {
  seed: 2028,
  algorithm: 'knn',
  sampleCount: 120,
  k: 7,
  epsilon: 0.72,
  minPoints: 5,
  classCount: 3,
};

export interface NeighborSnapshot extends PointCloudPayload {
  readonly accuracy: number;
  readonly clusterCount: number;
  readonly noiseRatio: number;
  readonly coreCount: number;
  readonly borderCount: number;
  readonly noiseCount: number;
  readonly neighborIndices: readonly number[];
  readonly voteBreakdown: Int32Array;
  readonly pointTypes: Int8Array;
}

export const NEIGHBOR_DESCRIPTOR: AlgorithmDescriptor = {
  id: 'knn-dbscan',
  name: 'K-Nearest Neighbors & DBSCAN',
  shortName: 'KNN / DBSCAN',
  wave: 2,
  category: 'clustering',
  description: 'Exact k-nearest-neighbor voting and epsilon-radius density reachability.',
  supportedViews: ['point-cloud'],
  hyperparameters: [
    {
      kind: 'number',
      key: 'k',
      label: 'K neighbors',
      min: 1,
      max: 25,
      step: 1,
      defaultValue: DEFAULT_NEIGHBOR_CONFIG.k,
    },
    {
      kind: 'number',
      key: 'epsilon',
      label: 'Epsilon radius',
      min: 0.05,
      max: 3,
      step: 0.01,
      defaultValue: DEFAULT_NEIGHBOR_CONFIG.epsilon,
    },
    {
      kind: 'number',
      key: 'minPoints',
      label: 'Minimum points',
      min: 2,
      max: 20,
      step: 1,
      defaultValue: DEFAULT_NEIGHBOR_CONFIG.minPoints,
    },
  ],
  defaultHyperparams: {
    k: DEFAULT_NEIGHBOR_CONFIG.k,
    epsilon: DEFAULT_NEIGHBOR_CONFIG.epsilon,
    minPoints: DEFAULT_NEIGHBOR_CONFIG.minPoints,
  },
};

/**
 * Exact, time-stepped KNN probe or deterministic DBSCAN over a seeded 2D cloud.
 */
export class NeighborEngine implements AlgorithmEngine<NeighborSnapshot, AlgorithmDescriptor> {
  readonly #config: NeighborEngineConfig;
  readonly #points: Float32Array;
  readonly #trueLabels: Int32Array;
  #k: number;
  #epsilon: number;
  #minPoints: number;
  #queryIndex = 0;
  #step = 0;

  constructor(config: Partial<NeighborEngineConfig> = {}) {
    this.#config = { ...DEFAULT_NEIGHBOR_CONFIG, ...config };
    if (!Number.isInteger(this.#config.sampleCount) || this.#config.sampleCount < 4) {
      throw new Error('sampleCount must be an integer of at least 4');
    }
    if (!Number.isInteger(this.#config.classCount) || this.#config.classCount < 2) {
      throw new Error('classCount must be an integer of at least 2');
    }
    this.#k = this.#config.k;
    this.#epsilon = this.#config.epsilon;
    this.#minPoints = this.#config.minPoints;
    this.validateHyperparameters();
    this.#points = new Float32Array(this.#config.sampleCount * 2);
    this.#trueLabels = new Int32Array(this.#config.sampleCount);
    this.generateCloud(new Rng(this.#config.seed));
  }

  get step(): number {
    return this.#step;
  }

  trainStep(): number {
    this.#step++;
    this.#queryIndex = (this.#queryIndex + 1) % this.#config.sampleCount;
    const snapshot = this.snapshot();
    return this.#config.algorithm === 'knn' ? 1 - snapshot.accuracy : snapshot.noiseRatio;
  }

  snapshot(): NeighborSnapshot {
    if (this.#config.algorithm === 'knn') return this.knnSnapshot();
    return this.dbscanSnapshot();
  }

  topology(): AlgorithmDescriptor {
    return NEIGHBOR_DESCRIPTOR;
  }

  getHyperparameters(): Readonly<Record<string, HyperparameterValue>> {
    return { k: this.#k, epsilon: this.#epsilon, minPoints: this.#minPoints };
  }

  setHyperparameter(key: string, value: HyperparameterValue): void {
    if (key === 'k') {
      if (
        typeof value !== 'number' ||
        !Number.isInteger(value) ||
        value < 1 ||
        value >= this.#config.sampleCount
      ) {
        throw new Error('k must be an integer between 1 and sampleCount - 1');
      }
      this.#k = value;
      return;
    }
    if (key === 'epsilon') {
      if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
        throw new Error('epsilon must be positive and finite');
      }
      this.#epsilon = value;
      return;
    }
    if (key === 'minPoints') {
      if (
        typeof value !== 'number' ||
        !Number.isInteger(value) ||
        value < 2 ||
        value > this.#config.sampleCount
      ) {
        throw new Error('minPoints must be between 2 and sampleCount');
      }
      this.#minPoints = value;
      return;
    }
    throw new Error(`Unknown neighborhood hyperparameter "${key}"`);
  }

  getWeights(): AlgorithmWeights {
    return {
      step: new Float32Array([this.#step]),
      queryIndex: new Float32Array([this.#queryIndex]),
    };
  }

  loadWeights(weights: AlgorithmWeights): void {
    if (
      Object.keys(weights).length !== 2 ||
      !Object.hasOwn(weights, 'step') ||
      !Object.hasOwn(weights, 'queryIndex')
    ) {
      throw new Error('Weights must contain exactly: step, queryIndex');
    }
    for (const key of ['step', 'queryIndex']) {
      if (!(weights[key] instanceof Float32Array) || weights[key].length !== 1) {
        throw new Error(`Weight "${key}" must be a Float32Array of length 1`);
      }
    }
    const step = weights.step[0];
    const queryIndex = weights.queryIndex[0];
    if (!Number.isInteger(step) || step < 0) throw new Error('step must be a non-negative integer');
    if (
      !Number.isInteger(queryIndex) ||
      queryIndex < 0 ||
      queryIndex >= this.#config.sampleCount
    ) {
      throw new Error('queryIndex is out of range');
    }
    this.#step = step;
    this.#queryIndex = queryIndex;
  }

  private generateCloud(rng: Rng): void {
    for (let i = 0; i < this.#config.sampleCount; i++) {
      const label = i % this.#config.classCount;
      const angle = (2 * Math.PI * label) / this.#config.classCount;
      this.#trueLabels[i] = label;
      this.#points[i * 2] = 2.3 * Math.cos(angle) + rng.gaussian() * 0.38;
      this.#points[i * 2 + 1] = 2.3 * Math.sin(angle) + rng.gaussian() * 0.38;
    }
  }

  private knnSnapshot(): NeighborSnapshot {
    const predictions = new Int32Array(this.#config.sampleCount);
    let correct = 0;
    for (let i = 0; i < predictions.length; i++) {
      predictions[i] = this.classify(i);
      if (predictions[i] === this.#trueLabels[i]) correct++;
    }
    const neighbors = this.nearestNeighbors(this.#queryIndex);
    const votes = new Int32Array(this.#config.classCount);
    for (const index of neighbors) votes[this.#trueLabels[index]]++;
    return {
      ...this.baseSnapshot(predictions),
      highlighted: neighbors,
      accuracy: correct / predictions.length,
      clusterCount: this.#config.classCount,
      noiseRatio: 0,
      coreCount: this.#config.sampleCount,
      borderCount: 0,
      noiseCount: 0,
      neighborIndices: neighbors,
      voteBreakdown: votes,
      pointTypes: new Int8Array(this.#config.sampleCount),
    };
  }

  private dbscanSnapshot(): NeighborSnapshot {
    const labels = new Int32Array(this.#config.sampleCount);
    labels.fill(-1);
    const pointTypes = new Int8Array(this.#config.sampleCount);
    pointTypes.fill(2);
    const neighbors = Array.from({ length: this.#config.sampleCount }, (_, index) =>
      this.radiusNeighbors(index),
    );
    const visited = new Uint8Array(this.#config.sampleCount);
    let clusterCount = 0;

    for (let start = 0; start < this.#config.sampleCount; start++) {
      if (visited[start]) continue;
      visited[start] = 1;
      if (neighbors[start].length < this.#minPoints) continue;
      pointTypes[start] = 0;
      const seeds = [...neighbors[start]];
      const queued = new Uint8Array(this.#config.sampleCount);
      for (const index of seeds) queued[index] = 1;
      labels[start] = clusterCount;
      let cursor = 0;
      while (cursor < seeds.length) {
        const point = seeds[cursor++];
        if (!visited[point]) {
          visited[point] = 1;
          if (neighbors[point].length >= this.#minPoints) {
            for (const reached of neighbors[point]) {
              if (!queued[reached]) {
                queued[reached] = 1;
                seeds.push(reached);
              }
            }
          }
        }
        if (labels[point] < 0) labels[point] = clusterCount;
      }
      clusterCount++;
    }

    let coreCount = 0;
    let borderCount = 0;
    let noiseCount = 0;
    for (let i = 0; i < pointTypes.length; i++) {
      if (neighbors[i].length >= this.#minPoints) {
        pointTypes[i] = 0;
        coreCount++;
      } else if (labels[i] >= 0) {
        pointTypes[i] = 1;
        borderCount++;
      } else {
        pointTypes[i] = 2;
        noiseCount++;
      }
    }
    const queryNeighbors = neighbors[this.#queryIndex].slice();
    return {
      ...this.baseSnapshot(labels),
      highlighted: queryNeighbors,
      accuracy: 0,
      clusterCount,
      noiseRatio: noiseCount / this.#config.sampleCount,
      coreCount,
      borderCount,
      noiseCount,
      neighborIndices: queryNeighbors,
      voteBreakdown: new Int32Array(clusterCount),
      pointTypes,
    };
  }

  private baseSnapshot(labels: Int32Array): PointCloudPayload {
    const positions = new Float32Array(this.#config.sampleCount * 3);
    for (let i = 0; i < this.#config.sampleCount; i++) {
      positions[i * 3] = this.#points[i * 2];
      positions[i * 3 + 1] = labels[i];
      positions[i * 3 + 2] = this.#points[i * 2 + 1];
    }
    return {
      kind: 'point-cloud',
      step: this.#step,
      positions,
      labels: labels.slice(),
    };
  }

  private classify(index: number): number {
    const votes = new Int32Array(this.#config.classCount);
    for (const neighbor of this.nearestNeighbors(index)) votes[this.#trueLabels[neighbor]]++;
    return argmax(votes);
  }

  private nearestNeighbors(query: number): number[] {
    return Array.from({ length: this.#config.sampleCount }, (_, index) => index)
      .filter((index) => index !== query)
      .sort(
        (a, b) =>
          this.squaredDistance(query, a) - this.squaredDistance(query, b) ||
          a - b,
      )
      .slice(0, this.#k);
  }

  private radiusNeighbors(query: number): number[] {
    const result: number[] = [];
    const epsilonSquared = this.#epsilon * this.#epsilon;
    for (let i = 0; i < this.#config.sampleCount; i++) {
      if (this.squaredDistance(query, i) <= epsilonSquared) result.push(i);
    }
    return result;
  }

  private squaredDistance(a: number, b: number): number {
    const dx = this.#points[a * 2] - this.#points[b * 2];
    const dy = this.#points[a * 2 + 1] - this.#points[b * 2 + 1];
    return dx * dx + dy * dy;
  }

  private validateHyperparameters(): void {
    if (!Number.isInteger(this.#k) || this.#k < 1 || this.#k >= this.#config.sampleCount) {
      throw new Error('k must be between 1 and sampleCount - 1');
    }
    if (!Number.isFinite(this.#epsilon) || this.#epsilon <= 0) {
      throw new Error('epsilon must be positive and finite');
    }
    if (
      !Number.isInteger(this.#minPoints) ||
      this.#minPoints < 2 ||
      this.#minPoints > this.#config.sampleCount
    ) {
      throw new Error('minPoints must be between 2 and sampleCount');
    }
  }
}

function argmax(values: Int32Array): number {
  let best = 0;
  for (let i = 1; i < values.length; i++) {
    if (values[i] > values[best]) best = i;
  }
  return best;
}
