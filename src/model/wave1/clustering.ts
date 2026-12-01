import type {
  AlgorithmDescriptor,
  EllipsoidDescriptor,
  HyperparameterValue,
  PointCloudPayload,
} from '../../telemetry/types';
import type { AlgorithmEngine, AlgorithmWeights } from '../engine';
import { Rng } from '../rng';

export type ClusteringAlgorithm = 'kmeans' | 'gmm';

export interface ClusteringEngineConfig {
  readonly seed: number;
  readonly algorithm: ClusteringAlgorithm;
  readonly clusterCount: number;
  readonly sampleCount: number;
  readonly regularization: number;
}

export const DEFAULT_CLUSTERING_CONFIG: ClusteringEngineConfig = {
  seed: 2718,
  algorithm: 'kmeans',
  clusterCount: 3,
  sampleCount: 120,
  regularization: 1e-4,
};

export interface ClusteringSnapshot extends PointCloudPayload {
  readonly inertia: number;
  readonly logLikelihood: number;
  readonly clusterSizes: Int32Array;
  readonly responsibilityEntropy: number;
  readonly responsibilities: Float32Array;
}

export const CLUSTERING_DESCRIPTOR: AlgorithmDescriptor = {
  id: 'kmeans-gmm',
  name: 'K-Means & Gaussian Mixture Models (EM)',
  shortName: 'K-Means / GMM',
  wave: 1,
  category: 'clustering',
  description: 'K-means++ with Lloyd updates or Gaussian EM with covariance ellipsoids.',
  supportedViews: ['point-cloud'],
  hyperparameters: [
    {
      kind: 'number',
      key: 'regularization',
      label: 'Covariance regularization',
      min: 1e-6,
      max: 0.1,
      step: 1e-6,
      defaultValue: DEFAULT_CLUSTERING_CONFIG.regularization,
      logScale: true,
    },
  ],
  defaultHyperparams: { regularization: DEFAULT_CLUSTERING_CONFIG.regularization },
};

/**
 * Deterministic two-dimensional clustering engine. GMM mode uses the same
 * seeded blobs and full 2x2 covariance matrices, regularized on each M-step.
 */
export class ClusteringEngine
  implements AlgorithmEngine<ClusteringSnapshot, AlgorithmDescriptor>
{
  readonly #config: ClusteringEngineConfig;
  readonly #points: Float32Array;
  readonly #centroids: Float32Array;
  readonly #covariances: Float32Array;
  readonly #mixtures: Float32Array;
  readonly #assignments: Int32Array;
  #regularization: number;
  #step = 0;

  constructor(config: Partial<ClusteringEngineConfig> = {}) {
    this.#config = { ...DEFAULT_CLUSTERING_CONFIG, ...config };
    const { clusterCount, sampleCount, regularization } = this.#config;
    if (!Number.isInteger(clusterCount) || clusterCount < 2 || clusterCount > sampleCount) {
      throw new Error('clusterCount must be an integer between 2 and sampleCount');
    }
    if (regularization <= 0 || !Number.isFinite(regularization)) {
      throw new Error('regularization must be positive and finite');
    }
    this.#regularization = regularization;
    this.#points = new Float32Array(sampleCount * 2);
    this.#centroids = new Float32Array(clusterCount * 2);
    this.#covariances = new Float32Array(clusterCount * 4);
    this.#mixtures = new Float32Array(clusterCount);
    this.#assignments = new Int32Array(sampleCount);
    this.#mixtures.fill(1 / clusterCount);

    const rng = new Rng(this.#config.seed);
    const centers = new Float32Array(clusterCount * 2);
    for (let cluster = 0; cluster < clusterCount; cluster++) {
      const angle = (2 * Math.PI * cluster) / clusterCount;
      centers[cluster * 2] = 2.8 * Math.cos(angle);
      centers[cluster * 2 + 1] = 2.8 * Math.sin(angle);
    }
    for (let i = 0; i < sampleCount; i++) {
      const cluster = i % clusterCount;
      this.#points[i * 2] = centers[cluster * 2] + rng.gaussian() * 0.48;
      this.#points[i * 2 + 1] = centers[cluster * 2 + 1] + rng.gaussian() * 0.48;
    }
    this.initializeKMeansPlusPlus(rng);
    this.initializeCovariances();
  }

  get step(): number {
    return this.#step;
  }

  trainStep(): number {
    if (this.#config.algorithm === 'kmeans') this.lloydStep();
    else this.emStep();
    this.#step++;
    return this.#config.algorithm === 'kmeans' ? -this.inertia() : -this.meanLogLikelihood();
  }

  snapshot(): ClusteringSnapshot {
    const responsibilities =
      this.#config.algorithm === 'gmm'
        ? this.expectation().responsibilities
        : this.kmeansResponsibilities();
    const clusterSizes = new Int32Array(this.#config.clusterCount);
    let entropy = 0;
    for (let i = 0; i < this.#config.sampleCount; i++) {
      let assignment = 0;
      for (let c = 1; c < this.#config.clusterCount; c++) {
        if (
          responsibilities[i * this.#config.clusterCount + c] >
          responsibilities[i * this.#config.clusterCount + assignment]
        ) {
          assignment = c;
        }
      }
      this.#assignments[i] = assignment;
      clusterSizes[assignment]++;
      for (let c = 0; c < this.#config.clusterCount; c++) {
        const responsibility = responsibilities[i * this.#config.clusterCount + c];
        if (responsibility > 0) entropy -= responsibility * Math.log(responsibility);
      }
    }
    entropy /= this.#config.sampleCount;

    const positions = new Float32Array(this.#config.sampleCount * 3);
    for (let i = 0; i < this.#config.sampleCount; i++) {
      positions[i * 3] = this.#points[i * 2];
      positions[i * 3 + 1] = 0;
      positions[i * 3 + 2] = this.#points[i * 2 + 1];
    }
    const centroids = new Float32Array(this.#config.clusterCount * 3);
    for (let c = 0; c < this.#config.clusterCount; c++) {
      centroids[c * 3] = this.#centroids[c * 2];
      centroids[c * 3 + 1] = 0;
      centroids[c * 3 + 2] = this.#centroids[c * 2 + 1];
    }
    const ellipsoids = this.#config.algorithm === 'gmm' ? this.ellipsoids() : undefined;

    return {
      kind: 'point-cloud',
      step: this.#step,
      positions,
      labels: this.#assignments.slice(),
      centroids,
      assignments: this.#assignments.slice(),
      ellipsoids,
      inertia: this.inertia(),
      logLikelihood:
        this.#config.algorithm === 'gmm' ? this.meanLogLikelihood() : Number.NEGATIVE_INFINITY,
      clusterSizes,
      responsibilityEntropy: entropy,
      responsibilities,
    };
  }

  topology(): AlgorithmDescriptor {
    return CLUSTERING_DESCRIPTOR;
  }

  getHyperparameters(): Readonly<Record<string, HyperparameterValue>> {
    return { regularization: this.#regularization };
  }

  setHyperparameter(key: string, value: HyperparameterValue): void {
    if (
      key !== 'regularization' ||
      typeof value !== 'number' ||
      !Number.isFinite(value) ||
      value <= 0
    ) {
      throw new Error(`Invalid clustering hyperparameter "${key}"`);
    }
    this.#regularization = value;
  }

  getWeights(): AlgorithmWeights {
    return {
      step: new Float32Array([this.#step]),
      centroids: this.#centroids.slice(),
      covariances: this.#covariances.slice(),
      mixtures: this.#mixtures.slice(),
    };
  }

  loadWeights(weights: AlgorithmWeights): void {
    const destinations: Record<string, Float32Array> = {
      step: new Float32Array(1),
      centroids: this.#centroids,
      covariances: this.#covariances,
      mixtures: this.#mixtures,
    };
    const keys = Object.keys(destinations);
    if (
      Object.keys(weights).length !== keys.length ||
      keys.some((key) => !Object.hasOwn(weights, key))
    ) {
      throw new Error(`Weights must contain exactly: ${keys.join(', ')}`);
    }
    for (const key of keys) {
      const source = weights[key];
      const destination = destinations[key];
      if (!(source instanceof Float32Array) || source.length !== destination.length) {
        throw new Error(`Weight "${key}" must be a Float32Array of length ${destination.length}`);
      }
    }
    this.#step = weights.step[0];
    this.#centroids.set(weights.centroids);
    this.#covariances.set(weights.covariances);
    this.#mixtures.set(weights.mixtures);
  }

  private initializeKMeansPlusPlus(rng: Rng): void {
    const first = rng.int(this.#config.sampleCount) * 2;
    this.#centroids.set(this.#points.subarray(first, first + 2), 0);
    for (let c = 1; c < this.#config.clusterCount; c++) {
      const distances = new Float32Array(this.#config.sampleCount);
      let total = 0;
      for (let i = 0; i < this.#config.sampleCount; i++) {
        let nearest = Infinity;
        for (let prior = 0; prior < c; prior++) {
          nearest = Math.min(
            nearest,
            squaredDistance(this.#points, i * 2, this.#centroids, prior * 2),
          );
        }
        distances[i] = nearest;
        total += nearest;
      }
      let draw = rng.next() * total;
      let selected = 0;
      for (; selected < distances.length - 1; selected++) {
        draw -= distances[selected];
        if (draw <= 0) break;
      }
      this.#centroids.set(this.#points.subarray(selected * 2, selected * 2 + 2), c * 2);
    }
  }

  private initializeCovariances(): void {
    for (let c = 0; c < this.#config.clusterCount; c++) {
      const offset = c * 4;
      this.#covariances[offset] = 1 + this.#regularization;
      this.#covariances[offset + 1] = 0;
      this.#covariances[offset + 2] = 0;
      this.#covariances[offset + 3] = 1 + this.#regularization;
    }
  }

  private lloydStep(): void {
    const responsibilities = this.kmeansResponsibilities();
    const sums = new Float32Array(this.#config.clusterCount * 2);
    const counts = new Int32Array(this.#config.clusterCount);
    for (let i = 0; i < this.#config.sampleCount; i++) {
      const assignment = argmax(responsibilities, i * this.#config.clusterCount, this.#config.clusterCount);
      counts[assignment]++;
      sums[assignment * 2] += this.#points[i * 2];
      sums[assignment * 2 + 1] += this.#points[i * 2 + 1];
    }
    for (let c = 0; c < this.#config.clusterCount; c++) {
      if (counts[c] === 0) continue;
      this.#centroids[c * 2] = sums[c * 2] / counts[c];
      this.#centroids[c * 2 + 1] = sums[c * 2 + 1] / counts[c];
    }
  }

  private kmeansResponsibilities(): Float32Array {
    const responsibilities = new Float32Array(
      this.#config.sampleCount * this.#config.clusterCount,
    );
    for (let i = 0; i < this.#config.sampleCount; i++) {
      let best = 0;
      let distance = Infinity;
      for (let c = 0; c < this.#config.clusterCount; c++) {
        const candidate = squaredDistance(this.#points, i * 2, this.#centroids, c * 2);
        if (candidate < distance) {
          best = c;
          distance = candidate;
        }
      }
      responsibilities[i * this.#config.clusterCount + best] = 1;
    }
    return responsibilities;
  }

  private emStep(): void {
    const { responsibilities } = this.expectation();
    const counts = new Float32Array(this.#config.clusterCount);
    for (let c = 0; c < this.#config.clusterCount; c++) {
      let sumX = 0;
      let sumY = 0;
      for (let i = 0; i < this.#config.sampleCount; i++) {
        const responsibility = responsibilities[i * this.#config.clusterCount + c];
        counts[c] += responsibility;
        sumX += responsibility * this.#points[i * 2];
        sumY += responsibility * this.#points[i * 2 + 1];
      }
      counts[c] = Math.max(counts[c], Number.EPSILON);
      this.#centroids[c * 2] = sumX / counts[c];
      this.#centroids[c * 2 + 1] = sumY / counts[c];
      this.#mixtures[c] = Math.max(counts[c] / this.#config.sampleCount, Number.EPSILON);

      let xx = 0;
      let xy = 0;
      let yy = 0;
      for (let i = 0; i < this.#config.sampleCount; i++) {
        const responsibility = responsibilities[i * this.#config.clusterCount + c];
        const dx = this.#points[i * 2] - this.#centroids[c * 2];
        const dy = this.#points[i * 2 + 1] - this.#centroids[c * 2 + 1];
        xx += responsibility * dx * dx;
        xy += responsibility * dx * dy;
        yy += responsibility * dy * dy;
      }
      const offset = c * 4;
      this.#covariances[offset] = xx / counts[c] + this.#regularization;
      this.#covariances[offset + 1] = xy / counts[c];
      this.#covariances[offset + 2] = xy / counts[c];
      this.#covariances[offset + 3] = yy / counts[c] + this.#regularization;
    }
    let mixtureSum = 0;
    for (const mixture of this.#mixtures) mixtureSum += mixture;
    for (let c = 0; c < this.#config.clusterCount; c++) {
      this.#mixtures[c] /= mixtureSum;
    }
  }

  private expectation(): { responsibilities: Float32Array; logLikelihood: number } {
    const responsibilities = new Float32Array(
      this.#config.sampleCount * this.#config.clusterCount,
    );
    let logLikelihood = 0;
    for (let i = 0; i < this.#config.sampleCount; i++) {
      let max = -Infinity;
      for (let c = 0; c < this.#config.clusterCount; c++) {
        const log = Math.log(this.#mixtures[c]) + this.logGaussian(i, c);
        responsibilities[i * this.#config.clusterCount + c] = log;
        if (log > max) max = log;
      }
      let sum = 0;
      for (let c = 0; c < this.#config.clusterCount; c++) {
        const value = Math.exp(
          responsibilities[i * this.#config.clusterCount + c] - max,
        );
        responsibilities[i * this.#config.clusterCount + c] = value;
        sum += value;
      }
      const logTotal = max + Math.log(sum);
      logLikelihood += logTotal;
      for (let c = 0; c < this.#config.clusterCount; c++) {
        responsibilities[i * this.#config.clusterCount + c] /= sum;
      }
    }
    return { responsibilities, logLikelihood };
  }

  private logGaussian(pointIndex: number, cluster: number): number {
    const offset = cluster * 4;
    const xx = this.#covariances[offset];
    const xy = this.#covariances[offset + 1];
    const yy = this.#covariances[offset + 3];
    const determinant = Math.max(xx * yy - xy * xy, this.#regularization);
    const dx = this.#points[pointIndex * 2] - this.#centroids[cluster * 2];
    const dy = this.#points[pointIndex * 2 + 1] - this.#centroids[cluster * 2 + 1];
    const quadratic = (yy * dx * dx - 2 * xy * dx * dy + xx * dy * dy) / determinant;
    return -Math.log(2 * Math.PI) - 0.5 * Math.log(determinant) - 0.5 * quadratic;
  }

  private inertia(): number {
    let inertia = 0;
    for (let i = 0; i < this.#config.sampleCount; i++) {
      let nearest = Infinity;
      for (let c = 0; c < this.#config.clusterCount; c++) {
        nearest = Math.min(
          nearest,
          squaredDistance(this.#points, i * 2, this.#centroids, c * 2),
        );
      }
      inertia += nearest;
    }
    return inertia;
  }

  private meanLogLikelihood(): number {
    return this.expectation().logLikelihood / this.#config.sampleCount;
  }

  private ellipsoids(): EllipsoidDescriptor[] {
    const colors = ['phosphor', 'amber', 'cyan', 'magenta', 'frame', 'dim'] as const;
    return Array.from({ length: this.#config.clusterCount }, (_, cluster) => {
      const offset = cluster * 4;
      const xx = this.#covariances[offset];
      const xy = this.#covariances[offset + 1];
      const yy = this.#covariances[offset + 3];
      const discriminant = Math.sqrt((xx - yy) ** 2 + 4 * xy * xy);
      return {
        center: [
          this.#centroids[cluster * 2],
          0,
          this.#centroids[cluster * 2 + 1],
        ],
        axes: [
          Math.sqrt(Math.max((xx + yy + discriminant) / 2, 0)) * 2,
          0.05,
          Math.sqrt(Math.max((xx + yy - discriminant) / 2, 0)) * 2,
        ],
        colorKey: colors[cluster % colors.length],
      };
    });
  }
}

function squaredDistance(a: Float32Array, ai: number, b: Float32Array, bi: number): number {
  const dx = a[ai] - b[bi];
  const dy = a[ai + 1] - b[bi + 1];
  return dx * dx + dy * dy;
}

function argmax(values: Float32Array, offset: number, length: number): number {
  let best = 0;
  for (let i = 1; i < length; i++) {
    if (values[offset + i] > values[offset + best]) best = i;
  }
  return best;
}
