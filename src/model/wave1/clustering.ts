import type {
  AlgorithmDescriptor,
  EllipsoidDescriptor,
  HyperparameterValue,
  PointCloudPayload,
} from '../../telemetry/types';
import type { AlgorithmEngine, AlgorithmWeights, BaselinePointCloudConsumer } from '../engine';
import { Rng } from '../rng';

export type ClusteringAlgorithm = 'kmeans' | 'gmm';
export type ClusteringInitMode = 'clustered' | 'kmeans++';

export interface ClusteringEngineConfig {
  readonly seed: number;
  readonly algorithm: ClusteringAlgorithm;
  readonly initMode: ClusteringInitMode;
  readonly clusterCount: number;
  readonly sampleCount: number;
  readonly regularization: number;
}

export const DEFAULT_CLUSTERING_CONFIG: ClusteringEngineConfig = {
  seed: 2718,
  algorithm: 'kmeans',
  initMode: 'clustered',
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
  readonly converged: boolean;
}

export const CLUSTERING_DESCRIPTOR: AlgorithmDescriptor = {
  id: 'kmeans-gmm',
  name: 'K-Means & Gaussian Mixture Models (EM)',
  shortName: 'K-Means / GMM',
  wave: 1,
  category: 'clustering',
  description: 'K-means++ / origin-bunched Lloyd updates or Gaussian EM with oriented covariance ellipsoids.',
  supportedViews: ['point-cloud'],
  hyperparameters: [
    {
      kind: 'select',
      key: 'algorithm',
      label: 'Algorithm',
      options: [
        { value: 'gmm', label: 'GMM (EM)' },
        { value: 'kmeans', label: 'K-Means (Lloyd)' },
      ],
      defaultValue: 'gmm',
    },
    {
      kind: 'select',
      key: 'initMode',
      label: 'Initialization',
      options: [
        { value: 'clustered', label: 'Clustered (Origin)' },
        { value: 'kmeans++', label: 'K-Means++' },
      ],
      defaultValue: 'clustered',
    },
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
  defaultHyperparams: {
    algorithm: 'gmm',
    initMode: 'clustered',
    regularization: DEFAULT_CLUSTERING_CONFIG.regularization,
  },
};

const TRAIL_POINT_LIMIT = 64;

/**
 * Deterministic two-dimensional clustering engine. Generates anisotropic tilted
 * blobs and tracks centroid trajectories, soft confidences, and oriented
 * covariance ellipses as Lloyd or EM steps unfold.
 */
export class ClusteringEngine
  implements AlgorithmEngine<ClusteringSnapshot, AlgorithmDescriptor>, BaselinePointCloudConsumer
{
  readonly #config: ClusteringEngineConfig;
  #sampleCount: number;
  #points: Float32Array;
  readonly #centroids: Float32Array;
  readonly #covariances: Float32Array;
  readonly #mixtures: Float32Array;
  #assignments: Int32Array;
  #externalTokenLabels: readonly string[] | undefined;
  #algorithm: ClusteringAlgorithm;
  #initMode: ClusteringInitMode;
  #regularization: number;
  #step = 0;
  #lastMaxShift = Number.POSITIVE_INFINITY;
  #centroidTrails: number[][] = [];

  constructor(config: Partial<ClusteringEngineConfig> = {}) {
    this.#config = { ...DEFAULT_CLUSTERING_CONFIG, ...config };
    const { clusterCount, sampleCount, regularization } = this.#config;
    if (!Number.isInteger(clusterCount) || clusterCount < 2 || clusterCount > sampleCount) {
      throw new Error('clusterCount must be an integer between 2 and sampleCount');
    }
    if (regularization <= 0 || !Number.isFinite(regularization)) {
      throw new Error('regularization must be positive and finite');
    }
    this.#algorithm = this.#config.algorithm;
    this.#initMode = this.#config.initMode;
    this.#regularization = regularization;
    this.#sampleCount = sampleCount;
    this.#points = new Float32Array(sampleCount * 2);
    this.#centroids = new Float32Array(clusterCount * 2);
    this.#covariances = new Float32Array(clusterCount * 4);
    this.#mixtures = new Float32Array(clusterCount);
    this.#assignments = new Int32Array(sampleCount);

    const rng = new Rng(this.#config.seed);
    this.generateSyntheticPoints(rng);
    this.resetInitialization(rng);
  }

  setExternalCloud(
    positions3D: Float32Array,
    labels: Int32Array,
    tokenLabels?: readonly string[],
  ): void {
    if (labels.length < this.#config.clusterCount || positions3D.length < labels.length * 3) {
      throw new Error(`External cloud requires at least ${this.#config.clusterCount} 3D points`);
    }
    this.#sampleCount = labels.length;
    this.#points = new Float32Array(this.#sampleCount * 2);
    for (let i = 0; i < this.#sampleCount; i++) {
      this.#points[i * 2] = positions3D[i * 3];
      this.#points[i * 2 + 1] = positions3D[i * 3 + 2];
    }
    this.#assignments = new Int32Array(this.#sampleCount);
    this.#externalTokenLabels = tokenLabels ? [...tokenLabels] : undefined;
  }

  clearExternalCloud(): void {
    this.#externalTokenLabels = undefined;
    this.#sampleCount = this.#config.sampleCount;
    this.#points = new Float32Array(this.#sampleCount * 2);
    this.#assignments = new Int32Array(this.#sampleCount);
    const rng = new Rng(this.#config.seed);
    this.generateSyntheticPoints(rng);
    this.resetInitialization(rng);
  }

  private generateSyntheticPoints(rng: Rng): void {
    const clusterCount = this.#config.clusterCount;
    const centers = new Float32Array(clusterCount * 2);
    const cosTilt = new Float32Array(clusterCount);
    const sinTilt = new Float32Array(clusterCount);
    for (let cluster = 0; cluster < clusterCount; cluster++) {
      const angle = (2 * Math.PI * cluster) / clusterCount;
      centers[cluster * 2] = 2.1 * Math.cos(angle);
      centers[cluster * 2 + 1] = 2.1 * Math.sin(angle);
      const tilt = angle + Math.PI / 3 + cluster * 0.55;
      cosTilt[cluster] = Math.cos(tilt);
      sinTilt[cluster] = Math.sin(tilt);
    }
    for (let i = 0; i < this.#sampleCount; i++) {
      const cluster = i % clusterCount;
      const u = rng.gaussian() * 0.95;
      const v = rng.gaussian() * 0.34;
      const dx = u * cosTilt[cluster] - v * sinTilt[cluster];
      const dz = u * sinTilt[cluster] + v * cosTilt[cluster];
      this.#points[i * 2] = centers[cluster * 2] + dx;
      this.#points[i * 2 + 1] = centers[cluster * 2 + 1] + dz;
    }
  }

  get step(): number {
    return this.#step;
  }

  trainStep(): number {
    const prevCentroids = this.#centroids.slice();
    const prevCovariances = this.#covariances.slice();

    if (this.#algorithm === 'kmeans') this.lloydStep();
    else this.emStep();

    let maxShift = 0;
    for (let i = 0; i < this.#centroids.length; i++) {
      maxShift = Math.max(maxShift, Math.abs(this.#centroids[i] - prevCentroids[i]));
    }
    if (this.#algorithm === 'gmm') {
      for (let i = 0; i < this.#covariances.length; i++) {
        maxShift = Math.max(maxShift, Math.abs(this.#covariances[i] - prevCovariances[i]));
      }
    }
    this.#lastMaxShift = maxShift;
    this.#step++;
    this.appendCentroidTrails();
    return this.#algorithm === 'kmeans' ? -this.inertia() : -this.meanLogLikelihood();
  }

  snapshot(): ClusteringSnapshot {
    const responsibilities =
      this.#algorithm === 'gmm'
        ? this.expectation().responsibilities
        : this.kmeansResponsibilities();
    const clusterSizes = new Int32Array(this.#config.clusterCount);
    const assignmentConfidences = new Float32Array(this.#sampleCount);
    let entropy = 0;
    for (let i = 0; i < this.#sampleCount; i++) {
      let assignment = 0;
      let maxResp = responsibilities[i * this.#config.clusterCount];
      for (let c = 1; c < this.#config.clusterCount; c++) {
        const cand = responsibilities[i * this.#config.clusterCount + c];
        if (cand > maxResp) {
          assignment = c;
          maxResp = cand;
        }
      }
      this.#assignments[i] = assignment;
      assignmentConfidences[i] = maxResp;
      clusterSizes[assignment]++;
      for (let c = 0; c < this.#config.clusterCount; c++) {
        const responsibility = responsibilities[i * this.#config.clusterCount + c];
        if (responsibility > 0) entropy -= responsibility * Math.log(responsibility);
      }
    }
    entropy /= this.#sampleCount;

    const positions = new Float32Array(this.#sampleCount * 3);
    for (let i = 0; i < this.#sampleCount; i++) {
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
    const ellipsoids = this.#algorithm === 'gmm' ? this.ellipsoids() : undefined;

    return {
      kind: 'point-cloud',
      step: this.#step,
      positions,
      labels: this.#assignments.slice(),
      ...(this.#externalTokenLabels ? { pointLabels: [...this.#externalTokenLabels] } : {}),
      centroids,
      assignments: this.#assignments.slice(),
      assignmentConfidences,
      centroidTrails: this.#centroidTrails.map((t) => new Float32Array(t)),
      ellipsoids,
      inertia: this.inertia(),
      logLikelihood:
        this.#algorithm === 'gmm' ? this.meanLogLikelihood() : Number.NEGATIVE_INFINITY,
      clusterSizes,
      responsibilityEntropy: entropy,
      responsibilities,
      converged: this.#step > 0 && this.#lastMaxShift < 1e-3,
    };
  }

  topology(): AlgorithmDescriptor {
    return CLUSTERING_DESCRIPTOR;
  }

  getHyperparameters(): Readonly<Record<string, HyperparameterValue>> {
    return {
      algorithm: this.#algorithm,
      initMode: this.#initMode,
      regularization: this.#regularization,
    };
  }

  setHyperparameter(key: string, value: HyperparameterValue): void {
    if (key === 'algorithm') {
      if (value !== 'kmeans' && value !== 'gmm') {
        throw new Error(`Invalid clustering algorithm "${String(value)}"`);
      }
      if (value !== this.#algorithm) {
        this.#algorithm = value;
        this.resetInitialization(new Rng(this.#config.seed ^ 0x517cc1b7));
      }
      return;
    }
    if (key === 'initMode') {
      if (value !== 'clustered' && value !== 'kmeans++') {
        throw new Error(`Invalid clustering initMode "${String(value)}"`);
      }
      if (value !== this.#initMode) {
        this.#initMode = value;
        this.resetInitialization(new Rng(this.#config.seed ^ 0x517cc1b7));
      }
      return;
    }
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
    this.#lastMaxShift = Number.POSITIVE_INFINITY;
    this.resetTrailsFromCurrent();
  }

  private resetInitialization(rng: Rng): void {
    this.#step = 0;
    this.#lastMaxShift = Number.POSITIVE_INFINITY;
    this.#mixtures.fill(1 / this.#config.clusterCount);
    if (this.#initMode === 'kmeans++') this.initializeKMeansPlusPlus(rng);
    else this.initializeClustered(rng);
    this.initializeCovariances();
    this.resetTrailsFromCurrent();
  }

  private resetTrailsFromCurrent(): void {
    this.#centroidTrails = Array.from({ length: this.#config.clusterCount }, (_, c) => [
      this.#centroids[c * 2],
      0,
      this.#centroids[c * 2 + 1],
    ]);
  }

  private appendCentroidTrails(): void {
    for (let c = 0; c < this.#config.clusterCount; c++) {
      const trail = this.#centroidTrails[c];
      if (!trail) continue;
      trail.push(this.#centroids[c * 2], 0, this.#centroids[c * 2 + 1]);
      if (trail.length > TRAIL_POINT_LIMIT * 3) {
        trail.splice(0, trail.length - TRAIL_POINT_LIMIT * 3);
      }
    }
  }

  private initializeClustered(rng: Rng): void {
    const baseAngle = rng.next() * Math.PI * 2;
    const radius = 0.45;
    for (let c = 0; c < this.#config.clusterCount; c++) {
      const angle = baseAngle + (2 * Math.PI * c) / this.#config.clusterCount + rng.gaussian() * 0.12;
      this.#centroids[c * 2] = radius * Math.cos(angle);
      this.#centroids[c * 2 + 1] = radius * Math.sin(angle);
    }
  }

  private initializeKMeansPlusPlus(rng: Rng): void {
    const first = rng.int(this.#sampleCount) * 2;
    this.#centroids.set(this.#points.subarray(first, first + 2), 0);
    for (let c = 1; c < this.#config.clusterCount; c++) {
      const distances = new Float32Array(this.#sampleCount);
      let total = 0;
      for (let i = 0; i < this.#sampleCount; i++) {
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
    const variance = this.#initMode === 'clustered' ? 2.2 : 1;
    for (let c = 0; c < this.#config.clusterCount; c++) {
      const offset = c * 4;
      this.#covariances[offset] = variance + this.#regularization;
      this.#covariances[offset + 1] = 0;
      this.#covariances[offset + 2] = 0;
      this.#covariances[offset + 3] = variance + this.#regularization;
    }
  }

  private lloydStep(): void {
    const responsibilities = this.kmeansResponsibilities();
    const sums = new Float32Array(this.#config.clusterCount * 2);
    const counts = new Int32Array(this.#config.clusterCount);
    for (let i = 0; i < this.#sampleCount; i++) {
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
      this.#sampleCount * this.#config.clusterCount,
    );
    for (let i = 0; i < this.#sampleCount; i++) {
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
      for (let i = 0; i < this.#sampleCount; i++) {
        const responsibility = responsibilities[i * this.#config.clusterCount + c];
        counts[c] += responsibility;
        sumX += responsibility * this.#points[i * 2];
        sumY += responsibility * this.#points[i * 2 + 1];
      }
      counts[c] = Math.max(counts[c], Number.EPSILON);
      this.#centroids[c * 2] = sumX / counts[c];
      this.#centroids[c * 2 + 1] = sumY / counts[c];
      this.#mixtures[c] = Math.max(counts[c] / this.#sampleCount, Number.EPSILON);

      let xx = 0;
      let xy = 0;
      let yy = 0;
      for (let i = 0; i < this.#sampleCount; i++) {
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
      this.#sampleCount * this.#config.clusterCount,
    );
    let logLikelihood = 0;
    for (let i = 0; i < this.#sampleCount; i++) {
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
    for (let i = 0; i < this.#sampleCount; i++) {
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
    return this.expectation().logLikelihood / this.#sampleCount;
  }

  private ellipsoids(): EllipsoidDescriptor[] {
    const colors = ['phosphor', 'amber', 'cyan', 'magenta', 'frame', 'dim'] as const;
    return Array.from({ length: this.#config.clusterCount }, (_, cluster) => {
      const offset = cluster * 4;
      const xx = this.#covariances[offset];
      const xy = this.#covariances[offset + 1];
      const yy = this.#covariances[offset + 3];
      const discriminant = Math.sqrt((xx - yy) ** 2 + 4 * xy * xy);
      const rotationY = 0.5 * Math.atan2(2 * xy, xx - yy);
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
        rotationY,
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
