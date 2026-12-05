import type {
  AlgorithmDescriptor,
  HyperparameterValue,
  PointCloudPayload,
} from '../../telemetry/types';
import type { AlgorithmEngine, AlgorithmWeights, BaselinePointCloudConsumer } from '../engine';
import { Rng } from '../rng';

export interface PcaEngineConfig {
  readonly seed: number;
  readonly sampleCount: number;
  readonly componentCount: number;
  readonly tolerance: number;
  readonly maxStepAngle: number;
}

export const DEFAULT_PCA_CONFIG: PcaEngineConfig = {
  seed: 31415,
  sampleCount: 150,
  componentCount: 2,
  tolerance: 1e-7,
  maxStepAngle: 0.24,
};

export interface PcaSnapshot extends PointCloudPayload {
  readonly eigenvectors: Float32Array;
  readonly eigenvectorLengths: Float32Array;
  readonly planeNormal?: readonly [number, number, number];
  readonly planeOffset?: number;
  readonly covariance: Float32Array;
  readonly eigenvalues: Float32Array;
  readonly singularValues: Float32Array;
  readonly explainedVarianceRatio: Float32Array;
  readonly projection: Float32Array;
  readonly reconstruction: Float32Array;
  readonly reconstructionError: number;
  readonly converged: boolean;
}

export const PCA_DESCRIPTOR: AlgorithmDescriptor = {
  id: 'pca-svd',
  name: 'PCA & SVD Dimensionality Reduction',
  shortName: 'PCA / SVD',
  wave: 1,
  category: 'dimensionality',
  description: 'Jacobi eigendecomposition of a covariance matrix for PCA and SVD telemetry.',
  supportedViews: ['point-cloud'],
  hyperparameters: [
    {
      kind: 'number',
      key: 'componentCount',
      label: 'Retained components',
      min: 1,
      max: 3,
      step: 1,
      defaultValue: DEFAULT_PCA_CONFIG.componentCount,
    },
  ],
  defaultHyperparams: { componentCount: DEFAULT_PCA_CONFIG.componentCount },
};

/**
 * PCA on a deterministic correlated 3D cloud. Each train step applies one
 * maximal off-diagonal Jacobi rotation to the covariance eigensystem.
 */
export class PcaEngine
  implements AlgorithmEngine<PcaSnapshot, AlgorithmDescriptor>, BaselinePointCloudConsumer
{
  readonly #config: PcaEngineConfig;
  #points: Float32Array;
  #sampleCount: number;
  #externalLabels: Int32Array | null = null;
  #externalTokenLabels: readonly string[] | undefined;
  readonly #covariance: Float32Array;
  readonly #matrix: Float32Array;
  readonly #eigenvectors: Float32Array;
  #componentCount: number;
  #step = 0;

  constructor(config: Partial<PcaEngineConfig> = {}) {
    this.#config = { ...DEFAULT_PCA_CONFIG, ...config };
    if (!Number.isInteger(this.#config.componentCount) || this.#config.componentCount < 1 ||
      this.#config.componentCount > 3) {
      throw new Error('componentCount must be an integer between 1 and 3');
    }
    if (this.#config.sampleCount < 2) throw new Error('sampleCount must be at least 2');
    if (this.#config.tolerance <= 0) throw new Error('tolerance must be positive');
    if (!Number.isFinite(this.#config.maxStepAngle) || this.#config.maxStepAngle <= 0) {
      throw new Error('maxStepAngle must be positive');
    }
    this.#componentCount = this.#config.componentCount;
    this.#sampleCount = this.#config.sampleCount;
    this.#points = new Float32Array(this.#sampleCount * 3);
    this.#covariance = new Float32Array(9);
    this.#matrix = new Float32Array(9);
    const rng = new Rng(this.#config.seed);
    this.generateCloud(rng);
    this.centerAndMeasureCovariance();
    this.#eigenvectors = misalignedBasis(rng);
    similarityTransform3(this.#covariance, this.#eigenvectors, this.#matrix);
  }

  setExternalCloud(
    positions3D: Float32Array,
    labels: Int32Array,
    tokenLabels?: readonly string[],
  ): void {
    if (labels.length < 2 || positions3D.length < labels.length * 3) {
      throw new Error('External cloud requires at least 2 3D points');
    }
    this.#sampleCount = labels.length;
    this.#points = positions3D.slice(0, this.#sampleCount * 3);
    this.#externalLabels = labels.slice();
    this.#externalTokenLabels = tokenLabels ? [...tokenLabels] : undefined;
    this.#covariance.fill(0);
    this.centerAndMeasureCovariance();
    similarityTransform3(this.#covariance, this.#eigenvectors, this.#matrix);
  }

  clearExternalCloud(): void {
    this.#externalLabels = null;
    this.#externalTokenLabels = undefined;
    this.#sampleCount = this.#config.sampleCount;
    this.#points = new Float32Array(this.#sampleCount * 3);
    this.#covariance.fill(0);
    this.#step = 0;
    const rng = new Rng(this.#config.seed);
    this.generateCloud(rng);
    this.centerAndMeasureCovariance();
    this.#eigenvectors.set(misalignedBasis(rng));
    similarityTransform3(this.#covariance, this.#eigenvectors, this.#matrix);
  }

  get step(): number {
    return this.#step;
  }

  trainStep(): number {
    const pivot = this.maxOffDiagonal();
    if (Math.abs(this.#matrix[pivot.p * 3 + pivot.q]) > this.#config.tolerance) {
      this.rotate(pivot.p, pivot.q);
    }
    this.#step++;
    return this.reconstructionError();
  }

  snapshot(): PcaSnapshot {
    const order = this.eigenvalueOrder();
    const eigenvalues = new Float32Array(order.length);
    const totalVariance = this.#matrix[0] + this.#matrix[4] + this.#matrix[8];
    const singularValues = new Float32Array(order.length);
    const explained = new Float32Array(order.length);
    const eigenvectors = new Float32Array(9);
    for (let component = 0; component < order.length; component++) {
      const index = order[component];
      eigenvalues[component] = Math.max(this.#matrix[index * 3 + index], 0);
      singularValues[component] =
        Math.sqrt(eigenvalues[component] * (this.#sampleCount - 1));
      explained[component] = eigenvalues[component] / Math.max(totalVariance, Number.EPSILON);
      for (let row = 0; row < 3; row++) {
        eigenvectors[component * 3 + row] = this.#eigenvectors[row * 3 + index];
      }
    }

    const eigenvectorLengths = new Float32Array(order.length);
    for (let component = 0; component < order.length; component++) {
      eigenvectorLengths[component] = Math.max(
        0.45,
        Math.min(4.0, Math.sqrt(eigenvalues[component]) * 1.9),
      );
    }

    const projection = new Float32Array(this.#sampleCount * this.#componentCount);
    const reconstruction = new Float32Array(this.#points.length);
    for (let i = 0; i < this.#sampleCount; i++) {
      for (let component = 0; component < this.#componentCount; component++) {
        const score =
          this.#points[i * 3] * eigenvectors[component * 3] +
          this.#points[i * 3 + 1] * eigenvectors[component * 3 + 1] +
          this.#points[i * 3 + 2] * eigenvectors[component * 3 + 2];
        projection[i * this.#componentCount + component] = score;
        reconstruction[i * 3] += score * eigenvectors[component * 3];
        reconstruction[i * 3 + 1] += score * eigenvectors[component * 3 + 1];
        reconstruction[i * 3 + 2] += score * eigenvectors[component * 3 + 2];
      }
    }

    const positions = new Float32Array(this.#points.length);
    positions.set(this.#points);
    const showPlane = this.#componentCount === 2;
    return {
      kind: 'point-cloud',
      step: this.#step,
      positions,
      labels: this.#externalLabels ? this.#externalLabels.slice() : new Int32Array(this.#sampleCount),
      ...(this.#externalTokenLabels ? { pointLabels: [...this.#externalTokenLabels] } : {}),
      eigenvectors,
      eigenvectorLengths,
      projectionTargets: reconstruction.slice(),
      planeNormal: showPlane ? [eigenvectors[6], eigenvectors[7], eigenvectors[8]] : undefined,
      planeOffset: showPlane ? 0 : undefined,
      covariance: this.#covariance.slice(),
      eigenvalues,
      singularValues,
      explainedVarianceRatio: explained,
      projection,
      reconstruction,
      reconstructionError: this.reconstructionError(eigenvectors),
      converged: this.maxOffDiagonal().value <= this.#config.tolerance,
    };
  }

  topology(): AlgorithmDescriptor {
    return PCA_DESCRIPTOR;
  }

  getHyperparameters(): Readonly<Record<string, HyperparameterValue>> {
    return { componentCount: this.#componentCount };
  }

  setHyperparameter(key: string, value: HyperparameterValue): void {
    if (
      key !== 'componentCount' ||
      typeof value !== 'number' ||
      !Number.isInteger(value) ||
      value < 1 ||
      value > 3
    ) {
      throw new Error(`Invalid PCA hyperparameter "${key}"`);
    }
    this.#componentCount = value;
  }

  getWeights(): AlgorithmWeights {
    return {
      step: new Float32Array([this.#step]),
      matrix: this.#matrix.slice(),
      eigenvectors: this.#eigenvectors.slice(),
    };
  }

  loadWeights(weights: AlgorithmWeights): void {
    const destinations: Record<string, Float32Array> = {
      step: new Float32Array(1),
      matrix: this.#matrix,
      eigenvectors: this.#eigenvectors,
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
      if (!(source instanceof Float32Array) || source.length !== destinations[key].length) {
        throw new Error(
          `Weight "${key}" must be a Float32Array of length ${destinations[key].length}`,
        );
      }
    }
    this.#step = weights.step[0];
    this.#matrix.set(weights.matrix);
    this.#eigenvectors.set(weights.eigenvectors);
  }

  private generateCloud(rng: Rng): void {
    for (let i = 0; i < this.#sampleCount; i++) {
      const latent = rng.gaussian();
      const secondary = rng.gaussian() * 0.4;
      const noise = 0.025;
      this.#points[i * 3] = 1.8 * latent + 0.35 * secondary + rng.gaussian() * noise;
      this.#points[i * 3 + 1] = 1.1 * latent - 0.2 * secondary + rng.gaussian() * noise;
      this.#points[i * 3 + 2] = -0.55 * latent + 0.15 * secondary + rng.gaussian() * noise;
    }
  }

  private centerAndMeasureCovariance(): void {
    const means = new Float32Array(3);
    for (let i = 0; i < this.#sampleCount; i++) {
      for (let dimension = 0; dimension < 3; dimension++) {
        means[dimension] += this.#points[i * 3 + dimension];
      }
    }
    for (let dimension = 0; dimension < 3; dimension++) {
      means[dimension] /= this.#sampleCount;
    }
    for (let i = 0; i < this.#sampleCount; i++) {
      for (let dimension = 0; dimension < 3; dimension++) {
        this.#points[i * 3 + dimension] -= means[dimension];
      }
      for (let row = 0; row < 3; row++) {
        for (let col = 0; col < 3; col++) {
          this.#covariance[row * 3 + col] +=
            this.#points[i * 3 + row] * this.#points[i * 3 + col];
        }
      }
    }
    const divisor = this.#sampleCount - 1;
    for (let i = 0; i < this.#covariance.length; i++) this.#covariance[i] /= divisor;
  }

  private maxOffDiagonal(): { p: number; q: number; value: number } {
    const pairs = [
      [0, 1],
      [0, 2],
      [1, 2],
    ] as const;
    let result = { p: 0, q: 1, value: Math.abs(this.#matrix[1]) };
    for (const [p, q] of pairs.slice(1)) {
      const value = Math.abs(this.#matrix[p * 3 + q]);
      if (value > result.value) result = { p, q, value };
    }
    return result;
  }

  private rotate(p: number, q: number): void {
    const app = this.#matrix[p * 3 + p];
    const aqq = this.#matrix[q * 3 + q];
    const apq = this.#matrix[p * 3 + q];
    const tau = (aqq - app) / (2 * apq);
    const tangent = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const fullTheta = Math.atan(tangent);
    const maxAngle = this.#config.maxStepAngle;
    const clamped = Math.abs(fullTheta) > maxAngle;
    const stepTheta = clamped ? Math.sign(fullTheta) * maxAngle : fullTheta;
    const cosine = Math.cos(stepTheta);
    const sine = Math.sin(stepTheta);

    for (let k = 0; k < 3; k++) {
      if (k === p || k === q) continue;
      const akp = this.#matrix[k * 3 + p];
      const akq = this.#matrix[k * 3 + q];
      this.#matrix[k * 3 + p] = cosine * akp - sine * akq;
      this.#matrix[p * 3 + k] = this.#matrix[k * 3 + p];
      this.#matrix[k * 3 + q] = sine * akp + cosine * akq;
      this.#matrix[q * 3 + k] = this.#matrix[k * 3 + q];
    }
    this.#matrix[p * 3 + p] =
      cosine * cosine * app - 2 * sine * cosine * apq + sine * sine * aqq;
    this.#matrix[q * 3 + q] =
      sine * sine * app + 2 * sine * cosine * apq + cosine * cosine * aqq;
    const apqNew = clamped
      ? (cosine * cosine - sine * sine) * apq + sine * cosine * (app - aqq)
      : 0;
    this.#matrix[p * 3 + q] = Math.abs(apqNew) < 1e-12 ? 0 : apqNew;
    this.#matrix[q * 3 + p] = this.#matrix[p * 3 + q];

    for (let row = 0; row < 3; row++) {
      const vp = this.#eigenvectors[row * 3 + p];
      const vq = this.#eigenvectors[row * 3 + q];
      this.#eigenvectors[row * 3 + p] = cosine * vp - sine * vq;
      this.#eigenvectors[row * 3 + q] = sine * vp + cosine * vq;
    }
  }

  private eigenvalueOrder(): number[] {
    return [0, 1, 2].sort(
      (a, b) => this.#matrix[b * 3 + b] - this.#matrix[a * 3 + a],
    );
  }

  private reconstructionError(eigenvectors?: Float32Array): number {
    const snapshotVectors = eigenvectors ?? this.sortedEigenvectors();
    let squaredError = 0;
    let total = 0;
    for (let i = 0; i < this.#sampleCount; i++) {
      const reconstructed = new Float32Array(3);
      for (let component = 0; component < this.#componentCount; component++) {
        const score =
          this.#points[i * 3] * snapshotVectors[component * 3] +
          this.#points[i * 3 + 1] * snapshotVectors[component * 3 + 1] +
          this.#points[i * 3 + 2] * snapshotVectors[component * 3 + 2];
        for (let dimension = 0; dimension < 3; dimension++) {
          reconstructed[dimension] += score * snapshotVectors[component * 3 + dimension];
        }
      }
      for (let dimension = 0; dimension < 3; dimension++) {
        const value = this.#points[i * 3 + dimension];
        squaredError += (value - reconstructed[dimension]) ** 2;
        total += value * value;
      }
    }
    return squaredError / Math.max(total, Number.EPSILON);
  }

  private sortedEigenvectors(): Float32Array {
    const sorted = new Float32Array(9);
    const order = this.eigenvalueOrder();
    for (let component = 0; component < order.length; component++) {
      for (let row = 0; row < 3; row++) {
        sorted[component * 3 + row] = this.#eigenvectors[row * 3 + order[component]];
      }
    }
    return sorted;
  }
}

function misalignedBasis(rng: Rng): Float32Array {
  const ax = 0.95 + rng.next() * 0.3;
  const ay = 0.85 + rng.next() * 0.3;
  const az = 0.75 + rng.next() * 0.3;
  const cx = Math.cos(ax);
  const sx = Math.sin(ax);
  const cy = Math.cos(ay);
  const sy = Math.sin(ay);
  const cz = Math.cos(az);
  const sz = Math.sin(az);

  // R = Rz(az) * Ry(ay) * Rx(ax)
  return new Float32Array([
    cz * cy,
    cz * sy * sx - sz * cx,
    cz * sy * cx + sz * sx,
    sz * cy,
    sz * sy * sx + cz * cx,
    sz * sy * cx - cz * sx,
    -sy,
    cy * sx,
    cy * cx,
  ]);
}

function similarityTransform3(cov: Float32Array, basis: Float32Array, out: Float32Array): void {
  // out = basis^T * cov * basis, enforced symmetric
  const temp = new Float32Array(9);
  for (let row = 0; row < 3; row++) {
    for (let col = 0; col < 3; col++) {
      let sum = 0;
      for (let k = 0; k < 3; k++) {
        sum += cov[row * 3 + k] * basis[k * 3 + col];
      }
      temp[row * 3 + col] = sum;
    }
  }
  for (let row = 0; row < 3; row++) {
    for (let col = row; col < 3; col++) {
      let sum = 0;
      for (let k = 0; k < 3; k++) {
        sum += basis[k * 3 + row] * temp[k * 3 + col];
      }
      out[row * 3 + col] = sum;
      out[col * 3 + row] = sum;
    }
  }
}
