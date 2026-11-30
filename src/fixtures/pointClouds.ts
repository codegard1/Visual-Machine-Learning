import { Rng } from '../model/rng';
import type { EllipsoidDescriptor, PointCloudPayload } from '../telemetry/types';
import type { FixtureSequence } from './types';

export type PointCloudPreset = 'blobs' | 'moons' | 'pca-3d' | 'gmm-clusters';

const STEP_COUNT = 20;

const LABELS_MAP: Record<PointCloudPreset, string> = {
  blobs: '3-Class Gaussian Blobs + Hyperplane',
  moons: '2-Class Interleaving Moons',
  'pca-3d': '3D Correlated Cloud + PCA Basis',
  'gmm-clusters': '3-Cluster GMM + Covariance Ellipsoids',
};

/** Creates a deterministic sequence of 3D point-cloud payloads for Wave 1/2 views. */
export function createPointCloudFixture(
  preset: PointCloudPreset = 'blobs',
  seed = 2026,
): FixtureSequence<PointCloudPayload> {
  const rng = new Rng(seed);
  const count = 90;
  const positions = new Float32Array(count * 3);
  const labels = new Int32Array(count);

  if (preset === 'blobs' || preset === 'gmm-clusters') {
    const centers: readonly [number, number, number][] = [
      [-2.8, 1.5, -2.0],
      [2.6, 2.2, -1.2],
      [0.2, 3.0, 2.8],
    ];
    for (let i = 0; i < count; i++) {
      const c = i % 3;
      labels[i] = c;
      positions[i * 3] = centers[c][0] + rng.gaussian() * 0.75;
      positions[i * 3 + 1] = Math.max(0.2, centers[c][1] + rng.gaussian() * 0.65);
      positions[i * 3 + 2] = centers[c][2] + rng.gaussian() * 0.75;
    }
  } else if (preset === 'moons') {
    for (let i = 0; i < count; i++) {
      const c = i % 2;
      labels[i] = c;
      const t = (Math.floor(i / 2) / (count / 2)) * Math.PI;
      const x = c === 0 ? Math.cos(t) * 2.5 - 0.8 : 1 - Math.cos(t) * 2.5 + 0.8;
      const z = c === 0 ? Math.sin(t) * 2.5 - 0.4 : 0.5 - Math.sin(t) * 2.5;
      positions[i * 3] = x + rng.gaussian() * 0.22;
      positions[i * 3 + 1] = 1.2 + rng.gaussian() * 0.25 + (c === 0 ? 0.4 : -0.4);
      positions[i * 3 + 2] = z + rng.gaussian() * 0.22;
    }
  } else {
    // pca-3d: elongated anisotropic diagonal cloud
    for (let i = 0; i < count; i++) {
      labels[i] = 0;
      const major = rng.gaussian() * 2.6;
      const mid = rng.gaussian() * 0.85;
      const minor = rng.gaussian() * 0.3;
      positions[i * 3] = major * 0.8 - mid * 0.5;
      positions[i * 3 + 1] = Math.max(0.2, 2.2 + major * 0.4 + minor * 0.8);
      positions[i * 3 + 2] = major * 0.45 + mid * 0.8;
    }
  }

  return {
    id: `point-cloud-${preset}`,
    label: LABELS_MAP[preset],
    kind: 'point-cloud',
    stepCount: STEP_COUNT,
    getStep(stepIndex: number): PointCloudPayload {
      const step = Math.max(0, Math.min(STEP_COUNT - 1, Math.trunc(stepIndex)));
      const t = step / Math.max(1, STEP_COUNT - 1);

      if (preset === 'blobs') {
        const angle = -0.5 + 0.65 * t;
        return {
          kind: 'point-cloud',
          step,
          positions: positions.slice(),
          labels: labels.slice(),
          highlighted: [0, 4, 11].filter((idx) => idx < count),
          planeNormal: [Math.cos(angle), 0.25, Math.sin(angle)],
          planeOffset: -0.4 * (1 - t),
        };
      }

      if (preset === 'gmm-clusters') {
        const centroids = new Float32Array([
          -2.8 * t - 0.4 * (1 - t), 1.5 + 0.3 * (1 - t), -2.0 * t,
          2.6 * t + 0.5 * (1 - t), 2.2, -1.2 * t,
          0.2 * t, 3.0 - 0.5 * (1 - t), 2.8 * t + 0.2 * (1 - t),
        ]);
        const assignments = labels.slice();
        const scale = 1.4 - 0.65 * t;
        const ellipsoids: EllipsoidDescriptor[] = [
          { center: [centroids[0], centroids[1], centroids[2]], axes: [scale, scale * 0.85, scale], colorKey: 'phosphor' },
          { center: [centroids[3], centroids[4], centroids[5]], axes: [scale, scale * 0.85, scale], colorKey: 'amber' },
          { center: [centroids[6], centroids[7], centroids[8]], axes: [scale, scale * 0.85, scale], colorKey: 'cyan' },
        ];
        return {
          kind: 'point-cloud',
          step,
          positions: positions.slice(),
          labels: labels.slice(),
          centroids,
          assignments,
          ellipsoids,
        };
      }

      if (preset === 'pca-3d') {
        const eigenvectors = new Float32Array([
          0.8 * (1 + 2 * t), 0.4 * (1 + 2 * t), 0.45 * (1 + 2 * t),
          -0.5 * (0.6 + t), 0.1, 0.8 * (0.6 + t),
          0.1, 0.8 * (0.4 + 0.4 * t), -0.2,
        ]);
        return {
          kind: 'point-cloud',
          step,
          positions: positions.slice(),
          labels: labels.slice(),
          eigenvectors,
          planeNormal: [0.1, 0.95, -0.2],
          planeOffset: -2.0,
        };
      }

      return {
        kind: 'point-cloud',
        step,
        positions: positions.slice(),
        labels: labels.slice(),
        highlighted: step % 2 === 0 ? [1, 7] : [2, 9],
      };
    },
  };
}
