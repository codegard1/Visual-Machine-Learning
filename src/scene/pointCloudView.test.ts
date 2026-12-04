import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import { createPointCloudFixture, type PointCloudPreset } from '../fixtures';
import type { PointCloudPayload } from '../telemetry/types';
import { PointCloudAndBoundaryView, PointCloudView } from './pointCloudView';
import { assertFiniteGeometry, assertSceneLifecycle, trackDisposals } from './testHelpers';

describe('PointCloudView (isolated)', () => {
  it('passes full lifecycle & GPU disposal across blobs, moons, pca-3d, and gmm-clusters', () => {
    expect(PointCloudAndBoundaryView).toBe(PointCloudView);
    const presets: readonly PointCloudPreset[] = ['blobs', 'moons', 'pca-3d', 'gmm-clusters'];
    for (const preset of presets) {
      const seq = createPointCloudFixture(preset, 2026);
      assertSceneLifecycle<PointCloudPayload>(
        () => new PointCloudView(),
        [seq.getStep(0), seq.getStep(9), seq.getStep(19)],
      );
    }
  });

  it('handles empty clouds and degenerate decision plane normals without NaNs or GPU leaks', () => {
    const parent = new THREE.Group();
    const view = new PointCloudView();
    parent.add(view.root);

    view.apply({
      kind: 'point-cloud',
      step: 0,
      positions: new Float32Array(0),
      labels: new Int32Array(0),
      highlighted: [0],
      planeNormal: [0, 0, 0],
      planeOffset: 1,
      eigenvectors: new Float32Array([1, 0, 0]),
    });
    assertFiniteGeometry(view.root);

    // Replace with populated cloud and verify disposal of final GPU resources.
    const seq = createPointCloudFixture('gmm-clusters', 7);
    view.apply(seq.getStep(10));
    const tracker = trackDisposals(view.root);
    assertFiniteGeometry(view.root);

    view.setOption('links', false);
    view.setOption('pulses', false);
    view.setOption('links', true);
    view.setOption('pulses', true);

    view.dispose();
    tracker.assertAllDisposed();
    expect(view.root.parent).toBeNull();
  });

  it('renders oriented ellipsoids, projection drop-lines, centroid trails, decision planes & grids with tweening and zero GPU leaks', () => {
    const makePayload = (step: number, shift: number): PointCloudPayload => ({
      kind: 'point-cloud',
      step,
      positions: new Float32Array([
        -1 + shift, 0.5, -1,
        1 + shift, 1.2, 1,
      ]),
      labels: new Int32Array([0, 1]),
      highlighted: [0],
      centroids: new Float32Array([
        -1 + shift, 0, -1,
        1 + shift, 0, 1,
      ]),
      assignments: new Int32Array([0, 1]),
      assignmentConfidences: new Float32Array([0.9, 0.4]),
      centroidTrails: [
        new Float32Array([-1, 0, -1, -1 + shift, 0, -1]),
        new Float32Array([1, 0, 1, 1 + shift, 0, 1]),
      ],
      eigenvectors: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]),
      eigenvectorLengths: new Float32Array([2.2, 1.1, 0.6]),
      projectionTargets: new Float32Array([
        -1 + shift, 0, -1,
        1 + shift, 0, 1,
      ]),
      decisionPlanes: [
        { normal: [1, 0, shift], offset: 0.1, colorKey: 'cyan' },
        { normal: [0, 0, 1], offset: -0.2, colorKey: 'amber' },
      ],
      decisionGrid: {
        width: 4,
        depth: 4,
        xRange: [-2, 2],
        zRange: [-2, 2],
        classes: new Int32Array(16).fill(0),
        confidences: new Float32Array(16).fill(0.75),
      },
      ellipsoids: [
        { center: [-1 + shift, 0, -1], axes: [1.4, 0.05, 0.5], colorKey: 'phosphor', rotationY: 0.3 + shift },
        { center: [1 + shift, 0, 1], axes: [1.1, 0.05, 0.7], colorKey: 'amber', rotationY: -0.4 },
      ],
      pointLabels: ['a', ' '],
    });

    assertSceneLifecycle<PointCloudPayload>(
      () => new PointCloudView(),
      [makePayload(0, 0), makePayload(1, 0.4), makePayload(2, 0.8)],
    );
  });
});
