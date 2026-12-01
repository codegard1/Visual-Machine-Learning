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
});
