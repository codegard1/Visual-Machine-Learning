import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import { createLossSurfaceFixture, type LossSurfacePreset } from '../fixtures';
import type { LossSurfacePayload } from '../telemetry/types';
import { LossSurfaceView } from './lossSurfaceView';
import { assertFiniteGeometry, assertSceneLifecycle, trackDisposals } from './testHelpers';

describe('LossSurfaceView (isolated)', () => {
  it('passes full lifecycle & GPU disposal across quadratic, saddle, and rosenbrock presets', () => {
    const presets: readonly LossSurfacePreset[] = ['quadratic', 'saddle', 'rosenbrock'];
    for (const preset of presets) {
      const seq = createLossSurfaceFixture(preset, 101);
      assertSceneLifecycle<LossSurfacePayload>(
        () => new LossSurfaceView(),
        [seq.getStep(0), seq.getStep(15), seq.getStep(39)],
      );
    }
  });

  it('handles flat surfaces and grid-dimension changes without NaNs or GPU leaks', () => {
    const parent = new THREE.Group();
    const view = new LossSurfaceView();
    parent.add(view.root);

    const flat: LossSurfacePayload = {
      kind: 'loss-surface',
      step: 0,
      gridWidth: 5,
      gridDepth: 5,
      xRange: [-2, 2],
      zRange: [-2, 2],
      heights: new Float32Array(25).fill(3.14),
      trajectories: [
        {
          id: 'sgd',
          label: 'SGD',
          colorKey: 'amber',
          points: new Float32Array([0, 3.14, 0, 1, 3.14, 1]),
          currentLoss: 3.14,
          gradNorm: 0,
        },
      ],
    };

    view.apply(flat);
    assertFiniteGeometry(view.root);

    // Replace with a larger surface and verify old GPU resources were disposed before tracking final state.
    const seq = createLossSurfaceFixture('quadratic', 42);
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
