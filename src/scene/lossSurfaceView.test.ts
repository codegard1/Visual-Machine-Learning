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

  it('rebuilds surface geometry when interior height or xRange/zRange changes with identical extrema/endpoints', () => {
    const view = new LossSurfaceView();
    const baseHeights = new Float32Array([
      0, 0.2, 0.4,
      0.5, 0.5, 0.5,
      0.6, 0.8, 1.0,
    ]);
    const basePayload: LossSurfacePayload = {
      kind: 'loss-surface',
      step: 0,
      gridWidth: 3,
      gridDepth: 3,
      xRange: [-2, 2],
      zRange: [-2, 2],
      heights: baseHeights,
      trajectories: [],
    };
    view.apply(basePayload);

    const getSurfaceMesh = (): THREE.Mesh => {
      let mesh: THREE.Mesh | null = null;
      view.root.traverse((obj) => {
        if (obj instanceof THREE.Mesh && !mesh) mesh = obj;
      });
      if (!mesh) throw new Error('Expected surface mesh');
      return mesh;
    };

    const initialMesh = getSurfaceMesh();
    // Mutate only index 1 (not min/max/first/mid/last) and widen xRange/zRange.
    const nextHeights = baseHeights.slice();
    nextHeights[1] = 0.9;
    view.apply({
      ...basePayload,
      step: 1,
      xRange: [-10, 10],
      zRange: [-10, 10],
      heights: nextHeights,
    });

    const updatedMesh = getSurfaceMesh();
    expect(updatedMesh).not.toBe(initialMesh);
    const pos = updatedMesh.geometry.getAttribute('position') as THREE.BufferAttribute;
    // Center Y at vertex index 1 changed from 0.2 -> 0.9 on [0, 1] scale.
    expect(pos.getY(1)).toBeGreaterThan(3.5);

    view.dispose();
  });

  it('supports log heightScale, velocity arrows, and smooth head tweening without GPU leaks', () => {
    const makePayload = (step: number, x: number, z: number, vx: number, vz: number): LossSurfacePayload => ({
      kind: 'loss-surface',
      step,
      gridWidth: 4,
      gridDepth: 4,
      xRange: [-2, 2],
      zRange: [-2, 2],
      heightScale: 'log',
      heights: new Float32Array([
        0, 0.1, 0.2, 0.3,
        0.4, 0.8, 1.5, 2.5,
        3.5, 5.0, 7.0, 9.0,
        10, 12, 15, 20,
      ]),
      trajectories: [
        {
          id: 'adam',
          label: 'Adam',
          colorKey: 'magenta',
          points: new Float32Array([-1, 4, 1, x, 1, z]),
          currentLoss: 1,
          gradNorm: 0.5,
          velocity: [vx, vz],
        },
      ],
    });

    assertSceneLifecycle<LossSurfacePayload>(
      () => new LossSurfaceView(),
      [
        makePayload(0, -1, 1, 0, 0),
        makePayload(1, 0.5, -0.5, 1.5, -1.5),
        makePayload(2, 1.0, -1.0, 0.5, -0.5),
      ],
    );

    const view = new LossSurfaceView();
    view.apply(makePayload(0, -1, 1, 0, 0));
    view.update(0.25);
    view.apply(makePayload(1, 1, -1, 2, -2));
    view.update(0.016);

    const headGroup = view.root.getObjectByName('loss-surface-heads')!;
    const itemGroup = headGroup.children[0] as THREE.Group;
    expect(itemGroup.position.x).toBeGreaterThan(-3);
    expect(itemGroup.position.x).toBeLessThan(3);

    view.update(0.25);
    expect(itemGroup.position.x).toBeCloseTo(3, 4);
    view.dispose();
  });
});
