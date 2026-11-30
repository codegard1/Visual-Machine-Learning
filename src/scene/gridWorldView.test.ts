import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import { createGridWorldFixture } from '../fixtures';
import type { GridWorldPayload } from '../telemetry/types';
import { GridWorldView } from './gridWorldView';
import { assertFiniteGeometry, assertSceneLifecycle, trackDisposals } from './testHelpers';

describe('GridWorldView (isolated)', () => {
  it('passes full lifecycle & GPU disposal on maze fixtures', () => {
    const seq = createGridWorldFixture(505);
    assertSceneLifecycle<GridWorldPayload>(
      () => new GridWorldView(),
      [seq.getStep(0), seq.getStep(8), seq.getStep(19)],
    );
  });

  it('handles 0x0 boards, empty agent paths, and visibility toggles cleanly', () => {
    const view = new GridWorldView();
    const parent = new THREE.Group();
    parent.add(view.root);

    view.apply({
      kind: 'gridworld',
      step: 0,
      rows: 0,
      cols: 0,
      values: new Float32Array(0),
      policy: new Int8Array(0),
      walls: new Uint8Array(0),
      goalIndex: -1,
      agentPath: [],
    });
    assertFiniteGeometry(view.root);

    const seq = createGridWorldFixture(10);
    view.apply(seq.getStep(14));
    const tracker = trackDisposals(view.root);
    view.setOption('links', false);
    view.setOption('pulses', false);
    view.setOption('links', true);
    view.setOption('pulses', true);
    view.update(0.1);
    assertFiniteGeometry(view.root);

    view.dispose();
    tracker.assertAllDisposed();
    expect(view.root.parent).toBeNull();
  });
});
