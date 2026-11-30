import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import {
  createAttentionFixture,
  createMatrixHeatmapFixture,
  type MatrixHeatmapPreset,
} from '../fixtures';
import type { AttentionArcPayload, MatrixHeatmapPayload } from '../telemetry/types';
import { AttentionArcView } from './attentionArcView';
import { MatrixHeatmapView } from './matrixHeatmapView';
import { assertFiniteGeometry, assertSceneLifecycle, trackDisposals } from './testHelpers';

describe('AttentionArcView (isolated)', () => {
  it('passes full lifecycle & GPU disposal on multi-head causal attention fixtures', () => {
    const seq = createAttentionFixture(303);
    assertSceneLifecycle<AttentionArcPayload>(
      () => new AttentionArcView(),
      [seq.getStep(0), seq.getStep(1), seq.getStep(7), seq.getStep(15)],
    );
  });

  it('handles empty token list and visibility toggles safely', () => {
    const view = new AttentionArcView();
    const parent = new THREE.Group();
    parent.add(view.root);

    view.apply({
      kind: 'attention-arc',
      step: 0,
      tokens: [],
      headCount: 1,
      activeHead: 0,
      weights: new Float32Array(0),
    });
    assertFiniteGeometry(view.root);

    const seq = createAttentionFixture(11);
    view.apply(seq.getStep(2));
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

describe('MatrixHeatmapView (isolated)', () => {
  it('passes full lifecycle & GPU disposal across attention, confusion, and conv-kernel presets', () => {
    const presets: readonly MatrixHeatmapPreset[] = ['attention', 'confusion', 'conv-kernel'];
    for (const preset of presets) {
      const seq = createMatrixHeatmapFixture(preset, 404);
      assertSceneLifecycle<MatrixHeatmapPayload>(
        () => new MatrixHeatmapView(),
        [seq.getStep(0), seq.getStep(6), seq.getStep(15)],
      );
    }
  });

  it('rebuilds cleanly without leaks when matrix dimensions change', () => {
    const view = new MatrixHeatmapView();
    const parent = new THREE.Group();
    parent.add(view.root);

    const conv = createMatrixHeatmapFixture('conv-kernel', 1).getStep(0);
    const att = createMatrixHeatmapFixture('attention', 1).getStep(4);
    const conf = createMatrixHeatmapFixture('confusion', 1).getStep(8);

    view.apply(conv);
    view.apply(att);
    view.apply(conf);
    const tracker = trackDisposals(view.root);
    view.update(0.1);
    assertFiniteGeometry(view.root);

    view.dispose();
    tracker.assertAllDisposed();
    expect(view.root.parent).toBeNull();
  });
});
