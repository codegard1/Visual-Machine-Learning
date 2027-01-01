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

  it('keeps the title clear of every lane label in the ISO view, for any number of heads and tokens', () => {
    // Screen axes of the ISO preset: azimuth 45 degrees, elevation atan(1/sqrt 2).
    const elevation = Math.atan(1 / Math.SQRT2);
    const right = new THREE.Vector3(Math.SQRT1_2, 0, -Math.SQRT1_2);
    const up = new THREE.Vector3(
      -Math.sin(elevation) * Math.SQRT1_2,
      Math.cos(elevation),
      -Math.sin(elevation) * Math.SQRT1_2,
    );
    /** The rectangle a camera-facing label covers on screen, in world units. */
    const onScreen = (sprite: THREE.Object3D) => {
      const x = sprite.position.dot(right);
      const y = sprite.position.dot(up);
      return {
        left: x - sprite.scale.x / 2,
        right: x + sprite.scale.x / 2,
        bottom: y - sprite.scale.y / 2,
        top: y + sprite.scale.y / 2,
      };
    };

    const view = new AttentionArcView();
    for (const headCount of [1, 2, 3, 4]) {
      for (const tokenCount of [2, 8, 16]) {
        const tokens = Array.from({ length: tokenCount }, (_, i) => String.fromCharCode(97 + (i % 26)));
        view.apply({
          kind: 'attention-arc',
          step: 0,
          tokens,
          headCount,
          activeHead: 0,
          weights: new Float32Array(headCount * tokenCount * tokenCount),
        });

        const titles: THREE.Object3D[] = [];
        const laneLabels: THREE.Object3D[] = [];
        view.root.traverse((obj) => {
          if (obj.name === 'attention-title') titles.push(obj);
          if (obj.name === 'attention-lane-label') laneLabels.push(obj);
        });
        expect(titles).toHaveLength(1);
        expect(laneLabels).toHaveLength(headCount);

        const title = onScreen(titles[0]);
        for (const label of laneLabels.map(onScreen)) {
          const sideBySide = label.right < title.left || label.left > title.right;
          const clearBelow = label.top < title.bottom;
          expect(sideBySide || clearBelow, `${headCount} heads, ${tokenCount} tokens`).toBe(true);
          // Where the two share a column of the screen, there is a visible gap, not a touch.
          if (!sideBySide) expect(title.bottom - label.top).toBeGreaterThan(0.1);
        }
        // The title never drops below where it used to sit, above the arcs.
        expect(titles[0].position.y).toBeGreaterThanOrEqual(4.9);
      }
    }
    view.dispose();
  });

  it('clearTransient clears active pulses and prevents update() from animating them until next apply()', () => {
    const view = new AttentionArcView();
    const seq = createAttentionFixture(202);
    view.apply(seq.getStep(4));

    let points: THREE.Points | null = null;
    view.root.traverse((obj) => {
      if (obj instanceof THREE.Points) points = obj;
    });
    expect(points).not.toBeNull();
    const initialDrawCount = points!.geometry.drawRange.count;
    expect(initialDrawCount).toBeGreaterThan(0);

    view.clearTransient();
    expect(points!.geometry.drawRange.count).toBe(0);

    view.update(0.25);
    expect(points!.geometry.drawRange.count).toBe(0);

    view.apply(seq.getStep(5));
    let nextPoints: THREE.Points | null = null;
    view.root.traverse((obj) => {
      if (obj instanceof THREE.Points) nextPoints = obj;
    });
    expect(nextPoints!.geometry.drawRange.count).toBeGreaterThan(0);

    view.dispose();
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
